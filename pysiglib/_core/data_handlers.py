# Copyright 2025 Daniil Shmelev
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================

from ctypes import POINTER, cast
from math import prod

import numpy as np
import torch

from .param_checks import check_type, check_non_neg, check_type_multiple, check_dtype, ensure_contiguous_storage
from .dtypes import DTYPES
from ..load_siglib import BUILT_WITH_CUDA, CUSIG

def names_str(name_list):
    return ", ".join(name_list)


def displacement_to_path(displacement, dimension):
    check_type(dimension, "dimension", int)
    check_non_neg(dimension, "dimension")
    check_type_multiple(displacement, "displacement", (np.ndarray, torch.Tensor))
    check_dtype(displacement, "displacement")
    if displacement.ndim < 1 or displacement.shape[-1] != dimension:
        raise ValueError("displacement must have shape (..., dimension)")
    if isinstance(displacement, torch.Tensor):
        return torch.stack([torch.zeros_like(displacement), displacement], dim=-2)
    return np.stack([np.zeros_like(displacement), displacement], axis=-2)


def _check_cuda_available(device):
    if device == "cpu":
        return
    if device != "cuda":
        raise ValueError(
            f"Unsupported torch device '{device}'. pySigLib only supports 'cpu' and 'cuda' tensors."
        )
    if not BUILT_WITH_CUDA:
        raise RuntimeError(
            "pySigLib was built without CUDA support but received a GPU tensor. "
            "Either move your tensor to CPU with .cpu(), or install CUDA support "
            "with `pip install pysiglib[cuda]`."
        )


def _same_device(lhs, rhs):
    return (
        lhs.device == rhs.device
        and getattr(lhs, "torch_device", None) == getattr(rhs, "torch_device", None)
    )


def check_handlers_compatible(lhs, rhs, names_desc, *, check_batch=True):
    if lhs.type_ != rhs.type_:
        raise ValueError(
            f"{names_desc} must have the same array type (all numpy arrays or all torch tensors)"
        )
    if lhs.dtype != rhs.dtype:
        raise ValueError(f"{names_desc} must have the same dtype")
    if check_batch and lhs.batch_shape != rhs.batch_shape:
        raise ValueError(f"{names_desc} have different batch shapes")
    if not _same_device(lhs, rhs):
        raise ValueError(f"{names_desc} must be on the same device")


def _stream_rows(path_data):
    return max(path_data.length - 1, 0)


def _infer_stream(path_data, sig_data, names_desc):
    """Return True iff ``sig_data`` holds one signature per path segment, as with ``stream=True``.

    Raises ``ValueError`` if the signatures do not match the paths.
    """
    stream = len(sig_data.batch_shape) == len(path_data.batch_shape) + 1
    check_handlers_compatible(path_data, sig_data, names_desc, check_batch=not stream)
    if stream and sig_data.batch_shape != (*path_data.batch_shape, _stream_rows(path_data)):
        raise ValueError(f"{names_desc} must have one signature per path or one per path segment")
    return stream


def call_cuda(fn, device, *args):
    """Invoke a CUSIG C entry point on ``device`` using PyTorch's current CUDA stream."""
    with torch.cuda.device(device):
        cur_stream = torch.cuda.current_stream(device).cuda_stream
        prev_stream = CUSIG.cusig_get_stream()
        if cur_stream != (prev_stream or 0):
            CUSIG.cusig_set_stream(cur_stream)
            try:
                return fn(*args)
            finally:
                CUSIG.cusig_set_stream(prev_stream)
        return fn(*args)


def make_output(obj, data, shape):
    full_shape = (*obj.batch_shape, *shape)
    if obj.type_ == "numpy":
        dtype_ = np.float32 if data.dtype == "float32" else np.float64
        obj.device = "cpu"
        obj.torch_device = None
        obj.data = np.empty(shape=full_shape, dtype=dtype_)
        obj.data_ptr = obj.data.ctypes.data_as(POINTER(DTYPES[obj.dtype]))
    else:
        dtype_ = torch.float32 if data.dtype == "float32" else torch.float64
        torch_dev = getattr(data, "torch_device", None)
        if torch_dev is None and isinstance(data, PathInputHandler):
            torch_dev = data.path.device
        device = torch_dev if torch_dev is not None else getattr(data, "device", "cpu")
        obj.data = torch.empty(size=full_shape, dtype=dtype_, device=device)
        obj.torch_device = obj.data.device
        obj.device = obj.torch_device.type
        obj.data_ptr = cast(obj.data.data_ptr(), POINTER(DTYPES[obj.dtype]))

def validate_sig_array(sig_, param_name):
    check_type_multiple(sig_, param_name, (np.ndarray, torch.Tensor))
    check_dtype(sig_, param_name)
    if len(sig_.shape) < 1:
        raise ValueError(param_name + " must have at least rank 1, got rank 0.")
    if isinstance(sig_, torch.Tensor):
        _check_cuda_available(sig_.device.type)


class SigInputHandler:
    """
    Handle input which is (shaped like) a signature or a batch of signatures
    """
    def __init__(self, sig_, sig_len, param_name, allow_scalar_strip=False):
        check_type_multiple(sig_, param_name, (np.ndarray, torch.Tensor))
        check_dtype(sig_, param_name)

        if len(sig_.shape) < 1:
            raise ValueError(param_name + " must have at least rank 1, got rank 0.")

        self.batch_shape = tuple(sig_.shape[:-1])
        self.batch_size = prod(self.batch_shape) if self.batch_shape else 1
        length = sig_.shape[-1]

        if allow_scalar_strip and length == sig_len + 1:
            sig_ = sig_[..., 1:]
            length = sig_len

        if length != sig_len:
            raise ValueError(param_name + " is of incorrect length. Expected " + str(sig_len) + ", got " + str(length))

        self.sig = ensure_contiguous_storage(sig_)

        if isinstance(self.sig, np.ndarray):
            self.type_ = "numpy"
            self.dtype = str(self.sig.dtype)
            self.device = "cpu"
            self.torch_device = None
            self.data_ptr = self.sig.ctypes.data_as(POINTER(DTYPES[self.dtype]))
        else:
            self.type_ = "torch"
            self.dtype = str(self.sig.dtype)[6:]
            self.torch_device = self.sig.device
            self.device = self.torch_device.type
            _check_cuda_available(self.device)
            self.data_ptr = cast(self.sig.data_ptr(), POINTER(DTYPES[self.dtype]))

class MultipleSigInputHandler:
    """
    Handle multiple inputs which are (shaped like) signatures or batches of signatures
    """
    def __init__(self, sig_list, sig_len, sig_name_list, allow_scalar_strip=False):
        self.data = [
            SigInputHandler(sig_, sig_len, sig_name, allow_scalar_strip=allow_scalar_strip)
            for sig_, sig_name in zip(sig_list, sig_name_list)
        ]
        self.sig = [d.sig for d in self.data]

        if not all(d.type_ == self.data[0].type_ for d in self.data):
            raise ValueError(names_str(sig_name_list) + " must all be numpy arrays or both torch arrays")

        if not all(d.dtype == self.data[0].dtype for d in self.data):
            raise ValueError(names_str(sig_name_list) + " must have the same dtype")

        if not all(d.batch_shape == self.data[0].batch_shape for d in self.data):
            raise ValueError(names_str(sig_name_list) + " have different batch shapes")

        if not all(_same_device(d, self.data[0]) for d in self.data):
            raise ValueError(names_str(sig_name_list) + " must be on the same device")

        self.dtype = self.data[0].dtype
        self.batch_shape = self.data[0].batch_shape
        self.batch_size = self.data[0].batch_size
        self.type_ = self.data[0].type_
        self.sig_ptr = [d.data_ptr for d in self.data]

        # Propagate device info so SigOutputHandler can allocate on the correct device
        self.device = self.data[0].device
        self.torch_device = self.data[0].torch_device

class SigOutputHandler:
    """
    Handle output which is (shaped like) a signature or a batch of signatures.
    With ``stream``, each path gives one signature per segment.
    """
    def __init__(self, data, sig_len, stream=False):
        self.batch_shape = data.batch_shape
        self.batch_size = data.batch_size
        self.type_ = data.type_
        self.dtype = data.dtype
        rows = (_stream_rows(data),) if stream else ()
        self.empty = 0 in (self.batch_size, *rows)
        make_output(self, data, (*rows, sig_len))

class PathInputHandler:
    """
    Handle input which is (shaped like) a path or a batch of paths
    """
    def __init__(self, path_, time_aug, lead_lag, end_time, param_name):
        self.param_name = param_name
        check_type_multiple(path_, param_name, (np.ndarray, torch.Tensor))
        self.path = ensure_contiguous_storage(path_)
        check_dtype(self.path, param_name)

        self.time_aug = time_aug
        self.lead_lag = lead_lag
        self.end_time = end_time

        if len(self.path.shape) < 2:
            raise ValueError(
                self.param_name + " must have at least rank 2, got rank " + str(len(self.path.shape)) + ".")

        self.batch_shape = tuple(self.path.shape[:-2])
        self.batch_size = prod(self.batch_shape) if self.batch_shape else 1
        self.data_length = self.path.shape[-2]
        self.data_dimension = self.path.shape[-1]

        if self.data_dimension == 0:
            raise ValueError(
                self.param_name + " has 0 channels (dimension). Path dimension must be at least 1.")

        if isinstance(self.path, np.ndarray):
            self.type_ = "numpy"
            self.dtype = str(self.path.dtype)
            self.data_ptr = self.path.ctypes.data_as(POINTER(DTYPES[self.dtype]))
        elif isinstance(self.path, torch.Tensor):
            self.type_ = "torch"
            self.dtype = str(self.path.dtype)[6:]
            self.data_ptr = cast(self.path.data_ptr(), POINTER(DTYPES[self.dtype]))

        self.length, self.dimension = self.transformed_dims()
        self.torch_device = self.path.device if self.type_ == "torch" else None
        self.device = self.torch_device.type if self.type_ == "torch" else "cpu"
        _check_cuda_available(self.device)

    def transformed_dims(self):
        length_ = self.data_length
        dimension_ = self.data_dimension
        if self.lead_lag:
            length_ = 2 * length_ - 1
            dimension_ *= 2
        if self.time_aug:
            dimension_ += 1
        return length_, dimension_

class CorrectionInputHandler:
    """
    Handle correction levels for signature APIs.
    """
    def __init__(self, correction, path_data, degree):
        self.correction = None
        self.length = 0
        self.data_ptr = None
        self.batch_stride = 0
        self.segment_stride = 0
        self.device = path_data.device
        self.torch_device = getattr(path_data, "torch_device", None)

        if correction is None:
            return

        check_type_multiple(correction, "correction", (np.ndarray, torch.Tensor))
        if isinstance(correction, np.ndarray) != (path_data.type_ == "numpy"):
            raise ValueError("correction must have the same array type as path")

        self.correction = ensure_contiguous_storage(correction)
        check_dtype(self.correction, "correction")

        if isinstance(self.correction, np.ndarray):
            self.dtype = str(self.correction.dtype)
            self.device = "cpu"
            self.torch_device = None
            self.data_ptr = self.correction.ctypes.data_as(POINTER(DTYPES[self.dtype]))
        else:
            self.dtype = str(self.correction.dtype)[6:]
            self.torch_device = self.correction.device
            self.device = self.torch_device.type
            _check_cuda_available(self.device)
            self.data_ptr = cast(self.correction.data_ptr(), POINTER(DTYPES[self.dtype]))

        if self.dtype != path_data.dtype:
            raise ValueError("correction and path must have the same dtype")
        if not _same_device(self, path_data):
            raise ValueError("correction and path must be on the same device")

        if (self.correction.size if isinstance(self.correction, np.ndarray) else self.correction.numel()) == 0:
            return

        if path_data.lead_lag:
            raise ValueError("correction cannot be used with lead_lag=True")

        corr_shape = tuple(self.correction.shape)
        if len(corr_shape) == 0:
            raise ValueError(
                "correction shape must be (C,), (path.shape[-2] - 1, C), or "
                "path.shape[:-2] + (path.shape[-2] - 1, C)"
            )

        segments = max(path_data.data_length - 1, 0)
        if len(corr_shape) == 1:
            self.length = corr_shape[0]
            self.batch_stride = 0
            self.segment_stride = 0
        elif len(corr_shape) == 2 and corr_shape[0] == segments:
            self.length = corr_shape[1]
            self.batch_stride = 0
            self.segment_stride = self.length
        else:
            expected_shape = (*path_data.batch_shape, segments, corr_shape[-1])
            if corr_shape != expected_shape:
                raise ValueError(
                    "correction shape must be (C,), (path.shape[-2] - 1, C), or " +
                    str(expected_shape) + " for path shape " + str(tuple(path_data.path.shape))
                )
            self.length = corr_shape[-1]
            self.batch_stride = segments * self.length
            self.segment_stride = self.length

        _infer_correction_degree(path_data.data_dimension, degree, self.length)

def _infer_correction_degree(dimension, degree, length):
    if length == 0:
        return 1
    if degree < 2:
        raise ValueError("correction must be empty when degree < 2")

    offset = 0
    level_size = dimension
    for level in range(2, degree + 1):
        level_size *= dimension
        offset += level_size
        if offset == length:
            return level
        if offset > length:
            break
    raise ValueError("correction length must be a prefix of tensor levels 2..degree")

class MultiplePathInputHandler:
    """
    Handle multiple inputs which are (shaped like) paths or a batch of paths
    """
    def __init__(self, path_list, time_aug, lead_lag, end_time, path_names,
                 check_batch=True):
        self.data = [PathInputHandler(p, time_aug, lead_lag, end_time, n) for p,n in zip(path_list, path_names)]
        self.path = [d.path for d in self.data]
        self.length = [d.length for d in self.data]

        if not all(d.type_ == self.data[0].type_ for d in self.data):
            raise ValueError(names_str(path_names) + " must all be numpy arrays or both torch arrays")

        if not all(d.dtype == self.data[0].dtype for d in self.data):
            raise ValueError(names_str(path_names) + " must have the same dtype")

        if check_batch:
            if not all(d.batch_shape == self.data[0].batch_shape for d in self.data):
                raise ValueError(names_str(path_names) + " have different batch shapes")

        if not all(d.data_dimension == self.data[0].data_dimension for d in self.data):
            raise ValueError(names_str(path_names) + " have different dimensions")

        if not all(_same_device(d, self.data[0]) for d in self.data):
            raise ValueError(names_str(path_names) + " must be on the same device")

        self.dtype = self.data[0].dtype
        self.type_ = self.data[0].type_
        self.device = self.data[0].device
        self.torch_device = self.data[0].torch_device
        self.data_dimension = self.data[0].data_dimension
        self.dimension = self.data[0].dimension

        if check_batch:
            self.batch_shape = self.data[0].batch_shape
            self.batch_size = self.data[0].batch_size

class ScalarInputHandler:
    """
    Handle input which is (shaped like) a scalar or a batch of scalars
    """
    def __init__(self, data_, is_batch = False, data_name = "scalars"):
        self.data_name = data_name
        check_type_multiple(data_, data_name, (np.ndarray, torch.Tensor))
        self.data = ensure_contiguous_storage(data_)
        check_dtype(self.data, data_name)

        self.batch_shape = tuple(self.data.shape) if is_batch else ()
        self.batch_size = prod(self.batch_shape) if self.batch_shape else 1

        if isinstance(self.data, np.ndarray):
            self.type_ = "numpy"
            self.dtype = str(self.data.dtype)
            self.data_ptr = self.data.ctypes.data_as(POINTER(DTYPES[self.dtype]))
        elif isinstance(self.data, torch.Tensor):
            self.type_ = "torch"
            self.dtype = str(self.data.dtype)[6:]
            self.data_ptr = cast(self.data.data_ptr(), POINTER(DTYPES[self.dtype]))

        self.torch_device = self.data.device if self.type_ == "torch" else None
        self.device = self.torch_device.type if self.type_ == "torch" else "cpu"
        _check_cuda_available(self.device)

class ScalarOutputHandler:
    """
    Handle output which is (shaped like) a scalar or a batch of scalars
    """
    def __init__(self, data):
        self.dtype = data.dtype
        self.type_ = data.type_
        self.batch_shape = data.batch_shape
        self.batch_size = data.batch_size
        make_output(self, data, tuple())

class GridOutputHandler:
    """
    Handle output which is (shaped like) a grid or a batch of grids
    """
    def __init__(self, x_size, y_size, data):
        self.x_size = x_size
        self.y_size = y_size
        self.batch_shape = data.batch_shape
        self.batch_size = data.batch_size
        self.type_ = data.type_
        self.dtype = data.dtype
        make_output(self, data, (self.x_size, self.y_size))

class PathOutputHandler(GridOutputHandler):
    """
    Handle output which is (shaped like) a path or a batch of paths
    """
    def __init__(self, length, dimension, data):
        super().__init__(length, dimension, data)
        self.length = length
        self.dimension = dimension
