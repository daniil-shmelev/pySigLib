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

from math import prod

import numpy as np
import torch

from .param_checks import check_type, check_non_neg, check_type_multiple, check_dtype, ensure_contiguous_storage
from ..load_siglib import BUILT_WITH_CUDA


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


def make_output(data, shape, *, zero=False):
    if data.type_ == "numpy":
        allocate = np.zeros if zero else np.empty
        return allocate(shape, dtype=data.dtype)
    allocate = torch.zeros if zero else torch.empty
    dtype = torch.float32 if data.dtype == "float32" else torch.float64
    return allocate(shape, dtype=dtype, device=data.torch_device)


def validate_sig_array(sig_, param_name):
    check_type_multiple(sig_, param_name, (np.ndarray, torch.Tensor))
    check_dtype(sig_, param_name)
    if len(sig_.shape) < 1:
        raise ValueError(param_name + " must have at least rank 1, got rank 0.")
    if isinstance(sig_, torch.Tensor):
        _check_cuda_available(sig_.device.type)


class PathInputHandler:
    """
    Handle input which is (shaped like) a path or a batch of paths
    """
    def __init__(self, path_, time_aug, lead_lag, param_name):
        check_type_multiple(path_, param_name, (np.ndarray, torch.Tensor))
        self.path = ensure_contiguous_storage(path_)
        check_dtype(self.path, param_name)

        self.time_aug = time_aug
        self.lead_lag = lead_lag

        if len(self.path.shape) < 2:
            raise ValueError(
                param_name + " must have at least rank 2, got rank " + str(len(self.path.shape)) + ".")

        self.batch_shape = tuple(self.path.shape[:-2])
        self.batch_size = prod(self.batch_shape) if self.batch_shape else 1
        self.data_length = self.path.shape[-2]
        self.data_dimension = self.path.shape[-1]

        if self.data_dimension == 0:
            raise ValueError(
                param_name + " has 0 channels (dimension). Path dimension must be at least 1.")

        if isinstance(self.path, np.ndarray):
            self.type_ = "numpy"
            self.dtype = str(self.path.dtype)
        else:
            self.type_ = "torch"
            self.dtype = str(self.path.dtype)[6:]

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
        else:
            self.dtype = str(self.correction.dtype)[6:]
            self.torch_device = self.correction.device
            self.device = self.torch_device.type
            _check_cuda_available(self.device)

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
        self.length = corr_shape[-1]
        expected_shape = (*path_data.batch_shape, segments, self.length)
        if corr_shape not in ((self.length,), (segments, self.length), expected_shape):
            raise ValueError(
                "correction shape must be (C,), (path.shape[-2] - 1, C), or " +
                str(expected_shape) + " for path shape " + str(tuple(path_data.path.shape))
            )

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
    def __init__(self, path_list, time_aug, lead_lag, path_names, check_batch=True):
        self.data = [PathInputHandler(p, time_aug, lead_lag, n) for p, n in zip(path_list, path_names)]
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
        self.dimension = self.data[0].dimension

        if check_batch:
            self.batch_shape = self.data[0].batch_shape
            self.batch_size = self.data[0].batch_size

class ScalarInputHandler:
    """
    Handle input which is (shaped like) a scalar or a batch of scalars
    """
    def __init__(self, data_, is_batch = False, data_name = "scalars"):
        check_type_multiple(data_, data_name, (np.ndarray, torch.Tensor))
        self.data = ensure_contiguous_storage(data_)
        check_dtype(self.data, data_name)

        self.batch_shape = tuple(self.data.shape) if is_batch else ()
        self.batch_size = prod(self.batch_shape) if self.batch_shape else 1

        if isinstance(self.data, np.ndarray):
            self.type_ = "numpy"
            self.dtype = str(self.data.dtype)
        else:
            self.type_ = "torch"
            self.dtype = str(self.data.dtype)[6:]

        self.torch_device = self.data.device if self.type_ == "torch" else None
        self.device = self.torch_device.type if self.type_ == "torch" else "cpu"
        _check_cuda_available(self.device)
