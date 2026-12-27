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
from typing import Union, Optional
from ctypes import POINTER, cast
import warnings

import numpy as np
import torch

from ..sig.transform_path import transform_path
from .._core.param_checks import (
    check_type, parse_dyadic_order, dyadic_grid_length, check_n_jobs,
    should_check_cuda_warnings,
)
from .._core.error_codes import err_msg
from .._core.dtypes import DTYPES
from ..load_siglib import (
    CPSIG_SIG_KERNEL_POLY,
    CPSIG_SIG_KERNEL,
    CPSIG_SIG_KERNEL_PATHS,
    CUSIG_SIG_KERNEL_POLY,
    CUSIG_SIG_KERNEL,
    CUSIG_SIG_KERNEL_PATHS,
)
from .._core.data_handlers import MultiplePathInputHandler, ScalarOutputHandler, GridOutputHandler, call_cuda
from .static_kernels import StaticKernel, LinearKernel, ScaledLinearKernel, RBFKernel, Context


def _ensure_3d(t):
    """Ensure a path tensor is exactly 3D (batch, length, dim)."""
    if t.ndim == 2:
        return t.reshape(1, t.shape[-2], t.shape[-1])
    if t.ndim > 3:
        return t.reshape(-1, t.shape[-2], t.shape[-1])
    return t


def _validate_gram_tensor(gram, data):
    """Validate a StaticKernel output tensor and ensure C-contiguous layout."""
    if not isinstance(gram, torch.Tensor):
        raise TypeError("static_kernel must return a torch.Tensor, got " + type(gram).__name__)
    expected_dtype = torch.float32 if data.dtype == "float32" else torch.float64
    if gram.dtype != expected_dtype:
        raise ValueError(
            f"static_kernel returned dtype {gram.dtype}, expected {expected_dtype}"
        )
    expected_device = data.torch_device if data.torch_device is not None else torch.device("cpu")
    if gram.device != expected_device:
        raise ValueError(
            f"static_kernel returned tensor on device {gram.device}, expected {expected_device}"
        )
    expected_shape = (data.batch_size, max(data.length[0] - 1, 0), max(data.length[1] - 1, 0))
    if tuple(gram.shape) != expected_shape:
        raise ValueError(
            f"static_kernel returned shape {tuple(gram.shape)}, expected {expected_shape}"
        )
    return gram.contiguous()


_NORMALIZE_WARNING = (
    "encountered non-positive K(x,x)*K(y,y). "
    "This indicates the PDE solver has not converged. Increase the solver order, "
    "scale down your paths, or use a bounded static kernel (e.g., RBFKernel). "
    "Affected entries will be set to NaN."
)

_NON_FINITE_WARNING = (
    "sig_kernel produced NaN or Inf values. This is typically caused by "
    "paths with large increments, leading to numerical overflow in the "
    "PDE solver. Consider normalizing your paths or using a static kernel "
    "(e.g., pysiglib.RBFKernel) to bound the inner products."
)

_SIG_KERNEL_METHODS = ("finite_difference", "polynomial")


def _parse_sig_kernel_method(method, dyadic_order, order, return_grid):
    check_type(method, "method", str)
    if method not in _SIG_KERNEL_METHODS:
        raise ValueError("method must be one of " + ", ".join(_SIG_KERNEL_METHODS))

    if method == "finite_difference":
        if dyadic_order is None:
            raise ValueError("dyadic_order is required when method='finite_difference'")
        if order is not None:
            raise ValueError("order is not supported when method='finite_difference'")
        return parse_dyadic_order(dyadic_order)

    if dyadic_order is not None:
        raise ValueError("dyadic_order is not supported when method='" + method + "'")
    if order is None:
        raise ValueError("order is required when method='" + method + "'")
    if type(order) is not int:
        raise TypeError("order must be of type int")
    if order < 2 or order > 64:
        raise ValueError("order must be between 2 and 64")
    return 0, 0


def _safe_normalize(result, k1, k2, func_name, stacklevel=2):
    """Normalize kernel values by sqrt(K(x,x)*K(y,y)), setting NaN where denom <= 0."""
    denom = k1 * k2
    if isinstance(result, np.ndarray):
        bad = denom <= 0
        if np.any(bad):
            warnings.warn(func_name + ": " + _NORMALIZE_WARNING, RuntimeWarning, stacklevel=stacklevel + 1)
        return np.where(bad, np.nan, result / np.sqrt(np.maximum(denom, 1e-30)))
    bad = denom <= 0
    if should_check_cuda_warnings(bad) and bad.any():
        warnings.warn(func_name + ": " + _NORMALIZE_WARNING, RuntimeWarning, stacklevel=stacklevel + 1)
    safe = torch.sqrt(torch.clamp(denom, min=1e-30))
    return torch.where(bad, float('nan'), result / safe)


_AUTO_GRAM_BUDGET_BYTES = 128 << 20


def _builtin_static_kernel_spec(static_kernel):
    """Return (kernel_type, kernel_param) for fused built-in static kernels, or None."""
    if static_kernel is None or type(static_kernel) is LinearKernel:
        return 0, 1.0
    if type(static_kernel) is ScaledLinearKernel:
        return 0, float(static_kernel._scale_sq)
    if type(static_kernel) is RBFKernel:
        return 1, float(static_kernel._one_over_sigma)
    return None


def _use_fused_sig_kernel_paths(device, dimension, do1, do2, is_gram, dtype_str, k_type):
    if device == "cpu":
        return True
    if device != "cuda" or do1 != do2 or do1 > 2:
        return False
    is_f32 = (dtype_str == "float32")
    if is_gram:
        if k_type == 1:
            return dimension <= (16 if is_f32 else 12)
        return dimension <= (24 if is_f32 else 16)
    if k_type == 1:
        return dimension <= (16 if is_f32 else 4)
    return dimension <= (16 if is_f32 else 12)


def _auto_gram_chunk_size(max_batch, batch1, batch2, gl1, gl2, l1, l2, dtype, need_grid):
    """Compute a pair chunk size for gram fallbacks, capping peak temporary memory."""
    if max_batch != -1:
        return max_batch * max_batch
    elem_bytes = 4 if dtype == "float32" else 8
    gram_bytes = max(l1 - 1, 1) * max(l2 - 1, 1) * elem_bytes
    grid_bytes = (gl1 * gl2 * elem_bytes) if need_grid else 0
    per_pair = max(1, 2 * gram_bytes + grid_bytes)
    chunk = max(1, _AUTO_GRAM_BUDGET_BYTES // per_pair)
    return min(chunk, max(1, batch1 * batch2))


def _has_non_finite(arr):
    if isinstance(arr, np.ndarray):
        return not np.isfinite(arr).all()
    if arr.device.type == "cpu":
        return not np.isfinite(arr.detach().numpy()).all()
    if not should_check_cuda_warnings(arr):
        return False
    return not torch.isfinite(arr).all().item()


def _has_negative(arr):
    if isinstance(arr, np.ndarray):
        return bool((arr < 0).any())
    if arr.device.type == "cpu":
        return bool((arr.detach().numpy() < 0).any())
    if not should_check_cuda_warnings(arr):
        return False
    return (arr < 0).any().item()


def _array_ptr(arr, dtype_str):
    if isinstance(arr, np.ndarray):
        return arr.ctypes.data_as(POINTER(DTYPES[dtype_str]))
    return cast(arr.data_ptr(), POINTER(DTYPES[dtype_str]))


def _alloc_array(shape, dtype_str, type_, device="cpu", zero=False):
    if type_ == "numpy":
        dt = np.float32 if dtype_str == "float32" else np.float64
        return np.zeros(shape, dtype=dt) if zero else np.empty(shape, dtype=dt)
    dt = torch.float32 if dtype_str == "float32" else torch.float64
    return torch.zeros(shape, dtype=dt, device=device) if zero else torch.empty(shape, dtype=dt, device=device)


def _maybe_transform_pair(p1, p2, symmetric, time_aug, lead_lag, end_time, n_jobs):
    if not (time_aug or lead_lag):
        return p1, p2
    p1_t = transform_path(p1, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)
    p2_t = p1_t if symmetric else transform_path(p2, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)
    return p1_t, p2_t


def _warn_if_non_finite(arr, stacklevel=2):
    has_bad = _has_non_finite(arr)
    if has_bad:
        warnings.warn(_NON_FINITE_WARNING, RuntimeWarning, stacklevel=stacklevel + 1)
    return has_bad


def _should_save_kernel_grid(path1, path2, dyadic_order, static_kernel, lead_lag, time_aug=False):
    if not (isinstance(path1, torch.Tensor) and isinstance(path2, torch.Tensor) and path1.ndim >= 2 and path2.ndim >= 2):
        return False
    spec = _builtin_static_kernel_spec(static_kernel)
    try:
        do1, do2 = parse_dyadic_order(dyadic_order)
        if spec is not None:
            eff_dim = (2 if lead_lag else 1) * path1.shape[-1] + (1 if time_aug else 0)
            dtype_str = str(path1.dtype)[6:]
            if _use_fused_sig_kernel_paths(path1.device.type, eff_dim, do1, do2, False, dtype_str, spec[0]):
                return False
        l1 = (2 * path1.shape[-2] - 1) if lead_lag else path1.shape[-2]
        l2 = (2 * path2.shape[-2] - 1) if lead_lag else path2.shape[-2]
        bsz = path1.numel() // max(1, path1.shape[-2] * path1.shape[-1])
        return bsz * dyadic_grid_length(l1, do1) * dyadic_grid_length(l2, do2) * path1.element_size() <= _AUTO_GRAM_BUDGET_BYTES
    except Exception:
        return False

def sig_kernel(
        path1 : Union[np.ndarray, torch.Tensor],
        path2 : Union[np.ndarray, torch.Tensor],
        *,
        method : str = "finite_difference",
        dyadic_order : Optional[Union[int, tuple]] = None,
        order : Optional[int] = None,
        static_kernel : Optional[StaticKernel] = None,
        time_aug : bool = False,
        lead_lag : bool = False,
        end_time : float = 1.,
        n_jobs : int = 1,
        return_grid: bool = False,
        normalize : bool = False,
        _return_state : bool = False
) -> Union[np.ndarray, torch.Tensor]:
    """
    Computes a single signature kernel or a batch of signature kernels.
    The signature kernel of two :math:`d`-dimensional paths :math:`x,y`
    is defined as

    .. math::

        k_{x,y}(s,t) := \\left< S(x)_{[0,s]}, S(y)_{[0, t]} \\right>_{T((\\mathbb{R}^d))}

    where the inner product is defined as

    .. math::

        \\left< A, B \\right> := \\sum_{k=0}^{\\infty} \\left< A_k, B_k \\right>_{\\left(\\mathbb{R}^d\\right)^{\\otimes k}}
    .. math::

        \\left< u, v \\right>_{\\left(\\mathbb{R}^d\\right)^{\\otimes k}} := \\prod_{i=1}^k \\left< u_i, v_i \\right>_{\\mathbb{R}^d}.

    Optionally, a static kernel can be specified. For details, see the documentation on
    :doc:`static kernels </pages/signature_kernels/static_kernels>`.

    :param path1: The first underlying path or batch of paths, of shape
        ``(..., length_1, dimension)``.
    :type path1: numpy.ndarray | torch.Tensor
    :param path2: The second underlying path or batch of paths, of shape
        ``(..., length_2, dimension)``. Leading batch dimensions must match those of
        ``path1``.
    :type path2: numpy.ndarray | torch.Tensor
    :param dyadic_order: (``method="finite_difference"`` only) If set to a positive integer :math:`\\lambda`, will refine the
        paths by a factor of :math:`2^\\lambda`. If set to a tuple of positive integers
        :math:`(\\lambda_1, \\lambda_2)`, will refine the first path by :math:`2^{\\lambda_1}`
        and the second path by :math:`2^{\\lambda_2}`.
    :type dyadic_order: None | int | tuple
    :param method: Solver method. Must be ``"finite_difference"`` or ``"polynomial"``.
    :type method: str
    :param order: (``method="polynomial"`` only) Highest retained polynomial degree. Must be
        between 2 and 64. Unsupported for finite differences.
    :type order: None | int
    :param static_kernel: Static kernel. If ``None`` (default), the linear kernel will be used.
        For details, see the documentation on :doc:`static kernels </pages/signature_kernels/static_kernels>`.
    :type static_kernel: None | pysiglib.StaticKernel
    :param time_aug: If set to True, will compute the signature of the time-augmented path, :math:`\\hat{x}_t := (x_t, t)`,
        defined as the original path with time, :math:`t`, appended as the last channel. This channel spans :math:`[0, t_L]`,
        where :math:`t_L` is given by the parameter ``end_time``.
    :type time_aug: bool
    :param lead_lag: If set to True, will compute the signature of the path after applying the lead-lag transformation.
    :type lead_lag: bool
    :param end_time: End time for time-augmentation, :math:`t_L`.
    :type end_time: float
    :param n_jobs: (Only applicable to CPU computation) Number of threads to run in parallel.
        If n_jobs = 1, the computation is run serially. If set to -1, all available threads
        are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example
        if n_jobs = -2, all threads but one are used.
    :type n_jobs: int
    :param return_grid: If ``True``, returns the entire PDE grid. Finite differences
        return the dyadically refined grid, while the polynomial method returns one
        value per vertex of each transformed path.
    :type return_grid: bool
    :param normalize: If ``True``, normalizes the signature kernel so that :math:`k(x, x) = 1`
        by dividing by :math:`\\sqrt{k(x, x) \\cdot k(y, y)}`. Cannot be used with ``return_grid=True``.
    :type normalize: bool
    :return: Single signature kernel or batch of signature kernels
    :rtype: numpy.ndarray | torch.Tensor

    Example:
    ---------

    .. code-block:: python

        import torch
        import pysiglib

        path1 = torch.rand((10, 100, 5))
        path2 = torch.rand((10, 100, 5))
        k = pysiglib.sig_kernel(path1, path2, dyadic_order=2)
        print(k)

    .. code-block:: python

        # Using an RBF static kernel with time augmentation
        import torch
        import pysiglib

        path1 = torch.rand((10, 100, 5))
        path2 = torch.rand((10, 100, 5))
        rbf = pysiglib.RBFKernel(sigma=1.0)
        k = pysiglib.sig_kernel(
            path1, path2,
            dyadic_order=2,
            static_kernel=rbf,
            time_aug=True,
        )
        print(k)

    .. code-block:: python

        # Asymmetric dyadic orders and returning the PDE grid
        import torch
        import pysiglib

        path1 = torch.rand((100, 5))
        path2 = torch.rand((80, 5))
        grid = pysiglib.sig_kernel(
            path1, path2,
            dyadic_order=(2, 3),
            return_grid=True,
        )
        print(grid.shape)

    """
    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_n_jobs(n_jobs)
    dyadic_order_1, dyadic_order_2 = _parse_sig_kernel_method(
        method, dyadic_order, order, return_grid)
    if normalize and return_grid:
        raise ValueError("normalize=True cannot be used with return_grid=True")
    if _return_state and method != "polynomial":
        raise ValueError("_return_state is only supported for method='polynomial'")
    if _return_state and normalize:
        raise ValueError("_return_state cannot be used with normalize=True")

    if time_aug or lead_lag:
        path1 = transform_path(path1, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)
        path2 = transform_path(path2, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)

    data = MultiplePathInputHandler([path1, path2], False, False, 0., ["path1", "path2"])


    if not return_grid:
        result = ScalarOutputHandler(data)
    else:
        dyadic_len_1 = dyadic_grid_length(data.length[0], dyadic_order_1)
        dyadic_len_2 = dyadic_grid_length(data.length[1], dyadic_order_2)
        result = GridOutputHandler(dyadic_len_1, dyadic_len_2, data)

    if data.batch_size == 0:
        if _return_state:
            state = torch.as_tensor(data.path[0]).new_empty(
                (0, data.length[0] - 1, data.length[1] - 1, 2, order + 1))
            return result.data, state
        return result.data

    if static_kernel is not None and not isinstance(static_kernel, StaticKernel):
        raise ValueError("kernel must be a child class of pysiglib.StaticKernel")

    builtin_spec = (
        _builtin_static_kernel_spec(static_kernel)
        if method == "finite_difference" and not return_grid
        else None
    )
    if builtin_spec is not None and not _use_fused_sig_kernel_paths(
        data.device, data.dimension, dyadic_order_1, dyadic_order_2, False, data.dtype, builtin_spec[0]
    ):
        builtin_spec = None

    if builtin_spec is not None:
        k_type, k_param = builtin_spec
        if data.device == "cpu":
            err_code = CPSIG_SIG_KERNEL_PATHS[data.dtype](
                data.data[0].data_ptr, data.data[1].data_ptr, result.data_ptr,
                data.batch_size, data.batch_size, False, False,
                data.dimension, data.length[0], data.length[1],
                dyadic_order_1, dyadic_order_2, k_type, k_param, n_jobs)
        else:
            err_code = call_cuda(
                CUSIG_SIG_KERNEL_PATHS[data.dtype], data.torch_device,
                data.data[0].data_ptr, data.data[1].data_ptr, result.data_ptr,
                data.batch_size, data.batch_size, False, False,
                data.dimension, data.length[0], data.length[1],
                dyadic_order_1, dyadic_order_2, k_type, k_param)
    else:
        torch_path1 = _ensure_3d(torch.as_tensor(data.path[0]))
        torch_path2 = _ensure_3d(torch.as_tensor(data.path[1]))

        ctx = Context()
        sk = LinearKernel() if static_kernel is None else static_kernel
        gram = _validate_gram_tensor(sk(ctx, torch_path1, torch_path2), data)
        gram_ptr = cast(gram.data_ptr(), POINTER(DTYPES[data.dtype]))

        if method == "polynomial":
            state = gram.new_empty(
                (data.batch_size, data.length[0] - 1, data.length[1] - 1, 2, order + 1)
            ) if _return_state else None
            state_ptr = None if state is None else cast(
                state.data_ptr(), POINTER(DTYPES[data.dtype]))

        if method == "polynomial" and data.device == "cpu":
            err_code = CPSIG_SIG_KERNEL_POLY[data.dtype](
                gram_ptr, result.data_ptr, state_ptr, data.batch_size, data.dimension,
                data.length[0], data.length[1], order, return_grid, n_jobs)
        elif method == "polynomial":
            err_code = call_cuda(
                CUSIG_SIG_KERNEL_POLY[data.dtype], data.torch_device,
                gram_ptr, result.data_ptr, state_ptr, data.batch_size, data.dimension,
                data.length[0], data.length[1], order, return_grid)
        elif data.device == "cpu":
            err_code = CPSIG_SIG_KERNEL[data.dtype](
                gram_ptr, result.data_ptr, data.batch_size, data.dimension,
                data.length[0], data.length[1],
                dyadic_order_1, dyadic_order_2, return_grid, n_jobs)
        else:
            err_code = call_cuda(
                CUSIG_SIG_KERNEL[data.dtype], data.torch_device,
                gram_ptr, result.data_ptr, data.batch_size, data.dimension,
                data.length[0], data.length[1],
                dyadic_order_1, dyadic_order_2, return_grid)
    if err_code:
        raise RuntimeError(
            "Error in pysiglib.sig_kernel: "
            + err_msg(err_code, result.device))

    has_bad = _warn_if_non_finite(result.data, stacklevel=2)

    if path1 is path2 and not has_bad and not return_grid:
        if _has_negative(result.data):
            warnings.warn(
                "sig_kernel produced negative K(X, X) values."
                "This is typically caused by PDE-solver instability at large "
                "dyadic_order or large path increments. Consider reducing "
                "dyadic_order, scaling paths down, or using a bounded static "
                "kernel (e.g., pysiglib.RBFKernel).",
                RuntimeWarning,
                stacklevel=2
            )

    if normalize:
        k1 = sig_kernel(path1, path1, dyadic_order=dyadic_order, method=method, order=order,
                        static_kernel=static_kernel, n_jobs=n_jobs)
        k2 = sig_kernel(path2, path2, dyadic_order=dyadic_order, method=method, order=order,
                        static_kernel=static_kernel, n_jobs=n_jobs)
        result.data = _safe_normalize(result.data, k1, k2, "sig_kernel(normalize=True)")

    if _return_state:
        return result.data, state
    return result.data


def sig_kernel_gram(
        path1 : Union[np.ndarray, torch.Tensor],
        path2 : Union[np.ndarray, torch.Tensor],
        *,
        method : str = "finite_difference",
        dyadic_order : Optional[Union[int, tuple]] = None,
        order : Optional[int] = None,
        static_kernel : Optional[StaticKernel] = None,
        time_aug : bool = False,
        lead_lag : bool = False,
        end_time : float = 1.,
        n_jobs : int = 1,
        max_batch : int = -1,
        return_grid : bool = False,
        normalize : bool = False
) -> Union[np.ndarray, torch.Tensor]:
    """
    Given batches of paths :math:`\\{x_i\\}_{i=1}^{B_1}` and :math:`\\{y_j\\}_{j=1}^{B_2}`, computes the gram matrix of signature kernels

    .. math::

        G = (k_{x_i, y_j})_{i = 1, j = 1}^{B_1, B_2}.

    The signature kernel of two :math:`d`-dimensional paths :math:`x,y`
    is defined as

    .. math::

        k_{x,y}(s,t) := \\left< S(x)_{[0,s]}, S(y)_{[0, t]} \\right>_{T((\\mathbb{R}^d))}

    where the inner product is defined as

    .. math::

        \\left< A, B \\right> := \\sum_{k=0}^{\\infty} \\left< A_k, B_k \\right>_{\\left(\\mathbb{R}^d\\right)^{\\otimes k}}
    .. math::

        \\left< u, v \\right>_{\\left(\\mathbb{R}^d\\right)^{\\otimes k}} := \\prod_{i=1}^k \\left< u_i, v_i \\right>_{\\mathbb{R}^d}.

    Optionally, a static kernel can be specified. For details, see the documentation on
    :doc:`static kernels </pages/signature_kernels/static_kernels>`.

    :param path1: A path or batch of paths, of shape ``(*batch_shape_1, length_1, dimension)``.
    :type path1: numpy.ndarray | torch.Tensor
    :param path2: A path or batch of paths, of shape ``(*batch_shape_2, length_2, dimension)``.
        Independent of ``path1``'s batch shape.
    :type path2: numpy.ndarray | torch.Tensor
    :param dyadic_order: (``method="finite_difference"`` only) If set to a positive integer :math:`\\lambda`, will refine the
        paths by a factor of :math:`2^\\lambda`. If set to a tuple of positive integers
        :math:`(\\lambda_1, \\lambda_2)`, will refine the first path by :math:`2^{\\lambda_1}`
        and the second path by :math:`2^{\\lambda_2}`.
    :type dyadic_order: None | int | tuple
    :param method: Solver method. Must be ``"finite_difference"`` or ``"polynomial"``.
    :type method: str
    :param order: (``method="polynomial"`` only) Highest retained polynomial degree. Must be
        between 2 and 64. Unsupported for finite differences.
    :type order: None | int
    :param static_kernel: Static kernel. If ``None`` (default), the linear kernel will be used.
        For details, see the documentation on :doc:`static kernels </pages/signature_kernels/static_kernels>`.
    :type static_kernel: None | pysiglib.StaticKernel
    :param time_aug: If set to True, will compute the signature of the time-augmented path, :math:`\\hat{x}_t := (x_t, t)`,
        defined as the original path with time, :math:`t`, appended as the last channel. This channel spans :math:`[0, t_L]`,
        where :math:`t_L` is given by the parameter ``end_time``.
    :type time_aug: bool
    :param lead_lag: If set to True, will compute the signature of the path after applying the lead-lag transformation.
    :type lead_lag: bool
    :param end_time: End time for time-augmentation, :math:`t_L`.
    :type end_time: float
    :param n_jobs: (Only applicable to CPU computation) Number of threads to run in parallel.
        If n_jobs = 1, the computation is run serially. If set to -1, all available threads
        are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example
        if n_jobs = -2, all threads but one are used.
    :type n_jobs: int
    :param max_batch: Maximum batch size to run in parallel. In the JAX API, this bounds
        the number of path pairs passed to each solver invocation. If the computation is
        failing due to insufficient memory, this parameter should be decreased.
        If set to -1, no explicit batch limit is applied.
    :type max_batch: int
    :param return_grid: If ``True``, returns the entire PDE grid. Finite differences
        return the dyadically refined grid, while the polynomial method returns one
        value per vertex of each transformed path.
    :type return_grid: bool
    :param normalize: If ``True``, normalizes the gram matrix so that :math:`K(x, x) = 1` by
        dividing each entry by :math:`\\sqrt{K(x_i, x_i) \\cdot K(y_j, y_j)}`. Cannot be used with ``return_grid=True``.
    :type normalize: bool
    :return: Gram matrix of signature kernels, of shape ``(*batch_shape_1, *batch_shape_2)``.
        With ``return_grid=True``, the final two dimensions are the dyadically refined
        grid lengths for finite differences, or the transformed path vertex lengths for
        the polynomial method.
    :rtype: numpy.ndarray | torch.Tensor

    .. note::

        When called via ``pysiglib.torch_api``, the default behaviour is to reconstruct the
        PDE grids during backpropagation. This is done to avoid memory allocation issues for large batch sizes.

    Example:
    ---------

    .. code-block:: python

        import torch
        import pysiglib

        path1 = torch.rand((10, 100, 5))
        path2 = torch.rand((8, 100, 5))
        gram = pysiglib.sig_kernel_gram(path1, path2, dyadic_order=2)
        print(gram.shape) # gram has shape (10, 8)
        print(gram)

    .. code-block:: python

        # Gram matrix with a static kernel
        import torch
        import pysiglib

        path1 = torch.rand((10, 100, 5))
        path2 = torch.rand((8, 100, 5))
        rbf = pysiglib.RBFKernel(sigma=0.5)
        gram = pysiglib.sig_kernel_gram(
            path1, path2,
            dyadic_order=2,
            static_kernel=rbf,
            time_aug=True,
            lead_lag=True,
            max_batch=4,
        )
        print(gram.shape)

    .. code-block:: python

        # Multi-dim batches: leading dims are flattened and the result has shape
        # (*batch_shape_1, *batch_shape_2)
        import torch
        import pysiglib

        path1 = torch.rand((4, 10, 100, 5))  # batch_shape_1 = (4, 10)
        path2 = torch.rand((8, 100, 5))      # batch_shape_2 = (8,)
        gram = pysiglib.sig_kernel_gram(path1, path2, dyadic_order=2)
        print(gram.shape)  # gram has shape (4, 10, 8)

    """
    # We use sig_kernel for simplicity, rather than directly calling
    # the cpp function.
    # There is clearly more overhead here than is necessary, but it
    # shouldn't be significant for large computations.

    symmetric = path1 is path2

    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_type(max_batch, "max_batch", int)
    check_n_jobs(n_jobs)
    do1, do2 = _parse_sig_kernel_method(method, dyadic_order, order, return_grid)
    if max_batch == 0 or max_batch < -1:
        raise ValueError("max_batch must be a positive integer or -1")
    if normalize and return_grid:
        raise ValueError("normalize=True cannot be used with return_grid=True")

    if static_kernel is not None and not isinstance(static_kernel, StaticKernel):
        raise ValueError("kernel must be a child class of pysiglib.StaticKernel")

    batch_shape_1 = tuple(path1.shape[:-2])
    batch_shape_2 = batch_shape_1 if symmetric else tuple(path2.shape[:-2])

    path1 = _ensure_3d(path1)
    path2 = path1 if symmetric else _ensure_3d(path2)

    data = MultiplePathInputHandler([path1, path2], time_aug, lead_lag, end_time, ["path1", "path2"], False)

    batch1 = data.data[0].batch_size
    batch2 = data.data[1].batch_size
    out_shape = batch_shape_1 + batch_shape_2

    if method == "finite_difference" and not return_grid:
        builtin_spec = _builtin_static_kernel_spec(static_kernel)
        if builtin_spec is not None and _use_fused_sig_kernel_paths(
            data.device, data.dimension, do1, do2, True, data.dtype, builtin_spec[0]
        ):
            k_type, k_param = builtin_spec
            out_dev = data.path[0].device if data.type_ == "torch" else "cpu"
            res = _alloc_array((batch1, batch2), data.dtype, data.type_, device=out_dev)
            if batch1 > 0 and batch2 > 0:
                p1_arr, p2_arr = _maybe_transform_pair(
                    data.path[0], data.path[1], symmetric, time_aug, lead_lag, end_time, n_jobs)
                if data.device == "cpu":
                    err_code = CPSIG_SIG_KERNEL_PATHS[data.dtype](
                        _array_ptr(p1_arr, data.dtype), _array_ptr(p2_arr, data.dtype),
                        _array_ptr(res, data.dtype), batch1, batch2, True, (symmetric and do1 == do2),
                        p1_arr.shape[-1], p1_arr.shape[-2], p2_arr.shape[-2],
                        do1, do2, k_type, k_param, n_jobs)
                else:
                    err_code = call_cuda(
                        CUSIG_SIG_KERNEL_PATHS[data.dtype], data.torch_device,
                        _array_ptr(p1_arr, data.dtype), _array_ptr(p2_arr, data.dtype),
                        _array_ptr(res, data.dtype), batch1, batch2, True, (symmetric and do1 == do2),
                        p1_arr.shape[-1], p1_arr.shape[-2], p2_arr.shape[-2],
                        do1, do2, k_type, k_param)
                if err_code:
                    raise RuntimeError("Error in pysiglib.sig_kernel_gram: " + err_msg(err_code, data.device))
                _warn_if_non_finite(res, stacklevel=2)
                if normalize:
                    d1 = sig_kernel(p1_arr, p1_arr, dyadic_order=dyadic_order, method=method,
                                    static_kernel=static_kernel, n_jobs=n_jobs)
                    d2 = d1 if symmetric else sig_kernel(
                        p2_arr, p2_arr, dyadic_order=dyadic_order, method=method,
                        static_kernel=static_kernel, n_jobs=n_jobs)
                    res = _safe_normalize(res, d1[:, None], d2[None, :], "sig_kernel_gram(normalize=True)")
            return res.reshape(out_shape) if out_shape else res.squeeze()

    # Use torch for fallback paths (large-dimension CUDA, return_grid=True, polynomial, custom static kernels)
    path1 = torch.as_tensor(data.path[0])
    path2 = torch.as_tensor(data.path[1])

    gl1 = dyadic_grid_length(data.length[0], do1) if method == "finite_difference" else data.length[0]
    gl2 = dyadic_grid_length(data.length[1], do2) if method == "finite_difference" else data.length[1]

    ####################################
    # Now run computation in batches
    ####################################

    if symmetric:
        # Symmetric case: only compute upper triangle pairs, mirror to lower.
        # When dyadic orders differ, K(x_i, x_j) != K(x_j, x_i) so fall through.
        if do1 != do2:
            symmetric = False

    if symmetric:
        idx_i, idx_j = torch.triu_indices(batch1, batch1, device=path1.device)
        src1, src2 = path1, path1
    else:
        idx_i = torch.arange(batch1, device=path1.device).repeat_interleave(batch2)
        idx_j = torch.arange(batch2, device=path2.device).repeat(batch1)
        src1, src2 = path1, path2

    if return_grid:
        res = torch.empty(batch1, batch2, gl1, gl2, dtype=path1.dtype, device=path1.device)
    else:
        res = torch.empty(batch1, batch2, dtype=path1.dtype, device=path1.device)

    chunk_size = _auto_gram_chunk_size(
        max_batch, batch1, batch2, gl1, gl2, data.length[0], data.length[1], data.dtype, return_grid)
    for start in range(0, idx_i.shape[0], chunk_size):
        end = min(start + chunk_size, idx_i.shape[0])
        ci = idx_i[start:end]
        cj = idx_j[start:end]

        k = sig_kernel(src1[ci], src2[cj], dyadic_order=dyadic_order, method=method, order=order,
                       static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
                       end_time=end_time, n_jobs=n_jobs, return_grid=return_grid)
        res[ci, cj] = k

        if symmetric:
            off = ci != cj
            if off.any():
                k_mirror = k[off]
                if return_grid:
                    k_mirror = k_mirror.transpose(-2, -1)
                res[cj[off], ci[off]] = k_mirror

    if normalize:
        d1 = sig_kernel(path1, path1, dyadic_order=dyadic_order, method=method, order=order,
                        static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
                        end_time=end_time, n_jobs=n_jobs)
        d2 = sig_kernel(path2, path2, dyadic_order=dyadic_order, method=method, order=order,
                        static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
                        end_time=end_time, n_jobs=n_jobs) if not symmetric else d1
        res = _safe_normalize(res, d1.unsqueeze(1), d2.unsqueeze(0), "sig_kernel_gram(normalize=True)")

    if return_grid:
        out_shape = out_shape + (res.shape[-2], res.shape[-1])
    res = res.reshape(out_shape) if out_shape else res.squeeze()

    if data.type_ == "numpy":
        return res.numpy()
    return res
