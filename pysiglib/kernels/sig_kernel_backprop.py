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

from typing import Union, Tuple, Optional
from ctypes import POINTER, cast
from math import prod

import numpy as np
import torch

from ..sig.transform_path import transform_path
from ..sig.transform_path_backprop import transform_path_backprop
from .sig_kernel import (
    sig_kernel, _ensure_3d, _validate_gram_tensor, _parse_sig_kernel_method,
    _builtin_static_kernel_spec, _use_fused_sig_kernel_paths,
    _auto_gram_chunk_size, _array_ptr, _alloc_array, _maybe_transform_pair,
)
from .._core.param_checks import check_type, check_n_jobs, dyadic_grid_length
from .._core.error_codes import err_msg
from .._core.dtypes import DTYPES
from ..load_siglib import (
    CPSIG_SIG_KERNEL,
    CPSIG_SIG_KERNEL_POLY_BACKPROP,
    CPSIG_SIG_KERNEL_BACKPROP,
    CPSIG_SIG_KERNEL_PATHS_BACKPROP,
    CUSIG_SIG_KERNEL,
    CUSIG_SIG_KERNEL_POLY_BACKPROP,
    CUSIG_SIG_KERNEL_BACKPROP,
    CUSIG_SIG_KERNEL_PATHS_BACKPROP,
)
from .._core.data_handlers import (
    MultiplePathInputHandler, ScalarInputHandler, GridOutputHandler,
    PathInputHandler, PathOutputHandler, check_handlers_compatible, call_cuda,
)
from .static_kernels import StaticKernel, LinearKernel, Context

def _fused_sig_kernel_paths_backprop(
        p1_arr, p2_arr, derivs_ptr, batch1, batch2, is_gram, symmetric,
        do1, do2, k_type, k_param, dtype_str, type_, device,
        left_deriv, right_deriv, time_aug, lead_lag, end_time, n_jobs, func_name
):
    out_dev = p1_arr.device if type_ == "torch" else "cpu"
    ld = _alloc_array(p1_arr.shape, dtype_str, type_, device=out_dev) if left_deriv else None
    rd = _alloc_array(p2_arr.shape, dtype_str, type_, device=out_dev) if right_deriv else None
    if device == "cpu":
        err_code = CPSIG_SIG_KERNEL_PATHS_BACKPROP[dtype_str](
            _array_ptr(p1_arr, dtype_str), _array_ptr(p2_arr, dtype_str), derivs_ptr,
            _array_ptr(ld, dtype_str) if left_deriv else None,
            _array_ptr(rd, dtype_str) if right_deriv else None,
            batch1, batch2, is_gram, symmetric,
            p1_arr.shape[-1], p1_arr.shape[-2], p2_arr.shape[-2],
            do1, do2, k_type, k_param, n_jobs)
    else:
        err_code = call_cuda(
            CUSIG_SIG_KERNEL_PATHS_BACKPROP[dtype_str], out_dev,
            _array_ptr(p1_arr, dtype_str), _array_ptr(p2_arr, dtype_str), derivs_ptr,
            _array_ptr(ld, dtype_str) if left_deriv else None,
            _array_ptr(rd, dtype_str) if right_deriv else None,
            batch1, batch2, is_gram, symmetric,
            p1_arr.shape[-1], p1_arr.shape[-2], p2_arr.shape[-2],
            do1, do2, k_type, k_param)
    if err_code:
        raise RuntimeError("Error in pysiglib." + func_name + ": " + err_msg(err_code, device))
    if lead_lag or time_aug:
        ld = transform_path_backprop(ld, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs) if left_deriv else None
        rd = transform_path_backprop(rd, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs) if right_deriv else None
    return ld, rd


def gram_deriv(
        derivs_data,
        data,
        gram : Union[np.ndarray, torch.Tensor],
        k_grid_data : Union[np.ndarray, torch.Tensor],
        dyadic_order_1,
        dyadic_order_2,
        return_grid : bool = False,
        n_jobs : int = 1,
        method : str = "finite_difference",
        order : Optional[int] = None,
        state : Optional[torch.Tensor] = None
) -> Union[np.ndarray, torch.Tensor]:

    result = GridOutputHandler(data.length[0] - 1, data.length[1] - 1, derivs_data) #Derivatives with respect to gram matrix
    gram = gram.contiguous()
    gram_ptr = cast(gram.data_ptr(), POINTER(DTYPES[data.dtype]))

    if method == "polynomial":
        state_ptr = None if state is None else cast(state.data_ptr(), POINTER(DTYPES[data.dtype]))
        if data.device == "cpu":
            err_code = CPSIG_SIG_KERNEL_POLY_BACKPROP[data.dtype](
                gram_ptr, result.data_ptr, derivs_data.data_ptr, state_ptr,
                data.batch_size, data.dimension, data.length[0], data.length[1],
                order, return_grid, n_jobs)
        else:
            err_code = call_cuda(
                CUSIG_SIG_KERNEL_POLY_BACKPROP[data.dtype], data.torch_device,
                gram_ptr, result.data_ptr, derivs_data.data_ptr, state_ptr,
                data.batch_size, data.dimension, data.length[0], data.length[1],
                order, return_grid)
    elif data.device == "cpu":
        err_code = CPSIG_SIG_KERNEL_BACKPROP[data.dtype](
            gram_ptr, result.data_ptr, derivs_data.data_ptr, k_grid_data.data_ptr,
            data.batch_size, data.dimension, data.length[0], data.length[1],
            dyadic_order_1, dyadic_order_2, return_grid, n_jobs)
    else:
        err_code = call_cuda(
            CUSIG_SIG_KERNEL_BACKPROP[data.dtype], data.torch_device,
            gram_ptr, result.data_ptr, derivs_data.data_ptr, k_grid_data.data_ptr,
            data.batch_size, data.dimension, data.length[0], data.length[1],
            dyadic_order_1, dyadic_order_2, return_grid)
    if err_code:
        raise RuntimeError(
            "Error in pysiglib.sig_kernel_backprop: "
            + err_msg(err_code, result.device))
    return torch.as_tensor(result.data)

def sig_kernel_backprop(
        derivs : Union[np.ndarray, torch.Tensor],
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
        left_deriv : bool = True,
        right_deriv : bool = False,
        k_grid : Union[np.ndarray, torch.Tensor] = None,
        n_jobs : int = 1,
        return_grid: bool = False,
        _state : Optional[torch.Tensor] = None
) -> Union[np.ndarray, torch.Tensor, Tuple[np.ndarray, np.ndarray], Tuple[torch.Tensor, torch.Tensor]]:
    """
    This function is required to backpropagate through ``pysiglib.sig_kernel``.
    Given the derivatives of a scalar function :math:`F` with respect to a
    signature kernel, :math:`\\partial F / \\left< S(x), S(y) \\right>`,
    returns the derivatives of :math:`F` with respect to one or both of the
    underlying paths, :math:`\\{\\partial F / x_{t_i}\\}_{i=0}^{L_1}` and
    :math:`\\{\\partial F / y_{t_i}\\}_{i=0}^{L_2}`.

    :param derivs: Derivatives with respect to a signature kernel or batch
        of signature kernels, :math:`\\partial F / \\left< S(x), S(y) \\right>`.
        If ``return_grid=False``, this should be of shape ``(...)`` matching the leading
        batch dimensions of the paths. If ``return_grid=True``, this should have the same
        shape as the PDE grid returned by ``pysiglib.sig_kernel(..., return_grid=True)``.
    :type derivs: numpy.ndarray | torch.Tensor
    :param path1: The first underlying path or batch of paths, of shape
        ``(..., length_1, dimension)``.
    :type path1: numpy.ndarray | torch.Tensor
    :param path2: The second underlying path or batch of paths, of shape
        ``(..., length_2, dimension)``. Leading batch dimensions must match those of
        ``path1``.
    :type path2: numpy.ndarray | torch.Tensor
    :param dyadic_order: (``method="finite_difference"`` only) The dyadic order(s) used
        to compute the signature kernels.
    :type dyadic_order: None | int | tuple
    :param method: Solver method used in the forward pass. Must be
        ``"finite_difference"`` or ``"polynomial"``.
    :type method: str
    :param order: (``method="polynomial"`` only) Highest retained polynomial degree used
        in the forward pass. Must be between 2 and 64.
    :type order: None | int
    :param static_kernel: Static kernel. If ``None`` (default), the linear kernel will be used.
        For details, see the documentation on :doc:`static kernels </pages/signature_kernels/static_kernels>`.
    :type static_kernel: None | pysiglib.StaticKernel
    :param time_aug: Whether the signature kernels were computed with ``time_aug=True``.
    :type time_aug: bool
    :param lead_lag: Whether the signature kernels were computed with ``lead_lag=True``.
    :type lead_lag: bool
    :param end_time: End time for time-augmentation, :math:`t_L`.
    :type end_time: float
    :param left_deriv: If ``True``, returns :math:`\\{\\partial F / x_{t_i}\\}_{i=0}^{L_1}`.
        At least one of ``left_deriv`` and ``right_deriv`` must be ``True``. If both are
        ``True``, returns both derivatives as a tuple.
    :type left_deriv: bool
    :param right_deriv: If ``True``, returns :math:`\\{\\partial F / y_{t_i}\\}_{i=0}^{L_2}`.
        At least one of ``left_deriv`` and ``right_deriv`` must be ``True``. If both are
        ``True``, returns both derivatives as a tuple.
    :type right_deriv: bool
    :param k_grid: Signature kernel PDE grid. If ``None``, the grid will be recomputed.
    :type k_grid: numpy.ndarray | torch.Tensor
    :param n_jobs: (Only applicable to CPU computation) Number of threads to run in parallel.
        If n_jobs = 1, the computation is run serially. If set to -1, all available threads
        are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example
        if n_jobs = -2, all threads but one are used.
    :type n_jobs: int
    :param return_grid: If ``True``, backpropagates derivatives with respect to the entire
        PDE grid. Finite differences use the dyadically refined grid, while the polynomial
        method uses one value per vertex of each transformed path.
    :type return_grid: bool
    :return: Tuple of derivatives of :math:`F` with respect to one or both of the
        underlying paths. If ``left_deriv`` is ``True``, the first element of
        this tuple is  :math:`\\{\\partial F / x_{t_i}\\}_{i=0}^{L_1}`, otherwise
        it is ``None``. Similarly for ``right_deriv`` and
        :math:`\\{\\partial F / y_{t_i}\\}_{i=0}^{L_2}`.
    :rtype: numpy.ndarray | torch.Tensor | Tuple[numpy.ndarray | numpy.ndarray] | Tuple[torch.Tensor | torch.Tensor]

    Example:
    ---------

    .. code-block:: python

        import torch
        import pysiglib

        path1 = torch.rand((10, 100, 5))
        path2 = torch.rand((10, 100, 5))
        k = pysiglib.sig_kernel(path1, path2, dyadic_order=2)
        derivs = torch.ones_like(k)
        dpath1, _ = pysiglib.sig_kernel_backprop(derivs, path1, path2, dyadic_order=2)
        print(dpath1)

    .. code-block:: python

        # Backprop with a static kernel and time augmentation
        import torch
        import pysiglib

        path1 = torch.rand((10, 100, 5))
        path2 = torch.rand((10, 100, 5))
        rbf = pysiglib.RBFKernel(sigma=1.0)
        k = pysiglib.sig_kernel(
            path1, path2, dyadic_order=2, static_kernel=rbf, time_aug=True,
        )
        derivs = torch.ones_like(k)
        dpath1, _ = pysiglib.sig_kernel_backprop(
            derivs, path1, path2,
            dyadic_order=2,
            static_kernel=rbf,
            time_aug=True,
        )
        print(dpath1)

    """
    check_n_jobs(n_jobs)
    check_type(left_deriv, "left_deriv", bool)
    check_type(right_deriv, "right_deriv", bool)
    if not (left_deriv or right_deriv):
        return None, None

    dyadic_order_1, dyadic_order_2 = _parse_sig_kernel_method(
        method, dyadic_order, order, return_grid)
    if path1.ndim > 3 or path2.ndim > 3:
        if tuple(path1.shape[:-2]) != tuple(path2.shape[:-2]):
            raise ValueError(
                "path1 and path2 must have matching leading batch dimensions; got "
                f"{tuple(path1.shape[:-2])} and {tuple(path2.shape[:-2])}."
            )
        leading_shape = tuple(path1.shape[:-2])
        lead_size = prod(leading_shape)
        if return_grid:
            if tuple(derivs.shape[:-2]) != leading_shape:
                raise ValueError(
                    f"derivs leading batch shape {tuple(derivs.shape[:-2])} "
                    f"does not match path batch shape {leading_shape}."
                )
            flat_derivs = derivs.reshape(lead_size, *derivs.shape[-2:])
        else:
            if tuple(derivs.shape) != leading_shape:
                raise ValueError(
                    f"derivs shape {tuple(derivs.shape)} "
                    f"does not match path batch shape {leading_shape}."
                )
            flat_derivs = derivs.reshape(lead_size)
        if k_grid is not None and tuple(k_grid.shape[:-2]) != leading_shape:
            raise ValueError(
                f"k_grid leading batch shape {tuple(k_grid.shape[:-2])} "
                f"does not match path batch shape {leading_shape}."
            )
        flat_k_grid = None if k_grid is None else k_grid.reshape(lead_size, *k_grid.shape[-2:])
        flat_state = None if _state is None else _state.reshape(lead_size, *_state.shape[-4:])

        ld, rd = sig_kernel_backprop(
            flat_derivs, _ensure_3d(path1), _ensure_3d(path2), dyadic_order=dyadic_order,
            method=method, order=order,
            static_kernel=static_kernel,
            time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
            left_deriv=left_deriv, right_deriv=right_deriv,
            k_grid=flat_k_grid, n_jobs=n_jobs, return_grid=return_grid,
            _state=flat_state,
        )
        if ld is not None:
            ld = ld.reshape(*leading_shape, *ld.shape[-2:])
        if rd is not None:
            rd = rd.reshape(*leading_shape, *rd.shape[-2:])
        return ld, rd

    raw_data = MultiplePathInputHandler([path1, path2], time_aug, lead_lag, end_time, ["path1", "path2"])

    if _state is not None and method != "polynomial":
        raise ValueError("_state is only supported for method='polynomial'")
    if _state is not None:
        if not isinstance(_state, torch.Tensor):
            raise TypeError("_state must be a torch.Tensor")
        expected_state_size = (raw_data.batch_size * (raw_data.length[0] - 1)
                               * (raw_data.length[1] - 1) * 2 * (order + 1))
        if _state.numel() != expected_state_size:
            raise ValueError("_state has an invalid size")
        if str(_state.dtype)[6:] != raw_data.dtype or _state.device != raw_data.torch_device:
            raise ValueError("_state, path1 and path2 must have the same dtype and device")
        if not _state.is_contiguous():
            raise ValueError("_state must be contiguous")

    if static_kernel is not None and not isinstance(static_kernel, StaticKernel):
        raise ValueError("kernel must be a child class of pysiglib.StaticKernel")

    if return_grid:
        derivs_data = PathInputHandler(derivs, False, False, 0., "derivs")
    else:
        derivs_data = ScalarInputHandler(derivs, bool(raw_data.batch_shape), "derivs")

    check_handlers_compatible(raw_data, derivs_data, "derivs, path1 and path2", check_batch=False)
    if return_grid:
        expected_gl1 = dyadic_grid_length(raw_data.length[0], dyadic_order_1) if method == "finite_difference" else raw_data.length[0]
        expected_gl2 = dyadic_grid_length(raw_data.length[1], dyadic_order_2) if method == "finite_difference" else raw_data.length[1]
        expected_derivs_shape = raw_data.batch_shape + (expected_gl1, expected_gl2)
        if tuple(derivs_data.path.shape) != expected_derivs_shape:
            raise ValueError(
                f"derivs must have shape {expected_derivs_shape}, got {tuple(derivs_data.path.shape)}"
            )
    elif raw_data.batch_size != derivs_data.batch_size:
        raise ValueError("batch size for derivs does not match batch size of paths")

    k_grid_data = None
    if k_grid is not None and method != "polynomial":
        k_grid_data = PathInputHandler(k_grid, False, False, 0., "k_grid")
        check_handlers_compatible(raw_data, k_grid_data, "k_grid, path1 and path2")
        dl1 = dyadic_grid_length(raw_data.length[0], dyadic_order_1)
        dl2 = dyadic_grid_length(raw_data.length[1], dyadic_order_2)
        expected_k_grid_shape = raw_data.batch_shape + (dl1, dl2)
        if tuple(k_grid_data.path.shape) != expected_k_grid_shape:
            raise ValueError(
                f"k_grid must have shape {expected_k_grid_shape}, got {tuple(k_grid_data.path.shape)}"
            )

    if raw_data.batch_size == 0:
        ld = PathOutputHandler(raw_data.data[0].data_length, raw_data.data[0].data_dimension, raw_data.data[0]).data
        rd = PathOutputHandler(raw_data.data[1].data_length, raw_data.data[1].data_dimension, raw_data.data[1]).data
        return (ld if left_deriv else None), (rd if right_deriv else None)

    if time_aug or lead_lag:
        path1 = transform_path(path1, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)
        path2 = transform_path(path2, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)
        data = MultiplePathInputHandler([path1, path2], False, False, end_time, ["path1", "path2"])
    else:
        data = raw_data

    if method == "finite_difference" and not return_grid and k_grid is None:
        builtin_spec = _builtin_static_kernel_spec(static_kernel)
        if builtin_spec is not None and _use_fused_sig_kernel_paths(
            data.device, data.dimension, dyadic_order_1, dyadic_order_2, False, data.dtype, builtin_spec[0]
        ):
            return _fused_sig_kernel_paths_backprop(
                data.path[0], data.path[1], derivs_data.data_ptr,
                data.batch_size, data.batch_size, False, False,
                dyadic_order_1, dyadic_order_2, builtin_spec[0], builtin_spec[1],
                data.dtype, data.type_, data.device, left_deriv, right_deriv,
                time_aug, lead_lag, end_time, n_jobs, "sig_kernel_backprop")

    torch_path1 = _ensure_3d(torch.as_tensor(data.path[0]))  # Avoids data copy
    torch_path2 = _ensure_3d(torch.as_tensor(data.path[1]))

    ctx = Context()
    sk = LinearKernel() if static_kernel is None else static_kernel
    gram = _validate_gram_tensor(sk(ctx, torch_path1, torch_path2), data)

    if method == "finite_difference" and k_grid is None:
        dl1 = dyadic_grid_length(data.length[0], dyadic_order_1)
        dl2 = dyadic_grid_length(data.length[1], dyadic_order_2)
        k_grid_out = GridOutputHandler(dl1, dl2, data)
        gram_ptr = cast(gram.data_ptr(), POINTER(DTYPES[data.dtype]))
        if data.device == "cpu":
            err_code = CPSIG_SIG_KERNEL[data.dtype](
                gram_ptr, k_grid_out.data_ptr, data.batch_size, data.dimension,
                data.length[0], data.length[1], dyadic_order_1, dyadic_order_2, True, n_jobs)
        else:
            err_code = call_cuda(
                CUSIG_SIG_KERNEL[data.dtype], data.torch_device,
                gram_ptr, k_grid_out.data_ptr, data.batch_size, data.dimension,
                data.length[0], data.length[1], dyadic_order_1, dyadic_order_2, True)
        if err_code:
            raise RuntimeError(
                "Error in pysiglib.sig_kernel_backprop: "
                + err_msg(err_code, data.device))
        k_grid_data = k_grid_out

    gram = gram.squeeze()

    gram_derivs = gram_deriv(
        derivs_data, data, gram, k_grid_data, dyadic_order_1, dyadic_order_2,
        return_grid, n_jobs, method=method, order=order, state=_state)

    ld = sk.grad_x(ctx, gram_derivs) if left_deriv else None
    rd = sk.grad_y(ctx, gram_derivs) if right_deriv else None

    if lead_lag or time_aug:
        ld = transform_path_backprop(ld, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs) if left_deriv else None
        rd = transform_path_backprop(rd, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs) if right_deriv else None

    if data.type_ == "numpy":
        ld = ld.numpy() if left_deriv else None
        rd = rd.numpy() if right_deriv else None

    return ld, rd


def sig_kernel_gram_backprop(
        derivs : Union[np.ndarray, torch.Tensor],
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
        left_deriv : bool = True,
        right_deriv : bool = False,
        k_grid : Union[np.ndarray, torch.Tensor] = None,
        n_jobs : int = 1,
        return_grid : bool = False,
        max_batch : int = -1
) -> Union[np.ndarray, torch.Tensor, Tuple[np.ndarray, np.ndarray], Tuple[torch.Tensor, torch.Tensor]]:
    """
    This function is required to backpropagate through ``pysiglib.sig_kernel_gram``.
    Given the derivatives of a scalar function :math:`F` with respect to a
    gram matrix of signature kernels, :math:`\\partial F / G`,
    returns the derivatives of :math:`F` with respect to one or both of the
    underlying paths, :math:`\\{\\partial F / x_{t_i}\\}_{i=0}^{L_1}` and
    :math:`\\{\\partial F / y_{t_i}\\}_{i=0}^{L_2}`.

    :param derivs: Derivatives with respect to a gram matrix of signature kernels,
        :math:`\\partial F / G`. Should have the same shape as the output of
        ``pysiglib.sig_kernel_gram`` for the same inputs:
        ``(*batch_shape_1, *batch_shape_2)`` if ``return_grid=False``. With
        ``return_grid=True``, the final two dimensions are the dyadically refined grid
        lengths for finite differences, or the transformed path vertex lengths for the
        polynomial method.
    :type derivs: numpy.ndarray | torch.Tensor
    :param path1: A path or batch of paths, of shape ``(*batch_shape_1, length_1, dimension)``.
    :type path1: numpy.ndarray | torch.Tensor
    :param path2: A path or batch of paths, of shape ``(*batch_shape_2, length_2, dimension)``.
        Independent of ``path1``'s batch shape.
    :type path2: numpy.ndarray | torch.Tensor
    :param dyadic_order: (``method="finite_difference"`` only) The dyadic order(s) used
        to compute the signature kernels.
    :type dyadic_order: None | int | tuple
    :param method: Solver method used in the forward pass. Must be
        ``"finite_difference"`` or ``"polynomial"``.
    :type method: str
    :param order: (``method="polynomial"`` only) Highest retained polynomial degree used
        in the forward pass. Must be between 2 and 64.
    :type order: None | int
    :param static_kernel: Static kernel. If ``None`` (default), the linear kernel will be used.
        For details, see the documentation on :doc:`static kernels </pages/signature_kernels/static_kernels>`.
    :type static_kernel: None | pysiglib.StaticKernel
    :param time_aug: If ``True``, assumes the paths were time augmented.
    :type time_aug: bool
    :param lead_lag: If ``True``, assumes the lead-lag transform was applied.
    :type lead_lag: bool
    :param end_time: End time for time-augmentation, :math:`t_L`.
    :type end_time: float
    :param left_deriv: If ``True``, returns :math:`\\{\\partial F / x_{t_i}\\}_{i=0}^{L_1}`.
        At least one of ``left_deriv`` and ``right_deriv`` must be ``True``. If both are
        ``True``, returns both derivatives as a tuple.
    :type left_deriv: bool
    :param right_deriv: If ``True``, returns :math:`\\{\\partial F / y_{t_i}\\}_{i=0}^{L_2}`.
        At least one of ``left_deriv`` and ``right_deriv`` must be ``True``. If both are
        ``True``, returns both derivatives as a tuple.
    :type right_deriv: bool
    :param k_grid: Signature kernel PDE grid. If ``None``, the grid will be recomputed.
    :type k_grid: numpy.ndarray | torch.Tensor
    :param n_jobs: (Only applicable to CPU computation) Number of threads to run in parallel.
        If n_jobs = 1, the computation is run serially. If set to -1, all available threads
        are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example
        if n_jobs = -2, all threads but one are used.
    :type n_jobs: int
    :param return_grid: If ``True``, backpropagates derivatives with respect to the entire
        PDE grid. Finite differences use the dyadically refined grid, while the polynomial
        method uses one value per vertex of each transformed path.
    :type return_grid: bool
    :param max_batch: Maximum batch size to run in parallel. If the computation is failing
        due to insufficient memory, this parameter should be decreased.
        If set to -1, the entire batch is computed in parallel.
    :type max_batch: int
    :return: Tuple of derivatives of :math:`F` with respect to one or both of the
        underlying paths. If ``left_deriv`` is ``True``, the first element of
        this tuple is  :math:`\\{\\partial F / x_{t_i}\\}_{i=0}^{L_1}` with shape
        matching ``path1``, otherwise it is ``None``. Similarly for ``right_deriv``
        and :math:`\\{\\partial F / y_{t_i}\\}_{i=0}^{L_2}` with shape matching ``path2``.
    :rtype: numpy.ndarray | torch.Tensor | Tuple[numpy.ndarray | numpy.ndarray] | Tuple[torch.Tensor | torch.Tensor]

    .. note::

        When called via ``pysiglib.torch_api``, the default behaviour is to pass ``k_grid = None`` and reconstruct the
        PDE grids. This is done to avoid memory allocation issues for large batch sizes.

    Example:
    ---------

    .. code-block:: python

        import torch
        import pysiglib

        path1 = torch.rand((10, 100, 5))
        path2 = torch.rand((8, 100, 5))
        gram = pysiglib.sig_kernel_gram(path1, path2, dyadic_order=2)
        derivs = torch.ones_like(gram)
        dpath1, _ = pysiglib.sig_kernel_gram_backprop(derivs, path1, path2, dyadic_order=2)
        print(dpath1)

    .. code-block:: python

        # Gram backprop with a static kernel
        import torch
        import pysiglib

        path1 = torch.rand((10, 100, 5))
        path2 = torch.rand((8, 100, 5))
        rbf = pysiglib.RBFKernel(sigma=0.5)
        gram = pysiglib.sig_kernel_gram(
            path1, path2, dyadic_order=2, static_kernel=rbf, time_aug=True,
        )
        derivs = torch.ones_like(gram)
        dpath1, dpath2 = pysiglib.sig_kernel_gram_backprop(
            derivs, path1, path2,
            dyadic_order=2,
            static_kernel=rbf,
            time_aug=True,
            left_deriv=True,
            right_deriv=True,
            max_batch=4,
        )
        print(dpath1)
        print(dpath2)

    """
    # We use sig_kernel_backprop for simplicity, rather than directly calling
    # the cpp function.
    # There is clearly more overhead here than is necessary, but it
    # shouldn't be significant for large computations.

    check_n_jobs(n_jobs)
    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_type(left_deriv, "left_deriv", bool)
    check_type(right_deriv, "right_deriv", bool)
    if not (left_deriv or right_deriv):
        return None, None

    check_type(max_batch, "max_batch", int)
    if max_batch == 0 or max_batch < -1:
        raise ValueError("max_batch must be a positive integer or -1")

    do1, do2 = _parse_sig_kernel_method(method, dyadic_order, order, return_grid)
    if static_kernel is not None and not isinstance(static_kernel, StaticKernel):
        raise ValueError("kernel must be a child class of pysiglib.StaticKernel")

    symmetric = path1 is path2

    batch_shape_1 = tuple(path1.shape[:-2])
    batch_shape_2 = batch_shape_1 if symmetric else tuple(path2.shape[:-2])
    n1, n2 = len(batch_shape_1), len(batch_shape_2)

    path1 = _ensure_3d(path1)
    path2 = path1 if symmetric else _ensure_3d(path2)

    if n1 != 1 or n2 != 1:
        flat_B1, flat_B2 = path1.shape[0], path2.shape[0]
        derivs = derivs.reshape(flat_B1, flat_B2, *derivs.shape[n1 + n2:]) if return_grid else derivs.reshape(flat_B1, flat_B2)
        if k_grid is not None:
            k_grid = k_grid.reshape(flat_B1, flat_B2, *k_grid.shape[n1 + n2:])

    data = MultiplePathInputHandler([path1, path2], time_aug, lead_lag, end_time, ["path1", "path2"], False)
    batch1 = data.data[0].batch_size
    batch2 = data.data[1].batch_size

    if method == "finite_difference" and not return_grid and k_grid is None:
        builtin_spec = _builtin_static_kernel_spec(static_kernel)
        if builtin_spec is not None and _use_fused_sig_kernel_paths(
            data.device, data.dimension, do1, do2, True, data.dtype, builtin_spec[0]
        ):
            derivs_data = ScalarInputHandler(derivs, True, "derivs")
            check_handlers_compatible(data, derivs_data, "derivs, path1 and path2", check_batch=False)
            if derivs_data.batch_size != batch1 * batch2:
                raise ValueError("derivs shape does not match batch sizes of path1 and path2")

            out_dev = data.path[0].device if data.type_ == "torch" else "cpu"
            if batch1 == 0 or batch2 == 0:
                ld = _alloc_array((*batch_shape_1, data.data[0].data_length, data.data[0].data_dimension), data.dtype, data.type_, device=out_dev, zero=True) if left_deriv else None
                rd = _alloc_array((*batch_shape_2, data.data[1].data_length, data.data[1].data_dimension), data.dtype, data.type_, device=out_dev, zero=True) if right_deriv else None
                return ld, rd

            p1_arr, p2_arr = _maybe_transform_pair(
                data.path[0], data.path[1], symmetric, time_aug, lead_lag, end_time, n_jobs)
            ld, rd = _fused_sig_kernel_paths_backprop(
                p1_arr, p2_arr, derivs_data.data_ptr, batch1, batch2, True, (symmetric and do1 == do2),
                do1, do2, builtin_spec[0], builtin_spec[1], data.dtype, data.type_, data.device,
                left_deriv, right_deriv, time_aug, lead_lag, end_time, n_jobs, "sig_kernel_gram_backprop")
            if ld is not None:
                ld = ld.reshape(*batch_shape_1, *ld.shape[-2:])
            if rd is not None:
                rd = rd.reshape(*batch_shape_2, *rd.shape[-2:])
            return ld, rd

    derivs_check = PathInputHandler(derivs, False, False, 0., "derivs") if return_grid else ScalarInputHandler(derivs, True, "derivs")
    check_handlers_compatible(data, derivs_check, "derivs, path1 and path2", check_batch=False)
    gl1 = dyadic_grid_length(data.length[0], do1) if method == "finite_difference" else data.length[0]
    gl2 = dyadic_grid_length(data.length[1], do2) if method == "finite_difference" else data.length[1]
    expected_derivs_shape = (batch1, batch2, gl1, gl2) if return_grid else (batch1, batch2)
    actual_derivs_shape = tuple(derivs_check.path.shape if return_grid else derivs_check.data.shape)
    if actual_derivs_shape != expected_derivs_shape:
        raise ValueError(f"derivs must have shape {expected_derivs_shape}, got {actual_derivs_shape}")

    if k_grid is not None and method != "polynomial":
        k_grid_check = PathInputHandler(k_grid, False, False, 0., "k_grid")
        check_handlers_compatible(data, k_grid_check, "k_grid, path1 and path2", check_batch=False)
        expected_k_grid_shape = (batch1, batch2, gl1, gl2)
        if tuple(k_grid_check.path.shape) != expected_k_grid_shape:
            raise ValueError(f"k_grid must have shape {expected_k_grid_shape}, got {tuple(k_grid_check.path.shape)}")

    derivs = torch.as_tensor(derivs_check.path if return_grid else derivs_check.data)

    # Use torch for fallback paths (large-dimension CUDA, return_grid=True, explicit k_grid, polynomial, custom static kernels)
    path1 = torch.as_tensor(data.path[0])
    path2 = torch.as_tensor(data.path[1])
    if k_grid is not None:
        k_grid = torch.as_tensor(k_grid_check.path if method != "polynomial" else k_grid)

    ld = torch.zeros(path1.shape, dtype=torch.float64, device=path1.device) if left_deriv else None
    rd = torch.zeros(path2.shape, dtype=torch.float64, device=path1.device) if right_deriv else None

    ####################################
    # Now run computation in batches
    ####################################

    if symmetric:
        idx_i, idx_j = torch.triu_indices(batch1, batch1, device=path1.device)
    else:
        idx_i = torch.arange(batch1, device=path1.device).repeat_interleave(batch2)
        idx_j = torch.arange(batch2, device=path2.device).repeat(batch1)

    src2 = path1 if symmetric else path2
    n_pairs = idx_i.shape[0]
    chunk_size = _auto_gram_chunk_size(
        max_batch, batch1, batch2, gl1, gl2, data.length[0], data.length[1],
        data.dtype, method == "finite_difference")

    # Check if k_grid can be transposed for symmetric off-diagonal pairs
    can_transpose_k = method == "finite_difference" and do1 == do2

    for start in range(0, n_pairs, chunk_size):
        end = min(start + chunk_size, n_pairs)
        ci = idx_i[start:end]
        cj = idx_j[start:end]

        path1_ = path1[ci]
        path2_ = src2[cj]

        if k_grid is None and method == "finite_difference":
            k = sig_kernel(path1_, path2_, dyadic_order=dyadic_order, method=method, order=order,
                           static_kernel=static_kernel, time_aug=time_aug,
                           lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs,
                           return_grid=True)
        elif k_grid is None:
            k = None
        else:
            k = k_grid[ci, cj]

        derivs_ = derivs[ci, cj]

        ld_, rd_ = sig_kernel_backprop(
            derivs_, path1_, path2_, dyadic_order=dyadic_order, method=method, order=order,
            static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, left_deriv=left_deriv, right_deriv=right_deriv,
            k_grid=k, n_jobs=n_jobs, return_grid=return_grid)

        if left_deriv:
            ld.index_add_(0, ci, ld_.to(ld.dtype))
        if right_deriv:
            rd.index_add_(0, cj, rd_.to(rd.dtype))

        # Symmetric: handle transposed off-diagonal entries G[j,i]
        if symmetric:
            off = ci != cj
            if off.any():
                ci_off = ci[off]
                cj_off = cj[off]

                path1_t = src2[cj_off]
                path2_t = path1[ci_off]

                if k_grid is not None:
                    k_t = k_grid[cj_off, ci_off]
                elif method == "polynomial":
                    k_t = None
                elif can_transpose_k:
                    k_t = k[off].transpose(-2, -1).contiguous()
                else:
                    k_t = sig_kernel(
                        path1_t, path2_t, dyadic_order=dyadic_order, method=method, order=order,
                        static_kernel=static_kernel, time_aug=time_aug,
                        lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs,
                        return_grid=True)

                derivs_t = derivs[cj_off, ci_off]

                ld_t, rd_t = sig_kernel_backprop(
                    derivs_t, path1_t, path2_t, dyadic_order=dyadic_order,
                    method=method, order=order, static_kernel=static_kernel,
                    time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
                    left_deriv=left_deriv, right_deriv=right_deriv,
                    k_grid=k_t, n_jobs=n_jobs, return_grid=return_grid)

                if left_deriv:
                    ld.index_add_(0, cj_off, ld_t.to(ld.dtype))
                if right_deriv:
                    rd.index_add_(0, ci_off, rd_t.to(rd.dtype))

    if ld is not None:
        ld = ld.to(path1.dtype).reshape(*batch_shape_1, *ld.shape[-2:])
    if rd is not None:
        rd = rd.to(path2.dtype).reshape(*batch_shape_2, *rd.shape[-2:])

    if data.type_ == "numpy":
        return (ld.numpy() if ld is not None else None), (rd.numpy() if rd is not None else None)
    return ld, rd

