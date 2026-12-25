# Copyright 2026 Daniil Shmelev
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

from typing import Optional, Tuple, Union
from ctypes import POINTER, cast
from math import prod

import numpy as np
import torch

from .branched_sig_kernel import branched_sig_kernel, _parse_branched_kernel_method, _branched_poly_state_shape
from .._core.data_handlers import (
    GridOutputHandler,
    MultiplePathInputHandler,
    PathInputHandler,
    PathOutputHandler,
    ScalarInputHandler,
    check_handlers_compatible,
    call_cuda,
)
from .._core.dtypes import DTYPES
from ..load_siglib import (
    CPSIG_BRANCHED_SIG_KERNEL_BACKPROP,
    CPSIG_BRANCHED_SIG_KERNEL_POLY_BACKPROP,
    CUSIG_BRANCHED_SIG_KERNEL_POLY_BACKPROP,
    CUSIG_BRANCHED_SIG_KERNEL_BACKPROP,
)
from .._core.error_codes import err_msg
from .._core.param_checks import check_non_neg, check_n_jobs, check_type, dyadic_grid_length
from .sig_kernel import _ensure_3d, _validate_gram_tensor
from .static_kernels import Context, LinearKernel, StaticKernel
from ..sig.transform_path import transform_path
from ..sig.transform_path_backprop import transform_path_backprop


def branched_gram_deriv(
        derivs_data,
        data,
        gram: Union[np.ndarray, torch.Tensor],
        k_stack_data,
        depth: int,
        dyadic_order_1: int,
        dyadic_order_2: int,
        return_grid: bool = False,
        n_jobs: int = 1,
        method="finite_difference", order=None, state=None,
) -> torch.Tensor:
    result = GridOutputHandler(data.length[0] - 1, data.length[1] - 1, derivs_data)
    gram = gram.contiguous()
    gram_ptr = cast(gram.data_ptr(), POINTER(DTYPES[data.dtype]))
    k_stack_ptr = None if k_stack_data is None else k_stack_data.data_ptr

    if method == "polynomial":
        state_ptr = None if state is None or state.numel() == 0 else cast(state.data_ptr(), POINTER(DTYPES[data.dtype]))
        args = (gram_ptr, result.data_ptr, derivs_data.data_ptr, state_ptr,
                data.batch_size, data.dimension, *data.length, depth, order, return_grid)
        if data.device == "cpu":
            err_code = CPSIG_BRANCHED_SIG_KERNEL_POLY_BACKPROP[data.dtype](*args, n_jobs)
        else:
            err_code = call_cuda(CUSIG_BRANCHED_SIG_KERNEL_POLY_BACKPROP[data.dtype], data.torch_device, *args)
    elif data.device == "cpu":
        err_code = CPSIG_BRANCHED_SIG_KERNEL_BACKPROP[data.dtype](
            gram_ptr, result.data_ptr, derivs_data.data_ptr, k_stack_ptr,
            data.batch_size, data.dimension, data.length[0], data.length[1],
            depth, dyadic_order_1, dyadic_order_2, return_grid, n_jobs)
    else:
        err_code = call_cuda(
            CUSIG_BRANCHED_SIG_KERNEL_BACKPROP[data.dtype], data.torch_device,
            gram_ptr, result.data_ptr, derivs_data.data_ptr, k_stack_ptr,
            data.batch_size, data.dimension, data.length[0], data.length[1],
            depth, dyadic_order_1, dyadic_order_2, return_grid)
    if err_code:
        raise RuntimeError(
            "Error in pysiglib.branched_sig_kernel_backprop: "
            + err_msg(err_code, result.device))
    return torch.as_tensor(result.data)


def branched_sig_kernel_backprop(
        derivs: Union[np.ndarray, torch.Tensor],
        path1: Union[np.ndarray, torch.Tensor],
        path2: Union[np.ndarray, torch.Tensor],
        depth: int,
        dyadic_order: Optional[Union[int, tuple]] = None,
        *,
        method: str = "finite_difference",
        order: Optional[int] = None,
        static_kernel: Optional[StaticKernel] = None,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.,
        left_deriv: bool = True,
        right_deriv: bool = False,
        k_stack: Union[np.ndarray, torch.Tensor] = None,
        n_jobs: int = 1,
        return_grid: bool = False,
        _state: Optional[torch.Tensor] = None,
) -> Union[np.ndarray, torch.Tensor, Tuple[np.ndarray, np.ndarray], Tuple[torch.Tensor, torch.Tensor]]:
    """
    Backpropagates through :func:`pysiglib.branched_sig_kernel`.

    :param derivs: Derivatives with respect to a scalar branched kernel or
        the final-depth grid when ``return_grid=True``.
    :type derivs: numpy.ndarray | torch.Tensor
    :param path1: First path or batch of paths.
    :type path1: numpy.ndarray | torch.Tensor
    :param path2: Second path or batch of paths.
    :type path2: numpy.ndarray | torch.Tensor
    :param depth: Forest depth truncation used in the forward pass.
    :type depth: int
    :param dyadic_order: Refinement order or pair for the finite-difference method.
    :type dyadic_order: int | tuple | None
    :param method: ``"finite_difference"`` or ``"polynomial"``, matching the forward pass.
    :type method: str
    :param order: Polynomial degree from 0 to 64, using ``order + 1`` nodes per coordinate.
    :type order: int | None
    :param k_stack: Optional internal all-depth grid stack for finite differences. If omitted, it is
        reconstructed from the static-kernel increments.
    :type k_stack: None | numpy.ndarray | torch.Tensor
    :param return_grid: If ``True``, ``derivs`` is interpreted as final-grid derivatives.
    :type return_grid: bool
    :return: Derivatives with respect to one or both paths.
    :rtype: tuple
    """
    check_type(depth, "depth", int)
    check_non_neg(depth, "depth")
    check_n_jobs(n_jobs)
    check_type(left_deriv, "left_deriv", bool)
    check_type(right_deriv, "right_deriv", bool)
    if not (left_deriv or right_deriv):
        return None, None

    dyadic_order_1, dyadic_order_2 = _parse_branched_kernel_method(method, dyadic_order, order, return_grid)
    if method == "polynomial" and k_stack is not None:
        raise ValueError("k_stack is only supported for finite differences")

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
        if k_stack is not None and tuple(k_stack.shape[:-3]) != leading_shape:
            raise ValueError(
                f"k_stack leading batch shape {tuple(k_stack.shape[:-3])} "
                f"does not match path batch shape {leading_shape}."
            )
        flat_k_stack = None if k_stack is None else k_stack.reshape(lead_size, *k_stack.shape[-3:])

        ld, rd = branched_sig_kernel_backprop(
            flat_derivs, _ensure_3d(path1), _ensure_3d(path2), depth, dyadic_order,
            static_kernel=static_kernel,
            time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
            left_deriv=left_deriv, right_deriv=right_deriv,
            k_stack=flat_k_stack, n_jobs=n_jobs, return_grid=return_grid, method=method, order=order, _state=_state,
        )
        if ld is not None:
            ld = ld.reshape(*leading_shape, *ld.shape[-2:])
        if rd is not None:
            rd = rd.reshape(*leading_shape, *rd.shape[-2:])
        return ld, rd

    raw_data = MultiplePathInputHandler([path1, path2], time_aug, lead_lag, end_time, ["path1", "path2"])

    if static_kernel is None:
        sk = LinearKernel()
    elif not isinstance(static_kernel, StaticKernel):
        raise ValueError("kernel must be a child class of pysiglib.StaticKernel")
    else:
        sk = static_kernel

    if return_grid:
        derivs_data = PathInputHandler(derivs, False, False, 0., "derivs")
    else:
        derivs_data = ScalarInputHandler(derivs, bool(raw_data.batch_shape), "derivs")

    check_handlers_compatible(raw_data, derivs_data, "derivs, path1 and path2", check_batch=False)
    if not return_grid and raw_data.batch_size != derivs_data.batch_size:
        raise ValueError("batch size for derivs does not match batch size of paths")
    grid_len_1 = dyadic_grid_length(raw_data.length[0], dyadic_order_1)
    grid_len_2 = dyadic_grid_length(raw_data.length[1], dyadic_order_2)
    if return_grid:
        expected = raw_data.batch_shape + (grid_len_1, grid_len_2)
        if tuple(derivs_data.path.shape) != expected:
            raise ValueError(f"derivs must have shape {expected}, got {tuple(derivs_data.path.shape)}")

    k_stack_data = None
    if k_stack is not None:
        k_stack_data = PathInputHandler(k_stack, False, False, 0., "k_stack")
        check_handlers_compatible(raw_data, k_stack_data, "k_stack, path1 and path2", check_batch=False)
        expected = raw_data.batch_shape + (depth + 1, grid_len_1, grid_len_2)
        if tuple(k_stack_data.path.shape) != expected:
            raise ValueError(f"k_stack must have shape {expected}, got {tuple(k_stack_data.path.shape)}")

    if _state is not None:
        if method != "polynomial":
            raise ValueError("_state is only supported for the polynomial method")
        expected_state = _branched_poly_state_shape(raw_data.batch_size, *raw_data.length, depth, order)
        if tuple(_state.shape) != expected_state:
            raise ValueError("invalid polynomial solver state shape")
        if str(_state.dtype)[6:] != raw_data.dtype or _state.device != raw_data.torch_device:
            raise ValueError("polynomial solver state must match path dtype and device")
        _state = _state.contiguous()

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

    torch_path1 = _ensure_3d(torch.as_tensor(data.path[0]))
    torch_path2 = _ensure_3d(torch.as_tensor(data.path[1]))

    ctx = Context()
    gram = _validate_gram_tensor(sk(ctx, torch_path1, torch_path2), data)

    gram_derivs = branched_gram_deriv(
        derivs_data, data, gram, k_stack_data, depth,
        dyadic_order_1, dyadic_order_2, return_grid, n_jobs, method, order, _state)

    ld = sk.grad_x(ctx, gram_derivs) if left_deriv else None
    rd = sk.grad_y(ctx, gram_derivs) if right_deriv else None

    if lead_lag or time_aug:
        ld = transform_path_backprop(ld, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs) if left_deriv else None
        rd = transform_path_backprop(rd, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs) if right_deriv else None

    if data.type_ == "numpy":
        ld = ld.numpy() if left_deriv else None
        rd = rd.numpy() if right_deriv else None

    return ld, rd


def branched_sig_kernel_gram_backprop(
        derivs: Union[np.ndarray, torch.Tensor],
        path1: Union[np.ndarray, torch.Tensor],
        path2: Union[np.ndarray, torch.Tensor],
        depth: int,
        dyadic_order: Optional[Union[int, tuple]] = None,
        *,
        method: str = "finite_difference",
        order: Optional[int] = None,
        static_kernel: Optional[StaticKernel] = None,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.,
        left_deriv: bool = True,
        right_deriv: bool = False,
        k_stack: Union[np.ndarray, torch.Tensor] = None,
        n_jobs: int = 1,
        return_grid: bool = False,
        max_batch: int = -1,
) -> Union[np.ndarray, torch.Tensor, Tuple[np.ndarray, np.ndarray], Tuple[torch.Tensor, torch.Tensor]]:
    """
    Backpropagates through :func:`pysiglib.branched_sig_kernel_gram`.

    ``depth``, ``method``, ``order`` and ``dyadic_order`` must match the forward
    pass. Polynomial grids are evaluated at the original path vertices.
    ``k_stack`` is supported only for finite differences.
    """
    do1, do2 = _parse_branched_kernel_method(method, dyadic_order, order, return_grid)
    if method == "polynomial" and k_stack is not None:
        raise ValueError("k_stack is only supported for finite differences")
    check_type(depth, "depth", int)
    check_non_neg(depth, "depth")
    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_type(left_deriv, "left_deriv", bool)
    check_type(right_deriv, "right_deriv", bool)
    if not (left_deriv or right_deriv):
        return None, None

    check_type(max_batch, "max_batch", int)
    if max_batch == 0 or max_batch < -1:
        raise ValueError("max_batch must be a positive integer or -1")

    symmetric = path1 is path2
    batch_shape_1 = tuple(path1.shape[:-2])
    batch_shape_2 = batch_shape_1 if symmetric else tuple(path2.shape[:-2])
    n1, n2 = len(batch_shape_1), len(batch_shape_2)

    path1 = _ensure_3d(path1)
    path2 = path1 if symmetric else _ensure_3d(path2)

    if n1 != 1 or n2 != 1:
        flat_B1, flat_B2 = path1.shape[0], path2.shape[0]
        derivs = derivs.reshape(flat_B1, flat_B2, *derivs.shape[n1 + n2:]) if return_grid else derivs.reshape(flat_B1, flat_B2)
        if k_stack is not None:
            k_stack = k_stack.reshape(flat_B1, flat_B2, *k_stack.shape[n1 + n2:])

    data = MultiplePathInputHandler([path1, path2], time_aug, lead_lag, end_time, ["path1", "path2"], False)
    batch1 = data.data[0].batch_size
    batch2 = data.data[1].batch_size

    derivs_check = PathInputHandler(derivs, False, False, 0., "derivs") if return_grid else ScalarInputHandler(derivs, True, "derivs")
    check_handlers_compatible(data, derivs_check, "derivs, path1 and path2", check_batch=False)
    gl1 = dyadic_grid_length(data.length[0], do1)
    gl2 = dyadic_grid_length(data.length[1], do2)
    expected_derivs_shape = (batch1, batch2, gl1, gl2) if return_grid else (batch1, batch2)
    actual_derivs_shape = tuple(derivs_check.path.shape if return_grid else derivs_check.data.shape)
    if actual_derivs_shape != expected_derivs_shape:
        raise ValueError(f"derivs must have shape {expected_derivs_shape}, got {actual_derivs_shape}")

    if k_stack is not None:
        k_stack_check = PathInputHandler(k_stack, False, False, 0., "k_stack")
        check_handlers_compatible(data, k_stack_check, "k_stack, path1 and path2", check_batch=False)
        expected_k_stack_shape = (batch1, batch2, depth + 1, gl1, gl2)
        if tuple(k_stack_check.path.shape) != expected_k_stack_shape:
            raise ValueError(f"k_stack must have shape {expected_k_stack_shape}, got {tuple(k_stack_check.path.shape)}")

    derivs = torch.as_tensor(derivs_check.path if return_grid else derivs_check.data)
    path1 = torch.as_tensor(data.path[0])
    path2 = torch.as_tensor(data.path[1])
    if k_stack is not None:
        k_stack = torch.as_tensor(k_stack_check.path)

    ld = torch.zeros(path1.shape, dtype=path1.dtype, device=path1.device) if left_deriv else None
    rd = torch.zeros(path2.shape, dtype=path2.dtype, device=path2.device) if right_deriv else None

    if batch1 == 0 or batch2 == 0:
        if ld is not None:
            ld = ld.reshape(*batch_shape_1, *ld.shape[-2:])
        if rd is not None:
            rd = rd.reshape(*batch_shape_2, *rd.shape[-2:])
        if data.type_ == "numpy":
            return (ld.numpy() if ld is not None else None), (rd.numpy() if rd is not None else None)
        return ld, rd

    if max_batch == -1:
        max_batch = max(batch1, batch2)

    if symmetric:
        idx_i, idx_j = torch.triu_indices(batch1, batch1, device=path1.device)
    else:
        idx_i = torch.arange(batch1, device=path1.device).repeat_interleave(batch2)
        idx_j = torch.arange(batch2, device=path2.device).repeat(batch1)

    src2 = path1 if symmetric else path2
    n_pairs = idx_i.shape[0]
    chunk_size = max_batch * max_batch

    for start in range(0, n_pairs, chunk_size):
        end = min(start + chunk_size, n_pairs)
        ci = idx_i[start:end]
        cj = idx_j[start:end]

        path1_ = path1[ci]
        path2_ = src2[cj]
        derivs_ = derivs[ci, cj]
        k_stack_ = None if k_stack is None else k_stack[ci, cj]

        ld_, rd_ = branched_sig_kernel_backprop(
            derivs_, path1_, path2_, depth, dyadic_order, method=method, order=order,
            static_kernel=static_kernel,
            time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
            left_deriv=left_deriv, right_deriv=right_deriv,
            k_stack=k_stack_, n_jobs=n_jobs, return_grid=return_grid)

        if left_deriv:
            ld.index_add_(0, ci, ld_.to(ld.dtype))
        if right_deriv:
            rd.index_add_(0, cj, rd_.to(rd.dtype))

        if symmetric:
            off = ci != cj
            if off.any():
                ci_off = ci[off]
                cj_off = cj[off]
                path1_t = src2[cj_off]
                path2_t = path1[ci_off]
                derivs_t = derivs[cj_off, ci_off]
                k_stack_t = None if k_stack is None else k_stack[cj_off, ci_off]

                ld_t, rd_t = branched_sig_kernel_backprop(
                    derivs_t, path1_t, path2_t, depth, dyadic_order, method=method, order=order,
                    static_kernel=static_kernel,
                    time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
                    left_deriv=left_deriv, right_deriv=right_deriv,
                    k_stack=k_stack_t, n_jobs=n_jobs, return_grid=return_grid)

                if left_deriv:
                    ld.index_add_(0, cj_off, ld_t.to(ld.dtype))
                if right_deriv:
                    rd.index_add_(0, ci_off, rd_t.to(rd.dtype))

    if ld is not None:
        ld = ld.reshape(*batch_shape_1, *ld.shape[-2:])
    if rd is not None:
        rd = rd.reshape(*batch_shape_2, *rd.shape[-2:])

    if data.type_ == "numpy":
        return (ld.numpy() if ld is not None else None), (rd.numpy() if rd is not None else None)
    return ld, rd
