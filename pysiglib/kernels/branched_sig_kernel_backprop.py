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

from math import prod
from typing import Optional, Tuple, Union

import numpy as np
import torch

from ._branched_correction import (
    check_corrections,
    corrected_backprop_torch,
    corrected_chunk_size,
    select,
)
from ._branched_polynomial import branched_increment_gram, scaled_pairs
from .branched_sig_kernel import _parse_branched_kernel_method
from .._core.data_handlers import (
    GridOutputHandler,
    MultiplePathInputHandler,
    PathInputHandler,
    ScalarInputHandler,
    call_cuda,
    check_handlers_compatible,
)
from ..load_siglib import (
    CPSIG_BRANCHED_SIG_KERNEL_BACKPROP,
    CUSIG_BRANCHED_SIG_KERNEL_BACKPROP,
)
from .._core.error_codes import err_msg
from .._core.param_checks import check_n_jobs, check_type, dyadic_grid_length
from .sig_kernel import _array_ptr, _auto_gram_chunk_size, _ensure_3d, _maybe_transform_pair
from .static_kernels import StaticKernel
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
) -> torch.Tensor:
    result = GridOutputHandler(data.length[0] - 1, data.length[1] - 1, derivs_data)
    gram_ptr = _array_ptr(gram, data.dtype)
    k_stack_ptr = None if k_stack_data is None else k_stack_data.data_ptr

    if data.device == "cpu":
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


def _as_input(correction, path):
    return correction.numpy() if correction is not None and isinstance(path, np.ndarray) else correction


def branched_sig_kernel_backprop(
        derivs: Union[np.ndarray, torch.Tensor],
        path1: Union[np.ndarray, torch.Tensor],
        path2: Union[np.ndarray, torch.Tensor],
        depth: Optional[int] = None,
        dyadic_order: Optional[Union[int, tuple]] = None,
        *,
        method: str = "finite_difference",
        order: Optional[int] = None,
        static_kernel: Optional[StaticKernel] = None,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.,
        correction1: Optional[Union[np.ndarray, torch.Tensor]] = None,
        correction2: Optional[Union[np.ndarray, torch.Tensor]] = None,
        left_deriv: bool = True,
        right_deriv: bool = False,
        k_stack: Union[np.ndarray, torch.Tensor] = None,
        n_jobs: int = 1,
        return_grid: bool = False,
        _state: Optional[torch.Tensor] = None,
        _fits=None,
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
    :param depth: Forest depth truncation used in the forward pass; omitted for ``method="polynomial"``.
    :type depth: int | None
    :param dyadic_order: Refinement order or pair for the finite-difference method.
    :type dyadic_order: int | tuple | None
    :param method: ``"finite_difference"`` or ``"polynomial"``, matching the forward pass.
    :type method: str
    :param order: Polynomial order used in the forward pass with corrections.
    :type order: int | None
    :param k_stack: Optional internal all-depth grid stack for finite differences. If omitted, it is
        reconstructed from the static-kernel increments.
    :type k_stack: None | numpy.ndarray | torch.Tensor
    :param correction1: The same corrections as in the forward pass, treated as constants.
    :type correction1: numpy.ndarray | torch.Tensor | None
    :param correction2: The same corrections as in the forward pass, treated as constants.
    :type correction2: numpy.ndarray | torch.Tensor | None
    :param return_grid: If ``True``, ``derivs`` is interpreted as final-grid derivatives.
    :type return_grid: bool
    :return: Derivatives with respect to one or both paths.
    :rtype: tuple
    """
    dyadic_order_1, dyadic_order_2, order = _parse_branched_kernel_method(
        method, depth, dyadic_order, order, return_grid)
    check_n_jobs(n_jobs)
    check_type(left_deriv, "left_deriv", bool)
    check_type(right_deriv, "right_deriv", bool)
    if not (left_deriv or right_deriv):
        return None, None

    if method != "finite_difference" and k_stack is not None:
        raise ValueError("k_stack is only supported for finite differences")
    corrections = check_corrections(
        (correction1, correction2), (path1, path2), depth, method, static_kernel, lead_lag)
    if corrections is not None and k_stack is not None:
        raise ValueError("k_stack is not supported with corrections")
    channels = path1.shape[-1]

    if path1.ndim > 3 or path2.ndim > 3:
        if tuple(path1.shape[:-2]) != tuple(path2.shape[:-2]):
            raise ValueError(
                "path1 and path2 must have matching leading batch dimensions; got "
                f"{tuple(path1.shape[:-2])} and {tuple(path2.shape[:-2])}."
            )
        leading_shape = tuple(path1.shape[:-2])
        lead_size = prod(leading_shape)
        grid_dims = 2 if return_grid else 0
        derivs_batch = tuple(derivs.shape[:derivs.ndim - grid_dims])
        if derivs_batch != leading_shape:
            raise ValueError(f"derivs batch shape {derivs_batch} does not match path batch shape {leading_shape}.")
        if k_stack is not None and tuple(k_stack.shape[:-3]) != leading_shape:
            raise ValueError(
                f"k_stack leading batch shape {tuple(k_stack.shape[:-3])} "
                f"does not match path batch shape {leading_shape}."
            )
        flat_derivs = derivs.reshape(lead_size, *derivs.shape[derivs.ndim - grid_dims:])
        flat_k_stack = None if k_stack is None else k_stack.reshape(lead_size, *k_stack.shape[-3:])

        ld, rd = branched_sig_kernel_backprop(
            flat_derivs, _ensure_3d(path1), _ensure_3d(path2), depth, dyadic_order,
            static_kernel=static_kernel,
            time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
            correction1=_as_input(corrections and corrections[0], path1),
            correction2=_as_input(corrections and corrections[1], path2),
            left_deriv=left_deriv, right_deriv=right_deriv,
            k_stack=flat_k_stack, n_jobs=n_jobs, return_grid=return_grid, method=method,
            order=order, _state=_state, _fits=_fits,
        )
        if ld is not None:
            ld = ld.reshape(*leading_shape, *ld.shape[-2:])
        if rd is not None:
            rd = rd.reshape(*leading_shape, *rd.shape[-2:])
        return ld, rd

    original = MultiplePathInputHandler([path1, path2], time_aug, lead_lag, end_time, ["path1", "path2"])

    if return_grid:
        derivs_data = PathInputHandler(derivs, False, False, 0., "derivs")
    else:
        derivs_data = ScalarInputHandler(derivs, bool(original.batch_shape), "derivs")
    check_handlers_compatible(original, derivs_data, "derivs, path1 and path2", check_batch=False)
    if not return_grid and original.batch_size != prod(derivs_data.data.shape):
        raise ValueError("batch size for derivs does not match batch size of paths")
    grid_len_1 = dyadic_grid_length(original.length[0], dyadic_order_1)
    grid_len_2 = dyadic_grid_length(original.length[1], dyadic_order_2)
    if return_grid:
        expected = original.batch_shape + (grid_len_1, grid_len_2)
        if tuple(derivs_data.path.shape) != expected:
            raise ValueError(f"derivs must have shape {expected}, got {tuple(derivs_data.path.shape)}")

    k_stack_data = None
    if k_stack is not None:
        k_stack_data = PathInputHandler(k_stack, False, False, 0., "k_stack")
        check_handlers_compatible(original, k_stack_data, "k_stack, path1 and path2", check_batch=False)
        expected = original.batch_shape + (depth + 1, grid_len_1, grid_len_2)
        if tuple(k_stack_data.path.shape) != expected:
            raise ValueError(f"k_stack must have shape {expected}, got {tuple(k_stack_data.path.shape)}")

    if original.batch_size == 0:
        empty_like = np.empty_like if original.type_ == "numpy" else torch.empty_like
        return (empty_like(path1) if left_deriv else None, empty_like(path2) if right_deriv else None)

    same = path1 is path2
    path1, path2 = _maybe_transform_pair(path1, path2, same, time_aug, lead_lag, end_time, n_jobs)
    data = MultiplePathInputHandler([path1, path2], False, False, end_time, ["path1", "path2"])
    torch_path1 = _ensure_3d(torch.as_tensor(data.path[0]))
    torch_path2 = _ensure_3d(torch.as_tensor(data.path[1]))

    if _state is not None:
        if method != "polynomial":
            raise ValueError("_state is only supported for the polynomial method")
        expected_state = (data.batch_size, *data.length)
        if tuple(_state.shape) != expected_state:
            raise ValueError("invalid solver state shape")
        if _state.dtype != torch_path1.dtype or _state.device != torch_path1.device:
            raise ValueError("solver state must match path dtype and device")
        _state = _state.contiguous()

    derivs = torch.as_tensor(derivs_data.path if return_grid else derivs_data.data)
    if method == "polynomial":
        derivs = derivs.reshape(data.batch_size, *(data.length if return_grid else ()))
        pairs = scaled_pairs(torch_path1, torch_path2, same and correction1 is correction2,
                             corrections, channels, static_kernel, order, n_jobs, fits=_fits)
        ld, rd = pairs.backprop(derivs, return_grid, (left_deriv, right_deriv), state=_state)
    elif corrections is not None:
        ld, rd = corrected_backprop_torch(
            derivs, torch_path1, torch_path2, corrections, channels, static_kernel,
            depth, dyadic_order_1, dyadic_order_2, return_grid, left=left_deriv, right=right_deriv)
    else:
        static_kernel, ctx, gram = branched_increment_gram(static_kernel, torch_path1, torch_path2)
        gram_derivs = branched_gram_deriv(
            derivs_data, data, gram, k_stack_data, depth,
            dyadic_order_1, dyadic_order_2, return_grid, n_jobs)
        ld = static_kernel.grad_x(ctx, gram_derivs) if left_deriv else None
        rd = static_kernel.grad_y(ctx, gram_derivs) if right_deriv else None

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
        depth: Optional[int] = None,
        dyadic_order: Optional[Union[int, tuple]] = None,
        *,
        method: str = "finite_difference",
        order: Optional[int] = None,
        static_kernel: Optional[StaticKernel] = None,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.,
        correction1: Optional[Union[np.ndarray, torch.Tensor]] = None,
        correction2: Optional[Union[np.ndarray, torch.Tensor]] = None,
        left_deriv: bool = True,
        right_deriv: bool = False,
        k_stack: Union[np.ndarray, torch.Tensor] = None,
        n_jobs: int = 1,
        return_grid: bool = False,
        max_batch: int = -1,
        _fits=None,
) -> Union[np.ndarray, torch.Tensor, Tuple[np.ndarray, np.ndarray], Tuple[torch.Tensor, torch.Tensor]]:
    """
    Backpropagates through :func:`pysiglib.branched_sig_kernel_gram`.

    ``depth``, ``method``, ``dyadic_order`` and ``order`` must match the forward
    pass. Polynomial grids are evaluated at the original path vertices.
    ``k_stack`` is supported only for finite differences.
    """
    if method != "finite_difference" and k_stack is not None:
        raise ValueError("k_stack is only supported for finite differences")
    do1, do2, order = _parse_branched_kernel_method(
        method, depth, dyadic_order, order, return_grid)
    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_type(left_deriv, "left_deriv", bool)
    check_type(right_deriv, "right_deriv", bool)
    if not (left_deriv or right_deriv):
        return None, None

    check_n_jobs(n_jobs)
    check_type(max_batch, "max_batch", int)
    if max_batch == 0 or max_batch < -1:
        raise ValueError("max_batch must be a positive integer or -1")

    corrections = check_corrections(
        (correction1, correction2), (path1, path2), depth, method, static_kernel, lead_lag)
    if corrections is not None and k_stack is not None:
        raise ValueError("k_stack is not supported with corrections")
    symmetric = path1 is path2
    batch_shape_1 = tuple(path1.shape[:-2])
    batch_shape_2 = batch_shape_1 if symmetric else tuple(path2.shape[:-2])
    channels = path1.shape[-1]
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
    gl1 = dyadic_grid_length(data.length[0], do1)
    gl2 = dyadic_grid_length(data.length[1], do2)

    derivs_data = PathInputHandler(derivs, False, False, 0., "derivs") if return_grid else ScalarInputHandler(derivs, True, "derivs")
    check_handlers_compatible(data, derivs_data, "derivs, path1 and path2", check_batch=False)
    derivs = torch.as_tensor(derivs_data.path if return_grid else derivs_data.data)
    expected = (batch1, batch2, gl1, gl2) if return_grid else (batch1, batch2)
    if tuple(derivs.shape) != expected:
        raise ValueError(f"derivs must have shape {expected}, got {tuple(derivs.shape)}")
    if k_stack is not None:
        k_stack_data = PathInputHandler(k_stack, False, False, 0., "k_stack")
        check_handlers_compatible(data, k_stack_data, "k_stack, path1 and path2", check_batch=False)
        k_stack = torch.as_tensor(k_stack_data.path)
        expected = (batch1, batch2, depth + 1, gl1, gl2)
        if tuple(k_stack.shape) != expected:
            raise ValueError(f"k_stack must have shape {expected}, got {tuple(k_stack.shape)}")

    path1 = torch.as_tensor(data.path[0])
    path2 = torch.as_tensor(data.path[1])

    n_pairs = batch1 * batch2
    idx_i = torch.arange(batch1, device=path1.device).repeat_interleave(batch2)
    idx_j = torch.arange(batch2, device=path1.device).repeat(batch1)
    if method == "polynomial" and n_pairs:
        path1, path2 = _maybe_transform_pair(path1, path2, symmetric, time_aug, lead_lag, end_time, n_jobs)
        pairs = scaled_pairs(path1, path2, symmetric and correction1 is correction2,
                             corrections, channels, static_kernel, order, n_jobs, max_batch, _fits)
        ld, rd = pairs.backprop(derivs.reshape(n_pairs, *derivs.shape[2:]), return_grid,
                                (left_deriv, right_deriv), (idx_i, idx_j))
        if time_aug or lead_lag:
            opts = dict(time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)
            ld = transform_path_backprop(ld, **opts) if left_deriv else None
            rd = transform_path_backprop(rd, **opts) if right_deriv else None
    else:
        ld = torch.zeros_like(path1) if left_deriv else None
        rd = torch.zeros_like(path2) if right_deriv else None
        # Left and right cotangents are independent even for a self-Gram.
        if corrections is None:
            chunk_size = _auto_gram_chunk_size(max_batch, batch1, batch2, gl1, gl2, *data.length, data.dtype, True)
        else:
            chunk_size = corrected_chunk_size(
                max_batch, n_pairs, gl1 * gl2, corrections, data.dimension, path1.element_size(), depth)
        c1, c2 = corrections or (None, None)
        for start in range(0, n_pairs, chunk_size):
            ci, cj = idx_i[start:start + chunk_size], idx_j[start:start + chunk_size]
            ld_, rd_ = branched_sig_kernel_backprop(
                derivs[ci, cj], path1[ci], path2[cj], depth, dyadic_order,
                static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
                correction1=select(c1, ci), correction2=select(c2, cj),
                left_deriv=left_deriv, right_deriv=right_deriv,
                k_stack=None if k_stack is None else k_stack[ci, cj], n_jobs=n_jobs, return_grid=return_grid)
            if left_deriv:
                ld.index_add_(0, ci, ld_.to(ld.dtype))
            if right_deriv:
                rd.index_add_(0, cj, rd_.to(rd.dtype))

    if ld is not None:
        ld = ld.reshape(*batch_shape_1, *ld.shape[-2:])
    if rd is not None:
        rd = rd.reshape(*batch_shape_2, *rd.shape[-2:])

    if data.type_ == "numpy":
        return (ld.numpy() if ld is not None else None), (rd.numpy() if rd is not None else None)
    return ld, rd
