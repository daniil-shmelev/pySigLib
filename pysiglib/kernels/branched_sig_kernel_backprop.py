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
from ..basis.sig_length import aug_dim
from ..load_siglib import _pysiglib
from .._core.param_checks import check_kernel_input, check_n_jobs, check_type, dyadic_grid_length
from .sig_kernel import _auto_gram_chunk_size, _ensure_3d, _maybe_transform_pair, _path_lengths
from .static_kernels import StaticKernel
from ..sig.transform_path_backprop import transform_path_backprop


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
    path1, path2 = _pysiglib.check_kernel_paths(path1, path2)
    corrections = check_corrections(
        (correction1, correction2), (path1, path2), depth, method, static_kernel, lead_lag)
    if corrections is not None and k_stack is not None:
        raise ValueError("k_stack is not supported with corrections")

    channels = path1.shape[-1]
    batch_shape = tuple(path1.shape[:-2])
    l1, l2 = _path_lengths(path1, path2, lead_lag)
    grid_shape = (dyadic_grid_length(l1, dyadic_order_1), dyadic_grid_length(l2, dyadic_order_2))
    derivs = check_kernel_input(derivs, "derivs", path1, batch_shape + (grid_shape if return_grid else ()),
                                check_size_only=not return_grid and len(batch_shape) <= 1)
    if k_stack is not None:
        expected = batch_shape + (depth + 1, *grid_shape)
        k_stack = torch.as_tensor(check_kernel_input(k_stack, "k_stack", path1, expected))

    if 0 in batch_shape:
        empty_like = np.empty_like if isinstance(path1, np.ndarray) else torch.empty_like
        return (empty_like(path1) if left_deriv else None, empty_like(path2) if right_deriv else None)

    same = path1 is path2
    p1, p2 = _maybe_transform_pair(path1, path2, same, time_aug, lead_lag, end_time, n_jobs)
    torch_path1 = _ensure_3d(torch.as_tensor(p1))
    torch_path2 = _ensure_3d(torch.as_tensor(p2))
    batch_size = len(torch_path1)

    if _state is not None:
        if method != "polynomial":
            raise ValueError("_state is only supported for the polynomial method")
        expected_state = (batch_size, l1, l2)
        if tuple(_state.shape) != expected_state:
            raise ValueError("invalid solver state shape")
        if _state.dtype != torch_path1.dtype or _state.device != torch_path1.device:
            raise ValueError("solver state must match path dtype and device")
        _state = _state.contiguous()

    derivs = torch.as_tensor(derivs).reshape(batch_size, *(grid_shape if return_grid else ()))
    if method == "polynomial":
        pairs = scaled_pairs(torch_path1, torch_path2, same and correction1 is correction2,
                             corrections, channels, static_kernel, order, n_jobs, fits=_fits)
        ld, rd = pairs.backprop(derivs, return_grid, (left_deriv, right_deriv), state=_state)
    elif corrections is not None:
        ld, rd = corrected_backprop_torch(
            derivs, torch_path1, torch_path2, corrections, channels, static_kernel,
            depth, dyadic_order_1, dyadic_order_2, return_grid, left=left_deriv, right=right_deriv)
    else:
        static_kernel, ctx, gram = branched_increment_gram(static_kernel, torch_path1, torch_path2)
        gram_derivs = _pysiglib.branched_sig_kernel_backprop_gram(
            gram, derivs, k_stack, (batch_size,), torch_path1.shape[-1], depth,
            dyadic_order_1, dyadic_order_2, return_grid, n_jobs)
        ld = static_kernel.grad_x(ctx, gram_derivs) if left_deriv else None
        rd = static_kernel.grad_y(ctx, gram_derivs) if right_deriv else None

    if lead_lag or time_aug:
        ld = transform_path_backprop(ld, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs) if left_deriv else None
        rd = transform_path_backprop(rd, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs) if right_deriv else None

    if left_deriv:
        ld = ld.reshape(path1.shape)
    if right_deriv:
        rd = rd.reshape(path2.shape)
    if isinstance(path1, np.ndarray):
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

    path1, path2 = _pysiglib.check_kernel_paths(path1, path2, is_gram=True)
    corrections = check_corrections(
        (correction1, correction2), (path1, path2), depth, method, static_kernel, lead_lag)
    if corrections is not None and k_stack is not None:
        raise ValueError("k_stack is not supported with corrections")

    symmetric = path1 is path2
    is_numpy = isinstance(path1, np.ndarray)
    channels = path1.shape[-1]
    batch_shape_1 = tuple(path1.shape[:-2])
    batch_shape_2 = tuple(path2.shape[:-2])
    batch_shape = batch_shape_1 + batch_shape_2
    l1, l2 = _path_lengths(path1, path2, lead_lag)
    gl1, gl2 = dyadic_grid_length(l1, do1), dyadic_grid_length(l2, do2)
    expected = batch_shape + ((gl1, gl2) if return_grid else ())
    derivs = check_kernel_input(derivs, "derivs", path1, expected)
    if k_stack is not None:
        expected = batch_shape + (depth + 1, gl1, gl2)
        k_stack = check_kernel_input(k_stack, "k_stack", path1, expected)

    path1 = _ensure_3d(torch.as_tensor(path1))
    path2 = path1 if symmetric else _ensure_3d(torch.as_tensor(path2))
    batch1, batch2 = len(path1), len(path2)
    derivs = torch.as_tensor(derivs).reshape(batch1, batch2, *derivs.shape[len(batch_shape):])
    if k_stack is not None:
        k_stack = torch.as_tensor(k_stack).reshape(batch1, batch2, depth + 1, gl1, gl2)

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
            chunk_size = _auto_gram_chunk_size(max_batch, batch1, batch2, gl1, gl2, l1, l2, path1.dtype, True)
        else:
            chunk_size = corrected_chunk_size(
                max_batch, n_pairs, gl1 * gl2, corrections, aug_dim(channels, time_aug, lead_lag), path1.element_size(), depth)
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

    if is_numpy:
        return (ld.numpy() if ld is not None else None), (rd.numpy() if rd is not None else None)
    return ld, rd
