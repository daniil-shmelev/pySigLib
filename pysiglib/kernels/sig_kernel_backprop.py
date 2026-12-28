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

import numpy as np
import torch

from ..sig.transform_path_backprop import transform_path_backprop
from .sig_kernel import (
    sig_kernel, _ensure_3d, _validate_gram_tensor, _parse_sig_kernel_method,
    _builtin_static_kernel_spec, _use_fused_sig_kernel_paths,
    _auto_gram_chunk_size, _maybe_transform_pair, _path_lengths,
)
from .._core.param_checks import check_type, check_n_jobs, check_kernel_input, dyadic_grid_length
from ..load_siglib import _pysiglib
from .static_kernels import StaticKernel, LinearKernel, Context

def _fused_sig_kernel_paths_backprop(
        p1_arr, p2_arr, derivs_arr, is_gram, symmetric,
        do1, do2, k_type, k_param,
        left_deriv, right_deriv, time_aug, lead_lag, end_time, n_jobs, func_name
):
    p1_arr, p2_arr = _maybe_transform_pair(p1_arr, p2_arr, p1_arr is p2_arr, time_aug, lead_lag, end_time, n_jobs)
    ld, rd = _pysiglib.sig_kernel_paths_backprop(
        p1_arr, p2_arr, derivs_arr, is_gram, symmetric,
        do1, do2, k_type, k_param, left_deriv, right_deriv, n_jobs, func_name)
    if lead_lag or time_aug:
        ld = transform_path_backprop(ld, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs) if left_deriv else None
        rd = transform_path_backprop(rd, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs) if right_deriv else None
    return ld, rd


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
    if _state is not None and method != "polynomial":
        raise ValueError("_state is only supported for method='polynomial'")
    if static_kernel is not None and not isinstance(static_kernel, StaticKernel):
        raise ValueError("kernel must be a child class of pysiglib.StaticKernel")

    if method == "finite_difference" and not return_grid and k_grid is None:
        builtin_spec = _builtin_static_kernel_spec(static_kernel)
        if builtin_spec is not None and _use_fused_sig_kernel_paths(
            path1, dyadic_order_1, dyadic_order_2, False, builtin_spec[0], time_aug, lead_lag
        ):
            return _fused_sig_kernel_paths_backprop(
                path1, path2, derivs, False, False,
                dyadic_order_1, dyadic_order_2, builtin_spec[0], builtin_spec[1],
                left_deriv, right_deriv, time_aug, lead_lag, end_time, n_jobs, "sig_kernel_backprop")

    path1, path2 = _pysiglib.check_kernel_paths(path1, path2)
    batch_shape = tuple(path1.shape[:-2])
    l1, l2 = _path_lengths(path1, path2, lead_lag)
    grid_shape = batch_shape + (dyadic_grid_length(l1, dyadic_order_1), dyadic_grid_length(l2, dyadic_order_2))
    derivs = check_kernel_input(derivs, "derivs", path1, grid_shape if return_grid else batch_shape,
                                check_size_only=not return_grid and len(batch_shape) <= 1)
    if k_grid is not None and method != "polynomial":
        k_grid = check_kernel_input(k_grid, "k_grid", path1, grid_shape)
    if _state is not None:
        if not isinstance(_state, torch.Tensor):
            raise TypeError("_state must be a torch.Tensor")
        if _state.dtype != path1.dtype or _state.device != path1.device:
            raise ValueError("_state, path1 and path2 must have the same dtype and device")
        if not _state.is_contiguous():
            raise ValueError("_state must be contiguous")

    if 0 in batch_shape:
        empty_like = np.empty_like if isinstance(path1, np.ndarray) else torch.empty_like
        return (empty_like(path1) if left_deriv else None, empty_like(path2) if right_deriv else None)

    p1, p2 = _maybe_transform_pair(path1, path2, path1 is path2, time_aug, lead_lag, end_time, n_jobs)
    p1, p2 = _ensure_3d(torch.as_tensor(p1)), _ensure_3d(torch.as_tensor(p2))
    ctx = Context()
    sk = LinearKernel() if static_kernel is None else static_kernel
    gram = _validate_gram_tensor(sk(ctx, p1, p2), p1, p2)

    if method == "finite_difference":
        if k_grid is None:
            k_grid = _pysiglib.sig_kernel_from_gram(
                gram, batch_shape, p1.shape[-1], dyadic_order_1, dyadic_order_2, True, False, n_jobs)
        else:
            k_grid = torch.as_tensor(k_grid)
    else:
        k_grid = None

    gram_derivs = _pysiglib.sig_kernel_backprop_gram(
        gram, torch.as_tensor(derivs), k_grid, _state, (len(p1),), p1.shape[-1],
        dyadic_order_1, dyadic_order_2, method == "polynomial", 0 if order is None else order,
        return_grid, n_jobs)

    ld = sk.grad_x(ctx, gram_derivs) if left_deriv else None
    rd = sk.grad_y(ctx, gram_derivs) if right_deriv else None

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

    if method == "finite_difference" and not return_grid and k_grid is None:
        builtin_spec = _builtin_static_kernel_spec(static_kernel)
        if builtin_spec is not None and _use_fused_sig_kernel_paths(
            path1, do1, do2, True, builtin_spec[0], time_aug, lead_lag
        ):
            return _fused_sig_kernel_paths_backprop(
                path1, path2, derivs, True, (symmetric and do1 == do2),
                do1, do2, builtin_spec[0], builtin_spec[1],
                left_deriv, right_deriv, time_aug, lead_lag, end_time, n_jobs, "sig_kernel_gram_backprop")

    path1, path2 = _pysiglib.check_kernel_paths(path1, path2, is_gram=True)
    is_numpy = isinstance(path1, np.ndarray)
    batch_shape_1 = tuple(path1.shape[:-2])
    batch_shape_2 = tuple(path2.shape[:-2])
    l1, l2 = _path_lengths(path1, path2, lead_lag)
    gl1, gl2 = dyadic_grid_length(l1, do1), dyadic_grid_length(l2, do2)
    batch_shape = batch_shape_1 + batch_shape_2
    grid_shape = batch_shape + (gl1, gl2)
    derivs = check_kernel_input(derivs, "derivs", path1, grid_shape if return_grid else batch_shape)
    if k_grid is not None and method != "polynomial":
        k_grid = check_kernel_input(k_grid, "k_grid", path1, grid_shape)

    path1 = _ensure_3d(torch.as_tensor(path1))
    path2 = path1 if symmetric else _ensure_3d(torch.as_tensor(path2))
    batch1, batch2 = len(path1), len(path2)
    derivs = torch.as_tensor(derivs).reshape(batch1, batch2, *derivs.shape[len(batch_shape):])
    if k_grid is not None:
        k_grid = torch.as_tensor(k_grid).reshape(batch1, batch2, gl1, gl2)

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
        max_batch, batch1, batch2, gl1, gl2, l1, l2, path1.dtype, method == "finite_difference")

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

    if is_numpy:
        return (ld.numpy() if ld is not None else None), (rd.numpy() if rd is not None else None)
    return ld, rd

