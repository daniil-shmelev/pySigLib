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

import warnings
from typing import Optional, Union

import numpy as np
import torch

from ._branched_correction import (
    check_corrections,
    corrected_chunk_size,
    corrected_kernel_torch,
    select,
)
from ._branched_polynomial import branched_increment_gram, scaled_pairs
from .._core.data_handlers import GridOutputHandler, MultiplePathInputHandler, ScalarOutputHandler, call_cuda
from ..load_siglib import (
    CPSIG_BRANCHED_SIG_KERNEL,
    CUSIG_BRANCHED_SIG_KERNEL,
)
from .._core.error_codes import err_msg
from .._core.param_checks import (
    check_n_jobs,
    check_non_neg,
    check_type,
    dyadic_grid_length,
)
from .sig_kernel import (
    _array_ptr,
    _auto_gram_chunk_size,
    _ensure_3d,
    _has_non_finite,
    _maybe_transform_pair,
    _parse_sig_kernel_method,
    _safe_normalize,
)
from .static_kernels import StaticKernel


# Polynomial order for corrections. Its error is far below single precision on fine paths.
_DEFAULT_ORDER = 2


def _parse_branched_kernel_method(method, depth, dyadic_order, order=None, return_grid=False):
    """Validate the method and return both dyadic orders and the polynomial order."""
    if method == "polynomial":
        if depth is not None:
            raise ValueError("method='polynomial' computes the infinite-depth kernel; omit depth or select method='finite_difference'")
        if dyadic_order is not None:
            raise ValueError("dyadic_order is not supported when method='polynomial'")
        if order is None:
            return 0, 0, _DEFAULT_ORDER
        if type(order) is not int:
            raise TypeError("order must be of type int")
        if order < 0 or order > 15:
            raise ValueError("order must be between 0 and 15")
        return 0, 0, order
    if method != "finite_difference":
        raise ValueError("method must be 'polynomial' or 'finite_difference'")
    if depth is None:
        raise ValueError("depth is required when method='finite_difference'")
    check_type(depth, "depth", int)
    check_non_neg(depth, "depth")
    return *_parse_sig_kernel_method(method, dyadic_order, order, return_grid), None


def branched_sig_kernel(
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
        n_jobs: int = 1,
        return_grid: bool = False,
        normalize: bool = False,
        _return_state: bool = False,
        _save_fits=None,
) -> Union[np.ndarray, torch.Tensor]:
    """
    Computes a single branched signature kernel or a batch of branched
    signature kernels.

    This is the non-planar BCK branched rough path kernel of Chevyrev and
    Oberhauser. It uses the depth recursion
    ``K_0 = 1`` and ``K_m = exp(integral K_{m-1} dk)`` with the same
    static-kernel increment abstraction as :func:`pysiglib.sig_kernel`.
    The parameter ``depth`` truncates forests by tree depth, not by the
    number of nodes. With ``method="polynomial"``, omit ``depth`` and
    ``dyadic_order``: the transformed kernel ``W = 1/sqrt(K)`` is propagated
    cell by cell, by polynomials of the given ``order`` if there are corrections and in closed form otherwise.
    The polynomial method scales each piecewise linear feature path by a single
    factor a in (0, 1] so that its largest prefix self-kernel is 4 - 3*a**2.
    This changes the kernel even on small paths and bounds every grid entry
    between 1/4 and 4 in exact arithmetic for positive semidefinite static
    kernels. Grids use the scale fitted to the entire path. The optional
    terminal normalization is applied afterwards. Finite differences
    retain the original, unscaled depth recursion.

    :param path1: First path or batch of paths, shape ``(..., length_1, dimension)``.
    :type path1: numpy.ndarray | torch.Tensor
    :param path2: Second path or batch of paths, shape ``(..., length_2, dimension)``.
    :type path2: numpy.ndarray | torch.Tensor
    :param depth: Forest depth truncation for finite differences. Must be omitted for ``method="polynomial"``.
    :type depth: int | None
    :param method: ``"finite_difference"`` (default) or ``"polynomial"``. The polynomial method computes the infinite-depth kernel on adaptively scaled feature paths.
    :param dyadic_order: Refinement order or pair, required for finite differences only.
    :type dyadic_order: int | tuple | None
    :param order: Order of the polynomials for paths with corrections, from 0 to 15 (default 2). Without
        corrections every cell is solved in closed form, and the order has no effect. With them, each cell is
        solved by polynomials of this order, and halving the step divides the error by about ``4**(order + 1)``.
    :type order: int | None
    :param static_kernel: Static kernel. If ``None``, the linear kernel is used.
    :type static_kernel: None | pysiglib.StaticKernel
    :param time_aug: Whether to time augment the paths.
    :type time_aug: bool
    :param lead_lag: Whether to apply the lead-lag transformation.
    :type lead_lag: bool
    :param end_time: End time for time augmentation.
    :type end_time: float
    :param correction1: Optional per-segment corrections of level :math:`\\geq 2` for ``path1``, in the
        format of the ``correction`` argument of :func:`pysiglib.branched_sig`. The kernel is then the
        inner product of the corrected branched signatures. For the Ito lift of a Brownian path with
        covariance :math:`\\Sigma`, pass :math:`-\\frac{1}{2}\\Sigma\\,\\Delta t` on each segment.
        Requires a linear static kernel. With ``method="polynomial"`` the correction is scaled along with
        the path, level :math:`k` by ``a**k``. With finite differences, the highest level supplied
        cannot exceed ``depth``. Gradients treat corrections as constants.
    :type correction1: numpy.ndarray | torch.Tensor | None
    :param correction2: Corrections for ``path2``. To compare two paths under the same lift, pass
        corrections for both.
    :type correction2: numpy.ndarray | torch.Tensor | None
    :param n_jobs: Number of CPU worker threads.
    :type n_jobs: int
    :param return_grid: Return the kernel grid; polynomial grids use the original transformed path vertices.
    :type return_grid: bool
    :param normalize: If ``True``, normalizes by
        ``sqrt(K(x, x) * K(y, y))``. Cannot be used with ``return_grid=True``.
    :type normalize: bool
    :return: Branched signature kernel value or grid.
    :rtype: numpy.ndarray | torch.Tensor
    """
    dyadic_order_1, dyadic_order_2, order = _parse_branched_kernel_method(
        method, depth, dyadic_order, order, return_grid)
    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_n_jobs(n_jobs)
    if normalize and return_grid:
        raise ValueError("normalize=True cannot be used with return_grid=True")

    if _return_state and (method != "polynomial" or normalize):
        raise ValueError("_return_state requires the polynomial method without normalization")

    corrections = check_corrections(
        (correction1, correction2), (path1, path2), depth, method, static_kernel, lead_lag)
    channels = path1.shape[-1]
    path1, path2 = _maybe_transform_pair(
        path1, path2, path1 is path2, time_aug, lead_lag, end_time, n_jobs)

    data = MultiplePathInputHandler([path1, path2], False, False, 0., ["path1", "path2"])

    if not min(data.length):
        raise ValueError("path lengths must be positive")
    if not return_grid:
        result = ScalarOutputHandler(data)
    else:
        dyadic_len_1 = dyadic_grid_length(data.length[0], dyadic_order_1)
        dyadic_len_2 = dyadic_grid_length(data.length[1], dyadic_order_2)
        result = GridOutputHandler(dyadic_len_1, dyadic_len_2, data)

    same = path1 is path2 and correction1 is correction2
    state = None
    if _return_state and corrections is None:
        state = torch.as_tensor(data.path[0]).new_empty((data.batch_size, *data.length))
    if data.batch_size == 0:
        return (result.data, state) if _return_state else result.data

    def as_output(values):
        values = values.reshape(result.data.shape)
        return values.numpy() if data.type_ == "numpy" else values

    torch_path1 = _ensure_3d(torch.as_tensor(data.path[0]))
    torch_path2 = _ensure_3d(torch.as_tensor(data.path[1]))
    if method == "polynomial":
        # The solver checks every value itself.
        pairs = scaled_pairs(torch_path1, torch_path2, same, corrections, channels, static_kernel, order, n_jobs)
        if _save_fits is not None:
            _save_fits.extend(pairs.fits)
        values = as_output(pairs.kernel(return_grid, state))
        if normalize:
            k1, k2 = map(as_output, pairs.diagonals())
            values = _safe_normalize(values, k1, k2, "branched_sig_kernel(normalize=True)")
        return (values, state) if _return_state else values

    def corrected(p1, p2, c1, c2, grid):
        with torch.no_grad():
            return as_output(corrected_kernel_torch(
                p1, p2, (c1, c2), channels, static_kernel, depth, dyadic_order_1, dyadic_order_2, grid))

    if corrections is not None:
        result.data = corrected(torch_path1, torch_path2, *corrections, return_grid)
    else:
        _, _, gram = branched_increment_gram(static_kernel, torch_path1, torch_path2)
        args = (_array_ptr(gram, data.dtype), result.data_ptr, data.batch_size, data.dimension,
                *data.length, depth, dyadic_order_1, dyadic_order_2, return_grid)
        if data.device == "cpu":
            err_code = CPSIG_BRANCHED_SIG_KERNEL[data.dtype](*args, n_jobs)
        else:
            err_code = call_cuda(CUSIG_BRANCHED_SIG_KERNEL[data.dtype], data.torch_device, *args)
        if err_code:
            raise RuntimeError("Error in pysiglib.branched_sig_kernel: " + err_msg(err_code, result.device))

    if _has_non_finite(result.data):
        warnings.warn(
            "branched_sig_kernel produced NaN or Inf values. This is typically "
            "caused by large static-kernel increments. Consider scaling paths "
            "or using a bounded static kernel.",
            RuntimeWarning,
            stacklevel=2,
        )

    if normalize:
        def diagonal(path, torch_path, correction):
            if corrections is not None:
                return corrected(torch_path, torch_path, correction, correction, False)
            return branched_sig_kernel(path, path, depth, dyadic_order, static_kernel=static_kernel, n_jobs=n_jobs)

        c1, c2 = corrections or (None, None)
        k1 = diagonal(path1, torch_path1, c1)
        k2 = k1 if same else diagonal(path2, torch_path2, c2)
        result.data = _safe_normalize(result.data, k1, k2, "branched_sig_kernel(normalize=True)")

    return result.data


def branched_sig_kernel_gram(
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
        n_jobs: int = 1,
        max_batch: int = -1,
        return_grid: bool = False,
        normalize: bool = False,
        _save_fits=None,
) -> Union[np.ndarray, torch.Tensor]:
    """
    Computes a Gram matrix of branched signature kernels.

    :param path1: First path batch, shape ``(*batch_shape_1, length_1, dimension)``.
    :type path1: numpy.ndarray | torch.Tensor
    :param path2: Second path batch, shape ``(*batch_shape_2, length_2, dimension)``.
    :type path2: numpy.ndarray | torch.Tensor
    :param depth: Forest depth truncation for finite differences. Must be omitted for ``method="polynomial"``.
    :type depth: int | None
    :param method: ``"finite_difference"`` (default) or ``"polynomial"``. The polynomial method computes the infinite-depth kernel on adaptively scaled feature paths.
    :param dyadic_order: Refinement order or pair, required for finite differences only.
    :type dyadic_order: int | tuple | None
    :param order: Order of the polynomials for paths with corrections, from 0 to 15 (default 2). Without
        corrections every cell is solved in closed form, and the order has no effect. With them, each cell is
        solved by polynomials of this order, and halving the step divides the error by about ``4**(order + 1)``.
    :type order: int | None
    :param max_batch: Maximum side length of pair chunks. ``-1`` selects a chunk size from the temporary memory budget.
    :type max_batch: int
    :param correction1: Corrections for ``path1``, as in :func:`branched_sig_kernel`.
    :type correction1: numpy.ndarray | torch.Tensor | None
    :param correction2: Corrections for ``path2``. For a self-Gram pass the same object twice.
    :type correction2: numpy.ndarray | torch.Tensor | None
    :param return_grid: If ``True``, returns final-depth grids per pair.
    :type return_grid: bool
    :param normalize: If ``True``, normalizes the Gram matrix.
    :type normalize: bool
    :return: Gram matrix of branched signature kernels.
    :rtype: numpy.ndarray | torch.Tensor
    """
    do1, do2, order = _parse_branched_kernel_method(method, depth, dyadic_order, order, return_grid)
    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_n_jobs(n_jobs)
    check_type(max_batch, "max_batch", int)
    if max_batch == 0 or max_batch < -1:
        raise ValueError("max_batch must be a positive integer or -1")
    if normalize and return_grid:
        raise ValueError("normalize=True cannot be used with return_grid=True")

    corrections = check_corrections(
        (correction1, correction2), (path1, path2), depth, method, static_kernel, lead_lag)
    symmetric = path1 is path2 and correction1 is correction2
    batch_shape_1 = tuple(path1.shape[:-2])
    batch_shape_2 = batch_shape_1 if symmetric else tuple(path2.shape[:-2])
    channels = path1.shape[-1]

    path1 = _ensure_3d(path1)
    path2 = path1 if symmetric else _ensure_3d(path2)

    data = MultiplePathInputHandler([path1, path2], time_aug, lead_lag, end_time, ["path1", "path2"], False)

    path1 = torch.as_tensor(data.path[0])
    path2 = torch.as_tensor(data.path[1])

    batch1 = path1.shape[0]
    batch2 = path2.shape[0]

    gl1 = dyadic_grid_length(data.length[0], do1)
    gl2 = dyadic_grid_length(data.length[1], do2)
    symmetric = symmetric and do1 == do2

    if batch1 == 0 or batch2 == 0:
        out_shape = batch_shape_1 + batch_shape_2
        if return_grid:
            out_shape = out_shape + (gl1, gl2)
        res = torch.empty(out_shape, dtype=path1.dtype, device=path1.device)
        return res.numpy() if data.type_ == "numpy" else res

    if method == "polynomial":
        path1, path2 = _maybe_transform_pair(path1, path2, symmetric, time_aug, lead_lag, end_time, n_jobs)
        pairs = scaled_pairs(path1, path2, symmetric, corrections, channels, static_kernel, order, n_jobs, max_batch)
        if _save_fits is not None:
            _save_fits.extend(pairs.fits)

    if symmetric:
        idx_i, idx_j = torch.triu_indices(batch1, batch1, device=path1.device)
    else:
        idx_i = torch.arange(batch1, device=path1.device).repeat_interleave(batch2)
        idx_j = torch.arange(batch2, device=path2.device).repeat(batch1)

    if return_grid:
        res = torch.empty(batch1, batch2, gl1, gl2, dtype=path1.dtype, device=path1.device)
    else:
        res = torch.empty(batch1, batch2, dtype=path1.dtype, device=path1.device)

    def finite_difference(p1, p2, c1, c2):
        return branched_sig_kernel(
            p1, p2, depth, dyadic_order, static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, correction1=c1, correction2=c2, n_jobs=n_jobs, return_grid=return_grid)

    def finite_difference_chunks():
        if corrections is None:
            chunk_size = _auto_gram_chunk_size(
                max_batch, batch1, batch2, gl1, gl2, *data.length, data.dtype, return_grid)
        else:
            chunk_size = corrected_chunk_size(
                max_batch, batch1 * batch2, gl1 * gl2, corrections, data.dimension, path1.element_size())
        for start in range(0, len(idx_i), chunk_size):
            chunk = slice(start, start + chunk_size)
            ci, cj = idx_i[chunk], idx_j[chunk]
            yield chunk, finite_difference(path1[ci], path2[cj], select(c1, ci), select(c2, cj))

    c1, c2 = corrections or (None, None)
    chunks = (pairs.kernel_chunks(return_grid, (idx_i, idx_j)) if method == "polynomial"
              else finite_difference_chunks())
    for chunk, k in chunks:
        ci, cj = idx_i[chunk], idx_j[chunk]
        if symmetric:
            res[cj, ci] = k.transpose(-2, -1) if return_grid else k
        res[ci, cj] = k

    if normalize:
        if symmetric:
            d1 = d2 = res.diagonal()
        elif method == "polynomial":
            d1, d2 = pairs.diagonals()
        else:
            d1, d2 = finite_difference(path1, path1, c1, c1), finite_difference(path2, path2, c2, c2)
        res = _safe_normalize(res, d1.unsqueeze(1), d2.unsqueeze(0), "branched_sig_kernel_gram(normalize=True)")

    out_shape = batch_shape_1 + batch_shape_2
    if return_grid:
        out_shape = out_shape + (res.shape[-2], res.shape[-1])
    res = res.reshape(out_shape) if out_shape else res.squeeze()

    if data.type_ == "numpy":
        return res.numpy()
    return res
