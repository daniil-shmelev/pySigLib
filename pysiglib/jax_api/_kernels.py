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

from __future__ import annotations

from functools import partial
from typing import Optional

import numpy as np

from ._common import jax, jnp, _ensure_3d, _prepare_correction_jax
from ._branched_polynomial import fit_scale, generators, match_levels, scaled_kernel
from ._sig import transform_path
from .static_kernels_jax import LinearKernel, RBFKernel, ScaledLinearKernel
from ..kernels.static_kernels import StaticKernel as _TorchStaticKernel
from ..kernels.sig_kernel import (
    sig_kernel as sig_kernel_forward,
    sig_kernel_gram as sig_kernel_gram_forward,
    _parse_sig_kernel_method,
)
from ..kernels._branched_correction import correction_levels, corrected_kernel
from ..kernels.branched_sig_kernel import (
    branched_sig_kernel as branched_sig_kernel_forward,
    branched_sig_kernel_gram as branched_sig_kernel_gram_forward,
    _parse_branched_kernel_method,
)
from .._core.param_checks import check_type, check_n_jobs
from ._ffi import (
    ensure_registered,
    sig_kernel_pde_ffi_call,
    sig_kernel_pde_backprop_ffi_call,
    sig_kernel_poly_pde_ffi_call,
    sig_kernel_poly_pde_backprop_ffi_call,
    branched_sig_kernel_pde_ffi_call,
    branched_sig_kernel_pde_backprop_ffi_call,
    branched_sig_kernel_poly_scale_ffi_call,
    branched_sig_kernel_poly_pde_ffi_call,
    branched_sig_kernel_poly_pde_backprop_ffi_call,
)


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4, 5))
def _sig_kernel_pde(gram, dimension, dyadic_order_1, dyadic_order_2, return_grid, n_jobs):
    return sig_kernel_pde_ffi_call(gram, dimension, dyadic_order_1, dyadic_order_2, return_grid, n_jobs)


def _sig_kernel_pde_fwd(gram, dimension, dyadic_order_1, dyadic_order_2, return_grid, n_jobs):
    k_grid = sig_kernel_pde_ffi_call(gram, dimension, dyadic_order_1, dyadic_order_2, True, n_jobs)
    result = k_grid if return_grid else k_grid[..., -1, -1]
    return result, (gram, k_grid)


def _sig_kernel_pde_bwd(dimension, dyadic_order_1, dyadic_order_2, return_grid, n_jobs, residual, cotangent):
    gram, k_grid = residual
    grad_gram = sig_kernel_pde_backprop_ffi_call(
        gram, cotangent, k_grid, dimension, dyadic_order_1, dyadic_order_2, return_grid, n_jobs
    )
    return (grad_gram,)


_sig_kernel_pde.defvjp(_sig_kernel_pde_fwd, _sig_kernel_pde_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4))
def _sig_kernel_poly_pde(gram, dimension, order, return_grid, n_jobs):
    result, _ = sig_kernel_poly_pde_ffi_call(
        gram, dimension, order, return_grid, n_jobs)
    return result


def _sig_kernel_poly_pde_fwd(gram, dimension, order, return_grid, n_jobs):
    result, state = sig_kernel_poly_pde_ffi_call(
        gram, dimension, order, return_grid, n_jobs)
    return result, (gram, state)


def _sig_kernel_poly_pde_bwd(
    dimension, order, return_grid, n_jobs, residual, cotangent
):
    gram, state = residual
    grad_gram = sig_kernel_poly_pde_backprop_ffi_call(
        gram, cotangent, state, dimension, order, return_grid, n_jobs)
    return (grad_gram,)


_sig_kernel_poly_pde.defvjp(
    _sig_kernel_poly_pde_fwd, _sig_kernel_poly_pde_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4, 5, 6))
def _branched_sig_kernel_pde(gram, dimension, depth, dyadic_order_1, dyadic_order_2, return_grid, n_jobs):
    return branched_sig_kernel_pde_ffi_call(
        gram, dimension, depth, dyadic_order_1, dyadic_order_2, return_grid, n_jobs)


def _branched_sig_kernel_pde_fwd(gram, dimension, depth, dyadic_order_1, dyadic_order_2, return_grid, n_jobs):
    result = branched_sig_kernel_pde_ffi_call(
        gram, dimension, depth, dyadic_order_1, dyadic_order_2, return_grid, n_jobs)
    return result, gram


def _branched_sig_kernel_pde_bwd(dimension, depth, dyadic_order_1, dyadic_order_2, return_grid, n_jobs, gram, cotangent):
    empty_stack = jnp.empty((0,), dtype=gram.dtype)
    grad_gram = branched_sig_kernel_pde_backprop_ffi_call(
        gram, cotangent, empty_stack, dimension, depth,
        dyadic_order_1, dyadic_order_2, return_grid, n_jobs)
    return (grad_gram,)


_branched_sig_kernel_pde.defvjp(_branched_sig_kernel_pde_fwd, _branched_sig_kernel_pde_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3))
def _branched_sig_kernel_poly_pde(gram, dimension, return_grid, n_jobs):
    result, _ = branched_sig_kernel_poly_pde_ffi_call(
        gram, dimension, return_grid, n_jobs, save_state=False)
    return result


def _branched_sig_kernel_poly_pde_fwd(gram, dimension, return_grid, n_jobs):
    result, state = branched_sig_kernel_poly_pde_ffi_call(
        gram, dimension, return_grid, n_jobs)
    return result, (gram, state)


def _branched_sig_kernel_poly_pde_bwd(
    dimension, return_grid, n_jobs, residual, cotangent
):
    gram, state = residual
    grad_gram = branched_sig_kernel_poly_pde_backprop_ffi_call(
        gram, cotangent, state, dimension, return_grid, n_jobs)
    return (grad_gram,)


_branched_sig_kernel_poly_pde.defvjp(
    _branched_sig_kernel_poly_pde_fwd, _branched_sig_kernel_poly_pde_bwd)


# ---------------------------------------------------------------------------
# sig_kernel (public API composing static kernel + PDE solve)


def _resolve_jax_static_kernel(static_kernel):
    if static_kernel is None:
        return LinearKernel()
    if isinstance(static_kernel, _TorchStaticKernel):
        raise TypeError(
            "Received a PyTorch pysiglib.StaticKernel in pysiglib.jax_api. "
            "Use the corresponding kernel from pysiglib.jax_api (or subclass "
            "pysiglib.jax_api.StaticKernel)."
        )
    if not callable(static_kernel):
        raise TypeError("static_kernel must be a pysiglib.jax_api.StaticKernel or callable(x, y).")
    return static_kernel


def _jax_kernel_gram(
    pair_kernel_fn,
    path1,
    path2,
    *,
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    n_jobs: int,
    max_batch: int,
    return_grid: bool,
    normalize: bool,
):
    batch_shape_1 = tuple(path1.shape[:-2])
    batch_shape_2 = tuple(path2.shape[:-2])

    path1 = _ensure_3d(path1)
    path2 = _ensure_3d(path2)
    batch2 = path2.shape[0]

    if time_aug or lead_lag:
        path1 = transform_path(path1, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)
        path2 = transform_path(path2, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)

    if max_batch == -1 or max_batch >= batch2:
        def _row(p1_single):
            p1_batch = jnp.broadcast_to(p1_single[None], (batch2,) + p1_single.shape)
            return pair_kernel_fn(p1_batch, path2, return_grid=return_grid)
    else:
        padding = (-batch2) % max_batch
        padded_batch2 = batch2 + padding
        path2_chunks = jnp.pad(path2, ((0, padding), (0, 0), (0, 0)), mode="edge")
        path2_chunks = path2_chunks.reshape((-1, max_batch) + path2.shape[1:])

        def _row(p1_single):
            def _chunk(p2_chunk):
                p1_batch = jnp.broadcast_to(p1_single[None], (max_batch,) + p1_single.shape)
                return pair_kernel_fn(p1_batch, p2_chunk, return_grid=return_grid)

            row = jax.lax.map(_chunk, path2_chunks)
            row = row.reshape((padded_batch2,) + row.shape[2:])
            return row[:batch2]

    res = jax.lax.map(_row, path1)

    if normalize:
        diagonals = []
        for path in (path1, path2):
            batch = path.shape[0]
            if max_batch == -1 or max_batch >= batch:
                diagonal = pair_kernel_fn(path, path, return_grid=False)
            else:
                padding = (-batch) % max_batch
                padded_batch = batch + padding
                path_chunks = jnp.pad(path, ((0, padding), (0, 0), (0, 0)), mode="edge")
                path_chunks = path_chunks.reshape((-1, max_batch) + path.shape[1:])

                def _diagonal(chunk):
                    return pair_kernel_fn(chunk, chunk, return_grid=False)

                diagonal = jax.lax.map(_diagonal, path_chunks)
                diagonal = diagonal.reshape(padded_batch)[:batch]
            diagonals.append(diagonal)
        d1, d2 = diagonals
        res = res / jnp.sqrt(jnp.clip(d1[:, None] * d2[None, :], 1e-30))

    out_shape = batch_shape_1 + batch_shape_2
    if return_grid:
        out_shape = out_shape + (res.shape[-2], res.shape[-1])
    return res.reshape(out_shape) if out_shape else res.squeeze()


def sig_kernel(
    path1,
    path2,
    *,
    method="finite_difference",
    dyadic_order=None,
    order=None,
    static_kernel=None,
    time_aug: bool = False,
    lead_lag: bool = False,
    end_time: float = 1.0,
    n_jobs: int = 1,
    return_grid: bool = False,
    normalize: bool = False,
):
    ensure_registered()

    path1 = jnp.asarray(path1)
    path2 = jnp.asarray(path2)

    if path1.ndim < 2 or path2.ndim < 2:
        raise ValueError("path1 and path2 must have at least rank 2.")
    if path1.ndim != path2.ndim:
        raise ValueError("path1 and path2 must have the same ndim.")
    if path1.shape[:-2] != path2.shape[:-2]:
        raise ValueError("path1 and path2 must have the same batch shape.")
    if path1.shape[-1] != path2.shape[-1]:
        raise ValueError("path1 and path2 must have the same dimension.")

    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_n_jobs(n_jobs)
    if normalize and return_grid:
        raise ValueError("normalize=True cannot be used with return_grid=True")
    do1, do2 = _parse_sig_kernel_method(method, dyadic_order, order, return_grid)
    sk = _resolve_jax_static_kernel(static_kernel)

    if time_aug or lead_lag:
        path1 = transform_path(path1, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)
        path2 = transform_path(path2, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)

    batch_shape = path1.shape[:-2]
    p1 = _ensure_3d(path1)
    p2 = _ensure_3d(path2)
    gram = sk(p1, p2)

    dimension = p1.shape[-1]
    if method == "polynomial":
        result = _sig_kernel_poly_pde(
            gram, dimension, order, return_grid, n_jobs)
    else:
        result = _sig_kernel_pde(
            gram, dimension, do1, do2, return_grid, n_jobs)

    if normalize:
        k1 = sig_kernel(p1, p1, dyadic_order=dyadic_order, method=method, order=order,
                        static_kernel=sk, n_jobs=n_jobs)
        k2 = sig_kernel(p2, p2, dyadic_order=dyadic_order, method=method, order=order,
                        static_kernel=sk, n_jobs=n_jobs)
        result = result / jnp.sqrt(jnp.clip(k1 * k2, 1e-30))

    if return_grid:
        return result.reshape((*batch_shape, result.shape[-2], result.shape[-1]))
    return result.reshape(batch_shape)


sig_kernel.__doc__ = sig_kernel_forward.__doc__


def sig_kernel_gram(
    path1,
    path2,
    *,
    method="finite_difference",
    dyadic_order=None,
    order=None,
    static_kernel=None,
    time_aug: bool = False,
    lead_lag: bool = False,
    end_time: float = 1.0,
    n_jobs: int = 1,
    max_batch: int = -1,
    return_grid: bool = False,
    normalize: bool = False,
):
    ensure_registered()

    path1 = jnp.asarray(path1)
    path2 = jnp.asarray(path2)

    if path1.ndim < 2 or path2.ndim < 2:
        raise ValueError(
            "path1 and path2 must have at least 2 dimensions (length, dimension)."
        )

    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_type(max_batch, "max_batch", int)
    if max_batch == 0 or max_batch < -1:
        raise ValueError("max_batch must be a positive integer or -1")
    if normalize and return_grid:
        raise ValueError("normalize=True cannot be used with return_grid=True")
    _parse_sig_kernel_method(method, dyadic_order, order, return_grid)

    def _pair(p1, p2, *, return_grid):
        return sig_kernel(
            p1, p2, dyadic_order=dyadic_order, method=method, order=order,
            static_kernel=static_kernel, n_jobs=n_jobs, return_grid=return_grid,
        )

    return _jax_kernel_gram(
        _pair, path1, path2,
        time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
        n_jobs=n_jobs, max_batch=max_batch, return_grid=return_grid, normalize=normalize,
    )


sig_kernel_gram.__doc__ = sig_kernel_gram_forward.__doc__


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def _branched_scale(gram, n_jobs):
    return branched_sig_kernel_poly_scale_ffi_call(gram, n_jobs)[..., 0]


def _branched_scale_fwd(gram, n_jobs):
    fit = branched_sig_kernel_poly_scale_ffi_call(gram, n_jobs)
    return fit[..., 0], (gram, fit)


def _branched_scale_bwd(n_jobs, residual, cotangent):
    # Implicit derivative of K_active(a²G) + 3a² = 4.
    gram, fit = residual
    a = fit[..., 0]
    scaled = gram * (a * a)[..., None, None]
    mask = jax.nn.one_hot(fit[..., 1].astype(jnp.int32), gram.shape[-1] + 1, dtype=gram.dtype)
    seed = mask[..., :, None] * mask[..., None, :]
    h = branched_sig_kernel_poly_pde_backprop_ffi_call(
        scaled, seed, jnp.empty((0,), dtype=gram.dtype), 1, True, n_jobs)
    denom = 2 * jnp.sum(h * scaled, axis=(-2, -1)) + 6 * a * a
    return (h * (-cotangent * a**3 / denom)[..., None, None],)


_branched_scale.defvjp(_branched_scale_fwd, _branched_scale_bwd)


def _branched_increments(kernel, x, y):
    gram = kernel(x, y)
    if gram.shape != (*x.shape[:-2], x.shape[-2] - 1, y.shape[-2] - 1) or gram.dtype != x.dtype:
        raise ValueError("static kernel increments must match the path shape and dtype")
    return gram


def _condition_branched_linear(path, kernel):
    # Match the power-of-two overflow safeguard in the NumPy/PyTorch interface.
    if type(kernel) not in (LinearKernel, ScaledLinearKernel) or path.shape[1] < 2:
        return path
    scale_sq = kernel._scale_sq if type(kernel) is ScaledLinearKernel else 1.
    if not scale_sq:
        return path
    size = jnp.max(jnp.abs(jnp.diff(path * .5, axis=1)), axis=(1, 2), keepdims=True)
    keep = 20 if path.dtype == jnp.float32 else 40
    exponent = jnp.floor(jnp.log2(jnp.maximum(size, 1))) + int(np.floor(np.log2(scale_sq) / 2))
    return path / jax.lax.stop_gradient(jnp.exp2(jnp.maximum(exponent - keep, 0)))


def _branched_solver(method, depth, dyadic_orders, order, kernel, corrected, channels, return_grid, n_jobs):
    """Return ``fit(path, correction)`` and ``solve(x, y, a, b, correction1, correction2, grid=return_grid)``.

    ``fit`` returns the scales ``a`` and ``b`` of the paths, which finite differences do not use.
    ``channels`` counts the channels before any transform, which are the ones that corrections refer to.
    """
    scale = float(getattr(kernel, "_scale_sq", 1.)) ** .5

    def fit(path, correction):
        if method != "polynomial":
            return jnp.ones(len(path), path.dtype)
        if corrected:
            return fit_scale(generators(path, correction, channels, scale), path.shape[-1], order, n_jobs)
        if type(kernel) is RBFKernel:  # which loses precision far from the origin
            path = path - jax.lax.stop_gradient(path[:, :1])
        return _branched_scale(_branched_increments(kernel, path, path), n_jobs)

    def solve(x, y, a, b, correction1, correction2, grid=return_grid):
        dimension, pairs = x.shape[-1], ((x, correction1), (y, correction2))
        if method == "polynomial":
            if corrected:
                gens = match_levels(*(generators(p, c, channels, scale) for p, c in pairs), dimension)
                return scaled_kernel(*gens, a, b, dimension, order, grid, n_jobs).astype(x.dtype)
            if type(kernel) is RBFKernel:
                origin = jax.lax.stop_gradient(x[:, :1])
                x, y = x - origin, y - origin
            gram = _branched_increments(kernel, x, y) * (a * b)[:, None, None]
            return _branched_sig_kernel_poly_pde(gram, dimension, grid, n_jobs)
        if corrected:
            gens = [correction_levels(jnp, c, p, channels, scale) for p, c in pairs]
            return corrected_kernel(jnp, *gens, depth, *dyadic_orders, grid)
        gram = _branched_increments(kernel, x, y)
        return _branched_sig_kernel_pde(gram, dimension, depth, *dyadic_orders, grid, n_jobs)

    return fit, solve


def _branched_corrections(corrections, paths, depth, method, kernel, lead_lag):
    """Validate corrections and expand them to one array of shape ``(batch, segments, C)`` per path.

    Returns ``None`` if both are empty.
    """
    if all(c is None or not jnp.size(c) for c in corrections):
        return None
    if type(kernel) not in (LinearKernel, ScaledLinearKernel):
        raise ValueError("correction1 and correction2 are only supported for linear static kernels")
    result = []
    for name, correction, path in zip(("correction1", "correction2"), corrections, paths):
        try:
            # Every level is allowed at infinite depth.
            limit = jnp.size(correction) + 1 if method == "polynomial" and correction is not None else depth
            correction = _prepare_correction_jax(correction, path, limit, lead_lag)
        except (TypeError, ValueError) as error:
            raise type(error)(f"{name}: {str(error).replace('degree', 'depth')}") from None
        batch, segments = int(np.prod(path.shape[:-2])), path.shape[-2] - 1
        if correction.ndim > 3:
            correction = correction.reshape(-1, *correction.shape[-2:])
        width = correction.shape[-1]
        shape = (batch, segments, width)
        # As in branched_sig, corrections carry no derivative.
        result.append(jax.lax.stop_gradient(jnp.broadcast_to(correction, shape)) if width else jnp.zeros(shape, path.dtype))
    return tuple(result)


def branched_sig_kernel(
    path1,
    path2,
    depth: Optional[int] = None,
    dyadic_order=None,
    *,
    method="finite_difference",
    order: Optional[int] = None,
    static_kernel=None,
    time_aug: bool = False,
    lead_lag: bool = False,
    end_time: float = 1.0,
    correction1=None,
    correction2=None,
    n_jobs: int = 1,
    return_grid: bool = False,
    normalize: bool = False,
):
    ensure_registered()

    symmetric = path1 is path2
    path1 = jnp.asarray(path1)
    path2 = jnp.asarray(path2)

    if path1.ndim < 2 or path2.ndim < 2:
        raise ValueError("path1 and path2 must have at least rank 2.")
    if path1.ndim != path2.ndim:
        raise ValueError("path1 and path2 must have the same ndim.")

    if path1.shape[:-2] != path2.shape[:-2]:
        raise ValueError("path1 and path2 must have the same batch shape.")
    if path1.shape[-1] != path2.shape[-1]:
        raise ValueError("path1 and path2 must have the same dimension.")
    if not path1.shape[-2] or not path2.shape[-2] or not path1.shape[-1]:
        raise ValueError("path lengths and channel dimensions must be positive")
    if path1.dtype != path2.dtype or path1.dtype not in (jnp.float32, jnp.float64):
        raise ValueError("paths must have the same float32 or float64 dtype")

    do1, do2, polynomial_order = _parse_branched_kernel_method(
        method, depth, dyadic_order, order, return_grid)
    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_n_jobs(n_jobs)
    if normalize and return_grid:
        raise ValueError("normalize=True cannot be used with return_grid=True")
    static_kernel = _resolve_jax_static_kernel(static_kernel)
    corrections = _branched_corrections(
        (correction1, correction2), (path1, path2), depth, method, static_kernel, lead_lag)
    symmetric = symmetric and correction1 is correction2
    fit, solve = _branched_solver(method, depth, (do1, do2), polynomial_order, static_kernel,
                                  corrections is not None, path1.shape[-1], return_grid, n_jobs)

    if time_aug or lead_lag:
        path1 = transform_path(path1, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)
        path2 = transform_path(path2, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)

    batch = path1.shape[:-2]
    path1 = _ensure_3d(path1)
    path2 = path1 if symmetric else _ensure_3d(path2)
    if method == "polynomial" and corrections is None:
        path1 = _condition_branched_linear(path1, static_kernel)
        path2 = path1 if symmetric else _condition_branched_linear(path2, static_kernel)
    c1, c2 = corrections or (None, None)
    a = fit(path1, c1)
    b = a if symmetric else fit(path2, c2)
    result = solve(path1, path2, a, b, c1, c2)
    if normalize:
        k1 = solve(path1, path1, a, a, c1, c1, False)
        k2 = k1 if symmetric else solve(path2, path2, b, b, c2, c2, False)
        result = result / jnp.sqrt(jnp.clip(k1 * k2, 1e-30))

    return result.reshape(batch + result.shape[1:])


branched_sig_kernel.__doc__ = branched_sig_kernel_forward.__doc__


def branched_sig_kernel_gram(
    path1,
    path2,
    depth: Optional[int] = None,
    dyadic_order=None,
    *,
    method="finite_difference",
    order: Optional[int] = None,
    static_kernel=None,
    time_aug: bool = False,
    lead_lag: bool = False,
    end_time: float = 1.0,
    correction1=None,
    correction2=None,
    n_jobs: int = 1,
    max_batch: int = -1,
    return_grid: bool = False,
    normalize: bool = False,
):
    ensure_registered()
    symmetric = path1 is path2
    path1 = jnp.asarray(path1)
    path2 = jnp.asarray(path2)

    if path1.ndim < 2 or path2.ndim < 2:
        raise ValueError("path1 and path2 must have at least 2 dimensions.")

    do1, do2, polynomial_order = _parse_branched_kernel_method(
        method, depth, dyadic_order, order, return_grid)
    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_type(max_batch, "max_batch", int)
    if max_batch == 0 or max_batch < -1:
        raise ValueError("max_batch must be a positive integer or -1")
    if normalize and return_grid:
        raise ValueError("normalize=True cannot be used with return_grid=True")
    static_kernel = _resolve_jax_static_kernel(static_kernel)

    corrections = _branched_corrections(
        (correction1, correction2), (path1, path2), depth, method, static_kernel, lead_lag)
    symmetric = symmetric and correction1 is correction2
    fit, solve = _branched_solver(method, depth, (do1, do2), polynomial_order, static_kernel,
                                  corrections is not None, path1.shape[-1], return_grid, n_jobs)
    batch_shape_1 = tuple(path1.shape[:-2])
    batch_shape_2 = tuple(path2.shape[:-2])

    path1 = _ensure_3d(path1)
    path2 = _ensure_3d(path2)

    if time_aug or lead_lag:
        path1 = transform_path(path1, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)
        path2 = transform_path(path2, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)

    def batched(fn, *arrays):
        count = arrays[0].shape[0]
        if max_batch == -1 or max_batch >= count:
            return fn(*arrays)
        # Pad only the last chunk. The padded values are discarded before differentiation.
        size = count + (-count) % max_batch
        indices = jnp.minimum(jnp.arange(size), count-1).reshape(-1, max_batch)
        parts = jax.lax.map(lambda i: fn(*(v[i] for v in arrays)), indices)
        return parts.reshape((size,) + parts.shape[2:])[:count]

    if method == "polynomial" and corrections is None:
        path1 = _condition_branched_linear(path1, static_kernel)
        path2 = path1 if symmetric else _condition_branched_linear(path2, static_kernel)

    # Give every path its own, possibly empty, correction so that chunks index all inputs alike.
    c1, c2 = corrections or (jnp.zeros((len(path1), 0, 0), path1.dtype), jnp.zeros((len(path2), 0, 0), path2.dtype))
    a = batched(fit, path1, c1)
    b = a if symmetric else batched(fit, path2, c2)

    def row(item):
        x, ax, cx = item
        def chunk(y, by, cy):
            return solve(jnp.broadcast_to(x, (len(y),) + x.shape), y, jnp.broadcast_to(ax, by.shape), by,
                         jnp.broadcast_to(cx, (len(y),) + cx.shape), cy)
        return batched(chunk, path2, b, c2)

    res = jax.lax.map(row, (path1, a, c1))
    if normalize:
        def diagonal(x, ax, cx):
            return solve(x, x, ax, ax, cx, cx)
        d1 = batched(diagonal, path1, a, c1)
        d2 = d1 if symmetric else batched(diagonal, path2, b, c2)
        res = res / jnp.sqrt(jnp.clip(d1[:, None] * d2[None, :], 1e-30))

    out_shape = batch_shape_1 + batch_shape_2
    if return_grid:
        out_shape = out_shape + (res.shape[-2], res.shape[-1])
    res = res.reshape(out_shape) if out_shape else res.squeeze()
    return res


branched_sig_kernel_gram.__doc__ = branched_sig_kernel_gram_forward.__doc__
