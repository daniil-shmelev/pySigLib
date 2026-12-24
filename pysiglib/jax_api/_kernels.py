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

from ._common import jax, jnp, _ensure_3d
from ._sig import transform_path
from .static_kernels_jax import LinearKernel as _DefaultKernel
from ..kernels.static_kernels import StaticKernel as _TorchStaticKernel
from ..kernels.sig_kernel import (
    sig_kernel as sig_kernel_forward,
    sig_kernel_gram as sig_kernel_gram_forward,
    _parse_sig_kernel_method,
)
from ..kernels.branched_sig_kernel import (
    branched_sig_kernel as branched_sig_kernel_forward,
    branched_sig_kernel_gram as branched_sig_kernel_gram_forward,
    _parse_branched_kernel_method,
)
from .._core.param_checks import check_type, check_non_neg, check_n_jobs
from ._ffi import (
    ensure_registered,
    sig_kernel_pde_ffi_call,
    sig_kernel_pde_backprop_ffi_call,
    sig_kernel_poly_pde_ffi_call,
    sig_kernel_poly_pde_backprop_ffi_call,
    branched_sig_kernel_pde_ffi_call,
    branched_sig_kernel_pde_backprop_ffi_call,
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


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4, 5))
def _branched_sig_kernel_poly_pde(gram, dimension, depth, order, return_grid, n_jobs):
    result, _ = branched_sig_kernel_poly_pde_ffi_call(
        gram, dimension, depth, order, return_grid, n_jobs)
    return result


def _branched_sig_kernel_poly_pde_fwd(gram, dimension, depth, order, return_grid, n_jobs):
    result, state = branched_sig_kernel_poly_pde_ffi_call(
        gram, dimension, depth, order, return_grid, n_jobs)
    return result, (gram, state)


def _branched_sig_kernel_poly_pde_bwd(
    dimension, depth, order, return_grid, n_jobs, residual, cotangent
):
    gram, state = residual
    grad_gram = branched_sig_kernel_poly_pde_backprop_ffi_call(
        gram, cotangent, state, dimension, depth, order, return_grid, n_jobs)
    return (grad_gram,)


_branched_sig_kernel_poly_pde.defvjp(
    _branched_sig_kernel_poly_pde_fwd, _branched_sig_kernel_poly_pde_bwd)


def _resolve_jax_static_kernel(static_kernel):
    if static_kernel is None:
        return _DefaultKernel()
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


def branched_sig_kernel(
    path1,
    path2,
    depth: int,
    dyadic_order=None,
    *,
    method="finite_difference",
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

    check_type(depth, "depth", int)
    check_non_neg(depth, "depth")
    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_n_jobs(n_jobs)
    if normalize and return_grid:
        raise ValueError("normalize=True cannot be used with return_grid=True")
    do1, do2 = _parse_branched_kernel_method(method, dyadic_order, order, return_grid)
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
        result = _branched_sig_kernel_poly_pde(gram, dimension, depth, order, return_grid, n_jobs)
    else:
        result = _branched_sig_kernel_pde(gram, dimension, depth, do1, do2, return_grid, n_jobs)

    if normalize:
        k1 = branched_sig_kernel(p1, p1, depth, dyadic_order, method=method, order=order, static_kernel=sk, n_jobs=n_jobs)
        k2 = branched_sig_kernel(p2, p2, depth, dyadic_order, method=method, order=order, static_kernel=sk, n_jobs=n_jobs)
        result = result / jnp.sqrt(jnp.clip(k1 * k2, 1e-30))

    if return_grid:
        return result.reshape((*batch_shape, result.shape[-2], result.shape[-1]))
    return result.reshape(batch_shape)


branched_sig_kernel.__doc__ = branched_sig_kernel_forward.__doc__


def branched_sig_kernel_gram(
    path1,
    path2,
    depth: int,
    dyadic_order=None,
    *,
    method="finite_difference",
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
    path1 = jnp.asarray(path1)
    path2 = jnp.asarray(path2)

    if path1.ndim < 2 or path2.ndim < 2:
        raise ValueError("path1 and path2 must have at least 2 dimensions.")

    check_type(depth, "depth", int)
    check_non_neg(depth, "depth")
    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_type(max_batch, "max_batch", int)
    if max_batch == 0 or max_batch < -1:
        raise ValueError("max_batch must be a positive integer or -1")
    if normalize and return_grid:
        raise ValueError("normalize=True cannot be used with return_grid=True")

    _parse_branched_kernel_method(method, dyadic_order, order, return_grid)

    def _pair(p1, p2, *, return_grid):
        return branched_sig_kernel(
            p1, p2, depth=depth, dyadic_order=dyadic_order, method=method, order=order,
            static_kernel=static_kernel, n_jobs=n_jobs, return_grid=return_grid,
        )

    return _jax_kernel_gram(
        _pair, path1, path2,
        time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
        n_jobs=n_jobs, max_batch=max_batch, return_grid=return_grid, normalize=normalize,
    )


branched_sig_kernel_gram.__doc__ = branched_sig_kernel_gram_forward.__doc__
