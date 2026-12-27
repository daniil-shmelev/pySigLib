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

from ._common import (
    jax,
    jnp,
    _prepend_scalar_one,
    _strip_scalar,
    _infer_branched_scalar_term_jax,
    _validate_shape,
    _validate_sig_shape,
    _prepare_correction_jax,
    _displacement_to_path,
)
from ._sig import transform_path
from ..branched.branched_sig import (
    branched_sig as branched_sig_forward,
    branched_sig_combine as branched_sig_combine_forward,
)
from ..branched.branched_sig_coef import (
    _branched_coef_data,
    branched_sig_coef as branched_sig_coef_forward,
)
from ..branched.branched_log_sig import (
    _resolve_branched_log_sig_method,
    branched_log_sig as branched_log_sig_forward,
    branched_log_sig_length,
    branched_sig_to_log_sig as branched_sig_to_log_sig_forward,
)
from ..branched.linear_branched_sig import linear_branched_sig as linear_branched_sig_forward
from ..branched.linear_branched_log_sig import linear_branched_log_sig as linear_branched_log_sig_forward
from ..branched.branched_sig_join import branched_sig_join as branched_sig_join_forward
from ..branched.branched_log_sig_join import branched_log_sig_join as branched_log_sig_join_forward
from .._core.param_checks import check_type, check_non_neg, check_n_jobs
from ._ffi import (
    _augmented_dim,
    ensure_registered,
    branched_sig_ffi_call,
    branched_sig_backprop_ffi_call,
    branched_sig_coef_ffi_call,
    branched_sig_coef_backprop_ffi_call,
    branched_sig_combine_ffi_call,
    branched_sig_combine_backprop_ffi_call,
    branched_sig_to_log_sig_ffi_call,
    branched_sig_to_log_sig_backprop_ffi_call,
    branched_log_sig_from_path_ffi_call,
    branched_log_sig_from_path_backprop_ffi_call,
    branched_log_sig_join_ffi_call,
    branched_log_sig_join_backprop_ffi_call,
)


@partial(jax.custom_vjp, nondiff_argnums=(1, 3, 4, 5, 6, 7, 8))
def _branched_sig_coef(
        path, tree_data, correction, max_nodes, time_aug, lead_lag,
        end_time, n_jobs, planar):
    return branched_sig_coef_ffi_call(
        path, correction, tree_data, max_nodes, time_aug, lead_lag,
        end_time, n_jobs, planar)


def _branched_sig_coef_fwd(
        path, tree_data, correction, max_nodes, time_aug, lead_lag,
        end_time, n_jobs, planar):
    coefs = branched_sig_coef_ffi_call(
        path, correction, tree_data, max_nodes, time_aug, lead_lag,
        end_time, n_jobs, planar)
    return coefs, (path, coefs, correction)


def _branched_sig_coef_bwd(
        tree_data, max_nodes, time_aug, lead_lag, end_time, n_jobs,
        planar, residual, cotangent):
    path, coefs, correction = residual
    grad = branched_sig_coef_backprop_ffi_call(
        path, coefs, cotangent, correction, tree_data, max_nodes,
        time_aug, lead_lag, end_time, n_jobs, planar)
    return grad, jnp.zeros_like(correction)


_branched_sig_coef.defvjp(
    _branched_sig_coef_fwd, _branched_sig_coef_bwd)


def branched_sig_coef(
    path,
    trees,
    *,
    time_aug: bool = False,
    lead_lag: bool = False,
    end_time: float = 1.0,
    planar: bool = False,
    correction=None,
    n_jobs: int = 1,
):
    """Compute selected branched-signature coefficients using JAX."""
    path = jnp.asarray(path)
    _validate_shape(path)
    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_type(end_time, "end_time", float)
    check_type(planar, "planar", bool)
    check_n_jobs(n_jobs)
    if lead_lag and path.shape[-2] == 0:
        raise ValueError("lead_lag requires a path with at least one point")

    augmented_dimension = _augmented_dim(path.shape[-1], time_aug, lead_lag)
    _, degree, tree_data = _branched_coef_data(
        trees, augmented_dimension, planar)
    correction = _prepare_correction_jax(
        correction, path, degree, lead_lag)
    ensure_registered()
    return _branched_sig_coef(
        path, tuple(tree_data), correction, degree, time_aug, lead_lag,
        end_time, n_jobs, planar)


branched_sig_coef.__doc__ = branched_sig_coef_forward.__doc__


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4, 5, 6, 7, 8))
def _branched_sig(path, correction, max_nodes, time_aug, lead_lag, end_time, n_jobs, planar, stream):
    return branched_sig_ffi_call(path, correction, max_nodes, time_aug, lead_lag, end_time, n_jobs, planar, stream)


def _branched_sig_fwd(path, correction, max_nodes, time_aug, lead_lag, end_time, n_jobs, planar, stream):
    bsig = branched_sig_ffi_call(path, correction, max_nodes, time_aug, lead_lag, end_time, n_jobs, planar, stream)
    return bsig, (path, bsig, correction)


def _branched_sig_bwd(max_nodes, time_aug, lead_lag, end_time, n_jobs, planar, stream, residual, cotangent):
    path, bsig, correction = residual
    grad = branched_sig_backprop_ffi_call(
        path, bsig, cotangent, correction, max_nodes, time_aug, lead_lag, end_time, n_jobs, planar, stream)
    return (grad, jnp.zeros_like(correction))


_branched_sig.defvjp(_branched_sig_fwd, _branched_sig_bwd)


def branched_sig(
    path,
    degree: int,
    *,
    time_aug: bool = False,
    lead_lag: bool = False,
    end_time: float = 1.0,
    planar: bool = False,
    scalar_term: bool = False,
    stream: bool = False,
    correction=None,
    n_jobs: int = 1,
):
    path = jnp.asarray(path)
    _validate_shape(path)

    check_type(degree, "degree", int)
    check_non_neg(degree, "degree")
    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_type(end_time, "end_time", float)
    check_type(planar, "planar", bool)
    check_type(stream, "stream", bool)
    check_n_jobs(n_jobs)
    correction = _prepare_correction_jax(correction, path, degree, lead_lag)
    ensure_registered()

    result = _branched_sig(path, correction, degree, time_aug, lead_lag, end_time, n_jobs, planar, stream)
    if not scalar_term:
        result = _strip_scalar(result)
    return result


branched_sig.__doc__ = branched_sig_forward.__doc__


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4, 5))
def _branched_sig_combine(bsig1, bsig2, dimension, max_nodes, n_jobs, planar):
    return branched_sig_combine_ffi_call(bsig1, bsig2, dimension, max_nodes, n_jobs, planar)


def _branched_sig_combine_fwd(bsig1, bsig2, dimension, max_nodes, n_jobs, planar):
    result = branched_sig_combine_ffi_call(bsig1, bsig2, dimension, max_nodes, n_jobs, planar)
    return result, (bsig1, bsig2)


def _branched_sig_combine_bwd(dimension, max_nodes, n_jobs, planar, residual, cotangent):
    bsig1, bsig2 = residual
    grad1, grad2 = branched_sig_combine_backprop_ffi_call(
        cotangent, bsig1, bsig2, dimension, max_nodes, n_jobs, planar
    )
    return (grad1, grad2)


_branched_sig_combine.defvjp(_branched_sig_combine_fwd, _branched_sig_combine_bwd)


def branched_sig_combine(
    bsig1,
    bsig2,
    dimension: int,
    degree: int,
    *,
    planar: bool = False,
    n_jobs: int = 1,
):
    ensure_registered()

    bsig1 = jnp.asarray(bsig1)
    bsig2 = jnp.asarray(bsig2)
    _validate_sig_shape(bsig1, "bsig1")
    _validate_sig_shape(bsig2, "bsig2")

    check_type(dimension, "dimension", int)
    check_non_neg(dimension, "dimension")
    check_type(degree, "degree", int)
    check_non_neg(degree, "degree")
    check_type(planar, "planar", bool)
    check_n_jobs(n_jobs)

    scalar_term = _infer_branched_scalar_term_jax(bsig1, dimension, degree, planar=planar)
    if not scalar_term:
        bsig1 = _prepend_scalar_one(bsig1)
        bsig2 = _prepend_scalar_one(bsig2)

    result = _branched_sig_combine(bsig1, bsig2, dimension, degree, n_jobs, planar)
    if not scalar_term:
        result = _strip_scalar(result)
    return result


branched_sig_combine.__doc__ = branched_sig_combine_forward.__doc__


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4, 5))
def _branched_sig_to_log_sig(bsig, dimension, degree, method, n_jobs, planar):
    return branched_sig_to_log_sig_ffi_call(
        bsig, dimension, degree, method, n_jobs, planar)


def _branched_sig_to_log_sig_fwd(
    bsig, dimension, degree, method, n_jobs, planar
):
    result = branched_sig_to_log_sig_ffi_call(
        bsig, dimension, degree, method, n_jobs, planar)
    return result, (bsig,)


def _branched_sig_to_log_sig_bwd(
    dimension, degree, method, n_jobs, planar, residual, cotangent
):
    bsig, = residual
    grad = branched_sig_to_log_sig_backprop_ffi_call(
        bsig, cotangent, dimension, degree, method, n_jobs, planar)
    return (grad,)


_branched_sig_to_log_sig.defvjp(_branched_sig_to_log_sig_fwd, _branched_sig_to_log_sig_bwd)


def branched_sig_to_log_sig(
    bsig,
    dimension: int,
    degree: int,
    *,
    time_aug: bool = False,
    lead_lag: bool = False,
    planar: bool = False,
    method: Optional[int] = None,
    n_jobs: int = 1,
):
    ensure_registered()

    bsig = jnp.asarray(bsig)
    _validate_sig_shape(bsig, "bsig")

    check_type(dimension, "dimension", int)
    check_non_neg(dimension, "dimension")
    check_type(degree, "degree", int)
    check_non_neg(degree, "degree")
    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_type(planar, "planar", bool)
    check_n_jobs(n_jobs)
    method = _resolve_branched_log_sig_method(method, planar)
    if method == 3:
        raise ValueError(
            "method=3 is not supported in branched_sig_to_log_sig. "
            "Use branched_log_sig(path, degree, method=3) instead.")
    aug_dimension = _augmented_dim(dimension, time_aug, lead_lag)
    scalar_term = _infer_branched_scalar_term_jax(bsig, aug_dimension, degree, planar=planar)
    if not scalar_term:
        bsig = _prepend_scalar_one(bsig)

    result = _branched_sig_to_log_sig(
        bsig, aug_dimension, degree, method, n_jobs, planar)
    if method == 0 and not scalar_term:
        result = _strip_scalar(result)
    return result


branched_sig_to_log_sig.__doc__ = branched_sig_to_log_sig_forward.__doc__


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4))
def _branched_log_sig_from_path(path, dimension, degree, n_jobs, stream):
    return branched_log_sig_from_path_ffi_call(
        path, dimension, degree, n_jobs, stream)


def _branched_log_sig_from_path_fwd(path, dimension, degree, n_jobs, stream):
    result = branched_log_sig_from_path_ffi_call(
        path, dimension, degree, n_jobs, stream)
    return result, (path,)


def _branched_log_sig_from_path_bwd(
        dimension, degree, n_jobs, stream, residual, cotangent):
    path, = residual
    grad = branched_log_sig_from_path_backprop_ffi_call(
        cotangent, path, dimension, degree, n_jobs, stream)
    return (grad,)


_branched_log_sig_from_path.defvjp(
    _branched_log_sig_from_path_fwd,
    _branched_log_sig_from_path_bwd,
)


def branched_log_sig(
    path,
    degree: int,
    *,
    time_aug: bool = False,
    lead_lag: bool = False,
    end_time: float = 1.0,
    planar: bool = False,
    scalar_term: bool = False,
    stream: bool = False,
    method: Optional[int] = None,
    correction=None,
    n_jobs: int = 1,
):
    ensure_registered()
    path = jnp.asarray(path)
    _validate_shape(path)
    check_type(stream, "stream", bool)
    method = _resolve_branched_log_sig_method(method, planar)
    if method == 3:
        if path.shape[-2] == 0:
            raise ValueError(
                "branched_log_sig method 3 received an empty path")
        correction = _prepare_correction_jax(
            correction, path, degree, lead_lag)
        if correction.shape[0] != 0:
            raise ValueError(
                "correction is not supported with branched_log_sig method=3")
        if time_aug or lead_lag:
            path = transform_path(
                path, time_aug=time_aug, lead_lag=lead_lag,
                end_time=end_time, n_jobs=n_jobs)
        return _branched_log_sig_from_path(
            path, path.shape[-1], degree, n_jobs, stream)
    bsig = branched_sig(
        path, degree, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
        planar=planar, scalar_term=scalar_term, stream=stream, correction=correction, n_jobs=n_jobs)
    dimension = path.shape[-1]
    return branched_sig_to_log_sig(
        bsig, dimension, degree, time_aug=time_aug, lead_lag=lead_lag,
        planar=planar, method=method, n_jobs=n_jobs)


branched_log_sig.__doc__ = branched_log_sig_forward.__doc__


def linear_branched_sig(displacement, dimension: int, degree: int, *,
                        planar: bool = False, scalar_term: bool = False, n_jobs: int = 1):
    path = _displacement_to_path(displacement, dimension)
    return branched_sig(path, degree, planar=planar, scalar_term=scalar_term, n_jobs=n_jobs)


linear_branched_sig.__doc__ = linear_branched_sig_forward.__doc__


def linear_branched_log_sig(displacement, dimension: int, degree: int, *,
                            planar: bool = False, scalar_term: bool = False,
                            method: Optional[int] = None, n_jobs: int = 1):
    path = _displacement_to_path(displacement, dimension)
    return branched_log_sig(path, degree, planar=planar, scalar_term=scalar_term, method=method, n_jobs=n_jobs)


linear_branched_log_sig.__doc__ = linear_branched_log_sig_forward.__doc__


def branched_sig_join(bsig, displacement, dimension: int, degree: int, *,
                      planar: bool = False, prepend: bool = False, n_jobs: int = 1):
    check_type(prepend, "prepend", bool)
    bsig = jnp.asarray(bsig)
    displacement = jnp.asarray(displacement)
    _validate_sig_shape(bsig, "bsig")
    _validate_sig_shape(displacement, "displacement")
    if bsig.shape[:-1] != displacement.shape[:-1]:
        raise ValueError("bsig and displacement must have the same batch shape")
    if bsig.dtype != displacement.dtype:
        raise ValueError("bsig and displacement must have the same dtype")
    scalar_term = _infer_branched_scalar_term_jax(bsig, dimension, degree, planar=planar)
    segment = linear_branched_sig(displacement, dimension, degree, planar=planar, scalar_term=scalar_term, n_jobs=n_jobs)
    left, right = (segment, bsig) if prepend else (bsig, segment)
    return branched_sig_combine(left, right, dimension, degree, planar=planar, n_jobs=n_jobs)


branched_sig_join.__doc__ = branched_sig_join_forward.__doc__


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4, 5))
def _branched_log_sig_join(blogsig, displacement, dimension, degree, prepend, n_jobs):
    return branched_log_sig_join_ffi_call(blogsig, displacement, dimension, degree, n_jobs, prepend)


def _branched_log_sig_join_fwd(blogsig, displacement, dimension, degree, prepend, n_jobs):
    result = branched_log_sig_join_ffi_call(blogsig, displacement, dimension, degree, n_jobs, prepend)
    return result, (blogsig, displacement)


def _branched_log_sig_join_bwd(dimension, degree, prepend, n_jobs, residual, cotangent):
    blogsig, displacement = residual
    return branched_log_sig_join_backprop_ffi_call(cotangent, blogsig, displacement, dimension, degree, n_jobs, prepend)


_branched_log_sig_join.defvjp(_branched_log_sig_join_fwd, _branched_log_sig_join_bwd)


def branched_log_sig_join(blogsig, displacement, dimension: int, degree: int, *,
                          prepend: bool = False, n_jobs: int = 1):
    check_type(dimension, "dimension", int)
    check_non_neg(dimension, "dimension")
    check_type(degree, "degree", int)
    check_non_neg(degree, "degree")
    check_type(prepend, "prepend", bool)
    check_n_jobs(n_jobs)
    blogsig = jnp.asarray(blogsig)
    displacement = jnp.asarray(displacement)
    _validate_sig_shape(blogsig, "blogsig")
    _validate_sig_shape(displacement, "displacement")
    length = branched_log_sig_length(dimension, degree, planar=True)
    if blogsig.shape[-1] != length or displacement.shape[-1] != dimension:
        raise ValueError("incorrect log coordinate or displacement length")
    if blogsig.shape[:-1] != displacement.shape[:-1]:
        raise ValueError("blogsig and displacement must have the same batch shape")
    ensure_registered()
    return _branched_log_sig_join(blogsig, displacement, dimension, degree, prepend, n_jobs)


branched_log_sig_join.__doc__ = branched_log_sig_join_forward.__doc__
