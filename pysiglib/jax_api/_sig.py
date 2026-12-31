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
import numpy as np

from ._common import (
    jax,
    jnp,
    _prepend_scalar_one,
    _strip_scalar,
    _infer_scalar_term_jax,
    _validate_shape,
    _validate_sig_shape,
    _prepare_correction_jax,
)
from ..sig.sig import sig as sig_forward, _check_sig_method
from ..sig.sig import sig_combine as sig_combine_forward
from ..sig.transform_path import transform_path as transform_path_forward
from ..sig.sig_join import sig_join as sig_join_forward
from ..sig.linear_sig import linear_sig as linear_sig_forward
from ..sig.sig_coef import sig_coef as sig_coef_forward, _check_coef_method
from .._core.param_checks import check_type, check_non_neg, check_word_or_word_list, check_n_jobs
from ._ffi import (
    _augmented_dim,
    ensure_registered,
    sig_backprop_ffi_call,
    sig_ffi_call,
    sig_coef_ffi_call,
    sig_coef_backprop_ffi_call,
    sig_combine_ffi_call,
    sig_combine_backprop_ffi_call,
    sig_join_ffi_call,
    sig_join_backprop_ffi_call,
    transform_path_ffi_call,
    transform_path_backprop_ffi_call,
)


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4, 5, 6, 7, 8, 9))
def _sig(path, correction, degree, time_aug, lead_lag, end_time, n_jobs, method, ps_split, stream):
    return sig_ffi_call(path, correction, degree, time_aug, lead_lag, end_time, n_jobs, method, ps_split, stream)


def _sig_fwd(path, correction, degree, time_aug, lead_lag, end_time, n_jobs, method, ps_split, stream):
    sig_ = _sig(path, correction, degree, time_aug, lead_lag, end_time, n_jobs, method, ps_split, stream)
    return sig_, (path, sig_, correction)


def _sig_bwd(degree, time_aug, lead_lag, end_time, n_jobs, method, ps_split, stream, residual, cotangent):
    path, sig_, correction = residual
    grad = sig_backprop_ffi_call(path, sig_, cotangent, correction, degree, time_aug, lead_lag, end_time, n_jobs, method, ps_split, stream)
    return grad, jnp.zeros_like(correction)


_sig.defvjp(_sig_fwd, _sig_bwd)


def sig(
    path,
    degree: int,
    *,
    time_aug: bool = False,
    lead_lag: bool = False,
    end_time: float = 1.0,
    scalar_term: bool = False,
    stream: bool = False,
    correction=None,
    method="auto",
    ps_split=None,
    n_jobs: int = 1,
):
    ensure_registered()

    path = jnp.asarray(path)
    _validate_shape(path)

    check_type(degree, "degree", int)
    check_non_neg(degree, "degree")
    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_type(end_time, "end_time", float)
    check_type(stream, "stream", bool)
    check_n_jobs(n_jobs)
    method_code, ps_split = _check_sig_method(method, ps_split, degree, stream)

    correction = _prepare_correction_jax(correction, path, degree, lead_lag)
    result = _sig(path, correction, degree, time_aug, lead_lag, end_time, n_jobs, method_code, ps_split, stream)
    if not scalar_term:
        result = _strip_scalar(result)
    return result


sig.__doc__ = sig_forward.__doc__


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4))
def _sig_combine(sig1, sig2, dimension, degree, n_jobs):
    return sig_combine_ffi_call(sig1, sig2, dimension, degree, n_jobs)


def _sig_combine_fwd(sig1, sig2, dimension, degree, n_jobs):
    result = sig_combine_ffi_call(sig1, sig2, dimension, degree, n_jobs)
    return result, (sig1, sig2)


def _sig_combine_bwd(dimension, degree, n_jobs, residual, cotangent):
    sig1, sig2 = residual
    grad_sig1, grad_sig2 = sig_combine_backprop_ffi_call(
        cotangent, sig1, sig2, dimension, degree, n_jobs
    )
    return (grad_sig1, grad_sig2)


_sig_combine.defvjp(_sig_combine_fwd, _sig_combine_bwd)


def sig_combine(
    sig1,
    sig2,
    dimension: int,
    degree: int,
    *,
    time_aug: bool = False,
    lead_lag: bool = False,
    n_jobs: int = 1,
):
    ensure_registered()

    sig1 = jnp.asarray(sig1)
    sig2 = jnp.asarray(sig2)
    _validate_sig_shape(sig1, "sig1")
    _validate_sig_shape(sig2, "sig2")

    check_type(dimension, "dimension", int)
    check_non_neg(dimension, "dimension")
    check_type(degree, "degree", int)
    check_non_neg(degree, "degree")
    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_n_jobs(n_jobs)

    scalar_term = _infer_scalar_term_jax(sig1, dimension, degree, time_aug=time_aug, lead_lag=lead_lag)
    if not scalar_term:
        sig1 = _prepend_scalar_one(sig1)
        sig2 = _prepend_scalar_one(sig2)
    result = _sig_combine(sig1, sig2, _augmented_dim(dimension, time_aug, lead_lag), degree, n_jobs)
    if not scalar_term:
        result = _strip_scalar(result)
    return result


sig_combine.__doc__ = sig_combine_forward.__doc__


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4))
def _transform_path(path, time_aug, lead_lag, end_time, n_jobs):
    return transform_path_ffi_call(path, time_aug, lead_lag, end_time, n_jobs)


def _transform_path_fwd(path, time_aug, lead_lag, end_time, n_jobs):
    result = transform_path_ffi_call(path, time_aug, lead_lag, end_time, n_jobs)
    return result, (path.shape[-2], path.shape[-1])


def _transform_path_bwd(time_aug, lead_lag, end_time, n_jobs, residual, cotangent):
    orig_length, orig_dimension = residual
    grad = transform_path_backprop_ffi_call(
        cotangent, orig_dimension, orig_length, time_aug, lead_lag, end_time, n_jobs
    )
    return (grad,)


_transform_path.defvjp(_transform_path_fwd, _transform_path_bwd)


def transform_path(
    path,
    *,
    time_aug: bool = False,
    lead_lag: bool = False,
    end_time: float = 1.0,
    n_jobs: int = 1,
):
    ensure_registered()

    path = jnp.asarray(path)
    _validate_shape(path)

    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_type(end_time, "end_time", float)
    check_n_jobs(n_jobs)

    return _transform_path(path, time_aug, lead_lag, end_time, n_jobs)


transform_path.__doc__ = transform_path_forward.__doc__


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4, 5))
def _sig_join(sig_arr, displacement, dimension, degree, prepend, n_jobs):
    return sig_join_ffi_call(sig_arr, displacement, dimension, degree, prepend, n_jobs)


def _sig_join_fwd(sig_arr, displacement, dimension, degree, prepend, n_jobs):
    result = sig_join_ffi_call(sig_arr, displacement, dimension, degree, prepend, n_jobs)
    return result, (sig_arr, displacement)


def _sig_join_bwd(dimension, degree, prepend, n_jobs, residual, cotangent):
    sig_arr, displacement = residual
    return sig_join_backprop_ffi_call(
        cotangent, sig_arr, displacement, dimension, degree, prepend, n_jobs
    )


_sig_join.defvjp(_sig_join_fwd, _sig_join_bwd)


def sig_join(
    sig,
    displacement,
    dimension: int,
    degree: int,
    *,
    prepend: bool = False,
    n_jobs: int = 1,
):
    check_type(dimension, "dimension", int)
    check_non_neg(dimension, "dimension")
    check_type(degree, "degree", int)
    check_non_neg(degree, "degree")
    check_type(prepend, "prepend", bool)
    check_n_jobs(n_jobs)

    sig = jnp.asarray(sig)
    displacement = jnp.asarray(displacement)
    _validate_sig_shape(sig, "sig")
    _validate_sig_shape(displacement, "displacement")
    if displacement.shape[-1] != dimension:
        raise ValueError(
            f"displacement last-dim ({displacement.shape[-1]}) does not match dimension ({dimension})"
        )
    if sig.shape[:-1] != displacement.shape[:-1]:
        raise ValueError("sig and displacement must have the same batch shape")

    scalar_term = _infer_scalar_term_jax(sig, dimension, degree)
    ensure_registered()
    if not scalar_term:
        sig = _prepend_scalar_one(sig)
    result = _sig_join(sig, displacement, dimension, degree, prepend, n_jobs)
    if not scalar_term:
        result = _strip_scalar(result)
    return result


sig_join.__doc__ = sig_join_forward.__doc__


def linear_sig(
    displacement,
    dimension: int,
    degree: int,
    *,
    scalar_term: bool = False,
    n_jobs: int = 1,
):
    displacement = jnp.asarray(displacement)
    if displacement.shape[-1] != dimension:
        raise ValueError(
            f"displacement last-dim ({displacement.shape[-1]}) does not match dimension ({dimension})")
    zeros = jnp.zeros_like(displacement)
    path = jnp.stack([zeros, displacement], axis=-2)
    result = sig(path, degree, scalar_term=True, n_jobs=n_jobs)
    if not scalar_term:
        result = _strip_scalar(result)
    return result


linear_sig.__doc__ = linear_sig_forward.__doc__


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4, 5, 6, 7))
def _sig_coef(path, words, time_aug, lead_lag, end_time, n_jobs, method, prefixes):
    return sig_coef_ffi_call(path, words, time_aug, lead_lag, end_time, n_jobs, method, prefixes)


def _sig_coef_fwd(path, words, time_aug, lead_lag, end_time, n_jobs, method, prefixes):
    coefs = sig_coef_ffi_call(path, words, time_aug, lead_lag, end_time, n_jobs, method, prefixes)
    return coefs, (path, coefs)


def _sig_coef_bwd(words, time_aug, lead_lag, end_time, n_jobs, method, prefixes, residual, cotangent):
    path, coefs = residual
    grad = sig_coef_backprop_ffi_call(
        path, coefs, cotangent, words, time_aug, lead_lag, end_time, n_jobs, method
    )
    return (grad,)


_sig_coef.defvjp(_sig_coef_fwd, _sig_coef_bwd)


def sig_coef(
    path,
    words,
    *,
    time_aug: bool = False,
    lead_lag: bool = False,
    end_time: float = 1.0,
    prefixes: bool = False,
    method="ps",
    n_jobs: int = 1,
):
    ensure_registered()

    path = jnp.asarray(path)
    _validate_shape(path)

    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_type(end_time, "end_time", float)
    check_type(prefixes, "prefixes", bool)
    check_n_jobs(n_jobs)

    dimension = path.shape[-1]
    aug_dim = _augmented_dim(dimension, time_aug, lead_lag)

    words = check_word_or_word_list(words, aug_dim, "words")
    method_code = _check_coef_method(method)
    if not words:
        raise ValueError("words must be a non-empty list of multi-indices.")
    words = tuple(tuple(w) for w in words)
    coefs = _sig_coef(path, words, time_aug, lead_lag, end_time, n_jobs, method_code,
                      prefixes or method != "ps")
    if prefixes or method == "ps":
        return coefs
    offsets = np.cumsum([max(len(w), 1) for w in words]) - 1
    return coefs[..., jnp.asarray(offsets)]


sig_coef.__doc__ = sig_coef_forward.__doc__
