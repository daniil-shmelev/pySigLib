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
from ._sig import sig, transform_path
from ..log_sig.log_sig import (
    sig_to_log_sig as sig_to_log_sig_forward,
    log_sig as log_sig_forward,
)
from ..log_sig.logsig_to_sig import logsig_to_sig as logsig_to_sig_forward
from ..log_sig.log_sig_combine import log_sig_combine as log_sig_combine_forward
from ..log_sig.log_sig_join import log_sig_join as log_sig_join_forward
from ..log_sig.linear_log_sig import linear_log_sig as linear_log_sig_forward, _linear_log_sig_length
from .._core.param_checks import check_type, check_non_neg, check_n_jobs
from ..basis.sig_length import log_sig_length as _log_sig_length
from ._ffi import (
    _augmented_dim,
    ensure_registered,
    sig_to_log_sig_ffi_call,
    sig_to_log_sig_backprop_ffi_call,
    logsig_to_sig_ffi_call,
    logsig_to_sig_backprop_ffi_call,
    log_sig_from_path_ffi_call,
    log_sig_from_path_backprop_ffi_call,
    log_sig_combine_ffi_call,
    log_sig_combine_backprop_ffi_call,
    log_sig_join_ffi_call,
    log_sig_join_backprop_ffi_call,
)


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4))
def _sig_to_log_sig(sig_arr, dimension, degree, method, n_jobs):
    return sig_to_log_sig_ffi_call(sig_arr, dimension, degree, method, n_jobs)


def _sig_to_log_sig_fwd(sig_arr, dimension, degree, method, n_jobs):
    result = sig_to_log_sig_ffi_call(sig_arr, dimension, degree, method, n_jobs)
    return result, (sig_arr,)


def _sig_to_log_sig_bwd(dimension, degree, method, n_jobs, residual, cotangent):
    sig_arr, = residual
    grad = sig_to_log_sig_backprop_ffi_call(sig_arr, cotangent, dimension, degree, method, n_jobs)
    return (grad,)


_sig_to_log_sig.defvjp(_sig_to_log_sig_fwd, _sig_to_log_sig_bwd)


def sig_to_log_sig(
    sig,
    dimension: int,
    degree: int,
    *,
    time_aug: bool = False,
    lead_lag: bool = False,
    method: int = 1,
    n_jobs: int = 1,
):
    ensure_registered()

    sig = jnp.asarray(sig)
    _validate_sig_shape(sig, "sig")

    if method not in (0, 1, 2, 3):
        raise ValueError(f"method must be 0, 1, 2, or 3, got {method}")
    if method == 3:
        raise NotImplementedError(
            "method=3 is not supported in the JAX API. "
            "Use method=1 or method=2 instead."
        )

    scalar_term = _infer_scalar_term_jax(sig, dimension, degree, time_aug=time_aug, lead_lag=lead_lag)
    if not scalar_term:
        sig = _prepend_scalar_one(sig)
    aug_dim = _augmented_dim(dimension, time_aug, lead_lag)
    result = _sig_to_log_sig(sig, aug_dim, degree, method, n_jobs)
    if method == 0 and not scalar_term:
        result = _strip_scalar(result)
    return result


sig_to_log_sig.__doc__ = sig_to_log_sig_forward.__doc__


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4))
def _logsig_to_sig(log_sig_arr, dimension, degree, method, n_jobs):
    return logsig_to_sig_ffi_call(log_sig_arr, dimension, degree, method, n_jobs)


def _logsig_to_sig_fwd(log_sig_arr, dimension, degree, method, n_jobs):
    result = logsig_to_sig_ffi_call(log_sig_arr, dimension, degree, method, n_jobs)
    return result, (log_sig_arr,)


def _logsig_to_sig_bwd(dimension, degree, method, n_jobs, residual, cotangent):
    log_sig_arr, = residual
    grad = logsig_to_sig_backprop_ffi_call(log_sig_arr, cotangent, dimension, degree, method, n_jobs)
    return (grad,)


_logsig_to_sig.defvjp(_logsig_to_sig_fwd, _logsig_to_sig_bwd)


def logsig_to_sig(
    log_sig,
    dimension: int,
    degree: int,
    *,
    time_aug: bool = False,
    lead_lag: bool = False,
    method: int = 1,
    scalar_term: bool = False,
    n_jobs: int = 1,
):
    ensure_registered()

    log_sig = jnp.asarray(log_sig)
    _validate_sig_shape(log_sig, "log_sig")

    check_type(dimension, "dimension", int)
    check_non_neg(dimension, "dimension")
    check_type(degree, "degree", int)
    check_non_neg(degree, "degree")
    check_type(method, "method", int)
    if method not in (0, 1, 2):
        raise ValueError("method must be 0, 1, or 2")

    # Method 0: input is sig-shaped; auto-detect scalar_term from input and match output.
    # Methods 1, 2: input is log-sig-shaped (no scalar_term concept); ``scalar_term`` kwarg controls output.
    if method == 0:
        scalar_term = _infer_scalar_term_jax(log_sig, dimension, degree, time_aug=time_aug, lead_lag=lead_lag)
        if not scalar_term:
            log_sig = _prepend_scalar_one(log_sig)
    aug_dim = _augmented_dim(dimension, time_aug, lead_lag)
    result = _logsig_to_sig(log_sig, aug_dim, degree, method, n_jobs)
    if not scalar_term:
        result = _strip_scalar(result)
    return result


logsig_to_sig.__doc__ = logsig_to_sig_forward.__doc__


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4))
def _log_sig_from_path(path, dimension, degree, n_jobs, stream):
    return log_sig_from_path_ffi_call(path, dimension, degree, n_jobs, stream)


def _log_sig_from_path_fwd(path, dimension, degree, n_jobs, stream):
    result = log_sig_from_path_ffi_call(path, dimension, degree, n_jobs, stream)
    return result, (path,)


def _log_sig_from_path_bwd(dimension, degree, n_jobs, stream, residual, cotangent):
    path, = residual
    grad = log_sig_from_path_backprop_ffi_call(cotangent, path, dimension, degree, n_jobs, stream)
    return (grad,)


_log_sig_from_path.defvjp(_log_sig_from_path_fwd, _log_sig_from_path_bwd)


def log_sig(
    path,
    degree: int,
    *,
    time_aug: bool = False,
    lead_lag: bool = False,
    end_time: float = 1.0,
    method: int = 1,
    scalar_term: bool = False,
    stream: bool = False,
    correction=None,
    sig_method="auto",
    ps_split=None,
    n_jobs: int = 1,
):
    ensure_registered()

    path = jnp.asarray(path)
    _validate_shape(path)
    correction = _prepare_correction_jax(correction, path, degree, lead_lag)
    check_type(stream, "stream", bool)

    if method == 3:
        if correction.shape[0] != 0:
            raise ValueError("correction is not supported with log_sig method=3")
        if time_aug or lead_lag:
            path = transform_path(path, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)
        aug_dim = path.shape[-1]
        # method=3 output is log-sig-shaped; scalar_term has no effect.
        return _log_sig_from_path(path, aug_dim, degree, n_jobs, stream)

    dimension = path.shape[-1]
    sig_ = sig(path, degree, time_aug=time_aug, lead_lag=lead_lag,
               end_time=end_time, scalar_term=scalar_term, stream=stream, correction=correction, n_jobs=n_jobs,
               method=sig_method, ps_split=ps_split)
    return sig_to_log_sig(sig_, dimension, degree, time_aug=time_aug,
                          lead_lag=lead_lag, method=method, n_jobs=n_jobs)


log_sig.__doc__ = log_sig_forward.__doc__


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4))
def _log_sig_combine(ls1, ls2, dimension, degree, n_jobs):
    return log_sig_combine_ffi_call(ls1, ls2, dimension, degree, n_jobs)


def _log_sig_combine_fwd(ls1, ls2, dimension, degree, n_jobs):
    result = log_sig_combine_ffi_call(ls1, ls2, dimension, degree, n_jobs)
    return result, (ls1, ls2)


def _log_sig_combine_bwd(dimension, degree, n_jobs, residual, cotangent):
    ls1, ls2 = residual
    grad1, grad2 = log_sig_combine_backprop_ffi_call(cotangent, ls1, ls2, dimension, degree, n_jobs)
    return (grad1, grad2)


_log_sig_combine.defvjp(_log_sig_combine_fwd, _log_sig_combine_bwd)


def log_sig_combine(
    log_sig1,
    log_sig2,
    dimension: int,
    degree: int,
    *,
    time_aug: bool = False,
    lead_lag: bool = False,
    n_jobs: int = 1,
):
    ensure_registered()

    log_sig1 = jnp.asarray(log_sig1)
    log_sig2 = jnp.asarray(log_sig2)
    _validate_sig_shape(log_sig1, "log_sig1")
    _validate_sig_shape(log_sig2, "log_sig2")

    check_type(dimension, "dimension", int)
    check_non_neg(dimension, "dimension")
    check_type(degree, "degree", int)
    check_non_neg(degree, "degree")
    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_n_jobs(n_jobs)

    aug_dim = _augmented_dim(dimension, time_aug, lead_lag)
    return _log_sig_combine(log_sig1, log_sig2, aug_dim, degree, n_jobs)


log_sig_combine.__doc__ = log_sig_combine_forward.__doc__


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4))
def _log_sig_join(log_sig_arr, displacement, dimension, degree, n_jobs):
    return log_sig_join_ffi_call(log_sig_arr, displacement, dimension, degree, n_jobs)


def _log_sig_join_fwd(log_sig_arr, displacement, dimension, degree, n_jobs):
    result = log_sig_join_ffi_call(log_sig_arr, displacement, dimension, degree, n_jobs)
    return result, (log_sig_arr, displacement)


def _log_sig_join_bwd(dimension, degree, n_jobs, residual, cotangent):
    log_sig_arr, displacement = residual
    return log_sig_join_backprop_ffi_call(
        cotangent, log_sig_arr, displacement, dimension, degree, n_jobs
    )


_log_sig_join.defvjp(_log_sig_join_fwd, _log_sig_join_bwd)


def log_sig_join(
    log_sig,
    displacement,
    dimension: int,
    degree: int,
    *,
    n_jobs: int = 1,
):
    check_type(dimension, "dimension", int)
    check_non_neg(dimension, "dimension")
    check_type(degree, "degree", int)
    check_non_neg(degree, "degree")
    check_n_jobs(n_jobs)

    log_sig = jnp.asarray(log_sig)
    displacement = jnp.asarray(displacement)
    _validate_sig_shape(log_sig, "log_sig")
    _validate_sig_shape(displacement, "displacement")
    ls_len = _log_sig_length(dimension, degree)
    if log_sig.shape[-1] != ls_len or displacement.shape[-1] != dimension:
        raise ValueError("incorrect log_sig or displacement length")
    if log_sig.shape[:-1] != displacement.shape[:-1]:
        raise ValueError("log_sig and displacement must have the same batch shape")

    ensure_registered()
    return _log_sig_join(log_sig, displacement, dimension, degree, n_jobs)


log_sig_join.__doc__ = log_sig_join_forward.__doc__


def linear_log_sig(displacement, dimension: int, degree: int, *,
                   method: int = 1, scalar_term: bool = False, n_jobs: int = 1):
    length = _linear_log_sig_length(dimension, degree, method, scalar_term, n_jobs)
    displacement = jnp.asarray(displacement)
    if displacement.ndim < 1 or displacement.shape[-1] != dimension:
        raise ValueError("displacement must have shape (..., dimension)")
    if displacement.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("displacement must have dtype float32 or float64")
    offset = int(method == 0 and scalar_term)
    width = dimension if degree else 0
    prefix = jnp.zeros((*displacement.shape[:-1], offset), dtype=displacement.dtype)
    suffix = jnp.zeros((*displacement.shape[:-1], length - offset - width), dtype=displacement.dtype)
    return jnp.concatenate([prefix, displacement[..., :width], suffix], axis=-1)


linear_log_sig.__doc__ = linear_log_sig_forward.__doc__
