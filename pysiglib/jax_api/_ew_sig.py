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

from __future__ import annotations

from functools import partial

from ._common import jax, jnp, _strip_scalar, _validate_shape
from ._ffi import _augmented_dim, ensure_registered, ew_sig_backprop_ffi_call, ew_sig_ffi_call
from ._log_sig import sig_to_log_sig
from ..sig.ew_sig import ew_sig as ew_sig_forward, ew_log_sig as ew_log_sig_forward, _check_ew_log_sig_method
from .._core.param_checks import check_type, check_non_neg, check_n_jobs


@partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6, 7, 8))
def _ew_sig(path, blocks, clock, degree, time_aug, end_time, dyadic_order, n_jobs, stream):
    return ew_sig_ffi_call(path, blocks, clock, degree, time_aug, end_time, dyadic_order, n_jobs, stream)


def _ew_sig_fwd(path, blocks, clock, degree, time_aug, end_time, dyadic_order, n_jobs, stream):
    sig_ = _ew_sig(path, blocks, clock, degree, time_aug, end_time, dyadic_order, n_jobs, stream)
    return sig_, (path, blocks, clock, sig_)


def _ew_sig_bwd(degree, time_aug, end_time, dyadic_order, n_jobs, stream, residual, cotangent):
    return ew_sig_backprop_ffi_call(*residual, cotangent, degree, time_aug, end_time, dyadic_order, n_jobs, stream)


_ew_sig.defvjp(_ew_sig_fwd, _ew_sig_bwd)


def _decay_blocks(decay, channels):
    """The diagonal blocks of a decay, as an array of shape ``(d / b, b, b)``."""
    if decay.ndim in (1, 2, 3):
        block = 1 if decay.ndim == 1 else decay.shape[-1]
        blocks = channels // max(block, 1)
        if blocks * block == channels and decay.shape == {1: (channels,), 2: (channels, channels), 3: (blocks, block, block)}[decay.ndim]:
            return decay.reshape(blocks, block, block)
    raise ValueError(f"decay must have shape (d,), (d, d) or (d / b, b, b) with d = {channels} channels, got {decay.shape}")


def ew_sig(
    path,
    decay,
    degree: int,
    *,
    clock=None,
    time_aug: bool = False,
    end_time: float = 1.0,
    dyadic_order: int = 2,
    scalar_term: bool = False,
    stream: bool = False,
    n_jobs: int = 1,
):
    ensure_registered()

    path = jnp.asarray(path)
    _validate_shape(path)
    check_type(degree, "degree", int)
    check_non_neg(degree, "degree")
    check_type(time_aug, "time_aug", bool)
    check_type(end_time, "end_time", float)
    check_type(dyadic_order, "dyadic_order", int)
    check_non_neg(dyadic_order, "dyadic_order")
    check_type(stream, "stream", bool)
    check_n_jobs(n_jobs)

    blocks = _decay_blocks(jnp.asarray(decay), _augmented_dim(path.shape[-1], time_aug, False))
    clock = jnp.empty((0,), dtype=path.dtype) if clock is None else jnp.asarray(clock)
    if clock.shape not in ((0,), path.shape[-2:-1], path.shape[:-1]):
        raise ValueError(f"clock must have shape (length,) or (*batch_shape, length), got {clock.shape} for path shape {path.shape}")

    result = _ew_sig(path, blocks, clock, degree, time_aug, end_time, dyadic_order, n_jobs, stream)
    if not scalar_term:
        result = _strip_scalar(result)
    return result


ew_sig.__doc__ = ew_sig_forward.__doc__


def ew_log_sig(
    path,
    decay,
    degree: int,
    *,
    clock=None,
    time_aug: bool = False,
    end_time: float = 1.0,
    dyadic_order: int = 2,
    method: int = 1,
    scalar_term: bool = False,
    stream: bool = False,
    n_jobs: int = 1,
):
    _check_ew_log_sig_method(method)
    path = jnp.asarray(path)
    sig_ = ew_sig(path, decay, degree, clock=clock, time_aug=time_aug, end_time=end_time, dyadic_order=dyadic_order,
                  scalar_term=scalar_term, stream=stream, n_jobs=n_jobs)
    return sig_to_log_sig(sig_, path.shape[-1], degree, time_aug=time_aug, method=method, n_jobs=n_jobs)


ew_log_sig.__doc__ = ew_log_sig_forward.__doc__
