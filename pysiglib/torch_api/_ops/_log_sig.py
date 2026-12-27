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

import torch

from ...load_siglib import _pysiglib
from ...basis.sig_length import sig_length, log_sig_length
from .._common import _reject_forward_ad, _require_first_order


# =========================================================================
# 6. sig_to_log_sig
# =========================================================================

@torch.library.custom_op("pysiglib::sig_to_log_sig", mutates_args=())
def sig_to_log_sig_op(
    sig_val: torch.Tensor,
    dimension: int,
    degree: int,
    time_aug: bool,
    lead_lag: bool,
    method: int,
    n_jobs: int,
) -> torch.Tensor:
    _reject_forward_ad("sig_to_log_sig")
    return _pysiglib.sig_to_log_sig(
        sig_val, dimension, degree, time_aug, lead_lag, method, n_jobs,
    )


@sig_to_log_sig_op.register_fake
def _(sig_val, dimension, degree, time_aug, lead_lag, method, n_jobs):
    _reject_forward_ad("sig_to_log_sig")
    out_len = log_sig_length(dimension, degree, time_aug=time_aug, lead_lag=lead_lag) if method else sig_val.shape[-1]
    return sig_val.new_empty((*sig_val.shape[:-1], out_len))


@torch.library.custom_op("pysiglib::sig_to_log_sig_backward", mutates_args=())
def sig_to_log_sig_backward_op(
    sig_val: torch.Tensor,
    grad_output: torch.Tensor,
    dimension: int,
    degree: int,
    time_aug: bool,
    lead_lag: bool,
    method: int,
    n_jobs: int,
) -> torch.Tensor:
    return _pysiglib.sig_to_log_sig_backprop(
        sig_val, grad_output, dimension, degree, time_aug, lead_lag, method, n_jobs,
    )


@sig_to_log_sig_backward_op.register_fake
def _(sig_val, grad_output, dimension, degree, time_aug, lead_lag, method, n_jobs):
    return sig_val.new_empty(sig_val.shape)


def _sig_to_log_sig_setup_context(ctx, inputs, output):
    sig_val, dimension, degree, time_aug, lead_lag, method, n_jobs = inputs
    ctx.save_for_backward(sig_val)
    ctx.dimension = dimension
    ctx.degree = degree
    ctx.time_aug = time_aug
    ctx.lead_lag = lead_lag
    ctx.method = method
    ctx.n_jobs = n_jobs


def _sig_to_log_sig_backward(ctx, grad_output):
    _require_first_order("sig_to_log_sig")
    sig_val, = ctx.saved_tensors
    grad = sig_to_log_sig_backward_op(
        sig_val, grad_output, ctx.dimension, ctx.degree,
        ctx.time_aug, ctx.lead_lag, ctx.method, ctx.n_jobs,
    )
    return grad, None, None, None, None, None, None


sig_to_log_sig_op.register_autograd(_sig_to_log_sig_backward, setup_context=_sig_to_log_sig_setup_context)


# =========================================================================
# 7. log_sig_from_path (method=3)
# =========================================================================

@torch.library.custom_op("pysiglib::log_sig_from_path", mutates_args=())
def log_sig_from_path_op(
    path: torch.Tensor,
    degree: int,
    n_jobs: int,
) -> torch.Tensor:
    _reject_forward_ad("log_sig")
    return _pysiglib.log_sig_from_path(path, degree, n_jobs)


@log_sig_from_path_op.register_fake
def _(path, degree, n_jobs):
    _reject_forward_ad("log_sig")
    out_len = log_sig_length(int(path.shape[-1]), degree)
    return path.new_empty((*path.shape[:-2], out_len))


@torch.library.custom_op("pysiglib::log_sig_from_path_backward", mutates_args=())
def log_sig_from_path_backward_op(
    grad_output: torch.Tensor,
    path: torch.Tensor,
    degree: int,
    n_jobs: int,
) -> torch.Tensor:
    return _pysiglib.log_sig_from_path_backprop(grad_output, path, degree, n_jobs)


@log_sig_from_path_backward_op.register_fake
def _(grad_output, path, degree, n_jobs):
    return path.new_empty(path.shape)


def _log_sig_from_path_setup_context(ctx, inputs, output):
    path, degree, n_jobs = inputs
    ctx.save_for_backward(path)
    ctx.degree = degree
    ctx.n_jobs = n_jobs


def _log_sig_from_path_backward(ctx, grad_output):
    _require_first_order("log_sig")
    path, = ctx.saved_tensors
    grad = log_sig_from_path_backward_op(grad_output, path, ctx.degree, ctx.n_jobs)
    return grad, None, None


log_sig_from_path_op.register_autograd(_log_sig_from_path_backward, setup_context=_log_sig_from_path_setup_context)


# =========================================================================
# 8. log_sig_combine
# =========================================================================

@torch.library.custom_op("pysiglib::log_sig_combine", mutates_args=())
def log_sig_combine_op(
    ls1: torch.Tensor,
    ls2: torch.Tensor,
    dimension: int,
    degree: int,
    time_aug: bool,
    lead_lag: bool,
    n_jobs: int,
) -> torch.Tensor:
    _reject_forward_ad("log_sig_combine")
    return _pysiglib.log_sig_combine(ls1, ls2, dimension, degree, time_aug, lead_lag, n_jobs)


@log_sig_combine_op.register_fake
def _(ls1, ls2, dimension, degree, time_aug, lead_lag, n_jobs):
    _reject_forward_ad("log_sig_combine")
    return ls1.new_empty(ls1.shape)


@torch.library.custom_op("pysiglib::log_sig_combine_backward", mutates_args=())
def log_sig_combine_backward_op(
    grad_output: torch.Tensor,
    ls1: torch.Tensor,
    ls2: torch.Tensor,
    dimension: int,
    degree: int,
    time_aug: bool,
    lead_lag: bool,
    n_jobs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _pysiglib.log_sig_combine_backprop(
        grad_output, ls1, ls2, dimension, degree, time_aug, lead_lag, n_jobs,
    )


@log_sig_combine_backward_op.register_fake
def _(grad_output, ls1, ls2, dimension, degree, time_aug, lead_lag, n_jobs):
    return ls1.new_empty(ls1.shape), ls2.new_empty(ls2.shape)


def _log_sig_combine_setup_context(ctx, inputs, output):
    ls1, ls2, dimension, degree, time_aug, lead_lag, n_jobs = inputs
    ctx.save_for_backward(ls1, ls2)
    ctx.dimension = dimension
    ctx.degree = degree
    ctx.time_aug = time_aug
    ctx.lead_lag = lead_lag
    ctx.n_jobs = n_jobs


def _log_sig_combine_backward(ctx, grad_output):
    _require_first_order("log_sig_combine")
    ls1, ls2 = ctx.saved_tensors
    d1, d2 = log_sig_combine_backward_op(
        grad_output, ls1, ls2, ctx.dimension, ctx.degree,
        ctx.time_aug, ctx.lead_lag, ctx.n_jobs,
    )
    return d1, d2, None, None, None, None, None


log_sig_combine_op.register_autograd(_log_sig_combine_backward, setup_context=_log_sig_combine_setup_context)


# =========================================================================
# 9. logsig_to_sig
# =========================================================================

@torch.library.custom_op("pysiglib::logsig_to_sig", mutates_args=())
def logsig_to_sig_op(
    log_sig: torch.Tensor,
    dimension: int,
    degree: int,
    time_aug: bool,
    lead_lag: bool,
    method: int,
    scalar_term: bool,
    n_jobs: int,
) -> torch.Tensor:
    _reject_forward_ad("logsig_to_sig")
    return _pysiglib.logsig_to_sig(
        log_sig, dimension, degree, time_aug, lead_lag, method, scalar_term, n_jobs,
    )


@logsig_to_sig_op.register_fake
def _(log_sig, dimension, degree, time_aug, lead_lag, method, scalar_term, n_jobs):
    _reject_forward_ad("logsig_to_sig")
    if method == 0:
        out_len = log_sig.shape[-1]
    else:
        out_len = sig_length(dimension, degree, time_aug=time_aug, lead_lag=lead_lag, scalar_term=scalar_term)
    return log_sig.new_empty((*log_sig.shape[:-1], out_len))


@torch.library.custom_op("pysiglib::logsig_to_sig_backward", mutates_args=())
def logsig_to_sig_backward_op(
    log_sig: torch.Tensor,
    grad_output: torch.Tensor,
    dimension: int,
    degree: int,
    time_aug: bool,
    lead_lag: bool,
    method: int,
    scalar_term: bool,
    n_jobs: int,
) -> torch.Tensor:
    return _pysiglib.logsig_to_sig_backprop(
        log_sig, grad_output, dimension, degree, time_aug, lead_lag, method, scalar_term, n_jobs,
    )


@logsig_to_sig_backward_op.register_fake
def _(log_sig, grad_output, dimension, degree, time_aug, lead_lag, method, scalar_term, n_jobs):
    return log_sig.new_empty(log_sig.shape)


def _logsig_to_sig_setup_context(ctx, inputs, output):
    log_sig, dimension, degree, time_aug, lead_lag, method, scalar_term, n_jobs = inputs
    ctx.save_for_backward(log_sig)
    ctx.dimension = dimension
    ctx.degree = degree
    ctx.time_aug = time_aug
    ctx.lead_lag = lead_lag
    ctx.method = method
    ctx.scalar_term = scalar_term
    ctx.n_jobs = n_jobs


def _logsig_to_sig_backward(ctx, grad_output):
    _require_first_order("logsig_to_sig")
    log_sig, = ctx.saved_tensors
    grad = logsig_to_sig_backward_op(
        log_sig, grad_output, ctx.dimension, ctx.degree,
        ctx.time_aug, ctx.lead_lag, ctx.method, ctx.scalar_term, ctx.n_jobs,
    )
    return grad, None, None, None, None, None, None, None


logsig_to_sig_op.register_autograd(_logsig_to_sig_backward, setup_context=_logsig_to_sig_setup_context)


# =========================================================================
# 10. log_sig_join
# =========================================================================

@torch.library.custom_op("pysiglib::log_sig_join", mutates_args=())
def log_sig_join_op(
    log_sig: torch.Tensor,
    displacement: torch.Tensor,
    dimension: int,
    degree: int,
    n_jobs: int,
) -> torch.Tensor:
    _reject_forward_ad("log_sig_join")
    return _pysiglib.log_sig_join(log_sig, displacement, dimension, degree, n_jobs)


@log_sig_join_op.register_fake
def _(log_sig, displacement, dimension, degree, n_jobs):
    _reject_forward_ad("log_sig_join")
    return log_sig.new_empty(log_sig.shape)


@torch.library.custom_op("pysiglib::log_sig_join_backward", mutates_args=())
def log_sig_join_backward_op(
    grad_output: torch.Tensor,
    log_sig: torch.Tensor,
    displacement: torch.Tensor,
    dimension: int,
    degree: int,
    n_jobs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _pysiglib.log_sig_join_backprop(
        grad_output, log_sig, displacement, dimension, degree, n_jobs,
    )


@log_sig_join_backward_op.register_fake
def _(grad_output, log_sig, displacement, dimension, degree, n_jobs):
    return log_sig.new_empty(log_sig.shape), displacement.new_empty(displacement.shape)


def _log_sig_join_setup_context(ctx, inputs, output):
    log_sig, displacement, dimension, degree, n_jobs = inputs
    ctx.save_for_backward(log_sig, displacement)
    ctx.dimension = dimension
    ctx.degree = degree
    ctx.n_jobs = n_jobs


def _log_sig_join_backward(ctx, grad_output):
    _require_first_order("log_sig_join")
    log_sig, displacement = ctx.saved_tensors
    d_ls, d_disp = log_sig_join_backward_op(
        grad_output, log_sig, displacement, ctx.dimension, ctx.degree, ctx.n_jobs,
    )
    return d_ls, d_disp, None, None, None


log_sig_join_op.register_autograd(_log_sig_join_backward, setup_context=_log_sig_join_setup_context)
