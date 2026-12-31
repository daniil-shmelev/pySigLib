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
from typing import Optional, Sequence

import torch

from ...load_siglib import _pysiglib
from ...basis.sig_length import aug_dim, sig_length
from .._common import _EagerFunction, _reject_forward_ad, _require_first_order, _sig_shape, _snapshot_correction


# =========================================================================
# 1. sig
# =========================================================================

def _sig_forward(
    path: torch.Tensor,
    correction: Optional[torch.Tensor],
    degree: int,
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    scalar_term: bool,
    stream: bool,
    method: str,
    ps_split: int,
    n_jobs: int,
) -> torch.Tensor:
    _reject_forward_ad("Signature computation")
    ps_arg = None if ps_split == 0 else ps_split
    return _pysiglib.sig(
        path, degree, time_aug, lead_lag, end_time, scalar_term, stream,
        correction, method, ps_arg, n_jobs,
    )


sig_op = torch.library.custom_op("pysiglib::sig", _sig_forward, mutates_args=())


@sig_op.register_fake
def _(path, correction, degree, time_aug, lead_lag, end_time, scalar_term, stream, method, ps_split, n_jobs):
    _reject_forward_ad("Signature computation")
    dim = aug_dim(int(path.shape[-1]), time_aug, lead_lag)
    out_len = sig_length(dim, degree, scalar_term=scalar_term)
    return path.new_empty(_sig_shape(path, out_len, stream, lead_lag))


def _sig_backprop(
    path: torch.Tensor,
    sig_val: torch.Tensor,
    grad_output: torch.Tensor,
    correction: Optional[torch.Tensor],
    degree: int,
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    method: str,
    ps_split: int,
    n_jobs: int,
) -> torch.Tensor:
    ps_arg = None if ps_split == 0 else ps_split
    return _pysiglib.sig_backprop(
        path, sig_val, grad_output, degree, time_aug, lead_lag, end_time,
        correction, method, ps_arg, n_jobs,
    )


sig_backward_op = torch.library.custom_op("pysiglib::sig_backward", _sig_backprop, mutates_args=())


@sig_backward_op.register_fake
def _(path, sig_val, grad_output, correction, degree, time_aug, lead_lag, end_time, method, ps_split, n_jobs):
    return path.new_empty(path.shape)


def _sig_setup_context(ctx, inputs, output):
    path, correction, degree, time_aug, lead_lag, end_time, scalar_term, _, method, ps_split, n_jobs = inputs
    ctx.save_for_backward(path, output, _snapshot_correction(correction))
    ctx.degree = degree
    ctx.time_aug = time_aug
    ctx.lead_lag = lead_lag
    ctx.end_time = end_time
    ctx.method = method
    ctx.ps_split = ps_split
    ctx.n_jobs = n_jobs


def _sig_backward(ctx, grad_output, backprop=sig_backward_op):
    _require_first_order("Signature computation")
    path, sig_val, saved_corr = ctx.saved_tensors
    corr = saved_corr if (saved_corr is not None and saved_corr.numel() != 0) else None
    grad = backprop(
        path, sig_val, grad_output, corr,
        ctx.degree, ctx.time_aug, ctx.lead_lag, ctx.end_time,
        ctx.method, ctx.ps_split, ctx.n_jobs,
    )
    return grad, None, None, None, None, None, None, None, None, None, None


sig_op.register_autograd(_sig_backward, setup_context=_sig_setup_context)


class EagerSig(_EagerFunction):
    compute = staticmethod(_sig_forward)
    save_context = staticmethod(_sig_setup_context)
    backward = staticmethod(partial(_sig_backward, backprop=_sig_backprop))


# =========================================================================
# 2. sig_combine
# =========================================================================

def _sig_combine_forward(
    sig1: torch.Tensor,
    sig2: torch.Tensor,
    dimension: int,
    degree: int,
    time_aug: bool,
    lead_lag: bool,
    n_jobs: int,
) -> torch.Tensor:
    _reject_forward_ad("sig_combine")
    return _pysiglib.sig_combine(sig1, sig2, dimension, degree, time_aug, lead_lag, n_jobs)


sig_combine_op = torch.library.custom_op("pysiglib::sig_combine", _sig_combine_forward, mutates_args=())


@sig_combine_op.register_fake
def _(sig1, sig2, dimension, degree, time_aug, lead_lag, n_jobs):
    _reject_forward_ad("sig_combine")
    return sig1.new_empty(sig1.shape)


def _sig_combine_backprop(
    grad_output: torch.Tensor,
    sig1: torch.Tensor,
    sig2: torch.Tensor,
    dimension: int,
    degree: int,
    time_aug: bool,
    lead_lag: bool,
    n_jobs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _pysiglib.sig_combine_backprop(
        grad_output, sig1, sig2, dimension, degree, time_aug, lead_lag, n_jobs,
    )


sig_combine_backward_op = torch.library.custom_op(
    "pysiglib::sig_combine_backward", _sig_combine_backprop, mutates_args=())


@sig_combine_backward_op.register_fake
def _(grad_output, sig1, sig2, dimension, degree, time_aug, lead_lag, n_jobs):
    return sig1.new_empty(sig1.shape), sig2.new_empty(sig2.shape)


def _sig_combine_setup_context(ctx, inputs, output):
    sig1, sig2, dimension, degree, time_aug, lead_lag, n_jobs = inputs
    ctx.save_for_backward(sig1, sig2)
    ctx.dimension = dimension
    ctx.degree = degree
    ctx.time_aug = time_aug
    ctx.lead_lag = lead_lag
    ctx.n_jobs = n_jobs


def _sig_combine_backward(ctx, grad_output, backprop=sig_combine_backward_op):
    _require_first_order("sig_combine")
    sig1, sig2 = ctx.saved_tensors
    d1, d2 = backprop(
        grad_output, sig1, sig2, ctx.dimension, ctx.degree,
        ctx.time_aug, ctx.lead_lag, ctx.n_jobs,
    )
    return d1, d2, None, None, None, None, None


sig_combine_op.register_autograd(_sig_combine_backward, setup_context=_sig_combine_setup_context)


class EagerSigCombine(_EagerFunction):
    compute = staticmethod(_sig_combine_forward)
    save_context = staticmethod(_sig_combine_setup_context)
    backward = staticmethod(partial(_sig_combine_backward, backprop=_sig_combine_backprop))


# =========================================================================
# 3. sig_coef
# =========================================================================

def _validate_flat_words_meta(flat_words: Sequence[int], word_degrees: Sequence[int]) -> int:
    if len(word_degrees) == 0:
        raise ValueError("words must be a non-empty list of multi-indices.")
    total = 0
    prefix_len = 0
    for d in word_degrees:
        if d < 0:
            raise ValueError("word_degrees must be non-negative.")
        total += d
        prefix_len += 1 if d == 0 else d
    if total != len(flat_words):
        raise ValueError("flat_words length does not match sum of word_degrees.")
    return prefix_len


def _sig_coef_forward(
    path: torch.Tensor,
    flat_words: Sequence[int],
    word_degrees: Sequence[int],
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    prefixes: bool,
    method: str,
    n_jobs: int,
) -> torch.Tensor:
    _reject_forward_ad("Signature coefficient computation")
    return _pysiglib.sig_coef_flat(
        path, list(flat_words), list(word_degrees),
        time_aug, lead_lag, end_time, prefixes, method, n_jobs,
    )


sig_coef_op = torch.library.custom_op("pysiglib::sig_coef", _sig_coef_forward, mutates_args=())


@sig_coef_op.register_fake
def _(path, flat_words, word_degrees, time_aug, lead_lag, end_time, prefixes, method, n_jobs):
    _reject_forward_ad("Signature coefficient computation")
    prefix_len = _validate_flat_words_meta(flat_words, word_degrees)
    out_len = prefix_len if prefixes else len(word_degrees)
    return path.new_empty((*path.shape[:-2], out_len))


def _sig_coef_backprop(
    path: torch.Tensor,
    flat_words: Sequence[int],
    word_degrees: Sequence[int],
    coefs: torch.Tensor,
    grad_output: torch.Tensor,
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    method: str,
    n_jobs: int,
) -> torch.Tensor:
    return _pysiglib.sig_coef_backprop_flat(
        path, list(flat_words), list(word_degrees), coefs, grad_output,
        time_aug, lead_lag, end_time, method, n_jobs,
    )


sig_coef_backward_op = torch.library.custom_op("pysiglib::sig_coef_backward", _sig_coef_backprop, mutates_args=())


@sig_coef_backward_op.register_fake
def _(path, flat_words, word_degrees, coefs, grad_output, time_aug, lead_lag, end_time, method, n_jobs):
    _validate_flat_words_meta(flat_words, word_degrees)
    return path.new_empty(path.shape)


def _sig_coef_setup_context(ctx, inputs, output):
    path, flat_words, word_degrees, time_aug, lead_lag, end_time, prefixes, method, n_jobs = inputs
    ctx.save_for_backward(output, path)
    ctx.flat_words = list(flat_words)
    ctx.word_degrees = list(word_degrees)
    ctx.time_aug = time_aug
    ctx.lead_lag = lead_lag
    ctx.end_time = end_time
    ctx.method = method
    ctx.n_jobs = n_jobs


def _sig_coef_backward(ctx, grad_output, backprop=sig_coef_backward_op):
    _require_first_order("Signature coefficient computation")
    coefs, path = ctx.saved_tensors
    grad = backprop(
        path, ctx.flat_words, ctx.word_degrees, coefs, grad_output,
        ctx.time_aug, ctx.lead_lag, ctx.end_time, ctx.method, ctx.n_jobs,
    )
    return grad, None, None, None, None, None, None, None, None


sig_coef_op.register_autograd(_sig_coef_backward, setup_context=_sig_coef_setup_context)


class EagerSigCoef(_EagerFunction):
    compute = staticmethod(_sig_coef_forward)
    save_context = staticmethod(_sig_coef_setup_context)
    backward = staticmethod(partial(_sig_coef_backward, backprop=_sig_coef_backprop))


# =========================================================================
# 4. transform_path
# =========================================================================

def _transform_path_forward(
    path: torch.Tensor,
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    n_jobs: int,
) -> torch.Tensor:
    _reject_forward_ad("transform_path")
    if not time_aug and not lead_lag:
        return path.clone()
    return _pysiglib.transform_path(path, time_aug, lead_lag, end_time, n_jobs)


transform_path_op = torch.library.custom_op("pysiglib::transform_path", _transform_path_forward, mutates_args=())


@transform_path_op.register_fake
def _(path, time_aug, lead_lag, end_time, n_jobs):
    _reject_forward_ad("transform_path")
    L = (2 * path.shape[-2] - 1) if (lead_lag and path.shape[-2] > 0) else path.shape[-2]
    D = aug_dim(path.shape[-1], time_aug, lead_lag)
    return path.new_empty((*path.shape[:-2], L, D))


def _transform_path_backprop(
    grad_output: torch.Tensor,
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    n_jobs: int,
) -> torch.Tensor:
    if not time_aug and not lead_lag:
        return grad_output.clone()
    return _pysiglib.transform_path_backprop(grad_output, time_aug, lead_lag, end_time, n_jobs)


transform_path_backward_op = torch.library.custom_op(
    "pysiglib::transform_path_backward", _transform_path_backprop, mutates_args=())


@transform_path_backward_op.register_fake
def _(grad_output, time_aug, lead_lag, end_time, n_jobs):
    L = (grad_output.shape[-2] + 1) // 2 if lead_lag else grad_output.shape[-2]
    D = grad_output.shape[-1] - (1 if time_aug else 0)
    if lead_lag:
        D = D // 2
    return grad_output.new_empty((*grad_output.shape[:-2], L, D))


def _transform_path_setup_context(ctx, inputs, output):
    _, time_aug, lead_lag, end_time, n_jobs = inputs
    ctx.time_aug = time_aug
    ctx.lead_lag = lead_lag
    ctx.end_time = end_time
    ctx.n_jobs = n_jobs


def _transform_path_backward(ctx, grad_output, backprop=transform_path_backward_op):
    _require_first_order("transform_path")
    grad = backprop(
        grad_output, ctx.time_aug, ctx.lead_lag, ctx.end_time, ctx.n_jobs,
    )
    return grad, None, None, None, None


transform_path_op.register_autograd(_transform_path_backward, setup_context=_transform_path_setup_context)


class EagerTransformPath(_EagerFunction):
    compute = staticmethod(_transform_path_forward)
    save_context = staticmethod(_transform_path_setup_context)
    backward = staticmethod(partial(_transform_path_backward, backprop=_transform_path_backprop))


# =========================================================================
# 5. sig_join
# =========================================================================

def _sig_join_forward(
    sig_val: torch.Tensor,
    displacement: torch.Tensor,
    dimension: int,
    degree: int,
    prepend: bool,
    n_jobs: int,
) -> torch.Tensor:
    _reject_forward_ad("sig_join")
    return _pysiglib.sig_join(sig_val, displacement, dimension, degree, prepend, n_jobs)


sig_join_op = torch.library.custom_op("pysiglib::sig_join", _sig_join_forward, mutates_args=())


@sig_join_op.register_fake
def _(sig_val, displacement, dimension, degree, prepend, n_jobs):
    _reject_forward_ad("sig_join")
    return sig_val.new_empty(sig_val.shape)


def _sig_join_backprop(
    grad_output: torch.Tensor,
    sig_val: torch.Tensor,
    displacement: torch.Tensor,
    dimension: int,
    degree: int,
    prepend: bool,
    n_jobs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _pysiglib.sig_join_backprop(
        grad_output, sig_val, displacement, dimension, degree, prepend, n_jobs,
    )


sig_join_backward_op = torch.library.custom_op("pysiglib::sig_join_backward", _sig_join_backprop, mutates_args=())


@sig_join_backward_op.register_fake
def _(grad_output, sig_val, displacement, dimension, degree, prepend, n_jobs):
    return sig_val.new_empty(sig_val.shape), displacement.new_empty(displacement.shape)


def _sig_join_setup_context(ctx, inputs, output):
    sig_val, displacement, dimension, degree, prepend, n_jobs = inputs
    ctx.save_for_backward(sig_val, displacement)
    ctx.dimension = dimension
    ctx.degree = degree
    ctx.prepend = prepend
    ctx.n_jobs = n_jobs


def _sig_join_backward(ctx, grad_output, backprop=sig_join_backward_op):
    _require_first_order("sig_join")
    sig_val, displacement = ctx.saved_tensors
    d_sig, d_disp = backprop(
        grad_output, sig_val, displacement, ctx.dimension, ctx.degree, ctx.prepend, ctx.n_jobs,
    )
    return d_sig, d_disp, None, None, None, None


sig_join_op.register_autograd(_sig_join_backward, setup_context=_sig_join_setup_context)


class EagerSigJoin(_EagerFunction):
    compute = staticmethod(_sig_join_forward)
    save_context = staticmethod(_sig_join_setup_context)
    backward = staticmethod(partial(_sig_join_backward, backprop=_sig_join_backprop))
