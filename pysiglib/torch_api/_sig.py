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

from typing import Union
import numpy as np
import torch

from ..basis.sig_length import aug_dim
from ..load_siglib import _pysiglib
from .._core.param_checks import check_word_or_word_list
from ..sig.sig import sig as sig_forward, _check_sig_method
from ..sig.sig import sig_combine as sig_combine_forward
from ..sig.sig_coef import sig_coef as sig_coef_forward, _check_coef_method
from ..sig.transform_path import transform_path as transform_path_forward
from ..sig.linear_sig import linear_sig as linear_sig_forward
from ..sig.sig_join import sig_join as sig_join_forward
from ._common import _reject_forward_ad, _require_first_order, _use_custom_op
from ._ops import (
    sig_op,
    sig_combine_op,
    sig_coef_op,
    transform_path_op,
    sig_join_op,
)


class _EagerSig(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path, correction, degree, time_aug, lead_lag, end_time, scalar_term, method, ps_arg, n_jobs):
        out = _pysiglib.sig(
            path, degree, time_aug, lead_lag, end_time, scalar_term,
            correction, method, ps_arg, n_jobs,
        )
        saved_corr = None if correction is None else correction.detach().clone()
        ctx.save_for_backward(path, out, saved_corr)
        ctx.degree = degree
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.end_time = end_time
        ctx.method = method
        ctx.ps_arg = ps_arg
        ctx.n_jobs = n_jobs
        return out

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("Signature computation")
        path, sig_val, saved_corr = ctx.saved_tensors
        corr = saved_corr if (saved_corr is not None and saved_corr.numel() != 0) else None
        grad = _pysiglib.sig_backprop(
            path, sig_val, grad_output, ctx.degree, ctx.time_aug, ctx.lead_lag,
            ctx.end_time, corr, ctx.method, ctx.ps_arg, ctx.n_jobs,
        )
        return grad, None, None, None, None, None, None, None, None, None


class _EagerSigCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sig1, sig2, dimension, degree, time_aug, lead_lag, n_jobs):
        out = _pysiglib.sig_combine(sig1, sig2, dimension, degree, time_aug, lead_lag, n_jobs)
        ctx.save_for_backward(sig1, sig2)
        ctx.dimension = dimension
        ctx.degree = degree
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.n_jobs = n_jobs
        return out

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("sig_combine")
        sig1, sig2 = ctx.saved_tensors
        d1, d2 = _pysiglib.sig_combine_backprop(
            grad_output, sig1, sig2, ctx.dimension, ctx.degree,
            ctx.time_aug, ctx.lead_lag, ctx.n_jobs,
        )
        return d1, d2, None, None, None, None, None


class _EagerSigCoef(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path, flat_words, word_degrees, time_aug, lead_lag, end_time, prefixes, method, n_jobs):
        out = _pysiglib.sig_coef_flat(
            path, flat_words, word_degrees,
            time_aug, lead_lag, end_time, prefixes, method, n_jobs,
        )
        ctx.save_for_backward(out, path)
        ctx.flat_words = flat_words
        ctx.word_degrees = word_degrees
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.end_time = end_time
        ctx.method = method
        ctx.n_jobs = n_jobs
        return out

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("Signature coefficient computation")
        coefs, path = ctx.saved_tensors
        grad = _pysiglib.sig_coef_backprop_flat(
            path, ctx.flat_words, ctx.word_degrees, coefs, grad_output,
            ctx.time_aug, ctx.lead_lag, ctx.end_time, ctx.method, ctx.n_jobs,
        )
        return grad, None, None, None, None, None, None, None, None


class _EagerTransformPath(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path, time_aug, lead_lag, end_time, n_jobs):
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.end_time = end_time
        ctx.n_jobs = n_jobs
        return _pysiglib.transform_path(path, time_aug, lead_lag, end_time, n_jobs)

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("transform_path")
        grad = _pysiglib.transform_path_backprop(
            grad_output, ctx.time_aug, ctx.lead_lag, ctx.end_time, ctx.n_jobs,
        )
        return grad, None, None, None, None


class _EagerSigJoin(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sig_val, displacement, dimension, degree, prepend, n_jobs):
        out = _pysiglib.sig_join(sig_val, displacement, dimension, degree, prepend, n_jobs)
        ctx.save_for_backward(sig_val, displacement)
        ctx.dimension = dimension
        ctx.degree = degree
        ctx.prepend = prepend
        ctx.n_jobs = n_jobs
        return out

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("sig_join")
        sig_val, displacement = ctx.saved_tensors
        d_sig, d_disp = _pysiglib.sig_join_backprop(
            grad_output, sig_val, displacement, ctx.dimension, ctx.degree, ctx.prepend, ctx.n_jobs,
        )
        return d_sig, d_disp, None, None, None, None


def sig(
        path: Union[np.ndarray, torch.Tensor],
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.,
        scalar_term: bool = False,
        correction=None,
        method="auto",
        ps_split=None,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(path, torch.Tensor) or (correction is not None and not isinstance(correction, torch.Tensor)):
        return sig_forward(path, degree, scalar_term=scalar_term, time_aug=time_aug, lead_lag=lead_lag,
                           end_time=end_time, correction=correction, n_jobs=n_jobs,
                           method=method, ps_split=ps_split)
    _reject_forward_ad("Signature computation")
    _, ps_split_int = _check_sig_method(method, ps_split, degree)
    if _use_custom_op(path, correction):
        return sig_op(path, correction, degree, time_aug, lead_lag, end_time, scalar_term, method, ps_split_int, n_jobs)
    ps_arg = None if ps_split_int == 0 else ps_split_int
    if torch.is_grad_enabled() and path.requires_grad:
        return _EagerSig.apply(
            path, correction, degree, time_aug, lead_lag, end_time, scalar_term, method, ps_arg, n_jobs,
        )
    return _pysiglib.sig(
        path, degree, time_aug, lead_lag, end_time, scalar_term,
        correction, method, ps_arg, n_jobs,
    )


sig.__doc__ = sig_forward.__doc__


def sig_combine(
        sig1: Union[np.ndarray, torch.Tensor],
        sig2: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(sig1, torch.Tensor) or not isinstance(sig2, torch.Tensor):
        return sig_combine_forward(sig1, sig2, dimension, degree, time_aug=time_aug, lead_lag=lead_lag, n_jobs=n_jobs)
    _reject_forward_ad("sig_combine")
    if _use_custom_op(sig1, sig2):
        return sig_combine_op(sig1, sig2, dimension, degree, time_aug, lead_lag, n_jobs)
    if torch.is_grad_enabled() and (sig1.requires_grad or sig2.requires_grad):
        return _EagerSigCombine.apply(sig1, sig2, dimension, degree, time_aug, lead_lag, n_jobs)
    return _pysiglib.sig_combine(sig1, sig2, dimension, degree, time_aug, lead_lag, n_jobs)


sig_combine.__doc__ = sig_combine_forward.__doc__


def _get_coef_from_prefixes(word, coef, prefixes):
    if prefixes:
        return coef

    if isinstance(word, tuple):
        word = [word]
    degrees = [max(len(w), 1) for w in word]

    _coef_idx = [degrees[0] - 1]
    for i in range(1, len(word)):
        _coef_idx.append(_coef_idx[-1] + degrees[i])

    return coef[..., _coef_idx].contiguous()


def sig_coef(
        path: Union[np.ndarray, torch.Tensor],
        words: Union[tuple[int, ...], list[tuple[int, ...]]],
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.,
        prefixes: bool = False,
        method="ps",
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(path, torch.Tensor):
        return sig_coef_forward(path, words, time_aug=time_aug, lead_lag=lead_lag,
                                end_time=end_time, prefixes=prefixes, method=method, n_jobs=n_jobs)
    _reject_forward_ad("Signature coefficient computation")
    _check_coef_method(method)
    if path.ndim < 2 or path.shape[-1] == 0:
        return sig_coef_forward(path, words, time_aug=time_aug, lead_lag=lead_lag,
                                end_time=end_time, prefixes=prefixes, method=method, n_jobs=n_jobs)
    dim = aug_dim(int(path.shape[-1]), time_aug, lead_lag)
    word_list = check_word_or_word_list(words, dim, "word")
    if len(word_list) == 0:
        raise ValueError("words must be a non-empty list of multi-indices.")
    flat_words = [letter for w in word_list for letter in w]
    word_degrees = [len(w) for w in word_list]
    save_prefixes = prefixes or method != "ps"
    if _use_custom_op(path):
        coefs_ = sig_coef_op(
            path, flat_words, word_degrees, time_aug, lead_lag, end_time, save_prefixes, method, n_jobs,
        )
        return _get_coef_from_prefixes(word_list, coefs_, prefixes) if save_prefixes else coefs_
    if torch.is_grad_enabled() and path.requires_grad:
        coefs_ = _EagerSigCoef.apply(
            path, flat_words, word_degrees, time_aug, lead_lag, end_time, save_prefixes, method, n_jobs,
        )
        return _get_coef_from_prefixes(word_list, coefs_, prefixes) if save_prefixes else coefs_
    return _pysiglib.sig_coef_flat(
        path, flat_words, word_degrees, time_aug, lead_lag, end_time, prefixes, method, n_jobs,
    )


sig_coef.__doc__ = sig_coef_forward.__doc__


def transform_path(
    path: Union[np.ndarray, torch.Tensor],
    *,
    time_aug: bool = False,
    lead_lag: bool = False,
    end_time: float = 1.,
    n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(path, torch.Tensor):
        return transform_path_forward(path, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)
    if not time_aug and not lead_lag:
        return path
    _reject_forward_ad("transform_path")
    if _use_custom_op(path):
        return transform_path_op(path, time_aug, lead_lag, end_time, n_jobs)
    if torch.is_grad_enabled() and path.requires_grad:
        return _EagerTransformPath.apply(path, time_aug, lead_lag, end_time, n_jobs)
    return _pysiglib.transform_path(path, time_aug, lead_lag, end_time, n_jobs)


transform_path.__doc__ = transform_path_forward.__doc__


def linear_sig(
        displacement: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        scalar_term: bool = False,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(displacement, torch.Tensor):
        return linear_sig_forward(displacement, dimension, degree, scalar_term=scalar_term, n_jobs=n_jobs)
    # Delegate to sig() on a 2-point path [0, v] to reuse Sig's autograd.
    if displacement.shape[-1] != dimension:
        raise ValueError(
            f"displacement last-dim ({displacement.shape[-1]}) does not match dimension ({dimension})")
    zeros = torch.zeros_like(displacement)
    path = torch.stack([zeros, displacement], dim=-2)
    return sig(path, degree, scalar_term=scalar_term, n_jobs=n_jobs)


linear_sig.__doc__ = linear_sig_forward.__doc__


def sig_join(
        sig: Union[np.ndarray, torch.Tensor],
        displacement: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        prepend: bool = False,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(sig, torch.Tensor) or not isinstance(displacement, torch.Tensor):
        return sig_join_forward(sig, displacement, dimension, degree, prepend=prepend, n_jobs=n_jobs)
    _reject_forward_ad("sig_join")
    if _use_custom_op(sig, displacement):
        return sig_join_op(sig, displacement, dimension, degree, prepend, n_jobs)
    if torch.is_grad_enabled() and (sig.requires_grad or displacement.requires_grad):
        return _EagerSigJoin.apply(sig, displacement, dimension, degree, prepend, n_jobs)
    return _pysiglib.sig_join(sig, displacement, dimension, degree, prepend, n_jobs)


sig_join.__doc__ = sig_join_forward.__doc__
