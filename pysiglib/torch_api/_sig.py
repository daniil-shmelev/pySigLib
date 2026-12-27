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

from ..sig.sig import sig as sig_forward
from ..sig.sig import sig_combine as sig_combine_forward
from ..sig.sig_backprop import sig_backprop, sig_combine_backprop
from ..sig.sig_coef import sig_coef as sig_coef_forward
from ..sig.sig_coef_backprop import sig_coef_backprop
from ..sig.transform_path import transform_path as transform_path_forward
from ..sig.transform_path_backprop import transform_path_backprop
from ..sig.linear_sig import linear_sig as linear_sig_forward
from ..sig.sig_join import sig_join as sig_join_forward
from ..sig.sig_join_backprop import sig_join_backprop
from ._common import _require_first_order


class Sig(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path, correction, degree, time_aug, lead_lag, end_time, scalar_term, stream, n_jobs, method, ps_split):
        sig_ = sig_forward(path, degree, scalar_term=scalar_term, stream=stream, time_aug=time_aug, lead_lag=lead_lag,
                           end_time=end_time, correction=correction, n_jobs=n_jobs, method=method,
                           ps_split=ps_split)

        saved_correction = None if correction is None else correction.detach().clone()
        ctx.save_for_backward(path, sig_, saved_correction)
        ctx.degree = degree
        ctx.scalar_term = scalar_term
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.end_time = end_time
        ctx.n_jobs = n_jobs
        ctx.method = method
        ctx.ps_split = ps_split

        return sig_

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("Signature computation")
        path, sig_, saved_correction = ctx.saved_tensors
        correction = saved_correction if (saved_correction is not None and saved_correction.numel() != 0) else None
        grad = sig_backprop(path, sig_, grad_output, ctx.degree, time_aug=ctx.time_aug, lead_lag=ctx.lead_lag,
                            end_time=ctx.end_time, correction=correction, n_jobs=ctx.n_jobs, method=ctx.method,
                            ps_split=ctx.ps_split)
        return grad, None, None, None, None, None, None, None, None, None, None


def sig(
        path: Union[np.ndarray, torch.Tensor],
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.,
        scalar_term: bool = False,
        stream: bool = False,
        correction=None,
        method="auto",
        ps_split=None,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(path, torch.Tensor):
        return sig_forward(path, degree, scalar_term=scalar_term, stream=stream, time_aug=time_aug, lead_lag=lead_lag,
                           end_time=end_time, correction=correction, n_jobs=n_jobs,
                           method=method, ps_split=ps_split)
    if torch.autograd.forward_ad.unpack_dual(path).tangent is not None:
        raise NotImplementedError("Signature computation does not support forward-mode automatic differentiation")
    return Sig.apply(path, correction, degree, time_aug, lead_lag, end_time, scalar_term, stream, n_jobs, method, ps_split)


sig.__doc__ = sig_forward.__doc__


class SigCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sig1, sig2, dimension, degree, time_aug, lead_lag, n_jobs):
        sig_combined = sig_combine_forward(sig1, sig2, dimension, degree, time_aug=time_aug, lead_lag=lead_lag, n_jobs=n_jobs)

        ctx.save_for_backward(sig1, sig2)
        ctx.dimension = dimension
        ctx.degree = degree
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.n_jobs = n_jobs

        return sig_combined

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("sig_combine")
        sig1, sig2 = ctx.saved_tensors
        sig1_grad, sig2_grad = sig_combine_backprop(grad_output, sig1, sig2, ctx.dimension, ctx.degree, time_aug=ctx.time_aug, lead_lag=ctx.lead_lag, n_jobs=ctx.n_jobs)
        return sig1_grad, sig2_grad, None, None, None, None, None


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
    return SigCombine.apply(sig1, sig2, dimension, degree, time_aug, lead_lag, n_jobs)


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


class SigCoef(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path, word, time_aug, lead_lag, end_time, n_jobs, method, prefixes):
        coefs_ = sig_coef_forward(path, word, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, prefixes=prefixes, n_jobs=n_jobs, method=method)

        ctx.save_for_backward(coefs_, path)
        ctx.word = word
        ctx.method = method
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.end_time = end_time
        ctx.n_jobs = n_jobs

        return coefs_

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("Signature coefficient computation")
        coefs_, path = ctx.saved_tensors
        grad = sig_coef_backprop(path, ctx.word, coefs_, grad_output, time_aug=ctx.time_aug, lead_lag=ctx.lead_lag, end_time=ctx.end_time, n_jobs=ctx.n_jobs, method=ctx.method)
        return grad, None, None, None, None, None, None, None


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
    save_prefixes = prefixes or method != "ps"
    coefs_ = SigCoef.apply(path, words, time_aug, lead_lag, end_time, n_jobs, method, save_prefixes)
    return _get_coef_from_prefixes(words, coefs_, prefixes) if save_prefixes else coefs_


sig_coef.__doc__ = sig_coef_forward.__doc__


class TransformPath(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path, time_aug, lead_lag, end_time, n_jobs):
        new_path = transform_path_forward(path, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)

        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.end_time = end_time
        ctx.n_jobs = n_jobs

        return new_path

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("transform_path")
        new_derivs = transform_path_backprop(grad_output, time_aug=ctx.time_aug, lead_lag=ctx.lead_lag, end_time=ctx.end_time, n_jobs=ctx.n_jobs)
        return new_derivs, None, None, None, None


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
    return TransformPath.apply(path, time_aug, lead_lag, end_time, n_jobs)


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


class SigJoin(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sig, displacement, dimension, degree, prepend, n_jobs):
        result = sig_join_forward(sig, displacement, dimension, degree, prepend=prepend, n_jobs=n_jobs)

        ctx.save_for_backward(sig, displacement)
        ctx.dimension = dimension
        ctx.degree = degree
        ctx.prepend = prepend
        ctx.n_jobs = n_jobs

        return result

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("sig_join")
        sig, displacement = ctx.saved_tensors
        d_sig, d_displacement = sig_join_backprop(grad_output, sig, displacement, ctx.dimension, ctx.degree, prepend=ctx.prepend, n_jobs=ctx.n_jobs)
        return d_sig, d_displacement, None, None, None, None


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
    return SigJoin.apply(sig, displacement, dimension, degree, prepend, n_jobs)


sig_join.__doc__ = sig_join_forward.__doc__
