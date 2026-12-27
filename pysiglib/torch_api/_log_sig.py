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

from ..log_sig.log_sig import sig_to_log_sig as sig_to_log_sig_forward
from ..log_sig.log_sig import log_sig as log_sig_forward
from ..log_sig.log_sig_backprop import sig_to_log_sig_backprop, _log_sig_from_path_backprop
from ..log_sig.log_sig_combine import log_sig_combine as log_sig_combine_forward
from ..log_sig.log_sig_combine import log_sig_combine_backprop
from ..log_sig.logsig_to_sig import logsig_to_sig as logsig_to_sig_forward
from ..log_sig.logsig_to_sig_backprop import logsig_to_sig_backprop
from ..log_sig.log_sig_join import log_sig_join as log_sig_join_forward
from ..log_sig.log_sig_join_backprop import log_sig_join_backprop
from ..log_sig.linear_log_sig import linear_log_sig as linear_log_sig_forward
from ..sig.transform_path_backprop import transform_path_backprop
from ._common import _has_non_empty_correction, _require_first_order
from ._sig import sig, transform_path


class SigToLogSig(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sig, dimension, degree, time_aug, lead_lag, method, n_jobs):
        log_sig_ = sig_to_log_sig_forward(sig, dimension, degree, time_aug=time_aug, lead_lag=lead_lag, method=method, n_jobs=n_jobs)

        ctx.save_for_backward(sig)
        ctx.dimension = dimension
        ctx.degree = degree
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.method = method
        ctx.n_jobs = n_jobs

        return log_sig_

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("sig_to_log_sig")
        sig_ = ctx.saved_tensors[0]
        grad = sig_to_log_sig_backprop(sig_, grad_output, ctx.dimension, ctx.degree, time_aug=ctx.time_aug, lead_lag=ctx.lead_lag, method=ctx.method, n_jobs=ctx.n_jobs)
        return grad, None, None, None, None, None, None


def sig_to_log_sig(
        sig: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        method: int = 1,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(sig, torch.Tensor):
        return sig_to_log_sig_forward(sig, dimension, degree, time_aug=time_aug, lead_lag=lead_lag, method=method, n_jobs=n_jobs)
    return SigToLogSig.apply(sig, dimension, degree, time_aug, lead_lag, method, n_jobs)


sig_to_log_sig.__doc__ = sig_to_log_sig_forward.__doc__


class LogSigFromPath(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path, degree, time_aug, lead_lag, end_time, stream, n_jobs):
        if time_aug or lead_lag:
            transformed = transform_path(path, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)
        else:
            transformed = path

        result = log_sig_forward(transformed, degree, scalar_term=True, time_aug=False, lead_lag=False, end_time=1.0, method=3, stream=stream, n_jobs=n_jobs)

        ctx.save_for_backward(transformed)
        ctx.degree = degree
        ctx.n_jobs = n_jobs
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.end_time = end_time

        return result

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("log_sig")
        transformed, = ctx.saved_tensors
        d_path = _log_sig_from_path_backprop(grad_output, transformed, ctx.degree, n_jobs=ctx.n_jobs)

        if ctx.time_aug or ctx.lead_lag:
            d_path = transform_path_backprop(d_path, time_aug=ctx.time_aug, lead_lag=ctx.lead_lag, end_time=ctx.end_time, n_jobs=ctx.n_jobs)

        return d_path, None, None, None, None, None, None


def _log_sig_via_combine_torch(path, degree, time_aug, lead_lag, end_time, stream, n_jobs):
    """Compute log-signature via sequential BCH combination."""
    if isinstance(path, torch.Tensor) and path.requires_grad:
        return LogSigFromPath.apply(path, degree, time_aug, lead_lag, end_time, stream, n_jobs)
    return log_sig_forward(path, degree, scalar_term=True, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, method=3, stream=stream, n_jobs=n_jobs)


def log_sig(
        path: Union[np.ndarray, torch.Tensor],
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.,
        method: int = 1,
        scalar_term: bool = False,
        stream: bool = False,
        correction=None,
        sig_method="auto",
        ps_split=None,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if method == 3:
        if not isinstance(path, torch.Tensor) or _has_non_empty_correction(correction):
            return log_sig_forward(
                path, degree, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
                method=method, scalar_term=scalar_term, stream=stream, correction=correction, n_jobs=n_jobs)
        return _log_sig_via_combine_torch(path, degree, time_aug, lead_lag, end_time, stream, n_jobs)

    sig_ = sig(path, degree, scalar_term=scalar_term, stream=stream, time_aug=time_aug, lead_lag=lead_lag,
               end_time=end_time, correction=correction, n_jobs=n_jobs,
               method=sig_method, ps_split=ps_split)
    dimension = path.shape[-1]
    return sig_to_log_sig(sig_, dimension, degree, time_aug=time_aug, lead_lag=lead_lag, method=method, n_jobs=n_jobs)


log_sig.__doc__ = log_sig_forward.__doc__


class LogSigCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ls1, ls2, dimension, degree, time_aug, lead_lag, n_jobs):
        combined = log_sig_combine_forward(ls1, ls2, dimension, degree, time_aug=time_aug, lead_lag=lead_lag, n_jobs=n_jobs)

        ctx.save_for_backward(ls1, ls2)
        ctx.dimension = dimension
        ctx.degree = degree
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.n_jobs = n_jobs

        return combined

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("log_sig_combine")
        ls1, ls2 = ctx.saved_tensors
        ls1_grad, ls2_grad = log_sig_combine_backprop(grad_output, ls1, ls2, ctx.dimension, ctx.degree, time_aug=ctx.time_aug, lead_lag=ctx.lead_lag, n_jobs=ctx.n_jobs)
        return ls1_grad, ls2_grad, None, None, None, None, None


def log_sig_combine(
        log_sig1: Union[np.ndarray, torch.Tensor],
        log_sig2: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(log_sig1, torch.Tensor) or not isinstance(log_sig2, torch.Tensor):
        return log_sig_combine_forward(
            log_sig1, log_sig2, dimension, degree, time_aug=time_aug, lead_lag=lead_lag, n_jobs=n_jobs)
    return LogSigCombine.apply(log_sig1, log_sig2, dimension, degree, time_aug, lead_lag, n_jobs)


log_sig_combine.__doc__ = log_sig_combine_forward.__doc__


class LogSigToSig(torch.autograd.Function):
    @staticmethod
    def forward(ctx, log_sig, dimension, degree, time_aug, lead_lag, method, scalar_term, n_jobs):
        sig_ = logsig_to_sig_forward(log_sig, dimension, degree, scalar_term=scalar_term, time_aug=time_aug, lead_lag=lead_lag, method=method, n_jobs=n_jobs)

        ctx.save_for_backward(log_sig)
        ctx.dimension = dimension
        ctx.degree = degree
        ctx.scalar_term = scalar_term
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.method = method
        ctx.n_jobs = n_jobs

        return sig_

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("logsig_to_sig")
        log_sig_ = ctx.saved_tensors[0]
        # scalar_term is only honored by logsig_to_sig_backprop for methods 1, 2.
        # For method 0 it's auto-detected from log_sig input shape.
        grad = logsig_to_sig_backprop(log_sig_, grad_output, ctx.dimension, ctx.degree, scalar_term=ctx.scalar_term, time_aug=ctx.time_aug, lead_lag=ctx.lead_lag, method=ctx.method, n_jobs=ctx.n_jobs)
        return grad, None, None, None, None, None, None, None


def logsig_to_sig(
        log_sig: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        method: int = 1,
        scalar_term: bool = False,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(log_sig, torch.Tensor):
        return logsig_to_sig_forward(
            log_sig, dimension, degree, time_aug=time_aug, lead_lag=lead_lag,
            method=method, scalar_term=scalar_term, n_jobs=n_jobs)
    return LogSigToSig.apply(log_sig, dimension, degree, time_aug, lead_lag, method, scalar_term, n_jobs)


logsig_to_sig.__doc__ = logsig_to_sig_forward.__doc__


class LogSigJoin(torch.autograd.Function):
    @staticmethod
    def forward(ctx, log_sig, displacement, dimension, degree, n_jobs):
        result = log_sig_join_forward(log_sig, displacement, dimension, degree, n_jobs=n_jobs)

        ctx.save_for_backward(log_sig, displacement)
        ctx.dimension = dimension
        ctx.degree = degree
        ctx.n_jobs = n_jobs

        return result

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("log_sig_join")
        log_sig, displacement = ctx.saved_tensors
        d_logsig, d_displacement = log_sig_join_backprop(grad_output, log_sig, displacement, ctx.dimension, ctx.degree, n_jobs=ctx.n_jobs)
        return d_logsig, d_displacement, None, None, None


def log_sig_join(
        log_sig: Union[np.ndarray, torch.Tensor],
        displacement: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(log_sig, torch.Tensor) or not isinstance(displacement, torch.Tensor):
        return log_sig_join_forward(log_sig, displacement, dimension, degree, n_jobs=n_jobs)
    return LogSigJoin.apply(log_sig, displacement, dimension, degree, n_jobs)


log_sig_join.__doc__ = log_sig_join_forward.__doc__


def linear_log_sig(displacement, dimension: int, degree: int, *,
                   method: int = 1, scalar_term: bool = False, n_jobs: int = 1):
    return linear_log_sig_forward(displacement, dimension, degree, method=method, scalar_term=scalar_term, n_jobs=n_jobs)


linear_log_sig.__doc__ = linear_log_sig_forward.__doc__
