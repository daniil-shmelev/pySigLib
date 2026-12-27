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

from typing import Union, Optional
import numpy as np
import torch

from ..branched.branched_sig import (
    branched_sig as branched_sig_forward,
    branched_sig_combine as branched_sig_combine_forward,
    branched_sig_length,
    prepare_branched_sig,
)
from ..branched.branched_sig_backprop import branched_sig_backprop, branched_sig_combine_backprop
from ..branched.branched_sig_coef import (
    branched_sig_coef as branched_sig_coef_forward,
    prepare_branched_sig_coef,
)
from ..branched.branched_sig_coef_backprop import branched_sig_coef_backprop
from ..branched.branched_log_sig import (
    _resolve_branched_log_sig_method,
    branched_log_sig as branched_log_sig_forward,
    branched_log_sig_length,
    branched_sig_to_log_sig as branched_sig_to_log_sig_forward,
    prepare_branched_log_sig,
)
from ..branched.branched_log_sig_backprop import (
    _branched_log_sig_from_path_backprop,
    branched_sig_to_log_sig_backprop,
)
from ..branched.linear_branched_sig import linear_branched_sig as linear_branched_sig_forward
from ..branched.linear_branched_log_sig import linear_branched_log_sig as linear_branched_log_sig_forward
from ..branched.branched_sig_join import branched_sig_join as branched_sig_join_forward, _branched_join_scalar_term
from ..branched.branched_log_sig_join import (
    branched_log_sig_join as branched_log_sig_join_forward,
    branched_log_sig_join_backprop,
)
from .._core.data_handlers import displacement_to_path
from .._core.param_checks import check_type
from ..sig.transform_path_backprop import transform_path_backprop
from ._common import _has_non_empty_correction, _require_first_order
from ._sig import transform_path


class BranchedSigCoef(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path, correction, basis_elements, time_aug, lead_lag, end_time, planar, n_jobs):
        coefs = branched_sig_coef_forward(
            path, basis_elements, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, planar=planar, correction=correction, n_jobs=n_jobs)
        saved_correction = correction.detach().clone() if correction is not None else path.new_empty((0,))
        ctx.save_for_backward(path, coefs, saved_correction)
        ctx.basis_elements = basis_elements
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.end_time = end_time
        ctx.planar = planar
        ctx.n_jobs = n_jobs
        return coefs

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("branched_sig_coef")
        path, coefs, correction = ctx.saved_tensors
        grad = branched_sig_coef_backprop(
            path, ctx.basis_elements, coefs, grad_output,
            time_aug=ctx.time_aug, lead_lag=ctx.lead_lag, end_time=ctx.end_time,
            planar=ctx.planar, correction=correction, n_jobs=ctx.n_jobs)
        return grad, None, None, None, None, None, None, None


def branched_sig_coef(
        path: Union[np.ndarray, torch.Tensor],
        trees,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.0,
        planar: bool = False,
        correction=None,
        n_jobs: int = 1,
) -> Union[np.ndarray, torch.Tensor]:
    if isinstance(path, np.ndarray):
        return branched_sig_coef_forward(
            path, trees, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, planar=planar, correction=correction, n_jobs=n_jobs)
    check_type(path, "path", torch.Tensor)
    return BranchedSigCoef.apply(
        path, correction, trees, time_aug, lead_lag, end_time, planar, n_jobs)


branched_sig_coef.__doc__ = branched_sig_coef_forward.__doc__


class BranchedSig(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path, correction, degree, time_aug, lead_lag, end_time, planar, scalar_term, stream, n_jobs):
        bsig = branched_sig_forward(path, degree, scalar_term=scalar_term, stream=stream, n_jobs=n_jobs,
                                     time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, planar=planar,
                                     correction=correction)

        saved_correction = correction.detach().clone() if correction is not None else path.new_empty((0,))
        ctx.save_for_backward(path, bsig, saved_correction)
        ctx.degree = degree
        ctx.scalar_term = scalar_term
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.end_time = end_time
        ctx.n_jobs = n_jobs
        ctx.planar = planar

        return bsig

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("branched_sig")
        path, bsig, saved_correction = ctx.saved_tensors
        grad = branched_sig_backprop(path, bsig, grad_output, ctx.degree,
                                     time_aug=ctx.time_aug, lead_lag=ctx.lead_lag, end_time=ctx.end_time,
                                     planar=ctx.planar, correction=saved_correction, n_jobs=ctx.n_jobs)
        return grad, None, None, None, None, None, None, None, None, None


def branched_sig(
        path: Union[np.ndarray, torch.Tensor],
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
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(path, torch.Tensor):
        return branched_sig_forward(
            path, degree, scalar_term=scalar_term, stream=stream, n_jobs=n_jobs,
            time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
            planar=planar, correction=correction)
    return BranchedSig.apply(path, correction, degree, time_aug, lead_lag, end_time, planar, scalar_term, stream, n_jobs)


branched_sig.__doc__ = branched_sig_forward.__doc__


class BranchedSigCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bsig1, bsig2, dimension, degree, planar, n_jobs):
        combined = branched_sig_combine_forward(bsig1, bsig2, dimension, degree,
                                                planar=planar, n_jobs=n_jobs)
        ctx.save_for_backward(bsig1, bsig2)
        ctx.dimension = dimension
        ctx.degree = degree
        ctx.n_jobs = n_jobs
        ctx.planar = planar

        return combined

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("branched_sig_combine")
        bsig1, bsig2 = ctx.saved_tensors
        d1, d2 = branched_sig_combine_backprop(
            grad_output, bsig1, bsig2, ctx.dimension, ctx.degree,
            planar=ctx.planar, n_jobs=ctx.n_jobs)
        return d1, d2, None, None, None, None


def branched_sig_combine(
        bsig1: Union[np.ndarray, torch.Tensor],
        bsig2: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        planar: bool = False,
        n_jobs: int = 1,
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(bsig1, torch.Tensor) or not isinstance(bsig2, torch.Tensor):
        return branched_sig_combine_forward(
            bsig1, bsig2, dimension, degree, planar=planar, n_jobs=n_jobs)
    return BranchedSigCombine.apply(bsig1, bsig2, dimension, degree, planar, n_jobs)


branched_sig_combine.__doc__ = branched_sig_combine_forward.__doc__


class BranchedSigToLogSig(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bsig, dimension, degree, time_aug, lead_lag, planar, method, n_jobs):
        blogsig = branched_sig_to_log_sig_forward(
            bsig, dimension, degree, time_aug=time_aug, lead_lag=lead_lag,
            planar=planar, method=method, n_jobs=n_jobs)
        ctx.save_for_backward(bsig)
        ctx.dimension = dimension
        ctx.degree = degree
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.planar = planar
        ctx.method = method
        ctx.n_jobs = n_jobs
        return blogsig

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("branched_sig_to_log_sig")
        bsig, = ctx.saved_tensors
        grad = branched_sig_to_log_sig_backprop(
            bsig, grad_output, ctx.dimension, ctx.degree,
            time_aug=ctx.time_aug, lead_lag=ctx.lead_lag,
            planar=ctx.planar, method=ctx.method, n_jobs=ctx.n_jobs)
        return grad, None, None, None, None, None, None, None


def branched_sig_to_log_sig(
        bsig: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        planar: bool = False,
        method: Optional[int] = None,
        n_jobs: int = 1,
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(bsig, torch.Tensor):
        return branched_sig_to_log_sig_forward(
            bsig, dimension, degree, time_aug=time_aug, lead_lag=lead_lag,
            planar=planar, method=method, n_jobs=n_jobs)
    method = _resolve_branched_log_sig_method(method, planar)
    if method == 3:
        raise ValueError(
            "method=3 is not supported in branched_sig_to_log_sig. "
            "Use branched_log_sig(path, degree, method=3) instead.")
    return BranchedSigToLogSig.apply(
        bsig, dimension, degree, time_aug, lead_lag, planar, method, n_jobs)


branched_sig_to_log_sig.__doc__ = branched_sig_to_log_sig_forward.__doc__


class BranchedLogSigFromPath(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path, degree, time_aug, lead_lag, end_time, stream, n_jobs):
        if time_aug or lead_lag:
            transformed = transform_path(
                path, time_aug=time_aug, lead_lag=lead_lag,
                end_time=end_time, n_jobs=n_jobs)
        else:
            transformed = path
        result = branched_log_sig_forward(
            transformed, degree, planar=True, method=3,
            time_aug=False, lead_lag=False, stream=stream, n_jobs=n_jobs)
        ctx.save_for_backward(transformed)
        ctx.degree = degree
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.end_time = end_time
        ctx.n_jobs = n_jobs
        return result

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("branched_log_sig")
        transformed, = ctx.saved_tensors
        d_path = _branched_log_sig_from_path_backprop(
            grad_output, transformed, ctx.degree, n_jobs=ctx.n_jobs)
        if ctx.time_aug or ctx.lead_lag:
            d_path = transform_path_backprop(
                d_path, time_aug=ctx.time_aug, lead_lag=ctx.lead_lag,
                end_time=ctx.end_time, n_jobs=ctx.n_jobs)
        return d_path, None, None, None, None, None, None


def branched_log_sig(
        path: Union[np.ndarray, torch.Tensor],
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
) -> Union[np.ndarray, torch.Tensor]:
    method = _resolve_branched_log_sig_method(method, planar)
    if method == 3:
        if not isinstance(path, torch.Tensor) or _has_non_empty_correction(correction):
            return branched_log_sig_forward(
                path, degree, time_aug=time_aug, lead_lag=lead_lag,
                end_time=end_time, planar=planar, scalar_term=scalar_term,
                method=method, stream=stream, correction=correction, n_jobs=n_jobs)
        if path.requires_grad:
            return BranchedLogSigFromPath.apply(
                path, degree, time_aug, lead_lag, end_time, stream, n_jobs)
        return branched_log_sig_forward(
            path, degree, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, planar=planar, scalar_term=scalar_term,
            method=method, stream=stream, n_jobs=n_jobs)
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
    if not isinstance(displacement, torch.Tensor):
        return linear_branched_sig_forward(displacement, dimension, degree, planar=planar, scalar_term=scalar_term, n_jobs=n_jobs)
    path = displacement_to_path(displacement, dimension)
    return branched_sig(path, degree, planar=planar, scalar_term=scalar_term, n_jobs=n_jobs)


linear_branched_sig.__doc__ = linear_branched_sig_forward.__doc__


def linear_branched_log_sig(displacement, dimension: int, degree: int, *,
                            planar: bool = False, scalar_term: bool = False,
                            method: Optional[int] = None, n_jobs: int = 1):
    if not isinstance(displacement, torch.Tensor):
        return linear_branched_log_sig_forward(displacement, dimension, degree, planar=planar, scalar_term=scalar_term, method=method, n_jobs=n_jobs)
    path = displacement_to_path(displacement, dimension)
    return branched_log_sig(path, degree, planar=planar, scalar_term=scalar_term, method=method, n_jobs=n_jobs)


linear_branched_log_sig.__doc__ = linear_branched_log_sig_forward.__doc__


def branched_sig_join(bsig, displacement, dimension: int, degree: int, *,
                      planar: bool = False, prepend: bool = False, n_jobs: int = 1):
    if not isinstance(bsig, torch.Tensor) or not isinstance(displacement, torch.Tensor):
        return branched_sig_join_forward(bsig, displacement, dimension, degree, planar=planar, prepend=prepend, n_jobs=n_jobs)
    check_type(prepend, "prepend", bool)
    scalar_term = _branched_join_scalar_term(bsig, displacement, dimension, degree, planar)
    segment = linear_branched_sig(displacement, dimension, degree, planar=planar, scalar_term=scalar_term, n_jobs=n_jobs)
    left, right = (segment, bsig) if prepend else (bsig, segment)
    return branched_sig_combine(left, right, dimension, degree, planar=planar, n_jobs=n_jobs)


branched_sig_join.__doc__ = branched_sig_join_forward.__doc__


class BranchedLogSigJoin(torch.autograd.Function):
    @staticmethod
    def forward(ctx, blogsig, displacement, dimension, degree, prepend, n_jobs):
        result = branched_log_sig_join_forward(blogsig, displacement, dimension, degree, prepend=prepend, n_jobs=n_jobs)
        ctx.save_for_backward(blogsig, displacement)
        ctx.dimension = dimension
        ctx.degree = degree
        ctx.prepend = prepend
        ctx.n_jobs = n_jobs
        return result

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("branched_log_sig_join")
        blogsig, displacement = ctx.saved_tensors
        d_logsig, d_displacement = branched_log_sig_join_backprop(
            grad_output, blogsig, displacement, ctx.dimension, ctx.degree, prepend=ctx.prepend, n_jobs=ctx.n_jobs)
        return d_logsig, d_displacement, None, None, None, None


def branched_log_sig_join(blogsig, displacement, dimension: int, degree: int, *,
                          prepend: bool = False, n_jobs: int = 1):
    if not isinstance(blogsig, torch.Tensor) or not isinstance(displacement, torch.Tensor):
        return branched_log_sig_join_forward(blogsig, displacement, dimension, degree, prepend=prepend, n_jobs=n_jobs)
    return BranchedLogSigJoin.apply(blogsig, displacement, dimension, degree, prepend, n_jobs)


branched_log_sig_join.__doc__ = branched_log_sig_join_forward.__doc__
