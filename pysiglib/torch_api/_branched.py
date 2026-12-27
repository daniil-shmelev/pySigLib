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

from ..basis.sig_length import aug_dim
from ..load_siglib import _pysiglib
from ..branched.branched_sig import (
    branched_sig as branched_sig_forward,
    branched_sig_combine as branched_sig_combine_forward,
    branched_sig_length,
    prepare_branched_sig,
)
from ..branched.branched_sig_coef import (
    branched_sig_coef as branched_sig_coef_forward,
    prepare_branched_sig_coef,
    _branched_coef_data,
)
from ..branched.branched_log_sig import (
    _resolve_branched_log_sig_method,
    branched_log_sig as branched_log_sig_forward,
    branched_log_sig_length,
    branched_sig_to_log_sig as branched_sig_to_log_sig_forward,
    prepare_branched_log_sig,
)
from ..branched.linear_branched_sig import linear_branched_sig as linear_branched_sig_forward
from ..branched.linear_branched_log_sig import linear_branched_log_sig as linear_branched_log_sig_forward
from ..branched.branched_sig_join import branched_sig_join as branched_sig_join_forward, _branched_join_scalar_term
from ..branched.branched_log_sig_join import (
    branched_log_sig_join as branched_log_sig_join_forward,
)
from .._core.data_handlers import displacement_to_path
from .._core.param_checks import check_type
from ._common import _has_non_empty_correction, _reject_forward_ad, _require_first_order, _use_custom_op
from ._ops import (
    branched_sig_op,
    branched_sig_coef_op,
    branched_sig_combine_op,
    branched_sig_to_log_sig_op,
    branched_log_sig_from_path_op,
    branched_log_sig_join_op,
)
from ._sig import transform_path


class _EagerBranchedSig(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path, correction, degree, time_aug, lead_lag, end_time, planar, scalar_term, n_jobs):
        out = _pysiglib.branched_sig(
            path, degree, time_aug, lead_lag, end_time, planar, scalar_term, correction, n_jobs,
        )
        saved_corr = None if correction is None else correction.detach().clone()
        ctx.save_for_backward(path, out, saved_corr)
        ctx.degree = degree
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.end_time = end_time
        ctx.planar = planar
        ctx.n_jobs = n_jobs
        return out

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("branched_sig")
        path, bsig, saved_corr = ctx.saved_tensors
        corr = saved_corr if (saved_corr is not None and saved_corr.numel() != 0) else None
        grad = _pysiglib.branched_sig_backprop(
            path, bsig, grad_output, ctx.degree, ctx.time_aug, ctx.lead_lag,
            ctx.end_time, ctx.planar, corr, ctx.n_jobs,
        )
        return grad, None, None, None, None, None, None, None, None


class _EagerBranchedSigCoef(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path, correction, tree_data, time_aug, lead_lag, end_time, planar, n_jobs):
        out = _pysiglib.branched_sig_coef(
            path, tree_data, time_aug, lead_lag, end_time, planar, correction, n_jobs,
        )
        saved_corr = None if correction is None else correction.detach().clone()
        ctx.save_for_backward(path, out, saved_corr)
        ctx.tree_data = tree_data
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.end_time = end_time
        ctx.planar = planar
        ctx.n_jobs = n_jobs
        return out

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("branched_sig_coef")
        path, coefs, saved_corr = ctx.saved_tensors
        corr = saved_corr if (saved_corr is not None and saved_corr.numel() != 0) else None
        grad = _pysiglib.branched_sig_coef_backprop(
            path, ctx.tree_data, coefs, grad_output,
            ctx.time_aug, ctx.lead_lag, ctx.end_time, ctx.planar, corr, ctx.n_jobs,
        )
        return grad, None, None, None, None, None, None, None


class _EagerBranchedSigCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bsig1, bsig2, dimension, degree, planar, n_jobs):
        out = _pysiglib.branched_sig_combine(bsig1, bsig2, dimension, degree, planar, n_jobs)
        ctx.save_for_backward(bsig1, bsig2)
        ctx.dimension = dimension
        ctx.degree = degree
        ctx.planar = planar
        ctx.n_jobs = n_jobs
        return out

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("branched_sig_combine")
        bsig1, bsig2 = ctx.saved_tensors
        d1, d2 = _pysiglib.branched_sig_combine_backprop(
            grad_output, bsig1, bsig2, ctx.dimension, ctx.degree, ctx.planar, ctx.n_jobs,
        )
        return d1, d2, None, None, None, None


class _EagerBranchedSigToLogSig(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bsig, dimension, degree, time_aug, lead_lag, planar, method, n_jobs):
        out = _pysiglib.branched_sig_to_log_sig(
            bsig, dimension, degree, time_aug, lead_lag, planar, method, n_jobs,
        )
        ctx.save_for_backward(bsig)
        ctx.dimension = dimension
        ctx.degree = degree
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.planar = planar
        ctx.method = method
        ctx.n_jobs = n_jobs
        return out

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("branched_sig_to_log_sig")
        bsig, = ctx.saved_tensors
        grad = _pysiglib.branched_sig_to_log_sig_backprop(
            bsig, grad_output, ctx.dimension, ctx.degree,
            ctx.time_aug, ctx.lead_lag, ctx.planar, ctx.method, ctx.n_jobs,
        )
        return grad, None, None, None, None, None, None, None


class _EagerBranchedLogSigFromPath(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path, degree, n_jobs):
        out = _pysiglib.branched_log_sig_from_path(path, degree, n_jobs)
        ctx.save_for_backward(path)
        ctx.degree = degree
        ctx.n_jobs = n_jobs
        return out

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("branched_log_sig")
        path, = ctx.saved_tensors
        grad = _pysiglib.branched_log_sig_from_path_backprop(grad_output, path, ctx.degree, ctx.n_jobs)
        return grad, None, None


class _EagerBranchedLogSigJoin(torch.autograd.Function):
    @staticmethod
    def forward(ctx, blogsig, displacement, dimension, degree, prepend, n_jobs):
        out = _pysiglib.branched_log_sig_join(
            blogsig, displacement, dimension, degree, prepend, n_jobs,
        )
        ctx.save_for_backward(blogsig, displacement)
        ctx.dimension = dimension
        ctx.degree = degree
        ctx.prepend = prepend
        ctx.n_jobs = n_jobs
        return out

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("branched_log_sig_join")
        blogsig, displacement = ctx.saved_tensors
        d_ls, d_disp = _pysiglib.branched_log_sig_join_backprop(
            grad_output, blogsig, displacement, ctx.dimension, ctx.degree, ctx.prepend, ctx.n_jobs,
        )
        return d_ls, d_disp, None, None, None, None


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
    _reject_forward_ad("branched_sig_coef")
    if (correction is not None and not isinstance(correction, torch.Tensor)) or path.ndim < 2 or path.shape[-1] == 0:
        return branched_sig_coef_forward(
            path, trees, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, planar=planar, correction=correction, n_jobs=n_jobs)
    ad = aug_dim(int(path.shape[-1]), time_aug, lead_lag)
    _, _, tree_data = _branched_coef_data(trees, ad, planar)
    if _use_custom_op(path, correction):
        return branched_sig_coef_op(
            path, correction, tree_data,
            time_aug, lead_lag, end_time, planar, n_jobs,
        )
    if torch.is_grad_enabled() and path.requires_grad:
        return _EagerBranchedSigCoef.apply(
            path, correction, tree_data, time_aug, lead_lag, end_time, planar, n_jobs,
        )
    return _pysiglib.branched_sig_coef(
        path, tree_data, time_aug, lead_lag, end_time, planar, correction, n_jobs,
    )


branched_sig_coef.__doc__ = branched_sig_coef_forward.__doc__


def branched_sig(
        path: Union[np.ndarray, torch.Tensor],
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.0,
        planar: bool = False,
        scalar_term: bool = False,
        correction=None,
        n_jobs: int = 1,
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(path, torch.Tensor) or (correction is not None and not isinstance(correction, torch.Tensor)):
        return branched_sig_forward(
            path, degree, scalar_term=scalar_term, n_jobs=n_jobs,
            time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
            planar=planar, correction=correction)
    _reject_forward_ad("branched_sig")
    if _use_custom_op(path, correction):
        return branched_sig_op(path, correction, degree, time_aug, lead_lag, end_time, planar, scalar_term, n_jobs)
    if torch.is_grad_enabled() and path.requires_grad:
        return _EagerBranchedSig.apply(
            path, correction, degree, time_aug, lead_lag, end_time, planar, scalar_term, n_jobs,
        )
    return _pysiglib.branched_sig(
        path, degree, time_aug, lead_lag, end_time, planar, scalar_term, correction, n_jobs,
    )


branched_sig.__doc__ = branched_sig_forward.__doc__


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
    _reject_forward_ad("branched_sig_combine")
    if _use_custom_op(bsig1, bsig2):
        return branched_sig_combine_op(bsig1, bsig2, dimension, degree, planar, n_jobs)
    if torch.is_grad_enabled() and (bsig1.requires_grad or bsig2.requires_grad):
        return _EagerBranchedSigCombine.apply(bsig1, bsig2, dimension, degree, planar, n_jobs)
    return _pysiglib.branched_sig_combine(bsig1, bsig2, dimension, degree, planar, n_jobs)


branched_sig_combine.__doc__ = branched_sig_combine_forward.__doc__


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
    _reject_forward_ad("branched_sig_to_log_sig")
    method = _resolve_branched_log_sig_method(method, planar)
    if method == 3:
        raise ValueError(
            "method=3 is not supported in branched_sig_to_log_sig. "
            "Use branched_log_sig(path, degree, method=3) instead.")
    if _use_custom_op(bsig):
        return branched_sig_to_log_sig_op(
            bsig, dimension, degree, time_aug, lead_lag, planar, method, n_jobs)
    if torch.is_grad_enabled() and bsig.requires_grad:
        return _EagerBranchedSigToLogSig.apply(
            bsig, dimension, degree, time_aug, lead_lag, planar, method, n_jobs,
        )
    return _pysiglib.branched_sig_to_log_sig(
        bsig, dimension, degree, time_aug, lead_lag, planar, method, n_jobs,
    )


branched_sig_to_log_sig.__doc__ = branched_sig_to_log_sig_forward.__doc__


def branched_log_sig(
        path: Union[np.ndarray, torch.Tensor],
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.0,
        planar: bool = False,
        scalar_term: bool = False,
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
                method=method, correction=correction, n_jobs=n_jobs)
        _reject_forward_ad("branched_log_sig")
        transformed = transform_path(
            path, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs,
        ) if (time_aug or lead_lag) else path
        if _use_custom_op(transformed):
            return branched_log_sig_from_path_op(transformed, degree, n_jobs)
        if torch.is_grad_enabled() and transformed.requires_grad:
            return _EagerBranchedLogSigFromPath.apply(transformed, degree, n_jobs)
        return _pysiglib.branched_log_sig_from_path(transformed, degree, n_jobs)
    bsig = branched_sig(
        path, degree, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
        planar=planar, scalar_term=scalar_term, correction=correction, n_jobs=n_jobs)
    dimension = int(path.shape[-1])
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


def branched_log_sig_join(blogsig, displacement, dimension: int, degree: int, *,
                          prepend: bool = False, n_jobs: int = 1):
    if not isinstance(blogsig, torch.Tensor) or not isinstance(displacement, torch.Tensor):
        return branched_log_sig_join_forward(blogsig, displacement, dimension, degree, prepend=prepend, n_jobs=n_jobs)
    _reject_forward_ad("branched_log_sig_join")
    if _use_custom_op(blogsig, displacement):
        return branched_log_sig_join_op(blogsig, displacement, dimension, degree, prepend, n_jobs)
    if torch.is_grad_enabled() and (blogsig.requires_grad or displacement.requires_grad):
        return _EagerBranchedLogSigJoin.apply(blogsig, displacement, dimension, degree, prepend, n_jobs)
    return _pysiglib.branched_log_sig_join(blogsig, displacement, dimension, degree, prepend, n_jobs)


branched_log_sig_join.__doc__ = branched_log_sig_join_forward.__doc__
