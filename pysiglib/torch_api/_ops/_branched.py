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

from typing import Optional, Sequence

import torch

from ...load_siglib import _pysiglib
from ...basis.sig_length import aug_dim
from ...branched.branched_sig import branched_sig_length
from ...branched.branched_log_sig import branched_log_sig_length
from .._common import _reject_forward_ad, _require_first_order


def _tree_data_num_trees(tree_data: Sequence[int]) -> int:
    if len(tree_data) == 0 or tree_data[0] <= 0:
        raise ValueError("branched_sig_coef requires non-empty tree_data with at least one tree")
    return int(tree_data[0])


# =========================================================================
# 11. branched_sig
# =========================================================================

@torch.library.custom_op("pysiglib::branched_sig", mutates_args=())
def branched_sig_op(
    path: torch.Tensor,
    correction: Optional[torch.Tensor],
    degree: int,
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    planar: bool,
    scalar_term: bool,
    n_jobs: int,
) -> torch.Tensor:
    _reject_forward_ad("branched_sig")
    return _pysiglib.branched_sig(
        path, degree, time_aug, lead_lag, end_time, planar, scalar_term, correction, n_jobs,
    )


@branched_sig_op.register_fake
def _(path, correction, degree, time_aug, lead_lag, end_time, planar, scalar_term, n_jobs):
    _reject_forward_ad("branched_sig")
    dim = aug_dim(int(path.shape[-1]), time_aug, lead_lag)
    out_len = branched_sig_length(dim, degree, planar=planar, scalar_term=scalar_term)
    return path.new_empty((*path.shape[:-2], out_len))


@torch.library.custom_op("pysiglib::branched_sig_backward", mutates_args=())
def branched_sig_backward_op(
    path: torch.Tensor,
    bsig: torch.Tensor,
    grad_output: torch.Tensor,
    correction: Optional[torch.Tensor],
    degree: int,
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    planar: bool,
    n_jobs: int,
) -> torch.Tensor:
    return _pysiglib.branched_sig_backprop(
        path, bsig, grad_output, degree, time_aug, lead_lag, end_time, planar, correction, n_jobs,
    )


@branched_sig_backward_op.register_fake
def _(path, bsig, grad_output, correction, degree, time_aug, lead_lag, end_time, planar, n_jobs):
    return path.new_empty(path.shape)


def _branched_sig_setup_context(ctx, inputs, output):
    path, correction, degree, time_aug, lead_lag, end_time, planar, scalar_term, n_jobs = inputs
    saved_corr = None if correction is None else correction.detach().clone()
    ctx.save_for_backward(path, output, saved_corr)
    ctx.degree = degree
    ctx.time_aug = time_aug
    ctx.lead_lag = lead_lag
    ctx.end_time = end_time
    ctx.planar = planar
    ctx.n_jobs = n_jobs


def _branched_sig_backward(ctx, grad_output):
    _require_first_order("branched_sig")
    path, bsig, saved_corr = ctx.saved_tensors
    corr = saved_corr if (saved_corr is not None and saved_corr.numel() != 0) else None
    grad = branched_sig_backward_op(
        path, bsig, grad_output, corr,
        ctx.degree, ctx.time_aug, ctx.lead_lag, ctx.end_time, ctx.planar, ctx.n_jobs,
    )
    return grad, None, None, None, None, None, None, None, None


branched_sig_op.register_autograd(_branched_sig_backward, setup_context=_branched_sig_setup_context)


# =========================================================================
# 12. branched_sig_coef
# =========================================================================

@torch.library.custom_op("pysiglib::branched_sig_coef", mutates_args=())
def branched_sig_coef_op(
    path: torch.Tensor,
    correction: Optional[torch.Tensor],
    tree_data: Sequence[int],
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    planar: bool,
    n_jobs: int,
) -> torch.Tensor:
    _reject_forward_ad("branched_sig_coef")
    return _pysiglib.branched_sig_coef(
        path, list(tree_data),
        time_aug, lead_lag, end_time, planar, correction, n_jobs,
    )


@branched_sig_coef_op.register_fake
def _(path, correction, tree_data, time_aug, lead_lag, end_time, planar, n_jobs):
    _reject_forward_ad("branched_sig_coef")
    num_trees = _tree_data_num_trees(tree_data)
    return path.new_empty((*path.shape[:-2], num_trees))


@torch.library.custom_op("pysiglib::branched_sig_coef_backward", mutates_args=())
def branched_sig_coef_backward_op(
    path: torch.Tensor,
    coefs: torch.Tensor,
    grad_output: torch.Tensor,
    correction: Optional[torch.Tensor],
    tree_data: Sequence[int],
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    planar: bool,
    n_jobs: int,
) -> torch.Tensor:
    return _pysiglib.branched_sig_coef_backprop(
        path, list(tree_data), coefs, grad_output,
        time_aug, lead_lag, end_time, planar, correction, n_jobs,
    )


@branched_sig_coef_backward_op.register_fake
def _(path, coefs, grad_output, correction, tree_data, time_aug, lead_lag, end_time, planar, n_jobs):
    _tree_data_num_trees(tree_data)
    return path.new_empty(path.shape)


def _branched_sig_coef_setup_context(ctx, inputs, output):
    path, correction, tree_data, time_aug, lead_lag, end_time, planar, n_jobs = inputs
    saved_corr = None if correction is None else correction.detach().clone()
    ctx.save_for_backward(path, output, saved_corr)
    ctx.tree_data = list(tree_data)
    ctx.time_aug = time_aug
    ctx.lead_lag = lead_lag
    ctx.end_time = end_time
    ctx.planar = planar
    ctx.n_jobs = n_jobs


def _branched_sig_coef_backward(ctx, grad_output):
    _require_first_order("branched_sig_coef")
    path, coefs, saved_corr = ctx.saved_tensors
    corr = saved_corr if (saved_corr is not None and saved_corr.numel() != 0) else None
    grad = branched_sig_coef_backward_op(
        path, coefs, grad_output, corr,
        ctx.tree_data, ctx.time_aug, ctx.lead_lag, ctx.end_time, ctx.planar, ctx.n_jobs,
    )
    return grad, None, None, None, None, None, None, None


branched_sig_coef_op.register_autograd(_branched_sig_coef_backward, setup_context=_branched_sig_coef_setup_context)


# =========================================================================
# 13. branched_sig_combine
# =========================================================================

@torch.library.custom_op("pysiglib::branched_sig_combine", mutates_args=())
def branched_sig_combine_op(
    bsig1: torch.Tensor,
    bsig2: torch.Tensor,
    dimension: int,
    degree: int,
    planar: bool,
    n_jobs: int,
) -> torch.Tensor:
    _reject_forward_ad("branched_sig_combine")
    return _pysiglib.branched_sig_combine(bsig1, bsig2, dimension, degree, planar, n_jobs)


@branched_sig_combine_op.register_fake
def _(bsig1, bsig2, dimension, degree, planar, n_jobs):
    _reject_forward_ad("branched_sig_combine")
    return bsig1.new_empty(bsig1.shape)


@torch.library.custom_op("pysiglib::branched_sig_combine_backward", mutates_args=())
def branched_sig_combine_backward_op(
    grad_output: torch.Tensor,
    bsig1: torch.Tensor,
    bsig2: torch.Tensor,
    dimension: int,
    degree: int,
    planar: bool,
    n_jobs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _pysiglib.branched_sig_combine_backprop(
        grad_output, bsig1, bsig2, dimension, degree, planar, n_jobs,
    )


@branched_sig_combine_backward_op.register_fake
def _(grad_output, bsig1, bsig2, dimension, degree, planar, n_jobs):
    return bsig1.new_empty(bsig1.shape), bsig2.new_empty(bsig2.shape)


def _branched_sig_combine_setup_context(ctx, inputs, output):
    bsig1, bsig2, dimension, degree, planar, n_jobs = inputs
    ctx.save_for_backward(bsig1, bsig2)
    ctx.dimension = dimension
    ctx.degree = degree
    ctx.planar = planar
    ctx.n_jobs = n_jobs


def _branched_sig_combine_backward(ctx, grad_output):
    _require_first_order("branched_sig_combine")
    bsig1, bsig2 = ctx.saved_tensors
    d1, d2 = branched_sig_combine_backward_op(
        grad_output, bsig1, bsig2, ctx.dimension, ctx.degree, ctx.planar, ctx.n_jobs,
    )
    return d1, d2, None, None, None, None


branched_sig_combine_op.register_autograd(
    _branched_sig_combine_backward, setup_context=_branched_sig_combine_setup_context,
)


# =========================================================================
# 14. branched_sig_to_log_sig
# =========================================================================

@torch.library.custom_op("pysiglib::branched_sig_to_log_sig", mutates_args=())
def branched_sig_to_log_sig_op(
    bsig: torch.Tensor,
    dimension: int,
    degree: int,
    time_aug: bool,
    lead_lag: bool,
    planar: bool,
    method: int,
    n_jobs: int,
) -> torch.Tensor:
    _reject_forward_ad("branched_sig_to_log_sig")
    return _pysiglib.branched_sig_to_log_sig(
        bsig, dimension, degree, time_aug, lead_lag, planar, method, n_jobs,
    )


@branched_sig_to_log_sig_op.register_fake
def _(bsig, dimension, degree, time_aug, lead_lag, planar, method, n_jobs):
    _reject_forward_ad("branched_sig_to_log_sig")
    ad = aug_dim(dimension, time_aug, lead_lag)
    out_len = bsig.shape[-1] if method == 0 else branched_log_sig_length(ad, degree, planar=True)
    return bsig.new_empty((*bsig.shape[:-1], out_len))


@torch.library.custom_op("pysiglib::branched_sig_to_log_sig_backward", mutates_args=())
def branched_sig_to_log_sig_backward_op(
    bsig: torch.Tensor,
    grad_output: torch.Tensor,
    dimension: int,
    degree: int,
    time_aug: bool,
    lead_lag: bool,
    planar: bool,
    method: int,
    n_jobs: int,
) -> torch.Tensor:
    return _pysiglib.branched_sig_to_log_sig_backprop(
        bsig, grad_output, dimension, degree, time_aug, lead_lag, planar, method, n_jobs,
    )


@branched_sig_to_log_sig_backward_op.register_fake
def _(bsig, grad_output, dimension, degree, time_aug, lead_lag, planar, method, n_jobs):
    return bsig.new_empty(bsig.shape)


def _branched_sig_to_log_sig_setup_context(ctx, inputs, output):
    bsig, dimension, degree, time_aug, lead_lag, planar, method, n_jobs = inputs
    ctx.save_for_backward(bsig)
    ctx.dimension = dimension
    ctx.degree = degree
    ctx.time_aug = time_aug
    ctx.lead_lag = lead_lag
    ctx.planar = planar
    ctx.method = method
    ctx.n_jobs = n_jobs


def _branched_sig_to_log_sig_backward(ctx, grad_output):
    _require_first_order("branched_sig_to_log_sig")
    bsig, = ctx.saved_tensors
    grad = branched_sig_to_log_sig_backward_op(
        bsig, grad_output, ctx.dimension, ctx.degree,
        ctx.time_aug, ctx.lead_lag, ctx.planar, ctx.method, ctx.n_jobs,
    )
    return grad, None, None, None, None, None, None, None


branched_sig_to_log_sig_op.register_autograd(
    _branched_sig_to_log_sig_backward, setup_context=_branched_sig_to_log_sig_setup_context,
)


# =========================================================================
# 15. branched_log_sig_from_path (method=3)
# =========================================================================

@torch.library.custom_op("pysiglib::branched_log_sig_from_path", mutates_args=())
def branched_log_sig_from_path_op(
    path: torch.Tensor,
    degree: int,
    n_jobs: int,
) -> torch.Tensor:
    _reject_forward_ad("branched_log_sig")
    return _pysiglib.branched_log_sig_from_path(path, degree, n_jobs)


@branched_log_sig_from_path_op.register_fake
def _(path, degree, n_jobs):
    _reject_forward_ad("branched_log_sig")
    out_len = branched_log_sig_length(int(path.shape[-1]), degree, planar=True)
    return path.new_empty((*path.shape[:-2], out_len))


@torch.library.custom_op("pysiglib::branched_log_sig_from_path_backward", mutates_args=())
def branched_log_sig_from_path_backward_op(
    grad_output: torch.Tensor,
    path: torch.Tensor,
    degree: int,
    n_jobs: int,
) -> torch.Tensor:
    return _pysiglib.branched_log_sig_from_path_backprop(grad_output, path, degree, n_jobs)


@branched_log_sig_from_path_backward_op.register_fake
def _(grad_output, path, degree, n_jobs):
    return path.new_empty(path.shape)


def _branched_log_sig_from_path_setup_context(ctx, inputs, output):
    path, degree, n_jobs = inputs
    ctx.save_for_backward(path)
    ctx.degree = degree
    ctx.n_jobs = n_jobs


def _branched_log_sig_from_path_backward(ctx, grad_output):
    _require_first_order("branched_log_sig")
    path, = ctx.saved_tensors
    grad = branched_log_sig_from_path_backward_op(grad_output, path, ctx.degree, ctx.n_jobs)
    return grad, None, None


branched_log_sig_from_path_op.register_autograd(
    _branched_log_sig_from_path_backward, setup_context=_branched_log_sig_from_path_setup_context,
)


# =========================================================================
# 16. branched_log_sig_join
# =========================================================================

@torch.library.custom_op("pysiglib::branched_log_sig_join", mutates_args=())
def branched_log_sig_join_op(
    blogsig: torch.Tensor,
    displacement: torch.Tensor,
    dimension: int,
    degree: int,
    prepend: bool,
    n_jobs: int,
) -> torch.Tensor:
    _reject_forward_ad("branched_log_sig_join")
    return _pysiglib.branched_log_sig_join(
        blogsig, displacement, dimension, degree, prepend, n_jobs,
    )


@branched_log_sig_join_op.register_fake
def _(blogsig, displacement, dimension, degree, prepend, n_jobs):
    _reject_forward_ad("branched_log_sig_join")
    return blogsig.new_empty(blogsig.shape)


@torch.library.custom_op("pysiglib::branched_log_sig_join_backward", mutates_args=())
def branched_log_sig_join_backward_op(
    grad_output: torch.Tensor,
    blogsig: torch.Tensor,
    displacement: torch.Tensor,
    dimension: int,
    degree: int,
    prepend: bool,
    n_jobs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _pysiglib.branched_log_sig_join_backprop(
        grad_output, blogsig, displacement, dimension, degree, prepend, n_jobs,
    )


@branched_log_sig_join_backward_op.register_fake
def _(grad_output, blogsig, displacement, dimension, degree, prepend, n_jobs):
    return blogsig.new_empty(blogsig.shape), displacement.new_empty(displacement.shape)


def _branched_log_sig_join_setup_context(ctx, inputs, output):
    blogsig, displacement, dimension, degree, prepend, n_jobs = inputs
    ctx.save_for_backward(blogsig, displacement)
    ctx.dimension = dimension
    ctx.degree = degree
    ctx.prepend = prepend
    ctx.n_jobs = n_jobs


def _branched_log_sig_join_backward(ctx, grad_output):
    _require_first_order("branched_log_sig_join")
    blogsig, displacement = ctx.saved_tensors
    d_ls, d_disp = branched_log_sig_join_backward_op(
        grad_output, blogsig, displacement, ctx.dimension, ctx.degree, ctx.prepend, ctx.n_jobs,
    )
    return d_ls, d_disp, None, None, None, None


branched_log_sig_join_op.register_autograd(
    _branched_log_sig_join_backward, setup_context=_branched_log_sig_join_setup_context,
)
