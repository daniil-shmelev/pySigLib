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

import math
from typing import Optional, Sequence

import torch

from ..load_siglib import _pysiglib
from ..basis.sig_length import aug_dim, sig_length, log_sig_length
from ..branched.branched_sig import branched_sig_length
from ..branched.branched_log_sig import branched_log_sig_length
from .._core.param_checks import dyadic_grid_length
from ..kernels.static_kernels import (
    LinearKernel,
    ScaledLinearKernel,
    RBFKernel,
    PolynomialKernel,
    Matern12Kernel,
    Matern32Kernel,
    Matern52Kernel,
    RationalQuadraticKernel,
)
from ..kernels.sig_kernel import (
    sig_kernel as sig_kernel_forward,
    sig_kernel_gram as sig_kernel_gram_forward,
)
from ..kernels.sig_kernel_backprop import (
    sig_kernel_backprop,
    sig_kernel_gram_backprop,
)
from ..kernels.branched_sig_kernel import (
    branched_sig_kernel as branched_sig_kernel_forward,
    branched_sig_kernel_gram as branched_sig_kernel_gram_forward,
)
from ..kernels.branched_sig_kernel_backprop import (
    branched_sig_kernel_backprop,
    branched_sig_kernel_gram_backprop,
)
from ._common import _require_first_order


# =========================================================================
# Built-in StaticKernel serialization for torch.library.custom_op schemas
# =========================================================================

def _encode_static_kernel(static_kernel):
    """Return ``(kind, params)`` for built-in static kernels, or ``None`` for custom subclasses."""
    if static_kernel is None or type(static_kernel) is LinearKernel:
        return "linear", []
    if type(static_kernel) is ScaledLinearKernel:
        return "scaled_linear", [float(static_kernel.scale)]
    if type(static_kernel) is RBFKernel:
        return "rbf", [float(static_kernel.sigma)]
    if type(static_kernel) is PolynomialKernel:
        return "poly", [float(static_kernel.degree), float(static_kernel.gamma), float(static_kernel.scale)]
    if type(static_kernel) is Matern12Kernel:
        return "matern12", [float(static_kernel.sigma)]
    if type(static_kernel) is Matern32Kernel:
        return "matern32", [float(static_kernel.sigma)]
    if type(static_kernel) is Matern52Kernel:
        return "matern52", [float(static_kernel.sigma)]
    if type(static_kernel) is RationalQuadraticKernel:
        return "rq", [float(static_kernel.sigma), float(static_kernel.alpha)]
    return None


def _decode_static_kernel(kind: str, params: Sequence[float]):
    if kind == "linear":
        return None
    if kind == "scaled_linear":
        return ScaledLinearKernel(params[0])
    if kind == "rbf":
        return RBFKernel(params[0])
    if kind == "poly":
        return PolynomialKernel(params[0], params[1], params[2])
    if kind == "matern12":
        return Matern12Kernel(params[0])
    if kind == "matern32":
        return Matern32Kernel(params[0])
    if kind == "matern52":
        return Matern52Kernel(params[0])
    if kind == "rq":
        return RationalQuadraticKernel(params[0], params[1])
    raise ValueError(f"Unknown built-in static kernel kind: {kind!r}")


# =========================================================================
# 1. sig
# =========================================================================

@torch.library.custom_op("pysiglib::sig", mutates_args=())
def sig_op(
    path: torch.Tensor,
    correction: Optional[torch.Tensor],
    degree: int,
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    scalar_term: bool,
    method: str,
    ps_split: int,
    n_jobs: int,
) -> torch.Tensor:
    ps_arg = None if ps_split == 0 else ps_split
    return _pysiglib.sig(
        path, degree, time_aug, lead_lag, end_time, scalar_term,
        correction, method, ps_arg, n_jobs,
    )


@sig_op.register_fake
def _(path, correction, degree, time_aug, lead_lag, end_time, scalar_term, method, ps_split, n_jobs):
    dim = aug_dim(path.shape[-1], time_aug, lead_lag)
    out_len = sig_length(dim, degree, scalar_term=scalar_term)
    return path.new_empty((*path.shape[:-2], out_len))


@torch.library.custom_op("pysiglib::sig_backward", mutates_args=())
def sig_backward_op(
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


@sig_backward_op.register_fake
def _(path, sig_val, grad_output, correction, degree, time_aug, lead_lag, end_time, method, ps_split, n_jobs):
    return path.new_empty(path.shape)


def _sig_setup_context(ctx, inputs, output):
    path, correction, degree, time_aug, lead_lag, end_time, scalar_term, method, ps_split, n_jobs = inputs
    saved_corr = None if correction is None else correction.detach().clone()
    ctx.save_for_backward(path, output, saved_corr)
    ctx.degree = degree
    ctx.time_aug = time_aug
    ctx.lead_lag = lead_lag
    ctx.end_time = end_time
    ctx.method = method
    ctx.ps_split = ps_split
    ctx.n_jobs = n_jobs


def _sig_backward(ctx, grad_output):
    _require_first_order("Signature computation")
    path, sig_val, saved_corr = ctx.saved_tensors
    corr = saved_corr if (saved_corr is not None and saved_corr.numel() != 0) else None
    grad = sig_backward_op(
        path, sig_val, grad_output, corr,
        ctx.degree, ctx.time_aug, ctx.lead_lag, ctx.end_time,
        ctx.method, ctx.ps_split, ctx.n_jobs,
    )
    return grad, None, None, None, None, None, None, None, None, None


sig_op.register_autograd(_sig_backward, setup_context=_sig_setup_context)


# =========================================================================
# 2. sig_combine
# =========================================================================

@torch.library.custom_op("pysiglib::sig_combine", mutates_args=())
def sig_combine_op(
    sig1: torch.Tensor,
    sig2: torch.Tensor,
    dimension: int,
    degree: int,
    time_aug: bool,
    lead_lag: bool,
    n_jobs: int,
) -> torch.Tensor:
    return _pysiglib.sig_combine(sig1, sig2, dimension, degree, time_aug, lead_lag, n_jobs)


@sig_combine_op.register_fake
def _(sig1, sig2, dimension, degree, time_aug, lead_lag, n_jobs):
    return sig1.new_empty(sig1.shape)


@torch.library.custom_op("pysiglib::sig_combine_backward", mutates_args=())
def sig_combine_backward_op(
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


def _sig_combine_backward(ctx, grad_output):
    _require_first_order("sig_combine")
    sig1, sig2 = ctx.saved_tensors
    d1, d2 = sig_combine_backward_op(
        grad_output, sig1, sig2, ctx.dimension, ctx.degree,
        ctx.time_aug, ctx.lead_lag, ctx.n_jobs,
    )
    return d1, d2, None, None, None, None, None


sig_combine_op.register_autograd(_sig_combine_backward, setup_context=_sig_combine_setup_context)


# =========================================================================
# 3. sig_coef
# =========================================================================

@torch.library.custom_op("pysiglib::sig_coef", mutates_args=())
def sig_coef_op(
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
    return _pysiglib.sig_coef_flat(
        path, list(flat_words), list(word_degrees),
        time_aug, lead_lag, end_time, prefixes, method, n_jobs,
    )


@sig_coef_op.register_fake
def _(path, flat_words, word_degrees, time_aug, lead_lag, end_time, prefixes, method, n_jobs):
    out_len = sum(max(d, 1) for d in word_degrees) if prefixes else len(word_degrees)
    return path.new_empty((*path.shape[:-2], out_len))


@torch.library.custom_op("pysiglib::sig_coef_backward", mutates_args=())
def sig_coef_backward_op(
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


@sig_coef_backward_op.register_fake
def _(path, flat_words, word_degrees, coefs, grad_output, time_aug, lead_lag, end_time, method, n_jobs):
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


def _sig_coef_backward(ctx, grad_output):
    _require_first_order("Signature coefficient computation")
    coefs, path = ctx.saved_tensors
    grad = sig_coef_backward_op(
        path, ctx.flat_words, ctx.word_degrees, coefs, grad_output,
        ctx.time_aug, ctx.lead_lag, ctx.end_time, ctx.method, ctx.n_jobs,
    )
    return grad, None, None, None, None, None, None, None, None


sig_coef_op.register_autograd(_sig_coef_backward, setup_context=_sig_coef_setup_context)


# =========================================================================
# 4. transform_path
# =========================================================================

@torch.library.custom_op("pysiglib::transform_path", mutates_args=())
def transform_path_op(
    path: torch.Tensor,
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    n_jobs: int,
) -> torch.Tensor:
    if not time_aug and not lead_lag:
        return path.clone()
    return _pysiglib.transform_path(path, time_aug, lead_lag, end_time, n_jobs)


@transform_path_op.register_fake
def _(path, time_aug, lead_lag, end_time, n_jobs):
    L = (2 * path.shape[-2] - 1) if (lead_lag and path.shape[-2] > 0) else path.shape[-2]
    D = aug_dim(path.shape[-1], time_aug, lead_lag)
    return path.new_empty((*path.shape[:-2], L, D))


@torch.library.custom_op("pysiglib::transform_path_backward", mutates_args=())
def transform_path_backward_op(
    grad_output: torch.Tensor,
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    n_jobs: int,
) -> torch.Tensor:
    if not time_aug and not lead_lag:
        return grad_output.clone()
    return _pysiglib.transform_path_backprop(grad_output, time_aug, lead_lag, end_time, n_jobs)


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


def _transform_path_backward(ctx, grad_output):
    _require_first_order("transform_path")
    grad = transform_path_backward_op(
        grad_output, ctx.time_aug, ctx.lead_lag, ctx.end_time, ctx.n_jobs,
    )
    return grad, None, None, None, None


transform_path_op.register_autograd(_transform_path_backward, setup_context=_transform_path_setup_context)


# =========================================================================
# 5. sig_join
# =========================================================================

@torch.library.custom_op("pysiglib::sig_join", mutates_args=())
def sig_join_op(
    sig_val: torch.Tensor,
    displacement: torch.Tensor,
    dimension: int,
    degree: int,
    prepend: bool,
    n_jobs: int,
) -> torch.Tensor:
    return _pysiglib.sig_join(sig_val, displacement, dimension, degree, prepend, n_jobs)


@sig_join_op.register_fake
def _(sig_val, displacement, dimension, degree, prepend, n_jobs):
    return sig_val.new_empty(sig_val.shape)


@torch.library.custom_op("pysiglib::sig_join_backward", mutates_args=())
def sig_join_backward_op(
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


def _sig_join_backward(ctx, grad_output):
    _require_first_order("sig_join")
    sig_val, displacement = ctx.saved_tensors
    d_sig, d_disp = sig_join_backward_op(
        grad_output, sig_val, displacement, ctx.dimension, ctx.degree, ctx.prepend, ctx.n_jobs,
    )
    return d_sig, d_disp, None, None, None, None


sig_join_op.register_autograd(_sig_join_backward, setup_context=_sig_join_setup_context)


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
    return _pysiglib.sig_to_log_sig(
        sig_val, dimension, degree, time_aug, lead_lag, method, n_jobs,
    )


@sig_to_log_sig_op.register_fake
def _(sig_val, dimension, degree, time_aug, lead_lag, method, n_jobs):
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
    return _pysiglib.log_sig_from_path(path, degree, n_jobs)


@log_sig_from_path_op.register_fake
def _(path, degree, n_jobs):
    out_len = log_sig_length(path.shape[-1], degree)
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
    return _pysiglib.log_sig_combine(ls1, ls2, dimension, degree, time_aug, lead_lag, n_jobs)


@log_sig_combine_op.register_fake
def _(ls1, ls2, dimension, degree, time_aug, lead_lag, n_jobs):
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
    return _pysiglib.logsig_to_sig(
        log_sig, dimension, degree, time_aug, lead_lag, method, scalar_term, n_jobs,
    )


@logsig_to_sig_op.register_fake
def _(log_sig, dimension, degree, time_aug, lead_lag, method, scalar_term, n_jobs):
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
    return _pysiglib.log_sig_join(log_sig, displacement, dimension, degree, n_jobs)


@log_sig_join_op.register_fake
def _(log_sig, displacement, dimension, degree, n_jobs):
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
    return _pysiglib.branched_sig(
        path, degree, time_aug, lead_lag, end_time, planar, scalar_term, correction, n_jobs,
    )


@branched_sig_op.register_fake
def _(path, correction, degree, time_aug, lead_lag, end_time, planar, scalar_term, n_jobs):
    dim = aug_dim(path.shape[-1], time_aug, lead_lag)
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
    num_trees: int,
    degree: int,
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    planar: bool,
    n_jobs: int,
) -> torch.Tensor:
    return _pysiglib.branched_sig_coef(
        path, list(tree_data), num_trees, degree,
        time_aug, lead_lag, end_time, planar, correction, n_jobs,
    )


@branched_sig_coef_op.register_fake
def _(path, correction, tree_data, num_trees, degree, time_aug, lead_lag, end_time, planar, n_jobs):
    return path.new_empty((*path.shape[:-2], num_trees))


@torch.library.custom_op("pysiglib::branched_sig_coef_backward", mutates_args=())
def branched_sig_coef_backward_op(
    path: torch.Tensor,
    coefs: torch.Tensor,
    grad_output: torch.Tensor,
    correction: Optional[torch.Tensor],
    tree_data: Sequence[int],
    num_trees: int,
    degree: int,
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    planar: bool,
    n_jobs: int,
) -> torch.Tensor:
    return _pysiglib.branched_sig_coef_backprop(
        path, list(tree_data), num_trees, degree, coefs, grad_output,
        time_aug, lead_lag, end_time, planar, correction, n_jobs,
    )


@branched_sig_coef_backward_op.register_fake
def _(path, coefs, grad_output, correction, tree_data, num_trees, degree, time_aug, lead_lag, end_time, planar, n_jobs):
    return path.new_empty(path.shape)


def _branched_sig_coef_setup_context(ctx, inputs, output):
    path, correction, tree_data, num_trees, degree, time_aug, lead_lag, end_time, planar, n_jobs = inputs
    saved_corr = None if correction is None else correction.detach().clone()
    ctx.save_for_backward(path, output, saved_corr)
    ctx.tree_data = list(tree_data)
    ctx.num_trees = num_trees
    ctx.degree = degree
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
        ctx.tree_data, ctx.num_trees, ctx.degree,
        ctx.time_aug, ctx.lead_lag, ctx.end_time, ctx.planar, ctx.n_jobs,
    )
    return grad, None, None, None, None, None, None, None, None, None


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
    return _pysiglib.branched_sig_combine(bsig1, bsig2, dimension, degree, planar, n_jobs)


@branched_sig_combine_op.register_fake
def _(bsig1, bsig2, dimension, degree, planar, n_jobs):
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
    return _pysiglib.branched_sig_to_log_sig(
        bsig, dimension, degree, time_aug, lead_lag, planar, method, n_jobs,
    )


@branched_sig_to_log_sig_op.register_fake
def _(bsig, dimension, degree, time_aug, lead_lag, planar, method, n_jobs):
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
    return _pysiglib.branched_log_sig_from_path(path, degree, n_jobs)


@branched_log_sig_from_path_op.register_fake
def _(path, degree, n_jobs):
    out_len = branched_log_sig_length(path.shape[-1], degree, planar=True)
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
    return _pysiglib.branched_log_sig_join(
        blogsig, displacement, dimension, degree, prepend, n_jobs,
    )


@branched_log_sig_join_op.register_fake
def _(blogsig, displacement, dimension, degree, prepend, n_jobs):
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


# =========================================================================
# 17. sig_kernel
# =========================================================================

@torch.library.custom_op("pysiglib::sig_kernel", mutates_args=())
def sig_kernel_op(
    path1: torch.Tensor,
    path2: torch.Tensor,
    do1: int,
    do2: int,
    method: str,
    order: int,
    kernel_kind: str,
    kernel_params: Sequence[float],
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    n_jobs: int,
    return_grid: bool,
    save_grid: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    sk = _decode_static_kernel(kernel_kind, kernel_params)
    dyadic_arg = (do1, do2) if method == "finite_difference" else None
    order_arg = order if method == "polynomial" else None
    if method == "polynomial":
        result, state = sig_kernel_forward(
            path1, path2, dyadic_order=dyadic_arg, method=method, order=order_arg,
            static_kernel=sk, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, n_jobs=n_jobs, return_grid=return_grid,
            _return_state=True,
        )
        return result, state
    if return_grid:
        result = sig_kernel_forward(
            path1, path2, dyadic_order=dyadic_arg, method=method, order=order_arg,
            static_kernel=sk, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, n_jobs=n_jobs, return_grid=True,
        )
        return result, path1.new_empty((0,))
    if save_grid:
        grid = sig_kernel_forward(
            path1, path2, dyadic_order=dyadic_arg, method=method, order=order_arg,
            static_kernel=sk, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, n_jobs=n_jobs, return_grid=True,
        )
        return grid[..., -1, -1].clone(), grid
    result = sig_kernel_forward(
        path1, path2, dyadic_order=dyadic_arg, method=method, order=order_arg,
        static_kernel=sk, time_aug=time_aug, lead_lag=lead_lag,
        end_time=end_time, n_jobs=n_jobs, return_grid=False,
    )
    return result, path1.new_empty((0,))


@sig_kernel_op.register_fake
def _(path1, path2, do1, do2, method, order, kernel_kind, kernel_params,
      time_aug, lead_lag, end_time, n_jobs, return_grid, save_grid):
    batch_shape = path1.shape[:-2]
    l1 = (2 * path1.shape[-2] - 1) if (lead_lag and path1.shape[-2] > 0) else path1.shape[-2]
    l2 = (2 * path2.shape[-2] - 1) if (lead_lag and path2.shape[-2] > 0) else path2.shape[-2]
    if method == "polynomial":
        res_shape = (*batch_shape, l1, l2) if return_grid else batch_shape
        bsz = math.prod(batch_shape) if batch_shape else 1
        st_shape = (bsz, max(l1 - 1, 0), max(l2 - 1, 0), 2, order + 1)
    else:
        gl1 = dyadic_grid_length(l1, do1)
        gl2 = dyadic_grid_length(l2, do2)
        res_shape = (*batch_shape, gl1, gl2) if return_grid else batch_shape
        st_shape = (*batch_shape, gl1, gl2) if (not return_grid and save_grid) else (0,)
    return path1.new_empty(res_shape), path1.new_empty(st_shape)


@torch.library.custom_op("pysiglib::sig_kernel_backward", mutates_args=())
def sig_kernel_backward_op(
    grad_output: torch.Tensor,
    path1: torch.Tensor,
    path2: torch.Tensor,
    solver_state: torch.Tensor,
    do1: int,
    do2: int,
    method: str,
    order: int,
    kernel_kind: str,
    kernel_params: Sequence[float],
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    n_jobs: int,
    return_grid: bool,
    has_saved_grid: bool,
    left_deriv: bool,
    right_deriv: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    sk = _decode_static_kernel(kernel_kind, kernel_params)
    dyadic_arg = (do1, do2) if method == "finite_difference" else None
    order_arg = order if method == "polynomial" else None
    batch_shape = path1.shape[:-2]
    if len(batch_shape) > 1:
        flat_path1 = path1.reshape(-1, path1.shape[-2], path1.shape[-1])
        flat_path2 = path2.reshape(-1, path2.shape[-2], path2.shape[-1])
        if method == "polynomial":
            flat_k_grid = None
            flat_state = solver_state.reshape(-1, *solver_state.shape[-4:])
        else:
            flat_k_grid = solver_state.reshape(-1, solver_state.shape[-2], solver_state.shape[-1]) if has_saved_grid else None
            flat_state = None
        flat_grad = grad_output.reshape(-1, grad_output.shape[-2], grad_output.shape[-1]) if return_grid else grad_output.reshape(-1)
    else:
        flat_path1, flat_path2, flat_grad = path1, path2, grad_output
        flat_k_grid = solver_state if (method != "polynomial" and has_saved_grid) else None
        flat_state = solver_state if method == "polynomial" else None

    d0, d1 = sig_kernel_backprop(
        flat_grad, flat_path1, flat_path2, dyadic_order=dyadic_arg,
        method=method, order=order_arg, static_kernel=sk,
        time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
        left_deriv=left_deriv, right_deriv=right_deriv, k_grid=flat_k_grid,
        n_jobs=n_jobs, return_grid=return_grid, _state=flat_state,
    )
    out0 = d0.reshape(path1.shape) if d0 is not None else path1.new_empty((0,))
    out1 = d1.reshape(path2.shape) if d1 is not None else path2.new_empty((0,))
    return out0, out1


@sig_kernel_backward_op.register_fake
def _(grad_output, path1, path2, solver_state, do1, do2, method, order,
      kernel_kind, kernel_params, time_aug, lead_lag, end_time, n_jobs,
      return_grid, has_saved_grid, left_deriv, right_deriv):
    out0 = path1.new_empty(path1.shape) if left_deriv else path1.new_empty((0,))
    out1 = path2.new_empty(path2.shape) if right_deriv else path2.new_empty((0,))
    return out0, out1


def _sig_kernel_setup_context(ctx, inputs, output):
    (path1, path2, do1, do2, method, order, kernel_kind, kernel_params,
     time_aug, lead_lag, end_time, n_jobs, return_grid, save_grid) = inputs
    result, state = output
    if method == "finite_difference" and return_grid:
        saved_state = result
        has_saved_grid = True
    elif method == "finite_difference" and save_grid:
        saved_state = state
        has_saved_grid = True
    else:
        saved_state = state
        has_saved_grid = False
    ctx.save_for_backward(saved_state, path1, path2)
    ctx.do1 = do1
    ctx.do2 = do2
    ctx.method = method
    ctx.order = order
    ctx.kernel_kind = kernel_kind
    ctx.kernel_params = list(kernel_params)
    ctx.time_aug = time_aug
    ctx.lead_lag = lead_lag
    ctx.end_time = end_time
    ctx.n_jobs = n_jobs
    ctx.return_grid = return_grid
    ctx.has_saved_grid = has_saved_grid


def _sig_kernel_backward(ctx, grad_output, _grad_state):
    _require_first_order("sig_kernel")
    left_deriv = ctx.needs_input_grad[0]
    right_deriv = ctx.needs_input_grad[1]
    if not (left_deriv or right_deriv):
        return (None,) * 14
    solver_state, path1, path2 = ctx.saved_tensors
    d0, d1 = sig_kernel_backward_op(
        grad_output, path1, path2, solver_state,
        ctx.do1, ctx.do2, ctx.method, ctx.order,
        ctx.kernel_kind, ctx.kernel_params,
        ctx.time_aug, ctx.lead_lag, ctx.end_time, ctx.n_jobs,
        ctx.return_grid, ctx.has_saved_grid, left_deriv, right_deriv,
    )
    return (d0 if left_deriv else None), (d1 if right_deriv else None), *(None,) * 12


sig_kernel_op.register_autograd(_sig_kernel_backward, setup_context=_sig_kernel_setup_context)


# =========================================================================
# 18. sig_kernel_gram
# =========================================================================

@torch.library.custom_op("pysiglib::sig_kernel_gram", mutates_args=())
def sig_kernel_gram_op(
    path1: torch.Tensor,
    path2: torch.Tensor,
    symmetric: bool,
    do1: int,
    do2: int,
    method: str,
    order: int,
    kernel_kind: str,
    kernel_params: Sequence[float],
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    n_jobs: int,
    max_batch: int,
    return_grid: bool,
) -> torch.Tensor:
    sk = _decode_static_kernel(kernel_kind, kernel_params)
    dyadic_arg = (do1, do2) if method == "finite_difference" else None
    order_arg = order if method == "polynomial" else None
    p2 = path1 if (symmetric and path1 is path2) else path2
    return sig_kernel_gram_forward(
        path1, p2, dyadic_order=dyadic_arg, method=method, order=order_arg,
        static_kernel=sk, time_aug=time_aug, lead_lag=lead_lag,
        end_time=end_time, n_jobs=n_jobs, max_batch=max_batch,
        return_grid=return_grid,
    )


@sig_kernel_gram_op.register_fake
def _(path1, path2, symmetric, do1, do2, method, order, kernel_kind, kernel_params,
      time_aug, lead_lag, end_time, n_jobs, max_batch, return_grid):
    out_shape = tuple(path1.shape[:-2]) + tuple(path2.shape[:-2])
    if return_grid:
        l1 = (2 * path1.shape[-2] - 1) if (lead_lag and path1.shape[-2] > 0) else path1.shape[-2]
        l2 = (2 * path2.shape[-2] - 1) if (lead_lag and path2.shape[-2] > 0) else path2.shape[-2]
        gl1 = dyadic_grid_length(l1, do1) if method == "finite_difference" else l1
        gl2 = dyadic_grid_length(l2, do2) if method == "finite_difference" else l2
        out_shape = out_shape + (gl1, gl2)
    return path1.new_empty(out_shape)


@torch.library.custom_op("pysiglib::sig_kernel_gram_backward", mutates_args=())
def sig_kernel_gram_backward_op(
    grad_output: torch.Tensor,
    path1: torch.Tensor,
    path2: torch.Tensor,
    solver_grid: Optional[torch.Tensor],
    symmetric: bool,
    do1: int,
    do2: int,
    method: str,
    order: int,
    kernel_kind: str,
    kernel_params: Sequence[float],
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    n_jobs: int,
    max_batch: int,
    return_grid: bool,
    left_deriv: bool,
    right_deriv: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    sk = _decode_static_kernel(kernel_kind, kernel_params)
    dyadic_arg = (do1, do2) if method == "finite_difference" else None
    order_arg = order if method == "polynomial" else None
    p2 = path1 if (symmetric and path1 is path2) else path2
    d0, d1 = sig_kernel_gram_backprop(
        grad_output, path1, p2, dyadic_order=dyadic_arg,
        method=method, order=order_arg, static_kernel=sk,
        time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
        left_deriv=left_deriv, right_deriv=right_deriv,
        k_grid=solver_grid, n_jobs=n_jobs, return_grid=return_grid,
        max_batch=max_batch,
    )
    out0 = d0 if d0 is not None else path1.new_empty((0,))
    out1 = d1 if d1 is not None else path2.new_empty((0,))
    return out0, out1


@sig_kernel_gram_backward_op.register_fake
def _(grad_output, path1, path2, solver_grid, symmetric, do1, do2, method, order,
      kernel_kind, kernel_params, time_aug, lead_lag, end_time, n_jobs,
      max_batch, return_grid, left_deriv, right_deriv):
    out0 = path1.new_empty(path1.shape) if left_deriv else path1.new_empty((0,))
    out1 = path2.new_empty(path2.shape) if right_deriv else path2.new_empty((0,))
    return out0, out1


def _sig_kernel_gram_setup_context(ctx, inputs, output):
    (path1, path2, symmetric, do1, do2, method, order, kernel_kind, kernel_params,
     time_aug, lead_lag, end_time, n_jobs, max_batch, return_grid) = inputs
    solver_grid = output if (return_grid and method == "finite_difference") else None
    ctx.save_for_backward(solver_grid, path1, path2)
    ctx.symmetric = symmetric
    ctx.do1 = do1
    ctx.do2 = do2
    ctx.method = method
    ctx.order = order
    ctx.kernel_kind = kernel_kind
    ctx.kernel_params = list(kernel_params)
    ctx.time_aug = time_aug
    ctx.lead_lag = lead_lag
    ctx.end_time = end_time
    ctx.n_jobs = n_jobs
    ctx.max_batch = max_batch
    ctx.return_grid = return_grid


def _sig_kernel_gram_backward(ctx, grad_output):
    _require_first_order("sig_kernel_gram")
    left_deriv = ctx.needs_input_grad[0]
    right_deriv = ctx.needs_input_grad[1]
    if not (left_deriv or right_deriv):
        return (None,) * 15
    solver_grid, path1, path2 = ctx.saved_tensors
    d0, d1 = sig_kernel_gram_backward_op(
        grad_output, path1, path2, solver_grid, ctx.symmetric,
        ctx.do1, ctx.do2, ctx.method, ctx.order,
        ctx.kernel_kind, ctx.kernel_params,
        ctx.time_aug, ctx.lead_lag, ctx.end_time, ctx.n_jobs,
        ctx.max_batch, ctx.return_grid, left_deriv, right_deriv,
    )
    return (d0 if left_deriv else None), (d1 if right_deriv else None), *(None,) * 13


sig_kernel_gram_op.register_autograd(
    _sig_kernel_gram_backward, setup_context=_sig_kernel_gram_setup_context,
)


# =========================================================================
# 19. branched_sig_kernel
# =========================================================================

@torch.library.custom_op("pysiglib::branched_sig_kernel", mutates_args=())
def branched_sig_kernel_op(
    path1: torch.Tensor,
    path2: torch.Tensor,
    correction1: Optional[torch.Tensor],
    correction2: Optional[torch.Tensor],
    depth: int,
    do1: int,
    do2: int,
    method: str,
    order: int,
    kernel_kind: str,
    kernel_params: Sequence[float],
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    n_jobs: int,
    return_grid: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sk = _decode_static_kernel(kernel_kind, kernel_params)
    depth_arg = None if depth < 0 else depth
    dyadic_arg = (do1, do2) if method == "finite_difference" else None
    order_arg = order if method == "polynomial" else None
    fits = []
    if method == "polynomial":
        result, state = branched_sig_kernel_forward(
            path1, path2, depth_arg, dyadic_arg, method=method, order=order_arg,
            static_kernel=sk, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, correction1=correction1, correction2=correction2,
            n_jobs=n_jobs, return_grid=return_grid,
            _return_state=True, _save_fits=fits,
        )
        state_t = state if state is not None else path1.new_empty((0,))
        fit1 = fits[0] if len(fits) == 2 else path1.new_empty((0,))
        if len(fits) == 2:
            fit2 = fits[1].clone() if fits[1] is fits[0] else fits[1]
        else:
            fit2 = path1.new_empty((0,))
        return result, state_t, fit1, fit2
    result = branched_sig_kernel_forward(
        path1, path2, depth_arg, dyadic_arg, method=method, order=order_arg,
        static_kernel=sk, time_aug=time_aug, lead_lag=lead_lag,
        end_time=end_time, correction1=correction1, correction2=correction2,
        n_jobs=n_jobs, return_grid=return_grid,
        _return_state=False,
    )
    return result, path1.new_empty((0,)), path1.new_empty((0,)), path1.new_empty((0,))


@branched_sig_kernel_op.register_fake
def _(path1, path2, correction1, correction2, depth, do1, do2, method, order,
      kernel_kind, kernel_params, time_aug, lead_lag, end_time, n_jobs, return_grid):
    batch_shape = path1.shape[:-2]
    l1 = (2 * path1.shape[-2] - 1) if (lead_lag and path1.shape[-2] > 0) else path1.shape[-2]
    l2 = (2 * path2.shape[-2] - 1) if (lead_lag and path2.shape[-2] > 0) else path2.shape[-2]
    has_corr = (
        (correction1 is not None and correction1.numel() > 0)
        or (correction2 is not None and correction2.numel() > 0)
    )
    if method == "polynomial":
        res_shape = (*batch_shape, l1, l2) if return_grid else batch_shape
        bsz = math.prod(batch_shape) if batch_shape else 1
        st_shape = (bsz, l1, l2) if not has_corr else (0,)
        fit_dtype = torch.float64 if (has_corr and bsz > 0) else path1.dtype
        fit_shape = (bsz, 2) if bsz > 0 else (0,)
        return (
            path1.new_empty(res_shape),
            path1.new_empty(st_shape),
            path1.new_empty(fit_shape, dtype=fit_dtype),
            path1.new_empty(fit_shape, dtype=fit_dtype),
        )
    gl1 = dyadic_grid_length(l1, do1)
    gl2 = dyadic_grid_length(l2, do2)
    res_shape = (*batch_shape, gl1, gl2) if return_grid else batch_shape
    return (
        path1.new_empty(res_shape),
        path1.new_empty((0,)),
        path1.new_empty((0,)),
        path1.new_empty((0,)),
    )


@torch.library.custom_op("pysiglib::branched_sig_kernel_backward", mutates_args=())
def branched_sig_kernel_backward_op(
    grad_output: torch.Tensor,
    path1: torch.Tensor,
    path2: torch.Tensor,
    correction1: Optional[torch.Tensor],
    correction2: Optional[torch.Tensor],
    solver_state: torch.Tensor,
    fit1: torch.Tensor,
    fit2: torch.Tensor,
    depth: int,
    do1: int,
    do2: int,
    method: str,
    order: int,
    kernel_kind: str,
    kernel_params: Sequence[float],
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    n_jobs: int,
    return_grid: bool,
    left_deriv: bool,
    right_deriv: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    sk = _decode_static_kernel(kernel_kind, kernel_params)
    depth_arg = None if depth < 0 else depth
    dyadic_arg = (do1, do2) if method == "finite_difference" else None
    order_arg = order if method == "polynomial" else None
    fits_arg = [fit1, fit2] if (method == "polynomial" and fit1.numel() > 0 and fit2.numel() > 0) else None
    state_arg = solver_state if (method == "polynomial" and solver_state.numel() > 0) else None
    d0, d1 = branched_sig_kernel_backprop(
        grad_output, path1, path2, depth_arg, dyadic_arg, method=method, order=order_arg,
        static_kernel=sk, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
        correction1=correction1, correction2=correction2,
        left_deriv=left_deriv, right_deriv=right_deriv,
        _fits=fits_arg, _state=state_arg,
        k_stack=None, n_jobs=n_jobs, return_grid=return_grid,
    )
    out0 = d0 if d0 is not None else path1.new_empty((0,))
    out1 = d1 if d1 is not None else path2.new_empty((0,))
    return out0, out1


@branched_sig_kernel_backward_op.register_fake
def _(grad_output, path1, path2, correction1, correction2, solver_state, fit1, fit2,
      depth, do1, do2, method, order, kernel_kind, kernel_params,
      time_aug, lead_lag, end_time, n_jobs, return_grid, left_deriv, right_deriv):
    out0 = path1.new_empty(path1.shape) if left_deriv else path1.new_empty((0,))
    out1 = path2.new_empty(path2.shape) if right_deriv else path2.new_empty((0,))
    return out0, out1


def _branched_sig_kernel_setup_context(ctx, inputs, output):
    (path1, path2, correction1, correction2, depth, do1, do2, method, order,
     kernel_kind, kernel_params, time_aug, lead_lag, end_time, n_jobs, return_grid) = inputs
    _, solver_state, fit1, fit2 = output
    saved_c1 = None if correction1 is None else correction1.detach().clone()
    saved_c2 = None if correction2 is None else correction2.detach().clone()
    ctx.save_for_backward(path1, path2, saved_c1, saved_c2, solver_state, fit1, fit2)
    ctx.depth = depth
    ctx.do1 = do1
    ctx.do2 = do2
    ctx.method = method
    ctx.order = order
    ctx.kernel_kind = kernel_kind
    ctx.kernel_params = list(kernel_params)
    ctx.time_aug = time_aug
    ctx.lead_lag = lead_lag
    ctx.end_time = end_time
    ctx.n_jobs = n_jobs
    ctx.return_grid = return_grid


def _branched_sig_kernel_backward(ctx, grad_output, _grad_state, _grad_fit1, _grad_fit2):
    _require_first_order("branched_sig_kernel")
    left_deriv = ctx.needs_input_grad[0]
    right_deriv = ctx.needs_input_grad[1]
    if not (left_deriv or right_deriv):
        return (None,) * 16
    path1, path2, saved_c1, saved_c2, solver_state, fit1, fit2 = ctx.saved_tensors
    d0, d1 = branched_sig_kernel_backward_op(
        grad_output, path1, path2, saved_c1, saved_c2, solver_state, fit1, fit2,
        ctx.depth, ctx.do1, ctx.do2, ctx.method, ctx.order,
        ctx.kernel_kind, ctx.kernel_params,
        ctx.time_aug, ctx.lead_lag, ctx.end_time, ctx.n_jobs,
        ctx.return_grid, left_deriv, right_deriv,
    )
    return (d0 if left_deriv else None), (d1 if right_deriv else None), *(None,) * 14


branched_sig_kernel_op.register_autograd(
    _branched_sig_kernel_backward, setup_context=_branched_sig_kernel_setup_context,
)


# =========================================================================
# 20. branched_sig_kernel_gram
# =========================================================================

@torch.library.custom_op("pysiglib::branched_sig_kernel_gram", mutates_args=())
def branched_sig_kernel_gram_op(
    path1: torch.Tensor,
    path2: torch.Tensor,
    correction1: Optional[torch.Tensor],
    correction2: Optional[torch.Tensor],
    symmetric: bool,
    depth: int,
    do1: int,
    do2: int,
    method: str,
    order: int,
    kernel_kind: str,
    kernel_params: Sequence[float],
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    n_jobs: int,
    max_batch: int,
    return_grid: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sk = _decode_static_kernel(kernel_kind, kernel_params)
    depth_arg = None if depth < 0 else depth
    dyadic_arg = (do1, do2) if method == "finite_difference" else None
    order_arg = order if method == "polynomial" else None
    p2 = path1 if symmetric else path2
    c2 = correction1 if symmetric else correction2
    fits = []
    result = branched_sig_kernel_gram_forward(
        path1, p2, depth_arg, dyadic_arg, method=method, order=order_arg,
        static_kernel=sk, time_aug=time_aug, lead_lag=lead_lag,
        end_time=end_time, correction1=correction1, correction2=c2,
        n_jobs=n_jobs, max_batch=max_batch, return_grid=return_grid,
        _save_fits=fits,
    )
    fit1 = fits[0] if len(fits) == 2 else path1.new_empty((0,))
    if len(fits) == 2:
        fit2 = fits[1].clone() if fits[1] is fits[0] else fits[1]
    else:
        fit2 = path1.new_empty((0,))
    return result, fit1, fit2


@branched_sig_kernel_gram_op.register_fake
def _(path1, path2, correction1, correction2, symmetric, depth, do1, do2, method, order,
      kernel_kind, kernel_params, time_aug, lead_lag, end_time, n_jobs, max_batch, return_grid):
    b1 = tuple(path1.shape[:-2])
    b2 = tuple(path2.shape[:-2])
    out_shape = b1 + b2
    if return_grid:
        l1 = (2 * path1.shape[-2] - 1) if (lead_lag and path1.shape[-2] > 0) else path1.shape[-2]
        l2 = (2 * path2.shape[-2] - 1) if (lead_lag and path2.shape[-2] > 0) else path2.shape[-2]
        gl1 = dyadic_grid_length(l1, do1) if method == "finite_difference" else l1
        gl2 = dyadic_grid_length(l2, do2) if method == "finite_difference" else l2
        out_shape = out_shape + (gl1, gl2)
    bsz1 = math.prod(b1) if b1 else 1
    bsz2 = math.prod(b2) if b2 else 1
    if method == "polynomial" and bsz1 > 0 and bsz2 > 0:
        has_corr = (
            (correction1 is not None and correction1.numel() > 0)
            or (correction2 is not None and correction2.numel() > 0)
        )
        fit_dtype = torch.float64 if has_corr else path1.dtype
        return (
            path1.new_empty(out_shape),
            path1.new_empty((bsz1, 2), dtype=fit_dtype),
            path1.new_empty((bsz2, 2), dtype=fit_dtype),
        )
    return path1.new_empty(out_shape), path1.new_empty((0,)), path1.new_empty((0,))


@torch.library.custom_op("pysiglib::branched_sig_kernel_gram_backward", mutates_args=())
def branched_sig_kernel_gram_backward_op(
    grad_output: torch.Tensor,
    path1: torch.Tensor,
    path2: torch.Tensor,
    correction1: Optional[torch.Tensor],
    correction2: Optional[torch.Tensor],
    fit1: torch.Tensor,
    fit2: torch.Tensor,
    symmetric: bool,
    depth: int,
    do1: int,
    do2: int,
    method: str,
    order: int,
    kernel_kind: str,
    kernel_params: Sequence[float],
    time_aug: bool,
    lead_lag: bool,
    end_time: float,
    n_jobs: int,
    max_batch: int,
    return_grid: bool,
    left_deriv: bool,
    right_deriv: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    sk = _decode_static_kernel(kernel_kind, kernel_params)
    depth_arg = None if depth < 0 else depth
    dyadic_arg = (do1, do2) if method == "finite_difference" else None
    order_arg = order if method == "polynomial" else None
    p2 = path1 if symmetric else path2
    c2 = correction1 if symmetric else correction2
    fits_arg = [fit1, fit2] if (method == "polynomial" and fit1.numel() > 0 and fit2.numel() > 0) else None
    d0, d1 = branched_sig_kernel_gram_backprop(
        grad_output, path1, p2, depth_arg, dyadic_arg, method=method, order=order_arg,
        static_kernel=sk, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
        correction1=correction1, correction2=c2,
        left_deriv=left_deriv, right_deriv=right_deriv,
        k_stack=None, n_jobs=n_jobs, return_grid=return_grid,
        max_batch=max_batch, _fits=fits_arg,
    )
    out0 = d0 if d0 is not None else path1.new_empty((0,))
    out1 = d1 if d1 is not None else path2.new_empty((0,))
    return out0, out1


@branched_sig_kernel_gram_backward_op.register_fake
def _(grad_output, path1, path2, correction1, correction2, fit1, fit2, symmetric,
      depth, do1, do2, method, order, kernel_kind, kernel_params,
      time_aug, lead_lag, end_time, n_jobs, max_batch, return_grid,
      left_deriv, right_deriv):
    out0 = path1.new_empty(path1.shape) if left_deriv else path1.new_empty((0,))
    out1 = path2.new_empty(path2.shape) if right_deriv else path2.new_empty((0,))
    return out0, out1


def _branched_sig_kernel_gram_setup_context(ctx, inputs, output):
    (path1, path2, correction1, correction2, symmetric, depth, do1, do2, method, order,
     kernel_kind, kernel_params, time_aug, lead_lag, end_time, n_jobs, max_batch, return_grid) = inputs
    _, fit1, fit2 = output
    saved_c1 = None if correction1 is None else correction1.detach().clone()
    saved_c2 = None if correction2 is None else correction2.detach().clone()
    ctx.save_for_backward(path1, path2, saved_c1, saved_c2, fit1, fit2)
    ctx.symmetric = symmetric
    ctx.depth = depth
    ctx.do1 = do1
    ctx.do2 = do2
    ctx.method = method
    ctx.order = order
    ctx.kernel_kind = kernel_kind
    ctx.kernel_params = list(kernel_params)
    ctx.time_aug = time_aug
    ctx.lead_lag = lead_lag
    ctx.end_time = end_time
    ctx.n_jobs = n_jobs
    ctx.max_batch = max_batch
    ctx.return_grid = return_grid


def _branched_sig_kernel_gram_backward(ctx, grad_output, _grad_fit1, _grad_fit2):
    _require_first_order("branched_sig_kernel_gram")
    left_deriv = ctx.needs_input_grad[0]
    right_deriv = ctx.needs_input_grad[1]
    if not (left_deriv or right_deriv):
        return (None,) * 18
    path1, path2, saved_c1, saved_c2, fit1, fit2 = ctx.saved_tensors
    d0, d1 = branched_sig_kernel_gram_backward_op(
        grad_output, path1, path2, saved_c1, saved_c2, fit1, fit2, ctx.symmetric,
        ctx.depth, ctx.do1, ctx.do2, ctx.method, ctx.order,
        ctx.kernel_kind, ctx.kernel_params,
        ctx.time_aug, ctx.lead_lag, ctx.end_time, ctx.n_jobs,
        ctx.max_batch, ctx.return_grid, left_deriv, right_deriv,
    )
    return (d0 if left_deriv else None), (d1 if right_deriv else None), *(None,) * 16


branched_sig_kernel_gram_op.register_autograd(
    _branched_sig_kernel_gram_backward, setup_context=_branched_sig_kernel_gram_setup_context,
)
