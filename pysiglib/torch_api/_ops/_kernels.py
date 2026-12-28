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

from ..._core.param_checks import dyadic_grid_length
from ...kernels.static_kernels import (
    LinearKernel,
    ScaledLinearKernel,
    RBFKernel,
    PolynomialKernel,
    Matern12Kernel,
    Matern32Kernel,
    Matern52Kernel,
    RationalQuadraticKernel,
)
from ...kernels.sig_kernel import (
    sig_kernel as sig_kernel_forward,
    sig_kernel_gram as sig_kernel_gram_forward,
)
from ...kernels.sig_kernel_backprop import (
    sig_kernel_backprop,
    sig_kernel_gram_backprop,
)
from ...kernels.branched_sig_kernel import (
    branched_sig_kernel as branched_sig_kernel_forward,
    branched_sig_kernel_gram as branched_sig_kernel_gram_forward,
)
from ...kernels.branched_sig_kernel_backprop import (
    branched_sig_kernel_backprop,
    branched_sig_kernel_gram_backprop,
)
from .._common import _reject_forward_ad, _require_first_order, _snapshot_correction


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


def _grid_shape(path1, path2, lead_lag, method, do1, do2):
    l1, l2 = path1.shape[-2], path2.shape[-2]
    if lead_lag:
        l1 = 2 * l1 - 1 if l1 > 0 else 0
        l2 = 2 * l2 - 1 if l2 > 0 else 0
    if method == "finite_difference":
        return dyadic_grid_length(l1, do1), dyadic_grid_length(l2, do2)
    return l1, l2


def _sig_kernel_with_state(path1, path2, *, method, return_grid, save_grid, **options):
    if method == "polynomial":
        return sig_kernel_forward(path1, path2, method=method, return_grid=return_grid,
                                  _return_state=True, **options)
    result = sig_kernel_forward(path1, path2, method=method, return_grid=return_grid or save_grid, **options)
    if save_grid and not return_grid:
        return result[..., -1, -1], result
    return result, None


def _saved_solver_state(result, state, method, return_grid):
    return result if method == "finite_difference" and return_grid else state


def _sig_kernel_grads(grad_output, path1, path2, state, *, method, **options):
    if "max_batch" in options:
        return sig_kernel_gram_backprop(grad_output, path1, path2, method=method, k_grid=state, **options)
    return sig_kernel_backprop(
        grad_output, path1, path2, method=method, k_grid=state if method == "finite_difference" else None,
        _state=state if method == "polynomial" else None, **options)


def _branched_kernel_with_state(path1, path2, *, method, **options):
    fits = []
    if "max_batch" in options:
        result = branched_sig_kernel_gram_forward(path1, path2, method=method, _save_fits=fits, **options)
        return result, None, fits
    result = branched_sig_kernel_forward(path1, path2, method=method, _save_fits=fits,
                                         _return_state=method == "polynomial", **options)
    if method == "polynomial":
        result, state = result
        return result, state, fits
    return result, None, fits


def _branched_kernel_grads(grad_output, path1, path2, state, fits, *, method, **options):
    if method != "polynomial" or not fits or not all(fit.numel() for fit in fits):
        fits = None
    if "max_batch" in options:
        return branched_sig_kernel_gram_backprop(
            grad_output, path1, path2, method=method, _fits=fits, **options)
    if method != "polynomial" or (state is not None and not state.numel()):
        state = None
    return branched_sig_kernel_backprop(
        grad_output, path1, path2, method=method, _fits=fits, _state=state, **options)


def _fit_outputs(path, fits):
    if not fits:
        return path.new_empty(0), path.new_empty(0)
    fit1, fit2 = fits
    # Custom op outputs must not alias each other for symmetric kernels.
    return fit1, fit2.clone() if fit2 is fit1 else fit2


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
    _reject_forward_ad("sig_kernel")
    sk = _decode_static_kernel(kernel_kind, kernel_params)
    dyadic_arg = (do1, do2) if method == "finite_difference" else None
    order_arg = order if method == "polynomial" else None
    result, state = _sig_kernel_with_state(
        path1, path2, dyadic_order=dyadic_arg, method=method, order=order_arg,
        static_kernel=sk, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
        n_jobs=n_jobs, return_grid=return_grid, save_grid=save_grid)
    if state is None:
        return result, path1.new_empty(0)
    # The terminal value is a view of the saved finite-difference grid.
    return result.clone() if method == "finite_difference" else result, state


@sig_kernel_op.register_fake
def _(path1, path2, do1, do2, method, order, kernel_kind, kernel_params,
      time_aug, lead_lag, end_time, n_jobs, return_grid, save_grid):
    _reject_forward_ad("sig_kernel")
    batch_shape = path1.shape[:-2]
    l1, l2 = _grid_shape(path1, path2, lead_lag, method, do1, do2)
    res_shape = (*batch_shape, l1, l2) if return_grid else batch_shape
    if method == "polynomial":
        st_shape = (math.prod(batch_shape), max(l1 - 1, 0), max(l2 - 1, 0), 2, order + 1)
    else:
        st_shape = (*batch_shape, l1, l2) if (not return_grid and save_grid) else (0,)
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
    state = solver_state if method == "polynomial" or has_saved_grid else None
    d0, d1 = _sig_kernel_grads(
        grad_output, path1, path2, state, dyadic_order=dyadic_arg, method=method, order=order_arg,
        static_kernel=sk, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
        left_deriv=left_deriv, right_deriv=right_deriv, n_jobs=n_jobs, return_grid=return_grid)
    out0 = d0 if d0 is not None else path1.new_empty((0,))
    out1 = d1 if d1 is not None else path2.new_empty((0,))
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
    ctx.mark_non_differentiable(state)
    ctx.set_materialize_grads(False)
    saved_state = _saved_solver_state(result, state, method, return_grid)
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
    ctx.has_saved_grid = method == "finite_difference" and (return_grid or save_grid)


def _sig_kernel_backward(ctx, grad_output, _grad_state):
    _require_first_order("sig_kernel")
    left_deriv = ctx.needs_input_grad[0]
    right_deriv = ctx.needs_input_grad[1]
    if grad_output is None or not (left_deriv or right_deriv):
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
    _reject_forward_ad("sig_kernel_gram")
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
    _reject_forward_ad("sig_kernel_gram")
    out_shape = tuple(path1.shape[:-2]) + tuple(path2.shape[:-2])
    if return_grid:
        out_shape += _grid_shape(path1, path2, lead_lag, method, do1, do2)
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
    d0, d1 = _sig_kernel_grads(
        grad_output, path1, p2, solver_grid, dyadic_order=dyadic_arg, method=method, order=order_arg,
        static_kernel=sk, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
        left_deriv=left_deriv, right_deriv=right_deriv, n_jobs=n_jobs,
        return_grid=return_grid, max_batch=max_batch)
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
    solver_grid = _saved_solver_state(output, None, method, return_grid)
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
    _reject_forward_ad("branched_sig_kernel")
    sk = _decode_static_kernel(kernel_kind, kernel_params)
    depth_arg = None if depth < 0 else depth
    dyadic_arg = (do1, do2) if method == "finite_difference" else None
    order_arg = order if method == "polynomial" else None
    result, state, fits = _branched_kernel_with_state(
        path1, path2, depth=depth_arg, dyadic_order=dyadic_arg, method=method, order=order_arg,
        static_kernel=sk, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
        correction1=correction1, correction2=correction2, n_jobs=n_jobs, return_grid=return_grid)
    return result, state if state is not None else path1.new_empty(0), *_fit_outputs(path1, fits)


@branched_sig_kernel_op.register_fake
def _(path1, path2, correction1, correction2, depth, do1, do2, method, order,
      kernel_kind, kernel_params, time_aug, lead_lag, end_time, n_jobs, return_grid):
    _reject_forward_ad("branched_sig_kernel")
    batch_shape = path1.shape[:-2]
    l1, l2 = _grid_shape(path1, path2, lead_lag, method, do1, do2)
    res_shape = (*batch_shape, l1, l2) if return_grid else batch_shape
    has_corr = (
        (correction1 is not None and correction1.numel() > 0)
        or (correction2 is not None and correction2.numel() > 0)
    )
    if method == "polynomial":
        bsz = math.prod(batch_shape)
        st_shape = (bsz, l1, l2) if not has_corr else (0,)
        fit_dtype = torch.float64 if (has_corr and bsz > 0) else path1.dtype
        fit_shape = (bsz, 2) if bsz > 0 else (0,)
        return (
            path1.new_empty(res_shape),
            path1.new_empty(st_shape),
            path1.new_empty(fit_shape, dtype=fit_dtype),
            path1.new_empty(fit_shape, dtype=fit_dtype),
        )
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
    d0, d1 = _branched_kernel_grads(
        grad_output, path1, path2, solver_state, [fit1, fit2],
        depth=depth_arg, dyadic_order=dyadic_arg, method=method, order=order_arg,
        static_kernel=sk, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
        correction1=correction1, correction2=correction2, left_deriv=left_deriv,
        right_deriv=right_deriv, n_jobs=n_jobs, return_grid=return_grid)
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
    ctx.mark_non_differentiable(solver_state, fit1, fit2)
    ctx.set_materialize_grads(False)
    saved_c1 = _snapshot_correction(correction1)
    saved_c2 = _snapshot_correction(correction2)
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
    if grad_output is None or not (left_deriv or right_deriv):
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
    _reject_forward_ad("branched_sig_kernel_gram")
    sk = _decode_static_kernel(kernel_kind, kernel_params)
    depth_arg = None if depth < 0 else depth
    dyadic_arg = (do1, do2) if method == "finite_difference" else None
    order_arg = order if method == "polynomial" else None
    p2 = path1 if symmetric else path2
    c2 = correction1 if symmetric else correction2
    result, _, fits = _branched_kernel_with_state(
        path1, p2, depth=depth_arg, dyadic_order=dyadic_arg, method=method, order=order_arg,
        static_kernel=sk, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
        correction1=correction1, correction2=c2, n_jobs=n_jobs, max_batch=max_batch, return_grid=return_grid)
    return result, *_fit_outputs(path1, fits)


@branched_sig_kernel_gram_op.register_fake
def _(path1, path2, correction1, correction2, symmetric, depth, do1, do2, method, order,
      kernel_kind, kernel_params, time_aug, lead_lag, end_time, n_jobs, max_batch, return_grid):
    _reject_forward_ad("branched_sig_kernel_gram")
    b1 = tuple(path1.shape[:-2])
    b2 = tuple(path2.shape[:-2])
    out_shape = b1 + b2
    if return_grid:
        out_shape += _grid_shape(path1, path2, lead_lag, method, do1, do2)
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
    d0, d1 = _branched_kernel_grads(
        grad_output, path1, p2, None, [fit1, fit2],
        depth=depth_arg, dyadic_order=dyadic_arg, method=method, order=order_arg,
        static_kernel=sk, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
        correction1=correction1, correction2=c2, left_deriv=left_deriv, right_deriv=right_deriv,
        n_jobs=n_jobs, return_grid=return_grid, max_batch=max_batch)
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
    ctx.mark_non_differentiable(fit1, fit2)
    ctx.set_materialize_grads(False)
    saved_c1 = _snapshot_correction(correction1)
    saved_c2 = _snapshot_correction(correction2)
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
    if grad_output is None or not (left_deriv or right_deriv):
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
