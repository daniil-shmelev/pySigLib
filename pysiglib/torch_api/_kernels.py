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

from ..kernels.static_kernels import StaticKernel
from ..kernels.sig_kernel import (
    sig_kernel as sig_kernel_forward,
    sig_kernel_gram as sig_kernel_gram_forward,
    _parse_sig_kernel_method,
    _should_save_kernel_grid,
    _safe_normalize,
)
from ..kernels.sig_kernel_backprop import sig_kernel_backprop, sig_kernel_gram_backprop
from ..kernels.branched_sig_kernel import (
    branched_sig_kernel as branched_sig_kernel_forward,
    branched_sig_kernel_gram as branched_sig_kernel_gram_forward,
    _parse_branched_kernel_method,
)
from ..kernels.branched_sig_kernel_backprop import (
    branched_sig_kernel_backprop,
    branched_sig_kernel_gram_backprop,
)
from ._common import _reject_forward_ad, _require_first_order, _use_custom_op
from ._ops import (
    _encode_static_kernel,
    sig_kernel_op,
    sig_kernel_gram_op,
    branched_sig_kernel_op,
    branched_sig_kernel_gram_op,
)


# =========================================================================
# Fallback autograd.Function classes for user-defined StaticKernel subclasses
# =========================================================================

class _CustomSigKernel(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path1, path2, dyadic_order, method, order, static_kernel, time_aug, lead_lag, end_time, n_jobs, return_grid):
        has_saved_grid = False
        if method == "polynomial":
            result, solver_state = sig_kernel_forward(
                path1, path2, dyadic_order=dyadic_order, method=method, order=order,
                static_kernel=static_kernel, time_aug=time_aug,
                lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs,
                return_grid=return_grid, _return_state=True)
        elif return_grid:
            solver_state = sig_kernel_forward(
                path1, path2, dyadic_order=dyadic_order, method=method, order=order,
                static_kernel=static_kernel, time_aug=time_aug,
                lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs,
                return_grid=True)
            result = solver_state
            has_saved_grid = True
        elif _should_save_kernel_grid(path1, path2, dyadic_order, static_kernel, lead_lag, time_aug):
            solver_state = sig_kernel_forward(
                path1, path2, dyadic_order=dyadic_order, method=method, order=order,
                static_kernel=static_kernel, time_aug=time_aug,
                lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs,
                return_grid=True)
            result = solver_state[..., -1, -1]
            has_saved_grid = True
        else:
            result = sig_kernel_forward(
                path1, path2, dyadic_order=dyadic_order, method=method, order=order,
                static_kernel=static_kernel, time_aug=time_aug,
                lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs,
                return_grid=False)
            solver_state = path1.new_empty((0,))

        ctx.save_for_backward(solver_state, path1, path2)
        ctx.batch_shape = path1.shape[:-2]
        ctx.dyadic_order = dyadic_order
        ctx.method = method
        ctx.order = order
        ctx.static_kernel = static_kernel
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.end_time = end_time
        ctx.return_grid = return_grid
        ctx.has_saved_grid = has_saved_grid
        ctx.n_jobs = n_jobs
        return result

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("sig_kernel")
        left_deriv = ctx.needs_input_grad[0]
        right_deriv = ctx.needs_input_grad[1]
        solver_state, path1, path2 = ctx.saved_tensors
        batch_shape = ctx.batch_shape
        if len(batch_shape) > 1:
            flat_path1 = path1.reshape(-1, path1.shape[-2], path1.shape[-1])
            flat_path2 = path2.reshape(-1, path2.shape[-2], path2.shape[-1])
            if ctx.method == "polynomial":
                flat_k_grid = None
                flat_state = solver_state.reshape(-1, *solver_state.shape[-4:])
            else:
                flat_k_grid = solver_state.reshape(-1, solver_state.shape[-2], solver_state.shape[-1]) if ctx.has_saved_grid else None
                flat_state = None
            flat_grad = grad_output.reshape(-1, grad_output.shape[-2], grad_output.shape[-1]) if ctx.return_grid else grad_output.reshape(-1)
        else:
            flat_path1, flat_path2, flat_grad = path1, path2, grad_output
            flat_k_grid = solver_state if (ctx.method != "polynomial" and ctx.has_saved_grid) else None
            flat_state = solver_state if ctx.method == "polynomial" else None
        new_derivs = sig_kernel_backprop(
            flat_grad, flat_path1, flat_path2, dyadic_order=ctx.dyadic_order,
            method=ctx.method, order=ctx.order, static_kernel=ctx.static_kernel,
            time_aug=ctx.time_aug, lead_lag=ctx.lead_lag, end_time=ctx.end_time,
            left_deriv=left_deriv, right_deriv=right_deriv, k_grid=flat_k_grid,
            n_jobs=ctx.n_jobs, return_grid=ctx.return_grid, _state=flat_state)
        d0 = new_derivs[0].reshape(path1.shape) if new_derivs[0] is not None else None
        d1 = new_derivs[1].reshape(path2.shape) if new_derivs[1] is not None else None
        return d0, d1, None, None, None, None, None, None, None, None, None


class _CustomSigKernelGram(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path1, path2, dyadic_order, method, order, static_kernel, time_aug, lead_lag, end_time, n_jobs, max_batch, return_grid):
        result = sig_kernel_gram_forward(
            path1, path2, dyadic_order=dyadic_order, method=method, order=order,
            static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, n_jobs=n_jobs, max_batch=max_batch, return_grid=return_grid)
        solver_grid = result if (return_grid and method == "finite_difference") else path1.new_empty((0,))
        ctx.save_for_backward(solver_grid, path1, path2)
        ctx.symmetric = path1 is path2
        ctx.dyadic_order = dyadic_order
        ctx.method = method
        ctx.order = order
        ctx.static_kernel = static_kernel
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.end_time = end_time
        ctx.n_jobs = n_jobs
        ctx.max_batch = max_batch
        ctx.return_grid = return_grid
        return result

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("sig_kernel_gram")
        left_deriv = ctx.needs_input_grad[0]
        right_deriv = ctx.needs_input_grad[1]
        solver_grid, path1, path2 = ctx.saved_tensors
        if ctx.symmetric:
            path2 = path1
        new_derivs = sig_kernel_gram_backprop(
            grad_output, path1, path2, dyadic_order=ctx.dyadic_order,
            method=ctx.method, order=ctx.order, static_kernel=ctx.static_kernel,
            time_aug=ctx.time_aug, lead_lag=ctx.lead_lag, end_time=ctx.end_time,
            left_deriv=left_deriv, right_deriv=right_deriv,
            k_grid=solver_grid if (ctx.return_grid and ctx.method == "finite_difference") else None,
            n_jobs=ctx.n_jobs, return_grid=ctx.return_grid, max_batch=ctx.max_batch)
        return new_derivs[0], new_derivs[1], None, None, None, None, None, None, None, None, None, None


class _CustomBranchedSigKernel(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path1, path2, depth, dyadic_order, method, order, static_kernel, time_aug, lead_lag, end_time, correction1, correction2, n_jobs, return_grid):
        fits = []
        result = branched_sig_kernel_forward(
            path1, path2, depth, dyadic_order, method=method, order=order,
            static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, correction1=correction1, correction2=correction2,
            n_jobs=n_jobs, return_grid=return_grid,
            _save_fits=fits, _return_state=method == "polynomial")
        if method == "polynomial":
            result, solver_state = result
            if solver_state is None:
                solver_state = path1.new_empty(0)
        else:
            solver_state = path1.new_empty(0)
        ctx.save_for_backward(path1, path2, solver_state, *fits)
        ctx.depth = depth
        ctx.dyadic_order = dyadic_order
        ctx.method = method
        ctx.order = order
        ctx.static_kernel = static_kernel
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.end_time = end_time
        ctx.corrections = [
            c if c is None else (c.detach().clone() if isinstance(c, torch.Tensor) else c.copy())
            for c in (correction1, correction2)
        ]
        ctx.return_grid = return_grid
        ctx.n_jobs = n_jobs
        return result

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("branched_sig_kernel")
        left_deriv = ctx.needs_input_grad[0]
        right_deriv = ctx.needs_input_grad[1]
        path1, path2, solver_state, *fits = ctx.saved_tensors
        new_derivs = branched_sig_kernel_backprop(
            grad_output, path1, path2, ctx.depth, ctx.dyadic_order, method=ctx.method, order=ctx.order,
            static_kernel=ctx.static_kernel, time_aug=ctx.time_aug, lead_lag=ctx.lead_lag,
            end_time=ctx.end_time, correction1=ctx.corrections[0], correction2=ctx.corrections[1],
            left_deriv=left_deriv, right_deriv=right_deriv,
            _fits=fits or None,
            _state=solver_state if (ctx.method == "polynomial" and solver_state.numel() > 0) else None,
            k_stack=None, n_jobs=ctx.n_jobs, return_grid=ctx.return_grid)
        return (new_derivs[0], new_derivs[1]) + (None,) * 12


class _CustomBranchedSigKernelGram(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path1, path2, depth, dyadic_order, method, order, static_kernel, time_aug, lead_lag, end_time, correction1, correction2, n_jobs, max_batch, return_grid):
        fits = []
        result = branched_sig_kernel_gram_forward(
            path1, path2, depth, dyadic_order, method=method, order=order,
            static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, correction1=correction1, correction2=correction2,
            n_jobs=n_jobs, max_batch=max_batch, return_grid=return_grid,
            _save_fits=fits)
        ctx.save_for_backward(path1, path2, *fits)
        ctx.symmetric = path1 is path2
        ctx.depth = depth
        ctx.dyadic_order = dyadic_order
        ctx.method = method
        ctx.order = order
        ctx.static_kernel = static_kernel
        ctx.time_aug = time_aug
        ctx.lead_lag = lead_lag
        ctx.end_time = end_time
        ctx.corrections = [
            c if c is None else (c.detach().clone() if isinstance(c, torch.Tensor) else c.copy())
            for c in (correction1, correction2)
        ]
        ctx.n_jobs = n_jobs
        ctx.max_batch = max_batch
        ctx.return_grid = return_grid
        return result

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("branched_sig_kernel_gram")
        left_deriv = ctx.needs_input_grad[0]
        right_deriv = ctx.needs_input_grad[1]
        path1, path2, *fits = ctx.saved_tensors
        if ctx.symmetric:
            path2 = path1
        new_derivs = branched_sig_kernel_gram_backprop(
            grad_output, path1, path2, ctx.depth, ctx.dyadic_order, method=ctx.method, order=ctx.order,
            static_kernel=ctx.static_kernel, time_aug=ctx.time_aug, lead_lag=ctx.lead_lag,
            end_time=ctx.end_time, correction1=ctx.corrections[0], correction2=ctx.corrections[1],
            left_deriv=left_deriv, right_deriv=right_deriv,
            k_stack=None, n_jobs=ctx.n_jobs, return_grid=ctx.return_grid,
            max_batch=ctx.max_batch, _fits=fits or None)
        return (new_derivs[0], new_derivs[1]) + (None,) * 13


# =========================================================================
# Public torch_api kernel entry points
# =========================================================================

def _call_sig_kernel(path1, path2, dyadic_order, method, order, static_kernel,
                     time_aug, lead_lag, end_time, n_jobs, return_grid):
    _reject_forward_ad("sig_kernel")
    encoded = _encode_static_kernel(static_kernel)
    if encoded is None or not _use_custom_op(path1, path2):
        if torch.is_grad_enabled() and (path1.requires_grad or path2.requires_grad):
            return _CustomSigKernel.apply(
                path1, path2, dyadic_order, method, order, static_kernel,
                time_aug, lead_lag, end_time, n_jobs, return_grid)
        return sig_kernel_forward(
            path1, path2, dyadic_order=dyadic_order, method=method, order=order,
            static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, n_jobs=n_jobs, return_grid=return_grid)
    do1, do2 = _parse_sig_kernel_method(method, dyadic_order, order, return_grid)
    order_int = 0 if order is None else order
    save_grid = (
        method == "finite_difference" and not return_grid
        and _should_save_kernel_grid(path1, path2, dyadic_order, static_kernel, lead_lag, time_aug)
    )
    k_kind, k_params = encoded
    return sig_kernel_op(
        path1, path2, do1, do2, method, order_int, k_kind, k_params,
        time_aug, lead_lag, end_time, n_jobs, return_grid, save_grid,
    )[0]


def sig_kernel(
        path1: Union[np.ndarray, torch.Tensor],
        path2: Union[np.ndarray, torch.Tensor],
        *,
        method: str = "finite_difference",
        dyadic_order: Optional[Union[int, tuple]] = None,
        order: Optional[int] = None,
        static_kernel: Optional[StaticKernel] = None,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.,
        n_jobs: int = 1,
        return_grid: bool = False,
        normalize: bool = False
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(path1, torch.Tensor) or not isinstance(path2, torch.Tensor):
        return sig_kernel_forward(
            path1, path2, dyadic_order=dyadic_order, method=method, order=order,
            static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, n_jobs=n_jobs, return_grid=return_grid, normalize=normalize)
    if normalize and return_grid:
        raise ValueError("normalize=True cannot be used with return_grid=True")
    k = _call_sig_kernel(
        path1, path2, dyadic_order, method, order, static_kernel,
        time_aug, lead_lag, end_time, n_jobs, return_grid)
    if normalize:
        k1 = _call_sig_kernel(
            path1, path1, dyadic_order, method, order, static_kernel,
            time_aug, lead_lag, end_time, n_jobs, False)
        k2 = _call_sig_kernel(
            path2, path2, dyadic_order, method, order, static_kernel,
            time_aug, lead_lag, end_time, n_jobs, False)
        k = _safe_normalize(k, k1, k2, "sig_kernel(normalize=True)")
    return k


sig_kernel.__doc__ = sig_kernel_forward.__doc__


def sig_kernel_gram(
        path1: Union[np.ndarray, torch.Tensor],
        path2: Union[np.ndarray, torch.Tensor],
        *,
        method: str = "finite_difference",
        dyadic_order: Optional[Union[int, tuple]] = None,
        order: Optional[int] = None,
        static_kernel: Optional[StaticKernel] = None,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.,
        n_jobs: int = 1,
        max_batch: int = -1,
        return_grid: bool = False,
        normalize: bool = False
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(path1, torch.Tensor) or not isinstance(path2, torch.Tensor):
        return sig_kernel_gram_forward(
            path1, path2, dyadic_order=dyadic_order, method=method, order=order,
            static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, n_jobs=n_jobs, max_batch=max_batch,
            return_grid=return_grid, normalize=normalize)
    if normalize and return_grid:
        raise ValueError("normalize=True cannot be used with return_grid=True")
    _reject_forward_ad("sig_kernel_gram")
    encoded = _encode_static_kernel(static_kernel)
    if encoded is None or not _use_custom_op(path1, path2):
        if torch.is_grad_enabled() and (path1.requires_grad or path2.requires_grad):
            gram = _CustomSigKernelGram.apply(
                path1, path2, dyadic_order, method, order, static_kernel,
                time_aug, lead_lag, end_time, n_jobs, max_batch, return_grid)
        else:
            gram = sig_kernel_gram_forward(
                path1, path2, dyadic_order=dyadic_order, method=method, order=order,
                static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
                end_time=end_time, n_jobs=n_jobs, max_batch=max_batch,
                return_grid=return_grid)
    else:
        do1, do2 = _parse_sig_kernel_method(method, dyadic_order, order, return_grid)
        order_int = 0 if order is None else order
        k_kind, k_params = encoded
        gram = sig_kernel_gram_op(
            path1, path2, path1 is path2, do1, do2, method, order_int, k_kind, k_params,
            time_aug, lead_lag, end_time, n_jobs, max_batch, return_grid)
    if normalize:
        d1 = _call_sig_kernel(
            path1, path1, dyadic_order, method, order, static_kernel,
            time_aug, lead_lag, end_time, n_jobs, False)
        d2 = d1 if path1 is path2 else _call_sig_kernel(
            path2, path2, dyadic_order, method, order, static_kernel,
            time_aug, lead_lag, end_time, n_jobs, False)
        batch_shape_1 = tuple(path1.shape[:-2])
        batch_shape_2 = tuple(path2.shape[:-2])
        d1 = d1.reshape(batch_shape_1 + (1,) * len(batch_shape_2))
        d2 = d2.reshape((1,) * len(batch_shape_1) + batch_shape_2)
        gram = _safe_normalize(gram, d1, d2, "sig_kernel_gram(normalize=True)")
    return gram


sig_kernel_gram.__doc__ = sig_kernel_gram_forward.__doc__


def _diagonal_corrections(path, corrections, method):
    """Give an uncorrected path a zero correction if the other one is corrected, so that both self-kernels use the same solver."""
    given = [c for c in corrections if c is not None and (c.numel() if isinstance(c, torch.Tensor) else c.size)]
    if method != "polynomial" or len(given) != 1:
        return corrections
    zero = path.new_zeros(given[0].shape[-1])
    return [c if c is given[0] else zero for c in corrections]


def _call_branched_sig_kernel(path1, path2, depth, dyadic_order, method, order,
                              static_kernel, time_aug, lead_lag, end_time,
                              correction1, correction2, n_jobs, return_grid):
    _reject_forward_ad("branched_sig_kernel")
    encoded = _encode_static_kernel(static_kernel)
    non_tensor_corr = (
        (correction1 is not None and not isinstance(correction1, torch.Tensor))
        or (correction2 is not None and not isinstance(correction2, torch.Tensor))
    )
    if encoded is None or non_tensor_corr or not _use_custom_op(path1, path2, correction1, correction2):
        if torch.is_grad_enabled() and (path1.requires_grad or path2.requires_grad):
            return _CustomBranchedSigKernel.apply(
                path1, path2, depth, dyadic_order, method, order, static_kernel,
                time_aug, lead_lag, end_time, correction1, correction2, n_jobs, return_grid)
        return branched_sig_kernel_forward(
            path1, path2, depth, dyadic_order, method=method, order=order,
            static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, correction1=correction1, correction2=correction2,
            n_jobs=n_jobs, return_grid=return_grid)
    do1, do2, resolved_order = _parse_branched_kernel_method(method, depth, dyadic_order, order, return_grid)
    depth_int = -1 if depth is None else depth
    order_int = 0 if resolved_order is None else resolved_order
    k_kind, k_params = encoded
    return branched_sig_kernel_op(
        path1, path2, correction1, correction2,
        depth_int, do1, do2, method, order_int, k_kind, k_params,
        time_aug, lead_lag, end_time, n_jobs, return_grid,
    )[0]


def branched_sig_kernel(
        path1: Union[np.ndarray, torch.Tensor],
        path2: Union[np.ndarray, torch.Tensor],
        depth: Optional[int] = None,
        dyadic_order: Optional[Union[int, tuple]] = None,
        *,
        method: str = "finite_difference",
        order: Optional[int] = None,
        static_kernel: Optional[StaticKernel] = None,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.,
        correction1: Optional[Union[np.ndarray, torch.Tensor]] = None,
        correction2: Optional[Union[np.ndarray, torch.Tensor]] = None,
        n_jobs: int = 1,
        return_grid: bool = False,
        normalize: bool = False
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(path1, torch.Tensor) or not isinstance(path2, torch.Tensor):
        return branched_sig_kernel_forward(
            path1, path2, depth, dyadic_order, method=method, order=order,
            static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, correction1=correction1, correction2=correction2,
            n_jobs=n_jobs, return_grid=return_grid, normalize=normalize)
    if normalize and return_grid:
        raise ValueError("normalize=True cannot be used with return_grid=True")
    k = _call_branched_sig_kernel(
        path1, path2, depth, dyadic_order, method, order, static_kernel,
        time_aug, lead_lag, end_time, correction1, correction2, n_jobs, return_grid)
    if normalize:
        c1, c2 = _diagonal_corrections(path1, (correction1, correction2), method)
        k1 = _call_branched_sig_kernel(
            path1, path1, depth, dyadic_order, method, order, static_kernel,
            time_aug, lead_lag, end_time, c1, c1, n_jobs, False)
        k2 = _call_branched_sig_kernel(
            path2, path2, depth, dyadic_order, method, order, static_kernel,
            time_aug, lead_lag, end_time, c2, c2, n_jobs, False)
        k = _safe_normalize(k, k1, k2, "branched_sig_kernel(normalize=True)")
    return k


branched_sig_kernel.__doc__ = branched_sig_kernel_forward.__doc__


def branched_sig_kernel_gram(
        path1: Union[np.ndarray, torch.Tensor],
        path2: Union[np.ndarray, torch.Tensor],
        depth: Optional[int] = None,
        dyadic_order: Optional[Union[int, tuple]] = None,
        *,
        method: str = "finite_difference",
        order: Optional[int] = None,
        static_kernel: Optional[StaticKernel] = None,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.,
        correction1: Optional[Union[np.ndarray, torch.Tensor]] = None,
        correction2: Optional[Union[np.ndarray, torch.Tensor]] = None,
        n_jobs: int = 1,
        max_batch: int = -1,
        return_grid: bool = False,
        normalize: bool = False
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(path1, torch.Tensor) or not isinstance(path2, torch.Tensor):
        return branched_sig_kernel_gram_forward(
            path1, path2, depth, dyadic_order, method=method, order=order,
            static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
            end_time=end_time, correction1=correction1, correction2=correction2,
            n_jobs=n_jobs, max_batch=max_batch, return_grid=return_grid, normalize=normalize)
    if normalize and return_grid:
        raise ValueError("normalize=True cannot be used with return_grid=True")
    _reject_forward_ad("branched_sig_kernel_gram")
    encoded = _encode_static_kernel(static_kernel)
    non_tensor_corr = (
        (correction1 is not None and not isinstance(correction1, torch.Tensor))
        or (correction2 is not None and not isinstance(correction2, torch.Tensor))
    )
    if encoded is None or non_tensor_corr or not _use_custom_op(path1, path2, correction1, correction2):
        if torch.is_grad_enabled() and (path1.requires_grad or path2.requires_grad):
            gram = _CustomBranchedSigKernelGram.apply(
                path1, path2, depth, dyadic_order, method, order, static_kernel,
                time_aug, lead_lag, end_time, correction1, correction2, n_jobs, max_batch, return_grid)
        else:
            gram = branched_sig_kernel_gram_forward(
                path1, path2, depth, dyadic_order, method=method, order=order,
                static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
                end_time=end_time, correction1=correction1, correction2=correction2,
                n_jobs=n_jobs, max_batch=max_batch, return_grid=return_grid)
    else:
        do1, do2, resolved_order = _parse_branched_kernel_method(method, depth, dyadic_order, order, return_grid)
        depth_int = -1 if depth is None else depth
        order_int = 0 if resolved_order is None else resolved_order
        k_kind, k_params = encoded
        gram = branched_sig_kernel_gram_op(
            path1, path2, correction1, correction2,
            path1 is path2 and correction1 is correction2,
            depth_int, do1, do2, method, order_int, k_kind, k_params,
            time_aug, lead_lag, end_time, n_jobs, max_batch, return_grid,
        )[0]
    if normalize:
        c1, c2 = _diagonal_corrections(path1, (correction1, correction2), method)
        d1 = _call_branched_sig_kernel(
            path1, path1, depth, dyadic_order, method, order, static_kernel,
            time_aug, lead_lag, end_time, c1, c1, n_jobs, False)
        d2 = d1 if (path1 is path2 and c1 is c2) else _call_branched_sig_kernel(
            path2, path2, depth, dyadic_order, method, order, static_kernel,
            time_aug, lead_lag, end_time, c2, c2, n_jobs, False)
        d1 = d1.reshape(tuple(path1.shape[:-2]) + (1,) * len(path2.shape[:-2]))
        d2 = d2.reshape((1,) * len(path1.shape[:-2]) + tuple(path2.shape[:-2]))
        gram = _safe_normalize(gram, d1, d2, "branched_sig_kernel_gram(normalize=True)")
    return gram


branched_sig_kernel_gram.__doc__ = branched_sig_kernel_gram_forward.__doc__
