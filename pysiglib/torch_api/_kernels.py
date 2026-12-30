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
from ..kernels.branched_sig_kernel import (
    branched_sig_kernel as branched_sig_kernel_forward,
    branched_sig_kernel_gram as branched_sig_kernel_gram_forward,
    _parse_branched_kernel_method,
)
from ._common import _reject_forward_ad, _require_first_order, _snapshot_correction, _use_custom_op
from ._ops import _kernels as ops


class _EagerSigKernel(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path1, path2, options, save_grid):
        ctx.options = options
        ctx.gram = "max_batch" in options
        ctx.symmetric = ctx.gram and path1 is path2
        if ctx.gram:
            result = sig_kernel_gram_forward(path1, path2, **options)
            state = None
        else:
            result, state = ops._sig_kernel_with_state(path1, path2, save_grid=save_grid, **options)
        state = ops._saved_solver_state(result, state, options["method"], options["return_grid"])
        ctx.save_for_backward(path1, path2, state)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("sig_kernel_gram" if ctx.gram else "sig_kernel")
        path1, path2, state = ctx.saved_tensors
        d1, d2 = ops._sig_kernel_grads(
            grad_output, path1, path1 if ctx.symmetric else path2, state,
            left_deriv=ctx.needs_input_grad[0], right_deriv=ctx.needs_input_grad[1], **ctx.options)
        return d1, d2, None, None


class _EagerBranchedSigKernel(torch.autograd.Function):
    @staticmethod
    def forward(ctx, path1, path2, correction1, correction2, options):
        result, state, fits = ops._branched_kernel_with_state(
            path1, path2, correction1=correction1, correction2=correction2, **options)
        ctx.options = options
        ctx.gram = "max_batch" in options
        ctx.symmetric = ctx.gram and path1 is path2
        saved_c1 = _snapshot_correction(correction1)
        saved_c2 = saved_c1 if correction2 is correction1 else _snapshot_correction(correction2)
        ctx.corrections = saved_c1, saved_c2
        ctx.save_for_backward(path1, path2, state, *fits)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        _require_first_order("branched_sig_kernel_gram" if ctx.gram else "branched_sig_kernel")
        path1, path2, state, *fits = ctx.saved_tensors
        d1, d2 = ops._branched_kernel_grads(
            grad_output, path1, path1 if ctx.symmetric else path2, state, fits,
            correction1=ctx.corrections[0], correction2=ctx.corrections[1],
            left_deriv=ctx.needs_input_grad[0], right_deriv=ctx.needs_input_grad[1], **ctx.options)
        return d1, d2, None, None, None


# =========================================================================
# Public torch_api kernel entry points
# =========================================================================

def _call_sig_kernel(path1, path2, dyadic_order, method, order, static_kernel,
                     time_aug, lead_lag, end_time, n_jobs, return_grid):
    _reject_forward_ad("sig_kernel")
    encoded = ops._encode_static_kernel(static_kernel) if _use_custom_op(path1, path2) else None
    if encoded is None:
        options = dict(dyadic_order=dyadic_order, method=method, order=order, static_kernel=static_kernel,
                       time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs, return_grid=return_grid)
        if not torch.is_grad_enabled() or not (path1.requires_grad or path2.requires_grad):
            return sig_kernel_forward(path1, path2, **options)
    save_grid = (
        method == "finite_difference" and not return_grid
        and _should_save_kernel_grid(path1, path2, dyadic_order, static_kernel, lead_lag, time_aug)
    )
    if encoded is None:
        return _EagerSigKernel.apply(path1, path2, options, save_grid)
    do1, do2 = _parse_sig_kernel_method(method, dyadic_order, order, return_grid)
    order_int = 0 if order is None else order
    k_kind, k_params = encoded
    return ops.sig_kernel_op(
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
    encoded = ops._encode_static_kernel(static_kernel) if _use_custom_op(path1, path2) else None
    if encoded is None:
        options = dict(dyadic_order=dyadic_order, method=method, order=order, static_kernel=static_kernel,
                       time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs,
                       max_batch=max_batch, return_grid=return_grid)
        if torch.is_grad_enabled() and (path1.requires_grad or path2.requires_grad):
            gram = _EagerSigKernel.apply(path1, path2, options, False)
        else:
            gram = sig_kernel_gram_forward(path1, path2, **options)
    else:
        do1, do2 = _parse_sig_kernel_method(method, dyadic_order, order, return_grid)
        order_int = 0 if order is None else order
        k_kind, k_params = encoded
        gram = ops.sig_kernel_gram_op(
            path1, path2, do1, do2, method, order_int, k_kind, k_params,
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


def _branched_kernel_spec(path1, path2, correction1, correction2, static_kernel):
    if not _use_custom_op(path1, path2, correction1, correction2):
        return None
    if any(c is not None and not isinstance(c, torch.Tensor) for c in (correction1, correction2)):
        return None
    return ops._encode_static_kernel(static_kernel)


def _call_branched_sig_kernel(path1, path2, depth, dyadic_order, method, order,
                              static_kernel, time_aug, lead_lag, end_time,
                              correction1, correction2, n_jobs, return_grid):
    _reject_forward_ad("branched_sig_kernel")
    encoded = _branched_kernel_spec(path1, path2, correction1, correction2, static_kernel)
    if encoded is None:
        options = dict(depth=depth, dyadic_order=dyadic_order, method=method, order=order,
                       static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
                       end_time=end_time, n_jobs=n_jobs, return_grid=return_grid)
        if torch.is_grad_enabled() and (path1.requires_grad or path2.requires_grad):
            return _EagerBranchedSigKernel.apply(path1, path2, correction1, correction2, options)
        return branched_sig_kernel_forward(
            path1, path2, correction1=correction1, correction2=correction2, **options)
    do1, do2, resolved_order = _parse_branched_kernel_method(method, depth, dyadic_order, order, return_grid)
    depth_int = -1 if depth is None else depth
    order_int = 0 if resolved_order is None else resolved_order
    k_kind, k_params = encoded
    return ops.branched_sig_kernel_op(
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
    encoded = _branched_kernel_spec(path1, path2, correction1, correction2, static_kernel)
    if encoded is None:
        options = dict(depth=depth, dyadic_order=dyadic_order, method=method, order=order,
                       static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
                       end_time=end_time, n_jobs=n_jobs, max_batch=max_batch, return_grid=return_grid)
        if torch.is_grad_enabled() and (path1.requires_grad or path2.requires_grad):
            gram = _EagerBranchedSigKernel.apply(path1, path2, correction1, correction2, options)
        else:
            gram = branched_sig_kernel_gram_forward(
                path1, path2, correction1=correction1, correction2=correction2, **options)
    else:
        do1, do2, resolved_order = _parse_branched_kernel_method(method, depth, dyadic_order, order, return_grid)
        depth_int = -1 if depth is None else depth
        order_int = 0 if resolved_order is None else resolved_order
        k_kind, k_params = encoded
        gram = ops.branched_sig_kernel_gram_op(
            path1, path2, correction1, correction2,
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
