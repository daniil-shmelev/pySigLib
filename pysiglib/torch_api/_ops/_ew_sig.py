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

from __future__ import annotations

from functools import partial
from typing import Optional

import torch

from ...load_siglib import _pysiglib
from ...basis.sig_length import aug_dim, sig_length
from .._common import _EagerFunction, _reject_forward_ad, _require_first_order, _sig_shape


def _ew_sig_forward(
    path: torch.Tensor,
    decay: torch.Tensor,
    clock: Optional[torch.Tensor],
    degree: int,
    time_aug: bool,
    end_time: float,
    dyadic_order: int,
    scalar_term: bool,
    stream: bool,
    n_jobs: int,
) -> torch.Tensor:
    _reject_forward_ad("ew_sig")
    return _pysiglib.ew_sig(
        path, decay, degree, clock, time_aug, end_time, dyadic_order, scalar_term, stream, n_jobs)


ew_sig_op = torch.library.custom_op("pysiglib::ew_sig", _ew_sig_forward, mutates_args=())


@ew_sig_op.register_fake
def _(path, decay, clock, degree, time_aug, end_time, dyadic_order, scalar_term, stream, n_jobs):
    _reject_forward_ad("ew_sig")
    out_len = sig_length(aug_dim(int(path.shape[-1]), time_aug, False), degree, scalar_term=scalar_term)
    return path.new_empty(_sig_shape(path, out_len, stream))


def _ew_sig_backprop(
    path: torch.Tensor,
    decay: torch.Tensor,
    clock: Optional[torch.Tensor],
    sig_val: torch.Tensor,
    grad_output: torch.Tensor,
    degree: int,
    time_aug: bool,
    end_time: float,
    dyadic_order: int,
    n_jobs: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    path_grad, decay_grad, clock_grad = _pysiglib.ew_sig_backprop(
        path, sig_val, grad_output, decay, degree, clock, time_aug, end_time, dyadic_order, n_jobs)
    # Operators cannot return None
    return path_grad, decay_grad, path.new_empty(0) if clock_grad is None else clock_grad


ew_sig_backward_op = torch.library.custom_op("pysiglib::ew_sig_backward", _ew_sig_backprop, mutates_args=())


@ew_sig_backward_op.register_fake
def _(path, decay, clock, sig_val, grad_output, degree, time_aug, end_time, dyadic_order, n_jobs):
    return path.new_empty(path.shape), decay.new_empty(decay.shape), path.new_empty(0 if clock is None else clock.shape)


def _ew_sig_setup_context(ctx, inputs, output):
    path, decay, clock, degree, time_aug, end_time, dyadic_order, _, _, n_jobs = inputs
    ctx.save_for_backward(path, decay, clock, output)
    ctx.degree = degree
    ctx.time_aug = time_aug
    ctx.end_time = end_time
    ctx.dyadic_order = dyadic_order
    ctx.n_jobs = n_jobs


def _ew_sig_backward(ctx, grad_output, backprop=ew_sig_backward_op):
    _require_first_order("ew_sig")
    path, decay, clock, sig_val = ctx.saved_tensors
    path_grad, decay_grad, clock_grad = backprop(
        path, decay, clock, sig_val, grad_output,
        ctx.degree, ctx.time_aug, ctx.end_time, ctx.dyadic_order, ctx.n_jobs,
    )
    return path_grad, decay_grad, None if clock is None else clock_grad, None, None, None, None, None, None, None


ew_sig_op.register_autograd(_ew_sig_backward, setup_context=_ew_sig_setup_context)


class EagerEwSig(_EagerFunction):
    compute = staticmethod(_ew_sig_forward)
    save_context = staticmethod(_ew_sig_setup_context)
    backward = staticmethod(partial(_ew_sig_backward, backprop=_ew_sig_backprop))
