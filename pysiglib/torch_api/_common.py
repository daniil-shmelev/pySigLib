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

import numpy as np
import torch
import torch.autograd.forward_ad as _forward_ad

_FUNCTORCH = getattr(torch._C, "_functorch", None)
_MAYBE_CURRENT_LEVEL = getattr(_FUNCTORCH, "maybe_current_level", None)
_GET_INTERPRETER_STACK = getattr(_FUNCTORCH, "get_interpreter_stack", None)
_JVP_KEY = getattr(getattr(_FUNCTORCH, "TransformType", None), "Jvp", None)


def _has_non_empty_correction(correction):
    if correction is None:
        return False
    if isinstance(correction, torch.Tensor):
        return correction.numel() != 0
    return np.asarray(correction).size != 0


def _sig_shape(path, sig_len, stream, lead_lag=False):
    # Match the bindings' sig_shape, which adds one row per segment of the transformed path.
    if not stream:
        return (*path.shape[:-2], sig_len)
    rows = torch.sym_max(path.shape[-2] - 1, 0) * (2 if lead_lag else 1)
    return (*path.shape[:-2], rows, sig_len)


def _snapshot_correction(correction):
    if correction is None:
        return None
    if isinstance(correction, torch.Tensor):
        return correction.detach().clone()
    return correction.copy()


def _has_jvp_interpreter() -> bool:
    if _MAYBE_CURRENT_LEVEL is None or _MAYBE_CURRENT_LEVEL() is None:
        return False
    if _GET_INTERPRETER_STACK is None or _JVP_KEY is None:
        return False
    return any(interp.key() == _JVP_KEY for interp in _GET_INTERPRETER_STACK())


def _reject_forward_ad(op_name: str) -> None:
    if _forward_ad._current_level >= 0 or _has_jvp_interpreter():
        raise NotImplementedError(
            f"{op_name} does not support forward-mode automatic differentiation"
        )


def _use_custom_op(*tensors) -> bool:
    """Return True when a call must go through a registered ``torch.library.custom_op``.

    Plain eager ``torch.Tensor`` calls bypass the Python custom-op dispatcher for
    lower autograd overhead while ``torch.compile``, ``torch.export``, functorch
    transforms, and tensor subclasses (e.g. ``FakeTensor``) trace through the
    registered custom operator.
    """
    if torch.compiler.is_compiling():
        return True
    if _MAYBE_CURRENT_LEVEL is not None and _MAYBE_CURRENT_LEVEL() is not None:
        return True
    for t in tensors:
        if t is not None and type(t) is not torch.Tensor:
            return True
    return False


class _EagerFunction(torch.autograd.Function):
    # Reuse the registered setup function without inspecting the forward signature on every apply.
    @classmethod
    def forward(cls, ctx, *inputs):
        output = cls.compute(*inputs)
        cls.save_context(ctx, inputs, output)
        return output


def _select_op(op, eager, *inputs, correction=None):
    if _use_custom_op(*inputs, correction):
        return op
    if torch.is_grad_enabled() and any(t.requires_grad for t in inputs):
        return eager.apply
    return eager.compute


def _require_first_order(op_name: str) -> None:
    if torch.is_grad_enabled():
        raise NotImplementedError(f"{op_name} supports first-order reverse differentiation only")
