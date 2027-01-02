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

import sys
import numpy as np
import torch


def _is_jax(x):
    """Return True if ``x`` is a JAX array without eagerly importing JAX."""
    jax = sys.modules.get("jax")
    if jax is None:
        return False
    jax_array = getattr(jax, "Array", None)
    return jax_array is not None and isinstance(x, jax_array)


def _jnp():
    """Return ``jax.numpy`` (called only when a JAX array is already present)."""
    jnp = sys.modules.get("jax.numpy")
    if jnp is None:
        import jax.numpy as jnp
    return jnp


_functorch_level = getattr(getattr(torch._C, "_functorch", None), "maybe_current_level", lambda: None)


def _is_plain_cpu(*arrays):
    """Whether all arrays are NumPy arrays, or all CPU tensors that nothing differentiates or traces, of one dtype."""
    kind, dtype = type(arrays[0]), arrays[0].dtype
    if any(type(a) is not kind or a.dtype != dtype for a in arrays):
        return False
    if kind is not torch.Tensor:
        return kind is np.ndarray
    return (all(a.is_cpu for a in arrays)
            and not (torch.is_grad_enabled() and any(a.requires_grad for a in arrays))
            and torch.autograd.forward_ad._current_level < 0
            and _functorch_level() is None
            and not torch.compiler.is_compiling())


def _make_zero(length, batch_shape, like_arr):
    """Create a zero array of shape ``(..., length)`` matching dtype/device of ``like_arr``."""
    full_shape = (*batch_shape, length)
    if isinstance(like_arr, torch.Tensor):
        return torch.zeros(full_shape, dtype=like_arr.dtype, device=like_arr.device)
    if _is_jax(like_arr):
        return _jnp().zeros(full_shape, dtype=like_arr.dtype)
    return np.zeros(full_shape, dtype=like_arr.dtype)


def _pad_zeros(x, length):
    """Append zeros along the last axis until it has the given length."""
    if isinstance(x, torch.Tensor):
        return torch.nn.functional.pad(x, (0, length - x.shape[-1]))
    if _is_jax(x):
        return _jnp().pad(x, [(0, 0)] * (x.ndim - 1) + [(0, length - x.shape[-1])])
    out = _make_zero(length, x.shape[:-1], x)
    out[..., :x.shape[-1]] = x
    return out


def _make_identity_sig(sig_len, batch_shape, like_arr, scalar_term=True):
    """Create an identity signature of shape ``(..., sig_len)``.

    With ``scalar_term=True`` the result is ``[1, 0, ..., 0]``; with ``scalar_term=False``
    the leading 1 is stripped and the identity becomes all zeros (the sig of a
    zero-length path is zero in every tensor level >= 1).
    """
    identity = _make_zero(sig_len, batch_shape, like_arr)
    if scalar_term:
        # JAX arrays are immutable; use functional update.
        if _is_jax(identity):
            return identity.at[..., 0].set(1.0)
        identity[..., 0] = 1.0
    return identity


def _stack(arrays, like_arr):
    """Stack arrays along a new leading dimension."""
    if isinstance(like_arr, torch.Tensor):
        return torch.stack(arrays)
    if _is_jax(like_arr):
        return _jnp().stack(arrays)
    return np.stack(arrays)


def _validate_push_point(point, expected_dim, expected_batch_shape):
    """Validate a ``push(point)`` argument and return its inferred batch shape.

    Point must have shape ``(..., dimension)``. If the stream already has a
    locked-in batch shape, the input shape must match it.
    """
    if point.ndim < 1 or point.shape[-1] != expected_dim:
        raise ValueError(
            f"push expects a point of shape (..., {expected_dim}); "
            f"got shape {tuple(point.shape)}")
    batch = tuple(point.shape[:-1])
    if expected_batch_shape is not None and batch != expected_batch_shape:
        raise ValueError(
            f"push batch shape {batch} does not match the shape {expected_batch_shape} "
            f"locked in by the first push")
    return batch


def _validate_push_batch(points, expected_dim, expected_batch_shape):
    """Validate a ``push_batch(points)`` argument and return ``(batch_shape, n_points)``.

    Points must have shape ``(..., n_points, dimension)``. If the stream already
    has a locked-in batch shape, the input shape must match it.
    """
    if points.ndim < 2 or points.shape[-1] != expected_dim:
        raise ValueError(
            f"push_batch expects points of shape (..., n_points, {expected_dim}); "
            f"got shape {tuple(points.shape)}")
    batch = tuple(points.shape[:-2])
    n_points = points.shape[-2]
    if expected_batch_shape is not None and batch != expected_batch_shape:
        raise ValueError(
            f"push_batch batch shape {batch} does not match the shape {expected_batch_shape} "
            f"locked in by the first push")
    return batch, n_points


def _cat_time(a, b):
    """Concatenate along the time axis (axis ``-2``)."""
    if isinstance(a, torch.Tensor):
        return torch.cat([a, b], dim=-2)
    if _is_jax(a) or _is_jax(b):
        return _jnp().concatenate([a, b], axis=-2)
    return np.concatenate([a, b], axis=-2)


def _expand_time(point):
    """Insert a length-1 time axis at position ``-2``: ``(..., dim) -> (..., 1, dim)``."""
    if isinstance(point, torch.Tensor):
        return point.unsqueeze(-2)
    if _is_jax(point):
        return _jnp().expand_dims(point, axis=-2)
    return point[..., np.newaxis, :]


def _flip_time(path):
    """Reverse along the time axis (axis ``-2``) and return a contiguous copy."""
    if isinstance(path, torch.Tensor):
        return path.flip(-2).contiguous()
    if _is_jax(path):
        # JAX arrays are immutable; jnp.flip returns a fresh array.
        return _jnp().flip(path, axis=-2)
    return np.flip(path, axis=-2).copy()


def _last_time_step(points):
    """Extract the last time-step, preserving batch shape. Returns an owning copy."""
    if isinstance(points, torch.Tensor):
        return points[..., -1, :].contiguous()
    if _is_jax(points):
        # JAX arrays are immutable; the slice already owns its data.
        return points[..., -1, :]
    return points[..., -1, :].copy()


def _copy_sig(s):
    """Return a fresh copy of a signature tensor (not a view)."""
    if isinstance(s, torch.Tensor):
        return s.clone()
    if _is_jax(s):
        # JAX arrays are immutable; returning the same reference is safe.
        return s
    return s.copy()


def _word_reversal(dimension, degree, scalar_term):
    """Return ``(index, sign)`` such that ``sig[..., index] * sign`` is the inverse signature.

    The coefficient of the inverse at a word is the coefficient of the reversed word,
    negated for words of odd length.
    """
    index, sign = [], []
    offset = 0
    for level in range(0 if scalar_term else 1, degree + 1):
        size = dimension ** level
        words = np.arange(size, dtype=np.int64)
        reverse = np.zeros_like(words)
        for _ in range(level):
            words, letter = np.divmod(words, dimension)
            reverse = reverse * dimension + letter
        index.append(offset + reverse)
        sign.append(np.full(size, -1 if level % 2 else 1, dtype=np.int8))
        offset += size
    if not index:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int8)
    return np.concatenate(index), np.concatenate(sign)


def _reorder(s, index, sign):
    """Return ``s[..., index] * sign`` for a numpy, torch or JAX signature."""
    if isinstance(s, torch.Tensor):
        return torch.index_select(s, -1, index) * sign
    if _is_jax(s):
        return _jnp().take(s, index, axis=-1) * sign.astype(s.dtype)
    out = np.take(s, index, axis=-1)
    out *= sign
    return out
