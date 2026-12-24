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

try:
    import jax
    import jax.numpy as jnp
except ModuleNotFoundError as exc:
    raise ImportError(
        "pysiglib.jax_api requires JAX. Install jax/jaxlib before importing this module."
    ) from exc

from ..branched.branched_sig import branched_sig_length
from .._core.data_handlers import _infer_correction_degree
from .._core.param_checks import check_type, check_non_neg
from ..basis.sig_length import sig_length as _sig_length
from ._ffi import _augmented_dim


def _ensure_3d(t):
    """Ensure an array is exactly 3D (batch, length, dim)."""
    if t.ndim == 2:
        return t.reshape(1, t.shape[-2], t.shape[-1])
    if t.ndim > 3:
        return t.reshape(-1, t.shape[-2], t.shape[-1])
    return t


def _prepend_scalar_one(arr):
    """Prepend a 1 along the last axis (identity scalar term)."""
    pad_shape = arr.shape[:-1] + (1,)
    return jnp.concatenate([jnp.ones(pad_shape, dtype=arr.dtype), arr], axis=-1)


def _strip_scalar(arr):
    """Strip the leading element along the last axis."""
    return arr[..., 1:]


def _infer_scalar_term_jax(arr, dimension: int, degree: int, time_aug: bool = False, lead_lag: bool = False) -> bool:
    """Return True iff ``arr``'s trailing dimension includes the leading scalar 1.
    JAX-side mirror of ``pysiglib.sig_length._infer_scalar_term``."""
    full_len = _sig_length(_augmented_dim(dimension, time_aug, lead_lag), degree, scalar_term=True)
    actual = arr.shape[-1]
    if actual == full_len:
        return True
    if actual == full_len - 1:
        return False
    raise ValueError(
        "input has incompatible length " + str(actual) + " for dimension=" + str(dimension) +
        ", degree=" + str(degree) + " (expected " + str(full_len) + " or " + str(full_len - 1) + ")."
    )


def _infer_branched_scalar_term_jax(arr, dimension: int, degree: int, planar: bool = False) -> bool:
    """Return True iff ``arr``'s trailing dimension includes the leading scalar 1.
    JAX-side mirror of ``pysiglib.branched_sig._infer_branched_scalar_term``."""
    full_len = branched_sig_length(dimension, degree, planar=planar, scalar_term=True)
    actual = arr.shape[-1]
    if actual == full_len:
        return True
    if actual == full_len - 1:
        return False
    raise ValueError(
        "bsig has incompatible length " + str(actual) + " for dimension=" + str(dimension) +
        ", degree=" + str(degree) + ", planar=" + str(planar) +
        " (expected " + str(full_len) + " or " + str(full_len - 1) + ")."
    )


def _validate_shape(path) -> None:
    if path.ndim < 2:
        raise ValueError(f"path must have at least rank 2, got {path.ndim}.")
    if path.shape[-1] == 0:
        raise ValueError("path must have at least one channel.")


def _validate_sig_shape(arr, name="signature"):
    if arr.ndim < 1:
        raise ValueError(f"{name} must have at least rank 1, got {arr.ndim}.")


def _prepare_correction_jax(correction, path, degree: int, lead_lag: bool):
    """Validate ``correction`` against ``path`` and return a jax array.

    Non-empty correction must have shape ``(C,)``, ``(path.shape[-2] - 1, C)``,
    or ``path.shape[:-2] + (path.shape[-2] - 1, C)``.
    """
    if correction is None:
        return jnp.empty((0,), dtype=path.dtype)

    correction = jnp.asarray(correction)
    if correction.dtype != path.dtype:
        raise TypeError("correction and path must have the same dtype")

    if correction.size == 0:
        return jnp.empty((0,), dtype=path.dtype)

    if lead_lag:
        raise ValueError("correction cannot be used with lead_lag=True")

    if correction.ndim == 0:
        raise ValueError(
            "correction shape must be (C,), (path.shape[-2] - 1, C), or "
            "path.shape[:-2] + (path.shape[-2] - 1, C)"
        )

    segments = max(path.shape[-2] - 1, 0)
    if correction.ndim == 1:
        length = correction.shape[0]
    elif correction.ndim == 2 and correction.shape[0] == segments:
        length = correction.shape[1]
    else:
        expected_shape = path.shape[:-2] + (segments, correction.shape[-1])
        if correction.shape != expected_shape:
            raise ValueError(
                "correction shape must be (C,), (path.shape[-2] - 1, C), or " +
                str(expected_shape) + " for path shape " + str(path.shape)
            )
        length = correction.shape[-1]

    _infer_correction_degree(path.shape[-1], degree, length)
    return correction


def _displacement_to_path(displacement, dimension):
    check_type(dimension, "dimension", int)
    check_non_neg(dimension, "dimension")
    displacement = jnp.asarray(displacement)
    if displacement.ndim < 1 or displacement.shape[-1] != dimension:
        raise ValueError("displacement must have shape (..., dimension)")
    if displacement.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("displacement must have dtype float32 or float64")
    return jnp.stack([jnp.zeros_like(displacement), displacement], axis=-2)
