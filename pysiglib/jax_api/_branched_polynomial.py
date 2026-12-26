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

"""JAX counterpart of :mod:`pysiglib.kernels._branched_polynomial`."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ..kernels._branched_correction import correction_levels
from ..kernels._branched_polynomial import correction_level_count, join_levels, word_lengths
from ._ffi import (
    branched_sig_kernel_poly_corrected_backprop_ffi_call,
    branched_sig_kernel_poly_corrected_ffi_call,
    branched_sig_kernel_poly_corrected_scale_ffi_call,
)


def generators(path, correction, channels, scale):
    """Increments followed by corrections, in float64 if it is enabled."""
    path, correction = (x.astype(jnp.result_type(float)) for x in (path, correction))
    levels = correction_levels(jnp, correction, path, channels, scale)
    return join_levels(jnp, levels, len(levels))


def match_levels(gen1, gen2, dimension):
    """Pad the generators of the lower level with zeros."""
    count = max(correction_level_count(g.shape[-1] - dimension, dimension) for g in (gen1, gen2))
    width = len(word_lengths(dimension, count))
    return [jnp.pad(g, ((0, 0), (0, 0), (0, width - g.shape[-1]))) for g in (gen1, gen2)]


def _levels(gen, dimension):
    return correction_level_count(gen.shape[-1] - dimension, dimension)


def _dilate(gen, a, dimension):
    lengths = np.array(word_lengths(dimension, _levels(gen, dimension)))
    return gen * a[:, None, None] ** lengths


def _increment_cotangent(gen, grad):
    """Corrections carry no derivative."""
    return jnp.zeros_like(gen).at[..., :grad.shape[-1]].set(grad)


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3))
def fit_scale(gen, dimension, order, n_jobs):
    return branched_sig_kernel_poly_corrected_scale_ffi_call(gen, dimension, _levels(gen, dimension), order, n_jobs)[..., 0]


def _fit_forward(gen, dimension, order, n_jobs):
    fit = branched_sig_kernel_poly_corrected_scale_ffi_call(gen, dimension, _levels(gen, dimension), order, n_jobs)
    return fit[..., 0], (gen, fit)


def _fit_backward(dimension, order, n_jobs, residual, cotangent):
    # Implicit derivative of K_active(a, x) + 3 a**2 = 4.
    gen, fit = residual
    a = fit[:, 0]
    scaled = _dilate(gen, a, dimension)
    mask = jax.nn.one_hot(fit[:, 1].astype(jnp.int32), gen.shape[1] + 1, dtype=gen.dtype)
    left, right, da, db = branched_sig_kernel_poly_corrected_backprop_ffi_call(
        scaled, scaled, mask[:, :, None] * mask[:, None], dimension, _levels(gen, dimension), order, True, n_jobs)
    factor = -cotangent * a * a / (da + db + 6 * a * a)
    return (_increment_cotangent(gen, factor[:, None, None] * (left + right)),)


fit_scale.defvjp(_fit_forward, _fit_backward)


@partial(jax.custom_vjp, nondiff_argnums=(4, 5, 6, 7))
def scaled_kernel(gen1, gen2, a1, a2, dimension, order, return_grid, n_jobs):
    """Kernel of generators of equal width, dilated by one scale per path."""
    return branched_sig_kernel_poly_corrected_ffi_call(
        _dilate(gen1, a1, dimension), _dilate(gen2, a2, dimension), dimension, _levels(gen1, dimension),
        order, return_grid, n_jobs)


def _kernel_forward(gen1, gen2, a1, a2, dimension, order, return_grid, n_jobs):
    return scaled_kernel(gen1, gen2, a1, a2, dimension, order, return_grid, n_jobs), (gen1, gen2, a1, a2)


def _kernel_backward(dimension, order, return_grid, n_jobs, residual, cotangent):
    gen1, gen2, a1, a2 = residual
    grad1, grad2, pull1, pull2 = branched_sig_kernel_poly_corrected_backprop_ffi_call(
        _dilate(gen1, a1, dimension), _dilate(gen2, a2, dimension), cotangent, dimension, _levels(gen1, dimension),
        order, return_grid, n_jobs)
    return (_increment_cotangent(gen1, grad1 * a1[:, None, None]), _increment_cotangent(gen2, grad2 * a2[:, None, None]),
            pull1 / a1, pull2 / a2)


scaled_kernel.defvjp(_kernel_forward, _kernel_backward)
