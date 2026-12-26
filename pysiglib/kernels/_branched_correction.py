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

"""Finite-depth branched signature kernel with per-segment corrections.

Let ``Z`` collect the tree coordinates of a path, so that ``K = exp(<Z_x, Z_y>)``.
On a segment with increment and corrections ``g_w``, where ``w`` runs over words
(chains labelled from the root),

    Z' = sum_w g_w B_w(Z),    B_i(Z) = e_i E(Z),    B_{iw}(Z) = e_i DE(Z)[B_w(Z)],

and ``E`` is the symmetric Fock exponential. The auxiliary fields
``U_w = <B_w(Z_x), Z_y>`` and ``V_w = <Z_x, B_w(Z_y)>`` close the system. With
``a_p = sum_u g_{pu} U_u`` and ``b_p = sum_u h_{pu} V_u``, where ``U`` and ``V``
equal one at the empty word,

    d_s d_t log K = sum_p K^|p| a_p b_p,
    d_t U_w = sum_{w = pu} K^|p| b_p U_u,    d_s V_w = sum_{w = pu} K^|p| a_p V_u.

Truncating by tree depth replaces ``K^|p|`` by ``K_n K_{n-1} ... K_{n-|p|+1}`` and
takes the other factors at depth ``n-|p|+1``. The quadrature is that of the native
finite-difference solver, which is recovered when the corrections vanish.

The solver only uses functions common to ``torch`` and ``jax.numpy``.
"""

import numpy as np
import torch

from .._core.data_handlers import CorrectionInputHandler, PathInputHandler
from .sig_kernel import _AUTO_GRAM_BUDGET_BYTES, _builtin_static_kernel_spec


def check_correction_method(method, static_kernel):
    """Reject solver settings that have no corrected version, and return the scale of the linear kernel."""
    if method not in ("polynomial", "finite_difference"):
        raise ValueError("method must be 'polynomial' or 'finite_difference'")
    spec = _builtin_static_kernel_spec(static_kernel)
    if spec is None or spec[0] != 0:
        raise ValueError("correction1 and correction2 are only supported for linear static kernels")
    return spec[1] ** .5


def check_corrections(corrections, paths, depth, method, static_kernel, lead_lag):
    """Validate corrections as in ``branched_sig``, using the untransformed paths.

    Returns ``None`` if both are empty. Otherwise returns two torch tensors, or ``None`` for an
    empty one, with any leading batch dimensions flattened.
    """
    result = []
    for name, correction, path in zip(("correction1", "correction2"), corrections, paths):
        if correction is None:
            result.append(None)
            continue
        if 0 not in getattr(correction, "shape", ()):
            check_correction_method(method, static_kernel)
        try:
            path_data = PathInputHandler(path, False, lead_lag, 0., "path")
            # Every level is allowed at infinite depth.
            limit = (np.shape(correction) or (0,))[-1] + 1 if method == "polynomial" else depth
            handler = CorrectionInputHandler(correction, path_data, limit)
        except (TypeError, ValueError) as error:
            raise type(error)(f"{name}: {str(error).replace('degree', 'depth')}") from None
        if not handler.length:
            result.append(None)
            continue
        value = torch.as_tensor(handler.correction)
        if value.device != torch.as_tensor(path).device:
            raise ValueError(f"{name}: correction and path must be on the same device")
        result.append(value.reshape(-1, *value.shape[-2:]) if value.ndim > 3 else value)
    return None if all(c is None for c in result) else tuple(result)


def select(correction, index):
    """Pick batch items. Corrections shared by the batch are returned unchanged."""
    return correction if correction is None or correction.ndim < 3 else correction[index]


def corrected_chunk_size(max_batch, pairs, grid_cells, corrections, dimension, itemsize, levels=1):
    """Number of pairs per chunk. ``levels`` counts the depths kept for reverse mode."""
    if max_batch != -1:
        return max_batch * max_batch
    width = dimension + max(0 if c is None else c.shape[-1] for c in corrections)
    return min(max(1, _AUTO_GRAM_BUDGET_BYTES // (8 * width * levels * grid_cells * itemsize)), max(1, pairs))


def corrected_kernel_torch(path1, path2, corrections, dimension, static_kernel, *args):
    scale = check_correction_method("finite_difference", static_kernel)
    gens = [correction_levels(torch, c, p, dimension, scale) for c, p in zip(corrections, (path1, path2))]
    return corrected_kernel(torch, *gens, *args)


def corrected_backprop_torch(derivs, path1, path2, corrections, dimension, static_kernel, *args, left, right):
    """Reverse mode through :func:`corrected_kernel_torch`. Corrections are treated as constants."""
    # Autograd needs ordinary tensors, also when the caller is in inference mode.
    with torch.inference_mode(False), torch.enable_grad():
        path1, path2, derivs = path1.detach().clone(), path2.detach().clone(), derivs.detach().clone()
        corrections = [None if c is None else c.detach().clone() for c in corrections]
        inputs = [p.requires_grad_() for p, wanted in ((path1, left), (path2, right)) if wanted]
        value = corrected_kernel_torch(path1, path2, corrections, dimension, static_kernel, *args)
        if value.requires_grad:
            grads = list(torch.autograd.grad(value, inputs, derivs.reshape(value.shape)))
        else:
            grads = [torch.zeros_like(p) for p in inputs]
    return grads.pop(0) if left else None, grads.pop(0) if right else None


def correction_levels(xp, correction, path, dimension, scale=1.):
    """Split ``correction`` into levels and embed them into the ``path`` channels.

    ``path`` has shape ``(batch, length, d)`` after any time augmentation, and
    ``dimension`` is the number of original channels. Returns arrays of shape
    ``(batch, length - 1, d**k)`` for ``k = 1, 2, ...``, the first one being the increments.
    Scaling the path by ``scale`` multiplies level ``k`` by ``scale**k``.
    """
    batch, length, d = path.shape
    levels = [(path[:, 1:] - path[:, :-1]) * scale]
    if correction is None or 0 in correction.shape:
        return levels
    correction = xp.broadcast_to(correction, (batch, length - 1, correction.shape[-1]))
    start, k = 0, 2
    while start < correction.shape[-1]:
        level = correction[..., start:start + dimension ** k]
        start += dimension ** k
        if d != dimension:
            # The appended time channel comes last and carries no correction.
            for axis in range(k):
                level = level.reshape(batch, length - 1, d ** axis, dimension, dimension ** (k - axis - 1))
                level = xp.concatenate([level, xp.zeros_like(level[..., :1, :])], axis=3)
        levels.append(level.reshape(batch, length - 1, d ** k) * scale ** k)
        k += 1
    return levels


def _integrate(xp, cells, axis):
    """Cumulative sum over cells with a leading zero."""
    first = cells[:, :1] if axis == 1 else cells[:, :, :1]
    return xp.concatenate([xp.zeros_like(first), xp.cumsum(cells, axis=axis)], axis=axis)


def _contract(xp, gen, fields, k, d, corner, left):
    """``sum_u gen_{pu} fields_u`` over ``|p| = k`` at one end of every segment."""
    value = gen[k - 1][:, :, None] if left else gen[k - 1][:, None]
    for size in range(1, len(gen) - k + 1):
        field = fields[size]
        n = field.shape[1 if left else 2] - 1
        field = field[:, corner:n + corner] if left else field[:, :, corner:n + corner]
        g = gen[k + size - 1]
        g = g.reshape(*g.shape[:2], d ** k, d ** size)
        value = value + xp.einsum("bipu,biju->bijp" if left else "bjpu,biju->bijp", g, field)
    return value


def corrected_kernel(xp, gen1, gen2, depth, dyadic_order_1, dyadic_order_2, return_grid):
    """Evaluate the kernel for paths given by :func:`correction_levels`."""
    batch, _, d = gen1[0].shape
    gen1, gen2 = ([g[:, np.arange(g.shape[1] << order) >> order] / 2 ** order for g in gen]
                  for gen, order in ((gen1, dyadic_order_1), (gen2, dyadic_order_2)))
    rows, cols = gen1[0].shape[1], gen2[0].shape[1]
    # Summing first also covers paths with a single point, which have no segments.
    k = xp.exp(xp.zeros_like(xp.broadcast_to(gen1[0].sum((1, 2))[:, None, None], (batch, rows + 1, cols + 1))))
    if depth == 0 or rows == 0 or cols == 0:
        return k if return_grid else k[:, -1, -1]

    m1, m2 = len(gen1), len(gen2)
    ends = (0, 1)
    # Fields are indexed by word length. Entry zero is unused as U = V = 1 there.
    u = [None] + [xp.zeros_like(xp.broadcast_to(k[..., None], (*k.shape, d ** size))) for size in range(1, m1)]
    v = [None] + [xp.zeros_like(xp.broadcast_to(k[..., None], (*k.shape, d ** size))) for size in range(1, m2)]
    history = []

    def at(field, c1, c2):
        """Restrict to one corner of every cell. ``None`` keeps all vertices on that axis."""
        if c1 is not None and field.shape[1] > 1:
            field = field[:, c1:rows + c1]
        if c2 is not None and field.shape[2] > 1:
            field = field[:, :, c2:cols + c2]
        return field

    for n in range(depth):
        a = [[_contract(xp, gen1, u, p, d, c, True) for c in ends] for p in range(1, m1 + 1)]
        b = [[_contract(xp, gen2, v, p, d, c, False) for c in ends] for p in range(1, m2 + 1)]
        history = [(k, u, v, a, b)] + history[:max(m1, m2) - 1]

        # products[p-1] = K_n ... K_{n-p+1}. Chains deeper than the truncation drop out.
        products = []
        for state in history:
            products.append(products[-1] * state[0] if products else state[0])

        cells = 0.
        for p in range(min(m1, m2, len(history))):
            _, _, _, a, b = history[p]
            for c1 in ends:
                for c2 in ends:
                    # A contraction without fields is constant along the other path (size-one axis).
                    left = a[p][c1] if a[p][c1].shape[2] == 1 else a[p][c1][:, :, c2:cols + c2]
                    right = b[p][c2] if b[p][c2].shape[1] == 1 else b[p][c2][:, c1:rows + c1]
                    cells = cells + .25 * at(products[p], c1, c2) * (left * right).sum(-1)

        if n == depth - 1:
            if not return_grid:
                return xp.exp(cells.sum((1, 2)))
            return xp.exp(_integrate(xp, _integrate(xp, cells, 1), 2))

        def advance(contractions, side, count, axis):
            """Integrate the fields along ``axis`` with the trapezoid rule."""
            fields = [None]
            for size in range(1, count):
                total = 0.
                for p in range(min(size, len(history), m2 if axis == 2 else m1)):
                    old = history[p]
                    for c in ends:
                        corner = (None, c) if axis == 2 else (c, None)
                        term = at(products[p], *corner)[..., None] * old[contractions][p][c]
                        if size > p + 1:
                            rest = at(old[side][size - p - 1], *corner)
                            term = (term[..., None] * rest[..., None, :]).reshape(*term.shape[:3], d ** size)
                        total = total + .5 * term
                fields.append(_integrate(xp, total, axis))
            return fields

        u, v = advance(4, 1, m1, 2), advance(3, 2, m2, 1)
        k = xp.exp(_integrate(xp, _integrate(xp, cells, 1), 2))
