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

"""Infinite-depth branched signature kernel on scaled paths.

Each path is dilated by one scale ``a``, which solves ``max_s K(a x, a x)(s, s) = 4 - 3 a**2`` over the path
vertices. :class:`ClosedFormPairs` solves every cell in closed form. :class:`CorrectedPairs` handles
per-segment corrections of level ``k``, which scale by ``a**k``, and solves every cell by polynomials.
The equations are in ``siglib/shared/branched_polynomial.h`` and ``branched_polynomial_corrected.h``.
"""

from types import SimpleNamespace

import numpy as np
import torch

from ._branched_correction import check_correction_method, correction_levels
from ..load_siglib import (
    CPSIG_BRANCHED_SIG_KERNEL_POLY,
    CPSIG_BRANCHED_SIG_KERNEL_POLY_BACKPROP,
    CPSIG_BRANCHED_SIG_KERNEL_POLY_CORRECTED,
    CPSIG_BRANCHED_SIG_KERNEL_POLY_CORRECTED_BACKPROP,
    CPSIG_BRANCHED_SIG_KERNEL_POLY_CORRECTED_SCALE,
    CPSIG_BRANCHED_SIG_KERNEL_POLY_PATHS,
    CPSIG_BRANCHED_SIG_KERNEL_POLY_PATHS_BACKPROP,
    CPSIG_BRANCHED_SIG_KERNEL_POLY_SCALE,
    CUSIG_BRANCHED_SIG_KERNEL_POLY,
    CUSIG_BRANCHED_SIG_KERNEL_POLY_BACKPROP,
    CUSIG_BRANCHED_SIG_KERNEL_POLY_CORRECTED,
    CUSIG_BRANCHED_SIG_KERNEL_POLY_CORRECTED_BACKPROP,
    CUSIG_BRANCHED_SIG_KERNEL_POLY_CORRECTED_SCALE,
    CUSIG_BRANCHED_SIG_KERNEL_POLY_SCALE,
    CUSIG_BRANCHED_SIG_KERNEL_POLY_SCALE_LINEAR,
)
from .._core.error_codes import err_msg
from .sig_kernel import (
    _AUTO_GRAM_BUDGET_BYTES,
    _array_ptr,
    _auto_gram_chunk_size,
    _builtin_static_kernel_spec,
    _validate_gram_tensor,
)
from .static_kernels import Context, LinearKernel, RBFKernel, StaticKernel


def correction_level_count(length, dimension):
    """Highest level of a correction with ``length`` entries."""
    level = 1
    while length > 0:
        level += 1
        length -= dimension ** level
    return level


def join_levels(xp, levels, count):
    """Concatenate the output of :func:`correction_levels`, padded with zeros to ``count`` levels."""
    d = levels[0].shape[-1]
    missing = sum(d ** k for k in range(len(levels) + 1, count + 1))
    if missing:
        levels = [*levels, xp.zeros_like(xp.broadcast_to(levels[0][..., :1], (*levels[0].shape[:-1], missing)))]
    return xp.concatenate(levels, -1)


def word_lengths(dimension, count):
    return [k for k in range(1, count + 1) for _ in range(dimension ** k)]


def branched_increment_gram(static_kernel, path1, path2):
    """Evaluate and validate a static kernel, keeping its context for backward."""
    if static_kernel is None:
        static_kernel = LinearKernel()
    elif not isinstance(static_kernel, StaticKernel):
        raise ValueError("kernel must be a child class of pysiglib.StaticKernel")
    ctx = Context()
    expected = SimpleNamespace(dtype=str(path1.dtype)[6:], torch_device=path1.device,
                               batch_size=len(path1), length=(path1.shape[1], path2.shape[1]))
    return static_kernel, ctx, _validate_gram_tensor(static_kernel(ctx, path1, path2), expected)


def scaled_pairs(path1, path2, same, corrections, channels, static_kernel, order, n_jobs=1, max_batch=-1, fits=None):
    """Prepare transformed batches of shape ``(batch, length, d)``, with ``channels`` untransformed channels.

    ``same`` marks two identical inputs, and ``fits`` reuses the scales of an earlier call.
    """
    paths = path1, path1 if same else path2
    if corrections is None:
        return ClosedFormPairs(paths, static_kernel, n_jobs, max_batch, fits)
    corrections = corrections[0], corrections[0] if same else corrections[1]
    return CorrectedPairs(paths, corrections, channels, static_kernel, order, n_jobs, max_batch, fits)


class _ScaledPairs:
    """Evaluate and differentiate the scaled kernel for pairs of paths.

    Pairs are given by ``index = (i, j)``, the positions of their paths in the two batches. Without an
    index, the batches are paired item by item. ``fits`` holds the scale and the active prefix of every
    path, as columns.

    Subclasses define ``_fit``, ``_solve``, ``_backward``, ``_zeros``, ``_finish`` and ``_chunk_size``.
    """

    def __init__(self, paths, same, static_kernel, n_jobs, max_batch, fits):
        self.paths, self.same, self.static_kernel = paths, same, static_kernel
        self.n_jobs, self.max_batch = n_jobs, max_batch
        self.dimension = paths[0].shape[-1]
        if not fits:
            first = self._fit(0)
            fits = first, first if same else self._fit(1)
        self.fits = fits

    def _call(self, cpu, cuda, *args):
        """Run a native function. On CUDA it uses and synchronizes the caller's stream."""
        device, dtype = self.paths[0].device, str(self.solver_dtype)[6:]
        args = [_array_ptr(a, dtype) if isinstance(a, torch.Tensor) else a for a in args]
        if device.type == "cpu":
            error = cpu[dtype](*args, self.n_jobs)
        else:
            with torch.cuda.device(device):
                error = cuda[dtype](*args, torch.cuda.current_stream().cuda_stream)
        if error:
            raise ValueError("Error in the branched polynomial kernel: " + err_msg(error, device.type))

    def _split(self, index, grid):
        """Yield chunks of pairs, as positions in the output and in both batches."""
        if index is None:
            yield slice(None), (slice(None), slice(None))
            return
        size = self._chunk_size((0, 1), grid) if self.max_batch == -1 else self.max_batch ** 2
        for start in range(0, len(index[0]), size):
            chunk = slice(start, start + size)
            yield chunk, (index[0][chunk], index[1][chunk])

    def _self_chunks(self, side):
        size = self._chunk_size((side, side), True, fit=True)
        if self.max_batch != -1:
            size = min(size, self.max_batch)
        for start in range(0, len(self.paths[side]), size):
            yield slice(start, start + size)

    def kernel_chunks(self, grid, index):
        """Yield chunks of the pairs with their kernel values."""
        for chunk, pair in self._split(index, grid):
            yield chunk, self._solve(pair, (0, 1), grid)

    def kernel(self, grid, state=None):
        """Kernel values of the paired batches. ``state`` optionally keeps the solution for backward."""
        return self._solve((slice(None),) * 2, (0, 1), grid, state)

    def diagonals(self):
        """Self-kernels of the paths on both sides."""
        first = self._solve((slice(None),) * 2, (0, 0), False)
        return first, first if self.same else self._solve((slice(None),) * 2, (1, 1), False)

    def backprop(self, derivs, grid, wanted, index=None, state=None):
        """Pull ``derivs`` back to both paths, treating corrections as constants."""
        sides = [s for s in (0, 1) if wanted[s]]
        if index is None:
            totals, pulls = self._backward(derivs, (slice(None),) * 2, (0, 1), grid, wanted, state)
        else:
            totals = [self._zeros(s) if wanted[s] else None for s in (0, 1)]
            pulls = [None if t is None else t.new_zeros(len(t)) for t in totals]
            for chunk, pair in self._split(index, grid):
                grads, pull = self._backward(derivs[chunk], pair, (0, 1), grid, wanted)
                for s in sides:
                    totals[s].index_add_(0, pair[s], grads[s].to(totals[s].dtype))
                    pulls[s].index_add_(0, pair[s], pull[s])
        result = [None, None]
        for s in sides:
            self._add_scale_gradient(s, totals[s], pulls[s])
            result[s] = self._finish(s, totals[s])
        return result

    def _add_scale_gradient(self, side, total, pull):
        """Differentiate ``K_active(a x, a x) + 3 a**2 = 4``, with ``pull = dL/dlog(a)``."""
        length = self.paths[side].shape[1]
        if length < 2:
            return
        for chunk in self._self_chunks(side):
            a, active = self.fits[side][chunk].unbind(1)
            seed = a.new_zeros(len(a), length, length)
            seed.diagonal(dim1=1, dim2=2).scatter_(1, active.long()[:, None], 1.)
            grads, pulls = self._backward(seed, (chunk, chunk), (side, side), True, (True, True))
            total[chunk] -= (pull[chunk] / (sum(pulls) + 6 * a * a))[:, None, None] * sum(grads)


class ClosedFormPairs(_ScaledPairs):
    """The kernel without corrections, for any static kernel. Calculations keep the dtype of the paths."""

    def __init__(self, paths, static_kernel, n_jobs=1, max_batch=-1, fits=None):
        same = paths[0] is paths[1]
        self.solver_dtype = paths[0].dtype
        first = self._condition(paths[0], static_kernel)
        paths, self.units = zip(first, first if same else self._condition(paths[1], static_kernel))
        super().__init__(paths, same, static_kernel, n_jobs, max_batch, fits)

    @staticmethod
    def _condition(path, static_kernel):
        """Protect linear products from overflow using a power-of-two change of units.

        Only rescale when an increment exceeds 2**21 (float) or 2**41 (double).
        The first-level bound then makes 3*a² negligible even in the new units,
        so the soft target rounds to 4 in the input dtype either way.
        """
        spec = _builtin_static_kernel_spec(static_kernel)
        if spec is None or spec[0] != 0 or spec[1] == 0 or path.shape[1] < 2:
            return path, None
        # Halving first also covers opposite endpoints close to the dtype limit.
        size = torch.diff(path * .5, dim=1).abs().amax((1, 2), keepdim=True)
        keep = 20 if path.dtype == torch.float32 else 40
        exponent = torch.log2(size.clamp_min(1)).floor() + np.floor(np.log2(spec[1]) / 2)
        divisor = torch.exp2((exponent - keep).clamp_min(0))
        return path / divisor, divisor

    def _fused_spec(self, sides):
        """Built-in static kernel that the CPU solver evaluates itself, if this is faster than a Gram matrix."""
        spec = _builtin_static_kernel_spec(self.static_kernel)
        if spec is None or self.paths[0].is_cuda or self.dimension > 8:
            return None
        segments = max(self.paths[s].shape[1] for s in sides) - 1
        if self.solver_dtype == torch.float32 and segments > 32 and (spec[0] == 1 or self.dimension > 4):
            return None
        return spec

    def _chunk_size(self, sides, grid, fit=False):
        lengths = [self.paths[s].shape[1] for s in sides]
        # Fused pairs gather two paths instead of the increments.
        shape = lengths if fit or self._fused_spec(sides) is None else (sum(lengths) + 1, self.dimension + 1)
        return _auto_gram_chunk_size(-1, *(len(self.paths[s]) for s in sides), *lengths, *shape,
                                     str(self.solver_dtype)[6:], grid)

    def _fit(self, side):
        """Fit one scale per path in feature space, before forming any cross pairs."""
        path = self.paths[side]
        fit = path.new_empty(len(path), 2)
        spec = _builtin_static_kernel_spec(self.static_kernel)
        if path.is_cuda and spec is not None and spec[0] == 0 and self.dimension <= 8:
            increments = torch.diff(path, dim=1)
            if spec[1] != 1.:
                increments.mul_(spec[1] ** .5)
            self._call(None, CUSIG_BRANCHED_SIG_KERNEL_POLY_SCALE_LINEAR, increments, fit, *increments.shape)
            return fit
        for chunk in self._self_chunks(side):
            x = path[chunk]
            if type(self.static_kernel) is RBFKernel:  # which loses precision far from the origin
                x = x - x[:, :1]
            _, _, gram = branched_increment_gram(self.static_kernel, x, x)
            self._call(CPSIG_BRANCHED_SIG_KERNEL_POLY_SCALE, CUSIG_BRANCHED_SIG_KERNEL_POLY_SCALE,
                       gram, fit[chunk], len(x), gram.shape[-1])
        return fit

    def _gather(self, pair, sides, grid):
        """Paths of the pairs, the products of their scales, and the sizes passed to the solver."""
        x = self.paths[sides[0]][pair[0]]
        # Static kernels may treat a path paired with itself separately.
        itself = self.paths[sides[0]] is self.paths[sides[1]] and pair[0] is pair[1]
        y = x if itself else self.paths[sides[1]][pair[1]]
        a, b = [self.fits[s][i, 0] for s, i in zip(sides, pair)]
        if type(self.static_kernel) is RBFKernel:
            x, y = x - x[:, :1], y - x[:, :1]
        return x, y, a * b, (len(x), self.dimension, x.shape[1], y.shape[1], grid)

    def _solve(self, pair, sides, grid, state=None):
        x, y, gain, sizes = self._gather(pair, sides, grid)
        out = x.new_empty(len(x), x.shape[1], y.shape[1]) if grid else x.new_empty(len(x))
        spec = self._fused_spec(sides)
        if spec is not None:
            self._call(CPSIG_BRANCHED_SIG_KERNEL_POLY_PATHS, None, x, y, out, state, *sizes, *spec, gain)
        else:
            _, _, gram = branched_increment_gram(self.static_kernel, x, y)
            self._call(CPSIG_BRANCHED_SIG_KERNEL_POLY, CUSIG_BRANCHED_SIG_KERNEL_POLY,
                       gram * gain[:, None, None], out, state, *sizes)
        return out

    def _backward(self, derivs, pair, sides, grid, wanted, state=None):
        """Derivatives with respect to the paths and the logarithms of their scales."""
        x, y, gain, sizes = self._gather(pair, sides, grid)
        derivs, spec = derivs.contiguous(), self._fused_spec(sides)
        if spec is not None:
            grads = [torch.empty_like(p) if w else None for p, w in zip((x, y), wanted)]
            pull = torch.empty_like(gain)
            self._call(CPSIG_BRANCHED_SIG_KERNEL_POLY_PATHS_BACKPROP, None,
                       x, y, derivs, state, *grads, *sizes, *spec, gain, pull)
        else:
            kernel, ctx, gram = branched_increment_gram(self.static_kernel, x, y)
            gram = gram * gain[:, None, None]
            h = torch.empty_like(gram)
            self._call(CPSIG_BRANCHED_SIG_KERNEL_POLY_BACKPROP, CUSIG_BRANCHED_SIG_KERNEL_POLY_BACKPROP,
                       gram, h, derivs, state, *sizes)
            pull = (h * gram).sum((1, 2))
            h = h * gain[:, None, None]
            grads = [grad(ctx, h) if w else None for grad, w in zip((kernel.grad_x, kernel.grad_y), wanted)]
        return grads, (pull, pull)

    def _zeros(self, side):
        return torch.zeros_like(self.paths[side])

    def _finish(self, side, total):
        return total if self.units[side] is None else total / self.units[side]


class CorrectedPairs(_ScaledPairs):
    """The kernel with corrections, for linear static kernels. Calculations are in float64."""

    solver_dtype = torch.float64

    def __init__(self, paths, corrections, channels, static_kernel, order, n_jobs=1, max_batch=-1, fits=None):
        same = paths[0] is paths[1] and corrections[0] is corrections[1]
        self.scale = check_correction_method("polynomial", static_kernel)
        self.order, self.dtype = order, paths[0].dtype
        self.levels = max(correction_level_count(0 if c is None else c.shape[-1], channels) for c in corrections)
        self.lengths = torch.tensor(word_lengths(paths[0].shape[-1], self.levels), device=paths[0].device)
        first = self._generators(paths[0], corrections[0], channels)
        self.generators = first, first if same else self._generators(paths[1], corrections[1], channels)
        super().__init__(paths, same, static_kernel, n_jobs, max_batch, fits and [f.double() for f in fits])

    def _generators(self, path, correction, channels):
        correction = None if correction is None else correction.detach().double()
        levels = correction_levels(torch, correction, path.detach().double(), channels, self.scale)
        return join_levels(torch, levels, self.levels)

    def _chunk_size(self, sides, grid, fit=False):
        """Bound the size of the gathered generators. The solver bounds its own workspace."""
        lengths = [self.paths[s].shape[1] for s in sides]
        return max(1, _AUTO_GRAM_BUDGET_BYTES // (
            16 * len(self.lengths) * sum(lengths) + 16 * grid * lengths[0] * lengths[1]))

    def _fit(self, side):
        gen = self.generators[side].contiguous()
        fit = gen.new_empty(len(gen), 2)
        self._call(CPSIG_BRANCHED_SIG_KERNEL_POLY_CORRECTED_SCALE, CUSIG_BRANCHED_SIG_KERNEL_POLY_CORRECTED_SCALE,
                   gen, fit, len(gen), gen.shape[1], self.dimension, self.levels, self.order)
        return fit

    def _gather(self, pair, sides, grid):
        """Generators of the scaled paths, and the sizes passed to the solver."""
        gens = [(self.generators[s][i] * (self.fits[s][i, :1] ** self.lengths)[:, None]).contiguous()
                for s, i in zip(sides, pair)]
        sizes = len(gens[0]), self.dimension, self.levels, *(g.shape[1] for g in gens), self.order, grid
        return gens, sizes

    def _solve(self, pair, sides, grid, state=None):
        gens, sizes = self._gather(pair, sides, grid)
        out = gens[0].new_empty((len(gens[0]), *(g.shape[1] + 1 for g in gens)) if grid else len(gens[0]))
        self._call(CPSIG_BRANCHED_SIG_KERNEL_POLY_CORRECTED, CUSIG_BRANCHED_SIG_KERNEL_POLY_CORRECTED,
                   *gens, out, *sizes)
        return out.to(self.dtype)

    def _backward(self, derivs, pair, sides, grid, wanted, state=None):
        """Derivatives with respect to the scaled increments and the logarithms of the scales."""
        gens, sizes = self._gather(pair, sides, grid)
        grads = [g.new_empty(*g.shape[:2], self.dimension) if w else None for g, w in zip(gens, wanted)]
        pulls = [g.new_empty(len(g)) if w else None for g, w in zip(gens, wanted)]
        self._call(CPSIG_BRANCHED_SIG_KERNEL_POLY_CORRECTED_BACKPROP, CUSIG_BRANCHED_SIG_KERNEL_POLY_CORRECTED_BACKPROP,
                   *gens, derivs.double().contiguous(), *grads, *pulls, *sizes)
        return grads, pulls

    def _zeros(self, side):
        gen = self.generators[side]
        return gen.new_zeros(*gen.shape[:2], self.dimension)

    def _finish(self, side, total):
        increments = total * (self.scale * self.fits[side][:, 0, None, None])
        grad = torch.zeros_like(self.paths[side], dtype=torch.float64)
        grad[:, 1:] += increments
        grad[:, :-1] -= increments
        return grad.to(self.dtype)
