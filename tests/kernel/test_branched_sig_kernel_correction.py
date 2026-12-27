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

"""Corrected branched kernels against inner products of corrected branched signatures."""
from collections import Counter
from math import factorial

import numpy as np
import pytest
import torch

import pysiglib as ps
from pysiglib.kernels._branched_correction import corrected_kernel, correction_levels
from pysiglib.kernels._branched_polynomial import CorrectedPairs
import pysiglib.torch_api as pt
from conftest import DEVICES

FD = dict(method="finite_difference")
POLYNOMIAL = dict(method="polynomial")


def width(d, level):
    return sum(d ** k for k in range(2, level + 1))


def sample(rng, batch, segments, d, level, h):
    """Path and correction whose words of length k have size h**k."""
    path = np.concatenate([np.zeros((*batch, 1, d)), h * rng.normal(size=(*batch, segments, d)).cumsum(-2)], -2)
    if level < 2:
        return path, None
    levels = [h ** k * rng.normal(size=(*batch, segments, d ** k)) for k in range(2, level + 1)]
    return path, np.concatenate(levels, -1)


def symmetry(tree):
    return np.prod([factorial(m) * symmetry(c) ** m for c, m in Counter(tree[:-1]).items()], initial=1.)


def tree_depth(tree):
    return 1 + max(map(tree_depth, tree[:-1]), default=0)


def signature_kernel(x, y, cx, cy, depth, degree, **options):
    d = x.shape[-1] + options.get("time_aug", False)
    ps.prepare_branched_sig(d, degree, device="cpu")
    trees = ps.trees(d, degree)
    weights = np.array([(tree_depth(t) <= depth) / symmetry(t) for t in trees])
    left = ps.branched_sig(x, degree, correction=cx, **options)
    right = ps.branched_sig(y, degree, correction=cy, **options)
    return np.exp((weights * left * right).sum(-1))


def extrapolate(evaluate, orders=(2, 3, 4, 5)):
    """Remove the even powers of the step size from the trapezoid quadrature."""
    values = [evaluate(order) for order in orders]
    for k in range(1, len(values)):
        values = [(4 ** k * fine - coarse) / (4 ** k - 1) for coarse, fine in zip(values, values[1:])]
    return values[0]


def tensors(*arrays, device="cpu", dtype=torch.float64):
    return [None if a is None else torch.tensor(a, device=device, dtype=dtype) for a in arrays]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("levels", [(2, 2), (2, 1), (1, 3), (3, 3), (2, 4)])
@pytest.mark.parametrize("depth", [4, 6])
def test_matches_corrected_signatures(device, levels, depth):
    rng = np.random.default_rng(71)
    x, cx = sample(rng, (), 3, 2, levels[0], .06)
    y, cy = sample(rng, (), 2, 2, levels[1], .06)
    expected = signature_kernel(x, y, cx, cy, depth, 6)
    a, b, ca, cb = tensors(x, y, cx, cy, device=device)
    actual = extrapolate(lambda order: ps.branched_sig_kernel(
        a, b, depth, order, correction1=ca, correction2=cb, **FD).item())
    # Omitted trees contribute O(h**14).
    assert abs(actual - expected) < 1e-9
    uncorrected = signature_kernel(x, y, None, None, depth, 6)
    assert abs(uncorrected - expected) > 1e-6


@pytest.mark.parametrize("depth", [2, 3])
def test_low_depth_truncation(depth):
    rng = np.random.default_rng(72)
    x, cx = sample(rng, (), 3, 2, 2, .06)
    y, cy = sample(rng, (), 2, 2, 2, .06)
    expected = signature_kernel(x, y, cx, cy, depth, 6)
    actual = extrapolate(lambda order: ps.branched_sig_kernel(
        x, y, depth, order, correction1=cx, correction2=cy, **FD))
    assert abs(actual - expected) < 1e-9


def test_time_augmentation():
    rng = np.random.default_rng(73)
    x, cx = sample(rng, (), 3, 2, 3, .05)
    y, cy = sample(rng, (), 2, 2, 2, .05)
    options = dict(time_aug=True, end_time=.1)
    expected = signature_kernel(x, y, cx, cy, 5, 5, **options)
    actual = extrapolate(lambda order: ps.branched_sig_kernel(
        x, y, 5, order, correction1=cx, correction2=cy, **options, **FD))
    assert abs(actual - expected) < 1e-8


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("order", [0, (1, 2)])
def test_zero_correction_recovers_native_solver(device, dtype, grid, order):
    rng = np.random.default_rng(74)
    x, _ = sample(rng, (3,), 5, 2, 1, .3)
    y, _ = sample(rng, (3,), 4, 2, 1, .3)
    x, y = tensors(x, y, device=device, dtype=dtype)
    for depth in (2, 5):
        expected = ps.branched_sig_kernel(x, y, depth, order, return_grid=grid, **FD)
        zero = x.new_zeros(width(2, 2))
        actual = ps.branched_sig_kernel(
            x, y, depth, order, return_grid=grid, correction1=zero, correction2=zero, **FD)
        torch.testing.assert_close(actual, expected, rtol=1e-5 if dtype == torch.float32 else 1e-12, atol=0)
        empty = ps.branched_sig_kernel(x, y, depth, order, return_grid=grid, correction1=x.new_empty(0), **FD)
        assert torch.equal(empty, ps.branched_sig_kernel(x, y, depth, order, return_grid=grid, **FD))


def test_shapes_shared_with_branched_sig():
    rng = np.random.default_rng(75)
    x, _ = sample(rng, (2, 3), 4, 2, 1, .3)
    y, cy = sample(rng, (2, 3), 3, 2, 2, .3)
    c = .1 * rng.normal(size=4)
    options = dict(correction2=cy, **FD)
    expected = ps.branched_sig_kernel(x, y, 3, 1, correction1=np.broadcast_to(c, (2, 3, 4, 4)).copy(), **options)
    assert expected.shape == (2, 3)
    for same in (c, np.broadcast_to(c, (4, 4)).copy()):
        np.testing.assert_allclose(ps.branched_sig_kernel(
            x, y, 3, 1, correction1=same, **options), expected, rtol=1e-13)
    single = ps.branched_sig_kernel(x[1, 2], y[1, 2], 3, 1, correction1=c, correction2=cy[1, 2], **FD)
    np.testing.assert_allclose(single, expected[1, 2], rtol=1e-13)
    # A one-point path has no segments to correct.
    assert ps.branched_sig_kernel(x[0, 0, :1], y[0, 0], 3, 1, correction1=c, **FD) == 1.


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("max_batch", [-1, 2])
def test_gram(device, grid, max_batch):
    rng = np.random.default_rng(76)
    x, cx = sample(rng, (3,), 4, 2, 2, .15)
    y, cy = sample(rng, (2, 2), 3, 2, 3, .15)
    x, y, cx, cy = tensors(x, y, cx, cy, device=device)
    options = dict(return_grid=grid, **FD)
    gram = ps.branched_sig_kernel_gram(x, y, 3, (1, 0), correction1=cx, correction2=cy, max_batch=max_batch, **options)
    for i in range(3):
        for j in np.ndindex(2, 2):
            expected = ps.branched_sig_kernel(x[i], y[j], 3, (1, 0), correction1=cx[i], correction2=cy[j], **options)
            torch.testing.assert_close(gram[(i, *j)], expected, rtol=1e-12, atol=1e-13)
    same = ps.branched_sig_kernel_gram(x, x, 3, 1, correction1=cx, correction2=cx, max_batch=max_batch, **options)
    full = ps.branched_sig_kernel_gram(x, x.clone(), 3, 1, correction1=cx, correction2=cx.clone(), **options)
    torch.testing.assert_close(same, full, rtol=1e-12, atol=1e-13)
    # The same paths under different lifts do not give a symmetric matrix.
    mixed = ps.branched_sig_kernel_gram(x, x, 3, 1, correction1=cx, max_batch=max_batch, **options)
    torch.testing.assert_close(mixed[0, 1], ps.branched_sig_kernel(x[0], x[1], 3, 1, correction1=cx[0], **options),
                               rtol=1e-12, atol=1e-13)


GRADIENT_OPTIONS = [dict(), dict(return_grid=True), dict(normalize=True), dict(time_aug=True)]


def gradient_inputs(device="cpu"):
    rng = np.random.default_rng(77)
    x, cx = sample(rng, (2,), 3, 2, 3, .15)
    y, cy = sample(rng, (2,), 2, 2, 2, .15)
    x, y, cx, cy = tensors(x, y, cx, cy, device=device)
    return x.requires_grad_(), y.requires_grad_(), cx, cy


@pytest.mark.parametrize("extra", GRADIENT_OPTIONS)
@pytest.mark.parametrize("function", [pt.branched_sig_kernel, pt.branched_sig_kernel_gram])
def test_gradients(function, extra):
    x, y, cx, cy = gradient_inputs()
    options = dict(correction1=cx, correction2=cy, **extra, **FD)
    if function is pt.branched_sig_kernel_gram:
        options["max_batch"] = 1
    assert torch.autograd.gradcheck(lambda a, b: function(a, b, 3, (1, 0), **options), (x, y), atol=1e-7)


def test_self_gram_gradient():
    x, _, cx, _ = gradient_inputs()
    assert torch.autograd.gradcheck(lambda a: pt.branched_sig_kernel_gram(
        a, a, 3, 1, correction1=cx, correction2=cx, normalize=True, **FD), (x,), atol=1e-7)


@pytest.mark.skipif(len(DEVICES) == 1, reason="requires CUDA")
@pytest.mark.parametrize("extra", GRADIENT_OPTIONS)
@pytest.mark.parametrize("function", [pt.branched_sig_kernel, pt.branched_sig_kernel_gram])
def test_cuda_gradients_match_cpu(function, extra):
    results = []
    for device in ("cpu", "cuda"):
        x, y, cx, cy = gradient_inputs(device)
        value = function(x, y, 3, (1, 0), correction1=cx, correction2=cy, **extra, **FD)
        seed = torch.linspace(-1, 2, value.numel(), dtype=value.dtype, device=device).reshape(value.shape)
        results.append([t.cpu() for t in (value.detach(), *torch.autograd.grad(value, (x, y), seed))])
    for a, b in zip(*results):
        torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("device", DEVICES)
def test_backprop_options(device):
    x, y, cx, cy = [t.detach() for t in gradient_inputs(device)]
    options = dict(correction1=cx, correction2=cy, **FD)
    left, right = ps.branched_sig_kernel_backprop(x.new_ones(2), x, y, 3, 1, right_deriv=True, **options)
    with torch.inference_mode():
        only, none = ps.branched_sig_kernel_backprop(x.new_ones(2), x.clone(), y.clone(), 3, 1, **options)
    assert none is None
    torch.testing.assert_close(only, left)
    # NumPy inputs with extra batch dimensions.
    a, b, ca, cb = [t.cpu().numpy()[None] for t in (x, y, cx, cy)]
    got = ps.branched_sig_kernel_backprop(
        np.ones((1, 2)), a, b, 3, 1, right_deriv=True, correction1=ca, correction2=cb, **FD)
    for actual, expected in zip(got, (left, right)):
        np.testing.assert_allclose(actual[0], expected.cpu().numpy(), rtol=1e-10, atol=1e-13)
    with pytest.raises(ValueError, match="k_stack"):
        ps.branched_sig_kernel_backprop(x.new_ones(2), x, y, 3, 1, k_stack=x, **options)


def test_levels_cannot_exceed_depth():
    # Depth one sees single nodes only, so a level-two chain is rejected rather than silently dropped.
    x, y = np.random.default_rng(78).normal(size=(2, 4, 2))
    with pytest.raises(ValueError, match="depth < 2"):
        ps.branched_sig_kernel(x, y, 1, 0, correction1=np.ones(4), **FD)


def test_scaled_linear_kernel():
    rng = np.random.default_rng(79)
    x, cx = sample(rng, (), 4, 2, 3, .4)
    y, cy = sample(rng, (), 3, 2, 2, .4)
    s = .7
    powers = np.concatenate([np.full(4, s ** 2), np.full(8, s ** 3)])
    expected = ps.branched_sig_kernel(s * x, s * y, 4, 1, correction1=powers * cx, correction2=s ** 2 * cy, **FD)
    actual = ps.branched_sig_kernel(
        x, y, 4, 1, correction1=cx, correction2=cy, static_kernel=ps.ScaledLinearKernel(s), **FD)
    np.testing.assert_allclose(actual, expected, rtol=1e-13)


@pytest.mark.parametrize("options,match", [
    (dict(static_kernel=ps.RBFKernel(1.), **POLYNOMIAL), "linear static kernels"),
    (dict(lead_lag=True, **POLYNOMIAL), "lead_lag"),
    (dict(depth=3, **POLYNOMIAL), "omit depth"),
    (dict(depth=3, dyadic_order=0, static_kernel=ps.RBFKernel(1.), **FD), "linear static kernels"),
    (dict(depth=3, dyadic_order=0, lead_lag=True, **FD), "lead_lag"),
])
def test_unsupported_options(options, match):
    x, y = np.random.default_rng(80).normal(size=(2, 4, 2))
    for function, paths in ((ps.branched_sig_kernel, (x, y)), (ps.branched_sig_kernel_gram, (x[None], y[None]))):
        with pytest.raises(ValueError, match=match):
            function(*paths, correction1=np.ones(4), **options)


@pytest.mark.parametrize("correction,error", [
    (np.array(1.), "correction shape"), (np.ones((2, 4)), "correction shape"), (np.ones(5), "correction length"),
    (np.ones(4, dtype=np.float32), "same dtype"), (torch.ones(4, dtype=torch.float64), "same array type"),
])
def test_invalid_corrections(correction, error):
    x, y = np.random.default_rng(81).normal(size=(2, 4, 2))
    with pytest.raises(ValueError, match=f"correction2: .*{error}"):
        ps.branched_sig_kernel(x, y, 3, 0, correction2=correction, **FD)


@pytest.mark.parametrize("api", ["numpy", "torch", "jax"])
def test_metrics(api):
    rng = np.random.default_rng(82)
    x, cx = sample(rng, (4,), 4, 2, 2, .15)
    y, cy = sample(rng, (3,), 4, 2, 2, .15)

    def gram(a, b, ca, cb):
        return ps.branched_sig_kernel_gram(a, b, 3, 1, correction1=ca, correction2=cb, **FD)

    xx, xy, yy = gram(x, x, cx, cx), gram(x, y, cx, cy), gram(y, y, cy, cy)
    xx_mean = (xx.sum() - np.trace(xx)) / 12
    score = xx_mean - 2 * xy.mean(0)
    mmd = xx_mean - 2 * xy.mean() + (yy.sum() - np.trace(yy)) / 6
    module, args = ps, (x, y, cx, cy)
    if api == "torch":
        module, args = pt, tensors(*args)
    elif api == "jax":
        jax = pytest.importorskip("jax")
        jax.config.update("jax_enable_x64", True)
        module, args = pytest.importorskip("pysiglib.jax_api"), [jax.numpy.asarray(a) for a in args]
    options = dict(correction1=args[2], correction2=args[3], **FD)
    np.testing.assert_allclose(module.branched_sig_score(*args[:2], 3, 1, **options), score, rtol=1e-11)
    np.testing.assert_allclose(
        module.expected_branched_sig_score(*args[:2], 3, 1, **options), [score.mean()], rtol=1e-11)
    np.testing.assert_allclose(module.branched_sig_mmd(*args[:2], 3, 1, **options), mmd, rtol=1e-10)


def jax_api():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    return jax, pytest.importorskip("pysiglib.jax_api")


def jax_inputs():
    rng = np.random.default_rng(83)
    return *sample(rng, (2,), 4, 2, 3, .15), *sample(rng, (2,), 3, 2, 2, .15)


@pytest.mark.parametrize("name", ["branched_sig_kernel", "branched_sig_kernel_gram"])
@pytest.mark.parametrize("case", ["both", "left", "right", "grid", "normalize", "time", "scaled"])
def test_jax_values(name, case):
    jax, pj = jax_api()
    x, cx, y, cy = jax_inputs()
    options = dict(correction1=None if case == "right" else cx, correction2=None if case == "left" else cy[0, 0], **FD)
    options.update({"grid": dict(return_grid=True), "normalize": dict(normalize=True),
                    "time": dict(time_aug=True, normalize=True)}.get(case, {}))
    base, other = dict(options), dict(options)
    if case == "scaled":
        base["static_kernel"], other["static_kernel"] = ps.ScaledLinearKernel(.7), pj.ScaledLinearKernel(.7)
    actual = jax.jit(lambda a, b: getattr(pj, name)(a, b, 3, (1, 0), **other))(x, y)
    np.testing.assert_allclose(actual, getattr(ps, name)(x, y, 3, (1, 0), **base), rtol=1e-12)


def test_jax_gradient_and_errors():
    jax, pj = jax_api()
    x, cx, y, cy = jax_inputs()
    weights = np.array([.7, -1.3])
    options = dict(correction1=cx, correction2=cy, **FD)
    got = jax.grad(lambda a, b: (weights * pj.branched_sig_kernel(a, b, 3, 1, **options)).sum(), (0, 1))(
        jax.numpy.asarray(x), jax.numpy.asarray(y))
    expected = ps.branched_sig_kernel_backprop(weights, x, y, 3, 1, right_deriv=True, **options)
    for a, b in zip(got, expected):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-13)
    with pytest.raises(ValueError, match="omit depth"):
        pj.branched_sig_kernel(x, y, 3, correction1=cx, method="polynomial")
    with pytest.raises(ValueError, match="correction1: correction shape"):
        pj.branched_sig_kernel(x, y, 3, 0, correction1=np.ones((7, 4)), **FD)


# Infinite depth, method="polynomial"

def brownian(rng, batch, segments, d=2, size=1.):
    """Brownian path on [0, 1] with covariance ``size**2`` and its Ito correction."""
    steps = size / segments ** .5 * rng.normal(size=(*batch, segments, d))
    path = np.concatenate([np.zeros((*batch, 1, d)), steps.cumsum(-2)], -2)
    return path, -.5 * size ** 2 / segments * np.eye(d).reshape(-1)


def dilate(a, path, correction, d=2):
    if correction is None:
        return a * path, None
    powers, k = [], 2
    while sum(map(len, powers)) < correction.shape[-1]:
        powers.append(np.full(d ** k, a ** k))
        k += 1
    return a * path, np.concatenate(powers) * correction


def signature_scale(path, correction):
    """Solve for the scale from signature coefficients alone."""
    def excess(a):
        x, c = dilate(a, path, correction)
        ends = range(2, len(path) + 1)
        cut = {n: None if c is None else c[:n - 1] for n in ends}
        best = max(signature_kernel(x[:n], x[:n], cut[n], cut[n], 6, 6) for n in ends)
        return best + 3 * a * a - 4
    lo, hi = .5, 1.
    for _ in range(40):
        middle = .5 * (lo + hi)
        lo, hi = (middle, hi) if excess(middle) < 0 else (lo, middle)
    return lo


@pytest.mark.parametrize("levels", [(2, 2), (2, 1), (3, 3), (2, 4)])
def test_polynomial_matches_corrected_signatures(levels):
    rng = np.random.default_rng(91)
    x, cx = sample(rng, (), 3, 2, levels[0], .06)
    y, cy = sample(rng, (), 2, 2, levels[1], .06)
    expected = signature_kernel(*[v for pair in zip(
        dilate(signature_scale(x, cx), x, cx), dilate(signature_scale(y, cy), y, cy)) for v in pair], 6, 6)
    actual = ps.branched_sig_kernel(x, y, order=5, correction1=cx, correction2=cy, method="polynomial")
    assert abs(actual - expected) < 1e-9
    assert abs(ps.branched_sig_kernel(x, y, method="polynomial") - expected) > 1e-6


@pytest.mark.parametrize("device", DEVICES)
def test_polynomial_is_the_infinite_depth_limit(device):
    rng = np.random.default_rng(92)
    (x, cx), (y, cy) = brownian(rng, (3,), 5), brownian(rng, (3,), 4)
    cx = np.concatenate([cx, .02 * rng.normal(size=8)])
    x, y, cx, cy = tensors(x, y, cx, cy, device=device)
    pairs = CorrectedPairs((x, y), (cx, cy), 2, None, 5)
    gens = [correction_levels(torch, correction, path, 2, fit[:, 0, None, None])
            for path, correction, fit in zip((x, y), (cx, cy), pairs.fits)]
    expected = extrapolate(lambda order: corrected_kernel(torch, *gens, 40, order, order, False), orders=(2, 3, 4))
    torch.testing.assert_close(pairs.kernel(False), expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_polynomial_order_of_convergence(device, order):
    rng = np.random.default_rng(104)
    (x, cx), (y, cy) = sample(rng, (4,), 4, 2, 3, .4), sample(rng, (4,), 3, 2, 2, .4)
    options = dict(correction1=cx, correction2=cy, **POLYNOMIAL)
    expected = ps.branched_sig_kernel(x, y, order=8, **options)

    def split(path, correction, parts):
        """Divide every segment into equal parts, which leaves the signature unchanged."""
        steps = np.repeat(np.diff(path, axis=-2), parts, -2) / parts
        path = np.concatenate([path[..., :1, :], path[..., :1, :] + steps.cumsum(-2)], -2)
        return path, np.repeat(correction, parts, -2) / parts

    errors = []
    for parts in (1, 2, 4):
        a, ca = split(x, cx, parts)
        b, cb = split(y, cy, parts)
        a, b, ca, cb = tensors(a, b, ca, cb, device=device)
        value = ps.branched_sig_kernel(a, b, order=order, correction1=ca, correction2=cb, method="polynomial").cpu().numpy()
        errors.append(np.linalg.norm(value - expected))
    assert errors[1] < errors[0] / 4 ** (order + .5) and errors[2] < errors[1] / 4 ** (order + .5) + 1e-13


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["covariance", "bracket", "random"])
@pytest.mark.parametrize("steps", [1, 2, 8])
def test_polynomial_large_steps(device, kind, steps):
    rng = np.random.default_rng(105)
    for size in (1., 5., 100.):
        x, c = brownian(rng, (6,), steps, size=size)
        if kind == "bracket":
            step = np.diff(x, axis=1)
            c = -.5 * (step[..., None] * step[..., None, :]).reshape(6, steps, 4)
        elif kind == "random":
            c = size ** 2 / steps * rng.normal(size=(6, steps, 4))
        x, c = tensors(x, c, device=device)
        gram = ps.branched_sig_kernel_gram(x, x, correction1=c, correction2=c, method="polynomial")
        precise = ps.branched_sig_kernel_gram(x, x, order=8, correction1=c, correction2=c, method="polynomial")
        assert torch.linalg.eigvalsh(gram)[0] > 0
        torch.testing.assert_close(gram, precise, rtol=0, atol=5e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("size", [.3, 1., 30.])
def test_polynomial_ito_brownian_paths(device, size):
    x, c = tensors(*brownian(np.random.default_rng(93), (40,), 16, size=size), device=device)
    options = dict(correction1=c, correction2=c, **POLYNOMIAL)
    gram = ps.branched_sig_kernel_gram(x, x, **options)
    assert torch.linalg.eigvalsh(gram)[0] > 0
    grid = ps.branched_sig_kernel_gram(x, x, return_grid=True, **options)
    # Bounds hold for the continuous kernel, hence up to the error of the solver.
    assert grid.min() > .25 - 1e-6 and grid.max() < 4 + 1e-6
    pairs = CorrectedPairs((x, x), (c, c), 2, None, 2)
    prefixes = torch.stack([grid[i, i].diagonal() for i in range(len(x))])
    torch.testing.assert_close(prefixes.amax(1), 4 - 3 * pairs.fits[0][:, 0] ** 2, rtol=1e-11, atol=0)
    assert (gram - ps.branched_sig_kernel_gram(x, x, method="polynomial")).abs().max() > .01


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("order", [6, 9])
def test_polynomial_zero_correction_recovers_native_solver(device, dtype, order):
    rng = np.random.default_rng(94)
    x, y = tensors(brownian(rng, (3,), 12, size=2.)[0], brownian(rng, (3,), 7)[0], device=device, dtype=dtype)
    zero = x.new_zeros(width(2, 3))
    for grid in (False, True):
        actual = ps.branched_sig_kernel(x, y, order=order, correction1=zero, correction2=zero, return_grid=grid, method="polynomial")
        expected = ps.branched_sig_kernel(x, y, return_grid=grid, method="polynomial")
        torch.testing.assert_close(actual, expected, rtol=1e-5 if dtype == torch.float32 else 1e-11, atol=0)
        assert torch.equal(ps.branched_sig_kernel(x, y, correction1=x.new_empty(0), return_grid=grid, method="polynomial"), expected)


def test_polynomial_shapes():
    rng = np.random.default_rng(95)
    x, c = brownian(rng, (2, 3), 6)
    y, _ = brownian(rng, (2, 3), 4)
    full = np.broadcast_to(c, (2, 3, 6, 4)).copy()
    expected = ps.branched_sig_kernel(x, y, correction1=full, method="polynomial")
    assert expected.shape == (2, 3)
    for same in (c, np.broadcast_to(c, (6, 4)).copy()):
        np.testing.assert_allclose(ps.branched_sig_kernel(x, y, correction1=same, method="polynomial"), expected, rtol=1e-13)
    np.testing.assert_allclose(ps.branched_sig_kernel(x[1, 2], y[1, 2], correction1=c, method="polynomial"), expected[1, 2], rtol=1e-11)
    # Constant and one-point paths have the trivial signature without a correction.
    assert ps.branched_sig_kernel(x[0, 0, :1], y[0, 0], correction1=c, method="polynomial") == 1.
    assert ps.branched_sig_kernel(0 * x[0, 0], y[0, 0], correction1=0 * c, method="polynomial") == 1.
    assert ps.branched_sig_kernel(x[0, :0], y[0, :0], correction1=c, method="polynomial").shape == (0,)
    assert ps.branched_sig_kernel_gram(x[0, :0], y[0], correction1=c, method="polynomial").shape == (0, 3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("order,max_batch", [(0, -1), (1, 1), (None, 2)])
def test_polynomial_gram(device, grid, order, max_batch):
    rng = np.random.default_rng(96)
    x, cx = brownian(rng, (3,), 5)
    y, cy = sample(rng, (2, 2), 4, 2, 3, .3)
    x, y, cx, cy = tensors(x, y, np.broadcast_to(cx, (3, 5, 4)).copy(), cy, device=device)
    options = dict(return_grid=grid, order=order, **POLYNOMIAL)
    close = dict(rtol=1e-10, atol=0)
    gram = ps.branched_sig_kernel_gram(x, y, correction1=cx, correction2=cy, max_batch=max_batch, **options)
    assert gram.shape == (3, 2, 2) + ((6, 5) if grid else ())
    for i in range(3):
        for j in np.ndindex(2, 2):
            expected = ps.branched_sig_kernel(x[i], y[j], correction1=cx[i], correction2=cy[j], **options)
            torch.testing.assert_close(gram[(i, *j)], expected, **close)
    same = ps.branched_sig_kernel_gram(x, x, correction1=cx, correction2=cx, max_batch=max_batch, **options)
    full = ps.branched_sig_kernel_gram(x, x.clone(), correction1=cx, correction2=cx.clone(), **options)
    torch.testing.assert_close(same, full, **close)
    mixed = ps.branched_sig_kernel_gram(x, x, correction1=cx, **options)
    torch.testing.assert_close(mixed[0, 1], ps.branched_sig_kernel(x[0], x[1], correction1=cx[0], **options), **close)
    if not grid:
        options = dict(normalize=True, order=order, **POLYNOMIAL)
        unit = ps.branched_sig_kernel_gram(x, x, correction1=cx, correction2=cx, **options)
        cross = ps.branched_sig_kernel_gram(x, x.clone(), correction1=cx, correction2=cx.clone(), **options)
        torch.testing.assert_close(unit, cross, **close)
        single = ps.branched_sig_kernel(x[:2], x[1:], correction1=cx[:2], correction2=cx[1:], **options)
        torch.testing.assert_close(unit.diagonal(1), single, **close)


POLYNOMIAL_OPTIONS = [dict(), dict(return_grid=True), dict(normalize=True, order=4), dict(time_aug=True)]


def polynomial_gradient_inputs(device="cpu"):
    rng = np.random.default_rng(97)
    x, cx = sample(rng, (2,), 3, 2, 3, .5)
    y, cy = brownian(rng, (2,), 2)
    x, y, cx, cy = tensors(x, y, cx, cy, device=device)
    return x.requires_grad_(), y.requires_grad_(), cx, cy


@pytest.mark.parametrize("extra", POLYNOMIAL_OPTIONS)
@pytest.mark.parametrize("function", [pt.branched_sig_kernel, pt.branched_sig_kernel_gram])
def test_polynomial_gradients(function, extra):
    x, y, cx, cy = polynomial_gradient_inputs()
    options = dict(correction1=cx, correction2=cy, **extra, **POLYNOMIAL)
    if function is pt.branched_sig_kernel_gram:
        options["max_batch"] = 1
    assert torch.autograd.gradcheck(lambda a, b: function(a, b, **options), (x, y), atol=1e-6)


def test_polynomial_self_gram_gradient():
    x, _, cx, _ = polynomial_gradient_inputs()
    assert torch.autograd.gradcheck(lambda a: pt.branched_sig_kernel_gram(
        a, a, correction1=cx, correction2=cx, normalize=True, method="polynomial"), (x,), atol=1e-6)


def test_polynomial_zero_correction_gradient():
    x, y, _, _ = polynomial_gradient_inputs()
    seed = x.new_tensor([.7, -1.3])
    zero = x.new_zeros(4)
    options = dict(right_deriv=True, **POLYNOMIAL)
    args = seed, x.detach(), y.detach()
    actual = ps.branched_sig_kernel_backprop(*args, order=9, correction1=zero, correction2=zero, **options)
    for a, b in zip(actual, ps.branched_sig_kernel_backprop(*args, **options)):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-12)


@pytest.mark.skipif(len(DEVICES) == 1, reason="requires CUDA")
@pytest.mark.parametrize("extra", POLYNOMIAL_OPTIONS)
@pytest.mark.parametrize("function", [pt.branched_sig_kernel, pt.branched_sig_kernel_gram])
def test_polynomial_cuda_gradients_match_cpu(function, extra):
    results = []
    for device in ("cpu", "cuda"):
        x, y, cx, cy = polynomial_gradient_inputs(device)
        value = function(x, y, correction1=cx, correction2=cy, **extra, **POLYNOMIAL)
        seed = torch.linspace(-1, 2, value.numel(), dtype=value.dtype, device=device).reshape(value.shape)
        results.append([t.cpu() for t in (value.detach(), *torch.autograd.grad(value, (x, y), seed))])
    for a, b in zip(*results):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-11)


def test_polynomial_backprop_options():
    x, y, cx, cy = [t.detach() for t in polynomial_gradient_inputs()]
    options = dict(correction1=cx, correction2=cy, order=1, **POLYNOMIAL)
    left, right = ps.branched_sig_kernel_backprop(x.new_ones(2), x, y, right_deriv=True, **options)
    with torch.inference_mode():
        only, none = ps.branched_sig_kernel_backprop(x.new_ones(2), x.clone(), y.clone(), **options)
    assert none is None
    torch.testing.assert_close(only, left)
    a, b, ca = [t.numpy()[None] for t in (x, y, cx)]
    got = ps.branched_sig_kernel_backprop(
        np.ones((1, 2)), a, b, right_deriv=True, order=1, correction1=ca, correction2=cy.numpy(), method="polynomial")
    for actual, expected in zip(got, (left, right)):
        np.testing.assert_allclose(actual[0], expected.numpy(), rtol=1e-9, atol=1e-12)
    seed = np.random.default_rng(98).normal(size=(2, 2))
    gram = ps.branched_sig_kernel_gram_backprop(
        seed, x.numpy(), y.numpy(), right_deriv=True, order=1, correction1=cx.numpy(), correction2=cy.numpy(), method="polynomial")
    index = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    pairs = ps.branched_sig_kernel_backprop(
        seed.reshape(-1), x.numpy()[index[0]], y.numpy()[index[1]], right_deriv=True, order=1,
        correction1=cx.numpy()[index[0]], correction2=cy.numpy(), method="polynomial")
    for total, parts, where in zip(gram, pairs, index):
        expected = np.zeros_like(total)
        np.add.at(expected, where, parts)
        np.testing.assert_allclose(total, expected, rtol=1e-9, atol=1e-12)


def test_polynomial_scaled_linear_kernel():
    x, c = brownian(np.random.default_rng(99), (2,), 6)
    s = 3.
    expected = ps.branched_sig_kernel(s * x[0], s * x[1], correction1=s * s * c, correction2=s * s * c, method="polynomial")
    actual = ps.branched_sig_kernel(x[0], x[1], correction1=c, correction2=c, static_kernel=ps.ScaledLinearKernel(s), method="polynomial")
    np.testing.assert_allclose(actual, expected, rtol=1e-11)


def test_polynomial_order_option():
    x, y = np.random.default_rng(100).normal(size=(2, 4, 2))
    with pytest.raises(ValueError, match="dyadic_order is not supported"):
        ps.branched_sig_kernel(x, y, dyadic_order=1, correction1=np.ones(4), method="polynomial")
    for order, error in ((16, ValueError), (-1, ValueError), (1., TypeError), (True, TypeError)):
        with pytest.raises(error, match="order must be"):
            ps.branched_sig_kernel(x, y, order=order, correction1=np.ones(4), method="polynomial")
    with pytest.raises(ValueError, match="order is not supported"):
        ps.branched_sig_kernel(x, y, 3, 0, order=1, **FD)
    # Without corrections cells are solved in closed form.
    assert ps.branched_sig_kernel(x, y, order=0, method="polynomial") == ps.branched_sig_kernel(x, y, method="polynomial")


@pytest.mark.parametrize("api", ["numpy", "torch", "jax"])
def test_polynomial_metrics(api):
    rng = np.random.default_rng(101)
    (x, cx), (y, cy) = brownian(rng, (4,), 5), brownian(rng, (3,), 5, size=1.5)

    def gram(a, b, ca, cb):
        return ps.branched_sig_kernel_gram(a, b, correction1=ca, correction2=cb, method="polynomial")

    xx, xy, yy = gram(x, x, cx, cx), gram(x, y, cx, cy), gram(y, y, cy, cy)
    xx_mean = (xx.sum() - np.trace(xx)) / 12
    mmd = xx_mean - 2 * xy.mean() + (yy.sum() - np.trace(yy)) / 6
    module, args = ps, (x, y, cx, cy)
    if api == "torch":
        module, args = pt, tensors(*args)
    elif api == "jax":
        jax, module = jax_api()
        args = [jax.numpy.asarray(a) for a in args]
    options = dict(correction1=args[2], correction2=args[3], **POLYNOMIAL)
    np.testing.assert_allclose(module.branched_sig_score(*args[:2], **options), xx_mean - 2 * xy.mean(0), rtol=1e-9)
    np.testing.assert_allclose(module.branched_sig_mmd(*args[:2], **options), mmd, rtol=1e-8)


@pytest.mark.parametrize("name", ["branched_sig_kernel", "branched_sig_kernel_gram"])
@pytest.mark.parametrize("case", ["both", "left", "grid", "normalize", "time", "order"])
def test_polynomial_jax_values(name, case):
    jax, pj = jax_api()
    x, cx, y, cy = jax_inputs()
    options = dict(correction1=cx, correction2=None if case == "left" else cy[0, 0], **POLYNOMIAL)
    options.update({"grid": dict(return_grid=True), "normalize": dict(normalize=True), "time": dict(time_aug=True),
                    "order": dict(order=1, normalize=True)}.get(case, {}))
    actual = jax.jit(lambda a, b: getattr(pj, name)(a, b, **options))(3 * x, 3 * y)
    np.testing.assert_allclose(actual, getattr(ps, name)(3 * x, 3 * y, **options), rtol=1e-11)


@pytest.mark.parametrize("name", ["branched_sig_kernel", "branched_sig_kernel_gram"])
def test_polynomial_jax_gradients(name):
    jax, pj = jax_api()
    x, cx, y, cy = jax_inputs()
    options = dict(correction1=cx, correction2=cy, order=1, **POLYNOMIAL)
    seed = np.array([.7, -1.3]) if name == "branched_sig_kernel" else np.array([[.7, -1.3], [.4, .9]])
    got = jax.grad(lambda a, b: (seed * getattr(pj, name)(a, b, **options)).sum(), (0, 1))(
        *map(jax.numpy.asarray, (3 * x, 3 * y)))
    expected = getattr(ps, name + "_backprop")(seed, 3 * x, 3 * y, right_deriv=True, **options)
    for a, b in zip(got, expected):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)


@pytest.mark.skipif(len(DEVICES) == 1, reason="requires CUDA")
@pytest.mark.parametrize("steps, d, level, order", [
    ((500, 500), 2, 2, 1),  # Limited threads per block, and spills shared memory
    ((40, 25), 2, 2, None),
    ((40, 25), 2, 3, 1),
    ((12, 30), 3, 4, 3),
    ((20, 20), 6, 2, 1),
])
def test_polynomial_cuda_matches_cpu(steps, d, level, order):
    generator = torch.Generator().manual_seed(0)
    paths, corrections = [], []
    for n in steps:
        noise = torch.randn(2, n + 1, d, dtype=torch.float64, generator=generator)
        paths.append((noise / n ** 0.5).cumsum(1))
        corrections.append(torch.cat([
            torch.randn(2, n, d ** k, dtype=torch.float64, generator=generator) * 0.2 / n
            for k in range(2, level + 1)], -1))
    results = []
    for device in ("cpu", "cuda"):
        x, y = (p.to(device, copy=True).requires_grad_() for p in paths)
        cx, cy = (c.to(device) for c in corrections)
        kernel = pt.branched_sig_kernel(x, y, order=order, correction1=cx, correction2=cy, method="polynomial")
        kernel.sum().backward()
        results.append([v.detach().cpu() for v in (kernel, x.grad, y.grad)])
    for cpu, cuda in zip(*results):
        # The iterations stop at 1e-15 per cell, which adds up to about 5e-11 over 250,000 cells.
        torch.testing.assert_close(cuda, cpu, rtol=1e-9, atol=1e-10)


METHODS = [POLYNOMIAL, dict(depth=3, dyadic_order=1, **FD)]


@pytest.mark.parametrize("options", METHODS)
@pytest.mark.parametrize("name", ["branched_sig_kernel", "branched_sig_kernel_gram"])
def test_numpy_paths_in_torch_api(name, options):
    """Corrections are kept, and reversed views are accepted."""
    rng = np.random.default_rng(101)
    (x, cx), (y, cy) = brownian(rng, (2,), 4), brownian(rng, (2,), 3)
    x, y = x[:, ::-1], y[:, ::-1]
    actual = getattr(pt, name)(x, y, correction1=cx, correction2=cy, **options)
    x, y, cx, cy = tensors(x.copy(), y.copy(), cx, cy)
    expected = getattr(pt, name)(x, y, correction1=cx, correction2=cy, **options)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("levels", [(2, 0), (0, 2), (2, 3)])
@pytest.mark.parametrize("options", [dict(order=0, **POLYNOMIAL), METHODS[1]])
def test_normalization_does_not_depend_on_gradients(device, levels, options):
    """Order 0 exposes any self-kernel that is evaluated by another solver."""
    rng = np.random.default_rng(102)
    (x, cx), (y, cy) = (sample(rng, (2,), n, 2, level, .15) for n, level in zip((3, 4), levels))
    x, y, cx, cy = tensors(x, y, cx, cy, device=device)
    options = dict(correction1=cx, correction2=cy, normalize=True, **options)
    for name in ("branched_sig_kernel", "branched_sig_kernel_gram"):
        expected = getattr(ps, name)(x, y, **options)
        actual = getattr(pt, name)(x.clone().requires_grad_(), y, **options)
        torch.testing.assert_close(actual.detach(), expected, rtol=1e-12, atol=0)
