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

"""sig_combine, log_sig_combine and their branched versions."""

from functools import partial
from typing import NamedTuple

import numpy as np
import pytest
import torch

import pysiglib
import pysiglib.torch_api as torch_api
from conftest import DEVICES, require_jax_ffi, skip_no_cuda


class Lift(NamedTuple):
    """A path transform together with the operation that combines its values."""
    basis: str  # "words" for paths, "trees" or "forests" for branched signatures
    method: int | None = None  # log signature method, or None for signatures
    scalar_term: bool = False

    def __str__(self):
        kind = "sig" if self.method is None else f"log{self.method}"
        return f"{self.basis}-{kind}" + ("-scalar" if self.scalar_term else "")

    @property
    def name(self):
        kind = "sig_combine" if self.method is None else "log_sig_combine"
        return kind if self.basis == "words" else "branched_" + kind

    @property
    def combine_options(self):
        return {} if self.basis == "words" or self.method is not None else {"planar": self.basis == "forests"}

    def prepare(self, dimension, degree):
        planar = self.basis == "forests"
        if self.method is None:
            if self.basis != "words":
                pysiglib.prepare_branched_sig(dimension, degree, planar=planar)
            return
        for method in (2, 3):
            if planar:
                pysiglib.prepare_branched_log_sig(dimension, degree, method, planar=True)
            else:
                pysiglib.prepare_log_sig(dimension, degree, method)

    def length(self, dimension, degree):
        if self.basis == "words":
            return (pysiglib.sig_length(dimension, degree, scalar_term=self.scalar_term)
                    if self.method is None else pysiglib.log_sig_length(dimension, degree))
        if self.method is None:
            return pysiglib.branched_sig_length(
                dimension, degree, planar=self.basis == "forests", scalar_term=self.scalar_term)
        return pysiglib.branched_log_sig_length(dimension, degree, planar=True)

    def __call__(self, path, degree, api=pysiglib, **options):
        if self.basis == "words":
            if self.method is None:
                return api.sig(path, degree, scalar_term=self.scalar_term, **options)
            return api.log_sig(path, degree, method=self.method, **options)
        if self.method is None:
            return api.branched_sig(
                path, degree, planar=self.basis == "forests", scalar_term=self.scalar_term, **options)
        return api.branched_log_sig(path, degree, planar=True, method=self.method, **options)

    def combine(self, left, right, dimension, degree, api=pysiglib, **options):
        return getattr(api, self.name)(left, right, dimension, degree, **self.combine_options, **options)

    def combine_backprop(self, derivs, left, right, dimension, degree, **options):
        return getattr(pysiglib, self.name + "_backprop")(
            derivs, left, right, dimension, degree, **self.combine_options, **options)


SIG_LIFTS = [Lift(basis) for basis in ("words", "trees", "forests")]
LOG_LIFTS = [Lift(basis, method) for basis in ("words", "forests") for method in (2, 3)]
LIFTS = SIG_LIFTS + [Lift(basis, scalar_term=True) for basis in ("words", "trees", "forests")] + LOG_LIFTS
# Methods 2 and 3 share their coordinates, so one of them is enough once the inputs are log signatures
OPERATIONS = SIG_LIFTS + [Lift("words", 3), Lift("forests", 3)]

each_lift = pytest.mark.parametrize("lift", LIFTS, ids=str)
each_operation = pytest.mark.parametrize("lift", OPERATIONS, ids=str)
each_device = pytest.mark.parametrize("device", DEVICES)
each_dtype = pytest.mark.parametrize("dtype", [torch.float32, torch.float64])


def _random(shape, *, seed, scale=0.3, dtype=torch.float64, device="cpu"):
    values = np.random.default_rng(seed).normal(scale=scale, size=shape)
    return torch.tensor(values, dtype=dtype, device=device)


def _close(actual, expected, *, single=3e-5, double=1e-11):
    tolerance = single if expected.dtype == torch.float32 else double
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


# =========================================================================
# Values
# =========================================================================

@each_lift
@pytest.mark.parametrize("dimension,degree,batch_shape", [(1, 4, ()), (2, 1, (3,)), (2, 4, (2, 3)), (3, 3, (5,))])
@each_dtype
@each_device
def test_combine_matches_whole_path(lift, dimension, degree, batch_shape, dtype, device):
    lift.prepare(dimension, degree)
    path = _random((*batch_shape, 10, dimension), seed=1, dtype=dtype, device=device)
    left, right = lift(path[..., :6, :], degree), lift(path[..., 5:, :], degree)
    actual = lift.combine(left, right, dimension, degree)
    assert actual.dtype == dtype and actual.device == path.device
    assert actual.shape == (*batch_shape, lift.length(dimension, degree))
    _close(actual, lift(path, degree))
    if device == "cpu":
        from_numpy = lift.combine(left.numpy(), right.numpy(), dimension, degree)
        assert isinstance(from_numpy, np.ndarray)
        _close(torch.from_numpy(from_numpy), actual)


@each_dtype
@each_device
def test_log_combine_matches_signature_product_with_correction(dtype, device):
    """Corrections give forest logs that do not come from a plain piecewise linear lift."""
    dimension, degree = 2, 4
    lift = Lift("forests", 2)
    lift.prepare(dimension, degree)
    paths = _random((2, 3, 5, dimension), seed=2, dtype=dtype, device=device)
    options = dict(planar=True, correction=_random((dimension**2,), seed=3, dtype=dtype, device=device))
    sigs = pysiglib.branched_sig(paths, degree, **options)
    logs = pysiglib.branched_log_sig(paths, degree, method=2, **options)
    product = pysiglib.branched_sig_combine(sigs[0], sigs[1], dimension, degree, planar=True)
    expected = pysiglib.branched_sig_to_log_sig(product, dimension, degree, planar=True, method=2)
    _close(lift.combine(logs[0], logs[1], dimension, degree), expected)


@pytest.mark.parametrize("dimension,degree", [(1, 3), (2, 1), (2, 6), (3, 4)])
@pytest.mark.parametrize("n_jobs", [1, 2])
@each_dtype
@each_device
def test_log_combine_with_linear_segment(dimension, degree, n_jobs, dtype, device):
    """A second input that is zero above level 1 takes a shorter route on the CPU."""
    lift = Lift("words", 2)
    lift.prepare(dimension, degree)
    left, segment = _random((2, 37, lift.length(dimension, degree)), seed=10, dtype=dtype, device=device)
    segment[:, dimension:] = 0
    combine = partial(pysiglib.log_sig_combine, dimension=dimension, degree=degree, n_jobs=n_jobs)
    actual = combine(left, segment)
    # One path that is not linear sends the whole batch through the general route.
    mixed = torch.cat([segment, left[:1]])
    _close(actual, combine(torch.cat([left, left[:1]]), mixed)[:-1])
    _close(combine(actual, -segment), left)


@each_operation
@pytest.mark.parametrize("dimension,degree", [(1, 5), (2, 4), (3, 3)])
@each_device
def test_combine_group_laws(lift, dimension, degree, device):
    """Associativity and identity for arbitrary coefficients, and negation as the inverse of a log."""
    lift.prepare(dimension, degree)
    combine = partial(lift.combine, dimension=dimension, degree=degree)
    x, y, z = _random((3, 4, lift.length(dimension, degree)), seed=4, device=device)
    zero = torch.zeros_like(x)
    _close(combine(combine(x, y), z), combine(x, combine(y, z)))
    _close(combine(x, zero), x)
    _close(combine(zero, x), x)
    if lift.method is not None:
        _close(combine(x, -x), zero)


@each_lift
@pytest.mark.parametrize("time_aug,lead_lag", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_combine_effective_dimension(lift, time_aug, lead_lag, backend):
    dimension, degree = 1, 3
    transform = dict(time_aug=time_aug, lead_lag=lead_lag)
    augmented = (2 if lead_lag else 1) * dimension + time_aug
    lift.prepare(augmented, degree)
    path = np.random.default_rng(5).normal(scale=0.3, size=(2, 9, dimension))
    left = lift(path[:, :6], degree, end_time=0.5, **transform)
    right = lift(path[:, 5:], degree, end_time=0.3, **transform)
    expected = lift(path, degree, end_time=0.8, **transform)
    if backend == "torch":
        api, left, right = torch_api, torch.from_numpy(left), torch.from_numpy(right)
    elif backend == "jax":
        _, jnp, api = require_jax_ffi(enable_x64=True)
        left, right = jnp.asarray(left), jnp.asarray(right)
    else:
        api = pysiglib
    # The branched functions take the augmented dimension only
    dims = [(augmented, {})] + ([(dimension, transform)] if lift.basis == "words" else [])
    for dim, options in dims:
        actual = np.asarray(lift.combine(left, right, dim, degree, api=api, **options))
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
    weights = np.random.default_rng(6).normal(size=expected.shape)
    if backend != "jax" and lift.basis == "words":
        weights = torch.from_numpy(weights) if backend == "torch" else weights
        for actual, reference in zip(
                lift.combine_backprop(weights, left, right, dimension, degree, **transform),
                lift.combine_backprop(weights, left, right, augmented, degree)):
            np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-12)
    if backend == "torch" and lift.basis == "words":
        left.requires_grad_(), right.requires_grad_()
        output = lift.combine(left, right, dimension, degree, api=api, **transform)
        reference = lift.combine_backprop(weights, left.detach(), right.detach(), augmented, degree)
        for a, b in zip(torch.autograd.grad(output, (left, right), weights), reference):
            _close(a, b)


# =========================================================================
# Gradients
# =========================================================================

@each_operation
@pytest.mark.parametrize("dimension,degree", [(1, 4), (2, 1), (2, 3), (3, 2)])
@each_device
def test_combine_gradcheck(lift, dimension, degree, device):
    lift.prepare(dimension, degree)
    x, y = _random((2, 2, lift.length(dimension, degree)), seed=7, device=device)
    assert torch.autograd.gradcheck(
        lambda a, b: lift.combine(a, b, dimension, degree, api=torch_api),
        (x.requires_grad_(), y.requires_grad_()))


@each_lift
@each_dtype
@each_device
def test_combine_backprop_matches_torch(lift, dtype, device):
    dimension, degree = 2, 4
    lift.prepare(dimension, degree)
    paths = _random((2, 3, 5, dimension), seed=8, dtype=dtype, device=device)
    left, right = (lift(path, degree).requires_grad_() for path in paths)
    output = lift.combine(left, right, dimension, degree, api=torch_api)
    weights = _random(output.shape, seed=9, scale=1, dtype=dtype, device=device)
    expected = torch.autograd.grad(output, (left, right), weights)
    left, right = left.detach(), right.detach()
    actual = lift.combine_backprop(weights, left, right, dimension, degree)
    for a, b, x in zip(actual, expected, (left, right)):
        assert a.shape == x.shape
        _close(a, b)
    if device == "cpu":
        from_numpy = lift.combine_backprop(weights.numpy(), left.numpy(), right.numpy(), dimension, degree)
        for a, b in zip(from_numpy, expected):
            _close(torch.from_numpy(a), b)
    if lift.scalar_term:
        without_scalar = lift._replace(scalar_term=False).combine_backprop(
            weights[..., 1:], left[..., 1:], right[..., 1:], dimension, degree)
        for a, b in zip(actual, without_scalar):
            _close(a[..., 1:], b)


@each_lift
@pytest.mark.parametrize("prepend", [False, True])
@each_dtype
@each_device
def test_combine_with_segment(lift, prepend, dtype, device):
    """Combining with the lift of a two-point path appends or prepends a linear segment."""
    dimension, degree = 2, 4
    lift.prepare(dimension, degree)
    path = _random((2, 3, 4, dimension), seed=10, scale=0.1, dtype=dtype, device=device)
    displacement = _random((2, 3, dimension), seed=11, scale=0.2, dtype=dtype, device=device).requires_grad_()
    value = lift(path, degree)
    segment = lift(torch.stack([torch.zeros_like(displacement), displacement], dim=-2), degree, api=torch_api)
    left, right = (segment, value) if prepend else (value, segment)
    actual = lift.combine(left, right, dimension, degree, api=torch_api)
    if prepend:
        extended = torch.cat([path[..., :1, :] - displacement.unsqueeze(-2), path], dim=-2)
    else:
        extended = torch.cat([path, path[..., -1:, :] + displacement.unsqueeze(-2)], dim=-2)
    expected = lift(extended, degree, api=torch_api)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-6)
    weights = _random(actual.shape, seed=12, scale=1, dtype=dtype, device=device)
    actual_grad, = torch.autograd.grad(actual, displacement, weights)
    expected_grad, = torch.autograd.grad(expected, displacement, weights)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-4, atol=2e-6)


@each_lift
@pytest.mark.parametrize("dimension,degree", [(3, 2), (2, 4)])
@each_device
def test_long_chain_of_segments(lift, dimension, degree, device):
    """Folding segments from the identity gives the value and the path gradient of the whole path."""
    lift.prepare(dimension, degree)
    path = _random((15, dimension), seed=13, device=device).requires_grad_()
    actual = torch.zeros(lift.length(dimension, degree), dtype=path.dtype, device=device)
    if lift.scalar_term:
        actual[0] = 1
    for i in range(14):
        actual = lift.combine(actual, lift(path[i:i + 2], degree, api=torch_api), dimension, degree, api=torch_api)
    expected = lift(path, degree, api=torch_api)
    _close(actual, expected, double=1e-10)
    weights = _random(actual.shape, seed=14, scale=1, device=device)
    _close(torch.autograd.grad(actual, path, weights)[0],
           torch.autograd.grad(expected, path, weights)[0], double=1e-10)


# =========================================================================
# Shapes, threads and validation
# =========================================================================

@each_operation
@pytest.mark.parametrize("degree", [0, 1, 3])
@pytest.mark.parametrize("batch_shape", [(), (2, 0)])
@each_device
def test_combine_empty_and_zero(lift, degree, batch_shape, device):
    if degree == 0 and lift.basis == "words" and lift.method is not None:
        pytest.skip("Lyndon log signatures need a positive degree")
    lift.prepare(2, degree)
    shape = (*batch_shape, lift.length(2, degree))
    left, right = (torch.zeros(shape, dtype=torch.float64, device=device, requires_grad=True) for _ in range(2))
    result = lift.combine(left, right, 2, degree, api=torch_api)
    torch.testing.assert_close(result, torch.zeros_like(left), check_device=True)
    for grad in torch.autograd.grad(result.sum(), (left, right)):
        torch.testing.assert_close(grad, torch.ones_like(left))


@each_operation
def test_combine_threading_and_views(lift):
    dimension, degree = 2, 3
    lift.prepare(dimension, degree)
    rng = np.random.default_rng(17)
    left, right, weights = rng.normal(size=(3, 5, 2, 2 * lift.length(dimension, degree)))[..., ::2]
    inputs = [np.ascontiguousarray(value) for value in (weights, left, right)]
    expected = lift.combine(*inputs[1:], dimension, degree)
    expected_grads = lift.combine_backprop(*inputs, dimension, degree)
    for n_jobs in (1, 2, -1):
        actual = lift.combine(left, right, dimension, degree, n_jobs=n_jobs)
        np.testing.assert_allclose(actual, expected, rtol=1e-13)
        actual_grads = lift.combine_backprop(weights, left, right, dimension, degree, n_jobs=n_jobs)
        for actual, reference in zip(actual_grads, expected_grads):
            np.testing.assert_allclose(actual, reference, rtol=1e-13)


@each_operation
@pytest.mark.parametrize("api", [pysiglib, torch_api], ids=["base", "torch"])
def test_combine_invalid_inputs(lift, api):
    dimension, degree = 2, 3
    lift.prepare(dimension, degree)
    length = lift.length(dimension, degree)
    value = np.zeros((2, length))
    for other in (np.zeros(length), np.zeros((3, length)), np.zeros((2, length), dtype=np.float32),
                  np.zeros((2, length + 1)), np.zeros((2, length - 1)), torch.zeros(2, length, dtype=torch.float64)):
        with pytest.raises(ValueError):
            lift.combine(value, other, dimension, degree, api=api)
    with pytest.raises(ValueError):
        lift.combine(value, value, dimension + 1, degree, api=api)
    with pytest.raises(ValueError):
        lift.combine(value, value, dimension, degree, api=api, n_jobs=0)


@each_device
def test_forest_logs_require_method_three_cache(device):
    length = pysiglib.branched_log_sig_length(2, 3, planar=True)
    value = torch.ones(length, dtype=torch.float64, device=device)
    pysiglib.clear_cache(device=device)
    with pytest.raises(Exception, match="Could not find prepared cache"):
        pysiglib.branched_log_sig_combine(value, value, 2, 3)
    with pytest.raises(Exception, match="Could not find prepared cache"):
        pysiglib.branched_log_sig_combine_backprop(value, value, value, 2, 3)
    pysiglib.prepare_branched_log_sig(2, 3, 3, planar=True, device=device)
    _close(pysiglib.branched_log_sig_combine(value, value, 2, 3), 2 * value)


@skip_no_cuda
def test_cuda_forest_logs_reject_degree_above_twenty():
    # An empty batch: one log signature of this length has more than 1e10 coefficients
    value = torch.zeros((0, pysiglib.branched_log_sig_length(1, 21, planar=True)), device="cuda")
    with pytest.raises(NotImplementedError, match="degree at most 20"):
        pysiglib.branched_log_sig_combine(value, value, 1, 21)
    with pytest.raises(NotImplementedError, match="degree at most 20"):
        pysiglib.branched_log_sig_combine_backprop(value, value, value, 1, 21)
