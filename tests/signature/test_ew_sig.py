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

"""The exponentially weighted signature, checked against signatures of explicitly discounted paths."""

import itertools

import numpy as np
import pytest
import torch

import pysiglib
import pysiglib.torch_api as torch_api
from conftest import DEVICES, force_highway_target, highway_targets, require_jax_ffi, skip_no_cuda

DTYPES = [torch.float32, torch.float64]
CLOCKS = ["uniform", "shared", "batched"]


def _randn(shape, seed=5):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def _decay(channels, block, strength=1.):
    """A decay with positive definite symmetric part, as its diagonal blocks."""
    x = _randn((channels // block, block, block), seed=8)
    return strength * (x @ x.mT / block + x - x.mT + .1 * torch.eye(block, dtype=x.dtype))


def _inputs(batch, length, dimension, block, clock="uniform", time_aug=False, strength=1.):
    path = (.3 * _randn((*batch, length, dimension))).cumsum(-2)
    steps = _randn(((*batch, length) if clock == "batched" else (length,)), seed=9).abs() / length
    steps[..., 1::3] = 0  # repeated times
    return path, _decay(dimension + time_aug, block, strength), None if clock == "uniform" else steps.cumsum(-1)


def _phi(x):
    """int_0^1 exp(s x) ds"""
    d = x.shape[-1]
    padded = torch.nn.functional.pad(x, (0, d, 0, d)) + torch.nn.functional.pad(torch.eye(d, dtype=x.dtype), (d, 0, 0, d))
    return torch.linalg.matrix_exp(padded)[..., :d, d:]


def _reference(path, blocks, degree, clock=None, time_aug=False, end_time=1., dyadic_order=2, scalar_term=False, stream=False):
    """The signatures of the paths with increments int exp(-(clock_t - u) A) dx_u over every linear piece."""
    path = torch_api.transform_path(path, time_aug=time_aug, end_time=end_time)
    length, d = path.shape[-2:]
    decay, pieces = torch.block_diag(*blocks), 2 ** dyadic_order
    if clock is None:
        clock = torch.linspace(0, end_time, length, dtype=path.dtype)
    steps = (clock.diff(dim=-1) / pieces).unsqueeze(-1).expand(*clock.shape[:-1], length - 1, pieces)
    ends = clock[..., :-1, None] + steps.cumsum(-1)
    increments = (path.diff(dim=-2) / pieces).unsqueeze(-2).expand(*path.shape[:-2], length - 1, pieces, d)
    increments = (_phi(-steps[..., None, None] * decay) @ increments.unsqueeze(-1))
    rows = []
    for t in range(1, length) if stream else [length - 1]:
        discount = torch.linalg.matrix_exp(-(clock[..., t, None, None] - ends[..., :t, :])[..., None, None] * decay)
        discounted = (discount @ increments[..., :t, :, :, :]).squeeze(-1).flatten(-3, -2)
        rows.append(torch_api.sig(torch.nn.functional.pad(discounted.cumsum(-2), (0, 0, 1, 0)), degree, scalar_term=scalar_term))
    return torch.stack(rows, -2) if stream else rows[0]


def _grads(function, path, decay, clock):
    inputs = [x.detach().requires_grad_() for x in (path, decay, clock) if x is not None]
    out = function(*inputs[:2], clock=inputs[2] if clock is not None else None)
    seeds = _randn(out.shape, seed=6).to(out)
    return out.detach(), torch.autograd.grad(out, inputs, seeds)


def _check(path, decay, degree, clock, dtype=torch.float64, device="cpu", n_jobs=1, api=torch_api.ew_sig, **options):
    move = lambda x: None if x is None else x.to(device, dtype)
    actual, grads = _grads(lambda p, a, clock: api(p, a, degree, clock=clock, n_jobs=n_jobs, **options), *map(move, (path, decay, clock)))
    expected, expected_grads = _grads(lambda p, a, clock: _reference(p, a, degree, clock=clock, **options), path, decay, clock)
    tol = 1e-3 if dtype == torch.float32 else 1e-9
    for a, e in zip((actual, *grads), (expected, *expected_grads)):
        assert a.dtype == dtype and a.device.type == device
        torch.testing.assert_close(a.cpu().double(), e, atol=tol, rtol=tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("clock", CLOCKS)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dimension,block,degree,time_aug", [
    (1, 1, 1, False), (1, 1, 4, False), (4, 1, 3, False), (2, 1, 4, True), (4, 2, 3, False), (3, 2, 2, True),
    (6, 3, 2, False), (2, 2, 5, False), (3, 3, 4, False), (5, 5, 2, False), (10, 10, 2, False)])
def test_matches_discounted_paths(dimension, block, degree, time_aug, stream, clock, dtype, device):
    path, decay, clock = _inputs((3,), 6, dimension, block, clock, time_aug)
    _check(path, decay, degree, clock, dtype, device, time_aug=time_aug, end_time=.7, stream=stream)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("clock", CLOCKS)
@pytest.mark.parametrize("batch,n_jobs", [((), 1), ((1,), 1), ((2, 3), 1), ((9,), 2), ((21,), 1), ((40,), -1)])
def test_batch_shapes(batch, n_jobs, clock, device):
    path, decay, clock = _inputs(batch, 5, 4, 2, clock)
    for stream in (False, True):
        _check(path, decay, 3, clock, device=device, n_jobs=n_jobs, stream=stream, scalar_term=True)


@pytest.mark.parametrize("dtype", DTYPES)
def test_highway_targets(dtype):
    for target in highway_targets().values():
        with force_highway_target(target):
            for block, degree, clock in [(1, 3, "batched"), (2, 4, "shared"), (4, 2, "uniform"), (4, 3, "batched")]:
                path, decay, clock = _inputs((19,), 5, 4, block, clock)
                _check(path, decay, degree, clock, dtype, stream=block == 2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dyadic_order", [0, 1, 3, 4])
@pytest.mark.parametrize("strength", [0., 1., 60.])
def test_dyadic_orders_and_strong_decay(strength, dyadic_order, device):
    for block in (1, 3):
        path, decay, clock = _inputs((3,), 6, 3, block, "shared", strength=strength)
        _check(path, decay, 3, clock, device=device, dyadic_order=dyadic_order, stream=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("block", [18, 36])
@pytest.mark.parametrize("clock", ["uniform", "batched"])
def test_large_blocks(clock, block, device):
    path, decay, clock = _inputs((3,), 4, 36, block, clock)
    _check(path, decay, 2, clock, device=device, stream=True)


@pytest.mark.parametrize("device", DEVICES)
def test_long_path(device):
    path, decay, clock = _inputs((2,), 400, 2, 2, "shared")
    options = dict(clock=clock.to(device), n_jobs=2)
    path, decay = path.to(device), decay.to(device)
    rows, stream_grads = _grads(lambda p, a, clock: torch_api.ew_sig(p, a, 3, clock=clock, stream=True)[:, -1], path, decay, options["clock"])
    last, grads = _grads(lambda p, a, clock: torch_api.ew_sig(p, a, 3, clock=clock), path, decay, options["clock"])
    torch.testing.assert_close(rows, last, atol=1e-10, rtol=1e-10)
    for a, e in zip(stream_grads, grads):
        torch.testing.assert_close(a, e, atol=1e-9, rtol=1e-9)
    part = torch_api.ew_sig(path[:, :150], decay, 3, clock=options["clock"][:150])
    all_rows = torch_api.ew_sig(path, decay, 3, stream=True, **options)
    torch.testing.assert_close(all_rows[:, 148], part, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stream", [False, True])
def test_zero_decay_is_the_signature(stream, device):
    path = _inputs((3,), 7, 3, 1)[0].to(device)
    expected = pysiglib.sig(path, 4, stream=stream)
    for shape in ((3,), (1, 3, 3), (3, 3)):
        actual = pysiglib.ew_sig(path, path.new_zeros(shape), 4, stream=stream)
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_decay_layouts_agree(device):
    path = _inputs((3,), 7, 4, 1)[0].to(device)
    diagonal = torch.tensor([.5, 0., 2., 3.], dtype=path.dtype, device=device)
    expected = pysiglib.ew_sig(path, diagonal, 3)
    blocks = torch.stack([torch.diag(diagonal[:2]), torch.diag(diagonal[2:])])
    for decay in (diagonal[:, None, None], blocks, torch.diag(diagonal), torch.diag(diagonal)[None]):
        torch.testing.assert_close(pysiglib.ew_sig(path, decay, 3), expected, atol=1e-10, rtol=1e-10)
    blocks = _decay(4, 2).to(device)
    torch.testing.assert_close(
        pysiglib.ew_sig(path, blocks, 3), pysiglib.ew_sig(path, torch.block_diag(*blocks), 3), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("clock", CLOCKS)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("scalar_term", [False, True])
def test_numpy(stream, scalar_term, clock):
    path, decay, clock = _inputs((3,), 6, 4, 2, clock)
    options = dict(stream=stream, scalar_term=scalar_term)
    expected, expected_grads = _grads(lambda p, a, clock: torch_api.ew_sig(p, a, 3, clock=clock, **options), path, decay, clock)
    path, decay, clock = (None if x is None else x.numpy() for x in (path, decay, clock))
    sig = pysiglib.ew_sig(path, decay, 3, clock=clock, **options)
    assert isinstance(sig, np.ndarray)
    np.testing.assert_allclose(sig, expected, atol=1e-12)
    grads = pysiglib.ew_sig_backprop(path, sig, _randn(sig.shape, seed=6).numpy(), decay, 3, clock=clock)
    assert len(grads) == 3 and (grads[2] is None) == (clock is None)
    for a, e in zip(grads, expected_grads):
        np.testing.assert_allclose(a, e, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("clock", CLOCKS)
@pytest.mark.parametrize("batch,length,degree", [((2,), 1, 2), ((2,), 0, 2), ((0,), 4, 2), ((2,), 4, 0)])
def test_empty(batch, length, degree, clock, device):
    path, decay, clock = (None if x is None else x.to(device) for x in _inputs(batch, length, 2, 1, clock))
    for stream in (False, True):
        out, grads = _grads(
            lambda p, a, clock: torch_api.ew_sig(p, a, degree, clock=clock, stream=stream, scalar_term=True), path, decay, clock)
        width = pysiglib.sig_length(2, degree, scalar_term=True)
        assert out.shape == ((*batch, max(length - 1, 0), width) if stream else (*batch, width))
        assert (out[..., :1] == 1).all() and (out[..., 1:] == 0).all()
        assert all((g == 0).all() for g in grads)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", [0, 1, 2])
def test_log_sig(method, device):
    pysiglib.prepare_log_sig(4, 3, method=method)
    path, decay, clock = (x.to(device) for x in _inputs((3,), 6, 3, 2, "shared", time_aug=True))
    options = dict(clock=clock, time_aug=True, stream=True)
    actual = pysiglib.ew_log_sig(path, decay, 3, method=method, **options)
    expected = pysiglib.sig_to_log_sig(pysiglib.ew_sig(path, decay, 3, **options), 3, 3, time_aug=True, method=method)
    torch.testing.assert_close(actual, expected)
    decay.requires_grad_()
    torch.testing.assert_close(torch_api.ew_log_sig(path, decay, 3, method=method, **options), actual)
    assert (torch.autograd.grad(torch_api.ew_log_sig(path, decay, 3, method=method, **options).sum(), decay)[0] != 0).any()


def test_errors():
    path, decay, clock = _inputs((2,), 5, 4, 2, "batched")
    calls = [
        (dict(decay=decay[:1]), "decay must have shape"),
        (dict(decay=torch.ones(3, dtype=path.dtype)), "decay must have shape"),
        (dict(decay=torch.ones(4, 1, dtype=path.dtype)), "decay must have shape"),
        (dict(time_aug=True), "including time"),
        (dict(decay=decay.float()), "dtype"),
        (dict(decay=decay.numpy()), "same array type"),
        (dict(clock=clock[:, 1:]), "clock must have shape"),
        (dict(clock=clock[:1]), "clock must have shape"),
        (dict(dyadic_order=-1), "dyadic_order"),
        (dict(n_jobs=0), "n_jobs"),
    ]
    for change, message in calls:
        args = {**dict(path=path, decay=decay, degree=2, clock=clock), **change}
        for api in (pysiglib, torch_api):
            with pytest.raises(ValueError, match=message):
                api.ew_sig(**args)
    with pytest.raises(Exception, match="degree <= 16"):
        pysiglib.ew_sig(path[..., :1], torch.ones(1, dtype=path.dtype), 17)
    for api in (pysiglib, torch_api):
        with pytest.raises(ValueError, match="0, 1 or 2"):
            api.ew_log_sig(path, decay, 2, method=3)
    out = torch_api.ew_sig(path, decay.requires_grad_(), 2)
    grad, = torch.autograd.grad(out.sum(), decay, create_graph=False)
    assert grad.shape == decay.shape
    with pytest.raises(NotImplementedError, match="first-order"):
        torch.autograd.grad(torch_api.ew_sig(path, decay, 2).sum(), decay, create_graph=True)
    with torch.autograd.forward_ad.dual_level(), pytest.raises(NotImplementedError, match="forward-mode"):
        torch_api.ew_sig(path, torch.autograd.forward_ad.make_dual(decay.detach(), decay.detach()), 2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("clock", ["uniform", "batched"])
def test_torch_compile(clock, device):
    path, decay, clock = (None if x is None else x.to(device) for x in _inputs((3,), 6, 3, 1, clock))

    def function(p, a, clock):
        return torch_api.ew_sig(p, a, 3, clock=clock, stream=True).square().sum(-1)

    compiled = torch.compile(function, fullgraph=True, backend="aot_eager")
    expected, expected_grads = _grads(function, path, decay, clock)
    actual, grads = _grads(compiled, path, decay, clock)
    torch.testing.assert_close(actual, expected)
    for a, e in zip(grads, expected_grads):
        torch.testing.assert_close(a, e)


# =========================================================================
# JAX
# =========================================================================

def _jax_check(function, reference, path, decay, clock):
    """Compares a JAX function and its gradients to a torch function."""
    jax, jnp, _ = require_jax_ffi(enable_x64=True)
    expected, expected_grads = _grads(reference, path, decay, clock)
    inputs = [jnp.asarray(x.numpy()) for x in (path, decay, clock) if x is not None]
    seeds = jnp.asarray(_randn(expected.shape, seed=6).numpy())

    def loss(*inputs):
        out = function(*inputs[:2], inputs[2] if len(inputs) == 3 else None)
        return (out * seeds).sum(), out

    (_, out), grads = jax.jit(jax.value_and_grad(loss, tuple(range(len(inputs))), has_aux=True))(*inputs)
    np.testing.assert_allclose(out, expected, atol=1e-9)
    for a, e in zip(grads, expected_grads):
        np.testing.assert_allclose(a, e, atol=1e-9)


@pytest.mark.parametrize("clock", CLOCKS)
@pytest.mark.parametrize("stream,scalar_term,time_aug", [(False, True, False), (True, False, True)])
@pytest.mark.parametrize("block", [1, 2, 4])
def test_jax(block, stream, scalar_term, time_aug, clock):
    _, _, jax_api = require_jax_ffi(enable_x64=True)
    path, decay, clock = _inputs((2, 3), 6, 4 - time_aug, block, clock, time_aug)
    options = dict(stream=stream, scalar_term=scalar_term, time_aug=time_aug, end_time=.7, n_jobs=2)
    shape = {1: (4,), 2: (2, 2, 2), 4: (4, 4)}[block]
    _jax_check(lambda p, a, c: jax_api.ew_sig(p, a, 3, clock=c, **options),
               lambda p, a, clock: torch_api.ew_sig(p, a, 3, clock=clock, **options), path, decay.reshape(shape), clock)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path_axis,decay_axis,clock_axis,batch", [
    (0, None, None, ()), (0, None, 0, ()), (0, 0, None, ()), (None, 0, None, ()), (None, 0, 0, ()), (0, 0, 0, ()),
    (None, None, 0, ()), (0, None, None, (2,)), (0, 0, None, (2,)), (None, 0, None, (2,)), (0, 0, 0, (2,))])
def test_jax_vmap(path_axis, decay_axis, clock_axis, batch, stream):
    jax, _, jax_api = require_jax_ffi(enable_x64=True)
    axes, size = (path_axis, decay_axis, clock_axis), 3
    path, decay, clock = (
        x if axis is None else x * torch.linspace(.5, 1.5, size, dtype=x.dtype).reshape(size, *[1] * x.ndim)
        for x, axis in zip(_inputs(batch, 5, 4, 2, "shared"), axes))
    options = dict(stream=stream)

    def reference(p, a, clock):
        pick = lambda x, axis, i: x if axis is None else x[i]
        return torch.stack([
            torch_api.ew_sig(pick(p, axes[0], i), pick(a, axes[1], i), 3, clock=pick(clock, axes[2], i), **options)
            for i in range(size)])

    mapped = jax.vmap(lambda p, a, c: jax_api.ew_sig(p, a, 3, clock=c, **options), axes)
    _jax_check(mapped, reference, path, decay, clock)


def test_jax_per_example_grads_and_nested_vmap():
    jax, jnp, jax_api = require_jax_ffi(enable_x64=True)
    path, decay, _ = _inputs((2, 3), 5, 4, 2)
    loss = lambda p, a: jax_api.ew_sig(p, a, 2).sum()
    grads = jax.jit(jax.vmap(jax.vmap(jax.grad(loss, 1), (0, None)), (0, None)))(jnp.asarray(path.numpy()), jnp.asarray(decay.numpy()))
    assert grads.shape == (2, 3, *decay.shape)
    for i, j in itertools.product(range(2), range(3)):
        a = decay.clone().requires_grad_()
        torch_api.ew_sig(path[i, j], a, 2).sum().backward()
        np.testing.assert_allclose(grads[i, j], a.grad, atol=1e-10)


def test_jax_log_sig_and_errors():
    _, jnp, jax_api = require_jax_ffi(enable_x64=True)
    path, decay, clock = (jnp.asarray(x.numpy()) for x in _inputs((2,), 5, 4, 2, "shared"))
    pysiglib.prepare_log_sig(4, 3, method=2)
    np.testing.assert_allclose(
        jax_api.ew_log_sig(path, decay, 3, clock=clock, method=2, stream=True),
        pysiglib.ew_log_sig(*map(np.asarray, (path, decay)), 3, clock=np.asarray(clock), method=2, stream=True), atol=1e-12)
    for change, message in [(dict(decay=decay[:1]), "decay must have shape"), (dict(clock=clock[1:]), "clock must have shape"),
                            (dict(dyadic_order=-1), "dyadic_order")]:
        with pytest.raises(ValueError, match=message):
            jax_api.ew_sig(**{**dict(path=path, decay=decay, degree=2, clock=clock), **change})
    with pytest.raises(TypeError, match="dtype"):
        jax_api.ew_sig(path, decay.astype(jnp.float32), 2)
    with pytest.raises(ValueError, match="0, 1 or 2"):
        jax_api.ew_log_sig(path, decay, 2, method=3)


def _check_cuda(path, decay, clock, degree, dtype=torch.float64, tol=1e-9, **options):
    """Compares with the CPU in double precision, relative to the largest value."""
    function = lambda p, a, clock: torch_api.ew_sig(p, a, degree, clock=clock, **options)
    expected, expected_grads = _grads(function, path, decay, clock)
    actual, grads = _grads(function, *(None if x is None else x.to("cuda", dtype) for x in (path, decay, clock)))
    for a, e in zip((actual, *grads), (expected, *expected_grads)):
        torch.testing.assert_close(a.cpu().double(), e, atol=tol * float(e.abs().max()), rtol=tol)


@skip_no_cuda
@pytest.mark.parametrize("block,degree,stream", [(2, 4, False), (4, 4, False), (4, 4, True)])
def test_cuda_matches_cpu_in_many_chunks(block, degree, stream):
    # More states than fit the workspace at once
    path, decay, clock = _inputs((600,), 40 if block == 2 else 12, 8, block, "batched")
    _check_cuda(path, decay, clock, degree, tol=1e-8, stream=stream)


@skip_no_cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("clock", CLOCKS)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dimension,block,degree", [
    (4, 2, 7), (6, 3, 5), (4, 4, 4), (16, 8, 3), (10, 5, 3), (9, 9, 1), (48, 24, 1), (24, 12, 2), (36, 36, 2)])
def test_cuda_states_larger_than_a_thread(dimension, block, degree, stream, clock, dtype):
    # From one window for the whole path to one per segment, and a decay with rates of both signs
    tol = 1e-9 if dtype == torch.float64 else 1e-3
    for i, strength in enumerate([0., 1., 40., -1.]):
        path, decay, times = _inputs((3,), 14, dimension, block, clock, strength=strength)
        _check_cuda(path, decay, times, degree, dtype, tol, stream=stream, scalar_term=i < 2, dyadic_order=i % 3)


@skip_no_cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("clock", CLOCKS)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dimension,block,degree,length", [
    (6, 2, 2, 130), (6, 2, 3, 300), (5, 1, 2, 1100), (5, 1, 3, 1100), (4, 2, 5, 260),
    (5, 5, 3, 500), (9, 9, 2, 700), (4, 4, 4, 260), (1, 1, 10, 300), (1, 1, 16, 300), (4, 2, 6, 260), (2, 2, 2, 8194)])
def test_cuda_long_paths(dimension, block, degree, length, stream, clock, dtype):
    """These are split into spans of time, the last of which are shorter or, for the longest path, empty."""
    tol = 1e-9 if dtype == torch.float64 else 2e-3
    for i, strength in enumerate([1., 20.]):
        path, decay, times = _inputs((3,), length, dimension, block, clock, strength=strength)
        _check_cuda(.2 * path, decay, times, degree, dtype, tol, stream=stream, scalar_term=i == 0)


@skip_no_cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("scalar_term", [False, True])
@pytest.mark.parametrize("block,degree,dimensions", [(1, 2, (1, 3, 8, 13, 40)), (1, 3, (2, 5, 9)), (1, 4, (2, 3, 6)), (2, 2, (2, 6, 14, 24))])
def test_cuda_small_blocks(block, degree, dimensions, scalar_term, stream, dtype):
    """Rows at any alignment, and threads, warps and shared memory that the words and segments do not fill."""
    tol = 1e-9 if dtype == torch.float64 else 1e-3
    for dimension, length in itertools.product(dimensions, (2, 33, 34, 200)):
        path, decay, _ = _inputs((3,), length, dimension, block)
        _check_cuda(.2 * path, decay, None, degree, dtype, tol, stream=stream, scalar_term=scalar_term)


@skip_no_cuda
@pytest.mark.parametrize("dtype,dimension,block", [(torch.float32, 72, 24), (torch.float64, 50, 25), (torch.float32, 74, 37)])
def test_cuda_long_paths_that_fill_shared_memory(dtype, dimension, block):
    """The signatures and the decay need almost all shared memory, or a little more than there is."""
    path, decay, _ = _inputs((2,), 300, dimension, block)
    for stream in (False, True):
        _check_cuda(.1 * path, decay, None, 2, dtype, 1e-9 if dtype == torch.float64 else 2e-3, stream=stream)


@skip_no_cuda
def test_cuda_nan_stays_in_its_path():
    """All paths share the windows of time, which have to suit the fastest clock next to a NaN."""
    path, decay, _ = _inputs((3,), 40, 16, 16)
    clock = torch.tensor([40., float("nan"), .01], dtype=path.dtype)[:, None] * torch.linspace(0, 1, 40, dtype=path.dtype)
    path, decay, clock = path.cuda(), decay.cuda(), clock.cuda()
    actual = torch_api.ew_sig(path, decay, 2, clock=clock, stream=True)
    for i in (0, 2):
        torch.testing.assert_close(actual[i], torch_api.ew_sig(path[i], decay, 2, clock=clock[i], stream=True), atol=1e-9, rtol=1e-9)


@skip_no_cuda
@pytest.mark.parametrize("block,clock", [(2, "uniform"), (2, "batched"), (4, "shared")])
def test_cuda_long_paths_in_many_chunks(block, clock):
    path, decay, clock = _inputs((150,), 600, 8, block, clock)
    _check_cuda(.2 * path, decay, clock, 3, tol=1e-8, stream=True)


@skip_no_cuda
def test_cuda_smaller_last_chunk():
    """The last chunk has fewer paths than the others, and sums them in more parts."""
    path = .02 * torch.randn(2341, 1976, 7, dtype=torch.float32, device="cuda")
    decay = torch.ones(7, dtype=torch.float32, device="cuda")
    expected = torch.cat([torch_api.ew_sig(part, decay, 4) for part in path.split(600)])
    torch.testing.assert_close(torch_api.ew_sig(path, decay, 4), expected, rtol=1e-3, atol=1e-3)


@skip_no_cuda
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dimension,block,degree", [(2, 1, 3), (2, 2, 2), (9, 9, 2)])
def test_cuda_long_paths_with_extreme_decay(dimension, block, degree, dtype, stream):
    path, decay, _ = _inputs((2,), 257, dimension, block, "uniform")
    decay = torch.ones_like(decay) if block == 1 else torch.eye(block, dtype=decay.dtype).expand(decay.shape)
    clock = torch.linspace(0, 1e10, 257, dtype=torch.float64)
    _check_cuda(path, decay, clock, degree, dtype, 1e-9 if dtype == torch.float64 else 1e-3, stream=stream)


@skip_no_cuda
@pytest.mark.parametrize("block,degree,length", [(2, 3, 8), (4, 4, 8), (2, 2, 160), (2, 3, 160), (4, 4, 160), (4, 2, 300)])
@pytest.mark.parametrize("stream", [False, True])
def test_cuda_graph_replay(stream, block, degree, length):
    """A captured graph also holds for a decay and a clock other than those it was captured with."""
    captured, replayed = ([x.cuda() for x in _inputs((3,), length, 4, block, "shared", strength=s)] for s in (.1, 40.))
    replayed[0] = 2 * replayed[0]
    inputs = [x.clone() for x in captured]

    def function(path, decay, clock):
        out = pysiglib.ew_sig(path, decay, degree, clock=clock, stream=stream)
        return out, *pysiglib.ew_sig_backprop(path, out, torch.ones_like(out), decay, degree, clock=clock)

    function(*inputs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = function(*inputs)
    for x, value in zip(inputs, replayed):
        x.copy_(value)
    graph.replay()
    torch.cuda.synchronize()
    actual = [x.clone() for x in outputs]
    for a, e in zip(actual, function(*replayed)):
        torch.testing.assert_close(a, e, atol=1e-9 * float(e.abs().max()), rtol=1e-9)
