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

"""``stream=True`` on every signature type, checked against one call per prefix of the path."""

import numpy as np
import pytest
import torch

import pysiglib
import pysiglib.torch_api as torch_api
from conftest import DEVICES, skip_no_cuda

# name: (function, options, whether it accepts a correction)
KINDS = {
    "sig": ("sig", {}, True),
    "branched_sig": ("branched_sig", {}, True),
    "planar_sig": ("branched_sig", dict(planar=True), True),
    "branched_log_sig": ("branched_log_sig", dict(method=0), True),
    **{f"log_sig_{m}": ("log_sig", dict(method=m), m < 3) for m in range(4)},
    **{f"planar_log_sig_{m}": ("branched_log_sig", dict(planar=True, method=m), m < 3) for m in range(4)},
}
CORRECTED = [name for name, kind in KINDS.items() if kind[2]]
HAS_SCALAR = [name for name, kind in KINDS.items() if kind[1].get("method", 0) == 0]
DTYPES = [torch.float32, torch.float64]


def _call(kind, api, path, degree, **options):
    name, fixed, _ = KINDS[kind]
    dimension = path.shape[-1]
    dimension = 2 * dimension if options.get("lead_lag") else dimension
    dimension += bool(options.get("time_aug"))
    if name == "log_sig":
        pysiglib.prepare_log_sig(dimension, degree, fixed["method"])
    elif name == "branched_sig":
        pysiglib.prepare_branched_sig(dimension, degree, **fixed)
    elif name == "branched_log_sig":
        pysiglib.prepare_branched_log_sig(dimension, degree, **fixed)
    return getattr(api, name)(path, degree, **fixed, **options)


def _randn(shape, dtype, device="cpu", seed=5):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=dtype).to(device)


def _path(shape, dtype, device="cpu"):
    return (_randn(shape, dtype) * .3).cumsum(-2).to(device).requires_grad_()


def _prefixes(kind, path, degree, correction=None, time_aug=False, lead_lag=False, end_time=1., **options):
    if correction is None:
        points = torch_api.transform_path(path, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time)
        rows = [_call(kind, torch_api, points[..., :t, :], degree, **options) for t in range(2, points.shape[-2] + 1)]
    else:
        # Corrections index the original channels, so time is added by the call itself.
        steps = path.shape[-2] - 1
        rows = [
            _call(kind, torch_api, path[..., :t + 1, :], degree, time_aug=time_aug, end_time=end_time * t / steps,
                  correction=correction if correction.ndim == 1 else correction[..., :t, :], **options)
            for t in range(1, steps + 1)]
    return torch.stack(rows, dim=-2)


def _check(kind, path, degree, n_jobs=1, **options):
    tol = 1e-3 if path.dtype == torch.float32 else 1e-10
    actual = _call(kind, torch_api, path, degree, stream=True, n_jobs=n_jobs, **options)
    expected = _prefixes(kind, path, degree, **options)
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    seeds = _randn(actual.shape, actual.dtype, actual.device, seed=6)
    grad, = torch.autograd.grad(actual, path, seeds)
    expected_grad, = torch.autograd.grad(expected, path, seeds)
    torch.testing.assert_close(grad, expected_grad, atol=20 * tol, rtol=20 * tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dimension,degree,time_aug,lead_lag", [
    (1, 1, False, False), (1, 3, False, False), (2, 1, True, False), (2, 2, True, True),
    (2, 3, False, False), (2, 4, False, False), (3, 3, True, False), (1, 3, False, True),
])
def test_matches_prefixes(kind, dtype, device, dimension, degree, time_aug, lead_lag):
    options = dict(time_aug=time_aug, lead_lag=lead_lag, end_time=.7)
    _check(kind, _path((2, 3, 6, dimension), dtype, device), degree, n_jobs=2, **options)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", CORRECTED)
@pytest.mark.parametrize("shape", ["constant", "segment", "batch"])
@pytest.mark.parametrize("dimension,degree,levels,time_aug", [
    (1, 3, 2, False), (2, 2, 2, False), (2, 3, 3, True), (2, 4, 2, False)])
def test_matches_prefixes_with_correction(kind, shape, dtype, device, dimension, degree, levels, time_aug):
    width = sum(dimension ** k for k in range(2, levels + 1))
    leading = {"constant": (), "segment": (5,), "batch": (5, 5)}[shape]
    correction = .1 * _randn((*leading, width), dtype, device, seed=7)
    path = _path((5, 6, dimension), dtype, device)
    for n_jobs in (1, 3):
        _check(kind, path, degree, n_jobs, correction=correction, time_aug=time_aug, end_time=.7)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", HAS_SCALAR)
@pytest.mark.parametrize("corrected", [False, True])
def test_scalar_term(kind, corrected, device):
    path = _path((3, 5, 2), torch.float64, device)
    options = dict(correction=.1 * _randn((4,), torch.float64, device)) if corrected else {}
    _check(kind, path, 3, scalar_term=True, **options)
    full = _call(kind, torch_api, path, 3, stream=True, scalar_term=True, **options)
    stripped = _call(kind, torch_api, path, 3, stream=True, **options)
    torch.testing.assert_close(full[..., 1:], stripped)
    assert (full[..., 0] == (0 if "log" in kind else 1)).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("batch", [1, 9, 19])
def test_long_paths_and_last_row(kind, batch, device):
    path = _path((batch, 70, 2), torch.float64, device) * .3
    rows = _call(kind, torch_api, path, 3, stream=True, n_jobs=2)
    torch.testing.assert_close(rows[:, -1], _call(kind, torch_api, path, 3), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(rows[:, 30], _call(kind, torch_api, path[:, :32], 3), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape,lead_lag,steps", [
    ((2, 1, 2), False, 0), ((2, 1, 2), True, 0), ((0, 4, 2), False, 3), ((4, 2), True, 6)])
def test_shapes(kind, device, shape, lead_lag, steps):
    path = _path(shape, torch.float64, device)
    rows = _call(kind, torch_api, path, 2, stream=True, lead_lag=lead_lag)
    width = _call(kind, torch_api, _path((2, 2), torch.float64, device), 2, lead_lag=lead_lag).shape[-1]
    assert rows.shape == (*shape[:-2], steps, width)
    grad, = torch.autograd.grad(rows.sum(), path)
    assert grad.shape == path.shape and (steps or not grad.any())


@pytest.mark.parametrize("kind", KINDS)
def test_numpy_matches_torch(kind):
    path = _path((3, 5, 2), torch.float64).detach()
    actual = _call(kind, pysiglib, path.numpy(), 3, stream=True)
    assert isinstance(actual, np.ndarray)
    np.testing.assert_array_equal(actual, _call(kind, torch_api, path, 3, stream=True))
    with pytest.raises(TypeError, match="stream"):
        _call(kind, torch_api, path, 3, stream=1)


@pytest.mark.parametrize("scalar_term", [False, True])
@pytest.mark.parametrize("api", [pysiglib, torch_api])
def test_warns_on_overflow_in_any_prefix(api, scalar_term):
    path = _path((3, 6, 2), torch.float32).detach()
    path[1, 2:] += 1e30
    path = path.numpy() if api is pysiglib else path
    with pytest.warns(RuntimeWarning, match="NaN or Inf"):
        rows = np.asarray(api.sig(path, 3, stream=True, scalar_term=scalar_term))
    np.testing.assert_array_equal(np.isfinite(rows).all(-1), [[True] * 5, [True] + [False] * 4, [True] * 5])


@pytest.mark.parametrize("kind", ["sig", "branched_sig", "planar_sig"])
def test_backprop_rejects_wrong_rows(kind):
    path = _path((2, 6, 2), torch.float64).detach()
    rows = _call(kind, pysiglib, path, 3, stream=True)
    name, options, _ = KINDS[kind]
    for bad in (rows[:, 1:], rows[:1]):
        with pytest.raises(ValueError, match="one per path segment"):
            getattr(pysiglib, name + "_backprop")(path, bad, bad, 3, **options)


@skip_no_cuda
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("corrected", [False, True])
def test_cuda_graph_replay(kind, corrected):
    """The kernels run on the caller's CUDA stream and can be captured in a graph."""
    if corrected and kind not in CORRECTED:
        pytest.skip("no corrections")
    if kind == "log_sig_0":
        pytest.skip("sig_to_log_sig(method=0) uploads a temporary host table, which a replayed graph cannot read")
    options = dict(stream=True)
    if corrected:
        options["correction"] = .1 * _randn((8,), torch.float64, "cuda")[:4]
    first, second = (_randn((3, 9, 2), torch.float64, "cuda", seed=s).requires_grad_() for s in (1, 2))

    def run(x):
        rows = _call(kind, torch_api, x, 3, **options)
        return rows.detach(), torch.autograd.grad(rows, x, torch.ones_like(rows))[0]

    run(first)
    expected = run(second)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(first)
    with torch.no_grad():
        first.copy_(second)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, expected, atol=1e-10, rtol=1e-10)


@pytest.mark.skipif(not pysiglib.BUILT_WITH_JAX_FFI, reason="pysiglib built without JAX FFI")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("transform", ["none", "time_aug", "lead_lag", "correction"])
def test_jax(kind, transform):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import pysiglib.jax_api as jax_api

    if transform == "correction" and kind not in CORRECTED:
        pytest.skip("no corrections")
    path = _path((3, 6, 2), torch.float64)
    options, jax_options = dict(stream=True), dict(stream=True)
    if transform == "correction":
        correction = .1 * _randn((4,), torch.float64)
        options["correction"], jax_options["correction"] = correction, jax.numpy.asarray(correction.numpy())
    elif transform != "none":
        options[transform] = jax_options[transform] = True
    expected = _call(kind, torch_api, path, 3, **options)
    seeds = _randn(expected.shape, torch.float64, seed=6)
    expected_grad, = torch.autograd.grad(expected, path, seeds)

    x = jax.numpy.asarray(path.detach().numpy())
    fn = lambda p: _call(kind, jax_api, p, 3, **jax_options)
    for call in (fn, jax.jit(fn), jax.vmap(fn)):
        actual, vjp = jax.vjp(call, x)
        np.testing.assert_allclose(actual, expected.detach(), rtol=1e-10, atol=1e-10)
        grad, = vjp(jax.numpy.asarray(seeds.numpy()))
        np.testing.assert_allclose(grad, expected_grad, rtol=1e-9, atol=1e-9)
    if transform != "time_aug" or KINDS[kind][1].get("method") != 3:  # these need two points to add time
        assert fn(x[:, :1]).shape == (3, 0, expected.shape[-1])
