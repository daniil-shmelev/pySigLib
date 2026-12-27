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

import numpy as np
import pytest
import torch

import pysiglib
import pysiglib.torch_api as torch_api
from conftest import DEVICES, force_highway_target, highway_targets, skip_no_cuda

DTYPES = [torch.float32, torch.float64]
# dimension, degree, time_aug, lead_lag
CASES = [
    (1, 1, False, False), (1, 6, False, False), (1, 5, True, False), (1, 3, False, True),
    (2, 2, False, False), (2, 9, False, False), (3, 1, True, False), (3, 1, True, True),
    (3, 3, False, False), (3, 4, True, False), (2, 4, False, True), (2, 5, True, True),
    (5, 4, False, False), (5, 5, False, False), (9, 3, False, False), (12, 2, True, True),
]


def _tolerance(dtype):
    return 3e-5 if dtype == torch.float32 else 1e-11


def _path(shape, dtype, device="cpu", seed=5):
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=generator, dtype=dtype) * .2).cumsum(-2).to(device)


def _randn_like(x, seed=6):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(x.shape, generator=generator, dtype=x.dtype).to(x.device)


def _prefix_signatures(path, degree, scalar_term, **transform):
    """One sig call per prefix of the transformed path."""
    points = pysiglib.transform_path(path, **transform)
    return torch.stack([
        pysiglib.sig(points[..., :t, :], degree, scalar_term=scalar_term)
        for t in range(2, points.shape[-2] + 1)
    ], dim=-2)


def _prefix_backprop(path, sigs, seeds, degree, **transform):
    """Sum of one sig_backprop call per prefix of the transformed path."""
    points = pysiglib.transform_path(path, **transform)
    grads = torch.zeros_like(points)
    for t in range(sigs.shape[-2]):
        grads[..., :t + 2, :] += pysiglib.sig_backprop(
            points[..., :t + 2, :], sigs[..., t, :], seeds[..., t, :], degree)
    return pysiglib.transform_path_backprop(grads, **transform)


def _check(path, degree, scalar_term, n_jobs=1, **transform):
    tol = _tolerance(path.dtype)
    sigs = pysiglib.sig(path, degree, scalar_term=scalar_term, stream=True, n_jobs=n_jobs, **transform)
    expected = _prefix_signatures(path, degree, scalar_term, **transform)
    torch.testing.assert_close(sigs, expected, atol=tol, rtol=tol)

    seeds = _randn_like(sigs)
    grad = pysiglib.sig_backprop(path, sigs, seeds, degree, n_jobs=n_jobs, **transform)
    reference = _prefix_backprop(path, expected, seeds, degree, **transform)
    torch.testing.assert_close(grad, reference, atol=20 * tol, rtol=20 * tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scalar_term", [False, True])
@pytest.mark.parametrize("dimension,degree,time_aug,lead_lag", CASES)
def test_matches_prefixes(device, dtype, scalar_term, dimension, degree, time_aug, lead_lag):
    path = _path((2, 3, 7, dimension), dtype, device)
    for n_jobs in (1, 4):
        _check(path, degree, scalar_term, n_jobs, time_aug=time_aug, lead_lag=lead_lag, end_time=.7)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch", [1, 2, 4, 7, 17, 35])
@pytest.mark.parametrize("dimension,degree,lead_lag", [(2, 2, False), (3, 3, False), (3, 4, False), (2, 5, True)])
def test_cpu_batch_sizes(dtype, batch, dimension, degree, lead_lag):
    # Full, partial and leftover groups of the batched CPU kernels, on short and longer paths.
    for length in (3, 11):
        for scalar_term in (False, True):
            for n_jobs in (1, 2):
                _check(_path((batch, length, dimension), dtype), degree, scalar_term, n_jobs, lead_lag=lead_lag)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dimension,degree", [(1, 3), (2, 1), (2, 3)])
def test_non_finite_warning(device, dimension, degree, monkeypatch):
    monkeypatch.setenv("PYSIGLIB_CUDA_CHECK_FINITE", "1")
    path = _path((2, 6, dimension), torch.float64, device)
    path[1, 2, 0] = float("inf")
    with pytest.warns(RuntimeWarning, match="NaN or Inf"):
        pysiglib.sig(path, degree, stream=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("degree", [2, 4, 5])
def test_long_path(device, degree):
    # Longer than one CUDA time chunk.
    _check(_path((2, 150, 3), torch.float64, device) * .3, degree, False)


@skip_no_cuda
@pytest.mark.parametrize("batch,dimension,degree", [(70000, 2, 2), (3000, 9, 4)])
def test_cuda_large_batches(batch, dimension, degree):
    # Batches that need more than one kernel launch.
    path = _path((batch, 3, dimension), torch.float32)
    sigs = pysiglib.sig(path, degree, stream=True, n_jobs=-1)
    cuda_sigs = pysiglib.sig(path.cuda(), degree, stream=True)
    torch.testing.assert_close(cuda_sigs.cpu(), sigs, atol=3e-5, rtol=3e-5)
    seeds = _randn_like(sigs)
    torch.testing.assert_close(
        pysiglib.sig_backprop(path.cuda(), cuda_sigs, seeds.cuda(), degree).cpu(),
        pysiglib.sig_backprop(path, sigs, seeds, degree, n_jobs=-1), atol=2e-3, rtol=2e-3)


@skip_no_cuda
@pytest.mark.parametrize("dimension,degree", [(1300, 1), (7000, 1), (1300, 2)])
def test_cuda_wide_paths(dimension, degree):
    # Increments, or the backward pass's gradients, do not fit in shared memory.
    path = _path((1, 3, dimension), torch.float64) * .1
    sigs = pysiglib.sig(path, degree, stream=True)
    cuda_sigs = pysiglib.sig(path.cuda(), degree, stream=True)
    torch.testing.assert_close(cuda_sigs.cpu(), sigs, atol=1e-11, rtol=1e-11)
    seeds = _randn_like(sigs)
    torch.testing.assert_close(
        pysiglib.sig_backprop(path.cuda(), cuda_sigs, seeds.cuda(), degree).cpu(),
        pysiglib.sig_backprop(path, sigs, seeds, degree), atol=1e-9, rtol=1e-9)


def test_cpu_targets():
    path = _path((3, 9, 3), torch.float64)
    for target in highway_targets().values():
        with force_highway_target(target):
            for degree in (2, 3, 4, 6):
                _check(path, degree, False)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_numpy_and_noncontiguous_inputs(dtype):
    path = np.random.default_rng(1).normal(size=(3, 6, 4)).astype(dtype)
    sigs = pysiglib.sig(path[..., ::2], 3, stream=True)
    assert isinstance(sigs, np.ndarray) and sigs.dtype == dtype
    np.testing.assert_array_equal(sigs, pysiglib.sig(path[..., ::2].copy(), 3, stream=True))
    grad = pysiglib.sig_backprop(path[..., ::2], sigs, np.ones_like(sigs), 3)
    assert grad.shape == (3, 6, 2)
    # An unbatched path has no batch dimension in the output either.
    np.testing.assert_allclose(pysiglib.sig(path[0, :, ::2], 3, stream=True), sigs[0], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scalar_term", [False, True])
@pytest.mark.parametrize("shape,degree,lead_lag,steps", [
    ((2, 1, 3), 2, False, 0), ((2, 1, 3), 2, True, 0), ((2, 0, 3), 2, True, 0),
    ((0, 5, 3), 2, False, 4), ((2, 5, 3), 0, False, 4), ((2, 2, 3), 2, True, 2),
])
def test_edge_shapes(device, scalar_term, shape, degree, lead_lag, steps):
    path = _path(shape, torch.float64, device)
    sigs = pysiglib.sig(path, degree, scalar_term=scalar_term, lead_lag=lead_lag, stream=True)
    width = pysiglib.sig_length(6 if lead_lag else 3, degree, scalar_term=scalar_term)
    assert sigs.shape == (shape[0], steps, width)
    if scalar_term:
        assert (sigs[..., 0] == 1).all()
    grad = pysiglib.sig_backprop(path, sigs, torch.ones_like(sigs), degree, lead_lag=lead_lag)
    assert grad.shape == path.shape
    if steps == 0 or degree == 0:
        assert not grad.any()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("degree", [2, 3, 5])
def test_torch_gradcheck(device, degree):
    path = _path((2, 5, 2), torch.float64, device).requires_grad_()
    assert torch.autograd.gradcheck(
        lambda x: torch_api.sig(x, degree, time_aug=True, stream=True), path, atol=1e-6, fast_mode=False)


def test_default_is_unchanged():
    path = _path((2, 6, 3), torch.float64)
    torch.testing.assert_close(pysiglib.sig(path, 3, stream=False), pysiglib.sig(path, 3), atol=0, rtol=0)
    torch.testing.assert_close(pysiglib.sig(path, 3, stream=True)[:, -1], pysiglib.sig(path, 3))


@pytest.mark.parametrize("api", [pysiglib, torch_api])
def test_invalid_arguments(api):
    path = _path((2, 6, 2), torch.float64)
    with pytest.raises(TypeError, match="stream"):
        api.sig(path, 3, stream=1)
    with pytest.raises(ValueError, match="stream=True"):
        api.sig(path, 3, stream=True, method="ps")
    with pytest.raises(ValueError, match="stream=True"):
        api.log_sig(path, 3, stream=True, sig_method="ps")


@skip_no_cuda
def test_cuda_streams_and_graph_capture():
    # The kernels run on the caller's CUDA stream and can be captured in a graph.
    path, other = (_path((64, 100, 3), torch.float64, "cuda", seed=s) for s in (1, 2))
    seeds = _randn_like(pysiglib.sig(path, 4, stream=True))

    def run(x):
        sigs = pysiglib.sig(x, 4, stream=True)
        return sigs, pysiglib.sig_backprop(x, sigs, seeds, 4)

    expected = [run(x) for x in (path, other)]
    torch.cuda.synchronize()
    streams = [torch.cuda.Stream() for _ in range(2)]
    for _ in range(3):
        actual = []
        for cuda_stream, x in zip(streams, (path, other)):
            with torch.cuda.stream(cuda_stream):
                # Overwriting the input afterwards on the same CUDA stream must not affect the result.
                local = x.clone()
                actual.append(run(local))
                local.zero_()
        for cuda_stream in streams:
            cuda_stream.synchronize()
        for a, e in zip(actual, expected):
            torch.testing.assert_close(a, e, atol=1e-9, rtol=1e-9)

    x = path.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(x)
    x.copy_(other)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, expected[1], atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scalar_term", [False, True])
@pytest.mark.parametrize("dimension,degree,time_aug,lead_lag", [
    (1, 16, False, False), (1, 17, True, False), (1, 18, False, True), (2, 17, False, False), (1, 40, False, False)])
def test_high_degree(device, scalar_term, dimension, degree, time_aug, lead_lag):
    # Above degree 16, CUDA uses the kernel for general segment exponentials.
    if device == "cuda" and dimension == 2:
        path = _path((2, 4, dimension), torch.float64)
        sigs = pysiglib.sig(path, degree, scalar_term=scalar_term, stream=True)
        torch.testing.assert_close(pysiglib.sig(path.cuda(), degree, scalar_term=scalar_term, stream=True).cpu(), sigs)
        return
    _check(_path((2, 5, dimension), torch.float64, device), degree, scalar_term, time_aug=time_aug, lead_lag=lead_lag)


@skip_no_cuda
def test_cuda_graph_capture_degree_zero():
    path = _path((2, 5, 2), torch.float64, "cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sigs = pysiglib.sig(path, 0, scalar_term=True, stream=True)
    sigs.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert sigs.shape == (2, 4, 1) and (sigs == 1).all()
