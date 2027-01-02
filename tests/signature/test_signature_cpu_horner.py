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


def _append_segment(signature, increment, dimension, degree, scalar_term):
    """Chen product with the tensor exponential of one increment."""
    levels = [increment]
    for k in range(2, degree + 1):
        levels.append((levels[-1].unsqueeze(-1) * increment.unsqueeze(-2) / k).flatten(-2))
    if scalar_term:
        levels.insert(0, torch.ones_like(increment[..., :1]))
    return torch_api.sig_combine(signature, torch.cat(levels, dim=-1), dimension, degree)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scalar_term", [False, True])
@pytest.mark.parametrize("dimension,degree,time_aug,lead_lag", [
    (1, 1, False, False), (1, 8, False, False), (2, 8, False, False),
    (3, 4, False, False), (3, 6, False, False), (4, 5, False, False),
    (6, 4, False, False), (8, 6, False, False), (24, 2, False, False), (2, 5, True, False),
    (2, 4, False, True), (2, 4, True, True), (1, 5, True, True),
])
def test_cpu_horner_reverse_matches_combine_autograd(dtype, scalar_term, dimension, degree, time_aug, lead_lag):
    generator = torch.Generator().manual_seed(721)
    storage = torch.randn((1, 3, 9, 2 * dimension), generator=generator, dtype=dtype) * .03
    path = storage[..., ::2].requires_grad_()
    transformed = path.reshape(3, 9, dimension)
    if lead_lag:
        lag = torch.cat((transformed[:, :-1].repeat_interleave(2, dim=1), transformed[:, -1:]), dim=1)
        lead = torch.cat((transformed[:, :1], transformed[:, 1:].repeat_interleave(2, dim=1)), dim=1)
        transformed = torch.cat((lag, lead), dim=-1)
    if time_aug:
        time = torch.linspace(0, .7, transformed.shape[1], dtype=dtype).reshape(1, -1, 1)
        transformed = torch.cat((transformed, time.expand(3, -1, -1)), dim=-1)
    channels = transformed.shape[-1]
    width = pysiglib.sig_length(channels, degree, scalar_term=scalar_term)
    reference = torch.zeros((3, width), dtype=dtype)
    if scalar_term:
        reference[:, 0] = 1
    for increment in transformed.diff(dim=1).unbind(dim=1):
        reference = _append_segment(reference, increment, channels, degree, scalar_term)
    seeds = torch.randn((1, 3, 2 * width), generator=generator, dtype=dtype)[..., ::2]
    expected, = torch.autograd.grad(reference, path, seeds.reshape(3, width))
    options = dict(time_aug=time_aug, lead_lag=lead_lag, end_time=.7, method="horner")
    signature = pysiglib.sig(path.detach(), degree, scalar_term=scalar_term, **options)
    saved = [value.detach().clone() for value in (path, signature, seeds)]
    tolerance = 2e-5 if dtype == torch.float32 else 2e-10
    for jobs in [1, 4]:
        actual = pysiglib.sig_backprop(path.detach(), signature, seeds, degree, n_jobs=jobs, **options)
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
        numpy_result = pysiglib.sig_backprop(path.detach().numpy(), signature.numpy(), seeds.numpy(),
                                            degree, n_jobs=jobs, **options)
        np.testing.assert_allclose(numpy_result, expected.numpy(), atol=tolerance, rtol=tolerance)
    result = torch_api.sig(path, degree, scalar_term=scalar_term, n_jobs=4, **options)
    gradient, = torch.autograd.grad(result, path, seeds)
    torch.testing.assert_close(gradient, expected, atol=tolerance, rtol=tolerance)
    for value, original in zip((path, signature, seeds), saved):
        torch.testing.assert_close(value, original, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scalar_term", [False, True])
@pytest.mark.parametrize("batch,dimension,degree", [
    (8, 3, 4), (9, 3, 4), (8, 3, 5), (9, 3, 5), (8, 4, 6), (16, 4, 6), (17, 4, 6),
])
def test_cpu_horner_reverse_simd_boundary(dtype, scalar_term, batch, dimension, degree):
    generator = torch.Generator().manual_seed(731)
    path = torch.randn((batch, 17, dimension), generator=generator, dtype=dtype) * .03
    signature = pysiglib.sig(path, degree, scalar_term=scalar_term, method="horner")
    seeds = torch.randn(signature.shape, generator=generator, dtype=dtype)
    expected = torch.stack([pysiglib.sig_backprop(x, s, g, degree, method="horner")
                            for x, s, g in zip(path, signature, seeds)])
    tolerance = 2e-5 if dtype == torch.float32 else 2e-11
    for jobs in [1, 4, 8]:
        parallel_signature = pysiglib.sig(path, degree, scalar_term=scalar_term, method="horner", n_jobs=jobs)
        torch.testing.assert_close(parallel_signature, signature, atol=tolerance, rtol=tolerance)
        actual = pysiglib.sig_backprop(path, signature, seeds, degree, method="horner", n_jobs=jobs)
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scalar_term", [False, True])
@pytest.mark.parametrize("dimension,degree,time_aug", [
    (2, 3, False), (3, 3, False), (5, 3, False), (8, 3, False), (12, 3, False),
    (2, 4, False), (3, 4, False), (4, 4, False), (5, 4, False), (6, 4, False), (8, 4, False), (10, 4, False),
    (4, 3, True), (4, 4, True),
])
def test_cpu_horner_single_path_transposed_matches_autograd(dtype, scalar_term, dimension, degree, time_aug):
    generator = torch.Generator().manual_seed(741)
    # Run a deeper degree first to exercise stack-buffer reuse paths cleanly.
    warmup = torch.randn((4, 16, 4), generator=generator, dtype=dtype) * .03
    wsig = pysiglib.sig(warmup, 6, scalar_term=False, method="horner")
    wgrad = torch.randn(wsig.shape, generator=generator, dtype=dtype)
    _ = pysiglib.sig_backprop(warmup, wsig, wgrad, 6, method="horner")

    path = (torch.randn((1, 17, dimension), generator=generator, dtype=dtype) * .04).requires_grad_()
    transformed = path.reshape(1, 17, dimension)
    if time_aug:
        time = torch.linspace(0, 1.0, 17, dtype=dtype).reshape(1, -1, 1)
        transformed = torch.cat((transformed, time), dim=-1)
    channels = transformed.shape[-1]
    width = pysiglib.sig_length(channels, degree, scalar_term=scalar_term)
    reference = torch.zeros((1, width), dtype=dtype)
    if scalar_term:
        reference[:, 0] = 1
    for increment in transformed.diff(dim=1).unbind(dim=1):
        reference = _append_segment(reference, increment, channels, degree, scalar_term)
    seeds = torch.randn((1, width), generator=generator, dtype=dtype)
    expected_grad, = torch.autograd.grad(reference, path, seeds)

    actual_sig = pysiglib.sig(path.detach(), degree, time_aug=time_aug, scalar_term=scalar_term, method="horner")
    actual_grad = pysiglib.sig_backprop(path.detach(), actual_sig, seeds, degree, time_aug=time_aug, method="horner")
    tolerance = 2e-5 if dtype == torch.float32 else 2e-11
    torch.testing.assert_close(actual_sig, reference.detach(), atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(actual_grad, expected_grad, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scalar_term", [False, True])
@pytest.mark.parametrize("dimension,length", [
    (2, 2), (5, 3), (5, 70), (10, 68), (16, 66), (20, 66),
])
def test_cpu_horner_quadratic_backprop_matches_autograd(dtype, scalar_term, dimension, length):
    generator = torch.Generator().manual_seed(751)
    path = (torch.randn((9, length, dimension), generator=generator, dtype=dtype) * .05).requires_grad_()
    width = pysiglib.sig_length(dimension, 2, scalar_term=scalar_term)
    reference = torch.zeros((9, width), dtype=dtype)
    if scalar_term:
        reference[:, 0] = 1
    for increment in path.diff(dim=1).unbind(dim=1):
        reference = _append_segment(reference, increment, dimension, 2, scalar_term)
    seeds = torch.randn((9, width), generator=generator, dtype=dtype)
    expected_grad, = torch.autograd.grad(reference, path, seeds)

    tolerance = 2e-5 if dtype == torch.float32 else 2e-11
    for jobs in [1, 4]:
        actual_sig = pysiglib.sig(path.detach(), 2, scalar_term=scalar_term, method="horner", n_jobs=jobs)
        actual_grad = pysiglib.sig_backprop(path.detach(), actual_sig, seeds, 2,
                                            method="horner", n_jobs=jobs)
        torch.testing.assert_close(actual_sig, reference.detach(), atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(actual_grad, expected_grad, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cpu_horner_quadratic_backprop_large_skew_overflow_safe(dtype):
    scale = 1e37 if dtype == torch.float32 else 1e307
    path = torch.tensor([[[0.0, 0.0], [1.0, 2.0], [3.0, 1.0], [2.0, 4.0]]], dtype=dtype)
    sig = pysiglib.sig(path, 2, scalar_term=False, method="horner")
    seeds = torch.tensor([[0.0, 0.0, 0.0, scale, -scale, 0.0]], dtype=dtype)
    grad = pysiglib.sig_backprop(path, sig, seeds, 2, method="horner")
    assert torch.isfinite(grad).all()
    # Interior vertices have dL/dx_i = 0.5 * (G - G^T) (x_{i+1} - x_{i-1}) with skew[0,1] = scale.
    expected_v1 = torch.tensor([scale * (1.0 - 0.0), -scale * (3.0 - 0.0)], dtype=dtype)
    expected_v2 = torch.tensor([scale * (4.0 - 2.0), -scale * (2.0 - 1.0)], dtype=dtype)
    torch.testing.assert_close(grad[0, 1], expected_v1, atol=0, rtol=1e-6)
    torch.testing.assert_close(grad[0, 2], expected_v2, atol=0, rtol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("batch,dimension,degree", [
    (5, 5, 4), (7, 5, 4), (9, 5, 4), (17, 5, 4),
    (5, 6, 4), (9, 8, 4), (9, 10, 4), (9, 20, 2),
])
def test_cpu_horner_lane_batch_blocking_matches_single(dtype, batch, dimension, degree):
    generator = torch.Generator().manual_seed(761)
    path = torch.randn((batch, 19, dimension), generator=generator, dtype=dtype) * .03
    sig = pysiglib.sig(path, degree, scalar_term=False, method="horner")
    seeds = torch.randn(sig.shape, generator=generator, dtype=dtype)
    expected_sig = torch.stack([pysiglib.sig(x, degree, scalar_term=False, method="horner") for x in path])
    expected_grad = torch.stack([pysiglib.sig_backprop(x, s, g, degree, method="horner")
                                 for x, s, g in zip(path, expected_sig, seeds)])
    tolerance = 2e-5 if dtype == torch.float32 else 2e-11
    for jobs in [1, 4]:
        actual_sig = pysiglib.sig(path, degree, scalar_term=False, method="horner", n_jobs=jobs)
        actual_grad = pysiglib.sig_backprop(path, actual_sig, seeds, degree,
                                            method="horner", n_jobs=jobs)
        torch.testing.assert_close(actual_sig, expected_sig, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(actual_grad, expected_grad, atol=tolerance, rtol=tolerance)



