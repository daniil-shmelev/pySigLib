# Copyright 2025 Daniil Shmelev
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
from conftest import DEVICES, assert_device, finite_difference_sig_kernel_gram


def _assert_grad_close(expected, actual, dtype):
    actual_np = actual.detach().cpu().numpy() if hasattr(actual, "cpu") else np.asarray(actual)
    expected_np = np.asarray(expected, dtype=np.float64)
    if dtype == torch.float32:
        np.testing.assert_allclose(actual_np, expected_np, rtol=1e-3, atol=1e-3)
    else:
        np.testing.assert_allclose(actual_np, expected_np, rtol=1e-6, atol=1e-6)


def _rand_tensor(shape, *, device, dtype, seed, scale=0.5):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.uniform(0.0, scale, size=shape), dtype=dtype, device=device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dyadic_order", range(3))
def test_sig_kernel_gram_backprop_batch(device, dtype, dyadic_order):
    X = _rand_tensor((4, 8, 5), device=device, dtype=dtype, seed=111)
    Y = _rand_tensor((4, 15, 5), device=device, dtype=dtype, seed=112)
    derivs = torch.ones((4, 4), device=device, dtype=dtype)

    d1 = finite_difference_sig_kernel_gram(X, Y, dyadic_order)
    d2 = finite_difference_sig_kernel_gram(Y, X, dyadic_order)
    d3, d4 = pysiglib.sig_kernel_gram_backprop(
        derivs, X, Y, dyadic_order=dyadic_order, left_deriv=True, right_deriv=True
    )
    assert_device(d3, device)
    assert_device(d4, device)
    d5, d6 = pysiglib.sig_kernel_gram_backprop(
        derivs, X, Y, dyadic_order=dyadic_order, left_deriv=True, right_deriv=True, max_batch=2
    )

    _assert_grad_close(d1, d3, dtype)
    _assert_grad_close(d2, d4, dtype)
    _assert_grad_close(d1, d5, dtype)
    _assert_grad_close(d2, d6, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dyadic_order", range(3))
def test_sig_kernel_gram_backprop_batch_time_aug(device, dtype, dyadic_order):
    X = _rand_tensor((4, 8, 5), device=device, dtype=dtype, seed=211)
    Y = _rand_tensor((4, 15, 5), device=device, dtype=dtype, seed=212)
    derivs = torch.ones((4, 4), device=device, dtype=dtype)

    d1 = finite_difference_sig_kernel_gram(X, Y, dyadic_order, time_aug=True)
    d2 = finite_difference_sig_kernel_gram(Y, X, dyadic_order, time_aug=True)
    d3, d4 = pysiglib.sig_kernel_gram_backprop(
        derivs, X, Y, dyadic_order=dyadic_order, time_aug=True, left_deriv=True, right_deriv=True
    )
    assert_device(d3, device)
    assert_device(d4, device)

    _assert_grad_close(d1, d3, dtype)
    _assert_grad_close(d2, d4, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dyadic_order", range(3))
def test_sig_kernel_gram_backprop_batch_lead_lag(device, dtype, dyadic_order):
    X = _rand_tensor((4, 5, 2), device=device, dtype=dtype, seed=311)
    Y = _rand_tensor((4, 10, 2), device=device, dtype=dtype, seed=312)
    derivs = torch.ones((4, 4), device=device, dtype=dtype)

    d1 = finite_difference_sig_kernel_gram(X, Y, dyadic_order, lead_lag=True)
    d2 = finite_difference_sig_kernel_gram(Y, X, dyadic_order, lead_lag=True)
    d3, d4 = pysiglib.sig_kernel_gram_backprop(
        derivs, X, Y, dyadic_order=dyadic_order, lead_lag=True, left_deriv=True, right_deriv=True
    )
    assert_device(d3, device)
    assert_device(d4, device)

    _assert_grad_close(d1, d3, dtype)
    _assert_grad_close(d2, d4, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dyadic_order", range(3))
def test_sig_kernel_gram_backprop_batch_time_aug_lead_lag(device, dtype, dyadic_order):
    X = _rand_tensor((4, 5, 2), device=device, dtype=dtype, seed=411)
    Y = _rand_tensor((4, 10, 2), device=device, dtype=dtype, seed=412)
    derivs = torch.ones((4, 4), device=device, dtype=dtype)

    d1 = finite_difference_sig_kernel_gram(X, Y, dyadic_order, time_aug=True, lead_lag=True)
    d2 = finite_difference_sig_kernel_gram(Y, X, dyadic_order, time_aug=True, lead_lag=True)
    d3, d4 = pysiglib.sig_kernel_gram_backprop(
        derivs, X, Y, dyadic_order=dyadic_order, time_aug=True, lead_lag=True, left_deriv=True, right_deriv=True
    )
    assert_device(d3, device)
    assert_device(d4, device)

    _assert_grad_close(d1, d3, dtype)
    _assert_grad_close(d2, d4, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dyadic_order", range(3))
def test_sig_kernel_gram_backprop_batch_torch_api(device, dtype, dyadic_order):
    X = _rand_tensor((4, 8, 5), device=device, dtype=dtype, seed=511)
    Y = _rand_tensor((4, 15, 5), device=device, dtype=dtype, seed=512)
    derivs = torch.ones((4, 4), device=device, dtype=dtype)

    d1 = finite_difference_sig_kernel_gram(X, Y, dyadic_order)
    d2 = finite_difference_sig_kernel_gram(Y, X, dyadic_order)
    X.requires_grad_()
    Y.requires_grad_()
    K = pysiglib.torch_api.sig_kernel_gram(X, Y, dyadic_order=dyadic_order)
    assert_device(K, device)
    K.backward(derivs)
    d3, d4 = X.grad, Y.grad

    _assert_grad_close(d1, d3, dtype)
    _assert_grad_close(d2, d4, dtype)
