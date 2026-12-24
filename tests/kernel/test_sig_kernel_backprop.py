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
from conftest import DEVICES, assert_device, finite_difference_sig_kernel


def _assert_grad_close(expected, actual, dtype):
    actual_np = actual.detach().cpu().numpy() if hasattr(actual, "cpu") else np.asarray(actual)
    expected_np = np.asarray(expected, dtype=np.float64)
    if dtype == torch.float32:
        np.testing.assert_allclose(actual_np, expected_np, rtol=1e-3, atol=1e-3)
    else:
        np.testing.assert_allclose(actual_np, expected_np, rtol=1e-6, atol=1e-6)


def _rand_tensor(shape, *, device, dtype, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    arr = rng.uniform(0.0, scale, size=shape)
    return torch.tensor(arr, dtype=dtype, device=device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(("len1", "len2"), [(20, 20), (20, 6), (6, 20)])
@pytest.mark.parametrize("dyadic_order", range(3))
def test_sig_kernel_backprop_1(device, dtype, len1, len2, dyadic_order):
    X = _rand_tensor((len1, 5), device=device, dtype=dtype, seed=101, scale=0.5)
    Y = _rand_tensor((len2, 5), device=device, dtype=dtype, seed=102, scale=0.5)
    derivs = torch.ones(1, device=device, dtype=dtype)

    d1 = finite_difference_sig_kernel(X, Y, dyadic_order)
    d2 = finite_difference_sig_kernel(Y, X, dyadic_order)
    d3, d4 = pysiglib.sig_kernel_backprop(
        derivs, X, Y, dyadic_order=dyadic_order, left_deriv=True, right_deriv=True
    )
    assert_device(d3, device)
    assert_device(d4, device)

    _assert_grad_close(d1, d3, dtype)
    _assert_grad_close(d2, d4, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dyadic_order", range(3))
def test_sig_kernel_backprop_batch(device, dtype, dyadic_order):
    X = _rand_tensor((8, 10, 5), device=device, dtype=dtype, seed=201, scale=0.5)
    Y = _rand_tensor((8, 20, 5), device=device, dtype=dtype, seed=202, scale=0.5)
    derivs = torch.ones(8, device=device, dtype=dtype)

    d1 = finite_difference_sig_kernel(X, Y, dyadic_order)
    d2 = finite_difference_sig_kernel(Y, X, dyadic_order)
    d3, d4 = pysiglib.sig_kernel_backprop(
        derivs, X, Y, dyadic_order=dyadic_order, left_deriv=True, right_deriv=True
    )
    assert_device(d3, device)
    assert_device(d4, device)

    _assert_grad_close(d1, d3, dtype)
    _assert_grad_close(d2, d4, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dyadic_order", range(3))
def test_sig_kernel_scaled_linear_backprop_batch(device, dtype, dyadic_order):
    X = _rand_tensor((8, 10, 5), device=device, dtype=dtype, seed=301, scale=0.5)
    Y = _rand_tensor((8, 20, 5), device=device, dtype=dtype, seed=302, scale=0.5)
    derivs = torch.ones(8, device=device, dtype=dtype)

    kernel = pysiglib.ScaledLinearKernel(0.5)

    d1 = finite_difference_sig_kernel(X, Y, dyadic_order, static_kernel=kernel)
    d2 = finite_difference_sig_kernel(Y, X, dyadic_order, static_kernel=kernel)
    d3, d4 = pysiglib.sig_kernel_backprop(
        derivs, X, Y, dyadic_order=dyadic_order, left_deriv=True, right_deriv=True, static_kernel=kernel
    )
    assert_device(d3, device)
    assert_device(d4, device)

    _assert_grad_close(d1, d3, dtype)
    _assert_grad_close(d2, d4, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dyadic_order", range(3))
def test_sig_kernel_rbf_backprop_batch(device, dtype, dyadic_order):
    X = _rand_tensor((8, 10, 5), device=device, dtype=dtype, seed=401, scale=0.5)
    Y = _rand_tensor((8, 20, 5), device=device, dtype=dtype, seed=402, scale=0.5)
    derivs = torch.ones(8, device=device, dtype=dtype)

    kernel = pysiglib.RBFKernel(0.5)

    d1 = finite_difference_sig_kernel(X, Y, dyadic_order, static_kernel=kernel)
    d2 = finite_difference_sig_kernel(Y, X, dyadic_order, static_kernel=kernel)
    d3, d4 = pysiglib.sig_kernel_backprop(
        derivs, X, Y, dyadic_order=dyadic_order, left_deriv=True, right_deriv=True, static_kernel=kernel
    )
    assert_device(d3, device)
    assert_device(d4, device)
    _, d5 = pysiglib.sig_kernel_backprop(
        derivs, X, Y, dyadic_order=dyadic_order, left_deriv=False, right_deriv=True, static_kernel=kernel
    )

    _assert_grad_close(d1, d3, dtype)
    _assert_grad_close(d2, d4, dtype)
    _assert_grad_close(d2, d5, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dyadic_order", range(3))
def test_sig_kernel_backprop_batch_time_aug(device, dtype, dyadic_order):
    X = _rand_tensor((8, 10, 5), device=device, dtype=dtype, seed=501, scale=0.5)
    Y = _rand_tensor((8, 20, 5), device=device, dtype=dtype, seed=502, scale=0.5)
    derivs = torch.ones(8, device=device, dtype=dtype)

    d1 = finite_difference_sig_kernel(X, Y, dyadic_order, time_aug=True)
    d2 = finite_difference_sig_kernel(Y, X, dyadic_order, time_aug=True)
    d3, d4 = pysiglib.sig_kernel_backprop(
        derivs, X, Y, dyadic_order=dyadic_order, time_aug=True, left_deriv=True, right_deriv=True
    )
    assert_device(d3, device)
    assert_device(d4, device)

    _assert_grad_close(d1, d3, dtype)
    _assert_grad_close(d2, d4, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dyadic_order", range(3))
def test_sig_kernel_backprop_batch_lead_lag(device, dtype, dyadic_order):
    X = _rand_tensor((8, 5, 2), device=device, dtype=dtype, seed=601, scale=0.5)
    Y = _rand_tensor((8, 10, 2), device=device, dtype=dtype, seed=602, scale=0.5)
    derivs = torch.ones(8, device=device, dtype=dtype)

    d1 = finite_difference_sig_kernel(X, Y, dyadic_order, lead_lag=True)
    d2 = finite_difference_sig_kernel(Y, X, dyadic_order, lead_lag=True)
    d3, d4 = pysiglib.sig_kernel_backprop(
        derivs, X, Y, dyadic_order=dyadic_order, lead_lag=True, left_deriv=True, right_deriv=True
    )
    assert_device(d3, device)
    assert_device(d4, device)

    _assert_grad_close(d1, d3, dtype)
    _assert_grad_close(d2, d4, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dyadic_order", range(3))
def test_sig_kernel_backprop_batch_time_aug_lead_lag(device, dtype, dyadic_order):
    X = _rand_tensor((8, 5, 2), device=device, dtype=dtype, seed=701, scale=0.5)
    Y = _rand_tensor((8, 10, 2), device=device, dtype=dtype, seed=702, scale=0.5)
    derivs = torch.ones(8, device=device, dtype=dtype)

    d1 = finite_difference_sig_kernel(X, Y, dyadic_order, time_aug=True, lead_lag=True)
    d2 = finite_difference_sig_kernel(Y, X, dyadic_order, time_aug=True, lead_lag=True)
    d3, d4 = pysiglib.sig_kernel_backprop(
        derivs, X, Y, dyadic_order=dyadic_order, time_aug=True, lead_lag=True, left_deriv=True, right_deriv=True
    )
    assert_device(d3, device)
    assert_device(d4, device)

    _assert_grad_close(d1, d3, dtype)
    _assert_grad_close(d2, d4, dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dyadic_order", range(3))
def test_sig_kernel_backprop_batch_torch_api(device, dtype, dyadic_order):
    X = _rand_tensor((8, 10, 5), device=device, dtype=dtype, seed=801, scale=0.5)
    Y = _rand_tensor((8, 20, 5), device=device, dtype=dtype, seed=802, scale=0.5)
    derivs = torch.ones(8, device=device, dtype=dtype)

    d1 = finite_difference_sig_kernel(X, Y, dyadic_order)
    d2 = finite_difference_sig_kernel(Y, X, dyadic_order)
    X.requires_grad_()
    Y.requires_grad_()
    K = pysiglib.torch_api.sig_kernel(X, Y, dyadic_order=dyadic_order)
    assert_device(K, device)
    K.backward(derivs)
    d3, d4 = X.grad, Y.grad

    _assert_grad_close(d1, d3, dtype)
    _assert_grad_close(d2, d4, dtype)
