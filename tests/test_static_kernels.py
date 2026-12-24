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

from functools import partial
import numpy as np
import pytest
import torch

import pysiglib
import pysiglib.torch_api as pysiglib_torch
from conftest import (
    DEVICES,
    assert_device,
    check_close as _check_close,
    finite_difference_sig_kernel,
    finite_difference_sig_kernel_gram,
)


STATIC_KERNEL_FACTORIES = [
    pytest.param(lambda: pysiglib.PolynomialKernel(degree=2.0, gamma=1.0, scale=1.0), id="polynomial"),
    pytest.param(lambda: pysiglib.Matern12Kernel(sigma=1.0), id="matern12"),
    pytest.param(lambda: pysiglib.Matern32Kernel(sigma=1.0), id="matern32"),
    pytest.param(lambda: pysiglib.Matern52Kernel(sigma=1.0), id="matern52"),
    pytest.param(lambda: pysiglib.RationalQuadraticKernel(sigma=1.0, alpha=1.0), id="rational_quadratic"),
]


def _rand_paths(shape, *, device, seed):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.uniform(0.0, 0.5, size=shape), dtype=torch.double, device=device)


def _assert_fd_close(expected, actual):
    actual_np = actual.detach().cpu().numpy() if hasattr(actual, "cpu") else np.asarray(actual)
    np.testing.assert_allclose(actual_np, np.asarray(expected, dtype=np.float64), rtol=1e-6, atol=1e-6)


# =========================================================================
# Parametric tests across all static kernels
# =========================================================================

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dyadic_order", range(3))
@pytest.mark.parametrize("kernel_factory", STATIC_KERNEL_FACTORIES)
def test_static_kernel_forward_batch(device, dyadic_order, kernel_factory):
    batch, len1, len2, dim = 4, 10, 10, 3
    X = _rand_paths((batch, len1, dim), device=device, seed=10)
    Y = _rand_paths((batch, len2, dim), device=device, seed=11)

    kernel = kernel_factory()
    k = pysiglib.sig_kernel(X, Y, dyadic_order=dyadic_order, static_kernel=kernel)
    assert_device(k, device)
    assert k.shape == (batch,)
    assert torch.all(torch.isfinite(k))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dyadic_order", range(3))
@pytest.mark.parametrize("kernel_factory", STATIC_KERNEL_FACTORIES)
def test_static_kernel_gram_batch(device, dyadic_order, kernel_factory):
    batch1, batch2, len1, len2, dim = 4, 3, 10, 10, 3
    X = _rand_paths((batch1, len1, dim), device=device, seed=20)
    Y = _rand_paths((batch2, len2, dim), device=device, seed=21)

    kernel = kernel_factory()
    gram = pysiglib.sig_kernel_gram(X, Y, dyadic_order=dyadic_order, static_kernel=kernel)
    assert_device(gram, device)
    assert gram.shape == (batch1, batch2)
    assert torch.all(torch.isfinite(gram))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dyadic_order", range(3))
@pytest.mark.parametrize("kernel_factory", STATIC_KERNEL_FACTORIES)
def test_static_kernel_backprop_batch(device, dyadic_order, kernel_factory):
    batch, len1, len2, dim = 4, 10, 10, 3
    X = _rand_paths((batch, len1, dim), device=device, seed=30)
    Y = _rand_paths((batch, len2, dim), device=device, seed=31)
    derivs = torch.ones(batch, device=device, dtype=torch.double)

    kernel = kernel_factory()

    d1 = finite_difference_sig_kernel(X, Y, dyadic_order, static_kernel=kernel)
    d2 = finite_difference_sig_kernel(Y, X, dyadic_order, static_kernel=kernel)
    d3, d4 = pysiglib.sig_kernel_backprop(
        derivs, X, Y, dyadic_order=dyadic_order, left_deriv=True, right_deriv=True, static_kernel=kernel
    )
    assert_device(d3, device)
    assert_device(d4, device)

    _assert_fd_close(d1, d3)
    _assert_fd_close(d2, d4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dyadic_order", range(3))
@pytest.mark.parametrize("kernel_factory", STATIC_KERNEL_FACTORIES)
def test_static_kernel_backprop_grad_y_without_grad_x(device, dyadic_order, kernel_factory):
    """Verify grad_y is correct even when grad_x is not requested (independent code path)."""
    batch, len1, len2, dim = 4, 10, 10, 3
    X = _rand_paths((batch, len1, dim), device=device, seed=40)
    Y = _rand_paths((batch, len2, dim), device=device, seed=41)
    derivs = torch.ones(batch, device=device, dtype=torch.double)

    kernel = kernel_factory()

    d2 = finite_difference_sig_kernel(Y, X, dyadic_order, static_kernel=kernel)
    _, d5 = pysiglib.sig_kernel_backprop(
        derivs, X, Y, dyadic_order=dyadic_order, left_deriv=False, right_deriv=True, static_kernel=kernel
    )
    assert_device(d5, device)
    _assert_fd_close(d2, d5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kernel_factory", STATIC_KERNEL_FACTORIES)
def test_sig_kernel_self_positive(device, kernel_factory):
    """sig_kernel(X, X) should be positive for positive-definite static kernels."""
    batch, length, dim = 4, 10, 3
    X = _rand_paths((batch, length, dim), device=device, seed=50)

    kernel = kernel_factory()
    k = pysiglib.sig_kernel(X, X, dyadic_order=0, static_kernel=kernel)
    assert_device(k, device)
    assert torch.all(k > 0), f"Expected all positive, got {k}"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kernel_factory", STATIC_KERNEL_FACTORIES)
def test_sig_kernel_gram_backprop_static_kernels(device, kernel_factory):
    """Finite-difference check on sig_kernel_gram_backprop for each static kernel."""
    batch1, batch2, len1, len2, dim = 4, 3, 10, 10, 3
    X = _rand_paths((batch1, len1, dim), device=device, seed=60)
    Y = _rand_paths((batch2, len2, dim), device=device, seed=61)
    derivs = torch.ones((batch1, batch2), device=device, dtype=torch.double)

    kernel = kernel_factory()

    d1 = finite_difference_sig_kernel_gram(X, Y, 0, static_kernel=kernel)
    d2 = finite_difference_sig_kernel_gram(Y, X, 0, static_kernel=kernel)
    d3, d4 = pysiglib.sig_kernel_gram_backprop(
        derivs, X, Y, dyadic_order=0, left_deriv=True, right_deriv=True, static_kernel=kernel
    )
    assert_device(d3, device)
    assert_device(d4, device)

    _assert_fd_close(d1, d3)
    _assert_fd_close(d2, d4)


# =========================================================================
# Normalize tests
# =========================================================================

check_close_norm = partial(_check_close, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kernel_factory", [
    lambda: None,
    lambda: pysiglib.RBFKernel(sigma=1.0),
], ids=["linear_default", "rbf"])
def test_sig_kernel_normalize_self_equals_one(device, kernel_factory):
    """sig_kernel(X, X, normalize=True) should give exactly 1.0 for each batch element."""
    batch, length, dim = 4, 15, 3
    X = _rand_paths((batch, length, dim), device=device, seed=70)

    kernel = kernel_factory()
    k = pysiglib.sig_kernel(X, X, dyadic_order=1, static_kernel=kernel, normalize=True)
    assert_device(k, device)
    assert k.shape == (batch,)
    check_close_norm(k, torch.ones(batch, device=device, dtype=torch.double))


@pytest.mark.parametrize("device", DEVICES)
def test_sig_kernel_gram_normalize_diagonal(device):
    """sig_kernel_gram(X, X, normalize=True) diagonal should be 1.0."""
    batch, length, dim = 4, 15, 3
    X = _rand_paths((batch, length, dim), device=device, seed=71)

    gram = pysiglib.sig_kernel_gram(X, X, dyadic_order=1, normalize=True)
    assert_device(gram, device)
    assert gram.shape == (batch, batch)
    diag = torch.diagonal(gram)
    check_close_norm(diag, torch.ones(batch, device=device, dtype=torch.double))


@pytest.mark.parametrize("device", DEVICES)
def test_sig_kernel_gram_normalize_bounded(device):
    """All entries of normalized gram matrix should be <= 1.0 (Cauchy-Schwarz)."""
    batch, length, dim = 4, 15, 3
    X = _rand_paths((batch, length, dim), device=device, seed=72)

    gram = pysiglib.sig_kernel_gram(X, X, dyadic_order=1, normalize=True)
    assert_device(gram, device)
    assert torch.all(gram <= 1.0 + 1e-5), f"Max gram entry: {gram.max().item()}"


@pytest.mark.parametrize("device", DEVICES)
def test_sig_kernel_gram_normalize_consistency(device):
    """sig_kernel_gram(X, Y, normalize=True)[i,j] should equal
    sig_kernel(X[i:i+1], Y[j:j+1], normalize=True)."""
    batch, length, dim = 4, 15, 3
    X = _rand_paths((batch, length, dim), device=device, seed=73)
    Y = _rand_paths((batch, length, dim), device=device, seed=74)

    gram = pysiglib.sig_kernel_gram(X, Y, dyadic_order=1, normalize=True)
    assert_device(gram, device)

    for i in range(batch):
        for j in range(batch):
            k_ij = pysiglib.sig_kernel(
                X[i:i+1], Y[j:j+1], dyadic_order=1, normalize=True
            )
            check_close_norm(gram[i, j], k_ij)


def test_sig_kernel_normalize_return_grid_raises():
    """normalize=True with return_grid=True should raise ValueError."""
    batch, length, dim = 4, 15, 3
    X = _rand_paths((batch, length, dim), device="cpu", seed=75)
    Y = _rand_paths((batch, length, dim), device="cpu", seed=76)

    with pytest.raises(ValueError, match="normalize.*return_grid"):
        pysiglib.sig_kernel(X, Y, dyadic_order=1, return_grid=True, normalize=True)

    with pytest.raises(ValueError, match="normalize.*return_grid"):
        pysiglib.sig_kernel_gram(X, Y, dyadic_order=1, return_grid=True, normalize=True)


@pytest.mark.parametrize("device", DEVICES)
def test_sig_kernel_gram_normalize_torch_api_backward(device):
    """Gradients flow through normalized gram matrix via torch_api."""
    batch, length, dim = 4, 15, 3
    X = _rand_paths((batch, length, dim), device=device, seed=77).requires_grad_(True)
    Y = _rand_paths((batch, length, dim), device=device, seed=78).requires_grad_(True)

    gram = pysiglib_torch.sig_kernel_gram(X, Y, dyadic_order=1, normalize=True)
    loss = gram.sum()
    loss.backward()

    assert X.grad is not None, "X.grad is None"
    assert Y.grad is not None, "Y.grad is None"
    assert X.grad.shape == X.shape
    assert Y.grad.shape == Y.shape
    assert torch.all(torch.isfinite(X.grad)), "X.grad has non-finite values"
    assert torch.all(torch.isfinite(Y.grad)), "Y.grad has non-finite values"


@pytest.mark.parametrize("device", DEVICES)
def test_sig_kernel_normalize_torch_api_backward(device):
    """Gradients flow through normalized sig_kernel via torch_api."""
    batch, length, dim = 4, 15, 3
    X = _rand_paths((batch, length, dim), device=device, seed=79).requires_grad_(True)
    Y = _rand_paths((batch, length, dim), device=device, seed=80).requires_grad_(True)

    k = pysiglib_torch.sig_kernel(X, Y, dyadic_order=1, normalize=True)
    loss = k.sum()
    loss.backward()

    assert X.grad is not None, "X.grad is None"
    assert Y.grad is not None, "Y.grad is None"
    assert X.grad.shape == X.shape
    assert Y.grad.shape == Y.shape
    assert torch.all(torch.isfinite(X.grad)), "X.grad has non-finite values"
    assert torch.all(torch.isfinite(Y.grad)), "Y.grad has non-finite values"
