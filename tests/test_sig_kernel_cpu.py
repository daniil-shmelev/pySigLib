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
import pysiglib.torch_api as pt
from conftest import highway_targets, force_highway_target


class _FallbackWrapper(pysiglib.StaticKernel):
    """Subclass of StaticKernel that forces the generic gram fallback path."""

    def __init__(self, inner):
        self.inner = inner

    def __call__(self, ctx, x, y):
        return self.inner(ctx, x, y)

    def grad_x(self, ctx, derivs):
        return self.inner.grad_x(ctx, derivs)

    def grad_y(self, ctx, derivs):
        return self.inner.grad_y(ctx, derivs)


def _make_kernel(kind):
    kernels = {
        "none": (None, pysiglib.LinearKernel()),
        "linear": (pysiglib.LinearKernel(), pysiglib.LinearKernel()),
        "scaled": (pysiglib.ScaledLinearKernel(0.7), pysiglib.ScaledLinearKernel(0.7)),
        "scaled_zero": (pysiglib.ScaledLinearKernel(0.0), pysiglib.ScaledLinearKernel(0.0)),
        "rbf": (pysiglib.RBFKernel(0.8), pysiglib.RBFKernel(0.8)),
    }
    sk, inner = kernels[kind]
    return sk, _FallbackWrapper(inner)


def _make_paths(seed, shape, dtype):
    rng = np.random.default_rng(seed)
    arr = np.cumsum(rng.standard_normal(shape) / np.sqrt(max(shape[-2], 1)) * 0.4, axis=-2)
    if shape[-2] > 0:
        arr[..., 0, :] = 0.0
    return np.ascontiguousarray(arr, dtype=dtype)


def _tol(dtype):
    return 1e-4 if dtype in (np.float32, torch.float32) else 1e-10


def _assert_close(a, b, tol):
    if isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype
        np.testing.assert_allclose(a, b, atol=tol, rtol=tol)
    else:
        assert isinstance(a, torch.Tensor) and a.dtype == b.dtype
        torch.testing.assert_close(a, b, atol=tol, rtol=tol)


def _assert_grad_pair(got, ref, flags, tol):
    for g, r, flag in zip(got, ref, flags):
        if flag:
            _assert_close(g, r, tol)
        else:
            assert g is None


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kernel_kind", ["none", "linear", "scaled", "scaled_zero", "rbf"])
@pytest.mark.parametrize("B", [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33])
def test_fused_sig_kernel_matches_generic_across_batches(dtype, kernel_kind, B):
    sk, ref_sk = _make_kernel(kernel_kind)
    x = _make_paths(10 + B, (B, 14, 3), dtype)
    y = _make_paths(200 + B, (B, 11, 3), dtype)
    derivs = np.random.default_rng(300 + B).standard_normal(B).astype(dtype)

    _assert_close(
        pysiglib.sig_kernel(x, y, dyadic_order=1, static_kernel=sk),
        pysiglib.sig_kernel(x, y, dyadic_order=1, static_kernel=ref_sk),
        _tol(dtype),
    )
    _assert_grad_pair(
        pysiglib.sig_kernel_backprop(derivs, x, y, dyadic_order=1, static_kernel=sk, left_deriv=True, right_deriv=True),
        pysiglib.sig_kernel_backprop(derivs, x, y, dyadic_order=1, static_kernel=ref_sk, left_deriv=True, right_deriv=True),
        (True, True),
        _tol(dtype) * 5,
    )


@pytest.mark.parametrize("d", [1, 2, 3, 4, 5, 8, 12])
@pytest.mark.parametrize("kernel_kind", ["linear", "rbf"])
@pytest.mark.parametrize("do", [0, 1, 2, (0, 2), (2, 0)])
def test_fused_sig_kernel_dims_and_dyadic_orders(d, kernel_kind, do):
    sk, ref_sk = _make_kernel(kernel_kind)
    x = torch.from_numpy(_make_paths(100 + d, (9, 12, d), np.float64))
    y = torch.from_numpy(_make_paths(200 + d, (9, 9, d), np.float64))
    derivs = torch.randn(9, dtype=torch.float64)

    _assert_close(
        pysiglib.sig_kernel(x, y, dyadic_order=do, static_kernel=sk),
        pysiglib.sig_kernel(x, y, dyadic_order=do, static_kernel=ref_sk),
        1e-10,
    )
    _assert_grad_pair(
        pysiglib.sig_kernel_backprop(derivs, x, y, dyadic_order=do, static_kernel=sk, left_deriv=True, right_deriv=True),
        pysiglib.sig_kernel_backprop(derivs, x, y, dyadic_order=do, static_kernel=ref_sk, left_deriv=True, right_deriv=True),
        (True, True),
        1e-9,
    )


@pytest.mark.parametrize("B1,B2", [(1, 1), (1, 19), (19, 1), (2, 17), (17, 2), (7, 13), (17, 19)])
@pytest.mark.parametrize("kernel_kind", ["linear", "scaled", "rbf"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_fused_sig_kernel_gram_shapes_and_transposed_dispatch(B1, B2, kernel_kind, dtype):
    sk, ref_sk = _make_kernel(kernel_kind)
    x = torch.from_numpy(_make_paths(11 + B1, (B1, 13, 3), dtype))
    y = torch.from_numpy(_make_paths(77 + B2, (B2, 9, 3), dtype))
    derivs = torch.from_numpy(np.random.default_rng(55 + B1 * 31 + B2).standard_normal((B1, B2)).astype(dtype))

    _assert_close(
        pysiglib.sig_kernel_gram(x, y, dyadic_order=(1, 0), static_kernel=sk),
        pysiglib.sig_kernel_gram(x, y, dyadic_order=(1, 0), static_kernel=ref_sk),
        _tol(dtype) * 5,
    )
    for flags in [(True, True), (True, False), (False, True)]:
        _assert_grad_pair(
            pysiglib.sig_kernel_gram_backprop(derivs, x, y, dyadic_order=(1, 0), static_kernel=sk, left_deriv=flags[0], right_deriv=flags[1]),
            pysiglib.sig_kernel_gram_backprop(derivs, x, y, dyadic_order=(1, 0), static_kernel=ref_sk, left_deriv=flags[0], right_deriv=flags[1]),
            flags,
            _tol(dtype) * 10,
        )


@pytest.mark.parametrize("kernel_kind", ["linear", "rbf"])
@pytest.mark.parametrize("do", [0, 1, (0, 1)])
@pytest.mark.parametrize("n_jobs", [1, -1])
def test_fused_sig_kernel_gram_symmetric_asymmetric_derivs(kernel_kind, do, n_jobs):
    sk, ref_sk = _make_kernel(kernel_kind)
    x = torch.from_numpy(_make_paths(999, (19, 11, 3), np.float64))
    derivs = torch.from_numpy(np.random.default_rng(1234).standard_normal((19, 19)))

    _assert_close(
        pysiglib.sig_kernel_gram(x, x, dyadic_order=do, static_kernel=sk, n_jobs=n_jobs),
        pysiglib.sig_kernel_gram(x, x, dyadic_order=do, static_kernel=ref_sk, n_jobs=1),
        1e-10,
    )
    for flags in [(True, True), (True, False), (False, True)]:
        _assert_grad_pair(
            pysiglib.sig_kernel_gram_backprop(derivs, x, x, dyadic_order=do, static_kernel=sk, left_deriv=flags[0], right_deriv=flags[1], n_jobs=n_jobs),
            pysiglib.sig_kernel_gram_backprop(derivs, x, x, dyadic_order=do, static_kernel=ref_sk, left_deriv=flags[0], right_deriv=flags[1], n_jobs=1),
            flags,
            1e-9,
        )

    u = x.clone().requires_grad_(True)
    (pt.sig_kernel_gram(u, u, dyadic_order=do, static_kernel=sk, n_jobs=n_jobs) * derivs).sum().backward()
    u_ref = x.clone().requires_grad_(True)
    (pt.sig_kernel_gram(u_ref, u_ref, dyadic_order=do, static_kernel=ref_sk, n_jobs=1) * derivs).sum().backward()
    _assert_close(u.grad, u_ref.grad, 1e-9)


def test_sig_kernel_edge_cases_empty_len1_multidim_transforms_and_views():
    for arr_fn, dt in ((np.zeros, np.float64), (torch.zeros, torch.float64)):
        x0, y4, d0 = arr_fn((0, 10, 3), dtype=dt), arr_fn((4, 8, 3), dtype=dt), arr_fn((0, 4), dtype=dt)
        g = pysiglib.sig_kernel_gram(x0, y4, dyadic_order=0)
        assert g.shape == (0, 4) and type(g) is type(x0)
        g1, g2 = pysiglib.sig_kernel_gram_backprop(d0, x0, y4, dyadic_order=0, left_deriv=True, right_deriv=True)
        assert g1.shape == (0, 10, 3) and g2.shape == (4, 8, 3) and g2.sum() == 0

    x1, y5 = np.zeros((5, 1, 3), dtype=np.float64), _make_paths(5, (5, 7, 3), np.float64)
    np.testing.assert_array_equal(pysiglib.sig_kernel(x1, y5, dyadic_order=1), np.ones(5))
    g1, g2 = pysiglib.sig_kernel_backprop(np.ones(5), x1, y5, dyadic_order=1, left_deriv=True, right_deriv=True)
    np.testing.assert_array_equal(g1, np.zeros_like(x1))
    np.testing.assert_array_equal(g2, np.zeros_like(y5))

    xm, ym = _make_paths(12, (2, 3, 6, 2), np.float64), _make_paths(13, (2, 2, 5, 2), np.float64)
    dm = np.random.default_rng(14).standard_normal((2, 3, 2, 2))
    sk, ref_sk = _make_kernel("rbf")
    kw = dict(dyadic_order=1, time_aug=True, lead_lag=True)
    gm = pysiglib.sig_kernel_gram(xm, ym, static_kernel=sk, normalize=True, **kw)
    assert gm.shape == (2, 3, 2, 2)
    _assert_close(gm, pysiglib.sig_kernel_gram(xm, ym, static_kernel=ref_sk, normalize=True, **kw), 1e-10)
    _assert_grad_pair(
        pysiglib.sig_kernel_gram_backprop(dm, xm, ym, static_kernel=sk, left_deriv=True, right_deriv=True, **kw),
        pysiglib.sig_kernel_gram_backprop(dm, xm, ym, static_kernel=ref_sk, left_deriv=True, right_deriv=True, **kw),
        (True, True),
        1e-9,
    )

    xv = torch.from_numpy(_make_paths(21, (10, 14, 4), np.float64))[::2, ::2, :]
    yv = torch.from_numpy(_make_paths(22, (8, 12, 4), np.float64))[::2, ::2, :]
    dv = torch.randn(4, 5, dtype=torch.float64).t()
    assert not xv.is_contiguous() and not dv.is_contiguous()
    _assert_close(pysiglib.sig_kernel_gram(xv, yv, dyadic_order=0), pysiglib.sig_kernel_gram(xv.contiguous(), yv.contiguous(), dyadic_order=0), 1e-10)
    _assert_grad_pair(
        pysiglib.sig_kernel_gram_backprop(dv, xv, yv, dyadic_order=0, left_deriv=True, right_deriv=True),
        pysiglib.sig_kernel_gram_backprop(dv.contiguous(), xv.contiguous(), yv.contiguous(), dyadic_order=0, left_deriv=True, right_deriv=True),
        (True, True),
        1e-10,
    )


def test_rbf_extreme_distances_and_fine_grid_roundoff():
    for dtype in (torch.float32, torch.float64):
        x = torch.randn((8, 10, 3), dtype=dtype) * 1e4
        y = torch.randn((8, 10, 3), dtype=dtype) * 1e4
        sk = pysiglib.RBFKernel(1e-2)
        assert torch.isfinite(pysiglib.sig_kernel(x, y, dyadic_order=0, static_kernel=sk)).all()
        g1, g2 = pysiglib.sig_kernel_backprop(torch.ones(8, dtype=dtype), x, y, dyadic_order=0, static_kernel=sk, left_deriv=True, right_deriv=True)
        assert torch.isfinite(g1).all() and torch.isfinite(g2).all()

    xf = torch.linspace(0, 1, 257, dtype=torch.float64)[:, None]
    yf = torch.linspace(0, 1, 513, dtype=torch.float64)[:, None]
    d1 = torch.ones(1, dtype=torch.float64)
    r1, r2 = pysiglib.sig_kernel_backprop(d1, xf, yf, dyadic_order=0, left_deriv=True, right_deriv=True)
    g1, g2 = pysiglib.sig_kernel_backprop(d1.float(), xf.float(), yf.float(), dyadic_order=0, left_deriv=True, right_deriv=True)
    torch.testing.assert_close(g1, r1.float(), rtol=0, atol=2e-5)
    torch.testing.assert_close(g2, r2.float(), rtol=0, atol=2e-5)


def test_highway_target_parity_sig_kernel_and_gram():
    x = _make_paths(701, (17, 12, 3), np.float64)
    y = _make_paths(702, (17, 10, 3), np.float64)
    y_gram = _make_paths(703, (13, 10, 3), np.float64)
    d_pair = np.random.default_rng(704).standard_normal(17)
    d_gram = np.random.default_rng(705).standard_normal((17, 13))
    d_sym = np.random.default_rng(706).standard_normal((17, 17))

    def run_all(sk):
        return (
            pysiglib.sig_kernel(x, y, dyadic_order=1, static_kernel=sk),
            *pysiglib.sig_kernel_backprop(d_pair, x, y, dyadic_order=1, static_kernel=sk, left_deriv=True, right_deriv=True),
            pysiglib.sig_kernel_gram(x, y_gram, dyadic_order=0, static_kernel=sk),
            *pysiglib.sig_kernel_gram_backprop(d_gram, x, y_gram, dyadic_order=0, static_kernel=sk, left_deriv=True, right_deriv=True),
            *pysiglib.sig_kernel_gram_backprop(d_sym, x, x, dyadic_order=0, static_kernel=sk, left_deriv=True, right_deriv=True),
        )

    for sk in (pysiglib.LinearKernel(), pysiglib.RBFKernel(0.7)):
        refs = run_all(sk)
        for target in highway_targets().values():
            with force_highway_target(target):
                outs = run_all(sk)
            for out, ref in zip(outs, refs):
                _assert_close(out, ref, 1e-10)


def test_sig_kernel_gram_large_n500_backward_bounded_memory():
    x = torch.from_numpy(_make_paths(801, (32, 500, 3), np.float64)).requires_grad_(True)
    y = torch.from_numpy(_make_paths(802, (32, 500, 3), np.float64)).requires_grad_(True)
    gram = pt.sig_kernel_gram(x, y, dyadic_order=0, n_jobs=-1)
    assert gram.shape == (32, 32) and torch.isfinite(gram).all()
    gram.sum().backward()
    assert x.grad is not None and y.grad is not None
    assert torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all()

    x0 = x.detach()[0:1].expand(32, -1, -1).clone().requires_grad_(True)
    y_all = y.detach().clone().requires_grad_(True)
    pt.sig_kernel(x0, y_all, dyadic_order=0, n_jobs=-1).sum().backward()
    _assert_close(x.grad[0], x0.grad.sum(dim=0), 1e-9)
