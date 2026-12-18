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


class _CustomLinearWrapper(pysiglib.StaticKernel):
    """Subclass of StaticKernel that forces the generic gram fallback path."""

    def __init__(self, inner):
        self.inner = inner

    def __call__(self, ctx, x, y):
        return self.inner(ctx, x, y)

    def grad_x(self, ctx, derivs):
        return self.inner.grad_x(ctx, derivs)

    def grad_y(self, ctx, derivs):
        return self.inner.grad_y(ctx, derivs)


def _make_paths(seed, shape, dtype):
    rng = np.random.default_rng(seed)
    inc = rng.standard_normal(shape) / np.sqrt(max(shape[-2], 1)) * 0.4
    arr = np.cumsum(inc, axis=-2)
    if shape[-2] > 0:
        arr[..., 0, :] = 0.0
    return np.ascontiguousarray(arr, dtype=dtype)


def _tol(dtype):
    return 1e-4 if dtype in (np.float32, torch.float32) else 1e-10


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kernel_kind", ["none", "linear", "scaled", "scaled_zero", "rbf"])
@pytest.mark.parametrize("B", [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33])
def test_fused_sig_kernel_matches_generic_across_batches(dtype, kernel_kind, B):
    if kernel_kind == "none":
        sk, ref_sk = None, _CustomLinearWrapper(pysiglib.LinearKernel())
    elif kernel_kind == "linear":
        sk, ref_sk = pysiglib.LinearKernel(), _CustomLinearWrapper(pysiglib.LinearKernel())
    elif kernel_kind == "scaled":
        sk = pysiglib.ScaledLinearKernel(0.7)
        ref_sk = _CustomLinearWrapper(pysiglib.ScaledLinearKernel(0.7))
    elif kernel_kind == "scaled_zero":
        sk = pysiglib.ScaledLinearKernel(0.0)
        ref_sk = _CustomLinearWrapper(pysiglib.ScaledLinearKernel(0.0))
    else:
        sk = pysiglib.RBFKernel(0.8)
        ref_sk = _CustomLinearWrapper(pysiglib.RBFKernel(0.8))

    x = _make_paths(10 + B, (B, 14, 3), dtype)
    y = _make_paths(200 + B, (B, 11, 3), dtype)
    derivs = np.random.default_rng(300 + B).standard_normal(B).astype(dtype)

    out = pysiglib.sig_kernel(x, y, dyadic_order=1, static_kernel=sk)
    ref = pysiglib.sig_kernel(x, y, dyadic_order=1, static_kernel=ref_sk)
    assert isinstance(out, np.ndarray) and out.dtype == dtype
    np.testing.assert_allclose(out, ref, atol=_tol(dtype), rtol=_tol(dtype))

    g1, g2 = pysiglib.sig_kernel_backprop(
        derivs, x, y, dyadic_order=1, static_kernel=sk, left_deriv=True, right_deriv=True
    )
    r1, r2 = pysiglib.sig_kernel_backprop(
        derivs, x, y, dyadic_order=1, static_kernel=ref_sk, left_deriv=True, right_deriv=True
    )
    assert isinstance(g1, np.ndarray) and g1.dtype == dtype
    assert isinstance(g2, np.ndarray) and g2.dtype == dtype
    np.testing.assert_allclose(g1, r1, atol=_tol(dtype) * 5, rtol=_tol(dtype) * 5)
    np.testing.assert_allclose(g2, r2, atol=_tol(dtype) * 5, rtol=_tol(dtype) * 5)


@pytest.mark.parametrize("d", [1, 2, 3, 4, 5, 8, 12])
@pytest.mark.parametrize("kernel_kind", ["linear", "rbf"])
@pytest.mark.parametrize("do", [0, 1, 2, (0, 2), (2, 0)])
def test_fused_sig_kernel_dims_and_dyadic_orders(d, kernel_kind, do):
    sk = pysiglib.LinearKernel() if kernel_kind == "linear" else pysiglib.RBFKernel(1.2)
    ref_sk = _CustomLinearWrapper(sk)
    x = torch.from_numpy(_make_paths(100 + d, (9, 12, d), np.float64))
    y = torch.from_numpy(_make_paths(200 + d, (9, 9, d), np.float64))
    derivs = torch.randn(9, dtype=torch.float64)

    out = pysiglib.sig_kernel(x, y, dyadic_order=do, static_kernel=sk)
    ref = pysiglib.sig_kernel(x, y, dyadic_order=do, static_kernel=ref_sk)
    torch.testing.assert_close(out, ref, atol=1e-10, rtol=1e-10)

    g1, g2 = pysiglib.sig_kernel_backprop(
        derivs, x, y, dyadic_order=do, static_kernel=sk, left_deriv=True, right_deriv=True
    )
    r1, r2 = pysiglib.sig_kernel_backprop(
        derivs, x, y, dyadic_order=do, static_kernel=ref_sk, left_deriv=True, right_deriv=True
    )
    torch.testing.assert_close(g1, r1, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(g2, r2, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("B1,B2", [(1, 1), (1, 19), (19, 1), (2, 17), (17, 2), (7, 13), (17, 19)])
@pytest.mark.parametrize("kernel_kind", ["linear", "scaled", "rbf"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_fused_sig_kernel_gram_shapes_and_transposed_dispatch(B1, B2, kernel_kind, dtype):
    if kernel_kind == "linear":
        sk = pysiglib.LinearKernel()
    elif kernel_kind == "scaled":
        sk = pysiglib.ScaledLinearKernel(0.6)
    else:
        sk = pysiglib.RBFKernel(0.9)
    ref_sk = _CustomLinearWrapper(sk)

    x = torch.from_numpy(_make_paths(11 + B1, (B1, 13, 3), dtype))
    y = torch.from_numpy(_make_paths(77 + B2, (B2, 9, 3), dtype))
    derivs = torch.from_numpy(np.random.default_rng(55 + B1 * 31 + B2).standard_normal((B1, B2)).astype(dtype))

    out = pysiglib.sig_kernel_gram(x, y, dyadic_order=(1, 0), static_kernel=sk)
    ref = pysiglib.sig_kernel_gram(x, y, dyadic_order=(1, 0), static_kernel=ref_sk)
    assert out.dtype == x.dtype
    torch.testing.assert_close(out, ref, atol=_tol(dtype) * 5, rtol=_tol(dtype) * 5)

    for ld_flag, rd_flag in [(True, True), (True, False), (False, True)]:
        g1, g2 = pysiglib.sig_kernel_gram_backprop(
            derivs, x, y, dyadic_order=(1, 0), static_kernel=sk,
            left_deriv=ld_flag, right_deriv=rd_flag
        )
        r1, r2 = pysiglib.sig_kernel_gram_backprop(
            derivs, x, y, dyadic_order=(1, 0), static_kernel=ref_sk,
            left_deriv=ld_flag, right_deriv=rd_flag
        )
        if ld_flag:
            assert g1.dtype == x.dtype and r1.dtype == x.dtype
            torch.testing.assert_close(g1, r1, atol=_tol(dtype) * 10, rtol=_tol(dtype) * 10)
        else:
            assert g1 is None
        if rd_flag:
            assert g2.dtype == y.dtype and r2.dtype == y.dtype
            torch.testing.assert_close(g2, r2, atol=_tol(dtype) * 10, rtol=_tol(dtype) * 10)
        else:
            assert g2 is None


@pytest.mark.parametrize("kernel_kind", ["linear", "rbf"])
@pytest.mark.parametrize("do", [0, 1, (0, 1)])
@pytest.mark.parametrize("n_jobs", [1, -1])
def test_fused_sig_kernel_gram_symmetric_asymmetric_derivs(kernel_kind, do, n_jobs):
    sk = pysiglib.LinearKernel() if kernel_kind == "linear" else pysiglib.RBFKernel(0.7)
    ref_sk = _CustomLinearWrapper(sk)
    x = torch.from_numpy(_make_paths(999, (19, 11, 3), np.float64))
    # Intentionally asymmetric upstream gradient matrix
    derivs = torch.from_numpy(np.random.default_rng(1234).standard_normal((19, 19)))

    out = pysiglib.sig_kernel_gram(x, x, dyadic_order=do, static_kernel=sk, n_jobs=n_jobs)
    ref = pysiglib.sig_kernel_gram(x, x, dyadic_order=do, static_kernel=ref_sk, n_jobs=1)
    torch.testing.assert_close(out, ref, atol=1e-10, rtol=1e-10)

    for ld_flag, rd_flag in [(True, True), (True, False), (False, True)]:
        g1, g2 = pysiglib.sig_kernel_gram_backprop(
            derivs, x, x, dyadic_order=do, static_kernel=sk,
            left_deriv=ld_flag, right_deriv=rd_flag, n_jobs=n_jobs
        )
        r1, r2 = pysiglib.sig_kernel_gram_backprop(
            derivs, x, x, dyadic_order=do, static_kernel=ref_sk,
            left_deriv=ld_flag, right_deriv=rd_flag, n_jobs=1
        )
        if ld_flag:
            torch.testing.assert_close(g1, r1, atol=1e-9, rtol=1e-9)
        else:
            assert g1 is None
        if rd_flag:
            torch.testing.assert_close(g2, r2, atol=1e-9, rtol=1e-9)
        else:
            assert g2 is None

    # Verify torch_api autograd accumulates grad1 + grad2 cleanly when path1 is path2
    u = x.clone().requires_grad_(True)
    loss = (pt.sig_kernel_gram(u, u, dyadic_order=do, static_kernel=sk, n_jobs=n_jobs) * derivs).sum()
    loss.backward()

    u_ref = x.clone().requires_grad_(True)
    loss_ref = (pt.sig_kernel_gram(u_ref, u_ref, dyadic_order=do, static_kernel=ref_sk, n_jobs=1) * derivs).sum()
    loss_ref.backward()
    torch.testing.assert_close(u.grad, u_ref.grad, atol=1e-9, rtol=1e-9)


def test_sig_kernel_edge_cases_empty_len1_multidim_transforms_and_views():
    # Empty batches
    for arr_fn in (np.zeros, torch.zeros):
        x0 = arr_fn((0, 10, 3), dtype=np.float64 if arr_fn is np.zeros else torch.float64)
        y4 = arr_fn((4, 8, 3), dtype=x0.dtype)
        g = pysiglib.sig_kernel_gram(x0, y4, dyadic_order=0)
        assert g.shape == (0, 4) and type(g) is type(x0)
        d0 = arr_fn((0, 4), dtype=x0.dtype)
        g1, g2 = pysiglib.sig_kernel_gram_backprop(d0, x0, y4, dyadic_order=0, left_deriv=True, right_deriv=True)
        assert g1.shape == (0, 10, 3) and g2.shape == (4, 8, 3) and g2.sum() == 0

    # Length 1 paths
    x1 = np.zeros((5, 1, 3), dtype=np.float64)
    y5 = _make_paths(5, (5, 7, 3), np.float64)
    k = pysiglib.sig_kernel(x1, y5, dyadic_order=1)
    np.testing.assert_array_equal(k, np.ones(5))
    g1, g2 = pysiglib.sig_kernel_backprop(np.ones(5), x1, y5, dyadic_order=1, left_deriv=True, right_deriv=True)
    np.testing.assert_array_equal(g1, np.zeros_like(x1))
    np.testing.assert_array_equal(g2, np.zeros_like(y5))

    # Multi-dim leading batch dims + time_aug + lead_lag + normalize + numpy parity
    xm = _make_paths(12, (2, 3, 6, 2), np.float64)
    ym = _make_paths(13, (2, 2, 5, 2), np.float64)
    sk = pysiglib.RBFKernel(1.0)
    ref_sk = _CustomLinearWrapper(sk)
    gm = pysiglib.sig_kernel_gram(xm, ym, dyadic_order=1, static_kernel=sk, time_aug=True, lead_lag=True, normalize=True)
    gm_ref = pysiglib.sig_kernel_gram(xm, ym, dyadic_order=1, static_kernel=ref_sk, time_aug=True, lead_lag=True, normalize=True)
    assert isinstance(gm, np.ndarray) and gm.shape == (2, 3, 2, 2)
    np.testing.assert_allclose(gm, gm_ref, atol=1e-10, rtol=1e-10)

    dm = np.random.default_rng(14).standard_normal((2, 3, 2, 2))
    bg1, bg2 = pysiglib.sig_kernel_gram_backprop(
        dm, xm, ym, dyadic_order=1, static_kernel=sk, time_aug=True, lead_lag=True,
        left_deriv=True, right_deriv=True
    )
    rg1, rg2 = pysiglib.sig_kernel_gram_backprop(
        dm, xm, ym, dyadic_order=1, static_kernel=ref_sk, time_aug=True, lead_lag=True,
        left_deriv=True, right_deriv=True
    )
    assert bg1.shape == xm.shape and bg2.shape == ym.shape
    np.testing.assert_allclose(bg1, rg1, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(bg2, rg2, atol=1e-9, rtol=1e-9)

    # Non-contiguous views (strided slice + transposed derivs)
    xv = torch.from_numpy(_make_paths(21, (10, 14, 4), np.float64))[::2, ::2, :]
    yv = torch.from_numpy(_make_paths(22, (8, 12, 4), np.float64))[::2, ::2, :]
    dv = torch.randn(4, 5, dtype=torch.float64).t()
    assert not xv.is_contiguous() and not dv.is_contiguous()
    kv = pysiglib.sig_kernel_gram(xv, yv, dyadic_order=0)
    kv_ref = pysiglib.sig_kernel_gram(xv.contiguous(), yv.contiguous(), dyadic_order=0)
    torch.testing.assert_close(kv, kv_ref, atol=1e-10, rtol=1e-10)
    gv1, gv2 = pysiglib.sig_kernel_gram_backprop(dv, xv, yv, dyadic_order=0, left_deriv=True, right_deriv=True)
    rv1, rv2 = pysiglib.sig_kernel_gram_backprop(dv.contiguous(), xv.contiguous(), yv.contiguous(), dyadic_order=0, left_deriv=True, right_deriv=True)
    torch.testing.assert_close(gv1, rv1, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(gv2, rv2, atol=1e-10, rtol=1e-10)


def test_rbf_extreme_distances_finite_and_no_nan():
    for dtype in (torch.float32, torch.float64):
        x = torch.randn((8, 10, 3), dtype=dtype) * 1e4
        y = torch.randn((8, 10, 3), dtype=dtype) * 1e4
        sk = pysiglib.RBFKernel(1e-2)
        k = pysiglib.sig_kernel(x, y, dyadic_order=0, static_kernel=sk)
        assert torch.isfinite(k).all()
        g1, g2 = pysiglib.sig_kernel_backprop(
            torch.ones(8, dtype=dtype), x, y, dyadic_order=0, static_kernel=sk,
            left_deriv=True, right_deriv=True
        )
        assert torch.isfinite(g1).all() and torch.isfinite(g2).all()


def test_fine_grid_roundoff_fused_backprop():
    x = torch.linspace(0, 1, 257, dtype=torch.float64)[:, None]
    y = torch.linspace(0, 1, 513, dtype=torch.float64)[:, None]
    derivs = torch.ones(1, dtype=torch.float64)
    r1, r2 = pysiglib.sig_kernel_backprop(derivs, x, y, dyadic_order=0, left_deriv=True, right_deriv=True)
    g1, g2 = pysiglib.sig_kernel_backprop(derivs.float(), x.float(), y.float(), dyadic_order=0, left_deriv=True, right_deriv=True)
    torch.testing.assert_close(g1, r1.float(), rtol=0, atol=2e-5)
    torch.testing.assert_close(g2, r2.float(), rtol=0, atol=2e-5)


def test_highway_target_parity_sig_kernel_and_gram():
    targets = highway_targets()
    x = _make_paths(701, (17, 12, 3), np.float64)
    y = _make_paths(702, (17, 10, 3), np.float64)
    y_gram = _make_paths(703, (13, 10, 3), np.float64)
    d_pair = np.random.default_rng(704).standard_normal(17)
    d_gram = np.random.default_rng(705).standard_normal((17, 13))
    d_sym = np.random.default_rng(706).standard_normal((17, 17))

    for sk in (pysiglib.LinearKernel(), pysiglib.RBFKernel(0.7)):
        ref_k = pysiglib.sig_kernel(x, y, dyadic_order=1, static_kernel=sk)
        ref_b1, ref_b2 = pysiglib.sig_kernel_backprop(d_pair, x, y, dyadic_order=1, static_kernel=sk, left_deriv=True, right_deriv=True)
        ref_g = pysiglib.sig_kernel_gram(x, y_gram, dyadic_order=0, static_kernel=sk)
        ref_gb1, ref_gb2 = pysiglib.sig_kernel_gram_backprop(d_gram, x, y_gram, dyadic_order=0, static_kernel=sk, left_deriv=True, right_deriv=True)
        ref_sb1, ref_sb2 = pysiglib.sig_kernel_gram_backprop(d_sym, x, x, dyadic_order=0, static_kernel=sk, left_deriv=True, right_deriv=True)

        for _, target in targets.items():
            with force_highway_target(target):
                k = pysiglib.sig_kernel(x, y, dyadic_order=1, static_kernel=sk)
                b1, b2 = pysiglib.sig_kernel_backprop(d_pair, x, y, dyadic_order=1, static_kernel=sk, left_deriv=True, right_deriv=True)
                g = pysiglib.sig_kernel_gram(x, y_gram, dyadic_order=0, static_kernel=sk)
                gb1, gb2 = pysiglib.sig_kernel_gram_backprop(d_gram, x, y_gram, dyadic_order=0, static_kernel=sk, left_deriv=True, right_deriv=True)
                sb1, sb2 = pysiglib.sig_kernel_gram_backprop(d_sym, x, x, dyadic_order=0, static_kernel=sk, left_deriv=True, right_deriv=True)

            np.testing.assert_allclose(k, ref_k, atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(b1, ref_b1, atol=1e-10, rtol=1e-10)
            np.testing.assert_allclose(b2, ref_b2, atol=1e-10, rtol=1e-10)
            np.testing.assert_allclose(g, ref_g, atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(gb1, ref_gb1, atol=1e-10, rtol=1e-10)
            np.testing.assert_allclose(gb2, ref_gb2, atol=1e-10, rtol=1e-10)
            np.testing.assert_allclose(sb1, ref_sb1, atol=1e-10, rtol=1e-10)
            np.testing.assert_allclose(sb2, ref_sb2, atol=1e-10, rtol=1e-10)


def test_sig_kernel_gram_large_n500_backward_bounded_memory():
    # Regression test: (32, 500, 3) x (32, 500, 3) float64 Gram backward previously
    # materialized full (32, 32, 500, 500) grids and OOM'd past 6 GB.
    x = torch.from_numpy(_make_paths(801, (32, 500, 3), np.float64)).requires_grad_(True)
    y = torch.from_numpy(_make_paths(802, (32, 500, 3), np.float64)).requires_grad_(True)
    gram = pt.sig_kernel_gram(x, y, dyadic_order=0, n_jobs=-1)
    assert gram.shape == (32, 32) and torch.isfinite(gram).all()
    gram.sum().backward()
    assert x.grad is not None and y.grad is not None
    assert torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all()

    # Spot-check against a single paired sig_kernel gradient for (x[0], y[0..31])
    x0 = x.detach()[0:1].expand(32, -1, -1).clone().requires_grad_(True)
    y_all = y.detach().clone().requires_grad_(True)
    pt.sig_kernel(x0, y_all, dyadic_order=0, n_jobs=-1).sum().backward()
    torch.testing.assert_close(x.grad[0], x0.grad.sum(dim=0), atol=1e-9, rtol=1e-9)
