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

import ctypes
import numpy as np
import pytest
import torch

import pysiglib
import pysiglib.torch_api as pt
from pysiglib.dtypes import DTYPES
from pysiglib.load_siglib import CUSIG_SIG_KERNEL_PATHS, CUSIG_SIG_KERNEL_PATHS_BACKPROP


pytestmark = pytest.mark.skipif(
    not (pysiglib.BUILT_WITH_CUDA and torch.cuda.is_available()),
    reason="CUDA not available",
)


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
    t_dtype = torch.float32 if dtype == "float32" else torch.float64
    return torch.tensor(arr, dtype=t_dtype, device="cuda")


def _tol(dtype):
    return 1e-4 if dtype == "float32" else 1e-10


def _assert_close(a, b, tol):
    assert isinstance(a, torch.Tensor) and a.device.type == "cuda"
    assert a.dtype == b.dtype and a.shape == b.shape
    torch.testing.assert_close(a.cpu(), b.cpu(), atol=tol, rtol=tol)


def _assert_grad_pair(got, ref, flags, tol):
    for g, r, flag in zip(got, ref, flags):
        if flag:
            _assert_close(g, r, tol)
        else:
            assert g is None


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("kernel_kind", ["none", "linear", "scaled", "scaled_zero", "rbf"])
@pytest.mark.parametrize("B", [1, 3, 17, 33])
def test_cuda_fused_sig_kernel_matches_cpu_and_fallback(dtype, kernel_kind, B):
    sk, ref_sk = _make_kernel(kernel_kind)
    x = _make_paths(10 + B, (B, 40, 4), dtype)
    y = _make_paths(200 + B, (B, 28, 4), dtype)
    t_dt = torch.float32 if dtype == "float32" else torch.float64
    derivs = torch.tensor(np.random.default_rng(300 + B).standard_normal(B), dtype=t_dt, device="cuda")

    k_gpu = pysiglib.sig_kernel(x, y, dyadic_order=1, static_kernel=sk)
    k_fb = pysiglib.sig_kernel(x, y, dyadic_order=1, static_kernel=ref_sk)
    k_cpu = pysiglib.sig_kernel(x.cpu(), y.cpu(), dyadic_order=1, static_kernel=sk)
    _assert_close(k_gpu, k_fb, _tol(dtype))
    _assert_close(k_gpu, k_cpu, _tol(dtype))

    for flags in [(True, True), (True, False), (False, True)]:
        g_gpu = pysiglib.sig_kernel_backprop(
            derivs, x, y, dyadic_order=1, static_kernel=sk, left_deriv=flags[0], right_deriv=flags[1]
        )
        g_fb = pysiglib.sig_kernel_backprop(
            derivs, x, y, dyadic_order=1, static_kernel=ref_sk, left_deriv=flags[0], right_deriv=flags[1]
        )
        g_cpu = pysiglib.sig_kernel_backprop(
            derivs.cpu(), x.cpu(), y.cpu(), dyadic_order=1, static_kernel=sk, left_deriv=flags[0], right_deriv=flags[1]
        )
        _assert_grad_pair(g_gpu, g_fb, flags, _tol(dtype) * 5)
        _assert_grad_pair(g_gpu, g_cpu, flags, _tol(dtype) * 5)


@pytest.mark.parametrize("d", [1, 3, 5, 12, 16, 32, 64])
@pytest.mark.parametrize("kernel_kind", ["linear", "rbf"])
@pytest.mark.parametrize("do", [0, 1, 2, 3, (0, 2), (2, 0), (1, 2)])
def test_cuda_sig_kernel_dims_and_dyadic_orders(d, kernel_kind, do):
    sk, ref_sk = _make_kernel(kernel_kind)
    x = _make_paths(100 + d, (5, 15, d), "float64")
    y = _make_paths(200 + d, (5, 11, d), "float64")
    derivs = torch.randn(5, dtype=torch.float64, device="cuda")

    _assert_close(
        pysiglib.sig_kernel(x, y, dyadic_order=do, static_kernel=sk),
        pysiglib.sig_kernel(x.cpu(), y.cpu(), dyadic_order=do, static_kernel=ref_sk),
        1e-10,
    )
    _assert_grad_pair(
        pysiglib.sig_kernel_backprop(derivs, x, y, dyadic_order=do, static_kernel=sk, left_deriv=True, right_deriv=True),
        pysiglib.sig_kernel_backprop(derivs.cpu(), x.cpu(), y.cpu(), dyadic_order=do, static_kernel=ref_sk, left_deriv=True, right_deriv=True),
        (True, True),
        1e-9,
    )


@pytest.mark.parametrize("L1,L2", [(2, 2), (2, 35), (35, 2), (70, 140), (300, 290), (290, 300), (320, 45)])
@pytest.mark.parametrize("kernel_kind", ["linear", "rbf"])
@pytest.mark.parametrize("do", [0, 1])
def test_cuda_sig_kernel_multi_strip_and_asymmetric_lengths(L1, L2, kernel_kind, do):
    sk, ref_sk = _make_kernel(kernel_kind)
    x = _make_paths(401 + L1, (3, L1, 4), "float64")
    y = _make_paths(501 + L2, (3, L2, 4), "float64")
    derivs = torch.randn(3, dtype=torch.float64, device="cuda")

    _assert_close(
        pysiglib.sig_kernel(x, y, dyadic_order=do, static_kernel=sk),
        pysiglib.sig_kernel(x.cpu(), y.cpu(), dyadic_order=do, static_kernel=ref_sk),
        1e-9,
    )
    _assert_grad_pair(
        pysiglib.sig_kernel_backprop(derivs, x, y, dyadic_order=do, static_kernel=sk, left_deriv=True, right_deriv=True),
        pysiglib.sig_kernel_backprop(derivs.cpu(), x.cpu(), y.cpu(), dyadic_order=do, static_kernel=ref_sk, left_deriv=True, right_deriv=True),
        (True, True),
        1e-8,
    )


@pytest.mark.parametrize("B1,B2", [(1, 1), (1, 13), (13, 1), (7, 11)])
@pytest.mark.parametrize("kernel_kind", ["linear", "scaled", "rbf"])
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("do", [0, 1, (1, 0)])
def test_cuda_sig_kernel_gram_asym(B1, B2, kernel_kind, dtype, do):
    sk, ref_sk = _make_kernel(kernel_kind)
    x = _make_paths(11 + B1, (B1, 19, 4), dtype)
    y = _make_paths(77 + B2, (B2, 13, 4), dtype)
    t_dt = torch.float32 if dtype == "float32" else torch.float64
    derivs = torch.tensor(
        np.random.default_rng(55 + B1 * 31 + B2).standard_normal((B1, B2)),
        dtype=t_dt, device="cuda",
    )

    _assert_close(
        pysiglib.sig_kernel_gram(x, y, dyadic_order=do, static_kernel=sk),
        pysiglib.sig_kernel_gram(x.cpu(), y.cpu(), dyadic_order=do, static_kernel=ref_sk),
        _tol(dtype) * 5,
    )
    for flags in [(True, True), (True, False), (False, True)]:
        _assert_grad_pair(
            pysiglib.sig_kernel_gram_backprop(
                derivs, x, y, dyadic_order=do, static_kernel=sk, left_deriv=flags[0], right_deriv=flags[1]
            ),
            pysiglib.sig_kernel_gram_backprop(
                derivs.cpu(), x.cpu(), y.cpu(), dyadic_order=do, static_kernel=ref_sk, left_deriv=flags[0], right_deriv=flags[1]
            ),
            flags,
            _tol(dtype) * 10,
        )


@pytest.mark.parametrize("kernel_kind", ["linear", "rbf"])
@pytest.mark.parametrize("do", [0, 1, 2, (0, 1)])
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_cuda_sig_kernel_gram_symmetric_and_autograd(kernel_kind, do, dtype):
    sk, ref_sk = _make_kernel(kernel_kind)
    x = _make_paths(999, (11, 17, 4), dtype)
    t_dt = torch.float32 if dtype == "float32" else torch.float64
    derivs = torch.tensor(np.random.default_rng(1234).standard_normal((11, 11)), dtype=t_dt, device="cuda")

    _assert_close(
        pysiglib.sig_kernel_gram(x, x, dyadic_order=do, static_kernel=sk),
        pysiglib.sig_kernel_gram(x.cpu(), x.cpu(), dyadic_order=do, static_kernel=ref_sk),
        _tol(dtype) * 5,
    )
    for flags in [(True, True), (True, False), (False, True)]:
        _assert_grad_pair(
            pysiglib.sig_kernel_gram_backprop(
                derivs, x, x, dyadic_order=do, static_kernel=sk, left_deriv=flags[0], right_deriv=flags[1]
            ),
            pysiglib.sig_kernel_gram_backprop(
                derivs.cpu(), x.cpu(), x.cpu(), dyadic_order=do, static_kernel=ref_sk, left_deriv=flags[0], right_deriv=flags[1]
            ),
            flags,
            _tol(dtype) * 10,
        )

    u = x.clone().requires_grad_(True)
    (pt.sig_kernel_gram(u, u, dyadic_order=do, static_kernel=sk) * derivs).sum().backward()
    u_ref = x.cpu().clone().requires_grad_(True)
    (pt.sig_kernel_gram(u_ref, u_ref, dyadic_order=do, static_kernel=ref_sk) * derivs.cpu()).sum().backward()
    _assert_close(u.grad, u_ref.grad, _tol(dtype) * 10)


@pytest.mark.parametrize("do", [0, 1, 2, (1, 2)])
@pytest.mark.parametrize("L1,L2", [(16, 12), (12, 16), (40, 40)])
def test_cuda_return_grid_forward_and_backward(do, L1, L2):
    x = _make_paths(777 + L1, (4, L1, 4), "float64")
    y = _make_paths(888 + L2, (4, L2, 4), "float64")
    grid_gpu = pysiglib.sig_kernel(x, y, dyadic_order=do, return_grid=True)
    grid_cpu = pysiglib.sig_kernel(x.cpu(), y.cpu(), dyadic_order=do, return_grid=True)
    _assert_close(grid_gpu, grid_cpu, 1e-10)

    d_grid = torch.randn_like(grid_gpu)
    g_gpu = pysiglib.sig_kernel_backprop(
        d_grid, x, y, dyadic_order=do, k_grid=grid_gpu, left_deriv=True, right_deriv=True, return_grid=True
    )
    g_cpu = pysiglib.sig_kernel_backprop(
        d_grid.cpu(), x.cpu(), y.cpu(), dyadic_order=do, k_grid=grid_cpu, left_deriv=True, right_deriv=True, return_grid=True
    )
    _assert_grad_pair(g_gpu, g_cpu, (True, True), 1e-9)


def test_cuda_edge_cases_empty_len1_multidim_transforms_views_and_autograd():
    x0 = torch.zeros((0, 10, 3), dtype=torch.float64, device="cuda")
    y4 = torch.zeros((4, 8, 3), dtype=torch.float64, device="cuda")
    d0 = torch.zeros((0, 4), dtype=torch.float64, device="cuda")
    g = pysiglib.sig_kernel_gram(x0, y4, dyadic_order=0)
    assert g.shape == (0, 4) and g.device.type == "cuda"
    g1, g2 = pysiglib.sig_kernel_gram_backprop(d0, x0, y4, dyadic_order=0, left_deriv=True, right_deriv=True)
    assert g1.shape == (0, 10, 3) and g2.shape == (4, 8, 3) and g2.sum().item() == 0.0

    x1 = torch.zeros((5, 1, 3), dtype=torch.float64, device="cuda")
    y5 = _make_paths(5, (5, 7, 3), "float64")
    _assert_close(pysiglib.sig_kernel(x1, y5, dyadic_order=1), torch.ones(5, dtype=torch.float64, device="cuda"), 0.0)
    g1, g2 = pysiglib.sig_kernel_backprop(
        torch.ones(5, dtype=torch.float64, device="cuda"), x1, y5, dyadic_order=1, left_deriv=True, right_deriv=True
    )
    _assert_close(g1, torch.zeros_like(x1), 0.0)
    _assert_close(g2, torch.zeros_like(y5), 0.0)

    xm = _make_paths(12, (2, 3, 6, 2), "float64")
    ym = _make_paths(13, (2, 2, 5, 2), "float64")
    dm = torch.randn((2, 3, 2, 2), dtype=torch.float64, device="cuda")
    sk, ref_sk = _make_kernel("rbf")
    kw = dict(dyadic_order=1, time_aug=True, lead_lag=True)
    gm = pysiglib.sig_kernel_gram(xm, ym, static_kernel=sk, normalize=True, **kw)
    assert gm.shape == (2, 3, 2, 2)
    _assert_close(gm, pysiglib.sig_kernel_gram(xm.cpu(), ym.cpu(), static_kernel=ref_sk, normalize=True, **kw), 1e-10)
    _assert_grad_pair(
        pysiglib.sig_kernel_gram_backprop(dm, xm, ym, static_kernel=sk, left_deriv=True, right_deriv=True, **kw),
        pysiglib.sig_kernel_gram_backprop(dm.cpu(), xm.cpu(), ym.cpu(), static_kernel=ref_sk, left_deriv=True, right_deriv=True, **kw),
        (True, True),
        1e-9,
    )

    # Non-contiguous views
    xv = _make_paths(21, (10, 14, 4), "float64")[::2, ::2, :]
    yv = _make_paths(22, (8, 12, 4), "float64")[::2, ::2, :]
    dv = torch.randn((4, 5), dtype=torch.float64, device="cuda").t()
    assert not xv.is_contiguous() and not dv.is_contiguous()
    _assert_close(
        pysiglib.sig_kernel_gram(xv, yv, dyadic_order=0),
        pysiglib.sig_kernel_gram(xv.contiguous(), yv.contiguous(), dyadic_order=0),
        1e-10,
    )
    _assert_grad_pair(
        pysiglib.sig_kernel_gram_backprop(dv, xv, yv, dyadic_order=0, left_deriv=True, right_deriv=True),
        pysiglib.sig_kernel_gram_backprop(dv.contiguous(), xv.contiguous(), yv.contiguous(), dyadic_order=0, left_deriv=True, right_deriv=True),
        (True, True),
        1e-10,
    )

    # torch_api autograd paired (fused path without saved grid)
    ux = _make_paths(31, (6, 20, 4), "float64").requires_grad_(True)
    uy = _make_paths(32, (6, 18, 4), "float64").requires_grad_(True)
    w = torch.randn(6, dtype=torch.float64, device="cuda")
    (pt.sig_kernel(ux, uy, dyadic_order=1, static_kernel=pysiglib.RBFKernel(0.7)) * w).sum().backward()
    ux_r = ux.detach().cpu().clone().requires_grad_(True)
    uy_r = uy.detach().cpu().clone().requires_grad_(True)
    (pt.sig_kernel(ux_r, uy_r, dyadic_order=1, static_kernel=pysiglib.RBFKernel(0.7)) * w.cpu()).sum().backward()
    _assert_close(ux.grad, ux_r.grad, 1e-9)
    _assert_close(uy.grad, uy_r.grad, 1e-9)


@pytest.mark.parametrize("do1,do2", [(0, 2), (2, 0), (3, 3)])
@pytest.mark.parametrize("kernel_type,param", [(0, 0.49), (1, 1.25)])
def test_cuda_direct_paths_c_abi_general_fallback(do1, do2, kernel_type, param):
    """Exercise the general chunked gram fallback inside sig_kernel_paths_cuda_* directly."""
    x = _make_paths(601, (4, 10, 3), "float64")
    y = _make_paths(602, (5, 8, 3), "float64")
    derivs = torch.randn((4, 5), dtype=torch.float64, device="cuda")
    out = torch.empty((4, 5), dtype=torch.float64, device="cuda")
    g1 = torch.empty_like(x)
    g2 = torch.empty_like(y)

    ptr = lambda t: ctypes.cast(t.data_ptr(), ctypes.POINTER(DTYPES["float64"]))
    err = CUSIG_SIG_KERNEL_PATHS["float64"](
        ptr(x), ptr(y), ptr(out), 4, 5, True, False, 3, 10, 8, do1, do2, kernel_type, param
    )
    assert err == 0
    err = CUSIG_SIG_KERNEL_PATHS_BACKPROP["float64"](
        ptr(x), ptr(y), ptr(derivs), ptr(g1), ptr(g2), 4, 5, True, False, 3, 10, 8, do1, do2, kernel_type, param
    )
    assert err == 0

    sk = pysiglib.ScaledLinearKernel(np.sqrt(param)) if kernel_type == 0 else pysiglib.RBFKernel(1.0 / param)
    ref_out = pysiglib.sig_kernel_gram(x.cpu(), y.cpu(), dyadic_order=(do1, do2), static_kernel=sk)
    ref_g1, ref_g2 = pysiglib.sig_kernel_gram_backprop(
        derivs.cpu(), x.cpu(), y.cpu(), dyadic_order=(do1, do2), static_kernel=sk, left_deriv=True, right_deriv=True
    )
    _assert_close(out, ref_out, 1e-10)
    _assert_close(g1, ref_g1, 1e-9)
    _assert_close(g2, ref_g2, 1e-9)
