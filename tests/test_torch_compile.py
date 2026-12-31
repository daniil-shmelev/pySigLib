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

import pytest
import torch
import torch.nn as nn

import pysiglib
import pysiglib.torch_api as pt
from pysiglib.branched.branched_sig_coef import _branched_coef_data
from conftest import DEVICES, make_brownian_paths


def _tol(dtype):
    return 1e-4 if dtype == torch.float32 else 1e-9


def _assert_compile_matches_eager(fn, inputs, *, dtype=torch.float64, check_grad=True):
    """Verify ``torch.compile(fn, fullgraph=True, backend="aot_eager")`` matches eager
    for both forward outputs and backward gradients."""
    tol = _tol(dtype)

    eager_inputs = [
        x.detach().clone().requires_grad_(x.requires_grad) for x in inputs
    ]
    comp_inputs = [
        x.detach().clone().requires_grad_(x.requires_grad) for x in inputs
    ]

    compiled_fn = torch.compile(fn, fullgraph=True, backend="aot_eager")

    eager_out = fn(*eager_inputs)
    comp_out = compiled_fn(*comp_inputs)

    torch.testing.assert_close(comp_out, eager_out, atol=tol, rtol=tol)

    if check_grad:
        weights = torch.randn_like(eager_out)
        (eager_out * weights).sum().backward()
        (comp_out * weights).sum().backward()
        for ei, ci in zip(eager_inputs, comp_inputs):
            if ei.requires_grad:
                assert ci.grad is not None
                torch.testing.assert_close(ci.grad, ei.grad, atol=tol, rtol=tol)


# =========================================================================
# Signature ops
# =========================================================================

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("method", ["horner", "ps"])
def test_compile_sig(device, dtype, method):
    path = make_brownian_paths(1, (3, 10, 3), dtype, device=device).requires_grad_(True)
    _assert_compile_matches_eager(
        lambda x: pt.sig(x, degree=3, time_aug=True, scalar_term=True, method=method),
        [path],
        dtype=dtype,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_compile_sig_with_correction(device):
    path = make_brownian_paths(2, (2, 8, 2), torch.float64, device=device).requires_grad_(True)
    corr = torch.randn(2, 7, 4, dtype=torch.float64, device=device)
    _assert_compile_matches_eager(
        lambda x, c: pt.sig(x, degree=3, correction=c, scalar_term=False),
        [path, corr],
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scalar_term", [True, False])
def test_compile_sig_combine(device, scalar_term):
    p1 = make_brownian_paths(3, (3, 6, 3), torch.float64, device=device)
    p2 = make_brownian_paths(4, (3, 6, 3), torch.float64, device=device)
    s1 = pt.sig(p1, degree=3, scalar_term=scalar_term).detach().requires_grad_(True)
    s2 = pt.sig(p2, degree=3, scalar_term=scalar_term).detach().requires_grad_(True)
    _assert_compile_matches_eager(
        lambda a, b: pt.sig_combine(a, b, dimension=3, degree=3),
        [s1, s2],
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("prepend", [False, True])
def test_compile_sig_join(device, prepend):
    p = make_brownian_paths(5, (3, 6, 3), torch.float64, device=device)
    s = pt.sig(p, degree=3, scalar_term=True).detach().requires_grad_(True)
    disp = torch.randn(3, 3, dtype=torch.float64, device=device, requires_grad=True)
    _assert_compile_matches_eager(
        lambda a, d: pt.sig_join(a, d, dimension=3, degree=3, prepend=prepend),
        [s, disp],
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("prefixes", [False, True])
@pytest.mark.parametrize("method", ["ps", "horner"])
def test_compile_sig_coef(device, prefixes, method):
    path = make_brownian_paths(6, (3, 8, 3), torch.float64, device=device).requires_grad_(True)
    words = [(0,), (), (1, 2), (2, 0, 1)]
    _assert_compile_matches_eager(
        lambda x: pt.sig_coef(x, words, prefixes=prefixes, time_aug=True, method=method),
        [path],
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("time_aug,lead_lag", [(True, False), (False, True), (True, True), (False, False)])
def test_compile_transform_path(device, time_aug, lead_lag):
    path = make_brownian_paths(7, (2, 7, 3), torch.float64, device=device).requires_grad_(True)
    _assert_compile_matches_eager(
        lambda x: pt.transform_path(x, time_aug=time_aug, lead_lag=lead_lag),
        [path],
    )


@pytest.mark.parametrize("device", DEVICES)
def test_compile_linear_sig(device):
    disp = torch.randn(3, 3, dtype=torch.float64, device=device, requires_grad=True)
    _assert_compile_matches_eager(
        lambda d: pt.linear_sig(d, dimension=3, degree=3, scalar_term=True),
        [disp],
    )


# =========================================================================
# Log-signature ops
# =========================================================================

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", [0, 1, 2, 3])
def test_compile_log_sig_and_sig_to_log_sig(device, method):
    dim, deg = 3, 3
    if method >= 1:
        pysiglib.prepare_log_sig(dim, deg, method=method, device=device)

    path = make_brownian_paths(10, (3, 8, dim), torch.float64, device=device).requires_grad_(True)
    _assert_compile_matches_eager(
        lambda x: pt.log_sig(x, degree=deg, method=method),
        [path],
    )

    if method != 3:
        sig_val = pt.sig(path.detach(), degree=deg, scalar_term=True).requires_grad_(True)
        _assert_compile_matches_eager(
            lambda s: pt.sig_to_log_sig(s, dimension=dim, degree=deg, method=method),
            [sig_val],
        )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", [0, 1, 2])
def test_compile_logsig_to_sig(device, method):
    dim, deg = 3, 3
    if method >= 1:
        pysiglib.prepare_log_sig(dim, deg, method=method, device=device)
    path = make_brownian_paths(11, (3, 8, dim), torch.float64, device=device)
    ls = pt.log_sig(path, degree=deg, method=method).detach().requires_grad_(True)
    _assert_compile_matches_eager(
        lambda x: pt.logsig_to_sig(x, dimension=dim, degree=deg, method=method, scalar_term=True),
        [ls],
    )


@pytest.mark.parametrize("device", DEVICES)
def test_compile_log_sig_combine_join_linear(device):
    dim, deg = 3, 3
    pysiglib.prepare_log_sig(dim, deg, method=2, device=device)
    pysiglib.prepare_log_sig(dim, deg, method=3, device=device)

    p1 = make_brownian_paths(12, (3, 6, dim), torch.float64, device=device)
    p2 = make_brownian_paths(13, (3, 6, dim), torch.float64, device=device)
    ls1 = pt.log_sig(p1, degree=deg, method=2).detach().requires_grad_(True)
    ls2 = pt.log_sig(p2, degree=deg, method=2).detach().requires_grad_(True)
    disp = torch.randn(3, dim, dtype=torch.float64, device=device, requires_grad=True)

    _assert_compile_matches_eager(
        lambda a, b: pt.log_sig_combine(a, b, dimension=dim, degree=deg),
        [ls1, ls2],
    )
    _assert_compile_matches_eager(
        lambda a, d: pt.log_sig_join(a, d, dimension=dim, degree=deg),
        [ls1, disp],
    )
    _assert_compile_matches_eager(
        lambda d: pt.linear_log_sig(d, dimension=dim, degree=deg, method=2),
        [disp],
    )


# =========================================================================
# Branched signature ops
# =========================================================================

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("planar", [False, True])
def test_compile_branched_sig_and_combine(device, planar):
    dim, deg = 2, 3
    pysiglib.prepare_branched_sig(dim, deg, planar=planar, device=device)

    p1 = make_brownian_paths(20, (3, 7, dim), torch.float64, device=device).requires_grad_(True)
    _assert_compile_matches_eager(
        lambda x: pt.branched_sig(x, degree=deg, planar=planar, scalar_term=True),
        [p1],
    )

    p2 = make_brownian_paths(21, (3, 7, dim), torch.float64, device=device)
    b1 = pt.branched_sig(p1.detach(), degree=deg, planar=planar, scalar_term=True).requires_grad_(True)
    b2 = pt.branched_sig(p2, degree=deg, planar=planar, scalar_term=True).requires_grad_(True)
    _assert_compile_matches_eager(
        lambda a, b: pt.branched_sig_combine(a, b, dimension=dim, degree=deg, planar=planar),
        [b1, b2],
    )


@pytest.mark.parametrize("device", DEVICES)
def test_compile_branched_sig_coef(device):
    dim = 2
    trees = [(0,), ((0,), 1), ((1,), (0,), 0)]
    pysiglib.prepare_branched_sig_coef(dim, trees, device=device)
    path = make_brownian_paths(22, (3, 7, dim), torch.float64, device=device).requires_grad_(True)
    _assert_compile_matches_eager(
        lambda x: pt.branched_sig_coef(x, trees),
        [path],
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method,planar", [(0, False), (0, True), (1, True), (2, True), (3, True)])
def test_compile_branched_log_sig(device, method, planar):
    dim, deg = 2, 3
    pysiglib.prepare_branched_sig(dim, deg, planar=planar, device=device)
    pysiglib.prepare_branched_log_sig(dim, deg, method=method, planar=planar, device=device)

    path = make_brownian_paths(23, (3, 7, dim), torch.float64, device=device).requires_grad_(True)
    _assert_compile_matches_eager(
        lambda x: pt.branched_log_sig(x, degree=deg, planar=planar, method=method),
        [path],
    )

    if method != 3:
        bsig = pt.branched_sig(path.detach(), degree=deg, planar=planar, scalar_term=True).requires_grad_(True)
        _assert_compile_matches_eager(
            lambda b: pt.branched_sig_to_log_sig(b, dimension=dim, degree=deg, planar=planar, method=method),
            [bsig],
        )


@pytest.mark.parametrize("device", DEVICES)
def test_compile_branched_joins_and_linear(device):
    dim, deg = 2, 3
    pysiglib.prepare_branched_sig(dim, deg, planar=False, device=device)
    pysiglib.prepare_branched_sig(dim, deg, planar=True, device=device)
    pysiglib.prepare_branched_log_sig(dim, deg, method=2, planar=True, device=device)
    pysiglib.prepare_branched_log_sig(dim, deg, method=3, planar=True, device=device)

    path = make_brownian_paths(24, (3, 6, dim), torch.float64, device=device)
    bsig = pt.branched_sig(path, degree=deg, scalar_term=True).detach().requires_grad_(True)
    blsig = pt.branched_log_sig(path, degree=deg, planar=True, method=2).detach().requires_grad_(True)
    disp = torch.randn(3, dim, dtype=torch.float64, device=device, requires_grad=True)

    _assert_compile_matches_eager(
        lambda b, d: pt.branched_sig_join(b, d, dimension=dim, degree=deg),
        [bsig, disp],
    )
    _assert_compile_matches_eager(
        lambda bl, d: pt.branched_log_sig_join(bl, d, dimension=dim, degree=deg),
        [blsig, disp],
    )
    _assert_compile_matches_eager(
        lambda d: pt.linear_branched_sig(d, dimension=dim, degree=deg, scalar_term=True),
        [disp],
    )
    _assert_compile_matches_eager(
        lambda d: pt.linear_branched_log_sig(d, dimension=dim, degree=deg, planar=True, method=2),
        [disp],
    )


# =========================================================================
# Kernel & metric ops
# =========================================================================

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kernel_mode", ["fd_linear", "fd_rbf", "poly", "fd_norm", "fd_grid"])
def test_compile_sig_kernel(device, kernel_mode):
    x1 = make_brownian_paths(30, (3, 6, 2), torch.float64, device=device).requires_grad_(True)
    x2 = make_brownian_paths(31, (3, 5, 2), torch.float64, device=device).requires_grad_(True)

    if kernel_mode == "fd_linear":
        fn = lambda a, b: pt.sig_kernel(a, b, dyadic_order=1)
    elif kernel_mode == "fd_rbf":
        sk = pysiglib.RBFKernel(0.8)
        fn = lambda a, b: pt.sig_kernel(a, b, dyadic_order=1, static_kernel=sk, time_aug=True)
    elif kernel_mode == "poly":
        fn = lambda a, b: pt.sig_kernel(a, b, method="polynomial", order=2)
    elif kernel_mode == "fd_norm":
        fn = lambda a, b: pt.sig_kernel(a, b, dyadic_order=1, normalize=True)
    else:
        fn = lambda a, b: pt.sig_kernel(a, b, dyadic_order=1, return_grid=True)

    _assert_compile_matches_eager(fn, [x1, x2])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["finite_difference", "polynomial"])
def test_kernel_multidimensional_batch_grad(device, method):
    x = make_brownian_paths(36, (2, 3, 5, 2), torch.float64, device=device).requires_grad_(True)
    y = make_brownian_paths(37, (2, 3, 4, 2), torch.float64, device=device)
    options = dict(dyadic_order=(1, 0)) if method == "finite_difference" else dict(order=2)

    def kernel(a, b):
        return pt.sig_kernel(a, b, method=method, return_grid=True, lead_lag=True, **options)

    _assert_compile_matches_eager(kernel, [x, y])
    grid = kernel(x, y)
    weights = torch.randn_like(grid)
    grad, = torch.autograd.grad(grid, x, weights)
    flat_grid = kernel(x.flatten(0, 1), y.flatten(0, 1))
    flat_grad, = torch.autograd.grad(flat_grid, x, weights.flatten(0, 1))
    torch.testing.assert_close(grad, flat_grad)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("symmetric", [False, True])
def test_compile_sig_kernel_gram(device, symmetric):
    x1 = make_brownian_paths(32, (3, 6, 2), torch.float64, device=device).requires_grad_(True)
    if symmetric:
        _assert_compile_matches_eager(
            lambda a: pt.sig_kernel_gram(a, a, dyadic_order=1, normalize=True),
            [x1],
        )
    else:
        x2 = make_brownian_paths(33, (2, 5, 2), torch.float64, device=device).requires_grad_(True)
        _assert_compile_matches_eager(
            lambda a, b: pt.sig_kernel_gram(a, b, dyadic_order=1),
            [x1, x2],
        )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["finite_difference", "polynomial"])
def test_compile_branched_sig_kernel(device, method):
    x1 = make_brownian_paths(34, (2, 5, 2), torch.float64, device=device).requires_grad_(True)
    x2 = make_brownian_paths(35, (2, 5, 2), torch.float64, device=device).requires_grad_(True)
    if method == "finite_difference":
        kwargs = dict(depth=2, dyadic_order=0, method="finite_difference")
    else:
        kwargs = dict(depth=None, dyadic_order=None, method="polynomial", order=2)

    _assert_compile_matches_eager(
        lambda a, b: pt.branched_sig_kernel(a, b, normalize=True, **kwargs),
        [x1, x2],
    )
    _assert_compile_matches_eager(
        lambda a, b: pt.branched_sig_kernel_gram(a, b, **kwargs),
        [x1, x2],
    )
    _assert_compile_matches_eager(
        lambda a: pt.branched_sig_kernel_gram(a, a, normalize=True, **kwargs),
        [x1],
    )
    c1 = torch.randn(2, 4, 4, dtype=torch.float64, device=device) * 0.05
    _assert_compile_matches_eager(
        lambda a, b, c: pt.branched_sig_kernel(a, b, correction1=c, normalize=True, **kwargs),
        [x1, x2, c1],
    )
    _assert_compile_matches_eager(
        lambda a, c: pt.branched_sig_kernel_gram(a, a, correction1=c, correction2=c, **kwargs),
        [x1, c1],
    )


@pytest.mark.parametrize("device", DEVICES)
def test_compile_metrics(device):
    sample = make_brownian_paths(36, (3, 5, 2), torch.float64, device=device).requires_grad_(True)
    y = make_brownian_paths(37, (2, 5, 2), torch.float64, device=device).requires_grad_(True)
    _assert_compile_matches_eager(
        lambda s, t: pt.sig_score(s, t, dyadic_order=1),
        [sample, y],
    )
    _assert_compile_matches_eager(
        lambda s, t: pt.expected_sig_score(s, t, dyadic_order=1),
        [sample, y],
    )
    _assert_compile_matches_eager(
        lambda s, t: pt.sig_mmd(s, t, dyadic_order=1),
        [sample, y],
    )
    _assert_compile_matches_eager(
        lambda s, t: pt.branched_sig_score(s, t, 2, 0),
        [sample, y],
    )
    _assert_compile_matches_eager(
        lambda s, t: pt.expected_branched_sig_score(s, t, 2, 0),
        [sample, y],
    )
    _assert_compile_matches_eager(
        lambda s, t: pt.branched_sig_mmd(s, t, 2, 0),
        [sample, y],
    )


@pytest.mark.parametrize("device", DEVICES)
def test_compile_composed_nn_module(device):
    dim, deg = 3, 3
    pysiglib.prepare_log_sig(dim, deg, method=2, device=device)
    ls_len = pysiglib.log_sig_length(dim, deg)

    class SigNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(dim, dim, dtype=torch.float64)
            self.head = nn.Linear(ls_len, 2, dtype=torch.float64)

        def forward(self, x):
            z = self.proj(x)
            s = pt.sig(z, degree=deg, scalar_term=True)
            ls = pt.sig_to_log_sig(s, dimension=dim, degree=deg, method=2)
            return self.head(ls)

    model = SigNet().to(device)
    compiled = torch.compile(model, fullgraph=True, backend="aot_eager")
    x = make_brownian_paths(40, (4, 8, dim), torch.float64, device=device).requires_grad_(True)
    x_c = x.detach().clone().requires_grad_(True)

    y_eager = model(x)
    y_comp = compiled(x_c)
    torch.testing.assert_close(y_comp, y_eager, atol=1e-9, rtol=1e-9)

    w = torch.randn_like(y_eager)
    (y_eager * w).sum().backward()
    eager_grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    (y_comp * w).sum().backward()
    comp_grads = [p.grad.clone() for p in model.parameters()]

    torch.testing.assert_close(x_c.grad, x.grad, atol=1e-9, rtol=1e-9)
    for eg, cg in zip(eager_grads, comp_grads):
        torch.testing.assert_close(cg, eg, atol=1e-9, rtol=1e-9)


# =========================================================================
# torch.library.opcheck across all 20 registered custom ops (including dynamic)
# =========================================================================

@pytest.mark.parametrize("device", DEVICES)
def test_opcheck_all_ops(device):
    dim, deg = 2, 3
    trees = [(0,), ((0,), 1)]
    pysiglib.prepare_log_sig(dim, deg, method=2, device=device)
    pysiglib.prepare_log_sig(dim, deg, method=3, device=device)
    pysiglib.prepare_branched_sig(dim, deg, planar=False, device=device)
    pysiglib.prepare_branched_sig(dim, deg, planar=True, device=device)
    pysiglib.prepare_branched_sig_coef(dim, trees, device=device)
    pysiglib.prepare_branched_log_sig(dim, deg, method=2, planar=True, device=device)
    pysiglib.prepare_branched_log_sig(dim, deg, method=3, planar=True, device=device)

    p1 = make_brownian_paths(50, (2, 6, dim), torch.float64, device=device).requires_grad_(True)
    p2 = make_brownian_paths(51, (2, 5, dim), torch.float64, device=device).requires_grad_(True)
    s1 = pt.sig(p1.detach(), degree=deg, scalar_term=True).requires_grad_(True)
    s2 = pt.sig(p2.detach(), degree=deg, scalar_term=True).requires_grad_(True)
    ls1 = pt.log_sig(p1.detach(), degree=deg, method=2).requires_grad_(True)
    ls2 = pt.log_sig(p2.detach(), degree=deg, method=2).requires_grad_(True)
    bs1 = pt.branched_sig(p1.detach(), degree=deg, scalar_term=True).requires_grad_(True)
    bs2 = pt.branched_sig(p2.detach(), degree=deg, scalar_term=True).requires_grad_(True)
    bs1_planar = pt.branched_sig(p1.detach(), degree=deg, planar=True, scalar_term=True).requires_grad_(True)
    bls1 = pt.branched_log_sig(p1.detach(), degree=deg, planar=True, method=2).requires_grad_(True)
    disp = torch.randn(2, dim, dtype=torch.float64, device=device, requires_grad=True)

    # Signature ops
    for stream in (False, True):
        torch.library.opcheck(
            torch.ops.pysiglib.sig,
            (p1, None, deg, False, False, 1.0, True, stream, "horner", 0, 1),
        )
    torch.library.opcheck(
        torch.ops.pysiglib.sig_combine,
        (s1, s2, dim, deg, False, False, 1),
    )
    torch.library.opcheck(
        torch.ops.pysiglib.sig_coef,
        (p1, [0, 1, 0, 1], [1, 1, 2], False, False, 1.0, True, "horner", 1),
    )
    torch.library.opcheck(
        torch.ops.pysiglib.sig_coef,
        (p1, [0, 1, 0, 1], [1, 1, 2], False, False, 1.0, False, "ps", 1),
    )
    torch.library.opcheck(
        torch.ops.pysiglib.transform_path,
        (p1, True, False, 1.0, 1),
    )
    torch.library.opcheck(
        torch.ops.pysiglib.sig_join,
        (s1, disp, dim, deg, False, 1),
    )

    # Log-signature ops
    torch.library.opcheck(
        torch.ops.pysiglib.sig_to_log_sig,
        (s1, dim, deg, False, False, 2, 1),
    )
    for stream in (False, True):
        torch.library.opcheck(
            torch.ops.pysiglib.log_sig_from_path,
            (p1, deg, stream, 1),
        )
    torch.library.opcheck(
        torch.ops.pysiglib.log_sig_combine,
        (ls1, ls2, dim, deg, False, False, 1),
    )
    torch.library.opcheck(
        torch.ops.pysiglib.logsig_to_sig,
        (ls1, dim, deg, False, False, 2, True, 1),
    )
    torch.library.opcheck(
        torch.ops.pysiglib.log_sig_join,
        (ls1, disp, dim, deg, 1),
    )

    # Branched signature ops
    _, _, tree_data = _branched_coef_data(trees, dim, False)
    for stream in (False, True):
        torch.library.opcheck(
            torch.ops.pysiglib.branched_sig,
            (p1, None, deg, False, False, 1.0, False, True, stream, 1),
        )
    torch.library.opcheck(
        torch.ops.pysiglib.branched_sig_coef,
        (p1, None, tree_data, False, False, 1.0, False, 1),
    )
    torch.library.opcheck(
        torch.ops.pysiglib.branched_sig_combine,
        (bs1, bs2, dim, deg, False, 1),
    )
    torch.library.opcheck(
        torch.ops.pysiglib.branched_sig_to_log_sig,
        (bs1_planar, dim, deg, False, False, True, 2, 1),
    )
    for stream in (False, True):
        torch.library.opcheck(
            torch.ops.pysiglib.branched_log_sig_from_path,
            (p1, deg, stream, 1),
        )
    torch.library.opcheck(
        torch.ops.pysiglib.branched_log_sig_join,
        (bls1, disp, dim, deg, False, 1),
    )

    # Kernel ops
    torch.library.opcheck(
        torch.ops.pysiglib.sig_kernel,
        (p1, p2, 1, 1, "finite_difference", 0, "linear", [], False, False, 1.0, 1, False, True),
    )
    torch.library.opcheck(
        torch.ops.pysiglib.sig_kernel,
        (p1, p2, 0, 0, "polynomial", 2, "linear", [], False, False, 1.0, 1, False, False),
    )
    torch.library.opcheck(
        torch.ops.pysiglib.sig_kernel_gram,
        (p1, p2, 1, 1, "finite_difference", 0, "linear", [], False, False, 1.0, 1, -1, False),
    )
    torch.library.opcheck(
        torch.ops.pysiglib.branched_sig_kernel,
        (p1, p2, None, None, 2, 0, 0, "finite_difference", 0, "linear", [], False, False, 1.0, 1, False),
    )
    torch.library.opcheck(
        torch.ops.pysiglib.branched_sig_kernel,
        (p1, p2, None, None, -1, 0, 0, "polynomial", 2, "linear", [], False, False, 1.0, 1, False),
    )
    torch.library.opcheck(
        torch.ops.pysiglib.branched_sig_kernel_gram,
        (p1, p2, None, None, 2, 0, 0, "finite_difference", 0, "linear", [], False, False, 1.0, 1, -1, False),
    )
    torch.library.opcheck(
        torch.ops.pysiglib.branched_sig_kernel_gram,
        (p1, p2, None, None, -1, 0, 0, "polynomial", 2, "linear", [], False, False, 1.0, 1, -1, False),
    )


# =========================================================================
# Dynamic shapes, forward-AD rejection, auxiliary grads, rank > 16, bounds
# =========================================================================

@pytest.mark.parametrize("device", DEVICES)
def test_compile_dynamic_shapes(device):
    compiled_sig = torch.compile(
        lambda x: pt.sig(x, degree=2, time_aug=True, scalar_term=True),
        fullgraph=True,
        backend="aot_eager",
    )
    for shape in [(2, 5, 2), (4, 7, 2), (3, 6, 3)]:
        x = make_brownian_paths(60 + shape[2], shape, torch.float64, device=device).requires_grad_(True)
        xe = x.detach().clone().requires_grad_(True)
        yc = compiled_sig(x)
        ye = pt.sig(xe, degree=2, time_aug=True, scalar_term=True)
        torch.testing.assert_close(yc, ye, atol=1e-9, rtol=1e-9)
        w = torch.randn_like(ye)
        (yc * w).sum().backward()
        (ye * w).sum().backward()
        torch.testing.assert_close(x.grad, xe.grad, atol=1e-9, rtol=1e-9)

    # Also test explicit dynamic=True across varying batch and length
    pysiglib.prepare_log_sig(2, 2, method=3, device=device)
    pysiglib.prepare_branched_sig(2, 2, device=device)
    pysiglib.prepare_branched_log_sig(2, 2, method=3, planar=True, device=device)
    for fn in [
        lambda x: pt.sig(x, degree=2),
        lambda x: pt.sig(x, degree=2, lead_lag=True, stream=True),
        lambda x: pt.log_sig(x, degree=2, method=3),
        lambda x: pt.log_sig(x, degree=2, method=3, stream=True),
        lambda x: pt.branched_sig(x, degree=2),
        lambda x: pt.branched_sig(x, degree=2, stream=True),
        lambda x: pt.branched_log_sig(x, degree=2, planar=True, method=3),
        lambda x: pt.branched_log_sig(x, degree=2, planar=True, method=3, stream=True),
        lambda x: pt.transform_path(x, time_aug=True),
        lambda x: pt.sig_kernel(x, x, dyadic_order=1),
        lambda x: pt.branched_sig_kernel(x, x, method="polynomial"),
    ]:
        cfn = torch.compile(fn, fullgraph=True, dynamic=True, backend="aot_eager")
        for shape in [(2, 5, 2), (4, 8, 2)]:
            x = make_brownian_paths(70 + shape[0], shape, torch.float64, device=device).requires_grad_(True)
            xe = x.detach().clone().requires_grad_(True)
            yc, ye = cfn(x), fn(xe)
            torch.testing.assert_close(yc, ye, atol=1e-9, rtol=1e-9)
            w = torch.randn_like(ye)
            (yc * w).sum().backward()
            (ye * w).sum().backward()
            torch.testing.assert_close(x.grad, xe.grad, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_forward_ad_rejected_all_ops(device):
    dim, deg = 2, 2
    trees = [(0,), ((0,), 1)]
    pysiglib.prepare_log_sig(dim, deg, method=2, device=device)
    pysiglib.prepare_log_sig(dim, deg, method=3, device=device)
    pysiglib.prepare_branched_sig(dim, deg, planar=False, device=device)
    pysiglib.prepare_branched_sig(dim, deg, planar=True, device=device)
    pysiglib.prepare_branched_sig_coef(dim, trees, device=device)
    pysiglib.prepare_branched_log_sig(dim, deg, method=2, planar=True, device=device)
    pysiglib.prepare_branched_log_sig(dim, deg, method=3, planar=True, device=device)

    x = make_brownian_paths(80, (2, 5, dim), torch.float64, device=device)
    y = make_brownian_paths(81, (2, 5, dim), torch.float64, device=device)
    s = pt.sig(x, deg, scalar_term=True)
    ls = pt.log_sig(x, deg, method=2)
    bs = pt.branched_sig(x, deg, scalar_term=True)
    bs_p = pt.branched_sig(x, deg, planar=True, scalar_term=True)
    bls = pt.branched_log_sig(x, deg, planar=True, method=2)
    disp = torch.randn(2, dim, dtype=torch.float64, device=device)

    cases = [
        (lambda a: pt.sig(a, deg), x),
        (lambda a: pt.sig_combine(a, s, dim, deg), s),
        (lambda a: pt.sig_coef(a, (0,)), x),
        (lambda a: pt.transform_path(a, time_aug=True), x),
        (lambda a: pt.linear_sig(a, dim, deg), disp),
        (lambda a: pt.sig_join(a, disp, dim, deg), s),
        (lambda a: pt.sig_to_log_sig(a, dim, deg, method=2), s),
        (lambda a: pt.log_sig(a, deg, method=3), x),
        (lambda a: pt.log_sig_combine(a, ls, dim, deg), ls),
        (lambda a: pt.logsig_to_sig(a, dim, deg, method=2), ls),
        (lambda a: pt.log_sig_join(a, disp, dim, deg), ls),
        (lambda a: pt.branched_sig(a, deg), x),
        (lambda a: pt.branched_sig_coef(a, trees), x),
        (lambda a: pt.branched_sig_combine(a, bs, dim, deg), bs),
        (lambda a: pt.branched_sig_to_log_sig(a, dim, deg, planar=True, method=2), bs_p),
        (lambda a: pt.branched_log_sig(a, deg, planar=True, method=3), x),
        (lambda a: pt.branched_log_sig_join(a, disp, dim, deg), bls),
        (lambda a: pt.sig_kernel(a, y, dyadic_order=0), x),
        (lambda a: pt.sig_kernel_gram(a, y, dyadic_order=0), x),
        (lambda a: pt.branched_sig_kernel(a, y, depth=2, dyadic_order=0), x),
        (lambda a: pt.branched_sig_kernel_gram(a, y, depth=2, dyadic_order=0), x),
    ]

    for fn, inp in cases:
        v = torch.ones_like(inp)
        with pytest.raises(NotImplementedError, match="forward-mode"):
            torch.func.jvp(fn, (inp,), (v,))
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(inp, v)
            with pytest.raises(NotImplementedError, match="forward-mode"):
                fn(dual)

    # Also verify compiled execution rejects forward-mode AD (never returns silent zeros)
    for fn in [
        lambda a: pt.sig(a, deg),
        lambda a: pt.sig_coef(a, (0,)),
        lambda a: pt.transform_path(a, time_aug=True),
        lambda a: pt.sig_kernel(a, y, dyadic_order=0),
    ]:
        v = torch.ones_like(x)
        compiled_jvp = torch.compile(lambda a, b: torch.func.jvp(fn, (a,), (b,)), backend="aot_eager")
        with pytest.raises(Exception, match="forward-mode"):
            compiled_jvp(x, v)
        compiled_fn = torch.compile(fn, fullgraph=True, backend="aot_eager")
        _ = compiled_fn(x)
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(x, v)
            with pytest.raises(Exception, match="forward-mode"):
                compiled_fn(dual)


@pytest.mark.parametrize("device", DEVICES)
def test_kernel_aux_state_grad_not_materialized(device, monkeypatch):
    from pysiglib.torch_api._ops import _kernels as ops_kernels

    seen = {}

    def _spy(op, key):
        orig = op._backward_fn

        def wrapped(ctx, *grads):
            seen[key] = grads[1:]
            return orig(ctx, *grads)

        monkeypatch.setattr(op, "_backward_fn", wrapped)

    _spy(ops_kernels.sig_kernel_op, "sig_kernel")
    _spy(ops_kernels.branched_sig_kernel_op, "branched_sig_kernel")
    _spy(ops_kernels.branched_sig_kernel_gram_op, "branched_sig_kernel_gram")

    x = make_brownian_paths(90, (2, 5, 2), torch.float64, device=device).requires_grad_(True)
    y = make_brownian_paths(91, (2, 5, 2), torch.float64, device=device).requires_grad_(True)

    # sig_kernel_op (polynomial): auxiliary solver_state must not require grad or materialize a grad tensor
    k, state = ops_kernels.sig_kernel_op(x, y, 0, 0, "polynomial", 2, "linear", [], False, False, 1.0, 1, False, False)
    assert not state.requires_grad
    k.sum().backward()
    assert seen["sig_kernel"] == (None,)
    assert x.grad is not None and y.grad is not None

    # branched_sig_kernel_op (polynomial): state, fit1, fit2 must not materialize grads
    x.grad = y.grad = None
    bk, bstate, f1, f2 = ops_kernels.branched_sig_kernel_op(
        x, y, None, None, -1, 0, 0, "polynomial", 2, "linear", [], False, False, 1.0, 1, False,
    )
    assert not bstate.requires_grad and not f1.requires_grad and not f2.requires_grad
    bk.sum().backward()
    assert seen["branched_sig_kernel"] == (None, None, None)
    assert x.grad is not None and y.grad is not None

    # branched_sig_kernel_gram_op (polynomial): fit1, fit2 must not materialize grads
    x.grad = y.grad = None
    bg, gf1, gf2 = ops_kernels.branched_sig_kernel_gram_op(
        x, y, None, None, -1, 0, 0, "polynomial", 2, "linear", [], False, False, 1.0, 1, -1, False,
    )
    assert not gf1.requires_grad and not gf2.requires_grad
    bg.sum().backward()
    assert seen["branched_sig_kernel_gram"] == (None, None)
    assert x.grad is not None and y.grad is not None


@pytest.mark.parametrize("device", DEVICES)
def test_high_rank_batch_shapes(device):
    import numpy as np

    shape = (1,) * 15 + (3, 2)  # rank 17 (> inline SmallShape capacity 16)
    if device == "cpu":
        arr = np.ones(shape, dtype=np.float64)
        out_np = pysiglib.sig(arr, 2)
        assert out_np.shape == (1,) * 15 + (pysiglib.sig_length(2, 2),)

    t = torch.ones(shape, dtype=torch.float64, device=device, requires_grad=True)
    out_t = pt.sig(t, 2)
    assert out_t.shape == (1,) * 15 + (pysiglib.sig_length(2, 2),)
    out_t.sum().backward()
    assert t.grad is not None and t.grad.shape == shape


def test_coef_direct_op_validation():
    path = torch.randn(2, 5, 2, dtype=torch.float64)
    # sig_coef: mismatched flat_words / word_degrees lengths or out-of-range letter
    with pytest.raises(ValueError):
        torch.ops.pysiglib.sig_coef(path, [0, 1], [3], False, False, 1.0, False, "ps", 1)
    with pytest.raises(ValueError):
        torch.ops.pysiglib.sig_coef(path, [0, 1, 0], [1], False, False, 1.0, False, "ps", 1)
    with pytest.raises(ValueError):
        torch.ops.pysiglib.sig_coef(path, [5], [1], False, False, 1.0, False, "ps", 1)
    with pytest.raises(ValueError):
        torch.ops.pysiglib.sig_coef(path, [], [], False, False, 1.0, False, "ps", 1)

    dummy = torch.zeros(2, 1, dtype=torch.float64)
    with pytest.raises(ValueError):
        torch.ops.pysiglib.sig_coef_backward(path, [0, 1], [3], dummy, dummy, False, False, 1.0, "ps", 1)
    with pytest.raises(ValueError):
        torch.ops.pysiglib.sig_coef_backward(path, [5], [1], dummy, dummy, False, False, 1.0, "ps", 1)

    # branched_sig_coef: empty, zero count, truncated, trailing, out-of-range label
    for bad_td in [
        [],
        [0],
        [2, 1, 0, 0],          # truncated (declares 2 trees, only 1 present)
        [1, 1, 0, 0, 99],      # trailing data
        [1, 1, 5, 0],          # label >= dim
        [1, 2, 0, 0, 1, 0],    # 2 roots in non-planar mode
    ]:
        with pytest.raises(ValueError):
            torch.ops.pysiglib.branched_sig_coef(path, None, bad_td, False, False, 1.0, False, 1)
        with pytest.raises(ValueError):
            torch.ops.pysiglib.branched_sig_coef_backward(path, dummy, dummy, None, bad_td, False, False, 1.0, False, 1)


def test_sig_coef_single_contiguous_copy(monkeypatch):
    base = torch.randn(2, 5, 4, dtype=torch.float64)
    nc = base[:, :, ::2]  # non-contiguous view, shape (2, 5, 2)
    assert not nc.is_contiguous()

    calls = 0
    orig_contiguous = torch.Tensor.contiguous

    def counting_contiguous(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_contiguous(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "contiguous", counting_contiguous)
    coefs = pysiglib.sig_coef(nc, [(0,), (0, 1)], prefixes=True)
    assert calls == 1

    calls = 0
    derivs = torch.ones_like(coefs)
    pysiglib.sig_coef_backprop(nc, [(0,), (0, 1)], coefs, derivs)
    assert calls == 1
