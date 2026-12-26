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
def test_compile_sig_coef(device, prefixes):
    path = make_brownian_paths(6, (3, 8, 3), torch.float64, device=device).requires_grad_(True)
    words = [(0,), (1, 2), (2, 0, 1)]
    _assert_compile_matches_eager(
        lambda x: pt.sig_coef(x, words, prefixes=prefixes, time_aug=True),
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
    c1 = torch.randn(2, 4, 4, dtype=torch.float64, device=device) * 0.05
    _assert_compile_matches_eager(
        lambda a, b, c: pt.branched_sig_kernel(a, b, correction1=c, normalize=True, **kwargs),
        [x1, x2, c1],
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
# torch.library.opcheck across all 20 registered custom ops
# =========================================================================

_OPCHECK_UTILS = (
    "test_schema",
    "test_autograd_registration",
    "test_faketensor",
    "test_aot_dispatch_static",
)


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
    torch.library.opcheck(
        torch.ops.pysiglib.sig,
        (p1, None, deg, False, False, 1.0, True, "horner", 0, 1),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.sig_combine,
        (s1, s2, dim, deg, False, False, 1),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.sig_coef,
        (p1, [0, 1, 0, 1], [1, 1, 2], False, False, 1.0, True, "horner", 1),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.sig_coef,
        (p1, [0, 1, 0, 1], [1, 1, 2], False, False, 1.0, False, "ps", 1),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.transform_path,
        (p1, True, False, 1.0, 1),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.sig_join,
        (s1, disp, dim, deg, False, 1),
        test_utils=_OPCHECK_UTILS,
    )

    # Log-signature ops
    torch.library.opcheck(
        torch.ops.pysiglib.sig_to_log_sig,
        (s1, dim, deg, False, False, 2, 1),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.log_sig_from_path,
        (p1, deg, 1),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.log_sig_combine,
        (ls1, ls2, dim, deg, False, False, 1),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.logsig_to_sig,
        (ls1, dim, deg, False, False, 2, True, 1),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.log_sig_join,
        (ls1, disp, dim, deg, 1),
        test_utils=_OPCHECK_UTILS,
    )

    # Branched signature ops
    basis_elements, tree_deg, tree_data = _branched_coef_data(trees, dim, False)
    torch.library.opcheck(
        torch.ops.pysiglib.branched_sig,
        (p1, None, deg, False, False, 1.0, False, True, 1),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.branched_sig_coef,
        (p1, None, tree_data, len(basis_elements), tree_deg, False, False, 1.0, False, 1),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.branched_sig_combine,
        (bs1, bs2, dim, deg, False, 1),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.branched_sig_to_log_sig,
        (bs1_planar, dim, deg, False, False, True, 2, 1),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.branched_log_sig_from_path,
        (p1, deg, 1),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.branched_log_sig_join,
        (bls1, disp, dim, deg, False, 1),
        test_utils=_OPCHECK_UTILS,
    )

    # Kernel ops
    torch.library.opcheck(
        torch.ops.pysiglib.sig_kernel,
        (p1, p2, 1, 1, "finite_difference", 0, "linear", [], False, False, 1.0, 1, False, True),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.sig_kernel_gram,
        (p1, p2, False, 1, 1, "finite_difference", 0, "linear", [], False, False, 1.0, 1, -1, False),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.branched_sig_kernel,
        (p1, p2, None, None, 2, 0, 0, "finite_difference", 0, "linear", [], False, False, 1.0, 1, False),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.branched_sig_kernel,
        (p1, p2, None, None, -1, 0, 0, "polynomial", 2, "linear", [], False, False, 1.0, 1, False),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.branched_sig_kernel_gram,
        (p1, p2, None, None, False, 2, 0, 0, "finite_difference", 0, "linear", [], False, False, 1.0, 1, -1, False),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        torch.ops.pysiglib.branched_sig_kernel_gram,
        (p1, p2, None, None, False, -1, 0, 0, "polynomial", 2, "linear", [], False, False, 1.0, 1, -1, False),
        test_utils=_OPCHECK_UTILS,
    )
