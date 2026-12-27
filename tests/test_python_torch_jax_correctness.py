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

import warnings

import numpy as np
import pytest
import torch

import pysiglib
import pysiglib.torch_api as torch_api
from pysiglib._core.error_codes import err_msg
from pysiglib._core.param_checks import ensure_contiguous_storage, should_check_cuda_warnings
from pysiglib.load_siglib import _pysiglib
from pysiglib.log_sig.log_sig_backprop import _log_sig_from_path_backprop
from conftest import DEVICES, CUDA_AVAILABLE, check_close, skip_no_cuda


# =========================================================================
# Array validation and error codes
# =========================================================================

def test_non_sig_inputs_reject_plus_one_width():
    """Only signatures can have an extra scalar term."""
    d, deg = 2, 3
    pysiglib.prepare_log_sig(d, deg, method=2)
    pysiglib.prepare_log_sig(d, deg, method=3)
    ls_len = pysiglib.log_sig_length(d, deg)

    with pytest.raises(ValueError):
        pysiglib.linear_sig(np.zeros((d + 1,), dtype=np.float64), d, deg)

    sig = pysiglib.sig(np.zeros((4, d), dtype=np.float64), deg)
    with pytest.raises(ValueError):
        pysiglib.sig_join(sig, np.zeros((d + 1,), dtype=np.float64), d, deg)

    ls = np.zeros((ls_len,), dtype=np.float64)
    ls_plus1 = np.zeros((ls_len + 1,), dtype=np.float64)
    with pytest.raises(ValueError):
        pysiglib.log_sig_combine(ls_plus1, ls_plus1, d, deg)
    with pytest.raises(ValueError):
        pysiglib.log_sig_join(ls_plus1, np.zeros((d,), dtype=np.float64), d, deg)
    with pytest.raises(ValueError):
        pysiglib.log_sig_join(ls, np.zeros((d + 1,), dtype=np.float64), d, deg)
    with pytest.raises(ValueError):
        pysiglib.logsig_to_sig(ls_plus1, d, deg, method=2)

    path = np.zeros((4, d), dtype=np.float64)
    words = [(0,), (1,)]
    coefs = pysiglib.sig_coef(path, words, prefixes=True)
    bad_coefs = np.zeros((coefs.shape[-1] + 1,), dtype=np.float64)
    with pytest.raises(ValueError):
        pysiglib.sig_coef_backprop(path, words, bad_coefs, bad_coefs)

    trees = [(0,), ((0,), 1)]
    pysiglib.prepare_branched_sig_coef(d, trees)
    bcoefs = pysiglib.branched_sig_coef(path, trees)
    bad_bcoefs = np.zeros((bcoefs.shape[-1] + 1,), dtype=np.float64)
    with pytest.raises(ValueError):
        pysiglib.branched_sig_coef_backprop(path, trees, bad_bcoefs, bad_bcoefs)


def test_kernel_derivs_reject_unsupported_device():
    path = torch.zeros((2, 5, 2), dtype=torch.float64)
    meta_scalar = torch.empty((2,), dtype=torch.float64, device="meta")
    with pytest.raises(ValueError, match="Unsupported torch device"):
        pysiglib.sig_kernel_backprop(meta_scalar, path, path, dyadic_order=0)
    with pytest.raises(ValueError, match="Unsupported torch device"):
        pysiglib.branched_sig_kernel_backprop(meta_scalar, path, path, depth=2, dyadic_order=0)


def test_error_codes_handles_cuda_index_string_and_unknown_code():
    msg_unknown = err_msg(999, "cpu")
    assert "Unknown error (999)" in msg_unknown
    msg_cuda_str = err_msg(5, "cuda:0")
    assert "Could not find prepared cache" in msg_cuda_str
    assert "(5)" in msg_cuda_str
    msg_cuda_dev = err_msg(5, torch.device("cuda", 0))
    assert "Could not find prepared cache" in msg_cuda_dev
    if CUDA_AVAILABLE:
        pysiglib.clear_cache(device="cuda")
        with pytest.raises(Exception):
            pysiglib.branched_sig(torch.zeros((3, 2), dtype=torch.float64, device="cuda:0"), 3)
        assert "device='cuda'" in err_msg(5, "cuda:0")
        assert "device='cuda'" in err_msg(5, torch.device("cuda", 0))


@skip_no_cuda
def test_bindings_preserve_torch_device_and_non_default_stream():
    rng = np.random.default_rng(7)
    x_np = rng.normal(size=(4, 8, 2))
    y_np = rng.normal(size=(4, 8, 2))
    dev = torch.device("cuda", 0)

    p = torch.tensor(x_np, dtype=torch.float64, device=dev)
    assert pysiglib.sig_kernel(p, p, dyadic_order=0).device == dev
    assert pysiglib.sig(p, 2).device == dev

    # Non-default CUDA stream synchronization across CUSIG callers
    stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(stream):
        px = torch.tensor(x_np, dtype=torch.float64, device=dev)
        py = torch.tensor(y_np, dtype=torch.float64, device=dev)
        px = px * 1.5 + 0.25
        py = py * 0.75 - 0.1
        s1 = pysiglib.sig(px, 3)
        s2 = pysiglib.sig(py, 3)
        sc = pysiglib.sig_combine(s1, s2, 2, 3)
        tp = pysiglib.transform_path(px, time_aug=True)
        sk = pysiglib.sig_kernel(px, py, dyadic_order=1)
    stream.synchronize()

    x_ref = x_np * 1.5 + 0.25
    y_ref = y_np * 0.75 - 0.1
    check_close(sc, pysiglib.sig_combine(pysiglib.sig(x_ref, 3), pysiglib.sig(y_ref, 3), 2, 3))
    check_close(tp, pysiglib.transform_path(x_ref, time_aug=True))
    check_close(sk, pysiglib.sig_kernel(x_ref, y_ref, dyadic_order=1))


# =========================================================================
# Backprop cross-input validation & empty-batch kernel shapes
# =========================================================================

def test_backprop_cross_input_validation():
    rng = np.random.default_rng(11)
    d, deg = 2, 3
    pysiglib.prepare_log_sig(d, deg, method=1)
    pysiglib.prepare_log_sig(d, deg, method=3)
    pysiglib.prepare_branched_sig(d, deg)

    path_np = rng.normal(size=(3, 5, d))
    path_t64 = torch.tensor(path_np, dtype=torch.float64)
    path_t32 = torch.tensor(path_np, dtype=torch.float32)

    sig_np = pysiglib.sig(path_np, deg)
    sig_t64 = torch.tensor(sig_np, dtype=torch.float64)
    sig_t32 = torch.tensor(sig_np, dtype=torch.float32)
    ls_np = pysiglib.sig_to_log_sig(sig_np, d, deg, method=1)
    ls_t64 = torch.tensor(ls_np, dtype=torch.float64)
    ls_t32 = torch.tensor(ls_np, dtype=torch.float32)

    # logsig_to_sig_backprop: type / dtype / batch_shape mismatches
    with pytest.raises(ValueError):
        pysiglib.logsig_to_sig_backprop(ls_np, sig_t64, d, deg, method=1)
    with pytest.raises(ValueError):
        pysiglib.logsig_to_sig_backprop(ls_t64, sig_t32, d, deg, method=1)
    with pytest.raises(ValueError):
        pysiglib.logsig_to_sig_backprop(ls_t64, sig_t64[:2], d, deg, method=1)

    # sig_to_log_sig_backprop: method=3, type / batch_shape mismatches
    with pytest.raises(ValueError):
        pysiglib.sig_to_log_sig_backprop(sig_t64, ls_t64, d, deg, method=3)
    with pytest.raises(ValueError):
        pysiglib.sig_to_log_sig_backprop(sig_np, ls_t64, d, deg, method=1)
    with pytest.raises(ValueError):
        pysiglib.sig_to_log_sig_backprop(sig_t64, ls_t64[:2], d, deg, method=1)

    # _log_sig_from_path_backprop: type / batch_shape mismatches
    ls3_np = pysiglib.log_sig(path_np, deg, method=3)
    ls3_t64 = torch.tensor(ls3_np, dtype=torch.float64)
    with pytest.raises(ValueError):
        _log_sig_from_path_backprop(ls3_np, path_t64, deg)
    with pytest.raises(ValueError):
        _log_sig_from_path_backprop(ls3_t64[:2], path_t64, deg)

    # sig_backprop: batch_shape mismatch must raise even when path batch_size == 0
    empty_path = np.empty((0, 5, d), dtype=np.float64)
    with pytest.raises(ValueError):
        pysiglib.sig_backprop(empty_path, sig_np, sig_np, deg)

    # branched_sig_backprop: type / dtype / batch_shape mismatches (incl. empty batch)
    bsig_np = pysiglib.branched_sig(path_np, deg)
    bsig_t64 = torch.tensor(bsig_np, dtype=torch.float64)
    bsig_t32 = torch.tensor(bsig_np, dtype=torch.float32)
    with pytest.raises(ValueError):
        pysiglib.branched_sig_backprop(path_np, bsig_t64, bsig_t64, deg)
    with pytest.raises(ValueError):
        pysiglib.branched_sig_backprop(path_t64, bsig_t32, bsig_t32, deg)
    with pytest.raises(ValueError):
        pysiglib.branched_sig_backprop(path_t64, bsig_t64[:2], bsig_t64[:2], deg)
    with pytest.raises(ValueError):
        pysiglib.branched_sig_backprop(empty_path, bsig_np, bsig_np, deg)

    # sig_coef_backprop: numpy/torch mismatch
    words = [(0,), (0, 1)]
    coefs_np = pysiglib.sig_coef(path_np, words, prefixes=False)
    with pytest.raises(ValueError):
        pysiglib.sig_coef_backprop(path_t64, words, coefs_np, coefs_np)

    # sig_kernel_backprop: dtype, return_grid shape, k_grid validation
    y_t64 = torch.tensor(rng.normal(size=(3, 5, d)), dtype=torch.float64)
    derivs_t32 = torch.ones((3,), dtype=torch.float32)
    with pytest.raises(ValueError):
        pysiglib.sig_kernel_backprop(derivs_t32, path_t64, y_t64, dyadic_order=1)
    bad_grid_derivs = torch.ones((3, 4, 4), dtype=torch.float64)
    with pytest.raises(ValueError):
        pysiglib.sig_kernel_backprop(bad_grid_derivs, path_t64, y_t64, dyadic_order=1, return_grid=True)
    good_k_grid = pysiglib.sig_kernel(path_t64, y_t64, dyadic_order=1, return_grid=True)
    with pytest.raises(ValueError):
        pysiglib.sig_kernel_backprop(
            torch.ones((3,), dtype=torch.float64), path_t64, y_t64,
            dyadic_order=1, k_grid=good_k_grid.to(torch.float32))
    with pytest.raises(ValueError):
        pysiglib.sig_kernel_backprop(
            torch.ones((3,), dtype=torch.float64), path_t64, y_t64,
            dyadic_order=1, k_grid=good_k_grid.numpy())
    with pytest.raises(ValueError):
        pysiglib.sig_kernel_backprop(
            torch.ones((3,), dtype=torch.float64), path_t64, y_t64,
            dyadic_order=1, k_grid=bad_grid_derivs)

    # branched_sig_kernel_backprop: derivs dtype, k_stack dtype
    with pytest.raises(ValueError):
        pysiglib.branched_sig_kernel_backprop(derivs_t32, path_t64, y_t64, depth=2, dyadic_order=0)
    bad_k_stack = torch.ones((3, 3, 5, 5), dtype=torch.float32)
    with pytest.raises(ValueError):
        pysiglib.branched_sig_kernel_backprop(
            torch.ones((3,), dtype=torch.float64), path_t64, y_t64,
            depth=2, dyadic_order=0, k_stack=bad_k_stack)


@skip_no_cuda
def test_backprop_rejects_cpu_cuda_mismatch():
    d, deg = 2, 3
    pysiglib.prepare_log_sig(d, deg, method=1)
    pysiglib.prepare_log_sig(d, deg, method=3)
    pysiglib.prepare_branched_sig(d, deg)

    path_cpu = torch.randn((2, 5, d), dtype=torch.float64, device="cpu")
    sig_cpu = pysiglib.sig(path_cpu, deg)
    ls_cpu = pysiglib.sig_to_log_sig(sig_cpu, d, deg, method=1)
    bsig_cpu = pysiglib.branched_sig(path_cpu, deg)

    with pytest.raises(ValueError):
        pysiglib.logsig_to_sig_backprop(ls_cpu, sig_cpu.cuda(), d, deg, method=1)
    with pytest.raises(ValueError):
        pysiglib.sig_to_log_sig_backprop(sig_cpu, ls_cpu.cuda(), d, deg, method=1)
    with pytest.raises(ValueError):
        _log_sig_from_path_backprop(ls_cpu.cuda(), path_cpu, deg)
    with pytest.raises(ValueError):
        pysiglib.branched_sig_backprop(path_cpu, bsig_cpu.cuda(), bsig_cpu.cuda(), deg)
    with pytest.raises(ValueError, match="same device"):
        pysiglib.sig_kernel_backprop(torch.ones(2, dtype=path_cpu.dtype, device="cuda"),
                                     path_cpu, path_cpu, dyadic_order=0)


@pytest.mark.parametrize("device", DEVICES)
def test_kernel_backprop_validates_paths_and_derivs(device):
    x = torch.zeros((2, 3, 4, 2), device=device)
    derivs = x.new_ones((2, 3))
    with pytest.raises(ValueError, match="different dimensions"):
        pysiglib.sig_kernel_backprop(derivs, x, x[..., :1], dyadic_order=0)
    with pytest.raises(ValueError, match="same dtype"):
        pysiglib.sig_kernel_backprop(derivs, x, x.double(), dyadic_order=0)
    with pytest.raises(ValueError, match="batch shape"):
        pysiglib.sig_kernel_backprop(derivs, x, x.transpose(0, 1), dyadic_order=0)
    with pytest.raises(ValueError, match="batch shape"):
        pysiglib.sig_kernel_backprop(derivs.T, x, x, dyadic_order=0)
    with pytest.raises(ValueError, match="batch size"):
        pysiglib.sig_kernel_gram_backprop(derivs, x, x, dyadic_order=0)


@pytest.mark.parametrize("device", ["numpy", *DEVICES])
@pytest.mark.parametrize("branched", [False, True])
def test_grid_backprop_preserves_leading_dims(device, branched):
    rng = np.random.default_rng(94)
    x = rng.normal(scale=.1, size=(2, 3, 4, 2))
    y = rng.normal(scale=.1, size=(2, 3, 5, 2))
    derivs = rng.normal(size=(2, 3, 5, 7)).swapaxes(-1, -2)
    if device != "numpy":
        x, y, derivs = (torch.as_tensor(a, device=device) for a in (x, y, derivs))
    backprop = pysiglib.branched_sig_kernel_backprop if branched else pysiglib.sig_kernel_backprop
    opts = dict(dyadic_order=(1, 0), return_grid=True, right_deriv=True)
    if branched:
        opts["depth"] = 2
    actual = backprop(derivs, x, y, **opts)
    flat = backprop(derivs.reshape(6, 7, 5), x.reshape(6, 4, 2), y.reshape(6, 5, 2), **opts)
    for result, ref, path in zip(actual, flat, (x, y)):
        assert result.shape == path.shape
        check_close(result, ref.reshape(path.shape))


@pytest.mark.parametrize("device", ["numpy", *DEVICES])
@pytest.mark.parametrize("return_grid", [False, True])
def test_empty_batch_kernel_outputs(device, return_grid):
    x = np.empty((2, 0, 5, 2), dtype=np.float32)
    y = np.empty((2, 0, 6, 2), dtype=np.float32)
    if device != "numpy":
        x, y = torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)

    for kernel, options in ((pysiglib.sig_kernel, {}), (pysiglib.branched_sig_kernel, {"depth": 2})):
        result = kernel(x, y, dyadic_order=1, return_grid=return_grid, **options)
        assert result.shape == ((2, 0, 9, 11) if return_grid else (2, 0))
        assert type(result) is type(x)
        assert result.dtype == x.dtype
        if device != "numpy":
            assert result.device == x.device


@pytest.mark.parametrize("time_aug", [False, True])
@pytest.mark.parametrize("lead_lag", [False, True])
def test_empty_batch_kernel_backprop_preserves_original_path_shape(time_aug, lead_lag):
    x = np.empty((0, 5, 2), dtype=np.float64)
    y = np.empty((0, 6, 2), dtype=np.float64)
    derivs = np.empty((0,), dtype=np.float64)

    ld, rd = pysiglib.sig_kernel_backprop(
        derivs, x, y, dyadic_order=0, time_aug=time_aug, lead_lag=lead_lag,
        left_deriv=True, right_deriv=True,
    )
    assert ld.shape == (0, 5, 2)
    assert rd.shape == (0, 6, 2)

    bld, brd = pysiglib.branched_sig_kernel_backprop(
        derivs, x, y, depth=2, dyadic_order=0, time_aug=time_aug, lead_lag=lead_lag,
        left_deriv=True, right_deriv=True,
    )
    assert bld.shape == (0, 5, 2)
    assert brd.shape == (0, 6, 2)


# =========================================================================
# branched_sig_kernel_gram asymmetric dyadic_order & stream index bounds
# =========================================================================

@pytest.mark.parametrize("device", DEVICES)
def test_branched_sig_kernel_gram_asymmetric_dyadic_order_not_mirrored(device):
    rng = np.random.default_rng(19)
    x_np = rng.normal(scale=0.3, size=(3, 6, 2))
    x = torch.tensor(x_np, dtype=torch.float64, device=device)

    gram_same_obj = pysiglib.branched_sig_kernel_gram(x, x, depth=2, dyadic_order=(0, 2))
    gram_distinct = pysiglib.branched_sig_kernel_gram(x, x.clone(), depth=2, dyadic_order=(0, 2))
    check_close(gram_same_obj, gram_distinct)


def test_streams_reject_negative_relative_end_and_high_start_indices():
    rng = np.random.default_rng(23)
    d, deg = 2, 2
    pysiglib.prepare_log_sig(d, deg, method=2)
    pysiglib.prepare_log_sig(d, deg, method=3)
    pysiglib.prepare_branched_sig(d, deg)

    pts = rng.normal(size=(6, d))
    streams = [
        pysiglib.SigStream(d, deg),
        pysiglib.LogSigStream(d, deg, method=2),
        pysiglib.BranchedSigStream(d, deg),
    ]
    for st in streams:
        for p in pts:
            st.push(p)
        st.pop_front()
        st.pop_front()
        # Valid retained absolute indices are now [2, 5]
        with pytest.raises(IndexError):
            st.sig(2, 1)  # ei == -1 (previously wrapped around!)
        with pytest.raises(IndexError):
            st.sig(2, 0)  # ei == -2
        with pytest.raises(IndexError):
            st.sig(6, 5)  # si >= len
        with pytest.raises(IndexError):
            st.sig(1, 5)  # si < 0
        # Valid query still works
        _ = st.sig(2, 5)


# =========================================================================
# torch_api NumPy preservation
# =========================================================================

def test_torch_api_preserves_numpy_outputs():
    rng = np.random.default_rng(31)
    d, deg = 2, 2
    pysiglib.prepare_log_sig(d, deg, method=1)
    pysiglib.prepare_log_sig(d, deg, method=2)
    pysiglib.prepare_log_sig(d, deg, method=3)
    pysiglib.prepare_branched_sig(d, deg)
    pysiglib.prepare_branched_sig(d, deg, planar=True)
    pysiglib.prepare_branched_log_sig(d, deg, method=0)
    pysiglib.prepare_branched_log_sig(d, deg, method=3, planar=True)
    trees = [(0,), ((0,), 1)]
    pysiglib.prepare_branched_sig_coef(d, trees)

    x = rng.normal(scale=0.3, size=(3, 5, d))
    y = rng.normal(scale=0.3, size=(3, 5, d))
    disp = rng.normal(scale=0.3, size=(3, d))

    s1 = torch_api.sig(x, deg)
    s2 = torch_api.sig(y, deg)
    assert isinstance(s1, np.ndarray)
    check_close(s1, pysiglib.sig(x, deg))

    sc = torch_api.sig_combine(s1, s2, d, deg)
    assert isinstance(sc, np.ndarray)
    check_close(sc, pysiglib.sig_combine(s1, s2, d, deg))

    coef = torch_api.sig_coef(x, [(0,), (0, 1)])
    assert isinstance(coef, np.ndarray)
    check_close(coef, pysiglib.sig_coef(x, [(0,), (0, 1)]))

    tp = torch_api.transform_path(x, time_aug=True)
    assert isinstance(tp, np.ndarray)
    check_close(tp, pysiglib.transform_path(x, time_aug=True))

    ls = torch_api.sig_to_log_sig(s1, d, deg, method=2)
    ls2 = torch_api.sig_to_log_sig(s2, d, deg, method=2)
    assert isinstance(ls, np.ndarray)
    check_close(ls, pysiglib.sig_to_log_sig(s1, d, deg, method=2))

    for m in (0, 1, 2, 3):
        ls_m = torch_api.log_sig(x, deg, method=m)
        assert isinstance(ls_m, np.ndarray)
        check_close(ls_m, pysiglib.log_sig(x, deg, method=m))

    lsc = torch_api.log_sig_combine(ls, ls2, d, deg)
    assert isinstance(lsc, np.ndarray)
    check_close(lsc, pysiglib.log_sig_combine(ls, ls2, d, deg))

    s_rec = torch_api.logsig_to_sig(ls, d, deg, method=2)
    assert isinstance(s_rec, np.ndarray)
    check_close(s_rec, pysiglib.logsig_to_sig(ls, d, deg, method=2))

    lin_s = torch_api.linear_sig(disp, d, deg)
    assert isinstance(lin_s, np.ndarray)
    check_close(lin_s, pysiglib.linear_sig(disp, d, deg))

    for prepend in (False, True):
        sj = torch_api.sig_join(s1, disp, d, deg, prepend=prepend)
        assert isinstance(sj, np.ndarray)
        check_close(sj, pysiglib.sig_join(s1, disp, d, deg, prepend=prepend))

    lsj = torch_api.log_sig_join(ls, disp, d, deg)
    assert isinstance(lsj, np.ndarray)
    check_close(lsj, pysiglib.log_sig_join(ls, disp, d, deg))

    sk = torch_api.sig_kernel(x, y, dyadic_order=0)
    assert isinstance(sk, np.ndarray)
    check_close(sk, pysiglib.sig_kernel(x, y, dyadic_order=0))

    skg = torch_api.sig_kernel_gram(x, y, dyadic_order=0)
    assert isinstance(skg, np.ndarray)
    check_close(skg, pysiglib.sig_kernel_gram(x, y, dyadic_order=0))

    ss = torch_api.sig_score(x, y, dyadic_order=0)
    assert isinstance(ss, np.ndarray)
    check_close(ss, pysiglib.sig_score(x, y, dyadic_order=0))

    ess = torch_api.expected_sig_score(x, y, dyadic_order=0)
    assert isinstance(ess, np.ndarray)
    check_close(ess, pysiglib.expected_sig_score(x, y, dyadic_order=0))

    mmd = torch_api.sig_mmd(x, y, dyadic_order=0)
    assert isinstance(mmd, np.ndarray)
    check_close(mmd, pysiglib.sig_mmd(x, y, dyadic_order=0))

    bs1 = torch_api.branched_sig(x, deg)
    bs2 = torch_api.branched_sig(y, deg)
    assert isinstance(bs1, np.ndarray)
    check_close(bs1, pysiglib.branched_sig(x, deg))

    bsc = torch_api.branched_sig_combine(bs1, bs2, d, deg)
    assert isinstance(bsc, np.ndarray)
    check_close(bsc, pysiglib.branched_sig_combine(bs1, bs2, d, deg))

    bcoef = torch_api.branched_sig_coef(x, trees)
    assert isinstance(bcoef, np.ndarray)
    check_close(bcoef, pysiglib.branched_sig_coef(x, trees))

    bls = torch_api.branched_sig_to_log_sig(bs1, d, deg, method=0)
    assert isinstance(bls, np.ndarray)
    check_close(bls, pysiglib.branched_sig_to_log_sig(bs1, d, deg, method=0))

    bls3 = torch_api.branched_log_sig(x, deg, planar=True, method=3)
    assert isinstance(bls3, np.ndarray)
    check_close(bls3, pysiglib.branched_log_sig(x, deg, planar=True, method=3))

    bsk = torch_api.branched_sig_kernel(x, y, depth=2, dyadic_order=0)
    assert isinstance(bsk, np.ndarray)
    check_close(bsk, pysiglib.branched_sig_kernel(x, y, depth=2, dyadic_order=0))

    bskg = torch_api.branched_sig_kernel_gram(x, y, depth=2, dyadic_order=0)
    assert isinstance(bskg, np.ndarray)
    check_close(bskg, pysiglib.branched_sig_kernel_gram(x, y, depth=2, dyadic_order=0))

    bss = torch_api.branched_sig_score(x, y, depth=2, dyadic_order=0)
    assert isinstance(bss, np.ndarray)
    check_close(bss, pysiglib.branched_sig_score(x, y, depth=2, dyadic_order=0))

    ebss = torch_api.expected_branched_sig_score(x, y, depth=2, dyadic_order=0)
    assert isinstance(ebss, np.ndarray)
    check_close(ebss, pysiglib.expected_branched_sig_score(x, y, depth=2, dyadic_order=0))

    bmmd = torch_api.branched_sig_mmd(x, y, depth=2, dyadic_order=0)
    assert isinstance(bmmd, np.ndarray)
    check_close(bmmd, pysiglib.branched_sig_mmd(x, y, depth=2, dyadic_order=0))

    # Mixed numpy + torch must raise ValueError cleanly
    with pytest.raises(ValueError):
        torch_api.sig_combine(torch.tensor(s1), s2, d, deg)
    with pytest.raises(ValueError):
        torch_api.sig_join(torch.tensor(s1), disp, d, deg)
    with pytest.raises(ValueError):
        torch_api.branched_sig_join(torch.tensor(bs1), disp, d, deg)


# =========================================================================
# JAX static kernels, StaticKernel contract, 4D+ batches, branched vmap
# =========================================================================

@pytest.mark.skipif(not pysiglib.BUILT_WITH_JAX_FFI, reason="pysiglib built without JAX FFI")
def test_jax_static_kernels_contract_validation_and_4d_batches():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    import pysiglib.jax_api as jax_api

    # Constructor validation
    with pytest.raises(ValueError):
        jax_api.ScaledLinearKernel(scale=-1.0)
    with pytest.raises(ValueError):
        jax_api.RBFKernel(sigma=0.0)
    with pytest.raises(ValueError):
        jax_api.PolynomialKernel(degree=-1.0)
    with pytest.raises(ValueError):
        jax_api.PolynomialKernel(scale=-0.5)
    with pytest.raises(ValueError):
        jax_api.Matern12Kernel(sigma=-1.0)
    with pytest.raises(ValueError):
        jax_api.Matern32Kernel(sigma=0.0)
    with pytest.raises(ValueError):
        jax_api.Matern52Kernel(sigma=0.0)
    with pytest.raises(ValueError):
        jax_api.RationalQuadraticKernel(sigma=0.0, alpha=1.0)
    with pytest.raises(ValueError):
        jax_api.RationalQuadraticKernel(sigma=1.0, alpha=0.0)

    kernels = [
        jax_api.LinearKernel(),
        jax_api.ScaledLinearKernel(scale=1.5),
        jax_api.RBFKernel(sigma=1.2),
        jax_api.PolynomialKernel(degree=2.0, gamma=1.0, scale=0.5),
        jax_api.Matern12Kernel(sigma=1.0),
        jax_api.Matern32Kernel(sigma=1.0),
        jax_api.Matern52Kernel(sigma=1.0),
        jax_api.RationalQuadraticKernel(sigma=1.0, alpha=2.0),
    ]
    for k in kernels:
        assert isinstance(k, jax_api.StaticKernel)

    rng = np.random.default_rng(41)
    x4d = jnp.asarray(rng.normal(scale=0.3, size=(2, 3, 5, 2)), dtype=jnp.float32)
    y4d = jnp.asarray(rng.normal(scale=0.3, size=(2, 3, 6, 2)), dtype=jnp.float32)
    x3d = x4d.reshape((6, 5, 2))
    y3d = y4d.reshape((6, 6, 2))

    # Direct kernel evaluation on 4D matches reshaped 3D
    for k in kernels:
        g4 = k(x4d, y4d)
        g3 = k(x3d, y3d).reshape((2, 3, 4, 5))
        np.testing.assert_allclose(np.asarray(g4), np.asarray(g3), atol=1e-5, rtol=1e-5)

    # Non-integer PolynomialKernel with negative base values produces finite values & grads
    poly_frac = jax_api.PolynomialKernel(degree=2.5, gamma=-5.0, scale=1.0)
    val_poly, grad_poly = jax.value_and_grad(
        lambda a: jnp.sum(poly_frac(a, y3d))
    )(x3d)
    assert np.isfinite(np.asarray(val_poly))
    assert np.all(np.isfinite(np.asarray(grad_poly)))

    # sig_kernel & branched_sig_kernel on 4D batches (forward + grad)
    rbf = jax_api.RBFKernel(sigma=1.0)
    k4 = jax_api.sig_kernel(x4d, y4d, dyadic_order=0, static_kernel=rbf)
    k3 = jax_api.sig_kernel(x3d, y3d, dyadic_order=0, static_kernel=rbf).reshape((2, 3))
    np.testing.assert_allclose(np.asarray(k4), np.asarray(k3), atol=1e-5, rtol=1e-5)

    g4 = jax.grad(lambda a: jnp.sum(jax_api.sig_kernel(a, y4d, dyadic_order=0, static_kernel=rbf)))(x4d)
    g3 = jax.grad(lambda a: jnp.sum(jax_api.sig_kernel(a, y3d, dyadic_order=0, static_kernel=rbf)))(x3d).reshape(x4d.shape)
    np.testing.assert_allclose(np.asarray(g4), np.asarray(g3), atol=1e-4, rtol=1e-4)

    bk4 = jax_api.branched_sig_kernel(x4d, y4d, depth=2, dyadic_order=0, static_kernel=rbf)
    bk3 = jax_api.branched_sig_kernel(x3d, y3d, depth=2, dyadic_order=0, static_kernel=rbf).reshape((2, 3))
    np.testing.assert_allclose(np.asarray(bk4), np.asarray(bk3), atol=1e-5, rtol=1e-5)

    # Custom subclass of jax_api.StaticKernel works with jit and grad
    class ScaledDotKernel(jax_api.StaticKernel):
        def __call__(self, x, y):
            dx = jnp.diff(x, axis=-2)
            dy = jnp.diff(y, axis=-2)
            return 2.0 * jnp.matmul(dx, jnp.swapaxes(dy, -2, -1))

    custom_k = ScaledDotKernel()
    val_custom = jax.jit(lambda a, b: jax_api.sig_kernel(a, b, dyadic_order=0, static_kernel=custom_k))(x4d, y4d)
    ref_custom = jax_api.sig_kernel(x4d, y4d, dyadic_order=0, static_kernel=jax_api.ScaledLinearKernel(scale=np.sqrt(2.0)))
    np.testing.assert_allclose(np.asarray(val_custom), np.asarray(ref_custom), atol=1e-5, rtol=1e-5)
    grad_custom = jax.grad(lambda a: jnp.sum(jax_api.sig_kernel(a, y4d, dyadic_order=0, static_kernel=custom_k)))(x4d)
    assert grad_custom.shape == x4d.shape
    assert np.all(np.isfinite(np.asarray(grad_custom)))

    # Passing PyTorch pysiglib.StaticKernel to jax_api raises helpful TypeError
    with pytest.raises(TypeError, match="PyTorch"):
        jax_api.sig_kernel(x3d, y3d, dyadic_order=0, static_kernel=pysiglib.RBFKernel(sigma=1.0))
    with pytest.raises(TypeError, match="PyTorch"):
        jax_api.branched_sig_kernel(x3d, y3d, depth=2, dyadic_order=0, static_kernel=pysiglib.RBFKernel(sigma=1.0))


@pytest.mark.skipif(not pysiglib.BUILT_WITH_JAX_FFI, reason="pysiglib built without JAX FFI")
def test_jax_vmap_branched_sig_and_coef_with_correction():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    import pysiglib.jax_api as jax_api

    d, deg = 2, 3
    trees = [(0,), ((0,), 1), (((0,), 0), 1)]
    device = "cuda" if jax.default_backend() == "gpu" else "cpu"
    pysiglib.prepare_branched_sig(d, deg, device=device)
    pysiglib.prepare_branched_sig_coef(d, trees, device=device)

    rng = np.random.default_rng(53)
    paths = jnp.asarray(rng.normal(scale=0.3, size=(4, 6, d)), dtype=jnp.float32)
    corr = jnp.asarray(rng.normal(scale=0.1, size=(d * d,)), dtype=jnp.float32)

    # branched_sig: vmap over batch with broadcast correction (forward + grad)
    vmapped = jax.vmap(lambda p: jax_api.branched_sig(p, deg, correction=corr))(paths)
    batched = jax_api.branched_sig(paths, deg, correction=corr)
    np.testing.assert_allclose(np.asarray(vmapped), np.asarray(batched), atol=1e-4, rtol=1e-4)

    g_vmap = jax.grad(lambda ps: jnp.sum(jax.vmap(lambda p: jax_api.branched_sig(p, deg, correction=corr))(ps)))(paths)
    g_batch = jax.grad(lambda ps: jnp.sum(jax_api.branched_sig(ps, deg, correction=corr)))(paths)
    np.testing.assert_allclose(np.asarray(g_vmap), np.asarray(g_batch), atol=1e-4, rtol=1e-4)

    # branched_sig_coef: vmap over batch with broadcast correction (forward + grad)
    c_vmapped = jax.vmap(lambda p: jax_api.branched_sig_coef(p, trees, correction=corr))(paths)
    c_batched = jax_api.branched_sig_coef(paths, trees, correction=corr)
    np.testing.assert_allclose(np.asarray(c_vmapped), np.asarray(c_batched), atol=1e-4, rtol=1e-4)

    cg_vmap = jax.grad(lambda ps: jnp.sum(jax.vmap(lambda p: jax_api.branched_sig_coef(p, trees, correction=corr))(ps)))(paths)
    cg_batch = jax.grad(lambda ps: jnp.sum(jax_api.branched_sig_coef(ps, trees, correction=corr)))(paths)
    np.testing.assert_allclose(np.asarray(cg_vmap), np.asarray(cg_batch), atol=1e-4, rtol=1e-4)


def test_torch_api_second_order_autograd_raises_not_implemented():
    d, deg = 2, 2
    pysiglib.prepare_log_sig(d, deg, method=2)
    pysiglib.prepare_log_sig(d, deg, method=3)
    pysiglib.prepare_branched_sig(d, deg)
    pysiglib.prepare_branched_sig(d, deg, planar=True)
    pysiglib.prepare_branched_log_sig(d, deg, method=0)
    pysiglib.prepare_branched_log_sig(d, deg, method=3, planar=True)
    trees = [(0,), ((0,), 1)]
    pysiglib.prepare_branched_sig_coef(d, trees)

    rng = np.random.default_rng(61)
    x = torch.tensor(rng.normal(scale=0.3, size=(2, 4, d)), dtype=torch.float64, requires_grad=True)
    y = torch.tensor(rng.normal(scale=0.3, size=(2, 4, d)), dtype=torch.float64, requires_grad=True)
    disp = torch.tensor(rng.normal(scale=0.3, size=(2, d)), dtype=torch.float64, requires_grad=True)
    s = pysiglib.sig(x.detach(), deg).requires_grad_(True)
    ls = pysiglib.log_sig(x.detach(), deg, method=2).requires_grad_(True)
    bs = pysiglib.branched_sig(x.detach(), deg).requires_grad_(True)
    bls = pysiglib.branched_log_sig(x.detach(), deg, planar=True, method=3).requires_grad_(True)

    cases = [
        (lambda: torch_api.sig(x, deg).sum(), x),
        (lambda: torch_api.sig_combine(s, s, d, deg).sum(), s),
        (lambda: torch_api.sig_coef(x, [(0,), (0, 1)]).sum(), x),
        (lambda: torch_api.transform_path(x, time_aug=True).sum(), x),
        (lambda: torch_api.sig_join(s, disp, d, deg).sum(), s),
        (lambda: torch_api.sig_to_log_sig(s, d, deg, method=2).sum(), s),
        (lambda: torch_api.log_sig(x, deg, method=3).sum(), x),
        (lambda: torch_api.log_sig_combine(ls, ls, d, deg).sum(), ls),
        (lambda: torch_api.logsig_to_sig(ls, d, deg, method=2).sum(), ls),
        (lambda: torch_api.log_sig_join(ls, disp, d, deg).sum(), ls),
        (lambda: torch_api.branched_sig(x, deg).sum(), x),
        (lambda: torch_api.branched_sig_combine(bs, bs, d, deg).sum(), bs),
        (lambda: torch_api.branched_sig_coef(x, trees).sum(), x),
        (lambda: torch_api.branched_sig_to_log_sig(bs, d, deg, method=0).sum(), bs),
        (lambda: torch_api.branched_log_sig(x, deg, planar=True, method=3).sum(), x),
        (lambda: torch_api.branched_log_sig_join(bls, disp, d, deg).sum(), bls),
        (lambda: torch_api.sig_kernel(x, y, dyadic_order=0).sum(), x),
        (lambda: torch_api.sig_kernel_gram(x, y, dyadic_order=0).sum(), x),
        (lambda: torch_api.branched_sig_kernel(x, y, depth=2, dyadic_order=0).sum(), x),
        (lambda: torch_api.branched_sig_kernel_gram(x, y, depth=2, dyadic_order=0).sum(), x),
    ]
    for fn, inp in cases:
        out = fn()
        with pytest.raises(NotImplementedError):
            torch.autograd.grad(out, inp, create_graph=True)


def test_native_errors_raise_runtime_error():
    pysiglib.clear_cache()
    with pytest.raises(RuntimeError):
        pysiglib.branched_sig(np.zeros((3, 2), dtype=np.float64), 3)


@pytest.mark.parametrize("device", DEVICES)
def test_contiguous_views_are_zero_copy_and_no_warning(device):
    rng = np.random.default_rng(71)
    base_t = torch.tensor(rng.normal(size=(6, 5, 3)), dtype=torch.float64, device=device)

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # Contiguous Torch views pass zero-copy
        for view in (base_t[2:5], base_t[3], base_t.view(2, 3, 5, 3), base_t.detach()):
            out = ensure_contiguous_storage(view)
            assert out is view
            assert out.data_ptr() == view.data_ptr()

        # Non-contiguous Torch views still copy cleanly without warning
        for nc in (base_t[:, 1:, :], base_t.transpose(-1, -2), base_t[:1].expand(3, 5, 3)):
            out = ensure_contiguous_storage(nc)
            assert out is not nc
            assert out.is_contiguous()
            torch.testing.assert_close(out, nc)

        # End-to-end check on offset view vs owned clone (CPU & CUDA)
        view_x = base_t[2:5]
        view_y = base_t[1:4]
        assert view_x.storage_offset() > 0
        assert _pysiglib.check_kernel_paths(view_x, view_y)[0] is view_x

        sig_view = pysiglib.sig(view_x, 3)
        sig_copy = pysiglib.sig(view_x.clone(), 3)
        check_close(sig_view, sig_copy)

        d_sig = torch.ones_like(sig_view)
        bp_view = pysiglib.sig_backprop(view_x, sig_view, d_sig, 3)
        bp_copy = pysiglib.sig_backprop(view_x.clone(), sig_copy.clone(), d_sig.clone(), 3)
        check_close(bp_view, bp_copy)

        comb_view = pysiglib.sig_combine(sig_view[1:], sig_view[:-1], 3, 3)
        comb_copy = pysiglib.sig_combine(sig_copy[1:].clone(), sig_copy[:-1].clone(), 3, 3)
        check_close(comb_view, comb_copy)

        k_view = pysiglib.sig_kernel(view_x, view_y, dyadic_order=0)
        k_copy = pysiglib.sig_kernel(view_x.clone(), view_y.clone(), dyadic_order=0)
        check_close(k_view, k_copy)

        ld_view, rd_view = pysiglib.sig_kernel_backprop(
            torch.ones_like(k_view), view_x, view_y, dyadic_order=0, left_deriv=True, right_deriv=True,
        )
        ld_copy, rd_copy = pysiglib.sig_kernel_backprop(
            torch.ones_like(k_copy), view_x.clone(), view_y.clone(), dyadic_order=0, left_deriv=True, right_deriv=True,
        )
        check_close(ld_view, ld_copy)
        check_close(rd_view, rd_copy)

        # Non-contiguous input end-to-end emits no warning
        nc_x = base_t[:, 1:, :]
        check_close(pysiglib.sig(nc_x, 2), pysiglib.sig(nc_x.contiguous(), 2))


def test_numpy_views_unaligned_and_readonly_no_warning():
    rng = np.random.default_rng(73)
    base = rng.normal(size=(6, 5, 3))

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # Contiguous NumPy views pass zero-copy
        for view in (base[2:5], base[3], base.reshape(2, 3, 5, 3)):
            out = ensure_contiguous_storage(view)
            assert out is view

        # Non-contiguous views copy without warning
        for nc in (base[:, 1:, :], base.transpose(0, 2, 1), base[:, ::-1, :], np.broadcast_to(base[:1], (3, 5, 3))):
            out = ensure_contiguous_storage(nc)
            assert out is not nc
            assert out.flags["C_CONTIGUOUS"] and out.flags["ALIGNED"] and out.flags["WRITEABLE"]
            np.testing.assert_array_equal(out, nc)

        # Unaligned C-contiguous view is copied into an aligned buffer
        raw = bytearray(1 + 2 * 4 * 2 * 8)
        unaligned = np.frombuffer(raw, dtype=np.float64, count=2 * 4 * 2, offset=1).reshape(2, 4, 2)
        unaligned[:] = rng.normal(size=(2, 4, 2))
        assert unaligned.flags["C_CONTIGUOUS"] and not unaligned.flags["ALIGNED"]
        aligned = ensure_contiguous_storage(unaligned)
        assert aligned is not unaligned
        assert aligned.flags["C_CONTIGUOUS"] and aligned.flags["ALIGNED"]
        check_close(pysiglib.sig(unaligned, 2), pysiglib.sig(aligned, 2))

        # Read-only NumPy array works without PyTorch non-writable warnings
        ro = base[2:5].copy()
        ro.setflags(write=False)
        out_ro = ensure_contiguous_storage(ro)
        assert out_ro is not ro
        assert out_ro.flags["WRITEABLE"]
        check_close(pysiglib.sig(ro, 2), pysiglib.sig(base[2:5].copy(), 2))
        check_close(pysiglib.sig_kernel(ro, ro, dyadic_order=0), pysiglib.sig_kernel(base[2:5].copy(), base[2:5].copy(), dyadic_order=0))
        check_close(pysiglib.sig_score(ro, ro[0], dyadic_order=0), pysiglib.sig_score(base[2:5].copy(), base[2].copy(), dyadic_order=0))

        # Offset NumPy view matches owned copy end-to-end
        view_x = base[2:5]
        view_y = base[1:4]
        assert _pysiglib.check_kernel_paths(view_x, view_y)[0] is view_x
        check_close(pysiglib.sig(view_x, 3), pysiglib.sig(view_x.copy(), 3))
        check_close(pysiglib.sig_kernel(view_x, view_y, dyadic_order=0), pysiglib.sig_kernel(view_x.copy(), view_y.copy(), dyadic_order=0))
        check_close(pysiglib.sig_score(view_x, view_y[0], dyadic_order=0), pysiglib.sig_score(view_x.copy(), view_y[0].copy(), dyadic_order=0))


class _NonContiguousLinearKernel(pysiglib.StaticKernel):
    """Custom StaticKernel that intentionally returns a non-contiguous gram tensor."""

    def __init__(self):
        self._inner = pysiglib.LinearKernel()

    def __call__(self, ctx, x, y):
        g = self._inner(ctx, x, y)
        # Transpose twice via a padded view so storage is strided / non-contiguous
        nc = g.transpose(1, 2).contiguous().transpose(1, 2)
        assert not nc.is_contiguous()
        return nc

    def grad_x(self, ctx, derivs):
        return self._inner.grad_x(ctx, derivs)

    def grad_y(self, ctx, derivs):
        return self._inner.grad_y(ctx, derivs)


class _BadStaticKernel(pysiglib.StaticKernel):
    def __init__(self, transform):
        self._inner = pysiglib.LinearKernel()
        self._transform = transform

    def __call__(self, ctx, x, y):
        return self._transform(self._inner(ctx, x, y))

    def grad_x(self, ctx, derivs):
        return self._inner.grad_x(ctx, derivs)

    def grad_y(self, ctx, derivs):
        return self._inner.grad_y(ctx, derivs)


@pytest.mark.parametrize("device", DEVICES)
def test_custom_static_kernel_non_contiguous_and_invalid_gram(device):
    rng = np.random.default_rng(79)
    x = torch.tensor(rng.normal(scale=0.3, size=(3, 5, 2)), dtype=torch.float64, device=device)
    y = torch.tensor(rng.normal(scale=0.3, size=(3, 6, 2)), dtype=torch.float64, device=device)

    nc_sk = _NonContiguousLinearKernel()
    ref_sk = pysiglib.LinearKernel()

    k_nc = pysiglib.sig_kernel(x, y, dyadic_order=0, static_kernel=nc_sk)
    k_ref = pysiglib.sig_kernel(x, y, dyadic_order=0, static_kernel=ref_sk)
    check_close(k_nc, k_ref)

    d = torch.ones_like(k_ref)
    ld_nc, rd_nc = pysiglib.sig_kernel_backprop(d, x, y, dyadic_order=0, static_kernel=nc_sk, left_deriv=True, right_deriv=True)
    ld_ref, rd_ref = pysiglib.sig_kernel_backprop(d, x, y, dyadic_order=0, static_kernel=ref_sk, left_deriv=True, right_deriv=True)
    check_close(ld_nc, ld_ref)
    check_close(rd_nc, rd_ref)

    bk_nc = pysiglib.branched_sig_kernel(x, y, depth=2, dyadic_order=0, static_kernel=nc_sk)
    bk_ref = pysiglib.branched_sig_kernel(x, y, depth=2, dyadic_order=0, static_kernel=ref_sk)
    check_close(bk_nc, bk_ref)

    bld_nc, brd_nc = pysiglib.branched_sig_kernel_backprop(d, x, y, depth=2, dyadic_order=0, static_kernel=nc_sk, left_deriv=True, right_deriv=True)
    bld_ref, brd_ref = pysiglib.branched_sig_kernel_backprop(d, x, y, depth=2, dyadic_order=0, static_kernel=ref_sk, left_deriv=True, right_deriv=True)
    check_close(bld_nc, bld_ref)
    check_close(brd_nc, brd_ref)

    # Invalid gram outputs raise cleanly instead of passing corrupt pointers
    with pytest.raises(TypeError):
        pysiglib.sig_kernel(x, y, dyadic_order=0, static_kernel=_BadStaticKernel(lambda g: g.cpu().numpy()))
    with pytest.raises(ValueError):
        pysiglib.sig_kernel(x, y, dyadic_order=0, static_kernel=_BadStaticKernel(lambda g: g.to(torch.float32)))
    with pytest.raises(ValueError):
        pysiglib.sig_kernel(x, y, dyadic_order=0, static_kernel=_BadStaticKernel(lambda g: g[:, :-1, :]))
    if device == "cuda":
        with pytest.raises(ValueError):
            pysiglib.sig_kernel(x, y, dyadic_order=0, static_kernel=_BadStaticKernel(lambda g: g.cpu()))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batched", [False, True])
def test_sig_combine_backprop_strips_scalar_before_copy(monkeypatch, device, batched):
    sig_len = pysiglib.sig_length(2, 2, scalar_term=False)
    if batched:
        sig2 = torch.randn(sig_len + 1, 4, dtype=torch.float64, device=device).T
    else:
        sig2 = torch.randn(sig_len + 1, dtype=torch.float64, device=device)
    stripped = sig2[..., 1:]
    sig1 = torch.ones(stripped.shape, dtype=sig2.dtype, device=device)
    deriv = torch.randn_like(sig1)
    expected = pysiglib.sig_combine_backprop(deriv, sig1, stripped.contiguous(), 2, 2)

    calls = []
    contiguous = torch.Tensor.contiguous

    def record_contiguous(self, *args, **kwargs):
        calls.append(self)
        return contiguous(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "contiguous", record_contiguous)
    actual = pysiglib.sig_combine_backprop(deriv, sig1, sig2, 2, 2)
    if batched:
        assert len(calls) == 1
        assert calls[0].data_ptr() == stripped.data_ptr()
    else:
        assert not calls
    torch.testing.assert_close(actual, expected)


def test_extract_coef_validation_and_noncontiguous_inputs():
    rng = np.random.default_rng(83)
    with pytest.raises(TypeError):
        pysiglib.extract_sig_coef([[1.0, 2.0]], [(0,)], dimension=2)
    with pytest.raises(TypeError):
        pysiglib.extract_branched_sig_coef([[1.0, 2.0]], [(0,)], dimension=2)

    path = rng.normal(size=(3, 5, 2))
    s_batch = pysiglib.sig(path, 2)
    s_nc = np.asfortranarray(s_batch)
    assert not s_nc.flags["C_CONTIGUOUS"]
    check_close(
        pysiglib.extract_sig_coef(s_nc, [(0,), (0, 1)], dimension=2),
        pysiglib.extract_sig_coef(s_batch, [(0,), (0, 1)], dimension=2),
    )

    pysiglib.prepare_branched_sig(2, 2)
    bs_batch = pysiglib.branched_sig(path, 2)
    bs_nc = np.asfortranarray(bs_batch)
    assert not bs_nc.flags["C_CONTIGUOUS"]
    check_close(
        pysiglib.extract_branched_sig_coef(bs_nc, [(0,), ((0,), 1)], dimension=2),
        pysiglib.extract_branched_sig_coef(bs_batch, [(0,), ((0,), 1)], dimension=2),
    )


@skip_no_cuda
def test_cuda_non_default_streams_and_cross_stream_reuse():
    from pysiglib.load_siglib import CUSIG

    rng = np.random.default_rng(89)
    d, deg = 2, 3
    pysiglib.prepare_log_sig(d, deg, method=2, device="cuda")
    pysiglib.prepare_log_sig(d, deg, method=3, device="cuda")
    pysiglib.prepare_branched_sig(d, deg, device="cuda")

    x1 = torch.tensor(rng.normal(scale=0.3, size=(4, 6, d)), dtype=torch.float64, device="cuda")
    x2 = torch.tensor(rng.normal(scale=0.3, size=(4, 6, d)), dtype=torch.float64, device="cuda")
    y1 = torch.tensor(rng.normal(scale=0.3, size=(4, 5, d)), dtype=torch.float64, device="cuda")
    y2 = torch.tensor(rng.normal(scale=0.3, size=(4, 5, d)), dtype=torch.float64, device="cuda")

    # Reference outputs on the default stream
    s1_ref = pysiglib.sig(x1, deg)
    s2_ref = pysiglib.sig(x2, deg)
    d_sig = torch.ones_like(s1_ref)
    bp1_ref = pysiglib.sig_backprop(x1, s1_ref, d_sig, deg)
    bp2_ref = pysiglib.sig_backprop(x2, s2_ref, d_sig, deg)
    comb1_ref = pysiglib.sig_combine(s1_ref, s2_ref, d, deg)
    ls1_ref = pysiglib.log_sig(x1, deg, method=3)
    ls2_ref = pysiglib.log_sig(x2, deg, method=3)
    bs1_ref = pysiglib.branched_sig(x1, deg)
    bs2_ref = pysiglib.branched_sig(x2, deg)
    k1_ref = pysiglib.sig_kernel(x1, y1, dyadic_order=1)
    k2_ref = pysiglib.sig_kernel(x2, y2, dyadic_order=1)
    k1_poly_ref = pysiglib.sig_kernel(x1, y1, method="polynomial", order=3)
    bk1_ref = pysiglib.branched_sig_kernel(x1, y1, depth=2, dyadic_order=0)
    bpk1_ref = pysiglib.branched_sig_kernel(x1, y1, method="polynomial")
    bpk2_ref = pysiglib.branched_sig_kernel(x2, y2, method="polynomial")
    torch.cuda.synchronize()

    stream1 = torch.cuda.Stream()
    stream2 = torch.cuda.Stream()

    # Alternate launches across two non-blocking streams without host syncs
    for _ in range(3):
        with torch.cuda.stream(stream1):
            s1 = pysiglib.sig(x1, deg)
            bp1 = pysiglib.sig_backprop(x1, s1, d_sig, deg)
            comb1 = pysiglib.sig_combine(s1, s2_ref, d, deg)
            ls1 = pysiglib.log_sig(x1, deg, method=3)
            bs1 = pysiglib.branched_sig(x1, deg)
            k1 = pysiglib.sig_kernel(x1, y1, dyadic_order=1)
            k1_poly = pysiglib.sig_kernel(x1, y1, method="polynomial", order=3)
            bk1 = pysiglib.branched_sig_kernel(x1, y1, depth=2, dyadic_order=0)
            bpk1 = pysiglib.branched_sig_kernel(x1, y1, method="polynomial")
        with torch.cuda.stream(stream2):
            s2 = pysiglib.sig(x2, deg)
            bp2 = pysiglib.sig_backprop(x2, s2, d_sig, deg)
            ls2 = pysiglib.log_sig(x2, deg, method=3)
            bs2 = pysiglib.branched_sig(x2, deg)
            k2 = pysiglib.sig_kernel(x2, y2, dyadic_order=1)
            bpk2 = pysiglib.branched_sig_kernel(x2, y2, method="polynomial")

    stream1.synchronize()
    stream2.synchronize()

    assert CUSIG.cusig_get_stream() is None
    check_close(s1, s1_ref)
    check_close(s2, s2_ref)
    check_close(bp1, bp1_ref)
    check_close(bp2, bp2_ref)
    check_close(comb1, comb1_ref)
    check_close(ls1, ls1_ref)
    check_close(ls2, ls2_ref)
    check_close(bs1, bs1_ref)
    check_close(bs2, bs2_ref)
    check_close(k1, k1_ref)
    check_close(k2, k2_ref)
    check_close(k1_poly, k1_poly_ref)
    check_close(bk1, bk1_ref)
    check_close(bpk1, bpk1_ref)
    check_close(bpk2, bpk2_ref)


@skip_no_cuda
def test_cuda_graph_capture_and_replay():
    rng = np.random.default_rng(97)
    d, deg = 2, 3
    x_static = torch.tensor(rng.normal(scale=0.3, size=(4, 6, d)), dtype=torch.float64, device="cuda")
    y_static = torch.tensor(rng.normal(scale=0.3, size=(4, 5, d)), dtype=torch.float64, device="cuda")

    # Warmup on a side stream before CUDA graph capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = pysiglib.sig(x_static, deg)
        _ = pysiglib.sig(x_static, deg, time_aug=True)
        _ = pysiglib.sig_kernel(x_static, y_static, dyadic_order=0)
        _ = pysiglib.sig_kernel(x_static, y_static, method="polynomial", order=3)
        _ = pysiglib.branched_sig_kernel(x_static, y_static, method="polynomial")
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        sig_out = pysiglib.sig(x_static, deg)
        sig_ta_out = pysiglib.sig(x_static, deg, time_aug=True)
        k_out = pysiglib.sig_kernel(x_static, y_static, dyadic_order=0)
        k_poly_out = pysiglib.sig_kernel(x_static, y_static, method="polynomial", order=3)
        bpk_out = pysiglib.branched_sig_kernel(x_static, y_static, method="polynomial")

    # Update static inputs and replay graph
    x_new = torch.tensor(rng.normal(scale=0.3, size=(4, 6, d)), dtype=torch.float64, device="cuda")
    y_new = torch.tensor(rng.normal(scale=0.3, size=(4, 5, d)), dtype=torch.float64, device="cuda")
    x_static.copy_(x_new)
    y_static.copy_(y_new)
    g.replay()
    torch.cuda.synchronize()

    check_close(sig_out, pysiglib.sig(x_new, deg))
    check_close(sig_ta_out, pysiglib.sig(x_new, deg, time_aug=True))
    check_close(k_out, pysiglib.sig_kernel(x_new, y_new, dyadic_order=0))
    check_close(k_poly_out, pysiglib.sig_kernel(x_new, y_new, method="polynomial", order=3))
    check_close(bpk_out, pysiglib.branched_sig_kernel(x_new, y_new, method="polynomial"))


@skip_no_cuda
def test_cuda_warning_checks_skipped_by_default_and_opt_in(monkeypatch):
    monkeypatch.delenv("PYSIGLIB_CUDA_CHECK_FINITE", raising=False)

    # Path with huge increments overflows float32 degree-4 signature
    huge_cpu = torch.tensor([[[0.0, 0.0], [1e15, -1e15], [2e15, 2e15]]], dtype=torch.float32)
    huge_gpu = huge_cpu.cuda()

    # CPU still emits RuntimeWarning by default
    with pytest.warns(RuntimeWarning, match="NaN or Inf"):
        s_cpu = pysiglib.sig(huge_cpu, 4)
    assert not torch.isfinite(s_cpu).all()

    # CUDA skips the host-syncing warning check by default
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s_gpu = pysiglib.sig(huge_gpu, 4)
    assert not torch.isfinite(s_gpu).all()

    # PolynomialKernel negative base warning: CPU warns, CUDA skips by default
    x_neg_cpu = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]], dtype=torch.float32)
    x_neg_gpu = x_neg_cpu.cuda()
    with pytest.warns(RuntimeWarning, match="negative base"):
        pysiglib.sig_kernel(x_neg_cpu, x_neg_cpu, dyadic_order=0, static_kernel=pysiglib.PolynomialKernel(degree=2.5, gamma=-5.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pysiglib.sig_kernel(x_neg_gpu, x_neg_gpu, dyadic_order=0, static_kernel=pysiglib.PolynomialKernel(degree=2.5, gamma=-5.0))

    # Opt-in via PYSIGLIB_CUDA_CHECK_FINITE=1 re-enables CUDA warning checks
    monkeypatch.setenv("PYSIGLIB_CUDA_CHECK_FINITE", "1")
    with pytest.warns(RuntimeWarning, match="NaN or Inf"):
        pysiglib.sig(huge_gpu, 4)
    with pytest.warns(RuntimeWarning, match="negative base"):
        pysiglib.sig_kernel(x_neg_gpu, x_neg_gpu, dyadic_order=0, static_kernel=pysiglib.PolynomialKernel(degree=2.5, gamma=-5.0))

    # Even with PYSIGLIB_CUDA_CHECK_FINITE=1, CUDA graph capture must not sync
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        with pytest.warns(RuntimeWarning, match="NaN or Inf"):
            _ = pysiglib.sig(huge_gpu, 4)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        assert not should_check_cuda_warnings(huge_gpu)
        _ = pysiglib.sig(huge_gpu, 4)
