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
from conftest import DEVICES, assert_device, check_close, skip_no_cuda


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("deg", range(1, 6))
def test_log_sig_combine_random(device, dtype, deg):
    dim = 5
    rng = np.random.default_rng(100 + deg)
    X1 = torch.tensor(rng.uniform(size=(100, dim)), dtype=dtype)
    X2 = torch.tensor(rng.uniform(size=(100, dim)), dtype=dtype)
    X = torch.cat((X1, X2), dim=0)
    X2 = torch.cat((X1[[-1], :], X2), dim=0)

    pysiglib.prepare_log_sig(dim, deg, 2)
    pysiglib.prepare_log_sig(dim, deg, 3)
    ls1 = pysiglib.log_sig(X1, deg, method=2).to(device)
    ls2 = pysiglib.log_sig(X2, deg, method=2).to(device)
    ls_expected = pysiglib.log_sig(X, deg, method=2)

    ls_combined = pysiglib.log_sig_combine(ls1, ls2, dim, deg)
    assert_device(ls_combined, device)
    check_close(ls_expected, ls_combined)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("deg", range(1, 6))
def test_log_sig_combine_random_batch(device, deg):
    dim = 5
    rng = np.random.default_rng(200 + deg)
    X1 = torch.tensor(rng.uniform(size=(32, 100, dim)), dtype=torch.float64)
    X2 = torch.tensor(rng.uniform(size=(32, 100, dim)), dtype=torch.float64)
    X = torch.cat((X1, X2), dim=1)
    X2 = torch.cat((X1[:, [-1], :], X2), dim=1)

    pysiglib.prepare_log_sig(dim, deg, 2)
    pysiglib.prepare_log_sig(dim, deg, 3)
    ls1 = pysiglib.log_sig(X1, deg, method=2).to(device)
    ls2 = pysiglib.log_sig(X2, deg, method=2).to(device)
    ls_expected = pysiglib.log_sig(X, deg, method=2)

    ls_combined = pysiglib.log_sig_combine(ls1, ls2, dim, deg)
    assert_device(ls_combined, device)
    check_close(ls_expected, ls_combined)


def test_log_sig_combine_non_contiguous():
    dim, degree, batch = 3, 3, 16
    pysiglib.prepare_log_sig(dim, degree, method=3)
    ls_length = pysiglib.log_sig_length(dim, degree)

    rng = np.random.default_rng(300)
    rand_data = torch.tensor(rng.uniform(size=(batch,)), dtype=torch.float64)[:, None]
    X_non_cont = rand_data.expand(-1, ls_length)
    X = X_non_cont.clone()

    res1 = pysiglib.log_sig_combine(X, X, dim, degree)
    res2 = pysiglib.log_sig_combine(X_non_cont, X_non_cont, dim, degree)
    check_close(res1, res2)

    rand_np = rng.normal(size=batch)[:, None]
    X_non_cont = np.broadcast_to(rand_np, (batch, ls_length))
    X = np.array(X_non_cont)

    res1 = pysiglib.log_sig_combine(X, X, dim, degree)
    res2 = pysiglib.log_sig_combine(X_non_cont, X_non_cont, dim, degree)
    check_close(res1, res2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("deg", range(1, 6))
def test_log_sig_combine_identity(device, deg):
    dim = 5
    rng = np.random.default_rng(400 + deg)
    X = torch.tensor(rng.uniform(size=(50, dim)), dtype=torch.float64)
    pysiglib.prepare_log_sig(dim, deg, 2)
    pysiglib.prepare_log_sig(dim, deg, 3)
    ls = pysiglib.log_sig(X, deg, method=2).to(device)

    ls_length = pysiglib.log_sig_length(dim, deg)
    zero = torch.zeros(ls_length, dtype=torch.float64, device=device)

    ls_combined = pysiglib.log_sig_combine(ls, zero, dim, deg)
    assert_device(ls_combined, device)
    check_close(ls, ls_combined)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("deg", range(2, 6))
def test_log_sig_combine_associative(device, deg):
    dim = 3
    rng = np.random.default_rng(500 + deg)
    X1 = torch.tensor(rng.uniform(size=(30, dim)), dtype=torch.float64)
    X2 = torch.tensor(rng.uniform(size=(30, dim)), dtype=torch.float64)
    X3 = torch.tensor(rng.uniform(size=(30, dim)), dtype=torch.float64)

    X2 = torch.cat((X1[[-1], :], X2), dim=0)
    X3 = torch.cat((torch.cat((X1, X2[1:]), dim=0)[[-1], :], X3), dim=0)

    pysiglib.prepare_log_sig(dim, deg, 2)
    pysiglib.prepare_log_sig(dim, deg, 3)
    ls1 = pysiglib.log_sig(X1, deg, method=2).to(device)
    ls2 = pysiglib.log_sig(X2, deg, method=2).to(device)
    ls3 = pysiglib.log_sig(X3, deg, method=2).to(device)

    # (L1 * L2) * L3
    ls12 = pysiglib.log_sig_combine(ls1, ls2, dim, deg)
    ls_left = pysiglib.log_sig_combine(ls12, ls3, dim, deg)

    # L1 * (L2 * L3)
    ls23 = pysiglib.log_sig_combine(ls2, ls3, dim, deg)
    ls_right = pysiglib.log_sig_combine(ls1, ls23, dim, deg)

    check_close(ls_left, ls_right)


@skip_no_cuda
@pytest.mark.parametrize("deg", range(1, 6))
def test_log_sig_combine_cuda_matches_cpu(deg):
    """Verify CUDA output matches CPU output."""
    dim = 5
    rng = np.random.default_rng(600 + deg)
    X1 = torch.tensor(rng.uniform(size=(32, 100, dim)), dtype=torch.float64)
    X2 = torch.tensor(rng.uniform(size=(32, 100, dim)), dtype=torch.float64)
    X2 = torch.cat((X1[:, [-1], :], X2), dim=1)

    pysiglib.prepare_log_sig(dim, deg, 2)
    pysiglib.prepare_log_sig(dim, deg, 3)
    ls1 = pysiglib.log_sig(X1, deg, method=2)
    ls2 = pysiglib.log_sig(X2, deg, method=2)

    cpu_result = pysiglib.log_sig_combine(ls1, ls2, dim, deg)
    cuda_result = pysiglib.log_sig_combine(ls1.cuda(), ls2.cuda(), dim, deg)

    check_close(cpu_result, cuda_result)
