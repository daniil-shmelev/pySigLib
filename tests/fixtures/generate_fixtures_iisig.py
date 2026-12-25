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

"""Generate iisignature-based fixtures (and float64 backprop references).

Requires: iisignature, torch, pysiglib, numpy<2

Setup:

    pip install iisignature torch "numpy<2"
    pip install -e .

Run:  python tests/fixtures/generate_fixtures_iisig.py
"""

import itertools
import os
import numpy as np
import torch
import iisignature
import pysiglib


def _level_slices(dim, deg):
    offsets = [0, 1]
    p = 1
    for _ in range(1, deg + 1):
        p *= dim
        offsets.append(offsets[-1] + p)
    return [(offsets[k], offsets[k + 1]) for k in range(deg + 1)]


def _tensor_mul_f64(a, b, dim, deg):
    sl = _level_slices(dim, deg)
    batch = a.shape[0]
    parts = [a[:, 0:1] * b[:, 0:1]]
    for k in range(1, deg + 1):
        acc = torch.zeros((batch, dim ** k), dtype=torch.float64)
        for i in range(0, k + 1):
            j = k - i
            ai = a[:, sl[i][0]:sl[i][1]]
            bj = b[:, sl[j][0]:sl[j][1]]
            acc = acc + (ai.unsqueeze(2) * bj.unsqueeze(1)).reshape(batch, dim ** k)
        parts.append(acc)
    return torch.cat(parts, dim=1)


def _pure_sig_f64(x, deg):
    batch, length, dim = x.shape
    dx = x[:, 1:, :] - x[:, :-1, :]

    def seg_exp(delta):
        parts = [torch.ones((batch, 1), dtype=torch.float64)]
        cur = delta
        fact = 1.0
        for k in range(1, deg + 1):
            fact *= k
            if k > 1:
                cur = (cur.unsqueeze(2) * delta.unsqueeze(1)).reshape(batch, dim ** k)
            parts.append(cur / fact)
        return torch.cat(parts, dim=1)

    sig = seg_exp(dx[:, 0, :])
    for t in range(1, length - 1):
        sig = _tensor_mul_f64(sig, seg_exp(dx[:, t, :]), dim, deg)
    return sig


def _pure_tensor_log_f64(sig, dim, deg):
    u = torch.cat([torch.zeros_like(sig[:, :1]), sig[:, 1:]], dim=1)
    acc = torch.zeros_like(u)
    uk = u
    for k in range(1, deg + 1):
        if k > 1:
            uk = _tensor_mul_f64(uk, u, dim, deg)
        sign = 1.0 if (k % 2 == 1) else -1.0
        acc = acc + (sign / k) * uk
    return acc[:, 1:]


def _lyndon_basis_projection_f64(dim, deg):
    lw = [
        w
        for k in range(1, deg + 1)
        for w in itertools.product(range(dim), repeat=k)
        if all(w < w[i:] for i in range(1, k))
    ]
    lset = set(lw)
    wmap = {}
    pos = 0
    for k in range(1, deg + 1):
        for w in itertools.product(range(dim), repeat=k):
            wmap[w] = pos
            pos += 1

    def expand_bracket(w):
        if len(w) == 1:
            return {w: 1.0}
        for i in range(1, len(w)):
            if w[i:] in lset:
                u, v = w[:i], w[i:]
                break
        eu, ev = expand_bracket(u), expand_bracket(v)
        out = {}
        for wu, cu in eu.items():
            for wv, cv in ev.items():
                out[wu + wv] = out.get(wu + wv, 0.0) + cu * cv
                out[wv + wu] = out.get(wv + wu, 0.0) - cu * cv
        return out

    mat = np.zeros((pos, len(lw)), dtype=np.float64)
    for j, w in enumerate(lw):
        for word, coeff in expand_bracket(w).items():
            mat[wmap[word], j] = coeff
    lrows = [wmap[w] for w in lw]
    return lrows, torch.tensor(np.linalg.inv(mat[lrows, :]), dtype=torch.float64)

FIXTURE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(FIXTURE_DIR, "reference_data.npz")

np.random.seed(12345)

DIM = 3
DEGS = range(1, 6)

data = {}

# =========================================================================
# Shared input paths - also used by signatory script (must run first)
# =========================================================================

path = np.random.uniform(size=(10, 10, DIM))
path_dim2 = np.random.uniform(size=(10, 10, 2))

data["path"] = path
data["path_dim2"] = path_dim2

# Pre-compute transformed paths
path_ta = np.array(pysiglib.transform_path(path, time_aug=True))
path_ll = np.array(pysiglib.transform_path(path_dim2, lead_lag=True))
path_ta_ll = np.array(pysiglib.transform_path(path_dim2, time_aug=True, lead_lag=True))
path_batch_ll = np.array(pysiglib.transform_path(path, lead_lag=True))

dim_ta = path_ta.shape[-1]
dim_batch_ll = path_batch_ll.shape[-1]

# =========================================================================
# Signature forward
# =========================================================================

for d in DEGS:
    data[f"sig__d{d}"] = iisignature.sig(path, d)
    data[f"sig_ta__d{d}"] = iisignature.sig(path_ta, d)
    data[f"sig_ll__d{d}"] = iisignature.sig(path_ll, d)
    data[f"sig_ta_ll__d{d}"] = iisignature.sig(path_ta_ll, d)

# =========================================================================
# Signature backprop (computed in float64 via pure PyTorch autograd because
# iisignature.sigbackprop returns float32)
# =========================================================================

for d in DEGS:
    sl = pysiglib.sig_length(DIM, d, scalar_term=True)
    derivs = np.random.uniform(size=(path.shape[0], sl))
    data[f"sig_bp_derivs__d{d}"] = derivs
    x_t = torch.tensor(path, dtype=torch.float64, requires_grad=True)
    d_t = torch.tensor(derivs, dtype=torch.float64)
    s_t = _pure_sig_f64(x_t, d)
    (grad_x,) = torch.autograd.grad((s_t[:, 1:] * d_t[:, 1:]).sum(), x_t)
    data[f"sig_bp_expected__d{d}"] = grad_x.numpy()

# =========================================================================
# Log-signature forward expanded
# =========================================================================

for d in DEGS:
    s = iisignature.prepare(DIM, d, "x")
    data[f"logsig_exp__d{d}"] = iisignature.logsig(path, s, "x")

    s_ta = iisignature.prepare(dim_ta, d, "x")
    data[f"logsig_exp_ta__d{d}"] = iisignature.logsig(path_ta, s_ta, "x")

    s_ll = iisignature.prepare(dim_batch_ll, d, "x")
    if d <= 4:
        data[f"logsig_exp_ll__d{d}"] = iisignature.logsig(path_batch_ll[:2], s_ll, "x")

# =========================================================================
# Log-signature forward Lyndon basis
# =========================================================================

for d in DEGS:
    s = iisignature.prepare(DIM, d, "s")
    data[f"logsig_basis__d{d}"] = iisignature.logsig(path, s, "s")

# =========================================================================
# Log-signature backprop expanded (float64 via pure PyTorch autograd)
# =========================================================================

for d in DEGS:
    s = iisignature.prepare(DIM, d, "x")
    ls = iisignature.logsig(path, s, "x")
    derivs = np.random.uniform(size=ls.shape)
    data[f"logsig_bp_exp_derivs__d{d}"] = derivs
    x_t = torch.tensor(path, dtype=torch.float64, requires_grad=True)
    ls_t = _pure_tensor_log_f64(_pure_sig_f64(x_t, d), DIM, d)
    (grad_x,) = torch.autograd.grad((ls_t * torch.tensor(derivs, dtype=torch.float64)).sum(), x_t)
    data[f"logsig_bp_exp_expected__d{d}"] = grad_x.numpy()

# Log-signature backprop expanded time_aug
for d in DEGS:
    s_ta = iisignature.prepare(dim_ta, d, "x")
    ls_ta = iisignature.logsig(path_ta, s_ta, "x")
    derivs_ta = np.random.uniform(size=ls_ta.shape)
    data[f"logsig_bp_exp_ta_derivs__d{d}"] = derivs_ta
    x_ta_t = torch.tensor(path_ta, dtype=torch.float64, requires_grad=True)
    ls_ta_t = _pure_tensor_log_f64(_pure_sig_f64(x_ta_t, d), dim_ta, d)
    (grad_ta,) = torch.autograd.grad((ls_ta_t * torch.tensor(derivs_ta, dtype=torch.float64)).sum(), x_ta_t)
    data[f"logsig_bp_exp_ta_expected__d{d}"] = grad_ta[:, :, :-1].numpy()

# =========================================================================
# Log-signature backprop Lyndon basis (float64 via pure PyTorch autograd)
# =========================================================================

for d in DEGS:
    s = iisignature.prepare(DIM, d, "s")
    ls = iisignature.logsig(path, s, "s")
    derivs = np.random.uniform(size=ls.shape)
    data[f"logsig_bp_basis_derivs__d{d}"] = derivs
    lrows, b_inv = _lyndon_basis_projection_f64(DIM, d)
    x_t = torch.tensor(path, dtype=torch.float64, requires_grad=True)
    ls_basis_t = _pure_tensor_log_f64(_pure_sig_f64(x_t, d), DIM, d)[:, lrows] @ b_inv.T
    (grad_x,) = torch.autograd.grad((ls_basis_t * torch.tensor(derivs, dtype=torch.float64)).sum(), x_t)
    data[f"logsig_bp_basis_expected__d{d}"] = grad_x.numpy()

# =========================================================================
# Sig combine backprop (float64 via pure PyTorch autograd)
# =========================================================================

for d in DEGS:
    sl = pysiglib.sig_length(DIM, d, scalar_term=True)
    sig1 = np.random.uniform(size=(10, sl))
    sig2 = np.random.uniform(size=(10, sl))
    comb_derivs = np.random.uniform(size=(10, sl))
    s1_t = torch.tensor(sig1, dtype=torch.float64, requires_grad=True)
    s2_t = torch.tensor(sig2, dtype=torch.float64, requires_grad=True)
    cd_t = torch.tensor(comb_derivs, dtype=torch.float64)
    s1_one = torch.cat([torch.ones_like(s1_t[:, :1]), s1_t[:, 1:]], dim=1)
    s2_one = torch.cat([torch.ones_like(s2_t[:, :1]), s2_t[:, 1:]], dim=1)
    comb_t = _tensor_mul_f64(s1_one, s2_one, DIM, d)
    gd1, gd2 = torch.autograd.grad((comb_t[:, 1:] * cd_t[:, 1:]).sum(), (s1_t, s2_t))
    data[f"sig_comb_bp_sig1__d{d}"] = sig1
    data[f"sig_comb_bp_sig2__d{d}"] = sig2
    data[f"sig_comb_bp_derivs__d{d}"] = comb_derivs
    data[f"sig_comb_bp_d1__d{d}"] = gd1[:, 1:].numpy()
    data[f"sig_comb_bp_d2__d{d}"] = gd2[:, 1:].numpy()

# =========================================================================
# Save (merge with existing)
# =========================================================================

existing = {}
if os.path.exists(OUT_PATH):
    existing = dict(np.load(OUT_PATH, allow_pickle=False))
existing.update(data)
np.savez_compressed(OUT_PATH, **existing)
size_kb = os.path.getsize(OUT_PATH) / 1024
print(f"[iisig] {len(data)} arrays -> {OUT_PATH} ({size_kb:.1f} KB)")
