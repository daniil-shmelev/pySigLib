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

from itertools import product
from math import factorial

import numpy as np
import pytest
import torch

import pysiglib as ps


def product_design(x, degree):
    x = np.array(x, dtype=np.float64, copy=True)
    x -= x[:, :1].copy()
    v = np.abs(np.diff(x, axis=1)).max(axis=2).sum(axis=1)
    x /= np.where(v, v, 1.)[:, None, None]
    tensor_log = ps.log_sig(x, degree, method=0)
    words = [w for h in range(1, degree + 1) for w in product(range(x.shape[-1]), repeat=h)]
    atoms = {w: tensor_log[:, j] * factorial(len(w)) for j, w in enumerate(words)
             if all(w < w[k:] for k in range(1, len(w)))}
    columns, factors = {}, {}

    def extend(parts, weight, values):
        for w, z in atoms.items():
            k = weight + len(w)
            if k > degree or (parts and parts[-1] < w):
                continue
            label = sum(parts + (w,), ())
            assert label not in columns
            columns[label] = values * z
            factors[label] = parts + (w,)
            extend(factors[label], k, columns[label])

    extend((), 0, np.ones(len(x)))
    assert set(columns) == set(words)
    return words, np.column_stack([columns[w] for w in words]), factors


@pytest.mark.parametrize('degree,dimension', [(4, 3), (6, 2)])
def test_each_product_can_enter(degree, dimension):
    rng = np.random.default_rng(42501)
    x = rng.normal(size=(240, 10, dimension)).cumsum(axis=1)
    words, design, factors = product_design(x, degree)
    centered = design - design.mean(axis=0)
    dual, _, rank, _ = np.linalg.lstsq(centered.T, np.eye(len(words)), rcond=None)
    assert rank == len(words)
    for j in range(0, len(words), 8):
        selected = words[j:j + 8]
        y = np.ascontiguousarray(len(x) * dual[:, j:j + 8] + centered[:, j:j + 8])
        model = ps.log_sig_lasso(x, y, degree, 1., tol=1e-8, n_jobs=2)
        assert np.all(model['converged']) and model['words'] == selected
        assert model['factors'] == [factors[w] for w in selected]
        assert model['stats']['dictionary_size'] == len(words) and model['stats']['full_transform_calls'] == 0
        np.testing.assert_allclose(model['signatures'], design[:, j:j + 8], atol=2e-13)
        np.testing.assert_allclose(model['coef'], np.eye(len(selected)), atol=2e-5)


@pytest.mark.parametrize('loss', ['squared', 'logistic', 'poisson', 'huber'])
@pytest.mark.parametrize('dtype,intercept', [(np.float32, False), (np.float64, True)])
def test_product_dense_kkt(loss, dtype, intercept):
    rng = np.random.default_rng(1708)
    x = rng.normal(size=(96, 7, 3)).cumsum(axis=1).astype(dtype)
    x[0] = 0
    x[1:6, -1] = x[1:6, 0]
    y = rng.normal(size=len(x)).astype(dtype)
    if loss == 'logistic':
        y = (y > 0).astype(dtype)
    if loss == 'poisson':
        y = rng.poisson(1.5, len(y)).astype(dtype)
    x = x[:, ::-1].copy()
    alpha = .009
    model = ps.log_sig_lasso(x[:80], y[:80], 4, alpha, loss=loss, fit_intercept=intercept,
                             initial_words=[(2, 0, 1), (1, 0, 1)], memory_limit=8 << 20, n_jobs=2)
    words, design, _ = product_design(x, 4)
    cols = [words.index(w) for w in model['words']]
    eta = design[:, cols] @ model['coef'] + model['intercept']
    np.testing.assert_allclose(model['signatures'], design[:80, cols], atol=2e-7)
    np.testing.assert_allclose(ps.sig_lasso_predict(x[80:], model), eta[80:], atol=3e-6)
    residual = y[:80] - eta[:80]
    if loss == 'logistic':
        residual = y[:80] - 1 / (1 + np.exp(-eta[:80]))
    elif loss == 'poisson':
        residual = y[:80] - np.exp(eta[:80])
    elif loss == 'huber':
        residual = np.clip(residual, -1., 1.)
    correlations = design[:80].T @ residual / 80
    assert model['converged'] and np.max(abs(correlations)) <= alpha + 2e-6
    np.testing.assert_allclose(correlations[cols], alpha * np.sign(model['coef']), atol=2e-6)
    if intercept:
        assert abs(np.mean(residual)) < 2e-6


def test_pure_interaction_and_one_channel_powers():
    a = np.linspace(-1., 1., 61)
    endpoints = np.column_stack((np.ones_like(a), a))
    x = np.stack((np.zeros_like(endpoints), endpoints), axis=1)
    y = a**2
    assert not ps.log_sig_lasso(x, y, 1, .01)['words']
    model = ps.log_sig_lasso(x, y, 2, .01)
    assert model['words'] == [(1, 1)]
    np.testing.assert_allclose(model['signatures'][:, 0], y)
    # Normalised endpoints in one channel can have arbitrary magnitude on paths that backtrack.
    one = np.zeros((len(a), 3, 1))
    one[:, 1, 0], one[:, 2, 0] = (1 + a) / 2, a
    fit = ps.log_sig_lasso(torch.tensor(one), torch.tensor(a**4), 4, .001)
    assert fit['converged'] and any(len(w) > 1 for w in fit['words'])
    np.testing.assert_allclose(fit['signatures'], np.column_stack([a**len(w) for w in fit['words']]), atol=1e-14)
    cv = ps.sig_lasso_cv(one, a**4, [2, 4], alpha_grid=[.01, .001], cv=3, feature_type='log_products')
    assert cv['converged'] and cv['feature_type'] == 'log_products'
    with pytest.raises(MemoryError):
        ps.log_sig_lasso(x, y, 3, .01, memory_limit=512)


def test_grouped_parallel_product_search():
    rng = np.random.default_rng(17809)
    x = rng.normal(size=(77, 6, 17)).cumsum(axis=1)
    x[:, :, 3::4] *= .05
    words, design, _ = product_design(x, 3)
    cols = [words.index(w) for w in [(2, 2), (15, 0, 1), (1, 8, 10), (13, 5, 5)]]
    y = np.ascontiguousarray(design[:, cols] + rng.normal(0., .012, (len(x), len(cols))))
    alpha = .1 * (abs(design.T @ (y - y.mean(axis=0))).max(axis=0) / len(x))
    serial = ps.log_sig_lasso(x, y, 3, alpha, n_jobs=1)
    parallel = ps.log_sig_lasso(x, y, 3, alpha, n_jobs=4)
    for model in [serial, parallel]:
        assert np.all(model['converged'])
        idx = [words.index(w) for w in model['words']]
        train = design[:, idx] @ model['coef'] + model['intercept']
        corr = design.T @ (y - train) / len(x)
        assert np.max(abs(corr) - alpha) < 1e-8
        np.testing.assert_allclose(model['signatures'], design[:, idx], atol=1e-13)
    assert parallel['words'] == serial['words']
    np.testing.assert_allclose(parallel['coef'], serial['coef'], atol=1e-7)


@pytest.mark.parametrize('dtype,jobs,limit,tol', [(np.float64, 2, None, 1e-8), (np.float32, 1, 4 << 20, 1e-6)])
def test_degree_five_search_on_anisotropic_paths(dtype, jobs, limit, tol):
    rng = np.random.default_rng(7201)
    degree, dimension = 5, 4
    paths = np.cumsum(rng.normal(size=(64, 8, dimension)), axis=1).astype(dtype)
    paths[:, :, 0] *= .001
    paths[:, :, 3] = 0
    paths[::4, -1] = paths[::4, 0]
    paths[0] = 0
    words, design, _ = product_design(paths, degree)
    y = design[:, [words.index((1, 1, 1, 2)), words.index((2,))]].astype(dtype, order='C')
    alpha = .05 * np.abs(design.T @ (y - y.mean(axis=0)) / len(y)).max(axis=0)
    model = ps.log_sig_lasso(paths, y, degree, alpha, n_jobs=jobs, tol=tol, memory_limit=limit)
    assert model['converged'].all()
    assert model['stats']['pruned'] > 0 and model['stats']['full_transform_calls'] == 0
    selected = [words.index(w) for w in model['words']]
    np.testing.assert_allclose(model['signatures'], design[:, selected], atol=tol)
    prediction = design[:, selected] @ model['coef'] + model['intercept']
    np.testing.assert_allclose(ps.sig_lasso_predict(paths, model), prediction, atol=tol)
    residual = y - prediction
    correlations = design.T @ residual / len(y)
    active = model['coef'] != 0
    assert np.max(np.abs(correlations) - alpha) <= 2 * tol
    np.testing.assert_allclose(residual.mean(axis=0), 0., atol=2 * tol)
    np.testing.assert_allclose(correlations[selected][active], (alpha * np.sign(model['coef']))[active], atol=2 * tol)


def test_high_degree_product_prediction():
    # The product is representable even though dividing it by 170! would underflow.
    a = .1
    x = np.array([[[0.], [(1. + a) / 2], [a]]])
    model = dict(words=[(0,) * 170], coef=np.ones(1), intercept=0.,
                 degree=170, dimension=1, feature_type='log_products',
                 normalization='factorial_variation_per_factor', time_aug=False, lead_lag=False, end_time=1.)
    np.testing.assert_allclose(ps.sig_lasso_predict(x, model), [a**170], rtol=1e-12, atol=0.)


@pytest.mark.parametrize('d,m', [(2, 6), (3, 4)])
def test_group_bound_covers_every_descendant(d, m):
    rng = np.random.default_rng(4632)
    x = rng.normal(size=(21, 8, d)).cumsum(axis=1)
    x[0] = 0.
    x[1:6, -1] = x[1:6, 0]
    words, design, factors = product_design(x, m)
    cols = dict(zip(words, design.T))
    dx = np.diff(x, axis=1)
    scale = abs(dx).max(axis=2).sum(axis=1)
    dx /= np.where(scale, scale, 1.)[:, None, None]
    v, e = abs(dx).sum(axis=1), abs(dx.sum(axis=1))
    vmax, emax = v.max(axis=1), e.max(axis=1)
    maximum = {}
    for w in words:
        fs = sorted(factors[w], key=lambda u: (-len(u), u))
        if len(fs) < 2:
            continue
        for k, u in enumerate(fs):
            for p, a in enumerate(u):
                lo, hi = 0, 1 << (d - 1).bit_length()
                while True:
                    key = tuple(fs[:k]), len(u), u[:p], lo, min(hi, d)
                    maximum[key] = np.maximum(maximum.get(key, 0.), abs(cols[w]))
                    if hi - lo == 1:
                        break
                    mid = (lo + hi) // 2
                    if a < mid:
                        hi = mid
                    else:
                        lo = mid
    for (previous, h, prefix, lo, hi), actual in maximum.items():
        left = m - sum(map(len, previous)) - h
        p = np.prod([abs(cols[u]) for u in previous], axis=0) if previous else 1.
        tail = np.zeros(len(x))
        if h == 1:
            current = e[:, lo:hi].max(axis=1)
            if left:
                tail = np.maximum(emax, emax**left)
        else:
            current = factorial(h - 1) * v[:, lo:hi].max(axis=1) * vmax**(h - len(prefix) - 1)
            for a in prefix:
                current = current * v[:, a]
            for j in range(1, left + 1):
                tail = np.maximum(tail, emax if j == 1 else factorial(j - 1) * vmax**j)
        if previous:
            tail = np.maximum(1., tail)
        assert np.all(actual <= p * current * tail + 5e-14)
