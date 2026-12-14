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

from importlib import import_module
from itertools import product
from math import factorial

import numpy as np
import pytest
import torch

import pysiglib as ps
from test_lyndon_products import product_design


def dense_features(paths, degree, log_products=False):
    if log_products:
        words, design, _ = product_design(paths, degree)
        return words, design
    x = np.asarray(paths, dtype=np.float64)
    x = x - x[:, :1]
    variation = np.abs(np.diff(x, axis=1)).max(axis=2).sum(axis=1)
    x /= np.where(variation, variation, 1.)[:, None, None]
    raw = ps.sig(x, degree)
    words = [w for k in range(1, degree + 1) for w in product(range(x.shape[-1]), repeat=k)]
    return words, raw * [factorial(len(w)) for w in words]


def dense_lasso(design, y, penalty, intercept):
    # Independent cyclic soft-thresholding on the complete test dictionary.
    mean_x = design.mean(axis=0) if intercept else np.zeros(design.shape[1])
    mean_y = y.mean(axis=0) if intercept else np.zeros(y.shape[1])
    x = design - mean_x
    residual = y - mean_y
    beta = np.zeros((x.shape[1], y.shape[1]))
    norm = (x * x).mean(axis=0)
    for _ in range(10000):
        previous = beta.copy()
        for j in np.flatnonzero(norm):
            v = beta[j] * norm[j] + x[:, j] @ residual / len(x)
            new = np.sign(v) * np.maximum(np.abs(v) - penalty, 0) / norm[j]
            residual -= x[:, j, None] * (new - beta[j])
            beta[j] = new
        if np.max(np.abs(beta - previous)) < 1e-11:
            return beta, mean_y - mean_x @ beta
    raise AssertionError('dense reference did not converge')


def null_residual(y, loss, intercept):
    if loss == 'huber':
        location = 0.
        if intercept:
            lo, hi = np.median(y) - 1., np.median(y) + 1.
            for _ in range(60):
                location = (lo + hi) / 2
                if np.clip(y - location, -1., 1.).sum() > 0:
                    lo = location
                else:
                    hi = location
        return np.clip(y - location, -1., 1.)
    mean = y.mean() if intercept else (.5 if loss == 'logistic' else 1.)
    return y - mean


def reference_score(y, eta, loss):
    if loss == 'logistic':
        p = 1. / (1. + np.exp(-eta))
        return y - p, -np.where(y == 1, np.log(p), np.log1p(-p)).mean()
    if loss == 'poisson':
        mean = np.exp(eta)
        deviance = mean - y + y * (np.log(np.maximum(1., y)) - eta)
        return y - mean, 2. * deviance.mean()
    error = y - eta
    return np.clip(error, -1., 1.), np.where(abs(error) <= 1., .5 * error**2, abs(error) - .5).mean()


@pytest.mark.parametrize('feature_type,order,intercept', [('sig', 'prefix', True), ('sig', 'suffix', False),
                                                           ('sig', 'outside', True), ('log_products', 'prefix', True)])
@pytest.mark.parametrize('rule', ['min', 'one_se'])
def test_cv_matches_independent_dense_solutions(feature_type, order, intercept, rule):
    rng = np.random.default_rng(725)
    paths = rng.normal(size=(97, 7, 2)).cumsum(axis=1)
    words, design = dense_features(paths, 3, feature_type == 'log_products')
    y = design[:, [words.index((0, 1)), words.index((1,))]] * [2., -1.5] + [.4, -.2]
    y += rng.normal(scale=.04, size=y.shape)
    ids = rng.permutation(np.repeat([2, 4, 8], [11, 37, 49]))
    penalties = [.2, .035, .012, .002]
    model = ps.sig_lasso_cv(paths, y, [3, 1, 3], feature_type=feature_type, alpha_grid=penalties,
                           cv=ids, tree_order=order, fit_intercept=intercept, tol=1e-10, selection_rule=rule)
    cv = model['selection']
    np.testing.assert_array_equal(cv['fold_ids'], ids)
    np.testing.assert_array_equal(cv['fold_sizes'], [11, 37, 49])
    assert cv['scoring'] == 'mse'
    for row in cv['candidates']:
        degree, alpha = row['degree'], row['penalty']
        x = design[:, :sum(len(w) <= degree for w in words)]
        scores = []
        for fold in (2, 4, 8):
            test = ids == fold
            beta, b = dense_lasso(x[~test], y[~test], alpha, intercept)
            scores.append(np.mean((x[test] @ beta + b - y[test]) ** 2))
        mean = np.average(scores, weights=cv['fold_sizes'])
        se = np.sqrt(np.average((scores - mean)**2, weights=cv['fold_sizes']) / 2)
        assert row['status'] == 'ok'
        np.testing.assert_allclose(row['fold_scores'], scores, atol=2e-9, rtol=0)
        np.testing.assert_array_equal(row['fold_alphas'], [alpha] * 3)
        assert row['score'] == pytest.approx(mean, abs=2e-9)
        assert row['standard_error'] == pytest.approx(se, abs=2e-9)
    rows = cv['candidates']
    assert [r['degree'] for r in rows] == [1] * 4 + [3] * 4
    best = min(range(len(rows)), key=lambda i: (rows[i]['score'], i))
    expected = best if rule == 'min' else next(i for i, row in enumerate(rows)
                                               if row['score'] <= rows[best]['score'] + rows[best]['standard_error'])
    assert cv['min_index'] == best and cv['selected_index'] == expected
    assert model['degree'] == rows[expected]['degree'] and model['alpha'] == rows[expected]['penalty']
    x = design[:, :sum(len(w) <= model['degree'] for w in words)]
    beta, b = dense_lasso(x, y, model['alpha'], intercept)
    np.testing.assert_allclose(ps.sig_lasso_predict(paths, model), x @ beta + b, atol=3e-8, rtol=0)


@pytest.mark.parametrize('loss,metric', [('squared', 'mse'), ('logistic', 'log_loss'),
                                         ('poisson', 'poisson_deviance'), ('huber', 'huber')])
@pytest.mark.parametrize('log', [False, True])
@pytest.mark.parametrize('intercept', [False, True])
def test_relative_cv_calibrates_on_training_folds(loss, metric, log, intercept):
    rng = np.random.default_rng(613)
    paths = rng.normal(size=(61, 7, 2)).cumsum(axis=1)
    words, design = dense_features(paths, 2, log)
    signal = 2. * design[:, 0] - design[:, 1] + design[:, words.index((0, 1))]
    if loss == 'logistic':
        y = rng.binomial(1, 1. / (1. + np.exp(-signal))).astype(float)
    elif loss == 'poisson':
        y = rng.poisson(np.exp(.5 + .45 * signal)).astype(float)
    else:
        y = signal + .1 * rng.normal(size=len(paths))
        if loss == 'huber':
            y[::6] += 9.
    fit = ps.log_sig_lasso if log else ps.sig_lasso
    opts = dict(loss=loss, fit_intercept=intercept, tol=1e-9)
    ids = np.arange(len(y)) % 3
    model = ps.sig_lasso_cv(paths, y, [1, 2], feature_type='log_products' if log else 'sig', cv=ids, **opts)
    cv = model['selection']
    assert cv['relative_grid'] and cv['scoring'] == metric
    ratios = np.geomspace(1., .001, 13)
    for degree in (1, 2):
        x = design[:, :sum(len(w) <= degree for w in words)]
        rows = [row for row in cv['candidates'] if row['degree'] == degree]
        for fold in range(3):
            train = ids != fold
            residual = null_residual(y[train], loss, intercept) if loss != 'squared' else y[train] - (y[train].mean() if intercept else 0.)
            scale = np.max(np.abs(x[train].T @ residual)) / train.sum()
            np.testing.assert_allclose([row['fold_alphas'][fold] for row in rows], scale * ratios, rtol=3e-12)
            for row, alpha in zip(rows, scale * ratios):
                cold = fit(paths[train], y[train], degree, alpha, **opts)
                active = [words.index(w) for w in cold['words']]
                eta = design[:, active] @ cold['coef'] + cold['intercept']
                if loss == 'squared':
                    residual = y[train] - eta[train]
                    score = np.mean((y[~train] - eta[~train])**2)
                else:
                    residual = reference_score(y[train], eta[train], loss)[0]
                    score = reference_score(y[~train], eta[~train], loss)[1]
                assert cold['converged'] and row['fold_certified'][fold]
                assert row['fold_scores'][fold] == pytest.approx(score, abs=4e-8)
                corr = x[train].T @ residual / train.sum()
                assert np.max(np.abs(corr)) <= alpha + 1e-8
                np.testing.assert_allclose(corr[active], alpha * np.sign(cold['coef']), atol=1e-8)
                if intercept:
                    assert abs(residual.mean()) < 1e-8
    selected = cv['candidates'][cv['selected_index']]
    residual = null_residual(y, loss, intercept) if loss != 'squared' else y - (y.mean() if intercept else 0.)
    maximum = np.max(np.abs(design[:, :sum(len(w) <= model['degree'] for w in words)].T @ residual)) / len(y)
    assert model['alpha'] == pytest.approx(selected['penalty'] * maximum, rel=3e-12)


@pytest.mark.parametrize('rule', ['min', 'one_se'])
def test_cv_enforces_union_budget_after_refit(rule):
    endpoints = np.vstack([np.eye(4), -np.eye(4)])
    x = np.stack((np.zeros_like(endpoints), endpoints), axis=1)
    y = endpoints.copy()
    model = ps.sig_lasso_cv(x, y, 1, alpha_grid=[.1, 1.], max_words=3, cv=4, selection_rule=rule)
    assert model['alpha'] == 1. and not model['words']
    low = model['selection']['candidates'][1]
    assert low['status'] == 'ok' and low['refit_status'] == 'over_cap' and low['words'] == 4
    with pytest.raises(ValueError, match='fixed degree and alpha select 4'):
        ps.sig_lasso(x, y, 1, .1, max_words=3)
    with pytest.raises(ValueError, match='No fitted model'):
        ps.sig_lasso_cv(x, y, 1, alpha_grid=[.1], max_words=3, cv=3)


def test_degree_only_reuses_certificates_and_accepts_vector_penalty():
    x = np.zeros((13, 5, 2))
    y = np.arange(26.).reshape(13, 2).copy()
    alpha = np.array([.03, .012])
    model = ps.sig_lasso_cv(x, y, [1, 4, 6], alpha=alpha, cv=3, max_words=0)
    assert model['degree'] == 1 and model['words'] == []
    assert model['selection']['native_fits'] == 4
    np.testing.assert_array_equal(model['alpha'], alpha)
    np.testing.assert_allclose(ps.sig_lasso_predict(x, model), np.tile(y.mean(axis=0), (len(x), 1)))
    assert model['selection']['candidates'][0]['fold_alphas'] == [tuple(alpha)] * 3
    with pytest.raises(TypeError):
        ps.sig_lasso(x, y, 1, alpha, selection_method='adaptive')
    with pytest.raises(ValueError, match='sig_lasso_cv'):
        ps.log_sig_lasso(x, y, None, alpha)


def test_relative_grid_with_zero_correlations_and_binary_targets():
    x = np.zeros((9, 5, 2))
    y = (np.arange(9) < 5).astype(float)
    model = ps.sig_lasso_cv(x, y, [1, 3], cv=3, max_words=0)
    cv = model['selection']
    assert model['alpha'] == 1. and model['degree'] == 1 and cv['scoring'] == 'mse'
    assert cv['native_fits'] == 3 * 13 + 1
    for row in cv['candidates']:
        assert row['fold_alphas'] == [row['penalty']] * 3
        assert row['score'] == cv['score']


def test_removed_linear_log_mode_is_rejected(monkeypatch):
    x = np.array([[[0.], [1.]], [[0.], [-1.]]])
    y = np.array([1., -1.])
    model = ps.log_sig_lasso(x, y, 2, .1)
    legacy = dict(model, feature_type='log', normalization='factorial_variation')
    with pytest.raises(ValueError, match='Unsupported Lasso model convention'):
        ps.sig_lasso_predict(x, legacy)

    module = import_module('pysiglib.sig_lasso')
    monkeypatch.setitem(module._FEATURE_TYPES, 'log_products', 1)
    with pytest.raises(ValueError):
        ps.log_sig_lasso(x, y, 2, .1)
    with pytest.raises(ValueError):
        ps.sig_lasso_cv(x, y, 2, feature_type='log_products', alpha=.1, cv=2)
    with pytest.raises(ValueError):
        ps.sig_lasso_predict(x, model)


@pytest.mark.parametrize('feature_type,loss,scoring', [('sig', 'squared', 'accuracy'), ('log_products', 'logistic', 'auto')])
def test_torch_cv_with_transforms(feature_type, loss, scoring):
    rng = torch.Generator().manual_seed(719)
    x = torch.cumsum(torch.randn((8, 4, 5, 2), generator=rng, dtype=torch.float32), dim=2)
    labels = torch.arange(32).reshape(8, 4) % 4
    y = torch.nn.functional.one_hot(labels).to(x.dtype)
    model = ps.sig_lasso_cv(x, y, [1, 2], alpha_grid=[.2, .05], cv=3, feature_type=feature_type,
                           loss=loss, scoring=scoring, n_jobs=3, memory_limit=16 << 20,
                           time_aug=True, lead_lag=True)
    prediction = ps.sig_lasso_predict(x, model)
    assert prediction.dtype == x.dtype and prediction.shape == y.shape and torch.all(model['converged'])
    assert model['time_aug'] and model['lead_lag'] and model['dimension'] == 2
    assert model['selection']['scoring'] == ('accuracy' if scoring == 'accuracy' else 'log_loss')


def test_cv_failures_and_invalid_inputs(monkeypatch):
    endpoints = np.vstack([np.eye(20), -np.eye(20)] * 2)
    x = np.stack((np.zeros_like(endpoints), endpoints), axis=1)
    y = endpoints.sum(axis=1)
    ids = np.arange(len(y)) // 40
    with pytest.warns(RuntimeWarning, match='failed certification'):
        result = ps.sig_lasso_cv(x, y, 1, alpha_grid=[1., .025], cv=ids, max_iter=1)
    assert result['alpha'] == 1. and result['selection']['candidates'][1]['status'] == 'unconverged'
    with pytest.raises(RuntimeError, match='certified fit'):
        ps.sig_lasso_cv(x, y, 1, alpha_grid=[.025], cv=ids, max_iter=1)
    with pytest.raises(ValueError, match='degrees'):
        ps.sig_lasso_cv(x, y, [True, 2])
    for kwargs, match in [
        (dict(alpha_grid=[]), 'alpha_grid'), (dict(alpha_grid=[.1, 0]), 'positive'),
        (dict(max_words=-1), 'max_words'), (dict(scoring='rmse'), 'scoring'), (dict(cv=1), 'cv'),
        (dict(cv=np.zeros(len(x), dtype=int)), 'distinct'), (dict(cv=ids.astype(float)), 'fold ID'),
        (dict(loss='unknown'), 'loss'), (dict(alpha=.2, alpha_grid=[.1]), 'alpha_grid'),
        (dict(initial_words=[(20,)]), 'initial_words'), (dict(selection_rule='all'), 'selection_rule'),
        (dict(feature_type='hall'), 'feature_type'), (dict(feature_type='log'), 'feature_type'),
    ]:
        with pytest.raises(ValueError, match=match):
            ps.sig_lasso_cv(x, y, 1, **kwargs)
    with pytest.raises(ValueError, match='at least two paths'):
        ps.sig_lasso_cv(x[0], np.asarray(y[0]), 1)
    with pytest.raises(MemoryError):
        ps.sig_lasso_cv(x, y, 1, alpha_grid=[.025], memory_limit=32)
    module = import_module('pysiglib.sig_lasso')
    monkeypatch.setattr(module, 'CPSIG_WORKING_SET_GRID_LOSS_MASK', 1)
    with pytest.raises(RuntimeError, match='rebuild'):
        ps.sig_lasso_cv(x, y, 1, loss='huber')
    assert ps.sig_lasso_cv(x, y, 1, alpha=1.)['converged']
    assert ps.sig_lasso(x, y, 1, 1., loss='huber')['converged']
    monkeypatch.setattr(module, 'CPSIG_WORKING_SET_GRID', None)
    with pytest.raises(RuntimeError, match='rebuild'):
        ps.sig_lasso_cv(x, y, 1)


def test_cv_shares_native_memory_with_prediction(monkeypatch):
    rng = np.random.default_rng(734)
    x = rng.normal(size=(32, 5, 3))
    y = (x[:, -1, 0] - x[:, 0, 0]).copy()
    selection = import_module('pysiglib._lasso_selection')
    budgets = []

    def predict(x, model, *, n_jobs, memory_limit):
        budgets.append(memory_limit)
        return ps.sig_lasso_predict(x, model, n_jobs=n_jobs, memory_limit=memory_limit)

    monkeypatch.setattr(selection, 'sig_lasso_predict', predict)
    limit = 4 * 1024**2
    result = ps.sig_lasso_cv(x, y, 2, alpha_grid=[.5, .02], memory_limit=limit, cv=3, n_jobs=2)
    assert result['words'] and len(budgets) == 6
    assert all(0 < available < limit for available in budgets)


def test_budgeted_grid_visits_each_penalty_once():
    rng = np.random.default_rng(7321)
    x = rng.normal(size=(96, 8, 5)).cumsum(axis=1)
    y = np.repeat((x[:, -1, 0] - x[:, 0, 0])[:, None], 6, axis=1)
    y[:, :3] += .4 * (x[:, -1, 1] - x[:, 0, 1])[:, None]
    ratios = np.repeat([[1.1], [.3], [.08]], 6, axis=1)
    module = import_module('pysiglib.sig_lasso')
    outputs = []
    for limit in (None, 352 << 10):
        rows = []

        def visit(index, model, scale_degree, available):
            assert index == len(rows) and np.all(model['converged'])
            if limit is not None:
                assert model['stats']['peak_bytes'] <= limit and 0 < available < limit
            rows.append((scale_degree, model['alpha'], model['objective']))

        module._fit_lasso(x, y, 3, ratios, 'sig', loss='squared', fit_intercept=True, tol=1e-8,
                          max_iter=1000, initial_words=(), memory_limit=limit, time_aug=False,
                          lead_lag=False, end_time=1., n_jobs=4, tree_order='outside',
                          terminal_bound='projected', visit=visit, relative=True)
        assert len(rows) == len(ratios)
        outputs.append(rows)
    for reference, limited in zip(*outputs):
        assert limited[0] == reference[0]
        np.testing.assert_allclose(limited[1], reference[1], rtol=1e-12)
        np.testing.assert_allclose(limited[2], reference[2], rtol=1e-8)


@pytest.mark.parametrize('loss', ['logistic', 'poisson'])
def test_cv_rejects_invalid_training_folds_and_targets(loss):
    x = np.zeros((8, 3, 1))
    y = np.zeros(8)
    y[0] = 1.
    with pytest.raises(ValueError, match='CV training fold'):
        ps.sig_lasso_cv(x, y, 1, loss=loss, cv=2)
    with pytest.raises(ValueError, match='Training'):
        ps.sig_lasso_cv(x, np.full(8, .5), 1, loss=loss, cv=2)
    model = ps.sig_lasso_cv(x, np.zeros(8), 1, loss=loss, cv=2, fit_intercept=False)
    assert model['words'] == [] and model['intercept'] == 0.


def test_fixed_huber_null_fit_with_a_large_outlier():
    x = np.zeros((5, 3, 1))
    y = np.array([0., 1., 2., 3., 1e60])
    model = ps.sig_lasso(x, y, 1, .1, loss='huber', max_words=0)
    assert model['converged'] and model['intercept'] == pytest.approx(2.) and not model['words']


def test_extreme_poisson_validation_scores(monkeypatch):
    selection = import_module('pysiglib._lasso_selection')
    x = np.stack((np.zeros((10, 1)), np.tile([[-1.], [1.]], (5, 1))), axis=1)
    y = np.tile([1., 3.], 5)
    ids = np.arange(10) // 2

    def predict(x, model, **kwargs):
        return np.full(len(x), 1000. if model['words'] else -1000.)

    monkeypatch.setattr(selection, 'sig_lasso_predict', predict)
    with pytest.warns(RuntimeWarning, match='nonfinite CV scores'):
        model = ps.sig_lasso_cv(x, y, 1, loss='poisson', alpha_grid=[2., .1], cv=ids)
    assert model['alpha'] == 2. and not model['words']
    assert model['selection']['score'] == pytest.approx(2. * np.mean(y * (np.log(y) + 1000.) - y))
    assert model['selection']['candidates'][1]['status'] == 'nonfinite_score'
    with pytest.raises(FloatingPointError, match='finite cross-validation scores'):
        ps.sig_lasso_cv(x, y, 1, loss='poisson', alpha_grid=[.1], cv=ids)


def test_logistic_certificate_checks_raw_correlations_when_the_centred_bound_is_loose():
    rng = np.random.default_rng(942)
    x = rng.normal(size=(36, 5, 4)).cumsum(axis=1)
    y = (rng.random(36) < .3).astype(float)
    alpha, tol = .001, 1e-5
    model = ps.sig_lasso(x, y, 3, alpha, loss='logistic', tol=tol)
    words, design = dense_features(x, 3)
    active = [words.index(w) for w in model['words']]
    eta = design[:, active] @ model['coef'] + model['intercept']
    residual = y - 1. / (1. + np.exp(-eta))
    corr = design.T @ residual / len(y)
    assert model['converged'] and abs(residual.mean()) <= tol
    assert abs(corr).max() <= alpha + 1e-4 * alpha
    np.testing.assert_allclose(corr[active], alpha * np.sign(model['coef']), rtol=0., atol=1e-4 * alpha)


@pytest.mark.parametrize('loss', ['logistic', 'poisson', 'huber'])
def test_nonlinear_solver_with_dependent_columns(loss):
    rng = np.random.default_rng(237)
    x = rng.normal(size=(96, 6, 3)).cumsum(axis=1)
    x = np.concatenate([x, x[:, :, :1]], axis=2)
    words, design = dense_features(x, 2)
    z = design[:, 0] + design[:, 1] - 2. * design[:, words.index((0, 1))]
    if loss == 'logistic':
        y = rng.binomial(1, 1. / (1. + np.exp(-2. * z))).astype(float)
    elif loss == 'poisson':
        y = rng.poisson(np.exp(.8 * z)).astype(float)
    else:
        y = 2. * z + rng.choice([-1., 0., 1.], len(x))
    fit = ps.sig_lasso(x, y, 2, .001, loss=loss, tol=1e-9, initial_words=words)
    active = [words.index(w) for w in fit['words']]
    residual, _ = reference_score(y, fit['intercept'] + design[:, active] @ fit['coef'], loss)
    corr = design.T @ residual / len(y)
    assert fit['converged'] and abs(residual.mean()) < 1e-9
    assert np.max(abs(corr)) <= .001 + 1e-9
    np.testing.assert_allclose(corr[active], .001 * np.sign(fit['coef']), atol=1e-9)


@pytest.mark.parametrize('relative', [False, True, 'target'])
@pytest.mark.parametrize('exact_degree', [False, True])
def test_sig_lasso_select_modes_and_exact_kkt(relative, exact_degree):
    rng = np.random.default_rng(515)
    x = rng.normal(size=(48, 8, 5)).cumsum(axis=1)
    words, full_design = dense_features(x, 3)
    if exact_degree:
        idx = [i for i, w in enumerate(words) if len(w) == 3]
        words = [words[i] for i in idx]
        design = full_design[:, idx]
        y = np.column_stack([
            design[:, words.index((0, 1, 2))] + 0.05 * rng.normal(size=len(x)),
            2.0 * design[:, words.index((4, 3, 0))] + 0.05 * rng.normal(size=len(x)),
        ])
    else:
        design = full_design
        y = np.column_stack([
            design[:, words.index((0, 1))] + 0.05 * rng.normal(size=len(x)),
            2.0 * design[:, words.index((4, 3))] + 0.05 * rng.normal(size=len(x)),
        ])
    max_corr = np.abs(design.T @ (y - y.mean(axis=0))).max(axis=0) / len(x)
    ratios = np.array([0.85, 0.55, 0.30, 0.15])
    if relative is False:
        grid = np.outer(ratios, max_corr)
    else:
        grid = np.repeat(ratios[:, None], y.shape[1], axis=1)
    model = ps.sig_lasso_select(
        x, y, 3, grid, relative=relative, min_words=2, max_words=30,
        tree_order='adaptive', terminal_bound='projected',
        exact_degree=exact_degree, n_jobs=4, tol=1e-8,
    )
    assert np.all(model['converged'])
    assert 2 <= len(model['words']) <= 30
    if exact_degree:
        assert all(len(w) == 3 for w in model['words'])
    cols = [words.index(w) for w in model['words']]
    pred = design[:, cols] @ model['coef'] + model['intercept']
    residual = y - pred
    corr = design.T @ residual / len(x)
    # Reconstruct the exact per-target penalty vector used for the selected step.
    if relative is False:
        step_idx = int(np.argmin(np.abs(grid[:, 0] - np.atleast_1d(model['alpha'])[0])))
        penalties = grid[step_idx]
    elif relative is True:
        step_idx = int(np.argmin(np.abs(ratios * max_corr.max() - np.atleast_1d(model['alpha'])[0])))
        penalties = np.full(y.shape[1], ratios[step_idx] * max_corr.max())
    else:
        step_idx = int(np.argmin(np.abs(ratios * max_corr.max() - np.atleast_1d(model['alpha'])[0])))
        penalties = ratios[step_idx] * max_corr
    assert np.all(np.abs(corr).max(axis=0) <= penalties + 1e-6)
    np.testing.assert_allclose(ps.sig_lasso_predict(x, model, n_jobs=4), pred, atol=1e-11)
