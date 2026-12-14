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

import pysiglib


@pytest.mark.parametrize("fit", [pysiglib.sig_lasso, pysiglib.log_sig_lasso])
def test_response_search_under_memory_limit(fit):
    rng = np.random.default_rng(7321)
    paths = rng.normal(size=(96, 8, 5)).cumsum(axis=1)
    targets = np.repeat((paths[:, -1, 0] - paths[:, 0, 0])[:, None], 6, axis=1)
    reference = fit(paths, targets, 3, .06, n_jobs=4)
    for limit in (8 << 20, 192 << 10):
        model = fit(paths, targets, 3, .06, n_jobs=4, memory_limit=limit)
        assert model["stats"]["output_bytes"] <= model["stats"]["peak_bytes"] <= limit
        assert np.all(model["converged"]) and np.max(model["kkt_violation"]) <= 1e-8
        assert model["words"] == reference["words"]
        np.testing.assert_allclose(model["coef"], reference["coef"], atol=1e-8)
        np.testing.assert_allclose(model["intercept"], reference["intercept"], atol=1e-8)
        if limit >= reference["stats"]["peak_bytes"]:
            assert model["stats"]["search_passes"] == reference["stats"]["search_passes"]
    with pytest.raises(MemoryError):
        fit(paths, targets, 3, .06, n_jobs=4, memory_limit=1024)


@pytest.mark.parametrize("fit", [pysiglib.sig_lasso, pysiglib.log_sig_lasso])
@pytest.mark.parametrize("degree,jobs,limit", [(1, 1, None), (2, 4, 8 << 20)])
def test_equal_scores_on_independent_columns(fit, degree, jobs, limit):
    dimension = 20
    basis = np.eye(dimension)
    endpoints = np.concatenate((basis, -basis))
    paths = np.stack((np.zeros_like(endpoints), endpoints), axis=1)
    y = endpoints.sum(axis=1)
    alpha = 0.5 / dimension

    with pytest.warns(RuntimeWarning, match="global KKT check"):
        first = fit(paths, y, degree, alpha, max_iter=1, n_jobs=jobs, memory_limit=limit)
    assert not first["converged"]
    assert first["words"] == [(j,) for j in range(16)]

    model = fit(paths, y, degree, alpha, n_jobs=jobs, memory_limit=limit)
    assert model["converged"]
    assert model["words"] == [(j,) for j in range(dimension)]
    np.testing.assert_allclose(model["coef"], 0.5)


@pytest.mark.parametrize("degree,dimension,targets,jobs", [(2, 3, 2, 2), (4, 3, 2, 2), (6, 2, 1, 1)])
@pytest.mark.parametrize("order,bound", [("lyndon", "projected"), ("suffix", "norm"), ("energy", "norm"),
                                        ("profile", "primitive"), ("forward", "primitive"), ("outside", "norm"),
                                        ("adaptive", "norm")])
def test_signature_tree_against_complete_design(degree, dimension, targets, jobs, order, bound):
    rng = np.random.default_rng(9325)
    paths = rng.normal(size=(180, 10, dimension)).cumsum(axis=1)
    paths[0] = 0.
    variation = abs(np.diff(paths, axis=1)).max(axis=2).sum(axis=1)
    normalized = paths / np.where(variation, variation, 1.)[:, None, None]
    words = [w for k in range(1, degree + 1) for w in product(range(dimension), repeat=k)]
    design = pysiglib.sig(normalized, degree) * [factorial(len(w)) for w in words]
    # Prescribe one unique violating column in each search, including words
    # that tie with a repeated Lyndon factor up to their final letter.
    centered = design - design.mean(axis=0)
    dual, _, rank, _ = np.linalg.lstsq(centered.T, np.eye(len(words)), rcond=None)
    assert rank == len(words)
    for first in range(0, len(words), targets):
        cols = list(range(first, min(first + targets, len(words))))
        y = np.ascontiguousarray(dual[:, cols] * len(paths) + centered[:, cols])
        model = pysiglib.sig_lasso(paths, y, degree, 1., tree_order=order, terminal_bound=bound,
                                  n_jobs=jobs, tol=1e-8)
        assert model['words'] == [words[c] for c in cols]
        np.testing.assert_allclose(model['signatures'], design[:, cols], atol=1e-13)
        np.testing.assert_allclose(model['coef'], np.eye(len(cols)), atol=3e-7)
        assert np.all(model['converged'])
        assert model['stats']['full_transform_calls'] == 0
        np.testing.assert_allclose(pysiglib.sig_lasso_predict(paths, model),
                                   design[:, cols] @ model['coef'] + model['intercept'], atol=1e-12)


@pytest.mark.parametrize("degree,dimension,jobs,order,limit", [(5, 24, 4, "outside", None), (5, 24, 4, "outside", 8 << 20),
                                                               (6, 2, 1, "suffix", None), (8, 2, 2, "lyndon", None)])
def test_high_degree_joint_search_with_warm_words(degree, dimension, jobs, order, limit):
    rng = np.random.default_rng(220731)
    paths = rng.normal(size=(2**degree + 64, 9, 2)).cumsum(axis=1)
    variation = abs(np.diff(paths, axis=1)).max(axis=2).sum(axis=1)
    words = [w for k in range(1, degree + 1) for w in product(range(2), repeat=k)]
    design = pysiglib.sig(paths / variation[:, None, None], degree) * [factorial(len(w)) for w in words]
    lower = np.column_stack((np.ones(len(paths)), design[:, :-2**degree]))
    basis, _ = np.linalg.qr(lower)
    residual = rng.normal(size=(len(paths), 3))
    residual -= basis @ (basis.T @ residual)
    cor = design.T @ residual / len(paths)
    cols = abs(cor).argmax(axis=0)
    assert len(set(cols)) > 1 and all(len(words[c]) == degree for c in cols)
    peaks = cor[cols, np.arange(len(cols))]
    y = residual + design[:, cols] * np.sign(peaks)
    paths = np.pad(paths, ((0, 0), (0, 0), (0, dimension - 2)))
    warm = [(0,)] if degree == 5 else [(0,), words[cols[0]]]
    model = pysiglib.sig_lasso(paths, y, degree, abs(peaks), tree_order=order,
                               terminal_bound="projected", initial_words=warm, n_jobs=jobs, memory_limit=limit)
    fitted = pysiglib.sig_lasso_predict(paths, model)
    assert np.all(model["converged"]) and set(model["words"]) == {words[c] for c in cols}
    np.testing.assert_allclose(fitted, y - residual, atol=2e-8)
    assert np.all(np.max(abs(design.T @ (y - fitted) / len(y)), axis=0) <= abs(peaks) + 1e-8)


@pytest.mark.parametrize("order,bound", [("prefix", "projected"), ("lyndon", "norm"), ("lyndon", "projected"),
                                        ("suffix", "primitive"), ("energy", "projected"), ("profile", "norm"),
                                        ("forward", "norm"), ("grouped", "primitive"), ("outside", "projected"),
                                        ("balanced", "norm"), ("adaptive", "projected")])
@pytest.mark.parametrize("loss", ["squared", "logistic", "poisson", "huber"])
def test_signature_tree_order_dense_kkt(order, bound, loss):
    rng = np.random.default_rng(213)
    paths = rng.normal(size=(64, 8, 3)).cumsum(axis=1).astype(np.float32)
    paths[:8] = paths[:8, -1:, :] * np.linspace(0, 1, 8)[None, :, None]
    paths[8:16, -1] = paths[8:16, 0]
    paths[16] = 0.
    y = rng.normal(size=64).astype(np.float32)
    if loss == "logistic":
        y = (y > 0).astype(np.float32)
    elif loss == "poisson":
        y = rng.poisson(1.5, len(y)).astype(np.float32)
    alpha = .015
    model = pysiglib.sig_lasso(paths, y, 4, alpha, loss=loss, tree_order=order, terminal_bound=bound,
                               memory_limit=4 << 20, tol=1e-6, initial_words=[(2, 2, 0)])
    x = paths.astype(np.float64)
    v = abs(np.diff(x, axis=1)).max(axis=2).sum(axis=1)
    words = [w for k in range(1, 5) for w in product(range(3), repeat=k)]
    design = pysiglib.sig(x / np.where(v, v, 1.)[:, None, None], 4) * [factorial(len(w)) for w in words]
    cols = [words.index(w) for w in model["words"]]
    eta = design[:, cols] @ model["coef"] + model["intercept"]
    if loss == "logistic":
        residual = y - 1 / (1 + np.exp(-eta))
    elif loss == "poisson":
        residual = y - np.exp(eta)
    elif loss == "huber":
        residual = np.clip(y - eta, -1., 1.)
    else:
        residual = y - eta
    assert model["converged"]
    cor = design.T @ residual / len(y)
    assert np.max(abs(cor)) <= alpha + 2e-6
    np.testing.assert_allclose(cor[cols], alpha * np.sign(model["coef"]), atol=2e-6)
    assert abs(residual.mean()) <= 2e-6


def test_signature_tree_arguments():
    x = np.ones((3, 2, 1))
    y = np.ones(3)
    for order in ("prefix", "lyndon"):
        model = pysiglib.sig_lasso(x, y, 2, .1, tree_order=order)
        assert model["stats"]["terminal_bound"] == "norm"
    with pytest.raises(ValueError, match="tree_order"):
        pysiglib.sig_lasso(x, y, 2, .1, tree_order="log")
    with pytest.raises(ValueError, match="terminal_bound"):
        pysiglib.sig_lasso(x, y, 2, .1, terminal_bound="exact")


@pytest.mark.parametrize("order", ["suffix", "energy", "profile", "forward", "outside", "adaptive"])
def test_reordered_tree_on_wide_transformed_paths(order):
    rng = np.random.default_rng(1836)
    raw = rng.normal(size=(84, 7, 12)).cumsum(axis=1)
    raw[:, :, ::3] *= .04
    transformed = pysiglib.transform_path(raw, lead_lag=True, time_aug=True)
    d = transformed.shape[-1]
    variation = abs(np.diff(transformed, axis=1)).max(axis=2).sum(axis=1)
    x = (transformed - transformed[:, :1]) / variation[:, None, None]
    words = [w for k in range(1, 4) for w in product(range(d), repeat=k)]
    design = pysiglib.sig(x, 3) * [factorial(len(w)) for w in words]
    seeds = [(4, 1, 2), (5, 3)]
    y = np.ascontiguousarray(design[:, [words.index(w) for w in seeds]] + .015 * rng.normal(size=(len(x), 2)))
    alpha = .13 * abs(design.T @ (y - y.mean(axis=0))).max(axis=0) / len(x)
    model = pysiglib.sig_lasso(raw, y, 3, alpha, tree_order=order, terminal_bound="primitive",
                              lead_lag=True, time_aug=True, n_jobs=3, initial_words=seeds, tol=1e-9)
    assert np.all(model["converged"]) and model["stats"]["full_transform_calls"] == 0
    assert model["words"] == sorted(model["words"], key=lambda w: (len(w), w))
    cols = [words.index(w) for w in model["words"]]
    np.testing.assert_allclose(model["signatures"], design[:, cols], atol=1e-12)
    prediction = design[:, cols] @ model["coef"] + model["intercept"]
    np.testing.assert_allclose(pysiglib.sig_lasso_predict(raw, model), prediction, atol=1e-11)
    cor = design.T @ (y - prediction) / len(x)
    assert np.all(abs(cor).max(axis=0) <= alpha + 1.1e-9)


@pytest.mark.parametrize("length", [1, 2, 3, 4])
@pytest.mark.parametrize("order,bound", [("lyndon", "projected"), ("outside", "primitive"), ("adaptive", "norm")])
def test_signature_tree_on_short_scalar_paths(length, order, bound):
    rng = np.random.default_rng(91)
    x = rng.normal(size=(40, length, 1)).cumsum(axis=1)
    y = rng.normal(size=len(x))
    model = pysiglib.sig_lasso(x, y, 5, .03, tree_order=order, terminal_bound=bound)
    total = abs(np.diff(x[:, :, 0], axis=1)).sum(axis=1)
    delta = (x[:, -1, 0] - x[:, 0, 0]) / np.where(total, total, 1.)
    design = delta[:, None] ** np.arange(1, 6)
    cols = [len(w) - 1 for w in model["words"]]
    np.testing.assert_allclose(model["signatures"], design[:, cols], atol=1e-12)
    r = y - design[:, cols] @ model["coef"] - model["intercept"]
    assert model["converged"] and np.max(abs(design.T @ r)) / len(y) <= .03 + 1e-8


@pytest.mark.parametrize("order,bound", [
    ("adaptive", "projected"),
    ("prefix", "norm"),
    ("outside", "projected"),
    ("lyndon", "primitive"),
])
def test_exact_degree_matches_dense_kkt(order, bound):
    rng = np.random.default_rng(2026)
    raw = rng.normal(size=(48, 8, 5)).cumsum(axis=1)
    variation = abs(np.diff(raw, axis=1)).max(axis=2).sum(axis=1)
    x = (raw - raw[:, :1]) / variation[:, None, None]
    degree = 3
    all_words = [w for k in range(1, degree + 1) for w in product(range(5), repeat=k)]
    full_design = pysiglib.sig(x, degree) * [factorial(len(w)) for w in all_words]
    deg_cols = [i for i, w in enumerate(all_words) if len(w) == degree]
    deg_words = [all_words[i] for i in deg_cols]
    design = full_design[:, deg_cols]
    y = np.ascontiguousarray(
        design[:, [deg_words.index((0, 2, 4)), deg_words.index((3, 1, 0))]]
        + 0.05 * rng.normal(size=(len(x), 2))
    )
    alpha = 0.25 * abs(design.T @ (y - y.mean(axis=0))).max(axis=0) / len(x)
    model = pysiglib.sig_lasso(
        raw, y, degree, alpha, tree_order=order, terminal_bound=bound,
        exact_degree=True, n_jobs=4, tol=1e-9,
    )
    assert np.all(model["converged"])
    assert model["words"] and all(len(w) == degree for w in model["words"])
    assert model["stats"]["dictionary_size"] == 5 ** degree
    cols = [deg_words.index(w) for w in model["words"]]
    np.testing.assert_allclose(model["signatures"], design[:, cols], atol=1e-12)
    pred = design[:, cols] @ model["coef"] + model["intercept"]
    np.testing.assert_allclose(pysiglib.sig_lasso_predict(raw, model, n_jobs=4), pred, atol=1e-11)
    cor = design.T @ (y - pred) / len(x)
    assert np.all(abs(cor).max(axis=0) <= alpha + 1.1e-9)


def test_predict_compact_channels_parallel_and_memory_limit():
    rng = np.random.default_rng(777)
    x_tr = rng.normal(size=(64, 12, 16)).cumsum(axis=1)
    x_te = rng.normal(size=(600, 12, 16)).cumsum(axis=1)
    # Signal depends only on channels 3, 7, 11 so n_used << d triggers compact channel mapping.
    y = np.column_stack([
        (x_tr[:, -1, 7] - x_tr[:, 0, 7]) - 0.5 * (x_tr[:, -1, 3] - x_tr[:, 0, 3]),
        (x_tr[:, -1, 11] - x_tr[:, 0, 11]) ** 2,
    ])
    model = pysiglib.sig_lasso(
        x_tr, y, 3, 0.08, tree_order="adaptive", terminal_bound="projected",
        n_jobs=4, memory_limit=16 << 20, tol=1e-8,
    )
    assert np.all(model["converged"]) and len(model["words"]) > 0
    pred_1 = pysiglib.sig_lasso_predict(x_te, model, n_jobs=1)
    pred_4 = pysiglib.sig_lasso_predict(x_te, model, n_jobs=4)
    np.testing.assert_allclose(pred_4, pred_1, atol=1e-12)
    bad = x_te[:8].copy()
    bad[3, 5, 0] = np.nan
    with pytest.raises(ValueError):
        pysiglib.sig_lasso_predict(bad, model, n_jobs=2)
