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
from pysiglib.models import SigLasso, SigLassoCV, sig_lasso_path


def _product_design(x, degree):
    x = np.array(x, dtype=np.float64, copy=True)
    x -= x[:, :1].copy()
    v = np.abs(np.diff(x, axis=1)).max(axis=2).sum(axis=1)
    x /= np.where(v, v, 1.0)[:, None, None]
    tensor_log = ps.log_sig(x, degree, method=0)
    words = [w for h in range(1, degree + 1) for w in product(range(x.shape[-1]), repeat=h)]
    atoms = {
        w: tensor_log[:, j] * factorial(len(w))
        for j, w in enumerate(words)
        if all(w < w[k:] for k in range(1, len(w)))
    }
    columns = {}

    def extend(parts, weight, values):
        for w, z in atoms.items():
            k = weight + len(w)
            if k > degree or (parts and parts[-1] < w):
                continue
            label = sum(parts + (w,), ())
            columns[label] = values * z
            extend(parts + (w,), k, columns[label])

    extend((), 0, np.ones(len(x)))
    return words, np.column_stack([columns[w] for w in words])


def dense_features(paths, degree, log_products=False):
    if log_products:
        return _product_design(paths, degree)
    x = np.asarray(paths, dtype=np.float64)
    x = x - x[:, :1]
    variation = np.abs(np.diff(x, axis=1)).max(axis=2).sum(axis=1)
    x /= np.where(variation, variation, 1.0)[:, None, None]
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
    raise AssertionError("dense reference did not converge")


def null_residual(y, loss, intercept):
    if loss == "huber":
        location = 0.0
        if intercept:
            lo, hi = np.median(y) - 1.0, np.median(y) + 1.0
            for _ in range(60):
                location = (lo + hi) / 2
                if np.clip(y - location, -1.0, 1.0).sum() > 0:
                    lo = location
                else:
                    hi = location
        return np.clip(y - location, -1.0, 1.0)
    mean = y.mean() if intercept else (0.5 if loss == "logistic" else 1.0)
    return y - mean


def reference_score(y, eta, loss):
    if loss == "logistic":
        p = 1.0 / (1.0 + np.exp(-eta))
        return y - p, -np.where(y == 1, np.log(p), np.log1p(-p)).mean()
    if loss == "poisson":
        mean = np.exp(eta)
        deviance = mean - y + y * (np.log(np.maximum(1.0, y)) - eta)
        return y - mean, 2.0 * deviance.mean()
    error = y - eta
    return np.clip(error, -1.0, 1.0), np.where(abs(error) <= 1.0, 0.5 * error**2, abs(error) - 0.5).mean()


@pytest.mark.parametrize(
    "feature_type,order,intercept",
    [
        ("sig", "prefix", True),
        ("sig", "suffix", False),
        ("sig", "outside", True),
        ("log_products", "prefix", True),
    ],
)
@pytest.mark.parametrize("rule", ["min", "one_se"])
def test_cv_matches_independent_dense_solutions(feature_type, order, intercept, rule):
    rng = np.random.default_rng(725)
    paths = rng.normal(size=(97, 7, 2)).cumsum(axis=1)
    words, design = dense_features(paths, 3, feature_type == "log_products")
    y = design[:, [words.index((0, 1)), words.index((1,))]] * [2.0, -1.5] + [0.4, -0.2]
    y += rng.normal(scale=0.04, size=y.shape)
    ids = rng.permutation(np.repeat([2, 4, 8], [11, 37, 49]))
    penalties = [0.2, 0.035, 0.012, 0.002]
    model = SigLassoCV(
        [3, 1, 3],
        feature_type=feature_type,
        alpha_grid=penalties,
        cv=ids,
        tree_order=order,
        fit_intercept=intercept,
        tol=1e-10,
        selection_rule=rule,
    ).fit(paths, y)
    cv = model.cv_results_
    np.testing.assert_array_equal(cv["fold_ids"], ids)
    np.testing.assert_array_equal(cv["fold_sizes"], [11, 37, 49])
    assert cv["scoring"] == "mse"
    for row in cv["candidates"]:
        degree, alpha = row["degree"], row["penalty"]
        x = design[:, :sum(len(w) <= degree for w in words)]
        scores = []
        for fold in (2, 4, 8):
            test = ids == fold
            beta, b = dense_lasso(x[~test], y[~test], alpha, intercept)
            scores.append(np.mean((x[test] @ beta + b - y[test]) ** 2))
        mean = np.average(scores, weights=cv["fold_sizes"])
        se = np.sqrt(np.average((scores - mean) ** 2, weights=cv["fold_sizes"]) / 2)
        assert row["status"] == "ok"
        np.testing.assert_allclose(row["fold_scores"], scores, atol=2e-9, rtol=0)
        np.testing.assert_array_equal(row["fold_alphas"], [alpha] * 3)
        assert row["score"] == pytest.approx(mean, abs=2e-9)
        assert row["standard_error"] == pytest.approx(se, abs=2e-9)
    rows = cv["candidates"]
    assert [r["degree"] for r in rows] == [1] * 4 + [3] * 4
    best = min(range(len(rows)), key=lambda i: (rows[i]["score"], i))
    expected = (
        best
        if rule == "min"
        else next(
            i
            for i, row in enumerate(rows)
            if row["score"] <= rows[best]["score"] + rows[best]["standard_error"]
        )
    )
    assert cv["min_index"] == best and cv["selected_index"] == expected
    assert model.degree_ == rows[expected]["degree"] and model.alpha_ == rows[expected]["penalty"]
    x = design[:, :sum(len(w) <= model.degree_ for w in words)]
    beta, b = dense_lasso(x, y, model.alpha_, intercept)
    np.testing.assert_allclose(model.predict(paths), x @ beta + b, atol=3e-8, rtol=0)


@pytest.mark.parametrize(
    "loss,metric",
    [
        ("squared", "mse"),
        ("logistic", "log_loss"),
        ("poisson", "poisson_deviance"),
        ("huber", "huber"),
    ],
)
@pytest.mark.parametrize("log", [False, True])
@pytest.mark.parametrize("intercept", [False, True])
def test_relative_cv_calibrates_on_training_folds(loss, metric, log, intercept):
    rng = np.random.default_rng(613)
    paths = rng.normal(size=(61, 7, 2)).cumsum(axis=1)
    words, design = dense_features(paths, 2, log)
    signal = 2.0 * design[:, 0] - design[:, 1] + design[:, words.index((0, 1))]
    if loss == "logistic":
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(-signal))).astype(float)
    elif loss == "poisson":
        y = rng.poisson(np.exp(0.5 + 0.45 * signal)).astype(float)
    else:
        y = signal + 0.1 * rng.normal(size=len(paths))
        if loss == "huber":
            y[::6] += 9.0
    ftype = "log_products" if log else "sig"
    opts = dict(feature_type=ftype, loss=loss, fit_intercept=intercept, tol=1e-9)
    ids = np.arange(len(y)) % 3
    model = SigLassoCV([1, 2], cv=ids, **opts).fit(paths, y)
    cv = model.cv_results_
    assert cv["relative_grid"] and cv["scoring"] == metric
    ratios = np.geomspace(1.0, 0.001, 13)
    for degree in (1, 2):
        x = design[:, :sum(len(w) <= degree for w in words)]
        rows = [row for row in cv["candidates"] if row["degree"] == degree]
        for fold in range(3):
            train = ids != fold
            residual = (
                null_residual(y[train], loss, intercept)
                if loss != "squared"
                else y[train] - (y[train].mean() if intercept else 0.0)
            )
            scale = np.max(np.abs(x[train].T @ residual)) / train.sum()
            np.testing.assert_allclose([row["fold_alphas"][fold] for row in rows], scale * ratios, rtol=3e-12)
            for row, alpha in zip(rows, scale * ratios):
                cold = SigLasso(degree, alpha, **opts).fit(paths[train], y[train])
                active = [words.index(w) for w in cold.words_]
                eta = design[:, active] @ cold.coef_ + cold.intercept_
                if loss == "squared":
                    residual = y[train] - eta[train]
                    score = np.mean((y[~train] - eta[~train]) ** 2)
                else:
                    residual = reference_score(y[train], eta[train], loss)[0]
                    score = reference_score(y[~train], eta[~train], loss)[1]
                assert cold.converged_ and row["fold_certified"][fold]
                assert row["fold_scores"][fold] == pytest.approx(score, abs=4e-8)
                corr = x[train].T @ residual / train.sum()
                assert np.max(np.abs(corr)) <= alpha + 1e-8
                np.testing.assert_allclose(corr[active], alpha * np.sign(cold.coef_), atol=1e-8)
                if intercept:
                    assert abs(residual.mean()) < 1e-8
    selected = cv["candidates"][cv["selected_index"]]
    residual = (
        null_residual(y, loss, intercept)
        if loss != "squared"
        else y - (y.mean() if intercept else 0.0)
    )
    maximum = np.max(np.abs(design[:, :sum(len(w) <= model.degree_ for w in words)].T @ residual)) / len(y)
    assert model.alpha_ == pytest.approx(selected["penalty"] * maximum, rel=3e-12)


@pytest.mark.parametrize("rule", ["min", "one_se"])
def test_cv_enforces_union_budget_after_refit(rule):
    endpoints = np.vstack([np.eye(4), -np.eye(4)])
    x = np.stack((np.zeros_like(endpoints), endpoints), axis=1)
    y = endpoints.copy()
    model = SigLassoCV(1, alpha_grid=[0.1, 1.0], max_words=3, cv=4, selection_rule=rule).fit(x, y)
    assert model.alpha_ == 1.0 and not model.words_
    low = model.cv_results_["candidates"][1]
    assert low["status"] == "ok" and low["refit_status"] == "over_cap" and low["words"] == 4
    with pytest.raises(ValueError, match="fixed degree and alpha select 4"):
        SigLasso(1, 0.1, max_words=3).fit(x, y)
    with pytest.raises(ValueError, match="No fitted model"):
        SigLassoCV(1, alpha_grid=[0.1], max_words=3, cv=3).fit(x, y)


def test_degree_only_reuses_certificates_and_accepts_vector_penalty():
    x = np.zeros((13, 5, 2))
    y = np.arange(26.0).reshape(13, 2).copy()
    alpha = np.array([0.03, 0.012])
    model = SigLassoCV([1, 4, 6], alpha=alpha, cv=3, max_words=0).fit(x, y)
    assert model.degree_ == 1 and model.words_ == []
    assert model.cv_results_["native_fits"] == 4
    np.testing.assert_array_equal(model.alpha_, alpha)
    np.testing.assert_allclose(model.predict(x), np.tile(y.mean(axis=0), (len(x), 1)))
    assert model.cv_results_["candidates"][0]["fold_alphas"] == [tuple(alpha)] * 3
    with pytest.raises(TypeError):
        SigLasso(1, alpha, selection_method="adaptive")
    with pytest.raises(ValueError, match="SigLassoCV"):
        SigLasso(None, alpha, feature_type="log_products").fit(x, y)


def test_relative_grid_with_zero_correlations_and_binary_targets():
    x = np.zeros((9, 5, 2))
    y = (np.arange(9) < 5).astype(float)
    model = SigLassoCV([1, 3], cv=3, max_words=0).fit(x, y)
    cv = model.cv_results_
    assert model.alpha_ == 1.0 and model.degree_ == 1 and cv["scoring"] == "mse"
    assert cv["native_fits"] == 3 * 13 + 1
    for row in cv["candidates"]:
        assert row["fold_alphas"] == [row["penalty"]] * 3
        assert row["score"] == cv["score"]


def test_removed_linear_log_mode_is_rejected(monkeypatch):
    x = np.array([[[0.0], [1.0]], [[0.0], [-1.0]]])
    y = np.array([1.0, -1.0])
    model = SigLasso(2, 0.1, feature_type="log_products").fit(x, y)
    with pytest.raises(ValueError, match="feature_type"):
        SigLasso(2, 0.1, feature_type="log").fit(x, y)

    module = import_module("pysiglib.models.sig_lasso")
    monkeypatch.setitem(module._FEATURE_TYPES, "log_products", 1)
    with pytest.raises(ValueError):
        SigLasso(2, 0.1, feature_type="log_products").fit(x, y)
    with pytest.raises(ValueError):
        SigLassoCV(2, feature_type="log_products", alpha=0.1, cv=2).fit(x, y)
    with pytest.raises(ValueError):
        model.predict(x)


@pytest.mark.parametrize(
    "feature_type,loss,scoring",
    [("sig", "squared", "accuracy"), ("log_products", "logistic", "auto")],
)
def test_torch_cv_with_transforms(feature_type, loss, scoring):
    rng = torch.Generator().manual_seed(719)
    x = torch.cumsum(torch.randn((8, 4, 5, 2), generator=rng, dtype=torch.float32), dim=2)
    labels = torch.arange(32).reshape(8, 4) % 4
    y = torch.nn.functional.one_hot(labels).to(x.dtype)
    model = SigLassoCV(
        [1, 2],
        alpha_grid=[0.2, 0.05],
        cv=3,
        feature_type=feature_type,
        loss=loss,
        scoring=scoring,
        n_jobs=3,
        memory_limit=16 << 20,
        time_aug=True,
        lead_lag=True,
    ).fit(x, y)
    prediction = model.decision_function(x)
    assert prediction.dtype == x.dtype and prediction.shape == y.shape and torch.all(model.converged_)
    assert model.time_aug and model.lead_lag and model.n_channels_in_ == 2
    assert model.cv_results_["scoring"] == ("accuracy" if scoring == "accuracy" else "log_loss")


def test_cv_failures_and_invalid_inputs(monkeypatch):
    endpoints = np.vstack([np.eye(20), -np.eye(20)] * 2)
    x = np.stack((np.zeros_like(endpoints), endpoints), axis=1)
    y = endpoints.sum(axis=1)
    ids = np.arange(len(y)) // 40
    with pytest.warns(RuntimeWarning, match="failed certification"):
        result = SigLassoCV(1, alpha_grid=[1.0, 0.025], cv=ids, max_iter=1).fit(x, y)
    assert result.alpha_ == 1.0 and result.cv_results_["candidates"][1]["status"] == "unconverged"
    with pytest.raises(RuntimeError, match="certified fit"):
        SigLassoCV(1, alpha_grid=[0.025], cv=ids, max_iter=1).fit(x, y)
    with pytest.raises(ValueError, match="degrees"):
        SigLassoCV([True, 2]).fit(x, y)
    for kwargs, match in [
        (dict(alpha_grid=[]), "alpha_grid"),
        (dict(alpha_grid=[0.1, 0]), "positive"),
        (dict(max_words=-1), "max_words"),
        (dict(scoring="rmse"), "scoring"),
        (dict(cv=1), "cv"),
        (dict(cv=np.zeros(len(x), dtype=int)), "distinct"),
        (dict(cv=ids.astype(float)), "fold ID"),
        (dict(loss="unknown"), "loss"),
        (dict(alpha=0.2, alpha_grid=[0.1]), "alpha_grid"),
        (dict(initial_words=[(20,)]), "initial_words"),
        (dict(selection_rule="all"), "selection_rule"),
        (dict(feature_type="hall"), "feature_type"),
        (dict(feature_type="log"), "feature_type"),
    ]:
        with pytest.raises(ValueError, match=match):
            SigLassoCV(1, **kwargs).fit(x, y)
    with pytest.raises(ValueError, match="at least two paths"):
        SigLassoCV(1).fit(x[0], np.asarray(y[0]))
    with pytest.raises(MemoryError):
        SigLassoCV(1, alpha_grid=[0.025], memory_limit=32).fit(x, y)

    native = import_module("pysiglib._pysiglib")
    monkeypatch.setattr(native, "_sig_lasso_grid_loss_mask", lambda: 1)
    with pytest.raises(RuntimeError, match="rebuild"):
        SigLassoCV(1, loss="huber").fit(x, y)
    assert SigLassoCV(1, alpha=1.0).fit(x, y).converged_
    assert SigLasso(1, 1.0, loss="huber").fit(x, y).converged_


def test_cv_shares_native_memory_with_prediction(monkeypatch):
    rng = np.random.default_rng(734)
    x = rng.normal(size=(32, 5, 3))
    y = (x[:, -1, 0] - x[:, 0, 0]).copy()
    selection = import_module("pysiglib.models._lasso_selection")
    orig_predict = selection._predict_model
    budgets = []

    def predict(x, model, *, n_jobs, memory_limit):
        budgets.append(memory_limit)
        return orig_predict(x, model, n_jobs=n_jobs, memory_limit=memory_limit)

    monkeypatch.setattr(selection, "_predict_model", predict)
    limit = 4 * 1024**2
    result = SigLassoCV(2, alpha_grid=[0.5, 0.02], memory_limit=limit, cv=3, n_jobs=2).fit(x, y)
    assert result.words_ and len(budgets) == 6
    assert all(0 < available < limit for available in budgets)


def test_budgeted_grid_visits_each_penalty_once():
    rng = np.random.default_rng(7321)
    x = rng.normal(size=(96, 8, 5)).cumsum(axis=1)
    y = np.repeat((x[:, -1, 0] - x[:, 0, 0])[:, None], 6, axis=1)
    y[:, :3] += 0.4 * (x[:, -1, 1] - x[:, 0, 1])[:, None]
    ratios = np.repeat([[1.1], [0.3], [0.08]], 6, axis=1)
    module = import_module("pysiglib.models.sig_lasso")
    outputs = []
    for limit in (None, 352 << 10):
        rows = []

        def visit(index, model, scale_degree, available):
            assert index == len(rows) and np.all(model["converged"])
            if limit is not None:
                assert model["stats"]["peak_bytes"] <= limit and 0 < available < limit
            rows.append((scale_degree, model["alpha"], model["objective"]))

        module._fit_lasso(
            x,
            y,
            3,
            ratios,
            "sig",
            loss="squared",
            fit_intercept=True,
            tol=1e-8,
            max_iter=1000,
            initial_words=(),
            memory_limit=limit,
            time_aug=False,
            lead_lag=False,
            end_time=1.0,
            n_jobs=4,
            tree_order="outside",
            terminal_bound="projected",
            visit=visit,
            relative=True,
        )
        assert len(rows) == len(ratios)
        outputs.append(rows)
    for reference, limited in zip(*outputs):
        assert limited[0] == reference[0]
        np.testing.assert_allclose(limited[1], reference[1], rtol=1e-12)
        np.testing.assert_allclose(limited[2], reference[2], rtol=1e-8)


@pytest.mark.parametrize("loss", ["logistic", "poisson"])
def test_cv_rejects_invalid_training_folds_and_targets(loss):
    x = np.zeros((8, 3, 1))
    y = np.zeros(8)
    y[0] = 1.0
    with pytest.raises(ValueError, match="CV training fold"):
        SigLassoCV(1, loss=loss, cv=2).fit(x, y)
    with pytest.raises(ValueError, match="Training"):
        SigLassoCV(1, loss=loss, cv=2).fit(x, np.full(8, 0.5))
    model = SigLassoCV(1, loss=loss, cv=2, fit_intercept=False).fit(x, np.zeros(8))
    assert model.words_ == [] and model.intercept_ == 0.0


def test_fixed_huber_null_fit_with_a_large_outlier():
    x = np.zeros((5, 3, 1))
    y = np.array([0.0, 1.0, 2.0, 3.0, 1e60])
    model = SigLasso(1, 0.1, loss="huber", max_words=0).fit(x, y)
    assert model.converged_ and model.intercept_ == pytest.approx(2.0) and not model.words_


def test_extreme_poisson_validation_scores(monkeypatch):
    selection = import_module("pysiglib.models._lasso_selection")
    x = np.stack((np.zeros((10, 1)), np.tile([[-1.0], [1.0]], (5, 1))), axis=1)
    y = np.tile([1.0, 3.0], 5)
    ids = np.arange(10) // 2

    def predict(x, model, **kwargs):
        return np.full(len(x), 1000.0 if model["words"] else -1000.0)

    monkeypatch.setattr(selection, "_predict_model", predict)
    with pytest.warns(RuntimeWarning, match="nonfinite CV scores"):
        model = SigLassoCV(1, loss="poisson", alpha_grid=[2.0, 0.1], cv=ids).fit(x, y)
    assert model.alpha_ == 2.0 and not model.words_
    assert model.cv_results_["score"] == pytest.approx(2.0 * np.mean(y * (np.log(y) + 1000.0) - y))
    assert model.cv_results_["candidates"][1]["status"] == "nonfinite_score"
    with pytest.raises(FloatingPointError, match="finite cross-validation scores"):
        SigLassoCV(1, loss="poisson", alpha_grid=[0.1], cv=ids).fit(x, y)


def test_logistic_certificate_checks_raw_correlations_when_the_centred_bound_is_loose():
    rng = np.random.default_rng(942)
    x = rng.normal(size=(36, 5, 4)).cumsum(axis=1)
    y = (rng.random(36) < 0.3).astype(float)
    alpha, tol = 0.001, 1e-5
    model = SigLasso(3, alpha, loss="logistic", tol=tol).fit(x, y)
    words, design = dense_features(x, 3)
    active = [words.index(w) for w in model.words_]
    eta = design[:, active] @ model.coef_ + model.intercept_
    residual = y - 1.0 / (1.0 + np.exp(-eta))
    corr = design.T @ residual / len(y)
    assert model.converged_ and abs(residual.mean()) <= tol
    assert abs(corr).max() <= alpha + 1e-4 * alpha
    np.testing.assert_allclose(corr[active], alpha * np.sign(model.coef_), rtol=0.0, atol=1e-4 * alpha)


@pytest.mark.parametrize("loss", ["logistic", "poisson", "huber"])
def test_nonlinear_solver_with_dependent_columns(loss):
    rng = np.random.default_rng(237)
    x = rng.normal(size=(96, 6, 3)).cumsum(axis=1)
    x = np.concatenate([x, x[:, :, :1]], axis=2)
    words, design = dense_features(x, 2)
    z = design[:, 0] + design[:, 1] - 2.0 * design[:, words.index((0, 1))]
    if loss == "logistic":
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(-2.0 * z))).astype(float)
    elif loss == "poisson":
        y = rng.poisson(np.exp(0.8 * z)).astype(float)
    else:
        y = 2.0 * z + rng.choice([-1.0, 0.0, 1.0], len(x))
    fit = SigLasso(2, 0.001, loss=loss, tol=1e-9, initial_words=words).fit(x, y)
    active = [words.index(w) for w in fit.words_]
    residual, _ = reference_score(y, fit.intercept_ + design[:, active] @ fit.coef_, loss)
    corr = design.T @ residual / len(y)
    assert fit.converged_ and abs(residual.mean()) < 1e-9
    assert np.max(abs(corr)) <= 0.001 + 1e-9
    np.testing.assert_allclose(corr[active], 0.001 * np.sign(fit.coef_), atol=1e-9)


@pytest.mark.parametrize("relative", [False, True, "target"])
@pytest.mark.parametrize("exact_degree", [False, True])
def test_sig_lasso_path_modes_and_exact_kkt(relative, exact_degree):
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
    model = sig_lasso_path(
        x,
        y,
        3,
        grid,
        relative=relative,
        min_words=2,
        max_words=30,
        tree_order="adaptive",
        terminal_bound="projected",
        exact_degree=exact_degree,
        n_jobs=4,
        tol=1e-8,
    )
    assert isinstance(model, SigLasso)
    assert np.all(model.converged_)
    assert 2 <= len(model.words_) <= 30
    if exact_degree:
        assert all(len(w) == 3 for w in model.words_)
    cols = [words.index(w) for w in model.words_]
    pred = design[:, cols] @ model.coef_ + model.intercept_
    residual = y - pred
    corr = design.T @ residual / len(x)
    # Reconstruct the exact per-target penalty vector used for the selected step.
    if relative is False:
        step_idx = int(np.argmin(np.abs(grid[:, 0] - np.atleast_1d(model.alpha_)[0])))
        penalties = grid[step_idx]
    elif relative is True:
        step_idx = int(np.argmin(np.abs(ratios * max_corr.max() - np.atleast_1d(model.alpha_)[0])))
        penalties = np.full(y.shape[1], ratios[step_idx] * max_corr.max())
    else:
        step_idx = int(np.argmin(np.abs(ratios * max_corr.max() - np.atleast_1d(model.alpha_)[0])))
        penalties = ratios[step_idx] * max_corr
    assert np.all(np.abs(corr).max(axis=0) <= penalties + 1e-6)
    np.testing.assert_allclose(model.predict(x, n_jobs=4), pred, atol=1e-11)


def test_sig_lasso_path_1d_grid_and_log_products():
    rng = np.random.default_rng(616)
    x = rng.normal(size=(40, 6, 3)).cumsum(axis=1)
    y = (x[:, -1, 0] - x[:, 0, 0]) ** 2
    model = sig_lasso_path(
        x, y, 2, [0.8, 0.4, 0.15, 0.05], feature_type="log_products", relative=True, min_words=1, max_words=5
    )
    assert isinstance(model, SigLasso)
    assert model.feature_type_ == "log_products" and hasattr(model, "factors_")
    assert model.converged_ and 1 <= len(model.words_) <= 5
    assert model.predict(x).shape == y.shape
