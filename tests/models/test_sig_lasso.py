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
import pickle

import numpy as np
import pytest
import torch

import pysiglib
from pysiglib.models import SigLasso, SigLassoCV


@pytest.mark.parametrize("feature_type", ["sig", "log_products"])
def test_response_search_under_memory_limit(feature_type):
    rng = np.random.default_rng(7321)
    paths = rng.normal(size=(96, 8, 5)).cumsum(axis=1)
    targets = np.repeat((paths[:, -1, 0] - paths[:, 0, 0])[:, None], 6, axis=1)
    reference = SigLasso(3, 0.06, feature_type=feature_type, n_jobs=4).fit(paths, targets)
    for limit in (8 << 20, 192 << 10):
        model = SigLasso(3, 0.06, feature_type=feature_type, n_jobs=4, memory_limit=limit).fit(paths, targets)
        assert model.stats_["output_bytes"] <= model.stats_["peak_bytes"] <= limit
        assert np.all(model.converged_) and np.max(model.kkt_violation_) <= 1e-8
        assert model.words_ == reference.words_
        np.testing.assert_allclose(model.coef_, reference.coef_, atol=1e-8)
        np.testing.assert_allclose(model.intercept_, reference.intercept_, atol=1e-8)
        if limit >= reference.stats_["peak_bytes"]:
            assert model.stats_["search_passes"] == reference.stats_["search_passes"]
    with pytest.raises(MemoryError):
        SigLasso(3, 0.06, feature_type=feature_type, n_jobs=4, memory_limit=1024).fit(paths, targets)


@pytest.mark.parametrize("feature_type", ["sig", "log_products"])
@pytest.mark.parametrize("degree,jobs,limit", [(1, 1, None), (2, 4, 8 << 20)])
def test_equal_scores_on_independent_columns(feature_type, degree, jobs, limit):
    dimension = 20
    basis = np.eye(dimension)
    endpoints = np.concatenate((basis, -basis))
    paths = np.stack((np.zeros_like(endpoints), endpoints), axis=1)
    y = endpoints.sum(axis=1)
    alpha = 0.5 / dimension

    with pytest.warns(RuntimeWarning, match="global KKT check"):
        first = SigLasso(
            degree, alpha, feature_type=feature_type, max_iter=1, n_jobs=jobs, memory_limit=limit
        ).fit(paths, y)
    assert not first.converged_
    assert first.words_ == [(j,) for j in range(16)]

    model = SigLasso(
        degree, alpha, feature_type=feature_type, n_jobs=jobs, memory_limit=limit
    ).fit(paths, y)
    assert model.converged_
    assert model.words_ == [(j,) for j in range(dimension)]
    np.testing.assert_allclose(model.coef_, 0.5)


@pytest.mark.parametrize("degree,dimension,targets,jobs", [(2, 3, 2, 2), (4, 3, 2, 2), (6, 2, 1, 1)])
@pytest.mark.parametrize(
    "order,bound",
    [
        ("lyndon", "projected"),
        ("suffix", "norm"),
        ("energy", "norm"),
        ("profile", "primitive"),
        ("forward", "primitive"),
        ("outside", "norm"),
        ("adaptive", "norm"),
    ],
)
def test_signature_tree_against_complete_design(degree, dimension, targets, jobs, order, bound):
    rng = np.random.default_rng(9325)
    paths = rng.normal(size=(180, 10, dimension)).cumsum(axis=1)
    paths[0] = 0.0
    variation = abs(np.diff(paths, axis=1)).max(axis=2).sum(axis=1)
    normalized = paths / np.where(variation, variation, 1.0)[:, None, None]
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
        model = SigLasso(
            degree, 1.0, tree_order=order, terminal_bound=bound, n_jobs=jobs, tol=1e-8
        ).fit(paths, y)
        assert model.words_ == [words[c] for c in cols]
        np.testing.assert_allclose(model.transform(paths), design[:, cols], atol=1e-13)
        np.testing.assert_allclose(model.coef_, np.eye(len(cols)), atol=3e-7)
        assert np.all(model.converged_)
        assert model.stats_["full_transform_calls"] == 0
        np.testing.assert_allclose(
            model.predict(paths),
            design[:, cols] @ model.coef_ + model.intercept_,
            atol=1e-12,
        )


@pytest.mark.parametrize(
    "degree,dimension,jobs,order,limit",
    [
        (5, 24, 4, "outside", None),
        (5, 24, 4, "outside", 8 << 20),
        (6, 2, 1, "suffix", None),
        (8, 2, 2, "lyndon", None),
    ],
)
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
    model = SigLasso(
        degree,
        abs(peaks),
        tree_order=order,
        terminal_bound="projected",
        initial_words=warm,
        n_jobs=jobs,
        memory_limit=limit,
    ).fit(paths, y)
    fitted = model.predict(paths)
    assert np.all(model.converged_) and set(model.words_) == {words[c] for c in cols}
    np.testing.assert_allclose(fitted, y - residual, atol=2e-8)
    assert np.all(np.max(abs(design.T @ (y - fitted) / len(y)), axis=0) <= abs(peaks) + 1e-8)


@pytest.mark.parametrize(
    "order,bound",
    [
        ("prefix", "projected"),
        ("lyndon", "norm"),
        ("lyndon", "projected"),
        ("suffix", "primitive"),
        ("energy", "projected"),
        ("profile", "norm"),
        ("forward", "norm"),
        ("grouped", "primitive"),
        ("outside", "projected"),
        ("balanced", "norm"),
        ("adaptive", "projected"),
    ],
)
@pytest.mark.parametrize("loss", ["squared", "logistic", "poisson", "huber"])
def test_signature_tree_order_dense_kkt(order, bound, loss):
    rng = np.random.default_rng(213)
    paths = rng.normal(size=(64, 8, 3)).cumsum(axis=1).astype(np.float32)
    paths[:8] = paths[:8, -1:, :] * np.linspace(0, 1, 8)[None, :, None]
    paths[8:16, -1] = paths[8:16, 0]
    paths[16] = 0.0
    y = rng.normal(size=64).astype(np.float32)
    if loss == "logistic":
        y = (y > 0).astype(np.float32)
    elif loss == "poisson":
        y = rng.poisson(1.5, len(y)).astype(np.float32)
    alpha = 0.015
    model = SigLasso(
        4,
        alpha,
        loss=loss,
        tree_order=order,
        terminal_bound=bound,
        memory_limit=4 << 20,
        tol=1e-6,
        initial_words=[(2, 2, 0)],
    ).fit(paths, y)
    x = paths.astype(np.float64)
    v = abs(np.diff(x, axis=1)).max(axis=2).sum(axis=1)
    words = [w for k in range(1, 5) for w in product(range(3), repeat=k)]
    design = pysiglib.sig(x / np.where(v, v, 1.0)[:, None, None], 4) * [factorial(len(w)) for w in words]
    cols = [words.index(w) for w in model.words_]
    eta = design[:, cols] @ model.coef_ + model.intercept_
    np.testing.assert_allclose(model.decision_function(paths), eta, atol=2e-6)
    if loss == "logistic":
        residual = y - 1 / (1 + np.exp(-eta))
    elif loss == "poisson":
        residual = y - np.exp(eta)
    elif loss == "huber":
        residual = np.clip(y - eta, -1.0, 1.0)
    else:
        residual = y - eta
    assert model.converged_
    cor = design.T @ residual / len(y)
    assert np.max(abs(cor)) <= alpha + 2e-6
    np.testing.assert_allclose(cor[cols], alpha * np.sign(model.coef_), atol=2e-6)
    assert abs(residual.mean()) <= 2e-6


def test_signature_tree_arguments():
    x = np.ones((3, 2, 1))
    y = np.ones(3)
    for order in ("prefix", "lyndon"):
        model = SigLasso(2, 0.1, tree_order=order).fit(x, y)
        assert model.stats_["terminal_bound"] == "norm"
    with pytest.raises(ValueError, match="tree_order"):
        SigLasso(2, 0.1, tree_order="log").fit(x, y)
    with pytest.raises(ValueError, match="terminal_bound"):
        SigLasso(2, 0.1, terminal_bound="exact").fit(x, y)
    with pytest.raises(ValueError, match="ordinary signatures"):
        SigLasso(2, 0.1, feature_type="log_products", tree_order="lyndon").fit(x, y)
    with pytest.raises(ValueError, match="ordinary signatures"):
        SigLasso(2, 0.1, feature_type="log_products", terminal_bound="projected").fit(x, y)
    with pytest.raises(ValueError, match="exact_degree"):
        SigLasso(2, 0.1, feature_type="log_products", exact_degree=True).fit(x, y)


@pytest.mark.parametrize("order", ["suffix", "energy", "profile", "forward", "outside", "adaptive"])
def test_reordered_tree_on_wide_transformed_paths(order):
    rng = np.random.default_rng(1836)
    raw = rng.normal(size=(84, 7, 12)).cumsum(axis=1)
    raw[:, :, ::3] *= 0.04
    transformed = pysiglib.transform_path(raw, lead_lag=True, time_aug=True)
    d = transformed.shape[-1]
    variation = abs(np.diff(transformed, axis=1)).max(axis=2).sum(axis=1)
    x = (transformed - transformed[:, :1]) / variation[:, None, None]
    words = [w for k in range(1, 4) for w in product(range(d), repeat=k)]
    design = pysiglib.sig(x, 3) * [factorial(len(w)) for w in words]
    seeds = [(4, 1, 2), (5, 3)]
    y = np.ascontiguousarray(design[:, [words.index(w) for w in seeds]] + 0.015 * rng.normal(size=(len(x), 2)))
    alpha = 0.13 * abs(design.T @ (y - y.mean(axis=0))).max(axis=0) / len(x)
    model = SigLasso(
        3,
        alpha,
        tree_order=order,
        terminal_bound="primitive",
        lead_lag=True,
        time_aug=True,
        n_jobs=3,
        initial_words=seeds,
        tol=1e-9,
    ).fit(raw, y)
    assert np.all(model.converged_) and model.stats_["full_transform_calls"] == 0
    assert model.words_ == sorted(model.words_, key=lambda w: (len(w), w))
    cols = [words.index(w) for w in model.words_]
    np.testing.assert_allclose(model.transform(raw), design[:, cols], atol=1e-12)
    prediction = design[:, cols] @ model.coef_ + model.intercept_
    np.testing.assert_allclose(model.predict(raw), prediction, atol=1e-11)
    cor = design.T @ (y - prediction) / len(x)
    assert np.all(abs(cor).max(axis=0) <= alpha + 1.1e-9)


@pytest.mark.parametrize("length", [1, 2, 3, 4])
@pytest.mark.parametrize("order,bound", [("lyndon", "projected"), ("outside", "primitive"), ("adaptive", "norm")])
def test_signature_tree_on_short_scalar_paths(length, order, bound):
    rng = np.random.default_rng(91)
    x = rng.normal(size=(40, length, 1)).cumsum(axis=1)
    y = rng.normal(size=len(x))
    model = SigLasso(5, 0.03, tree_order=order, terminal_bound=bound).fit(x, y)
    total = abs(np.diff(x[:, :, 0], axis=1)).sum(axis=1)
    delta = (x[:, -1, 0] - x[:, 0, 0]) / np.where(total, total, 1.0)
    design = delta[:, None] ** np.arange(1, 6)
    cols = [len(w) - 1 for w in model.words_]
    np.testing.assert_allclose(model.transform(x), design[:, cols], atol=1e-12)
    r = y - design[:, cols] @ model.coef_ - model.intercept_
    assert model.converged_ and np.max(abs(design.T @ r)) / len(y) <= 0.03 + 1e-8


@pytest.mark.parametrize(
    "order,bound",
    [
        ("adaptive", "projected"),
        ("prefix", "norm"),
        ("outside", "projected"),
        ("lyndon", "primitive"),
    ],
)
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
    model = SigLasso(
        degree,
        alpha,
        tree_order=order,
        terminal_bound=bound,
        exact_degree=True,
        n_jobs=4,
        tol=1e-9,
    ).fit(raw, y)
    assert np.all(model.converged_)
    assert model.words_ and all(len(w) == degree for w in model.words_)
    assert model.stats_["dictionary_size"] == 5**degree
    cols = [deg_words.index(w) for w in model.words_]
    np.testing.assert_allclose(model.transform(raw), design[:, cols], atol=1e-12)
    pred = design[:, cols] @ model.coef_ + model.intercept_
    np.testing.assert_allclose(model.predict(raw, n_jobs=4), pred, atol=1e-11)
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
    model = SigLasso(
        3,
        0.08,
        tree_order="adaptive",
        terminal_bound="projected",
        n_jobs=4,
        memory_limit=16 << 20,
        tol=1e-8,
    ).fit(x_tr, y)
    assert np.all(model.converged_) and len(model.words_) > 0
    pred_1 = model.predict(x_te, n_jobs=1)
    pred_4 = model.predict(x_te, n_jobs=4)
    np.testing.assert_allclose(pred_4, pred_1, atol=1e-12)
    bad = x_te[:8].copy()
    bad[3, 5, 0] = np.nan
    with pytest.raises(ValueError):
        model.predict(bad, n_jobs=2)


def test_estimator_params_repr_unfitted_and_refit():
    est = SigLasso()
    assert repr(est) == "SigLasso()"
    params = est.get_params()
    assert params["degree"] == 2 and params["alpha"] == 0.1 and params["feature_type"] == "sig"

    est.set_params(degree=3, alpha=0.05, feature_type="log_products")
    assert est.degree == 3 and est.alpha == 0.05 and est.feature_type == "log_products"
    assert "degree=3" in repr(est) and "feature_type='log_products'" in repr(est)
    # Array-valued alpha must not fail in repr
    vec_est = SigLasso(degree=2, alpha=np.array([0.1, 0.2]))
    assert "alpha=" in repr(vec_est)

    with pytest.raises(ValueError, match="Invalid parameter"):
        est.set_params(unknown_param=1)

    rng = np.random.default_rng(101)
    x = rng.normal(size=(30, 6, 2)).cumsum(axis=1)
    y = (x[:, -1, 0] - x[:, 0, 0]).copy()

    for call in (
        lambda: est.predict(x),
        lambda: est.decision_function(x),
        lambda: est.predict_proba(x),
        lambda: est.transform(x),
        lambda: est.score(x, y),
    ):
        with pytest.raises(RuntimeError, match="not fitted"):
            call()

    est.fit(x, y)
    assert hasattr(est, "factors_") and est.feature_type_ == "log_products"
    assert not hasattr(est, "signatures_") and not hasattr(est, "signatures")

    # Refitting as ordinary signature must clear stale factors_
    est.set_params(feature_type="sig").fit(x, y)
    assert not hasattr(est, "factors_") and est.feature_type_ == "sig"


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("dtype_name", ["float32", "float64"])
def test_prediction_semantics_and_scores_across_losses(backend, dtype_name):
    rng = np.random.default_rng(314)
    np_dtype = np.float32 if dtype_name == "float32" else np.float64
    x_np = rng.normal(size=(64, 7, 2)).cumsum(axis=1).astype(np_dtype)
    signal = (x_np[:, -1, 0] - x_np[:, 0, 0]).astype(np.float64)

    def wrap(arr):
        arr = np.asarray(arr, dtype=np_dtype)
        return torch.from_numpy(arr.copy()) if backend == "torch" else arr

    x = wrap(x_np)

    # Squared & Huber
    for loss in ("squared", "huber"):
        y = wrap(2.0 * signal + 0.5)
        model = SigLasso(2, 0.01, loss=loss).fit(x, y)
        eta = model.decision_function(x)
        pred = model.predict(x)
        assert type(pred) is type(x) and pred.dtype == x.dtype and pred.shape == y.shape
        np.testing.assert_allclose(np.asarray(pred), np.asarray(eta))
        with pytest.raises(ValueError, match="logistic"):
            model.predict_proba(x)
        s = model.score(x, y)
        assert isinstance(s, float) and 0.5 < s <= 1.0

    # Logistic (single-target binary)
    y_bin = wrap((signal > np.median(signal)).astype(np_dtype))
    clf = SigLasso(2, 0.01, loss="logistic").fit(x, y_bin)
    eta = clf.decision_function(x)
    pred = clf.predict(x)
    proba = clf.predict_proba(x)
    assert type(pred) is type(x) and pred.dtype == x.dtype and pred.shape == y_bin.shape
    assert type(proba) is type(x) and proba.dtype == x.dtype and proba.shape == (len(x_np), 2)
    proba_np = np.asarray(proba)
    np.testing.assert_allclose(proba_np.sum(axis=-1), 1.0, atol=1e-6)
    assert np.all((proba_np >= 0.0) & (proba_np <= 1.0))
    np.testing.assert_array_equal(np.asarray(pred), (np.asarray(eta) >= 0).astype(np_dtype))
    acc = clf.score(x, y_bin)
    assert isinstance(acc, float) and acc == pytest.approx(np.mean(np.asarray(pred) == np.asarray(y_bin)))

    # Logistic (multi-target)
    y_multi = wrap(np.column_stack([(signal > 0).astype(np_dtype), (signal <= 0).astype(np_dtype)]))
    mclf = SigLasso(2, 0.01, loss="logistic").fit(x, y_multi)
    mproba = mclf.predict_proba(x)
    assert type(mproba) is type(x) and mproba.dtype == x.dtype and mproba.shape == (len(x_np), 2)
    mscore = mclf.score(x, y_multi)
    assert isinstance(mscore, float) and 0.0 <= mscore <= 1.0

    # Poisson
    counts = rng.poisson(np.exp(0.3 + 0.4 * signal / (np.std(signal) + 1e-6))).astype(np_dtype)
    y_pois = wrap(counts)
    pois = SigLasso(2, 0.02, loss="poisson").fit(x, y_pois)
    eta_p = pois.decision_function(x)
    pred_p = pois.predict(x)
    assert type(pred_p) is type(x) and pred_p.dtype == x.dtype and pred_p.shape == y_pois.shape
    np.testing.assert_allclose(np.asarray(pred_p), np.exp(np.asarray(eta_p)), rtol=1e-6)
    with pytest.raises(ValueError, match="logistic"):
        pois.predict_proba(x)
    d2 = pois.score(x, y_pois)
    assert isinstance(d2, float) and np.isfinite(d2) and d2 <= 1.0


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_transform_batch_shapes_views_and_zero_words(backend):
    rng = np.random.default_rng(555)
    x_np = rng.normal(size=(4, 5, 6, 3)).cumsum(axis=2)
    y_np = (x_np[..., -1, 0] - x_np[..., 0, 0]).copy()

    def wrap(arr):
        return torch.from_numpy(arr.copy()) if backend == "torch" else arr

    x = wrap(x_np)
    y = wrap(y_np)

    # Non-contiguous view + requires_grad on Torch
    if backend == "torch":
        x_in = x.transpose(0, 1).detach().clone().requires_grad_(True)
        y_in = y.transpose(0, 1).detach().clone().requires_grad_(True)
    else:
        x_in = np.swapaxes(x, 0, 1)
        y_in = np.swapaxes(y, 0, 1)

    model = SigLasso(2, 0.02)
    feats = model.fit_transform(x_in, y_in)
    assert type(feats) is type(x) and feats.dtype == x.dtype
    assert feats.shape == (5, 4, len(model.words_))
    if backend == "torch":
        assert not feats.requires_grad
        assert not model.predict(x_in).requires_grad

    # Unbatched single path (length, dim)
    single_x = x[0, 0]
    single_feats = model.transform(single_x)
    single_pred = model.predict(single_x)
    assert single_feats.shape == (len(model.words_),)
    assert single_pred.shape == ()

    # Empty batch
    empty_x = wrap(np.empty((0, 6, 3), dtype=np.float64))
    assert model.transform(empty_x).shape == (0, len(model.words_))
    assert model.predict(empty_x).shape == (0,)

    # Zero selected words (very large alpha)
    null_model = SigLasso(2, 1e6).fit(x, y)
    assert null_model.words_ == []
    assert null_model.transform(x).shape == (4, 5, 0)
    assert null_model.transform(empty_x).shape == (0, 0)
    np.testing.assert_allclose(np.asarray(null_model.predict(x)), float(y_np.mean()), atol=1e-12)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("feature_type", ["sig", "log_products"])
def test_pickle_round_trip(backend, feature_type):
    rng = np.random.default_rng(808)
    x_np = rng.normal(size=(36, 6, 2)).cumsum(axis=1)
    y_np = (x_np[:, -1, 0] - x_np[:, 0, 0]) + 0.2 * (x_np[:, -1, 1] - x_np[:, 0, 1]) ** 2
    x = torch.from_numpy(x_np.copy()) if backend == "torch" else x_np
    y = torch.from_numpy(y_np.copy()) if backend == "torch" else y_np

    for model in (
        SigLasso(2, 0.02, feature_type=feature_type).fit(x, y),
        SigLassoCV([1, 2], feature_type=feature_type, alpha_grid=[0.1, 0.02], cv=3).fit(x, y),
    ):
        restored = pickle.loads(pickle.dumps(model))
        assert restored.words_ == model.words_
        assert restored.degree_ == model.degree_
        np.testing.assert_allclose(np.asarray(restored.predict(x)), np.asarray(model.predict(x)), atol=1e-12)
        np.testing.assert_allclose(np.asarray(restored.transform(x)), np.asarray(model.transform(x)), atol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_tensors_rejected():
    x = torch.randn((8, 5, 2), dtype=torch.float64, device="cuda")
    y = torch.randn((8,), dtype=torch.float64, device="cuda")
    with pytest.raises(ValueError, match="CPU"):
        SigLasso(2, 0.1).fit(x, y)
    model = SigLasso(2, 0.1).fit(x.cpu(), y.cpu())
    with pytest.raises(ValueError, match="CPU"):
        model.predict(x)
    with pytest.raises(ValueError, match="CPU"):
        model.transform(x)
