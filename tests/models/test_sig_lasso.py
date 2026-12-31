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
from pysiglib.models.sig_lasso import _predict_linear


def test_response_search_under_memory_limit():
    rng = np.random.default_rng(7321)
    paths = rng.normal(size=(96, 8, 5)).cumsum(axis=1)
    targets = np.repeat((paths[:, -1, 0] - paths[:, 0, 0])[:, None], 6, axis=1)
    reference = SigLasso(3, 0.06, n_jobs=4).fit(paths, targets)
    for limit in (8 << 20, 192 << 10):
        model = SigLasso(3, 0.06, n_jobs=4, memory_limit=limit).fit(paths, targets)
        assert model.stats_["output_bytes"] <= model.stats_["peak_bytes"] <= limit
        assert np.all(model.converged_) and np.max(model.kkt_violation_) <= 1e-8
        assert model.words_ == reference.words_
        np.testing.assert_allclose(model.coef_, reference.coef_, atol=1e-8)
        np.testing.assert_allclose(model.intercept_, reference.intercept_, atol=1e-8)
        if limit >= reference.stats_["peak_bytes"]:
            assert model.stats_["search_passes"] == reference.stats_["search_passes"]
    with pytest.raises(MemoryError):
        SigLasso(3, 0.06, n_jobs=4, memory_limit=1024).fit(paths, targets)


@pytest.mark.parametrize("degree,jobs,limit", [(1, 1, None), (2, 4, 8 << 20)])
def test_equal_scores_on_independent_columns(degree, jobs, limit):
    dimension = 20
    basis = np.eye(dimension)
    endpoints = np.concatenate((basis, -basis))
    paths = np.stack((np.zeros_like(endpoints), endpoints), axis=1)
    y = endpoints.sum(axis=1)
    alpha = 0.5 / dimension

    with pytest.warns(RuntimeWarning, match="global KKT check"):
        first = SigLasso(
            degree, alpha, max_iter=1, n_jobs=jobs, memory_limit=limit
        ).fit(paths, y)
    assert not first.converged_
    assert first.termination_reason_ == "max_iter"
    assert first.inactive_kkt_violation_bound_ > 0
    assert first.words_ == [(j,) for j in range(16)]

    model = SigLasso(
        degree, alpha, n_jobs=jobs, memory_limit=limit
    ).fit(paths, y)
    assert model.converged_
    assert model.words_ == [(j,) for j in range(dimension)]
    np.testing.assert_allclose(model.coef_, 0.5)


@pytest.mark.parametrize("degree,dimension,targets,jobs", [(2, 3, 2, 2), (4, 3, 2, 2), (6, 2, 1, 1)])
def test_signature_tree_against_complete_design(degree, dimension, targets, jobs):
    rng = np.random.default_rng(9325)
    paths = rng.normal(size=(180, 10, dimension)).cumsum(axis=1)
    paths[0] = 0.0
    variation = abs(np.diff(paths, axis=1)).max(axis=2).sum(axis=1)
    normalized = paths / np.where(variation, variation, 1.0)[:, None, None]
    words = [w for k in range(1, degree + 1) for w in product(range(dimension), repeat=k)]
    design = pysiglib.sig(normalized, degree) * [factorial(len(w)) for w in words]
    # Prescribe one unique violating column in each search.
    centered = design - design.mean(axis=0)
    dual, _, rank, _ = np.linalg.lstsq(centered.T, np.eye(len(words)), rcond=None)
    assert rank == len(words)
    for first in range(0, len(words), targets):
        cols = list(range(first, min(first + targets, len(words))))
        y = np.ascontiguousarray(dual[:, cols] * len(paths) + centered[:, cols])
        model = SigLasso(degree, 1.0, n_jobs=jobs, tol=1e-8).fit(paths, y)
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
    "degree,dimension,jobs,limit",
    [
        (5, 24, 4, None),
        (5, 24, 4, 8 << 20),
        (6, 2, 1, None),
        (8, 2, 2, None),
    ],
)
def test_high_degree_joint_search_with_warm_words(degree, dimension, jobs, limit):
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
        initial_words=warm,
        n_jobs=jobs,
        memory_limit=limit,
    ).fit(paths, y)
    fitted = model.predict(paths)
    assert np.all(model.converged_) and set(model.words_) == {words[c] for c in cols}
    np.testing.assert_allclose(fitted, y - residual, atol=2e-8)
    assert np.all(np.max(abs(design.T @ (y - fitted) / len(y)), axis=0) <= abs(peaks) + 1e-8)


@pytest.mark.parametrize("loss", ["squared", "logistic", "poisson", "huber"])
def test_signature_dense_kkt_losses_float32(loss):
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


def test_signature_search_arguments():
    x = np.ones((3, 2, 1))
    y = np.ones(3)
    model = SigLasso(2, 0.1).fit(x, y)
    assert model.stats_["engine"] == "tree"
    with pytest.raises(TypeError):
        SigLasso(2, 0.1, exact_degree="yes").fit(x, y)
    with pytest.raises(TypeError):
        SigLasso(2, 0.1, count_bounds=1).fit(x, y)
    with pytest.raises(TypeError):
        SigLasso(2, 0.1, return_history="yes").fit(x, y)


def test_reordered_tree_on_wide_transformed_paths():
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
def test_signature_tree_on_short_scalar_paths(length):
    rng = np.random.default_rng(91)
    x = rng.normal(size=(40, length, 1)).cumsum(axis=1)
    y = rng.normal(size=len(x))
    model = SigLasso(5, 0.03).fit(x, y)
    total = abs(np.diff(x[:, :, 0], axis=1)).sum(axis=1)
    delta = (x[:, -1, 0] - x[:, 0, 0]) / np.where(total, total, 1.0)
    design = delta[:, None] ** np.arange(1, 6)
    cols = [len(w) - 1 for w in model.words_]
    np.testing.assert_allclose(model.transform(x), design[:, cols], atol=1e-12)
    r = y - design[:, cols] @ model.coef_ - model.intercept_
    assert model.converged_ and np.max(abs(design.T @ r)) / len(y) <= 0.03 + 1e-8


def test_exact_degree_matches_dense_kkt():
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
    assert params["degree"] == 2 and params["alpha"] == 0.1

    est.set_params(degree=3, alpha=0.05)
    assert est.degree == 3 and est.alpha == 0.05
    assert "degree=3" in repr(est) and "alpha=0.05" in repr(est)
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
    assert est.degree_ == 3 and est.normalization_ == "factorial_variation"
    assert not hasattr(est, "signatures_") and not hasattr(est, "signatures")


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
def test_pickle_round_trip(backend):
    rng = np.random.default_rng(808)
    x_np = rng.normal(size=(36, 6, 2)).cumsum(axis=1)
    y_np = (x_np[:, -1, 0] - x_np[:, 0, 0]) + 0.2 * (x_np[:, -1, 1] - x_np[:, 0, 1]) ** 2
    x = torch.from_numpy(x_np.copy()) if backend == "torch" else x_np
    y = torch.from_numpy(y_np.copy()) if backend == "torch" else y_np

    for model in (
        SigLasso(2, 0.02).fit(x, y),
        SigLassoCV([1, 2], alpha_grid=[0.1, 0.02], cv=3).fit(x, y),
    ):
        restored = pickle.loads(pickle.dumps(model))
        assert restored.words_ == model.words_
        assert restored.degree_ == model.degree_
        np.testing.assert_allclose(np.asarray(restored.predict(x)), np.asarray(model.predict(x)), atol=1e-12)
        np.testing.assert_allclose(np.asarray(restored.transform(x)), np.asarray(model.transform(x)), atol=1e-12)


CUDA_AVAILABLE = pysiglib.BUILT_WITH_CUDA and torch.cuda.is_available()


def test_cpu_bound_checks_on_identical_channels():
    x = np.ones((32, 2, 3))
    x[:, 0, :] = 0
    model = SigLasso(2, 0.2, fit_intercept=False, count_bounds=True).fit(x, np.ones(len(x)))
    stats = model.stats_
    passes = stats["search_passes"]
    assert passes > 0 and model.history_ is None
    # Each screen has one whole check and three singleton checks.
    assert stats["bound_checks_by_degree"] == [4 * passes, 16 * passes]
    assert stats["bound_checks_per_search"] == [20] * passes
    assert stats["group_checks"] == stats["bounds_pruned"] == 0
    assert stats["whole_checks"] == 5 * passes
    assert stats["singleton_checks"] == 15 * passes


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA backend not available")
@pytest.mark.parametrize("samples", [32, 4200])
def test_cuda_bound_checks_exclude_padding(samples):
    d = 17
    x = torch.ones((samples, 2, d), dtype=torch.float64, device="cuda")
    x[:, 0, :] = 0
    y = torch.ones(samples, dtype=x.dtype, device=x.device)
    model = SigLasso(2, 0.2, fit_intercept=False, count_bounds=True).fit(x, y)
    stats = model.stats_
    passes = stats["search_passes"]
    assert passes > 0 and model.history_ is None
    # Every pair survives. The final group contains one valid channel.
    assert stats["singleton_checks"] == passes * (d + d * d)
    assert stats["whole_checks"] == passes * (1 + d)
    assert stats["group_checks"] == 3 * passes * (1 if samples <= 4096 else 1 + d)
    assert stats["bounds_pruned"] == 0
    assert stats["bound_checks_by_degree"] == [0, stats["bound_checks"]]


@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda"])
@pytest.mark.parametrize("targets", [1, 2])
def test_fit_diagnostics(device, targets):
    if device == "cuda" and not CUDA_AVAILABLE:
        pytest.skip("CUDA backend not available")
    rng = np.random.default_rng(228)
    x = rng.normal(size=(80, 6, 17)).cumsum(axis=1)
    y = x[:, -1, :targets] - x[:, 0, :targets]
    if targets == 1:
        y = y[:, 0]
    if device != "numpy":
        x, y = torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)

    model = SigLasso(3, 0.02, n_jobs=2, return_history=True).fit(x, y)
    stats, history = model.stats_, model.history_
    checks = stats["bound_checks"]
    assert checks == stats["group_checks"] + stats["singleton_checks"] + stats["whole_checks"]
    assert checks == sum(stats["bound_checks_by_degree"]) == sum(stats["bound_checks_per_search"])
    assert len(stats["bound_checks_by_degree"]) == model.degree_
    assert len(stats["bound_checks_per_search"]) == stats["search_passes"]
    assert 0 < stats["bounds_pruned"] <= checks
    assert stats["restricted_solves"] == len(history["objective"]) == int(model.n_iter_.sum()) + targets
    assert stats["coordinate_sweeps"] == sum(history["coordinate_sweeps"])
    assert stats["max_coordinate_sweeps"] == max(history["coordinate_sweeps"])
    assert stats["newton_steps"] == 0
    assert stats["peak_working_set_size"] == max(history["working_set_size"])
    assert 0 < stats["peak_search_bytes"] <= stats["peak_bytes"]
    assert 0 < stats["peak_working_set_bytes"] <= stats["peak_bytes"]
    assert 0 < stats["peak_host_bytes"] <= stats["peak_bytes"]
    assert (stats["peak_device_bytes"] > 0) == (device == "cuda")
    assert stats["peak_bytes"] <= stats["peak_host_bytes"] + stats["peak_device_bytes"]
    if targets == 1:
        assert sum(history["bound_checks"]) == checks
        assert history["support_size"][-1] == len(model.words_)
        assert history["objective"][-1] == pytest.approx(float(model.objective_))
        assert model.termination_reason_ == "converged"
    else:
        assert "bound_checks" not in history
        assert model.termination_reason_ == ("converged",) * targets
    errors = (model.intercept_violation_, model.active_kkt_violation_, model.inactive_kkt_violation_bound_)
    if device == "numpy":
        np.testing.assert_allclose(np.maximum.reduce(errors), model.kkt_violation_)
    else:
        torch.testing.assert_close(torch.stack(errors).amax(0), model.kkt_violation_)

    words, coef = model.words_, model.coef_
    model.set_params(return_history=False).fit(x, y)
    assert model.history_ is None
    assert "bound_checks" not in model.stats_
    assert "peak_search_bytes" not in model.stats_
    assert model.words_ == words
    if device == "numpy":
        np.testing.assert_allclose(model.coef_, coef)
    else:
        torch.testing.assert_close(model.coef_, coef)
    assert model.stats_["restricted_solves"] == stats["restricted_solves"]


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA backend not available")
@pytest.mark.parametrize("degree", [5, 17])
def test_cuda_predict_more_than_65535_words(degree):
    words = list(product(range(16), repeat=4)) + [(0,) * degree]
    paths = torch.zeros((1, 2, 16), device="cuda", dtype=torch.float64)
    paths[0, 1, 0] = -1.0
    paths[0, 1, -1] = 0.5
    coef = paths.new_zeros((len(words), 3))
    coef[0, 0] = coef[-2, 1] = coef[-1, 2] = 1.0

    pred = _predict_linear(
        paths, words=words, coef=coef, intercept=paths.new_zeros(3), degree=degree,
        dimension=16, time_aug=False, lead_lag=False, end_time=1.0,
    )
    # On a single unit-variation segment the rescaled features are products of increments.
    torch.testing.assert_close(pred, paths.new_tensor([[1.0, 0.5**4, (-1.0)**degree]]))


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA backend not available")
@pytest.mark.parametrize("length,exact,limit", [(11, False, 512 << 20), (11, True, 8 << 20), (20, False, None)])
def test_cuda_high_degree_dense_certificate(length, exact, limit):
    degree = 7
    rng = np.random.default_rng(1721)
    paths = rng.normal(size=(163, length, 2)).cumsum(axis=1)
    variation = abs(np.diff(paths, axis=1)).max(axis=2).sum(axis=1)
    words = [w for k in range(1, degree + 1) for w in product(range(2), repeat=k)]
    design = pysiglib.sig(paths / variation[:, None, None], degree) * [factorial(len(w)) for w in words]

    # Choose a residual orthogonal to every lower degree and activate a highest-degree word.
    lower = np.column_stack((np.ones(len(paths)), design[:, :-2**degree]))
    basis, _ = np.linalg.qr(lower)
    residual = rng.normal(size=len(paths))
    residual -= basis @ (basis.T @ residual)
    cor = design.T @ residual / len(paths)
    col = abs(cor).argmax()
    assert len(words[col]) == degree
    alpha = abs(cor[col])
    y = residual + design[:, col] * np.sign(cor[col])

    x_gpu = torch.from_numpy(paths).cuda()
    model = SigLasso(degree, alpha, exact_degree=exact, memory_limit=limit).fit(x_gpu, torch.from_numpy(y).cuda())
    fitted = model.predict(x_gpu).cpu().numpy()
    assert bool(model.converged_) and model.words_ == [words[col]]
    np.testing.assert_allclose(fitted, y - residual, atol=2e-8)
    assert abs(design.T @ (y - fitted) / len(y)).max() <= alpha + 1e-8
    if limit:
        assert model.stats_["peak_bytes"] <= limit


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA backend not available")
@pytest.mark.parametrize("loss", ["squared", "logistic", "poisson", "huber"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_parity_across_losses_and_dtypes(loss, dtype):
    rng = np.random.default_rng(202604)
    np_dtype = np.float32 if dtype == torch.float32 else np.float64
    x_np = rng.normal(size=(72, 10, 4)).cumsum(axis=1).astype(np_dtype)
    signal = (x_np[:, -1, 0] - x_np[:, 0, 0]).astype(np.float64)
    if loss == "logistic":
        y_np = (signal > np.median(signal)).astype(np_dtype)
    elif loss == "poisson":
        y_np = rng.poisson(np.exp(0.3 + 0.35 * signal / (np.std(signal) + 1e-6))).astype(np_dtype)
    else:
        y_np = (1.8 * signal - 0.6 * (x_np[:, -1, 1] - x_np[:, 0, 1]) + 0.25).astype(np_dtype)

    x_cpu = torch.from_numpy(x_np.copy())
    y_cpu = torch.from_numpy(y_np.copy())
    x_gpu = x_cpu.cuda()
    y_gpu = y_cpu.cuda()

    tol = 1e-5 if dtype == torch.float32 else 1e-8
    cpu_model = SigLasso(3, 0.02, loss=loss, tol=tol, n_jobs=2).fit(x_cpu, y_cpu)
    gpu_model = SigLasso(3, 0.02, loss=loss, tol=tol).fit(x_gpu, y_gpu)

    assert gpu_model.converged_.device.type == "cuda"
    assert gpu_model.coef_.device.type == "cuda" and gpu_model.coef_.dtype == dtype
    assert gpu_model.intercept_.device.type == "cuda" and gpu_model.intercept_.dtype == dtype
    assert gpu_model.stats_["engine"] == "tree" and gpu_model.stats_["full_transform_calls"] == 0
    assert bool(gpu_model.converged_)
    assert gpu_model.words_ == cpu_model.words_

    atol = 1e-4 if dtype == torch.float32 else 1e-7
    np.testing.assert_allclose(gpu_model.coef_.cpu().numpy(), cpu_model.coef_.numpy(), atol=atol)
    np.testing.assert_allclose(gpu_model.intercept_.cpu().numpy(), cpu_model.intercept_.numpy(), atol=atol)
    np.testing.assert_allclose(gpu_model.objective_.cpu().numpy(), cpu_model.objective_.numpy(), atol=atol)

    pred_gpu = gpu_model.predict(x_gpu)
    eta_gpu = gpu_model.decision_function(x_gpu)
    feats_gpu = gpu_model.transform(x_gpu)
    assert pred_gpu.device.type == "cuda" and pred_gpu.dtype == dtype
    assert eta_gpu.device.type == "cuda" and eta_gpu.dtype == dtype
    assert feats_gpu.device.type == "cuda" and feats_gpu.dtype == dtype
    np.testing.assert_allclose(eta_gpu.cpu().numpy(), cpu_model.decision_function(x_cpu).numpy(), atol=atol)
    np.testing.assert_allclose(feats_gpu.cpu().numpy(), cpu_model.transform(x_cpu).numpy(), atol=atol)
    if loss == "logistic":
        proba_gpu = gpu_model.predict_proba(x_gpu)
        assert proba_gpu.device.type == "cuda" and proba_gpu.dtype == dtype
        np.testing.assert_allclose(proba_gpu.cpu().numpy(), cpu_model.predict_proba(x_cpu).numpy(), atol=atol)
    assert gpu_model.score(x_gpu, y_gpu) == pytest.approx(cpu_model.score(x_cpu, y_cpu), abs=1e-4)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA backend not available")
@pytest.mark.parametrize("degree,dimension,exact_deg", [(1, 6, False), (2, 5, False), (4, 6, False), (4, 6, True), (5, 4, False)])
def test_cuda_parity_degrees_multitarget_and_transforms(degree, dimension, exact_deg):
    rng = np.random.default_rng(7711 + degree * 13 + int(exact_deg))
    x_np = rng.normal(size=(96, 12, dimension)).cumsum(axis=1)
    y_np = np.column_stack([
        (x_np[:, -1, 0] - x_np[:, 0, 0]) + 0.3 * (x_np[:, -1, 1] - x_np[:, 0, 1]) ** 2,
        -0.7 * (x_np[:, -1, 2] - x_np[:, 0, 2]) + 0.2 * rng.normal(size=len(x_np)),
        0.5 * (x_np[:, -1, 0] - x_np[:, 0, 0]) * (x_np[:, -1, 1] - x_np[:, 0, 1]),
    ])
    x_cpu, y_cpu = torch.from_numpy(x_np.copy()), torch.from_numpy(y_np.copy())
    x_gpu, y_gpu = x_cpu.cuda(), y_cpu.cuda()

    ta = (degree == 2)
    ll = (degree == 2)
    cpu_m = SigLasso(degree, 0.04, exact_degree=exact_deg, time_aug=ta, lead_lag=ll, n_jobs=2).fit(x_cpu, y_cpu)
    gpu_m = SigLasso(degree, 0.04, exact_degree=exact_deg, time_aug=ta, lead_lag=ll).fit(x_gpu, y_gpu)

    assert bool(gpu_m.converged_.all())
    assert float(gpu_m.kkt_violation_.max()) <= 1e-8
    np.testing.assert_allclose(gpu_m.objective_.cpu().numpy(), cpu_m.objective_.numpy(), atol=1e-10)
    np.testing.assert_allclose(gpu_m.predict(x_gpu).cpu().numpy(), cpu_m.predict(x_cpu).numpy(), atol=1e-6)
    if not ll:
        assert gpu_m.words_ == cpu_m.words_
        np.testing.assert_allclose(gpu_m.coef_.cpu().numpy(), cpu_m.coef_.numpy(), atol=1e-7)
        np.testing.assert_allclose(gpu_m.intercept_.cpu().numpy(), cpu_m.intercept_.numpy(), atol=1e-7)
        np.testing.assert_allclose(gpu_m.transform(x_gpu).cpu().numpy(), cpu_m.transform(x_cpu).numpy(), atol=1e-10)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA backend not available")
def test_cuda_edge_cases_memory_limit_cv_path_and_device_mismatch():
    from pysiglib.models import sig_lasso_path

    rng = np.random.default_rng(9090)
    x_np = rng.normal(size=(4, 10, 8, 5)).cumsum(axis=2)
    y_np = (x_np[..., -1, 0] - x_np[..., 0, 0]) + 0.25 * (x_np[..., -1, 1] - x_np[..., 0, 1]) ** 2
    x_gpu = torch.from_numpy(x_np.copy()).cuda()
    y_gpu = torch.from_numpy(y_np.copy()).cuda()

    # Non-contiguous view + requires_grad + multi-dim batch + empty batch + single path + zero words
    x_view = x_gpu.transpose(0, 1).detach().clone().requires_grad_(True)
    y_view = y_gpu.transpose(0, 1).detach().clone().requires_grad_(True)
    model = SigLasso(3, 0.02).fit(x_view, y_view)
    feats = model.transform(x_view)
    pred = model.predict(x_view)
    assert feats.device.type == "cuda" and not feats.requires_grad and feats.shape == (10, 4, len(model.words_))
    assert pred.device.type == "cuda" and not pred.requires_grad and pred.shape == (10, 4)
    assert model.predict(x_gpu[0, 0]).shape == ()
    assert model.transform(x_gpu[0, 0]).shape == (len(model.words_),)
    empty_gpu = torch.empty((0, 8, 5), dtype=torch.float64, device="cuda")
    assert model.predict(empty_gpu).shape == (0,)
    assert model.transform(empty_gpu).shape == (0, len(model.words_))

    # Zero selected words & length == 1
    null_m = SigLasso(2, 1e6).fit(x_gpu, y_gpu)
    assert null_m.words_ == [] and null_m.transform(x_gpu).shape == (4, 10, 0)
    len1_x = torch.randn((16, 1, 3), dtype=torch.float64, device="cuda")
    len1_y = torch.randn((16,), dtype=torch.float64, device="cuda")
    m_len1 = SigLasso(3, 0.05).fit(len1_x, len1_y)
    assert m_len1.words_ == [] and bool(m_len1.converged_)

    # Device mismatch errors
    with pytest.raises(ValueError, match="device"):
        SigLasso(2, 0.1).fit(x_gpu, y_gpu.cpu())
    with pytest.raises(ValueError, match="device"):
        model.predict(x_gpu.cpu())
    with pytest.raises(ValueError, match="device"):
        model.transform(x_gpu.cpu())

    # Memory limit & OOM error
    x_flat = x_gpu.reshape(-1, 8, 5)
    y_flat = y_gpu.reshape(-1)
    m_lim = SigLasso(3, 0.02, memory_limit=8 << 20).fit(x_flat, y_flat)
    assert m_lim.stats_["output_bytes"] <= m_lim.stats_["peak_bytes"] <= (8 << 20)
    assert bool(m_lim.converged_)
    with pytest.raises(MemoryError):
        SigLasso(3, 0.02, memory_limit=1024).fit(x_flat, y_flat)

    # sig_lasso_path & SigLassoCV on CUDA vs CPU
    x_cv = torch.from_numpy(rng.normal(size=(60, 8, 3)).cumsum(axis=1)).cuda()
    y_cv = (x_cv[:, -1, 0] - x_cv[:, 0, 0]) + 0.1 * torch.randn(60, dtype=torch.float64, device="cuda")
    path_gpu = sig_lasso_path(x_cv, y_cv, 3, [1.0, 0.3, 0.1, 0.03], relative=True, min_words=2)
    path_cpu = sig_lasso_path(x_cv.cpu(), y_cv.cpu(), 3, [1.0, 0.3, 0.1, 0.03], relative=True, min_words=2)
    assert isinstance(path_gpu, list) and len(path_gpu) == len(path_cpu) >= 1
    for m_gpu, m_cpu in zip(path_gpu, path_cpu):
        assert m_gpu.words_ == m_cpu.words_
        np.testing.assert_allclose(m_gpu.coef_.cpu().numpy(), m_cpu.coef_.numpy(), atol=1e-7)

    cv_gpu = SigLassoCV([1, 2, 3], alpha_grid=[0.1, 0.02], cv=3).fit(x_cv, y_cv)
    cv_cpu = SigLassoCV([1, 2, 3], alpha_grid=[0.1, 0.02], cv=3).fit(x_cv.cpu(), y_cv.cpu())
    assert cv_gpu.degree_ == cv_cpu.degree_
    assert cv_gpu.words_ == cv_cpu.words_
    np.testing.assert_allclose(cv_gpu.predict(x_cv).cpu().numpy(), cv_cpu.predict(x_cv.cpu()).numpy(), atol=1e-7)

    # Pickling round-trip
    restored = pickle.loads(pickle.dumps(cv_gpu))
    np.testing.assert_allclose(restored.predict(x_cv).cpu().numpy(), cv_gpu.predict(x_cv).cpu().numpy(), atol=1e-12)
