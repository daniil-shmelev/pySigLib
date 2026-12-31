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

from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
import os
import warnings

import numpy as np
import torch

from .._core.param_checks import check_n_jobs, check_type
from ..sig.transform_path import transform_path
from .sig_lasso import _fit_lasso, _predict_linear, _response_shape, _valid_word, _validate_path


def _numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _predict_model(path, model, *, n_jobs, memory_limit):
    return _predict_linear(
        path,
        words=model["words"],
        coef=model["coef"],
        intercept=model["intercept"],
        degree=model["degree"],
        dimension=model["dimension"],
        time_aug=model["time_aug"],
        lead_lag=model["lead_lag"],
        end_time=model["end_time"],
        n_jobs=n_jobs,
        memory_limit=memory_limit,
    )


def _class_labels(values, targets):
    if values.shape[1] == 1:
        labels = values[:, 0]
        if np.all((labels >= 0) & (labels < max(2, targets)) & (labels == np.floor(labels))):
            return labels.astype(np.intp)
    elif values.shape[1] == targets and np.all((values == 0) | (values == 1)) and np.all(values.sum(axis=1) == 1):
        return values.argmax(axis=1)
    return None


def _check_targets(values, loss, name, intercept=False):
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} responses must be finite")
    if loss == "logistic":
        if not np.all((values == 0) | (values == 1)):
            raise ValueError(f"{name} logistic responses must be binary")
        if intercept and np.any(values.min(axis=0) == values.max(axis=0)):
            raise ValueError(f"{name} needs both binary classes in each target for a finite logistic intercept")
    elif loss == "poisson":
        if np.any(values < 0) or not np.all(values == np.floor(values)):
            raise ValueError(f"{name} Poisson responses must be nonnegative counts")
        if intercept and np.any(values.max(axis=0) == 0):
            raise ValueError(f"{name} needs a positive count in each target for a finite Poisson intercept")


def _penalty_grid(alpha, alpha_grid, targets):
    relative = alpha is None and alpha_grid is None
    if alpha is None:
        values = np.geomspace(1.0, 0.001, 13) if relative else _numpy(alpha_grid)
        if values.ndim != 1 or not values.size or values.dtype.kind not in "fiu":
            raise ValueError("alpha_grid must be a nonempty sequence of positive finite scalar penalties")
        values = np.unique(values.astype(np.float64))[::-1]
        grid = np.repeat(values[:, None], targets, axis=1)
    else:
        values = _numpy(alpha)
        if values.ndim == 0:
            values = np.full(targets, values.item())
        if values.shape != (targets,) or values.dtype.kind not in "fiu":
            raise ValueError("alpha must be scalar or have one entry per target")
        grid = np.asarray(values, dtype=np.float64).reshape(1, targets)
    if not np.all(np.isfinite(grid)) or np.any(grid <= 0):
        raise ValueError("Lasso penalties must be positive and finite")
    return grid, relative


def _walk_grid(path, y, degrees, grid, relative, options, record):
    seen = np.zeros((len(degrees), len(grid)), dtype=bool)
    for row in range(len(degrees) - 1, -1, -1):
        degree = degrees[row]
        pending = np.flatnonzero(~seen[row])
        if not len(pending):
            continue
        seeds = tuple(w for w in options["initial_words"] if len(w) <= degree)

        def visit(index, model, scale_degree, available):
            j = int(pending[index])
            passed = bool(_numpy(model["converged"]).all()) and model["stats"]["numerical_failures"] == 0
            first = row
            if passed:
                lowest = max(scale_degree, max(map(len, model["words"]), default=1))
                first = bisect_left(degrees, lowest, hi=row)
            rows = np.flatnonzero(~seen[first:row + 1, j]) + first
            record(j, model, rows, passed, available)
            seen[rows, j] = True

        _fit_lasso(
            path,
            y,
            degree,
            grid[pending],
            **dict(options, initial_words=seeds),
            visit=visit,
            relative=relative,
        )


def _score_sum(path, truth, labels, model, n_jobs, available, metric):
    if available == 0 and model["words"]:
        raise MemoryError("The native memory budget is exhausted before held-out prediction")
    prediction = _predict_model(path, model, n_jobs=n_jobs, memory_limit=available or None)
    prediction = _numpy(prediction).reshape(len(truth), -1)
    if not np.isfinite(prediction).all():
        return np.nan
    loss = model["loss"]
    if metric == "accuracy":
        threshold = {"logistic": 0.0, "poisson": np.log(0.5)}.get(loss, 0.5)
        predicted = prediction.argmax(axis=1) if prediction.shape[1] > 1 else prediction[:, 0] >= threshold
        return int(np.count_nonzero(predicted == labels))
    eta = prediction.astype(np.float64, copy=False)
    truth = truth.astype(np.float64, copy=False)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        if metric == "log_loss":
            values = np.logaddexp(0.0, np.where(truth == 1.0, -eta, eta))
        elif metric == "poisson_deviance":
            positive = truth > 0
            delta = eta[positive] - np.log(truth[positive])
            values = np.empty_like(eta)
            values[positive] = 2.0 * (truth[positive] * (np.expm1(delta) - delta))
            values[~positive] = 2.0 * np.exp(eta[~positive])
        elif metric == "huber":
            error = np.abs(eta - truth)
            clipped = np.minimum(error, 1.0)
            values = clipped * (error - 0.5 * clipped)
        else:
            if loss == "logistic":
                eta = np.exp(-np.logaddexp(0.0, -eta))
            elif loss == "poisson":
                eta = np.exp(eta)
            values = np.square(eta - truth)
        return float(np.sum(values) / eta.shape[1])


def _fold_ids(cv, n, strata):
    if n < 2:
        raise ValueError("Cross-validation requires at least two paths")
    if isinstance(cv, (int, np.integer)) and not isinstance(cv, (bool, np.bool_)):
        if cv < 2:
            raise ValueError("cv must be an integer of at least two")
        folds = min(int(cv), n)
        order = np.random.default_rng(0).permutation(n)
        if strata is not None:
            order = order[np.argsort(strata[order], kind="stable")]
        ids = np.empty(n, dtype=np.intp)
        ids[order] = np.arange(n) % folds
    else:
        ids = _numpy(cv)
        if ids.shape != (n,) or ids.dtype.kind not in "iu" or np.any(ids < 0):
            raise ValueError("cv must be a fold count or one nonnegative integer fold ID per flattened path")
        ids = ids.copy()
    values, sizes = np.unique(ids, return_counts=True)
    if len(values) < 2:
        raise ValueError("cv must contain at least two distinct folds")
    return ids, values, sizes


def cross_validate_lasso(
    path,
    y,
    degrees,
    alpha,
    alpha_grid,
    cv,
    scoring,
    selection_rule,
    max_words,
    options,
):
    if isinstance(degrees, (bool, np.bool_)):
        raise ValueError("degrees must contain integers between 1 and 170")
    if isinstance(degrees, (int, np.integer)):
        degrees = (degrees,)
    try:
        degrees = tuple(degrees)
    except TypeError:
        raise ValueError("degrees must be an integer or a sequence of integers between 1 and 170") from None
    if not degrees or any(
        isinstance(m, (bool, np.bool_)) or not isinstance(m, (int, np.integer)) or not 1 <= m <= 170
        for m in degrees
    ):
        raise ValueError("degrees must contain integers between 1 and 170")
    degrees = sorted(set(map(int, degrees)))

    loss = options["loss"]
    natural = {"squared": "mse", "logistic": "log_loss", "poisson": "poisson_deviance", "huber": "huber"}[loss]
    metrics = tuple(dict.fromkeys(("auto", "mse", "accuracy", natural)))
    if not isinstance(scoring, str) or scoring not in metrics:
        raise ValueError(f"Invalid scoring for {loss} loss. Choose from " + ", ".join(metrics))
    metric = natural if scoring == "auto" else scoring
    batch_shape, n, length, dimension = _validate_path(path, "X")
    if not n or not length:
        raise ValueError("Lasso cross-validation requires nonempty training data")
    single, targets = _response_shape(path, y, batch_shape, n)
    truth = _numpy(y).reshape(n, targets)
    intercept = options["fit_intercept"]
    check_type(intercept, "fit_intercept", bool)
    check_n_jobs(options["n_jobs"])
    _check_targets(truth, loss, "Training", intercept)
    labels = _class_labels(truth, targets)
    if metric == "accuracy" and labels is None:
        raise ValueError("Accuracy requires binary or one-hot responses")
    strata = labels
    if strata is None and intercept and loss in ("logistic", "poisson"):
        _, strata = np.unique(truth > 0, axis=0, return_inverse=True)
        strata = strata.reshape(-1)
    ids, fold_values, sizes = _fold_ids(cv, n, strata)
    if intercept and loss in ("logistic", "poisson"):
        for fold in fold_values:
            _check_targets(truth[ids != fold], loss, f"CV training fold {fold}", True)
    grid, relative = _penalty_grid(alpha, alpha_grid, targets)

    transform = {name: options[name] for name in ("time_aug", "lead_lag", "end_time", "n_jobs")}
    for name in ("time_aug", "lead_lag"):
        check_type(transform[name], name, bool)
    augment = transform["time_aug"] or transform["lead_lag"]
    with torch.no_grad():
        x = transform_path(path, **transform) if augment else (path.detach() if isinstance(path, torch.Tensor) else path)
        y_clean = y.detach() if isinstance(y, torch.Tensor) else y
    xflat = x.reshape(n, *x.shape[-2:])
    yflat = y_clean.reshape(n) if single else y_clean.reshape(n, targets)
    options = dict(
        options,
        time_aug=False,
        lead_lag=False,
        initial_words=tuple(tuple(w) for w in options["initial_words"]),
    )
    if any(not _valid_word(word, degrees[-1], x.shape[-1]) for word in options["initial_words"]):
        raise ValueError("initial_words contains an invalid transformed-channel word")

    shape = (len(degrees), len(grid))
    folds = len(fold_values)
    fold_scores = np.full((folds, *shape), np.nan)
    fold_alphas = np.empty((folds, *shape), dtype=object)
    fold_certified = np.zeros((folds, *shape), dtype=bool)
    keep_stats = options.get("count_bounds") or options.get("return_history")
    fold_diagnostics = np.empty((folds, *shape), dtype=object) if keep_stats else None
    diagnostic_keys = ("degree", "stats", "history", "termination_reason")

    is_cuda = isinstance(path, torch.Tensor) and path.device.type == "cuda"

    def evaluate_fold(index, workers):
        held = ids == fold_values[index]
        if is_cuda:
            held_t = torch.as_tensor(held, device=xflat.device)
            xt, vx, ytrain = xflat[~held_t], xflat[held_t], yflat[~held_t]
        else:
            xt, vx, ytrain = xflat[~held], xflat[held], yflat[~held]
        vy = truth[held]
        vlabels = labels[held] if metric == "accuracy" else None
        count = 0

        def record(j, model, rows, passed, available):
            nonlocal count
            count += 1
            penalty = model["alpha"]
            if not np.isscalar(penalty):
                penalty = tuple(map(float, penalty))
            fold_certified[index, rows, j] = passed
            for row in rows:
                fold_alphas[index, row, j] = penalty
                if fold_diagnostics is not None:
                    fold_diagnostics[index, row, j] = {key: model[key] for key in diagnostic_keys}
            if passed:
                score = _score_sum(vx, vy, vlabels, model, workers, available, metric) / sizes[index]
                fold_scores[index, rows, j] = score

        _walk_grid(xt, ytrain, degrees, grid, relative, dict(options, n_jobs=workers), record)
        return count

    n_jobs_opt = options["n_jobs"]
    cpu_count = os.cpu_count() or 1
    workers = max(1, cpu_count + 1 + n_jobs_opt) if n_jobs_opt < 0 else n_jobs_opt
    parallel = 1 if is_cuda else (min(folds, workers, cpu_count) if workers > 1 and options["memory_limit"] is None else 1)
    fits = 0
    if parallel > 1:
        with ThreadPoolExecutor(parallel) as pool:
            for start in range(0, folds, parallel):
                batch = range(start, min(start + parallel, folds))
                base_w, rem_w = divmod(workers, len(batch))
                futures = [
                    pool.submit(evaluate_fold, i, base_w + (1 if slot < rem_w else 0))
                    for slot, i in enumerate(batch)
                ]
                fits += sum(future.result() for future in futures)
    else:
        fits = sum(evaluate_fold(i, workers) for i in range(folds))

    records, ranked = [], []
    weights = sizes / n
    failures = nonfinite = 0
    for row, degree in enumerate(degrees):
        for j, penalties in enumerate(grid):
            scores = fold_scores[:, row, j]
            status = "ok"
            if not fold_certified[:, row, j].all():
                status = "unconverged"
                failures += 1
            elif not np.isfinite(scores).all():
                status = "nonfinite_score"
                nonfinite += 1
            mean = se = None
            if status == "ok":
                mean = float(weights @ scores)
                deviations = scores - mean
                scale = np.max(np.abs(deviations))
                se = float(scale * np.sqrt(weights @ (deviations / scale) ** 2 / (folds - 1))) if scale else 0.0
                if not np.isfinite(mean) or not np.isfinite(se):
                    status = "nonfinite_score"
                    nonfinite += 1
                    mean = se = None
            penalty = float(penalties[0]) if np.all(penalties == penalties[0]) else tuple(map(float, penalties))
            candidate = dict(
                degree=degree,
                penalty=penalty,
                score=mean,
                standard_error=se,
                status=status,
                fold_scores=[float(v) if np.isfinite(v) else None for v in scores],
                fold_alphas=fold_alphas[:, row, j].tolist(),
                fold_certified=fold_certified[:, row, j].tolist(),
                alpha=None,
                words=None,
                refit_status=None,
            )
            if fold_diagnostics is not None:
                candidate["fold_diagnostics"] = fold_diagnostics[:, row, j].tolist()
                candidate["refit_diagnostics"] = None
            index = len(records)
            records.append(candidate)
            if status == "ok":
                ranked.append((-mean if metric == "accuracy" else mean, row, j, index))
    ranked.sort()

    def refit(row, j, index):
        nonlocal fits
        degree = degrees[row]
        seeds = tuple(w for w in options["initial_words"] if len(w) <= degree)
        fits += 1
        model = None

        def visit(_, result, scale_degree, available):
            nonlocal model
            model = result

        _fit_lasso(
            x,
            y,
            degree,
            grid[j:j + 1],
            **dict(options, initial_words=seeds),
            visit=visit,
            relative=relative,
        )
        candidate = records[index]
        candidate.update(alpha=model["alpha"], words=len(model["words"]))
        if fold_diagnostics is not None:
            candidate["refit_diagnostics"] = {key: model[key] for key in diagnostic_keys}
        if not _numpy(model["converged"]).all() or model["stats"]["numerical_failures"]:
            candidate["refit_status"] = "unconverged"
        elif max_words is not None and len(model["words"]) > max_words:
            candidate["refit_status"] = "over_cap"
        else:
            candidate["refit_status"] = "ok"
            return model
        return None

    best = None
    for cost, row, j, index in ranked:
        best = refit(row, j, index)
        if best is not None:
            selected = minimum = index
            break
    if best is None:
        if failures or any(r["refit_status"] == "unconverged" for r in records):
            raise RuntimeError("No eligible candidate has a certified fit on every fold and the full data")
        if not ranked and nonfinite:
            raise FloatingPointError("No candidate has finite cross-validation scores on every fold")
        raise ValueError(f"No fitted model on the requested grid satisfies max_words={max_words}")

    if selection_rule == "one_se":
        threshold = cost + records[minimum]["standard_error"]
        for candidate_cost, row, j, index in sorted(ranked, key=lambda item: item[1:3]):
            if index == minimum:
                break
            if candidate_cost > threshold or records[index]["refit_status"] is not None:
                continue
            model = refit(row, j, index)
            if model is not None:
                best = model
                selected = index
                break

    failures += sum(r["refit_status"] == "unconverged" for r in records)
    if failures:
        warnings.warn(
            f"{failures} degree/penalty candidates failed certification and were excluded",
            RuntimeWarning,
            stacklevel=3,
        )
    if nonfinite:
        warnings.warn(
            f"{nonfinite} degree/penalty candidates had nonfinite CV scores and were excluded",
            RuntimeWarning,
            stacklevel=3,
        )

    best.update(
        dimension=dimension,
        time_aug=transform["time_aug"],
        lead_lag=transform["lead_lag"],
        end_time=transform["end_time"],
    )
    cv_results = dict(
        scoring=metric,
        score=records[selected]["score"],
        folds=folds,
        fold_ids=ids,
        fold_sizes=sizes,
        candidates=records,
        selection_rule=selection_rule,
        selected_index=selected,
        min_index=minimum,
        native_fits=fits,
        relative_grid=relative,
    )
    return best, cv_results
