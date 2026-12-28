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

from math import prod
import warnings

import numpy as np
import torch

from .. import _pysiglib
from .._core.param_checks import check_array, check_dtype, check_n_jobs, check_type
from ..sig.transform_path import transform_path
from ._base import _BaseEstimator


_FEATURE_TYPES = {"sig": 0, "log_products": 5}
_LOSSES = {"squared": 0, "logistic": 1, "poisson": 2, "huber": 3}
_TREE_ORDERS = (
    "prefix", "lyndon", "suffix", "energy", "profile",
    "forward", "grouped", "outside", "balanced", "adaptive",
)
_TERMINAL_BOUNDS = ("norm", "projected", "primitive")
_SIGNATURE_SEARCH = {
    (order, bound): 16 + 4 * i + j
    for i, order in enumerate(_TREE_ORDERS)
    for j, bound in enumerate(_TERMINAL_BOUNDS)
}
_SIGNATURE_SEARCH.update({
    ("prefix", "norm"): 0,
    ("lyndon", "projected"): 2,
    ("prefix", "projected"): 3,
    ("lyndon", "norm"): 4,
})


def _pack_words(words):
    offsets = np.zeros(len(words) + 1, dtype=np.uint64)
    offsets[1:] = np.cumsum([len(word) for word in words], dtype=np.uint64)
    letters = np.array([letter for word in words for letter in word], dtype=np.uint64)
    return letters, offsets


def _valid_word(word, degree, dimension):
    return 1 <= len(word) <= degree and all(
        isinstance(a, (int, np.integer)) and not isinstance(a, (bool, np.bool_)) and 0 <= a < dimension
        for a in word
    )


def _lyndon_factors(word):
    factors = []
    i = 0
    while i < len(word):
        j, k = i + 1, i
        while j < len(word) and word[k] <= word[j]:
            k = k + 1 if word[k] == word[j] else i
            j += 1
        period = j - k
        while i <= k:
            factors.append(word[i:i + period])
            i += period
    return tuple(factors)


def _check_feature_type(feature_type):
    if not isinstance(feature_type, str) or feature_type not in _FEATURE_TYPES:
        raise ValueError("feature_type must be 'sig' or 'log_products'")


def _check_search_options(tree_order, terminal_bound, feature_type="sig", exact_degree=False):
    if not isinstance(tree_order, str) or tree_order not in _TREE_ORDERS:
        raise ValueError("tree_order must be one of " + ", ".join(_TREE_ORDERS))
    if not isinstance(terminal_bound, str) or terminal_bound not in _TERMINAL_BOUNDS:
        raise ValueError("terminal_bound must be one of " + ", ".join(_TERMINAL_BOUNDS))
    check_type(exact_degree, "exact_degree", bool)
    if feature_type != "sig":
        if (tree_order, terminal_bound) != ("prefix", "norm"):
            raise ValueError("tree_order and terminal_bound apply only to ordinary signatures")
        if exact_degree:
            raise ValueError("exact_degree is only supported for ordinary signatures")


def _check_fit_options(loss, max_words):
    if not isinstance(loss, str) or loss not in _LOSSES:
        raise ValueError("loss must be 'squared', 'logistic', 'poisson' or 'huber'")
    if max_words is not None and (
        isinstance(max_words, (bool, np.bool_))
        or not isinstance(max_words, (int, np.integer))
        or max_words < 0
    ):
        raise ValueError("max_words must be a nonnegative integer or None")


def _validate_cpu_path(path, name="X"):
    if isinstance(path, torch.Tensor) and path.device.type != "cpu":
        raise ValueError("SigLasso requires CPU inputs")
    check_array(path, name)
    if path.ndim < 2:
        raise ValueError(f"{name} must have at least rank 2, got rank {path.ndim}.")
    batch_shape = tuple(path.shape[:-2])
    batch_size = prod(batch_shape)
    length = path.shape[-2]
    dimension = path.shape[-1]
    if dimension == 0:
        raise ValueError(f"{name} has 0 channels (dimension). Path dimension must be at least 1.")
    return batch_shape, batch_size, length, dimension


def _response_shape(path, y, batch_shape, batch_size):
    if type(y) is not type(path):
        raise TypeError("y and X must have the same array type")
    check_dtype(y, "y")
    if y.dtype != path.dtype or (isinstance(path, torch.Tensor) and y.device != path.device):
        raise ValueError("y and X must have the same dtype and device")
    shape = tuple(y.shape)
    if shape in (batch_shape, (batch_size,)):
        return True, 1
    if (
        (len(shape) == len(batch_shape) + 1 and shape[:-1] == batch_shape)
        or (len(shape) == 2 and shape[0] == batch_size)
    ) and shape[-1] > 0:
        return False, shape[-1]
    raise ValueError("y shape must match the path sample axes, with an optional target axis")


def _to_numpy_float64(value):
    if isinstance(value, torch.Tensor):
        return value.detach().numpy().astype(np.float64, copy=False)
    return np.asarray(value, dtype=np.float64)


def _fit_lasso(
    path,
    y,
    degree,
    alpha,
    feature_type,
    *,
    loss,
    fit_intercept,
    tol,
    max_iter,
    initial_words,
    memory_limit,
    time_aug,
    lead_lag,
    end_time,
    n_jobs,
    tree_order="prefix",
    terminal_bound="norm",
    visit=None,
    relative=False,
    exact_degree=False,
):
    _check_feature_type(feature_type)
    _check_search_options(tree_order, terminal_bound, feature_type=feature_type, exact_degree=exact_degree)
    if not isinstance(loss, str) or loss not in _LOSSES:
        raise ValueError("loss must be 'squared', 'logistic', 'poisson' or 'huber'")
    for name, value in (("degree", degree), ("max_iter", max_iter)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 0 < value < 2**31:
            raise ValueError(name + " must be a positive integer below 2**31")
    degree = int(degree)
    max_iter = int(max_iter)
    if degree > 170:
        raise ValueError("degree must be at most 170 because factorial weights must fit in float64")
    if memory_limit is not None and (
        isinstance(memory_limit, (bool, np.bool_))
        or not isinstance(memory_limit, (int, np.integer))
        or not 0 <= memory_limit < 2**64
    ):
        raise ValueError("memory_limit must be a nonnegative integer or None")
    if memory_limit == 0:
        raise MemoryError("memory_limit must allow the native fitting workspace")
    for name, value in (("fit_intercept", fit_intercept), ("time_aug", time_aug), ("lead_lag", lead_lag)):
        check_type(value, name, bool)
    check_n_jobs(n_jobs)
    if not np.isfinite(end_time):
        raise ValueError("end_time must be finite")
    if any(isinstance(value, torch.Tensor) and value.device.type != "cpu" for value in (path, y, alpha)):
        raise ValueError("SigLasso requires CPU inputs")

    batch_shape, batch_size, length, dimension = _validate_cpu_path(path, "X")
    if not batch_size or length < 1:
        raise ValueError("SigLasso requires at least one sample and one path point")
    single, targets = _response_shape(path, y, batch_shape, batch_size)
    aug_dim = dimension * (2 if lead_lag else 1) + int(time_aug)

    if isinstance(alpha, torch.Tensor):
        alpha = alpha.detach().numpy()
    alphas = np.asarray(alpha, dtype=np.float64)
    if visit is None:
        if alphas.ndim == 0:
            alphas = np.full(targets, alphas.item(), dtype=np.float64)
        shape_valid = alphas.shape == (targets,)
    else:
        if alphas.ndim == 1 and len(alphas) > 0:
            alphas = np.repeat(alphas[:, None], targets, axis=1)
        shape_valid = alphas.ndim == 2 and alphas.shape[1] == targets and len(alphas) > 0
    if not shape_valid or not np.all(np.isfinite(alphas)) or np.any(alphas <= 0):
        raise ValueError("alpha must be positive, finite and scalar or have one entry per target")
    alphas = np.ascontiguousarray(alphas, dtype=np.float64)

    words = []
    for word in initial_words:
        if not _valid_word(word, degree, aug_dim) or (exact_degree and len(word) != degree):
            raise ValueError("initial_words contains an invalid transformed-channel word")
        words.append(tuple(int(a) for a in word))
    words = sorted(set(words), key=lambda word: (len(word), word))
    letters, offsets = _pack_words(words)

    is_f32 = path.dtype in (np.float32, torch.float32)
    if tol is None:
        tol = 1e-5 if is_f32 else 1e-8
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")

    native_mode = (
        _SIGNATURE_SEARCH[tree_order, terminal_bound]
        if feature_type == "sig"
        else _FEATURE_TYPES[feature_type]
    )
    if exact_degree:
        native_mode |= 0x100

    dictionary_size = aug_dim**degree if exact_degree else sum(aug_dim**k for k in range(1, degree + 1))

    def finalize(raw, penalties):
        passed = raw["converged"].astype(bool)
        updates = raw["n_iter"]
        if visit is None and not passed.all():
            warnings.warn(
                "Lasso fit did not pass the global KKT check. Inspect n_iter_ and kkt_violation_.",
                RuntimeWarning,
                stacklevel=4,
            )
        stats = raw["stats"]
        if stats["engine"] != 3 or stats["full_transform_calls"]:
            raise RuntimeError("The CPU library did not use branch and bound")
        stats["engine"] = "tree"
        stats["dictionary_size"] = dictionary_size
        if feature_type == "sig":
            stats["tree_order"] = tree_order
            stats["terminal_bound"] = terminal_bound
        if isinstance(path, torch.Tensor):
            passed = torch.as_tensor(passed, device=path.device)
            updates = torch.as_tensor(updates.astype(np.int64), device=path.device)
        penalty = float(penalties[0]) if np.all(penalties == penalties[0]) else penalties.copy()
        model = dict(
            words=raw["words"],
            coef=raw["coef"],
            intercept=raw["intercept"][0] if single else raw["intercept"],
            objective=raw["objective"][0] if single else raw["objective"],
            dual_gap=(raw["dual_gap"][0] if single else raw["dual_gap"]) if loss == "squared" else None,
            loss=loss,
            kkt_violation=raw["kkt_violation"][0] if single else raw["kkt_violation"],
            converged=passed[0] if single else passed,
            n_iter=updates[0] if single else updates,
            stats=stats,
            alpha=penalty,
            feature_type=feature_type,
            degree=degree,
            dimension=dimension,
            time_aug=time_aug,
            lead_lag=lead_lag,
            end_time=float(end_time),
            normalization="factorial_variation_per_factor" if feature_type == "log_products" else "factorial_variation",
        )
        if feature_type == "log_products":
            model["factors"] = [_lyndon_factors(word) for word in raw["words"]]
        return model

    with torch.no_grad():
        transformed = (
            transform_path(path, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)
            if (time_aug or lead_lag)
            else path
        )
        response = y.detach() if isinstance(y, torch.Tensor) else y
        if visit is None:
            raw = _pysiglib._sig_lasso_fit(
                transformed,
                response,
                alphas,
                letters,
                offsets,
                degree,
                targets,
                single,
                list(batch_shape),
                native_mode,
                _LOSSES[loss],
                fit_intercept,
                float(tol),
                max_iter,
                int(memory_limit or 0),
                n_jobs,
                0,
                None,
                False,
            )
            return finalize(raw, alphas)

        rel_int = int(relative) if isinstance(relative, (bool, int, np.integer)) else (2 if relative == "target" else 0)

        def visit_wrapper(index, raw, scale, scale_degree, available):
            return bool(visit(index, finalize(raw, alphas[index] * scale), scale_degree, available))

        _pysiglib._sig_lasso_fit(
            transformed,
            response,
            alphas,
            letters,
            offsets,
            degree,
            targets,
            single,
            list(batch_shape),
            native_mode,
            _LOSSES[loss],
            fit_intercept,
            float(tol),
            max_iter,
            int(memory_limit or 0),
            n_jobs,
            rel_int,
            visit_wrapper,
            False,
        )
        return None


def _predict_linear(
    path,
    *,
    words,
    coef,
    intercept,
    degree,
    dimension,
    feature_type,
    time_aug,
    lead_lag,
    end_time,
    n_jobs=1,
    memory_limit=None,
):
    check_n_jobs(n_jobs)
    if memory_limit is not None and (
        isinstance(memory_limit, (bool, np.bool_))
        or not isinstance(memory_limit, (int, np.integer))
        or not 0 < memory_limit < 2**64
    ):
        raise ValueError("memory_limit must be a positive integer or None")
    if feature_type not in _FEATURE_TYPES:
        raise ValueError("Unsupported Lasso model feature_type")
    if any(isinstance(value, torch.Tensor) and value.device.type != "cpu" for value in (path, coef, intercept)):
        raise ValueError("SigLasso prediction supports CPU arrays only")

    batch_shape, batch_size, length, path_dim = _validate_cpu_path(path, "X")
    if type(path) is not type(coef) or path.dtype != coef.dtype or path_dim != dimension:
        raise ValueError("Paths must match the model array type, dtype and channel dimension")
    if isinstance(degree, (bool, np.bool_)) or not isinstance(degree, (int, np.integer)) or not 1 <= degree <= 170:
        raise ValueError("Invalid model degree")
    if coef.ndim not in (1, 2) or coef.shape[0] != len(words) or (coef.ndim == 2 and coef.shape[1] == 0):
        raise ValueError("Invalid model coefficient shape")

    aug_dim = path_dim * (2 if lead_lag else 1) + int(time_aug)
    for word in words:
        if not _valid_word(word, degree, aug_dim):
            raise ValueError("Invalid model feature word")
    if not length:
        raise ValueError("Paths must contain at least one point")

    single = coef.ndim == 1
    targets = 1 if single else coef.shape[1]
    intercept_shape = tuple(np.shape(intercept))
    if intercept_shape != (targets,) and (targets != 1 or intercept_shape != ()):
        raise ValueError("Invalid model intercept shape")
    finite_intercept = (
        bool(torch.isfinite(intercept).all())
        if isinstance(intercept, torch.Tensor)
        else bool(np.isfinite(intercept).all())
    )
    if not finite_intercept:
        raise ValueError("Model intercept must be finite")

    if not batch_size or not words:
        finite_path = (
            bool(torch.isfinite(path).all())
            if isinstance(path, torch.Tensor)
            else bool(np.isfinite(path).all())
        )
        if not finite_path:
            raise ValueError("X must contain only finite values")
        out_shape = (*batch_shape,) if single else (*batch_shape, targets)
        if isinstance(path, np.ndarray):
            output = np.empty(out_shape, dtype=path.dtype)
            if batch_size:
                b = np.asarray(intercept, dtype=path.dtype)
                output[...] = b.reshape(()) if single else b
        else:
            output = torch.empty(out_shape, dtype=path.dtype, device="cpu")
            if batch_size:
                b = torch.as_tensor(intercept, dtype=path.dtype, device="cpu").detach()
                output.copy_(b.reshape(()) if single else b)
        return output

    letters, offsets = _pack_words(words)
    selected_degree = max((len(w) for w in words), default=1)
    with torch.no_grad():
        transformed = (
            transform_path(path, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)
            if (time_aug or lead_lag)
            else path
        )
        if isinstance(path, np.ndarray):
            intercept_arr = np.ascontiguousarray(np.atleast_1d(np.asarray(intercept, dtype=path.dtype)))
        else:
            intercept_arr = torch.as_tensor(intercept, dtype=path.dtype, device="cpu").detach().reshape(-1).contiguous()
        return _pysiglib._sig_lasso_predict(
            transformed,
            coef,
            intercept_arr,
            letters,
            offsets,
            selected_degree,
            single,
            _FEATURE_TYPES[feature_type],
            int(memory_limit or 0),
            n_jobs,
        )


def _sigmoid(eta):
    if isinstance(eta, torch.Tensor):
        return torch.sigmoid(eta)
    with np.errstate(over="ignore"):
        pos = eta >= 0
        one = np.asarray(1, dtype=eta.dtype)
        zero = np.asarray(0, dtype=eta.dtype)
        p = np.empty_like(eta)
        z_pos = np.exp(np.where(pos, -eta, zero))
        z_neg = np.exp(np.where(pos, zero, eta))
        p[pos] = one / (one + z_pos[pos])
        p[~pos] = z_neg[~pos] / (one + z_neg[~pos])
    return p


class _BaseSigLasso(_BaseEstimator):
    """Shared prediction, transformation, and scoring methods for signature Lasso estimators."""

    def _apply_fit_result(self, result):
        self.words_ = result["words"]
        self.coef_ = result["coef"]
        self.intercept_ = result["intercept"]
        self.objective_ = result["objective"]
        self.dual_gap_ = result["dual_gap"]
        self.kkt_violation_ = result["kkt_violation"]
        self.converged_ = result["converged"]
        self.n_iter_ = result["n_iter"]
        self.stats_ = result["stats"]
        self.alpha_ = result["alpha"]
        self.degree_ = result["degree"]
        self.n_channels_in_ = result["dimension"]
        self.feature_type_ = result["feature_type"]
        self.loss_ = result["loss"]
        self.normalization_ = result["normalization"]
        self._time_aug_ = result["time_aug"]
        self._lead_lag_ = result["lead_lag"]
        self._end_time_ = result["end_time"]
        if "factors" in result:
            self.factors_ = result["factors"]
        elif hasattr(self, "factors_"):
            del self.factors_

    def decision_function(self, X, *, n_jobs=None, memory_limit=None):
        """Evaluate the linear predictor ``intercept_ + Phi(X) @ coef_`` on CPU paths.

        Preserves the input array type (NumPy or CPU Torch), dtype, and leading batch
        dimensions. Computation uses only the selected words and is independent of any
        autograd graph.

        :param X: Input paths of shape ``(*batch, length, dimension)``.
        :type X: numpy.ndarray | torch.Tensor
        :param n_jobs: Number of CPU threads. Defaults to ``self.n_jobs``.
        :type n_jobs: int | None
        :param memory_limit: Optional native workspace limit in bytes for prediction.
        :type memory_limit: int | None
        :return: Linear predictor of shape ``(*batch,)`` or ``(*batch, n_targets)``.
        :rtype: numpy.ndarray | torch.Tensor
        """
        self._check_is_fitted()
        workers = self.n_jobs if n_jobs is None else n_jobs
        return _predict_linear(
            X,
            words=self.words_,
            coef=self.coef_,
            intercept=self.intercept_,
            degree=self.degree_,
            dimension=self.n_channels_in_,
            feature_type=self.feature_type_,
            time_aug=self._time_aug_,
            lead_lag=self._lead_lag_,
            end_time=self._end_time_,
            n_jobs=workers,
            memory_limit=memory_limit,
        )

    def predict(self, X, *, n_jobs=None, memory_limit=None):
        """Predict on CPU paths on the response scale.

        Returns the linear predictor for ``"squared"`` and ``"huber"`` losses,
        ``exp(eta)`` for ``"poisson"``, and binary ``{0, 1}`` class predictions
        ``(eta >= 0)`` for ``"logistic"``. Use :meth:`decision_function` for the
        raw linear predictor across all losses.

        :param X: Input paths of shape ``(*batch, length, dimension)``.
        :type X: numpy.ndarray | torch.Tensor
        :param n_jobs: Number of CPU threads. Defaults to ``self.n_jobs``.
        :type n_jobs: int | None
        :param memory_limit: Optional native workspace limit in bytes for prediction.
        :type memory_limit: int | None
        :return: Predictions of shape ``(*batch,)`` or ``(*batch, n_targets)``.
        :rtype: numpy.ndarray | torch.Tensor
        """
        eta = self.decision_function(X, n_jobs=n_jobs, memory_limit=memory_limit)
        if self.loss_ == "logistic":
            if isinstance(eta, torch.Tensor):
                return (eta >= 0).to(dtype=eta.dtype)
            return (eta >= 0).astype(eta.dtype)
        if self.loss_ == "poisson":
            return torch.exp(eta) if isinstance(eta, torch.Tensor) else np.exp(eta)
        return eta

    def predict_proba(self, X, *, n_jobs=None, memory_limit=None):
        """Predict class probabilities for models fitted with ``loss="logistic"``.

        For single-target binary models, returns shape ``(*batch, 2)`` containing
        ``[P(y = 0 | X), P(y = 1 | X)]``. For multi-target binary models, returns
        shape ``(*batch, n_targets)`` containing ``P(y_k = 1 | X)`` per target.

        :param X: Input paths of shape ``(*batch, length, dimension)``.
        :type X: numpy.ndarray | torch.Tensor
        :param n_jobs: Number of CPU threads. Defaults to ``self.n_jobs``.
        :type n_jobs: int | None
        :param memory_limit: Optional native workspace limit in bytes for prediction.
        :type memory_limit: int | None
        :return: Predicted probabilities matching input array type and dtype.
        :rtype: numpy.ndarray | torch.Tensor
        """
        self._check_is_fitted()
        if self.loss_ != "logistic":
            raise ValueError("predict_proba is only available when loss='logistic'")
        eta = self.decision_function(X, n_jobs=n_jobs, memory_limit=memory_limit)
        p = _sigmoid(eta)
        if self.coef_.ndim == 1:
            if isinstance(p, torch.Tensor):
                return torch.stack((1 - p, p), dim=-1)
            one = np.asarray(1, dtype=p.dtype)
            return np.stack((one - p, p), axis=-1)
        return p

    def transform(self, X, *, n_jobs=None, memory_limit=None):
        """Evaluate the selected uncentred normalized features on CPU paths.

        Computes only the words in :attr:`words_` using the fitted feature convention
        and path transforms.

        :param X: Input paths of shape ``(*batch, length, dimension)``.
        :type X: numpy.ndarray | torch.Tensor
        :param n_jobs: Number of CPU threads. Defaults to ``self.n_jobs``.
        :type n_jobs: int | None
        :param memory_limit: Optional native workspace limit in bytes.
        :type memory_limit: int | None
        :return: Feature matrix of shape ``(*batch, len(words_))``.
        :rtype: numpy.ndarray | torch.Tensor
        """
        self._check_is_fitted()
        workers = self.n_jobs if n_jobs is None else n_jobs
        check_n_jobs(workers)
        if memory_limit is not None and (
            isinstance(memory_limit, (bool, np.bool_))
            or not isinstance(memory_limit, (int, np.integer))
            or not 0 < memory_limit < 2**64
        ):
            raise ValueError("memory_limit must be a positive integer or None")
        batch_shape, _, length, path_dim = _validate_cpu_path(X, "X")
        if type(X) is not type(self.coef_) or X.dtype != self.coef_.dtype or path_dim != self.n_channels_in_:
            raise ValueError("Paths must match the model array type, dtype and channel dimension")
        if not length:
            raise ValueError("Paths must contain at least one point")

        n_words = len(self.words_)
        if n_words == 0:
            finite_path = (
                bool(torch.isfinite(X).all())
                if isinstance(X, torch.Tensor)
                else bool(np.isfinite(X).all())
            )
            if not finite_path:
                raise ValueError("X must contain only finite values")
            out_shape = (*batch_shape, 0)
            if isinstance(X, np.ndarray):
                return np.empty(out_shape, dtype=X.dtype)
            return torch.empty(out_shape, dtype=X.dtype, device="cpu")

        if isinstance(self.coef_, torch.Tensor):
            eye = torch.eye(n_words, dtype=self.coef_.dtype, device="cpu")
            zeros = torch.zeros(n_words, dtype=self.coef_.dtype, device="cpu")
        else:
            eye = np.eye(n_words, dtype=self.coef_.dtype)
            zeros = np.zeros(n_words, dtype=self.coef_.dtype)
        return _predict_linear(
            X,
            words=self.words_,
            coef=eye,
            intercept=zeros,
            degree=self.degree_,
            dimension=self.n_channels_in_,
            feature_type=self.feature_type_,
            time_aug=self._time_aug_,
            lead_lag=self._lead_lag_,
            end_time=self._end_time_,
            n_jobs=workers,
            memory_limit=memory_limit,
        )

    def fit_transform(self, X, y):
        """Fit the model on ``(X, y)`` and return the selected feature matrix for ``X``.

        :param X: Training paths of shape ``(*batch, length, dimension)``.
        :type X: numpy.ndarray | torch.Tensor
        :param y: Training responses matching the path sample axes.
        :type y: numpy.ndarray | torch.Tensor
        :return: Feature matrix of shape ``(*batch, len(words_))``.
        :rtype: numpy.ndarray | torch.Tensor
        """
        return self.fit(X, y).transform(X)

    def score(self, X, y, *, n_jobs=None, memory_limit=None):
        """Return a scalar goodness-of-fit score on ``(X, y)``.

        Computes the coefficient of determination :math:`R^2` for ``"squared"`` and
        ``"huber"`` losses, classification accuracy for ``"logistic"``, and the
        Poisson :math:`D^2` deviance score for ``"poisson"``.

        :param X: Evaluation paths of shape ``(*batch, length, dimension)``.
        :type X: numpy.ndarray | torch.Tensor
        :param y: True responses matching ``X`` and the fitted target count.
        :type y: numpy.ndarray | torch.Tensor
        :param n_jobs: Number of CPU threads. Defaults to ``self.n_jobs``.
        :type n_jobs: int | None
        :param memory_limit: Optional native workspace limit in bytes.
        :type memory_limit: int | None
        :return: Evaluation score (higher is better).
        :rtype: float
        """
        self._check_is_fitted()
        if isinstance(y, torch.Tensor) and y.device.type != "cpu":
            raise ValueError("SigLasso requires CPU inputs")
        batch_shape, batch_size, _, _ = _validate_cpu_path(X, "X")
        if batch_size == 0:
            raise ValueError("score requires at least one sample")
        single, targets = _response_shape(X, y, batch_shape, batch_size)
        expected_single = self.coef_.ndim == 1
        expected_targets = 1 if expected_single else self.coef_.shape[1]
        if targets != expected_targets or single != expected_single:
            raise ValueError("y target shape does not match the fitted model")

        eta = self.decision_function(X, n_jobs=n_jobs, memory_limit=memory_limit)
        y_np = _to_numpy_float64(y).reshape(batch_size, targets)
        eta_np = _to_numpy_float64(eta).reshape(batch_size, targets)
        if not np.all(np.isfinite(y_np)):
            raise ValueError("y must contain only finite values")

        if self.loss_ == "logistic":
            if targets > 1 and np.all((y_np == 0) | (y_np == 1)) and np.all(y_np.sum(axis=1) == 1):
                return float(np.mean(eta_np.argmax(axis=1) == y_np.argmax(axis=1)))
            return float(np.mean((eta_np >= 0) == y_np))

        if self.loss_ == "poisson":
            if np.any(y_np < 0):
                raise ValueError("Poisson score requires nonnegative responses")
            scores = []
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                for t in range(targets):
                    yt = y_np[:, t]
                    et = eta_np[:, t]
                    pos = yt > 0
                    dev_terms = np.empty_like(et)
                    if np.any(pos):
                        delta = et[pos] - np.log(yt[pos])
                        dev_terms[pos] = 2.0 * yt[pos] * (np.expm1(delta) - delta)
                    dev_terms[~pos] = 2.0 * np.exp(et[~pos])
                    d_model = float(np.sum(dev_terms))
                    y_mean = float(np.mean(yt))
                    if y_mean == 0.0:
                        d_null = 0.0
                    else:
                        d_null = float(2.0 * np.sum(yt[pos] * np.log(yt[pos] / y_mean)))
                    if d_null == 0.0:
                        scores.append(1.0 if d_model == 0.0 else 0.0)
                    else:
                        scores.append(1.0 - d_model / d_null)
            return float(np.mean(scores))

        # squared and huber: uniform-average R^2 across targets
        scores = []
        for t in range(targets):
            yt = y_np[:, t]
            et = eta_np[:, t]
            ss_res = float(np.sum((yt - et) ** 2))
            ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
            if ss_tot == 0.0:
                scores.append(1.0 if ss_res == 0.0 else 0.0)
            else:
                scores.append(1.0 - ss_res / ss_tot)
        return float(np.mean(scores))


class SigLasso(_BaseSigLasso):
    r"""Sparse linear estimator on normalized signature or Lyndon log-signature features on CPU.

    Minimises the mean loss at ``intercept + Phi(X) @ coef`` plus ``alpha * ||coef||_1``
    using an exact branch-and-bound working-set search over the feature tree without
    materializing the full truncated signature.

    Select ordinary signature coordinates with ``feature_type="sig"`` or monomials in
    Lyndon log-signature coordinates with ``feature_type="log_products"``. Each coordinate
    (or Lyndon factor) of degree ``k`` is scaled by ``k! / V**k`` after path transforms,
    where ``V`` is the sum of the infinity norms of the increments. Constant paths have
    zero features. Columns are centred only when fitting an intercept.

    Supports squared error (with factor 1/2), binary logistic, Poisson count, and
    unit-threshold Huber losses via ``loss="squared"|"logistic"|"poisson"|"huber"``.
    Accepts NumPy arrays and CPU Torch tensors in ``float32`` or ``float64``.

    :param degree: Maximum word degree (between 1 and 170).
    :type degree: int
    :param alpha: Positive L1 penalty (scalar or 1D array with one entry per target).
    :type alpha: float | numpy.ndarray | torch.Tensor
    :param feature_type: Feature dictionary, ``"sig"`` or ``"log_products"``.
    :type feature_type: str
    :param loss: Loss function, ``"squared"``, ``"logistic"``, ``"poisson"``, or ``"huber"``.
    :type loss: str
    :param fit_intercept: Whether to fit an unpenalised intercept.
    :type fit_intercept: bool
    :param tol: Optimality tolerance. Defaults to ``1e-5`` for float32 and ``1e-8`` for float64.
    :type tol: float | None
    :param max_iter: Maximum number of working-set updates per target.
    :type max_iter: int
    :param initial_words: Optional sequence of transformed-channel words seeding the working set.
    :type initial_words: Sequence[tuple[int, ...]]
    :param memory_limit: Optional native workspace and output budget in bytes.
    :type memory_limit: int | None
    :param time_aug: Whether to apply time augmentation before feature extraction.
    :type time_aug: bool
    :param lead_lag: Whether to apply the lead-lag transform before feature extraction.
    :type lead_lag: bool
    :param end_time: End time for time augmentation.
    :type end_time: float
    :param n_jobs: Number of CPU threads (``1`` serial, ``-1`` all available).
    :type n_jobs: int
    :param tree_order: Search tree ordering for ``feature_type="sig"``: ``"prefix"``, ``"lyndon"``,
        ``"suffix"``, ``"energy"``, ``"profile"``, ``"forward"``, ``"grouped"``, ``"outside"``,
        ``"balanced"``, or ``"adaptive"``.
    :type tree_order: str
    :param terminal_bound: Terminal screening bound for ``feature_type="sig"``:
        ``"norm"``, ``"projected"``, or ``"primitive"``.
    :type terminal_bound: str
    :param max_words: Optional upper bound on the union support size; exceeding it raises ``ValueError``.
    :type max_words: int | None
    :param exact_degree: If True (with ``feature_type="sig"``), restrict selection to words of length
        exactly ``degree``.
    :type exact_degree: bool
    """

    def __init__(
        self,
        degree=2,
        alpha=0.1,
        *,
        feature_type="sig",
        loss="squared",
        fit_intercept=True,
        tol=None,
        max_iter=1000,
        initial_words=(),
        memory_limit=None,
        time_aug=False,
        lead_lag=False,
        end_time=1.0,
        n_jobs=1,
        tree_order="prefix",
        terminal_bound="norm",
        max_words=None,
        exact_degree=False,
    ):
        self.degree = degree
        self.alpha = alpha
        self.feature_type = feature_type
        self.loss = loss
        self.fit_intercept = fit_intercept
        self.tol = tol
        self.max_iter = max_iter
        self.initial_words = initial_words
        self.memory_limit = memory_limit
        self.time_aug = time_aug
        self.lead_lag = lead_lag
        self.end_time = end_time
        self.n_jobs = n_jobs
        self.tree_order = tree_order
        self.terminal_bound = terminal_bound
        self.max_words = max_words
        self.exact_degree = exact_degree

    def fit(self, X, y):
        """Fit the signature Lasso model on CPU paths ``X`` and responses ``y``.

        :param X: Training paths of shape ``(*batch, length, dimension)``.
        :type X: numpy.ndarray | torch.Tensor
        :param y: Training responses of shape ``batch`` or ``(*batch, n_targets)``.
        :type y: numpy.ndarray | torch.Tensor
        :return: Fitted estimator instance.
        :rtype: SigLasso
        """
        _check_feature_type(self.feature_type)
        _check_fit_options(self.loss, self.max_words)
        _check_search_options(
            self.tree_order,
            self.terminal_bound,
            feature_type=self.feature_type,
            exact_degree=self.exact_degree,
        )
        if self.degree is None or self.alpha is None:
            raise ValueError("A fixed fit requires degree and alpha. Use SigLassoCV to select them.")
        result = _fit_lasso(
            X,
            y,
            self.degree,
            self.alpha,
            self.feature_type,
            loss=self.loss,
            fit_intercept=self.fit_intercept,
            tol=self.tol,
            max_iter=self.max_iter,
            initial_words=self.initial_words,
            memory_limit=self.memory_limit,
            time_aug=self.time_aug,
            lead_lag=self.lead_lag,
            end_time=self.end_time,
            n_jobs=self.n_jobs,
            tree_order=self.tree_order,
            terminal_bound=self.terminal_bound,
            exact_degree=self.exact_degree,
        )
        if self.max_words is not None and len(result["words"]) > self.max_words:
            raise ValueError(
                f"The fixed degree and alpha select {len(result['words'])} words, "
                f"exceeding max_words={self.max_words}"
            )
        self._apply_fit_result(result)
        return self


class SigLassoCV(_BaseSigLasso):
    r"""Signature Lasso estimator with K-fold cross-validation over degree and penalty.

    Evaluates all candidate degrees and penalties on every held-out fold along
    decreasing, warm-started regularisation paths using branch-and-bound feature
    search, then refits the selected model on the full training dataset.

    Supply a fixed scalar or per-target ``alpha`` to tune only the degree, or a
    1D ``alpha_grid`` of absolute scalar penalties. When both are ``None``, a
    default 13-point log-spaced ratio grid from ``1.0`` to ``0.001`` is scaled
    on each training fold (and on the full refit) by the maximum null-residual
    correlation across words and targets.

    :param degrees: Single degree or sequence of candidate degrees (between 1 and 170).
    :type degrees: int | Sequence[int]
    :param feature_type: Feature dictionary, ``"sig"`` or ``"log_products"``.
    :type feature_type: str
    :param alpha: Optional fixed positive penalty (scalar or per-target) to tune degree only.
    :type alpha: float | numpy.ndarray | torch.Tensor | None
    :param alpha_grid: Optional 1D sequence of positive scalar penalties.
    :type alpha_grid: Sequence[float] | numpy.ndarray | torch.Tensor | None
    :param cv: Number of deterministic shuffled folds (default 5) or 1D array of nonnegative
        integer fold IDs, one per flattened path.
    :type cv: int | numpy.ndarray | torch.Tensor
    :param scoring: Validation metric: ``"auto"`` (natural metric for ``loss``), ``"mse"``,
        ``"accuracy"``, or the natural metric name (``"log_loss"``, ``"poisson_deviance"``,
        ``"huber"``).
    :type scoring: str
    :param selection_rule: ``"min"`` for the best mean score, or ``"one_se"`` for the smallest
        degree and strongest penalty within one standard error of the best eligible score.
    :type selection_rule: str
    :param max_words: Optional cap on the union support size of the final full-data refit.
    :type max_words: int | None
    :param loss: Loss function, ``"squared"``, ``"logistic"``, ``"poisson"``, or ``"huber"``.
    :type loss: str
    :param fit_intercept: Whether to fit an unpenalised intercept.
    :type fit_intercept: bool
    :param tol: Optimality tolerance. Defaults to ``1e-5`` for float32 and ``1e-8`` for float64.
    :type tol: float | None
    :param max_iter: Maximum number of working-set updates per target.
    :type max_iter: int
    :param initial_words: Optional sequence of transformed-channel words seeding the working set.
    :type initial_words: Sequence[tuple[int, ...]]
    :param memory_limit: Optional native workspace and output budget in bytes.
    :type memory_limit: int | None
    :param time_aug: Whether to apply time augmentation before feature extraction.
    :type time_aug: bool
    :param lead_lag: Whether to apply the lead-lag transform before feature extraction.
    :type lead_lag: bool
    :param end_time: End time for time augmentation.
    :type end_time: float
    :param n_jobs: Number of CPU threads (``1`` serial, ``-1`` all available).
    :type n_jobs: int
    :param tree_order: Search tree ordering for ``feature_type="sig"``.
    :type tree_order: str
    :param terminal_bound: Terminal screening bound for ``feature_type="sig"``.
    :type terminal_bound: str
    """

    def __init__(
        self,
        degrees=(1, 2, 3),
        *,
        feature_type="sig",
        alpha=None,
        alpha_grid=None,
        cv=5,
        scoring="auto",
        selection_rule="min",
        max_words=None,
        loss="squared",
        fit_intercept=True,
        tol=None,
        max_iter=1000,
        initial_words=(),
        memory_limit=None,
        time_aug=False,
        lead_lag=False,
        end_time=1.0,
        n_jobs=1,
        tree_order="prefix",
        terminal_bound="norm",
    ):
        self.degrees = degrees
        self.feature_type = feature_type
        self.alpha = alpha
        self.alpha_grid = alpha_grid
        self.cv = cv
        self.scoring = scoring
        self.selection_rule = selection_rule
        self.max_words = max_words
        self.loss = loss
        self.fit_intercept = fit_intercept
        self.tol = tol
        self.max_iter = max_iter
        self.initial_words = initial_words
        self.memory_limit = memory_limit
        self.time_aug = time_aug
        self.lead_lag = lead_lag
        self.end_time = end_time
        self.n_jobs = n_jobs
        self.tree_order = tree_order
        self.terminal_bound = terminal_bound

    def fit(self, X, y):
        """Select degree and penalty by K-fold cross-validation and refit on all data.

        Populates the fitted attributes shared with :class:`SigLasso` as well as
        :attr:`cv_results_`.

        :param X: Training paths of shape ``(*batch, length, dimension)``.
        :type X: numpy.ndarray | torch.Tensor
        :param y: Training responses of shape ``batch`` or ``(*batch, n_targets)``.
        :type y: numpy.ndarray | torch.Tensor
        :return: Fitted estimator instance.
        :rtype: SigLassoCV
        """
        _check_feature_type(self.feature_type)
        _check_fit_options(self.loss, self.max_words)
        _check_search_options(self.tree_order, self.terminal_bound, feature_type=self.feature_type)
        if not isinstance(self.selection_rule, str) or self.selection_rule not in ("min", "one_se"):
            raise ValueError("selection_rule must be 'min' or 'one_se'")
        if self.alpha is not None and self.alpha_grid is not None:
            raise ValueError("Supply only one of alpha and alpha_grid")
        if not (_pysiglib._sig_lasso_grid_loss_mask() & (1 << _LOSSES[self.loss])):
            raise RuntimeError(
                f"Cross-validation for {self.loss} loss requires a newer CPU library. Please rebuild pysiglib."
            )

        from ._lasso_selection import cross_validate_lasso

        options = dict(
            loss=self.loss,
            fit_intercept=self.fit_intercept,
            tol=self.tol,
            max_iter=self.max_iter,
            initial_words=self.initial_words,
            memory_limit=self.memory_limit,
            time_aug=self.time_aug,
            lead_lag=self.lead_lag,
            end_time=self.end_time,
            n_jobs=self.n_jobs,
            tree_order=self.tree_order,
            terminal_bound=self.terminal_bound,
        )
        best, cv_results = cross_validate_lasso(
            X,
            y,
            self.degrees,
            self.feature_type,
            self.alpha,
            self.alpha_grid,
            self.cv,
            self.scoring,
            self.selection_rule,
            self.max_words,
            options,
        )
        self._apply_fit_result(best)
        self.cv_results_ = cv_results
        return self


def sig_lasso_path(
    X,
    y,
    degree,
    alpha_grid,
    *,
    feature_type="sig",
    relative=False,
    min_words=None,
    max_words=None,
    loss="squared",
    fit_intercept=True,
    tol=None,
    max_iter=1000,
    initial_words=(),
    memory_limit=None,
    time_aug=False,
    lead_lag=False,
    end_time=1.0,
    n_jobs=1,
    tree_order="prefix",
    terminal_bound="norm",
    exact_degree=False,
):
    """Select a sparse signature Lasso estimator by walking a warm-started penalty grid.

    Evaluates ``alpha_grid`` (shape ``(n_steps,)`` or ``(n_steps, n_targets)``) in a
    single native branch-and-bound session, warm-starting each step from the previous fit
    and stopping early once the union support reaches ``min_words`` or before it exceeds
    ``max_words``.

    Set ``relative=True`` to scale the grid by the global null-residual correlation
    maximum, or ``relative="target"`` for per-target scaling. Returns a fitted
    :class:`SigLasso` estimator corresponding to the selected step.

    :param X: Training paths of shape ``(*batch, length, dimension)``.
    :type X: numpy.ndarray | torch.Tensor
    :param y: Training responses of shape ``batch`` or ``(*batch, n_targets)``.
    :type y: numpy.ndarray | torch.Tensor
    :param degree: Maximum word degree (between 1 and 170).
    :type degree: int
    :param alpha_grid: Decreasing penalty grid of shape ``(n_steps,)`` or ``(n_steps, n_targets)``.
    :type alpha_grid: Sequence[float] | numpy.ndarray | torch.Tensor
    :param feature_type: Feature dictionary, ``"sig"`` or ``"log_products"``.
    :type feature_type: str
    :param relative: ``False`` for absolute penalties, ``True`` for global null-correlation scaling,
        or ``"target"`` for per-target scaling.
    :type relative: bool | str
    :param min_words: Optional target minimum union support size to stop early once reached.
    :type min_words: int | None
    :param max_words: Optional maximum union support size; stops before exceeding it.
    :type max_words: int | None
    :param loss: Loss function, ``"squared"``, ``"logistic"``, ``"poisson"``, or ``"huber"``.
    :type loss: str
    :param fit_intercept: Whether to fit an unpenalised intercept.
    :type fit_intercept: bool
    :param tol: Optimality tolerance.
    :type tol: float | None
    :param max_iter: Maximum number of working-set updates per target.
    :type max_iter: int
    :param initial_words: Optional transformed-channel words seeding the working set.
    :type initial_words: Sequence[tuple[int, ...]]
    :param memory_limit: Optional native workspace and output budget in bytes.
    :type memory_limit: int | None
    :param time_aug: Whether to apply time augmentation.
    :type time_aug: bool
    :param lead_lag: Whether to apply the lead-lag transform.
    :type lead_lag: bool
    :param end_time: End time for time augmentation.
    :type end_time: float
    :param n_jobs: Number of CPU threads.
    :type n_jobs: int
    :param tree_order: Search tree ordering for ``feature_type="sig"``.
    :type tree_order: str
    :param terminal_bound: Terminal screening bound for ``feature_type="sig"``.
    :type terminal_bound: str
    :param exact_degree: If True (with ``feature_type="sig"``), restrict selection to words of
        length exactly ``degree``.
    :type exact_degree: bool
    :return: Fitted :class:`SigLasso` estimator at the selected grid step.
    :rtype: SigLasso
    """
    _check_feature_type(feature_type)
    _check_search_options(tree_order, terminal_bound, feature_type=feature_type, exact_degree=exact_degree)
    _check_fit_options(loss, max_words)
    if min_words is not None and (
        isinstance(min_words, (bool, np.bool_))
        or not isinstance(min_words, (int, np.integer))
        or min_words < 0
    ):
        raise ValueError("min_words must be a nonnegative integer or None")
    if isinstance(relative, bool):
        rel_mode = 1 if relative else 0
    elif relative == "target":
        rel_mode = 2
    else:
        raise ValueError("relative must be a bool or 'target'")

    best = None

    def _visit(index, model, scale_degree, available):
        nonlocal best
        n_w = len(model["words"])
        if max_words is not None and n_w > max_words:
            if best is None:
                best = model
            return True
        best = model
        if min_words is not None and n_w >= min_words:
            return True
        return False

    _fit_lasso(
        X,
        y,
        degree,
        alpha_grid,
        feature_type,
        tree_order=tree_order,
        terminal_bound=terminal_bound,
        loss=loss,
        fit_intercept=fit_intercept,
        tol=tol,
        max_iter=max_iter,
        initial_words=initial_words,
        memory_limit=memory_limit,
        time_aug=time_aug,
        lead_lag=lead_lag,
        end_time=end_time,
        n_jobs=n_jobs,
        visit=_visit,
        relative=rel_mode,
        exact_degree=exact_degree,
    )

    estimator = SigLasso(
        degree=int(degree),
        alpha=best["alpha"],
        feature_type=feature_type,
        loss=loss,
        fit_intercept=fit_intercept,
        tol=tol,
        max_iter=max_iter,
        initial_words=initial_words,
        memory_limit=memory_limit,
        time_aug=time_aug,
        lead_lag=lead_lag,
        end_time=end_time,
        n_jobs=n_jobs,
        tree_order=tree_order,
        terminal_bound=terminal_bound,
        max_words=max_words,
        exact_degree=exact_degree,
    )
    estimator._apply_fit_result(best)
    return estimator
