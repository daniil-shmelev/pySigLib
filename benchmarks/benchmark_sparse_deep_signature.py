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

"""Time one cold-start high-penalty ordinary signature Lasso fit.

Example: python benchmarks/benchmark_sparse_deep_signature.py parity 4 8 0.9 prefix run.json
"""

import argparse
import json
from math import comb, factorial
from pathlib import Path
from time import perf_counter

import numpy as np
import pysiglib


def problem(case, d, m, data, threshold_word):
    if case == "arabic":
        if data is None:
            raise ValueError("Supply the prepared Arabic split with --data")
        with np.load(data) as split:
            x, y = split["train"].copy(), split["response"][:, 0].copy()
        if d != x.shape[-1] or m < 2:
            raise ValueError("Use the full Arabic channel count and degree >= 2")
        v = abs(np.diff(x, axis=1)).max(axis=2).sum(axis=1)
        normalized = x / np.where(v > 0, v, 1.)[:, None, None]
        centered = y - y.mean()
        if threshold_word:
            word = tuple(int(j) for j in threshold_word.split(","))
            column = pysiglib.sig_coef(normalized, [word]).ravel() * factorial(len(word))
            amax = abs(centered @ column) / len(y)
        else:
            low = pysiglib.sig(normalized, 2)
            low[:, d:] *= 2
            amax = max(abs(centered @ low)) / len(y)
            for _ in range(20):
                check = pysiglib.sig_lasso(x, y, m, amax * (1 + 1e-7), n_jobs=8, tol=1e-10)
                if not check["words"]:
                    break
                corr = abs(centered @ check["signatures"]) / len(y)
                if corr.max() <= amax:
                    raise ValueError("Threshold calibration failed to advance")
                amax = corr.max()
                print("Threshold witness", check["words"][corr.argmax()], flush=True)
            else:
                raise ValueError("Threshold calibration did not terminate")
        return x, y, amax, []
    if case == "parity":
        if d > m or d < 2 or m > 12:
            raise ValueError("Parity requires 2 <= channels <= degree <= 12")
        word = tuple(j % d for j in range(m))
        if word == word[::-1]:
            raise ValueError("The two chronological orders must differ")
        signs = 1. - 2. * ((np.arange(2**m)[:, None] >> np.arange(m)) & 1)
        steps = np.zeros((len(signs), m, d))
        steps[:, np.arange(m), word] = signs
        inc = np.concatenate((steps, steps[:, ::-1]))
        y = np.concatenate((signs.prod(axis=1), -signs.prod(axis=1)))
        copies = max(1, 512 // len(y))
        x = np.zeros((len(y) * copies, m + 1, d))
        x[:, 1:] = np.tile(inc.cumsum(axis=1), (copies, 1, 1))
        # Only the two chronological words contain every sign at degree <= m.
        return x, np.tile(y, copies).copy(), factorial(m) / (2 * m**m), [word, word[::-1]]
    if case == "cosine":
        if d != 2 or m < 2 or m % 2 or m >= 64:
            raise ValueError("Use two channels and an even degree below 64")
        theta = 2 * np.pi * np.arange(128) / 128
        u = np.cos(theta)
        x = np.zeros((len(u), 3, 2))
        x[:, 1, 0], x[:, 1, 1] = u, 1.
        x[:, 2, :] = (1. + u)[:, None]
        word = (0,) * (m // 2) + (1,) * (m // 2)
        # The m-th harmonic extracts the leading coefficient in u, times 2**(-m).
        return x, np.cos(m * theta), comb(m, m // 2) / 4**m, [word]
    rng = np.random.default_rng(7201)
    x = np.zeros((128, 13, d))
    x[:, 1:] = rng.normal(size=(128, 12, d)).cumsum(axis=1)
    word = tuple(j % d for j in range(m))
    column = np.asarray(pysiglib.sig_coef(x, [word])).reshape(-1)
    variation = abs(np.diff(x, axis=1)).max(axis=2).sum(axis=1)
    y = column * factorial(m) / variation**m
    y = np.ascontiguousarray((y - y.mean()) / y.std())
    # Block the independent full-dictionary calibration over training samples.
    sizes = [d**j for j in range(1, m + 1)]
    width = sum(sizes)
    if width > 1000000:
        raise ValueError("Gaussian calibration is limited to one million features")
    weights = np.repeat([float(factorial(j)) for j in range(1, m + 1)], sizes)
    correlations = np.zeros(width)
    for k in range(0, len(x), 8):
        xn = x[k:k+8] / variation[k:k+8, None, None]
        correlations += (y[k:k+8] - y.mean()) @ pysiglib.sig(xn, m)
    return x, y, max(abs(correlations * weights)) / len(x), [word]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["parity", "cosine", "gaussian", "arabic"])
    parser.add_argument("dimension", type=int)
    parser.add_argument("degree", type=int)
    parser.add_argument("ratio", type=float)
    parser.add_argument("order", choices=["outside", "prefix"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, help="Prepared Arabic train/response NPZ")
    parser.add_argument("--threshold-word", help="Arabic threshold witness, comma-separated channel indices")
    args = parser.parse_args()
    d, m = args.dimension, args.degree
    x, y, amax, planted = problem(args.case, d, m, args.data, args.threshold_word)
    alpha = args.ratio * amax
    tol = max(1e-12, min(1e-9, alpha * 1e-5))
    start = perf_counter()
    fit = pysiglib.sig_lasso(x, y, m, alpha, tree_order=args.order, n_jobs=8, tol=tol, max_iter=3000)
    seconds = perf_counter() - start
    words = [tuple(w) for w in fit['words']]
    if args.case == "arabic":
        # Certify the observed lower bound against the full search tree.
        check = pysiglib.sig_lasso(x, y, m, amax * (1 + 1e-7), n_jobs=8,
                                   tree_order=args.order, tol=1e-10)
        if check["words"] or not np.all(check["converged"]):
            raise ValueError("The supplied threshold did not certify the zero model")
    if words:
        v = abs(np.diff(x, axis=1)).max(axis=2).sum(axis=1)
        cols = pysiglib.sig_coef(x / np.where(v > 0, v, 1.)[:, None, None], words) * [factorial(len(w)) for w in words]
        np.testing.assert_allclose(cols, fit['signatures'], atol=3e-12)
    if args.case == "parity":
        expected = set(planted) if args.ratio < 1 else set()
        assert set(words) == expected, words
        predicted = pysiglib.sig_lasso_predict(x, fit, n_jobs=8)
        np.testing.assert_allclose(predicted, max(0., 1-args.ratio) * y, atol=1e-7)
    assert np.all(fit['converged']) and fit['stats']['full_transform_calls'] == 0
    row = dict(case=args.case, d=d, degree=m, ratio=args.ratio, order=args.order, samples=len(y),
               points=x.shape[1], alpha_max=amax, alpha=alpha, tol=tol, seconds=seconds, words=words,
               planted=planted, kkt=float(np.max(fit['kkt_violation'])), stats=fit['stats'])
    args.output.write_text(json.dumps(row, indent=2))
    print(args.case, d, m, args.ratio, args.order, round(seconds, 4), [len(w) for w in words], flush=True)
