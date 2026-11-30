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

"""Measure one ordinary signature Lasso fit on digit zero versus the rest."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pysiglib
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("degree", type=int)
    parser.add_argument("alpha", type=float)
    parser.add_argument("output", type=Path)
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument("--evaluate", action="store_true")
    evaluation.add_argument("--evaluate-in-range", nargs=2, type=int, metavar=("LOW", "HIGH"))
    args = parser.parse_args()

    with np.load(args.data) as split:
        x, y = split["train"].copy(), split["response"][:, 0].copy()
    tol = max(1e-12, min(1e-9, args.alpha * 1e-5))
    print("Starting fit", flush=True)
    start = perf_counter()
    model = pysiglib.sig_lasso(x, y, args.degree, args.alpha, tree_order="prefix",
                               n_jobs=8, tol=tol, max_iter=3000)
    seconds = perf_counter() - start
    if not np.all(model["converged"]) or model["stats"]["full_transform_calls"]:
        raise RuntimeError("Fit failed the convergence or sparse-search check")
    words = model["words"]
    assert np.count_nonzero(model["coef"]) == len(words)
    result = dict(degree=args.degree, alpha=args.alpha, seconds=seconds, words=words,
                  support=len(words), kkt=float(np.max(model["kkt_violation"])), stats=model["stats"])
    window = args.evaluate_in_range
    if args.evaluate or (window and window[0] <= len(words) <= window[1]):
        with np.load(args.data) as split:
            val = pysiglib.sig_lasso_predict(split["validation"].copy(), model, n_jobs=8).reshape(-1)
            fpr, tpr, cutoffs = roc_curve(split["labels"] == 0, val, drop_intermediate=False)
            cutoff = cutoffs[np.argmax(np.round(tpr - fpr, 12))]
            test = pysiglib.sig_lasso_predict(split["test"].copy(), model, n_jobs=8).reshape(-1)
            labels = split["test_labels"] == 0
        result.update(auc=float(roc_auc_score(labels, test)), cutoff=float(cutoff) if np.isfinite(cutoff) else None)
        for name, threshold in (("validation_cutoff", cutoff), ("standard_cutoff", .5)):
            tn, fp, fn, tp = map(int, confusion_matrix(labels, test >= threshold).ravel())
            result[name] = dict(accuracy=(tp + tn) / len(test), recall=tp / (tp + fn),
                                balanced_accuracy=(tp / (tp + fn) + tn / (tn + fp)) / 2,
                                tn=tn, fp=fp, fn=fn, tp=tp)

    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="ascii")
    print(args.degree, args.alpha, len(words), seconds, flush=True)
