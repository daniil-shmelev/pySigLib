Signature Lasso
===============

.. autoclass:: pysiglib.models.SigLasso
   :members:
   :inherited-members:

.. autoclass:: pysiglib.models.SigLassoCV
   :members:
   :inherited-members:

.. autofunction:: pysiglib.models.sig_lasso_path

Features
--------

:class:`~pysiglib.models.SigLasso` and :class:`~pysiglib.models.SigLassoCV` fit sparse
linear models on normalized path signature coordinates indexed by words on CPU and CUDA.
Both estimators accept NumPy arrays and Torch tensors (CPU or CUDA) in ``float32`` or ``float64``.
For a signature coordinate of degree ``k``, the scale is ``k! / V**k``, where ``V``
is the sum of the infinity norms of the transformed path increments. Constant paths
have zero features.

Working-set fit and prediction
------------------------------

Choose ``loss="squared"``, ``"logistic"``, ``"poisson"``, or ``"huber"``. The
default squared loss includes the factor one half. Logistic labels are zero or
one, Poisson labels are nonnegative counts, and the Huber threshold is one.

Fitted estimators expose scikit-learn-style methods:

* :meth:`~pysiglib.models.SigLasso.decision_function` returns the raw linear
  predictor ``intercept_ + Phi(X) @ coef_`` for all four losses.
* :meth:`~pysiglib.models.SigLasso.predict` returns predictions on the response
  scale: the linear predictor for ``"squared"`` and ``"huber"``, ``exp(eta)`` for
  ``"poisson"``, and binary ``{0, 1}`` predictions ``(eta >= 0)`` for ``"logistic"``.
* :meth:`~pysiglib.models.SigLasso.predict_proba` returns class probabilities
  for ``loss="logistic"``.
* :meth:`~pysiglib.models.SigLasso.transform` evaluates only the selected uncentred
  normalized features ``Phi(X)`` on demand without retaining the full training matrix
  on the fitted estimator.
* :meth:`~pysiglib.models.SigLasso.score` computes :math:`R^2` for ``"squared"``
  and ``"huber"``, accuracy for ``"logistic"``, and Poisson :math:`D^2` deviance
  score for ``"poisson"``.

The CPU solver fits the current columns by cyclic coordinate descent and drops
zero coefficients. For squared loss it can take a Cholesky step on the current
nonzero coefficients when this decreases the restricted objective. Targets can
reuse selected columns and their inner products. Each target has its own
penalty, residual and optimality certificate.

For logistic, Poisson and Huber losses, the solver can use a proximal Newton
step on the working set. Coordinate descent solves a local weighted quadratic
problem. A line search checks the original objective, and the solver checks
stationarity using the original loss. If the local model is unsuitable or its
Gram matrix exceeds the memory budget, the solver uses ordinary coordinate
updates. For the GLM approach see
`Tay, Narasimhan and Hastie <https://www.jstatsoft.org/article/view/v106i01>`_.

The signature search shares prefix polynomials and suffix bounds. For the final
one or two letters it tests norm, tail-:math:`\ell_2`, and projected panel bounds
before computing signed correlations. The search uses a bounded shortlist: at each
update the solver admits up to 16 inactive features with the strongest available
violations, while a larger pool lets it rescore unused candidates after the
restricted fit before searching the tree again. Prediction evaluates selected
words in sample tiles and reuses their common prefixes.

Signature branch-and-bound search
---------------------------------

The ordinary signature search traverses the prefix tree after sorting channels
by decreasing increment energy :math:`\sum_{i,j}|D_{ij}^a|^2` and forming a
balanced binary partition of channels. Returned words and warm-start words use
the original channel labels. Parallel workers divide the root frontier (and
split the highest-energy channels at depth one) by estimated work.

Prefix nodes share segment integrals and suffix variation bounds packed in
upward-rounded bfloat16 panels. For the final one or two letters, the terminal
search combines norm bounds, tail-:math:`\ell_2` bounds on terminal pairs, and
a signed four-panel projected bound over channel groups. For a fixed terminal
state, let :math:`h_i` be its segment weights and :math:`d_i^a` the vector of
normalised increments in channel :math:`a`. The unscaled column is
:math:`\langle h_i,d_i^a\rangle`. Partition the segments into four consecutive
panels :math:`J_p` and let :math:`P` replace entries by their panel means. For
a channel group :math:`A`, let :math:`m_{ip}\pm e_{ip}` enclose the channel
means on panel :math:`J_p`. Set :math:`R_i=\max_{a\in A}\|(I-P)d_i^a\|_2` and
:math:`s_{ip}=\sum_{j\in J_p}h_{ij}`. The degree-:math:`k` correlations satisfy

.. math::

   \max_{a\in A}|c_a(r)| \le \frac{k!}{N}\left(\left|\sum_{i,p} r_i s_{ip} m_{ip}\right| + \sum_i |r_i|\left(\sum_p |s_{ip}|e_{ip} + \|(I-P)h_i\|_2 R_i\right)\right).

The first term retains the sign across paths, while the remaining terms bound
each panel mean interval and apply Cauchy-Schwarz to the orthogonal remainder.
Surviving channels are contracted in L1-tiled batches before computing exact
correlations for hits above the current threshold.

Multiple responses and numerical checks
---------------------------------------

For double-precision, multi-response squared loss, targets can share a traversal
at degrees two through eight. The signature search builds
a bound for each path and tests it against the individual penalty-scaled
residuals. On larger dictionaries, the solver can first search through one
degree below the requested truncation. A lower-degree violation gives a valid
working-set update. When this first search finds no candidates for a target,
the solver checks the remaining degree at the same residual and combines the
two bounds. Subsequent searches cover the full dictionary.

Each target keeps its own signed correlations and dual certificate. The solver
evaluates activated columns in double precision and reuses a parent's integrals
across its terminal children. Workers share read-only geometry. Between
restricted solves, the solver can retain the lower triangle of the Gram matrix
for surviving terms. With an explicit memory limit, response batches, subtree
workers and output share the same native budget. If search exhausts that
budget, the solver retries the current penalty with smaller batches and fewer
subtree workers, down to one response and one subtree at a time. Each response
retains its own optimality check. A fit that still exceeds the limit raises
``MemoryError``.

``kkt_violation_`` gives the maximum stationarity error or a conservative upper
bound. Squared fits also return a primal-dual gap in ``dual_gap_``. Each target
has its own diagnostics and penalty. ``stats_`` includes the native workspace
peak in bytes and the preparation, search, restricted solve and certification
times in seconds.

Selecting the degree and penalty by cross-validation
----------------------------------------------------

Use :class:`~pysiglib.models.SigLassoCV` with one degree or a sequence of degrees.
Pass a fixed ``alpha`` to compare only degrees or pass ``alpha_grid`` to evaluate
absolute scalar penalties.
The default grid has 13 log-spaced ratios between 1 and 0.001. Each ratio
multiplies the largest absolute correlation with the intercept-only generalised
residual over all words and responses. Each degree uses its own training-fold
scale. A zero maximum uses unit scale. With no intercept, evaluate the loss
derivative at a zero linear predictor.

Every candidate is scored on every held-out fold. The default is five
deterministic shuffled folds, capped at the sample count. You can also pass
one nonnegative integer fold ID per flattened path. Use the same ID for
recordings that must be held out together. With an intercept, each logistic
training fold needs both classes for each response and each Poisson training
fold needs at least one positive count for each response.

The default metrics for squared, logistic, Poisson and Huber fits are MSE,
binary log loss, Poisson deviance and unit-threshold Huber loss. Scores average
over observations and responses. ``scoring="mse"`` evaluates squared error on
the response scale. ``scoring="accuracy"`` thresholds a binary predicted mean at
one half and uses the largest prediction for one-hot targets.

The default ``selection_rule="min"`` chooses the best mean held-out score.
Ties favour the smaller degree, then stronger penalty. The standard error is
the square root of the weighted mean squared deviation of the fold scores
from their mean divided by the number of folds minus one. The weights are
the held-out sample counts. With ``selection_rule="one_se"``, choose the
smallest degree within one standard error of the best eligible score, then
the strongest qualifying penalty at that degree. This extends the
one-standard-error rule from `cv.glmnet <https://glmnet.stanford.edu/reference/cv.glmnet.html>`_.

Successive penalties share the prepared search tree and warm-start from the
previous coefficients and columns, following the regularisation paths of
`Friedman, Hastie and Tibshirani <https://www.jstatsoft.org/article/view/v033i01/>`_.
A certified fit can also serve a smaller dictionary that contains its support
and uses the same penalty. With relative penalties, the smaller dictionary
must contain a word attaining the calibration maximum.

The selected pair is refitted on all paths, with its penalty recalibrated
on all paths when using a ratio grid. ``max_words`` checks the union support
of the refit. Candidates need a certified fit and a finite score on every
fold. If a refit exceeds the word cap or fails certification, selection
tests the next eligible pair in rank order.

In ``model.cv_results_``, ``candidates`` contains the degree, grid value, actual
fold penalties, fold scores, weighted mean, standard error and certification status.
Fold scores and penalties are ordered by increasing fold ID. ``selected_index``
indexes the chosen candidate and ``min_index`` indexes the feasible candidate with
the best mean. ``alpha``, ``words`` and ``refit_status`` in each candidate
describe its full-data fit when attempted. Fit statistics in ``model.stats_``
describe the selected full-data refit. ``native_fits`` counts the distinct
native fit steps across folds and refits.

Positive ``n_jobs`` can distribute independent folds across the worker
budget. With an explicit ``memory_limit``, folds run sequentially. Held-out
prediction uses the native workspace remaining after the fit.

Examples
--------

.. code-block:: python

    import numpy as np
    from pysiglib.models import SigLasso, SigLassoCV

    rng = np.random.default_rng(42)
    paths = rng.normal(size=(100, 12, 3)).cumsum(axis=1)
    labels = (paths[:, -1, 0] > paths[:, 0, 0]).astype(float)

    clf = SigLasso(degree=3, alpha=0.01, loss="logistic")
    clf.fit(paths[:80], labels[:80])
    test_probs = clf.predict_proba(paths[80:])
    test_preds = clf.predict(paths[80:])

.. code-block:: python

    cv_model = SigLassoCV(
        degrees=range(1, 7),
        alpha_grid=[0.01, 0.003, 0.001, 0.0003],
        max_words=100,
        cv=5,
    )
    cv_model.fit(train_paths, train_targets)
    predictions = cv_model.predict(test_paths)
