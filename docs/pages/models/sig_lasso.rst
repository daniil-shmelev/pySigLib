Signature and log-signature Lasso
=================================

.. autoclass:: pysiglib.models.SigLasso
   :members:
   :inherited-members:

.. autoclass:: pysiglib.models.SigLassoCV
   :members:
   :inherited-members:

.. autofunction:: pysiglib.models.sig_lasso_path

Feature dictionaries
--------------------

:class:`~pysiglib.models.SigLasso` and :class:`~pysiglib.models.SigLassoCV` support
two CPU feature dictionaries via ``feature_type``:

* ``feature_type="sig"`` uses ordinary signature coordinates indexed by words.
* ``feature_type="log_products"`` uses monomials in the tensor-log coordinates
  returned by ``log_sig(method=1)``.

Both estimators accept NumPy arrays and CPU Torch tensors in ``float32`` or ``float64``.
For a signature coordinate or a Lyndon factor of degree ``k``, the scale is
``k! / V**k``, where ``V`` is the sum of the infinity norms of the transformed
path increments.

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
one or two letters it tests norm bounds before computing signed correlations.
For the single-factor terms of the product dictionary, the search uses each
Lyndon prefix's period to restrict the possible final letters. Both dictionaries
use a bounded shortlist. At each update the solver admits up to 16 inactive
features with the strongest available violations. A larger pool lets it rescore
unused candidates after the restricted fit before searching the tree again.
Prediction evaluates selected words in sample tiles and reuses their common
prefixes.

Products of Lyndon coordinates
-----------------------------

Set ``feature_type="log_products"`` to fit a polynomial in the log
signature. For a Lyndon word :math:`u`, put
:math:`z_u=|u|!\, (\log S)^u/V^{|u|}`, with :math:`z_u=0` when :math:`V=0`.
The dictionary contains every monomial
:math:`\prod_j z_{u_j}` with :math:`1\leq\sum_j |u_j|\leq M`, including
repeated factors. The constant is handled by the intercept. A flat label
concatenates the factors in decreasing lexicographic order, allowing equality.
For example, ``(1, 0, 1)`` denotes :math:`z_1 z_{01}`, while ``(0, 1, 1)``
denotes the single coordinate :math:`z_{011}`. The tuples in ``model.factors_``
give the decomposition. By the Chen-Fox-Lyndon factorisation there is one
label per ordinary word, including :math:`d^k` labels at weight :math:`k`.
See `Melancon and Reutenauer <https://doi.org/10.4153/CJM-1989-025-2>`_.

For example, on the straight paths :math:`x_s(t)=(t,st)`, :math:`|s|\leq1`,
the variation is one and the log signature consists of the displacement
:math:`(1,s)`. A linear readout is affine in :math:`s`, while the square
of the second coordinate represents :math:`s^2` exactly.
In general, the truncated tensor exponential and the shuffle identity give
these monomials the same linear span as the normalised signature through degree
:math:`M`. The :math:`\ell_1` penalty acts on coefficients in the chosen
dictionary, so the two fits can select different functions. See
`Chevyrev et al., Section 3.1 <https://arxiv.org/abs/2602.18808>`_.

For the search, sort factors by decreasing length and break ties by increasing
lexicographic order. The parent deletes the last factor. The root represents
the empty product. The search uses the Lyndon tree for individual coordinates
and searches branches containing two or more factors by subdividing the
possible letters of the next factor. This order visits each monomial once.
The flat label is independent of the traversal order.

To see the bound, write :math:`v_{ia}` for channel :math:`a`'s variation on
normalised path :math:`i`, :math:`v_i=\max_a v_{ia}`, and :math:`e_i=\max_a |z_a(x_i)|`.
The tensor-log permutation formula of
`Arnal, Casas and Chiralt, Eq. (17) <https://arxiv.org/abs/1710.10851>`_ gives
:math:`|z_u(x_i)|\leq (|u|-1)!\prod_{a\in u}v_{ia}`, with multiplicities.
Suppose the fixed factors have product :math:`P_i`. In the next factor of
length :math:`h\geq2`, the prefix is :math:`p` and the next letter is in
:math:`A`. A pointwise bound on that factor is

.. math::

   F_i=(h-1)!\left(\prod_{a\in p}v_{ia}\right)\max_{a\in A}v_{ia}\,v_i^{h-|p|-1}.

For :math:`h=1` use :math:`F_i=\max_{a\in A}|z_a(x_i)|`. With
:math:`R` degrees left after this factor, define :math:`E_i(0)=0` and, for
:math:`R\geq1`,
:math:`E_i(R)=\max(\{e_i\}\cup\{(j-1)!v_i^j:2\leq j\leq R\})`.
Products of factor bounds of total weight :math:`j` are bounded by
:math:`(j-1)!v_i^j`, since the product of the individual factorials is
at most :math:`(j-1)!`. Thus the absolute residual correlation throughout
the branch is bounded by

.. math::

   B=\frac{1}{N}\sum_i |r_iP_i| F_i\max\{1,E_i(R)\}.

When another factor is required, omit the 1. When only letter factors remain,
use endpoint powers for the remaining bound. For wide alphabets a second
bound applies Cauchy-Schwarz on blocks of samples, taking the largest channel
norm in each letter group. Once a factor has been evaluated, its exact sample
block norms give the same Cauchy-Schwarz test with :math:`|z_u(x_i)|` in place
of the variation envelope. These norms and the factor columns have separate
bounded caches. A factor can enter an interaction even if its own residual
correlation is zero.

Signature tree orders
---------------------

The default prefix tree removes the final letter to obtain the parent.
With ``tree_order="lyndon"``, a Lyndon word has its longest proper Lyndon
prefix as parent, and a single letter has the empty root as parent.
For any other word, write its unique nonincreasing Lyndon factorisation
:math:`w=f_1\cdots f_m` and delete the last factor. For example, on
:math:`1<2`, the parent of :math:`212=2\,|\,12` is :math:`2`. The
column at :math:`212` is its ordinary normalised signature coefficient.

At a non-Lyndon node ending in factor :math:`f`, the allowable suffixes
are precisely those bounded above by the corresponding prefix of
:math:`fff\cdots`. Appending a larger first Lyndon factor crosses this
boundary. The search carries the two sides as lexicographic intervals,
uses the prefix-suffix bound on admissible channel groups, and shares the
signed contraction when two groups use the same terminal prefix state.
The search obtains the last factor in linear time in the prefix length using
`Duval's algorithm <https://doi.org/10.1016/0196-6774(83)90017-2>`_.

All tree orders use ``terminal_bound="norm"`` by default. The option
``terminal_bound="projected"`` adds a signed bound for channel groups. For a fixed terminal
state, let :math:`h_i` be its segment weights and :math:`d_i^a` the vector
of normalised increments in channel :math:`a`. The unscaled column is
:math:`\langle h_i,d_i^a\rangle`. Partition the segments into four consecutive
panels :math:`J_p` and let :math:`P` replace entries by their panel
means. For a channel group :math:`A`, let :math:`m_{ip}\pm e_{ip}`
enclose the channel means on panel :math:`J_p`. Set
:math:`R_i=\max_{a\in A}\|(I-P)d_i^a\|_2` and
:math:`s_{ip}=\sum_{j\in J_p}h_{ij}`. The degree-:math:`k` correlations satisfy

.. math::

   \max_{a\in A}|c_a(r)| \le \frac{k!}{N}\left(\left|\sum_{i,p} r_i s_{ip} m_{ip}\right| + \sum_i |r_i|\left(\sum_p |s_{ip}|e_{ip} + \|(I-P)h_i\|_2 R_i\right)\right).

The first term retains the sign across paths. The other two terms follow
by bounding each panel mean and applying Cauchy-Schwarz to the orthogonal
remainder. This is the sharp bound given only the independent intervals
and remainder radii for each path. The extremum is obtained by choosing
the interval endpoints and aligning the orthogonal remainders with the
corresponding terminal weights, with signs agreeing across paths. The
implementation also tests the original norm bound and computes the exact
signed correlation if needed. At a single channel it goes directly to the
signed contraction when the panel tests across responses would require
more inner products per sample than the number of path segments.

Other grouped searches
----------------------

All the following orders use the ordinary normalised signature. Returned words
and warm-start words use the original channel labels and chronological order.

* ``suffix`` fixes the last letter first. Reversing the sequence of increments
  gives :math:`S^w(D_{L-1},\ldots,D_0)=S^{\mathrm{rev}(w)}(D_0,\ldots,D_{L-1})`.
  The implementation reverses the segment index during packing and applies the
  prefix search in these coordinates. The same grouped bounds then apply to
  suffixes. See the time-reversal identity in
  `Chevyrev and Kormilitzin, Theorem 2.25 <https://link.springer.com/chapter/10.1007/978-3-031-97239-3_1>`_.
* ``grouped`` uses the input channel order and also tests groups in the last
  one or two positions. ``balanced`` uses these groups and divides the parallel
  root search by estimated work. It splits the group with the largest sum of
  training increment energies and schedules the most energetic groups first.
* ``energy`` sorts channels by decreasing :math:`\sum_{i,j}|D_{ij}^a|^2`
  before forming groups. ``profile`` forms a balanced tree on eight-dimensional
  channel norm profiles. For a sample block :math:`G`, the corresponding
  component is :math:`(\sum_{i\in G,j}|D_{ij}^a|^2)^{1/2}`. At each split
  it takes the median on the component with the largest spread. Both orders
  use energy-based work division. The profiles determine the partition.
  Screening uses the bounds over all training samples in each resulting group.
  Widest-axis median splitting follows the construction of
  `Friedman, Bentley and Finkel <https://doi.org/10.1145/355744.355745>`_.
* ``forward`` changes which letter is fixed in a terminal pair :math:`uab`.
  Write :math:`I_j=\int_0^1 P_j^u(s)\,ds` and
  :math:`J_j=\int_0^1 sP_j^u(s)\,ds` for the integrals of the prefix
  coefficient on segment :math:`j`. Fixing :math:`a` gives
  :math:`S^{uab}=\sum_j D_j^b (\sum_{t<j}I_tD_t^a+(I_j-J_j)D_j^a)`.
  One forward scan supplies the weights for every final channel :math:`b`.
  The standard terminal routine fixes :math:`b` and scans backwards.
* ``adaptive`` compares the input, energy and profile partitions using the
  training profiles :math:`e_{ag}`. It minimises the total excess introduced
  by replacing individual channel norms with a group maximum,
  :math:`\sum_{A,g} (|A|\max_{a\in A}e_{ag}-\sum_{a\in A}e_{ag})`,
  where :math:`A` runs over internal channel groups. This score is a proxy
  for pruning work. When a worker receives only a subset of the possible
  penultimate letters, it fixes those letters first. Otherwise it uses the
  backward terminal scan. The group choice and parallel work division use
  training paths alone.

The outside-in bound
^^^^^^^^^^^^^^^^^^^^

With ``tree_order="outside"``, a group specifies the first channel :math:`a`,
the possible final channels :math:`B` and the degree :math:`n=k+2\ge3`.
For one normalised path, let :math:`p_a(t)=x^a(t)-x^a(0)`,
:math:`q_b(t)=x^b(T)-x^b(t)` and let :math:`v(t)` be its cumulative
variation in the infinity norm, with :math:`V=v(T)`. Define

.. math::

   L_{a,k}^2=k\int p_a(t)^2(V-v(t))^{k-1}\,dv(t),\qquad
   R_{b,k}^2=k\int q_b(t)^2v(t)^{k-1}\,dv(t).

For every interior word :math:`w` of length :math:`k`,
:math:`n!|S^{awb}|\le n(n-1)L_{a,k}R_{b,k}`. Integrating the two outside
letters gives :math:`p_a(t_1)q_b(t_k)` on the ordered simplex of the
remaining times. Replacing each interior differential by :math:`dv` and
applying Cauchy-Schwarz on that simplex gives the displayed factors from
the marginal measures of its first and last times.

Across samples, a fixed endpoint pair therefore has the correlation bound
:math:`n(n-1)\sum_i|r_i|L_{i,a,k}R_{i,b,k}/N`. Sample-block Cauchy-Schwarz
first screens whole groups of final channels, and a surviving leaf uses the
samplewise sum. The search reuses the admissible final channels across interior
prefixes at the same residual. In a terminal pair, a worker assigned a proper
subset of the penultimate letters fixes those letters first and contracts only
the surviving final channels. On each linear segment it integrates the squared
excursion against the chord of the variation weight. This is exact at degrees
three and four and conservative at higher degrees by convexity. Only degrees
that can reach the terminal routines need these tables. The tables use
upward-rounded single-precision factors.

The primitive terminal bound
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For ``terminal_bound="primitive"``, put :math:`T_j^b=\sum_{s\ge j}D_s^b`.
For either orientation of the terminal contraction, summation by parts gives

.. math::

   \sum_{j=0}^{L-1}h_jD_j^b=h_0T_0^b+\sum_{j=1}^{L-1}(h_j-h_{j-1})T_j^b.

For a group of channels, precompute the maxima of :math:`|T_0^b|` and
:math:`\|(T_1^b,\ldots,T_{L-1}^b)\|_2` separately for each path. Multiplying
these maxima by :math:`|h_0|` and :math:`\|\Delta h\|_2`, respectively,
and adding bounds the contraction. Each sample takes the minimum of this
quantity and the ordinary norm bound before the residual-weighted sum.
The discrete identity is given in the
`NIST Digital Library of Mathematical Functions, Section 2.10(ii) <https://dlmf.nist.gov/2.10.ii>`_.

Multiple responses and numerical checks
---------------------------------------

For double-precision, multi-response squared loss, targets can share a traversal
at degrees two through eight for ordinary signatures and two through four for
products of log-signature coordinates. The signature search builds
a bound for each path and tests it against the individual penalty-scaled
residuals. On larger dictionaries, both solvers can first search through one
degree below the requested truncation. A lower-degree violation gives a valid
working-set update. When this first search finds no candidates for a target,
the solver checks the remaining degree at the same residual and combines the
two bounds. Subsequent searches cover the full dictionary.

Each target keeps its own signed correlations and dual certificate. A 16-bit
approximation and its rounding error can prioritise candidates between
searches. The solver evaluates activated columns in double precision. On
wider inputs it keeps high-energy channels in memory and reconstructs
neighbouring cold channels together. At ordinary-signature degrees five through
eight, an uncapped joint search keeps all normalised channels on wider inputs.
It can also screen alphabet blocks using Cauchy-Schwarz bounds over groups of
training rows and reuse a parent's integrals across its terminal children.
For the outside-in order, the largest suffix excursion and increment of a
last channel provide a further norm bound before the terminal contraction.
For time panels, signature increment maxima use upward-rounded bfloat16 and tensor-log norms use upward-rounded
8-bit integers with a scale per channel. The tensor-log search can exclude
all admissible final letters using group norms before fetching their paths.
Workers share read-only geometry. Between restricted solves, the solver can
retain the lower triangle of the Gram matrix for surviving terms. With an
explicit memory limit, response batches, subtree workers and output share
the same native budget. If search exhausts that budget, the solver retries
the current penalty with smaller batches and fewer subtree workers, down to
one response and one subtree at a time. Each response retains its own
optimality check. A fit that still exceeds the limit raises ``MemoryError``.

``kkt_violation_`` gives the maximum stationarity error or a conservative upper
bound. Squared fits also return a primal-dual gap in ``dual_gap_``. Each target
has its own diagnostics and penalty. ``stats_`` includes the native workspace
peak in bytes and the preparation, search, restricted solve and certification
times in seconds.

Selecting the degree and penalty by cross-validation
----------------------------------------------------

Use :class:`~pysiglib.models.SigLassoCV` with one degree or a sequence of degrees.
Choose ``feature_type="sig"`` for signature words or ``feature_type="log_products"``
for monomials in Lyndon log-signature coordinates. Pass a fixed ``alpha`` to
compare only degrees or pass ``alpha_grid`` to evaluate absolute scalar penalties.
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

    clf = SigLasso(degree=3, alpha=0.01, feature_type="log_products", loss="logistic")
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
