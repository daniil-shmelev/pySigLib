Branched Signature Kernels
========================================

``method="polynomial"`` computes the infinite-depth BCK kernel on adaptively scaled feature paths. Omit ``depth`` and ``dyadic_order``. The solver propagates ``W = 1/sqrt(K)`` through each pair of linear segments, by polynomials if there are :ref:`corrections <branched-kernel-corrections>` and in closed form otherwise. CPU and CUDA support values, grids, Gram matrices and reverse-mode derivatives through NumPy, PyTorch and JAX.

Each path gets one scale :math:`a \in (0,1]`. The solver chooses it so that the largest self-kernel over all prefixes of the scaled path equals :math:`4 - 3a^2`. A constant path has scale one. For nonlinear static kernels the solver scales increments in feature space after evaluating the static kernel. It linearly interpolates the sampled feature vectors.

Scaling each path by its own amount follows the tensor normalization of `Chevyrev and Oberhauser (2022, Section 3.2) <https://jmlr.org/papers/v23/20-1466.html>`__, who set the scale from the norm of the signature. Here it is set from the largest self-kernel along the path, because the unscaled branched signature can have infinite norm.

For any finite piecewise linear paths and a positive semidefinite static kernel, the scaled depth recursion converges and every grid entry lies in :math:`[1/4,4]` in exact arithmetic. There is no input variation cutoff. This changes even small nonconstant inputs compared with the former unscaled solver. Floating-point arithmetic still requires representable increments and intermediate products. Use float64 for long paths or large dynamic ranges.

The same scale applies to every pairing and every vertex of the returned grid. A separate call on a shorter prefix may therefore give a different value. The optional ``normalize=True`` divides the terminal value by the geometric mean of the two terminal self-kernels. Gradients include the implicit derivative of the scale. Where multiple prefixes attain the maximum, the maximum can be nonsmooth and the solver uses the first maximizing vertex.

.. code-block:: python

   import torch
   import pysiglib.torch_api as ps

   x = torch.tensor([[0.0], [0.8]], dtype=torch.float64, requires_grad=True)
   y = torch.tensor([[0.0], [0.6]], dtype=torch.float64)
   k = ps.branched_sig_kernel(x, y, method="polynomial")
   k.sum().backward()
   assert 0.25 <= k.item() <= 4.0

For fixed dimension, fitting a path of length :math:`L` takes :math:`O(rL^2)` work for :math:`r` root trials. A Gram call fits each input once and reuses its scale across pair chunks. Each cross evaluation costs :math:`O(L_x L_y)` and uses linear scratch space in the shorter length. Depending on the backend and static kernel, the solver can evaluate increments directly or materialize a quadratic increment matrix. Reverse mode stores or recomputes the transformed grid. The recurrence runs in double precision and stores outputs and saved states in the input dtype.

The default ``method="finite_difference"`` computes the unscaled, finite-depth recursion. Supply ``depth`` for rooted-tree depth and ``dyadic_order`` for grid refinement. Before this change, ``method="polynomial"`` named a solver for that unscaled recursion, which took ``depth``. It has been replaced, and passing ``depth`` now raises an error.

.. _branched-kernel-corrections:

Ito and other non-geometric lifts
---------------------------------

Without a correction both methods use the geometric (Stratonovich) lift of the piecewise linear path. To use another lift, pass ``correction1`` and ``correction2`` in the format of the ``correction`` argument of ``pysiglib.branched_sig``: shape ``(C,)``, one row per segment, or one row per segment and path. The result is then the inner product of the corrected branched signatures. For Brownian motion with covariance :math:`\Sigma`, the Ito correction is :math:`-\frac{1}{2}\Sigma\,\Delta t` on each segment.

.. code-block:: python

   import numpy as np
   import pysiglib

   d, steps, sigma = 2, 128, 1.0
   dt = 1 / steps
   rng = np.random.default_rng(0)
   x, y = np.zeros((2, steps + 1, d))
   x[1:] = np.cumsum(sigma * np.sqrt(dt) * rng.normal(size=(steps, d)), axis=0)
   y[1:] = np.cumsum(sigma * np.sqrt(dt) * rng.normal(size=(steps, d)), axis=0)

   ito = (-0.5 * sigma**2 * dt * np.eye(d)).ravel()
   k = pysiglib.branched_sig_kernel(
       x, y, method="polynomial", correction1=ito, correction2=ito)

   pysiglib.prepare_branched_sig(d, 4)
   bsig = pysiglib.branched_sig(x, 4, correction=ito)  # the same correction

Corrections work with both methods and need a linear static kernel. Supply both corrections to compare two paths under the same lift, since omitting one leaves that path geometric. The time channel carries no correction, ``lead_lag=True`` is rejected, and gradients treat corrections as constants.

``method="polynomial"`` includes trees of every depth and chooses the scale of each path as above, now from its corrected self-kernel. Scaling a path by :math:`a` multiplies its level-:math:`k` correction by :math:`a^k`. The bounds :math:`[1/4,4]` and positive semidefiniteness hold for the continuous kernel. With a correction there is no closed form for a pair of segments, so the solver approximates the kernel there by polynomials of degree ``order`` in both directions (default 2, at most 15). Halving the step size divides the error by about :math:`4^{\text{order}+1}`. ``dyadic_order`` is not used. With corrections equal to zero the result converges quickly to the uncorrected kernel as ``order`` grows.

With ``method="finite_difference"`` the corrected recursion is truncated by ``depth`` and not rescaled, so its values grow very quickly with depth for paths of large amplitude.

With ``method="polynomial"`` the corrected kernel runs in C++ or CUDA and computes in float64 internally. The corrected ``method="finite_difference"`` uses PyTorch or JAX array operations instead: it is much slower and ignores ``n_jobs``. The polynomial method raises an error if the solver does not converge for a pair of segments.

The CUDA solver of the polynomial method runs on the input device and current stream. It synchronizes that stream to report numerical errors. CUDA graph capture is unsupported.

The following example computes a differentiable finite-depth squared MMD between two batches of paths.

.. code-block:: python

   import torch
   import pysiglib.torch_api as ps

   x = (0.1 * torch.randn(8, 33, 3, device="cuda", dtype=torch.float64)).requires_grad_()
   y = 0.1 * torch.randn(8, 33, 3, device="cuda", dtype=torch.float64)
   loss = ps.branched_sig_mmd(x, y, depth=3, method="finite_difference", dyadic_order=1)
   loss.backward()

Use ``device="cpu"`` for the CPU solver. Increasing depth and grid refinement approximates the unscaled kernel only where its depth limit exists.

Branched signature kernel scoring rules and MMD (``branched_sig_score``, ``expected_branched_sig_score``, and ``branched_sig_mmd``) are documented under :doc:`/pages/signature_kernel_metrics`.

.. toctree::
   :titlesonly:
   :maxdepth: 2

   /pages/signature_kernels/branched_sig_kernel
   /pages/signature_kernels/branched_sig_kernel_gram
