pysiglib.branched_sig_kernel
================================

``pysiglib.branched_sig_kernel`` computes the BCK branched
signature kernel for one pair of paths or a batch of path pairs. It uses the
same ``static_kernel`` interface as ``pysiglib.sig_kernel``, so linear, scaled
linear, RBF, Matern, rational quadratic, and custom static kernels can be used.

``method="polynomial"`` computes the infinite-depth kernel with one scale per feature path. Omit ``depth`` and ``dyadic_order``. See :doc:`../branched_signature_kernels` for the scaling rule and convergence guarantee.

With the default ``method="finite_difference"``, ``depth`` truncates the unscaled recursion by rooted-tree depth and ``dyadic_order`` controls grid refinement.

Pass ``correction1`` and ``correction2`` to compare non-geometric lifts such as Ito. They take the same arrays as ``correction`` in :doc:`../branched_signatures/branched_sig`. With ``method="polynomial"``, ``order`` then sets the polynomial order of the solver. See :ref:`branched-kernel-corrections`.

Use ``return_grid=True`` for values at every vertex. The polynomial method uses the original transformed vertices and the scale fitted to the full path. Finite differences use the refined grid. Both methods support explicit backpropagation, PyTorch autograd and JAX differentiation on CPU and CUDA.

.. autofunction:: pysiglib.branched_sig_kernel
