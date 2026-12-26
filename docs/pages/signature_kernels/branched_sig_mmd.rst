pysiglib.branched_sig_mmd
=========================

Compute the unbiased estimate of squared maximum mean discrepancy using the branched kernel. Each sample must contain at least two paths; the unbiased estimate can be negative. The default ``method="finite_difference"`` computes a finite-depth approximation and takes ``depth`` and ``dyadic_order``. ``method="polynomial"`` computes the infinite-depth kernel on adaptively scaled feature paths.

The same function is exposed by ``pysiglib.torch_api`` and ``pysiglib.jax_api`` for differentiation on CPU and CUDA. Leading batch dimensions are flattened into distribution samples, and ``max_batch`` controls pairwise Gram chunking.

.. autofunction:: pysiglib.branched_sig_mmd
