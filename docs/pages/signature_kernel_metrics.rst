Signature Kernel Metrics
========================

Scoring rules and maximum mean discrepancy (MMD) computed with signature kernels.

The branched variants support the adaptively scaled infinite-depth BCK kernel with ``method="polynomial"`` and the depth-truncated finite-difference solver with ``depth`` and ``dyadic_order``. As with the geometric metrics, use ``pysiglib.torch_api`` or ``pysiglib.jax_api`` when differentiating these quantities.

.. toctree::
   :titlesonly:
   :maxdepth: 2

   /pages/signature_kernels/sig_score
   /pages/signature_kernels/expected_sig_score
   /pages/signature_kernels/sig_mmd
   /pages/signature_kernels/branched_sig_score
   /pages/signature_kernels/expected_branched_sig_score
   /pages/signature_kernels/branched_sig_mmd
