Backpropagation
========================

Explicit vector-Jacobian product functions for each forward operation, used by the
PyTorch and JAX integrations and available for direct use in custom gradient pipelines.

.. warning::

    Where possible, ``pysiglib.torch_api`` or ``pysiglib.jax_api`` should be used rather than explicitly
    calling backpropagation functions. Explicit backpropagation can introduce subtle errors if called
    incorrectly. In addition, some ``pysiglib`` functions can only be backpropagated through using their
    ``pysiglib.torch_api`` or ``pysiglib.jax_api`` variants and do not expose explicit backpropagation
    functions.

.. toctree::
   :titlesonly:

   backprop/transform_path_backprop
   backprop/sig_backprop
   backprop/ew_sig_backprop
   backprop/sig_combine_backprop
   backprop/sig_join_backprop
   backprop/sig_coef_backprop
   backprop/sig_to_log_sig_backprop
   backprop/logsig_to_sig_backprop
   backprop/log_sig_combine_backprop
   backprop/log_sig_join_backprop
   backprop/sig_kernel_backprop
   backprop/sig_kernel_gram_backprop
   backprop/branched_sig_kernel_backprop
   backprop/branched_sig_kernel_gram_backprop
   backprop/branched_sig_backprop
   backprop/branched_sig_coef_backprop
   backprop/branched_sig_to_log_sig_backprop
   backprop/branched_sig_combine_backprop
   backprop/linear_log_sig_backprop
   backprop/linear_branched_sig_backprop
   backprop/linear_branched_log_sig_backprop
   backprop/branched_sig_join_backprop
   backprop/branched_log_sig_join_backprop
