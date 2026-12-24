Torch API
========================

.. meta::
   :description: Use pySigLib path signatures, log signatures, and signature kernels with differentiable PyTorch tensors.

.. versionadded:: v0.2

pySigLib provides a torch API which exposes the same forward functions as ``pysiglib``, but makes them PyTorch differentiable.
Just import

.. code-block:: python

    import pysiglib.torch_api as pysiglib

.. note::

    Explicit ``*_backprop`` functions are intentionally omitted from ``pysiglib.torch_api`` because gradients are
    computed automatically through PyTorch autograd (e.g. ``loss.backward()`` or ``torch.autograd.grad``).
    First-order differentiation is supported; second-order differentiation (``create_graph=True``) raises
    ``NotImplementedError``.

