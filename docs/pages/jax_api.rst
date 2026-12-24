JAX API
========================

.. meta::
   :description: Use pySigLib path signatures, log signatures, and signature kernels with JAX jit, grad, and vmap.

.. versionadded:: v3.0.0

pySigLib provides a JAX API which exposes all the same functions, but makes them compatible with JAX transformations
(``jax.jit``, ``jax.grad``, ``jax.vmap``). Just import

.. code-block:: python

    import pysiglib.jax_api as pysiglib

The JAX API uses `XLA FFI <https://jax.readthedocs.io/en/latest/ffi.html>`_ to call the same underlying
C++/CUDA library, so performance is on par with the base API. All functions support ``jax.jit`` compilation
and ``jax.grad`` differentiation. Explicit ``*_backprop`` functions are intentionally omitted from
``pysiglib.jax_api`` because gradients are computed via ``jax.grad`` and ``jax.vjp``.

.. note::

    pySigLib must be built with JAX FFI support enabled (requires ``jax >= 0.9.1`` / ``jaxlib >= 0.9.1``, Python 3.11+).
    Install with ``pip install "pysiglib[jax]"`` (or ``pip install "jax>=0.9.1"``) and check
    ``pysiglib.BUILT_WITH_JAX_FFI`` to verify.
