# Copyright 2025 Daniil Shmelev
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

import os
import ctypes as ct
from contextlib import contextmanager
import functools
import numpy as np
import torch
import pytest
import pysiglib

def check_sig_methods(path, degree, variants, *, scalar_term=False, backward=True, tol=None, **options):
    expected = pysiglib.sig(path, degree, scalar_term=scalar_term, method="horner", **options)
    if tol is None:
        tol = 2e-5 if path.dtype == torch.float32 else 2e-11
    if backward:
        rng = torch.Generator(device=path.device).manual_seed(713)
        seeds = torch.randn(expected.shape, generator=rng, dtype=path.dtype, device=path.device)
        reference = pysiglib.sig_backprop(path, expected, seeds, degree, method="horner", **options)
    for method, split in variants:
        args = dict(method=method, ps_split=split, **options)
        actual = pysiglib.sig(path, degree, scalar_term=scalar_term, **args)
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
        if backward:
            grad = pysiglib.sig_backprop(path, actual, seeds, degree, **args)
            torch.testing.assert_close(grad, reference, atol=tol, rtol=tol)


def highway_targets():
    from pysiglib.load_siglib import CPSIG
    if not hasattr(CPSIG, "cpsig_test_supported_targets"):
        pytest.skip("Target forcing requires a native test build")
    CPSIG.cpsig_test_supported_targets.restype = ct.c_int64
    CPSIG.cpsig_test_target_name.argtypes = [ct.c_int64]
    CPSIG.cpsig_test_target_name.restype = ct.c_char_p
    targets = {}
    remaining = CPSIG.cpsig_test_supported_targets()
    while remaining:
        target = remaining & -remaining
        targets[CPSIG.cpsig_test_target_name(target).decode()] = target
        remaining &= ~target
    assert targets
    return targets


@contextmanager
def force_highway_target(target):
    from pysiglib.load_siglib import CPSIG
    CPSIG.cpsig_test_set_target.argtypes = [ct.c_int64]
    assert CPSIG.cpsig_test_set_target(target) == 0
    try:
        yield
    finally:
        assert CPSIG.cpsig_test_set_target(0) == 0


REQUIRE_CUDA = os.environ.get("PYSIGLIB_REQUIRE_CUDA") == "1"
CUDA_AVAILABLE = pysiglib.BUILT_WITH_CUDA and torch.cuda.is_available()

if REQUIRE_CUDA and not CUDA_AVAILABLE:
    raise pytest.UsageError(
        "PYSIGLIB_REQUIRE_CUDA=1 but CUDA is unavailable or disabled. "
        f"BUILT_WITH_CUDA={pysiglib.BUILT_WITH_CUDA}, "
        f"torch.cuda.is_available()={torch.cuda.is_available()}"
    )


def check_close(a, b, atol=None, single_atol=None, double_atol=None):
    """Compare arrays/tensors element-wise within tolerance.

    If atol is given, uses it directly.
    Otherwise auto-selects based on dtype:
      float32 -> single_atol (default 1e-4)
      float64 -> double_atol (default 1e-10)
    """
    a_ = a.detach().cpu().numpy() if hasattr(a, 'cpu') else np.asarray(a)
    b_ = b.detach().cpu().numpy() if hasattr(b, 'cpu') else np.asarray(b)
    if atol is None:
        s = single_atol if single_atol is not None else 1e-4
        d = double_atol if double_atol is not None else 1e-10
        # Use loose tolerance if either operand is float32
        atol = s if (a_.dtype == np.float32 or b_.dtype == np.float32) else d
    max_diff = np.max(np.abs(a_ - b_))
    assert not max_diff > atol, f"Max diff: {max_diff}"


skip_no_cuda = pytest.mark.skipif(
    not CUDA_AVAILABLE,
    reason="CUDA not available or disabled"
)

skip_no_jax_ffi = pytest.mark.skipif(
    not pysiglib.BUILT_WITH_JAX_FFI,
    reason="pysiglib built without JAX FFI"
)

DEVICES = ["cpu"] + (["cuda"] if CUDA_AVAILABLE else [])


def require_jax_ffi(*, enable_x64=False):
    """Skip if JAX FFI was not built or JAX is not installed; return (jax, jnp, jax_api)."""
    if not pysiglib.BUILT_WITH_JAX_FFI:
        pytest.skip("pysiglib built without JAX FFI")
    jax = pytest.importorskip("jax")
    if enable_x64:
        jax.config.update("jax_enable_x64", True)
    jnp = pytest.importorskip("jax.numpy")
    jax_api = pytest.importorskip("pysiglib.jax_api")
    return jax, jnp, jax_api


def finite_difference_sig_kernel(
    x1, x2, dyadic_order, *, time_aug=False, lead_lag=False, static_kernel=None, eps=1e-6
):
    """Central finite-difference gradient of sig_kernel(x1, x2) w.r.t. x1 in float64."""
    x1_d = x1.detach().to(device="cpu", dtype=torch.float64).contiguous()
    x2_d = x2.detach().to(device="cpu", dtype=torch.float64).contiguous()
    squeeze = x1_d.ndim == 2
    if squeeze:
        x1_d = x1_d.unsqueeze(0)
        x2_d = x2_d.unsqueeze(0)
    batch_size, length, dim = x1_d.shape
    out = np.empty((batch_size, length, dim), dtype=np.float64)

    for i in range(length):
        for d in range(dim):
            x_plus = x1_d.clone()
            x_minus = x1_d.clone()
            x_plus[:, i, d] += eps
            x_minus[:, i, d] -= eps
            k_plus = pysiglib.sig_kernel(
                x_plus, x2_d, dyadic_order=dyadic_order,
                time_aug=time_aug, lead_lag=lead_lag, static_kernel=static_kernel,
            )
            k_minus = pysiglib.sig_kernel(
                x_minus, x2_d, dyadic_order=dyadic_order,
                time_aug=time_aug, lead_lag=lead_lag, static_kernel=static_kernel,
            )
            out[:, i, d] = (k_plus - k_minus).numpy() / (2.0 * eps)
    return out[0] if squeeze else out


def finite_difference_sig_kernel_gram(
    x1, x2, dyadic_order, *, time_aug=False, lead_lag=False, static_kernel=None, eps=1e-6
):
    """Central finite-difference gradient of sig_kernel_gram(x1, x2).sum() w.r.t. x1 in float64."""
    x1_d = x1.detach().to(device="cpu", dtype=torch.float64).contiguous()
    x2_d = x2.detach().to(device="cpu", dtype=torch.float64).contiguous()
    if x1_d.ndim == 2:
        x1_d = x1_d.unsqueeze(0)
        x2_d = x2_d.unsqueeze(0)
    batch_size, length, dim = x1_d.shape
    out = np.empty((batch_size, length, dim), dtype=np.float64)

    for i in range(length):
        for d in range(dim):
            x_plus = x1_d.clone()
            x_minus = x1_d.clone()
            x_plus[:, i, d] += eps
            x_minus[:, i, d] -= eps
            k_plus = pysiglib.sig_kernel_gram(
                x_plus, x2_d, dyadic_order=dyadic_order,
                time_aug=time_aug, lead_lag=lead_lag, static_kernel=static_kernel,
            )
            k_minus = pysiglib.sig_kernel_gram(
                x_minus, x2_d, dyadic_order=dyadic_order,
                time_aug=time_aug, lead_lag=lead_lag, static_kernel=static_kernel,
            )
            out[:, i, d] = ((k_plus - k_minus).numpy() / (2.0 * eps)).sum(axis=1)
    return out


class FallbackStaticKernel(pysiglib.StaticKernel):
    """Subclass of StaticKernel that forces the generic gram fallback path."""

    def __init__(self, inner):
        self.inner = inner

    def __call__(self, ctx, x, y):
        return self.inner(ctx, x, y)

    def grad_x(self, ctx, derivs):
        return self.inner.grad_x(ctx, derivs)

    def grad_y(self, ctx, derivs):
        return self.inner.grad_y(ctx, derivs)


def make_fused_static_kernel(kind):
    kernels = {
        "none": (None, pysiglib.LinearKernel()),
        "linear": (pysiglib.LinearKernel(), pysiglib.LinearKernel()),
        "scaled": (pysiglib.ScaledLinearKernel(0.7), pysiglib.ScaledLinearKernel(0.7)),
        "scaled_zero": (pysiglib.ScaledLinearKernel(0.0), pysiglib.ScaledLinearKernel(0.0)),
        "rbf": (pysiglib.RBFKernel(0.8), pysiglib.RBFKernel(0.8)),
    }
    sk, inner = kernels[kind]
    return sk, FallbackStaticKernel(inner)


def make_brownian_paths(seed, shape, dtype, *, device=None):
    rng = np.random.default_rng(seed)
    arr = np.cumsum(rng.standard_normal(shape) / np.sqrt(max(shape[-2], 1)) * 0.4, axis=-2)
    if shape[-2] > 0:
        arr[..., 0, :] = 0.0
    if device is None and dtype in (np.float32, np.float64):
        return np.ascontiguousarray(arr, dtype=dtype)
    if dtype in ("float32", np.float32, torch.float32):
        t_dtype = torch.float32
    else:
        t_dtype = torch.float64
    return torch.tensor(arr, dtype=t_dtype, device=device or "cpu")


def assert_device(tensor, device):
    """Assert a tensor is on the expected device."""
    assert tensor.device.type == device, f"Expected device '{device}', got '{tensor.device.type}'"


_FIXTURE_DIR = os.path.join(os.path.dirname(__file__), "fixtures")


@functools.lru_cache(maxsize=None)
def load_fixtures(filename):
    """Load pre-computed reference data from a fixture file (cached)."""
    path = os.path.join(_FIXTURE_DIR, filename)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Fixture file not found: {path}\n"
            f"Run the scripts in tests/fixtures/ to generate it."
        )
    return dict(np.load(path, allow_pickle=False))


@pytest.fixture(autouse=True)
def _isolate_global_rng():
    """Keep tests deterministic and order-independent without import-time global seeding."""
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    np.random.seed(42)
    torch.manual_seed(42)
    try:
        yield
    finally:
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


@pytest.fixture(autouse=True)
def _skip_on_cuda_oom():
    """Convert CUDA out-of-memory errors into test skips."""
    try:
        yield
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            if REQUIRE_CUDA:
                raise
            pytest.skip(f"Insufficient GPU memory: {e}")
        raise
