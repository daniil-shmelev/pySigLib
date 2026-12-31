# Copyright 2026 Daniil Shmelev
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

from __future__ import annotations

import ctypes
import os
import sys

import numpy as np

from ..load_siglib import (
    BUILT_WITH_CUDA,
    BUILT_WITH_JAX_FFI,
    PYSIGLIB_CUDA_DIR,
    SYSTEM,
    native_lib_filename,
)
from ..basis.sig_length import sig_length, log_sig_length
from ..branched.branched_sig import branched_sig_length
from ..branched.branched_log_sig import branched_log_sig_length

import jax

# jax>=0.9.1 is the first release whose XLA FFI framework version is 0.3,
# matching what our compiled handlers declare. Older jax versions raise a
# cryptic XlaRuntimeError at handler registration; fail early with a clear
# message instead.
_MIN_JAX = (0, 9, 1)


def _parse_version(v):
    out = []
    for part in v.split("."):
        num = ""
        for c in part:
            if c.isdigit():
                num += c
            else:
                break
        if num:
            out.append(int(num))
    return tuple(out)


if _parse_version(jax.__version__)[:3] < _MIN_JAX:
    raise ImportError(
        "pysiglib.jax_api requires jax>=0.9.1 (XLA FFI API 0.3); "
        "found jax==" + jax.__version__ + ". "
        "Install a compatible jax via: pip install 'pysiglib[jax]' "
        "or pip install 'jax>=0.9.1'."
    )

_jax_ffi = jax.ffi


_CPU_LIB = None
_CUDA_LIB = None
_REGISTERED = False

_TARGETS = {
    "sig": {
        "cpu": ("pysiglib_sig_cpu", "PySigLibSigCpu"),
        "cuda": ("pysiglib_sig_cuda", "PySigLibSigCuda"),
    },
    "sig_backprop": {
        "cpu": ("pysiglib_sig_backprop_cpu", "PySigLibSigBackpropCpu"),
        "cuda": ("pysiglib_sig_backprop_cuda", "PySigLibSigBackpropCuda"),
    },
    "ew_sig": {
        "cpu": ("pysiglib_ew_sig_cpu", "PySigLibEwSigCpu"),
        "cuda": ("pysiglib_ew_sig_cuda", "PySigLibEwSigCuda"),
    },
    "ew_sig_backprop": {
        "cpu": ("pysiglib_ew_sig_backprop_cpu", "PySigLibEwSigBackpropCpu"),
        "cuda": ("pysiglib_ew_sig_backprop_cuda", "PySigLibEwSigBackpropCuda"),
    },
    "sig_coef": {
        "cpu": ("pysiglib_sig_coef_cpu", "PySigLibSigCoefCpu"),
        "cuda": ("pysiglib_sig_coef_cuda", "PySigLibSigCoefCuda"),
    },
    "sig_coef_backprop": {
        "cpu": ("pysiglib_sig_coef_backprop_cpu", "PySigLibSigCoefBackpropCpu"),
        "cuda": ("pysiglib_sig_coef_backprop_cuda", "PySigLibSigCoefBackpropCuda"),
    },
    "sig_combine": {
        "cpu": ("pysiglib_sig_combine_cpu", "PySigLibSigCombineCpu"),
        "cuda": ("pysiglib_sig_combine_cuda", "PySigLibSigCombineCuda"),
    },
    "sig_combine_backprop": {
        "cpu": ("pysiglib_sig_combine_backprop_cpu", "PySigLibSigCombineBackpropCpu"),
        "cuda": ("pysiglib_sig_combine_backprop_cuda", "PySigLibSigCombineBackpropCuda"),
    },
    "sig_join": {
        "cpu": ("pysiglib_sig_join_cpu", "PySigLibSigJoinCpu"),
        "cuda": ("pysiglib_sig_join_cuda", "PySigLibSigJoinCuda"),
    },
    "sig_join_backprop": {
        "cpu": ("pysiglib_sig_join_backprop_cpu", "PySigLibSigJoinBackpropCpu"),
        "cuda": ("pysiglib_sig_join_backprop_cuda", "PySigLibSigJoinBackpropCuda"),
    },
    "transform_path": {
        "cpu": ("pysiglib_transform_path_cpu", "PySigLibTransformPathCpu"),
        "cuda": ("pysiglib_transform_path_cuda", "PySigLibTransformPathCuda"),
    },
    "transform_path_backprop": {
        "cpu": ("pysiglib_transform_path_backprop_cpu", "PySigLibTransformPathBackpropCpu"),
        "cuda": ("pysiglib_transform_path_backprop_cuda", "PySigLibTransformPathBackpropCuda"),
    },
    "sig_to_log_sig": {
        "cpu": ("pysiglib_sig_to_log_sig_cpu", "PySigLibSigToLogSigCpu"),
        "cuda": ("pysiglib_sig_to_log_sig_cuda", "PySigLibSigToLogSigCuda"),
    },
    "sig_to_log_sig_backprop": {
        "cpu": ("pysiglib_sig_to_log_sig_backprop_cpu", "PySigLibSigToLogSigBackpropCpu"),
        "cuda": ("pysiglib_sig_to_log_sig_backprop_cuda", "PySigLibSigToLogSigBackpropCuda"),
    },
    "log_sig_combine": {
        "cpu": ("pysiglib_log_sig_combine_cpu", "PySigLibLogSigCombineCpu"),
        "cuda": ("pysiglib_log_sig_combine_cuda", "PySigLibLogSigCombineCuda"),
    },
    "log_sig_combine_backprop": {
        "cpu": ("pysiglib_log_sig_combine_backprop_cpu", "PySigLibLogSigCombineBackpropCpu"),
        "cuda": ("pysiglib_log_sig_combine_backprop_cuda", "PySigLibLogSigCombineBackpropCuda"),
    },
    "log_sig_join": {
        "cpu": ("pysiglib_log_sig_join_cpu", "PySigLibLogSigJoinCpu"),
        "cuda": ("pysiglib_log_sig_join_cuda", "PySigLibLogSigJoinCuda"),
    },
    "log_sig_join_backprop": {
        "cpu": ("pysiglib_log_sig_join_backprop_cpu", "PySigLibLogSigJoinBackpropCpu"),
        "cuda": ("pysiglib_log_sig_join_backprop_cuda", "PySigLibLogSigJoinBackpropCuda"),
    },
    "sig_kernel_pde": {
        "cpu": ("pysiglib_sig_kernel_pde_cpu", "PySigLibSigKernelPdeCpu"),
        "cuda": ("pysiglib_sig_kernel_pde_cuda", "PySigLibSigKernelPdeCuda"),
    },
    "sig_kernel_pde_backprop": {
        "cpu": ("pysiglib_sig_kernel_pde_backprop_cpu", "PySigLibSigKernelPdeBackpropCpu"),
        "cuda": ("pysiglib_sig_kernel_pde_backprop_cuda", "PySigLibSigKernelPdeBackpropCuda"),
    },
    "sig_kernel_poly_pde": {
        "cpu": ("pysiglib_sig_kernel_poly_pde_cpu", "PySigLibSigKernelPolyPdeCpu"),
        "cuda": ("pysiglib_sig_kernel_poly_pde_cuda", "PySigLibSigKernelPolyPdeCuda"),
    },
    "sig_kernel_poly_pde_backprop": {
        "cpu": ("pysiglib_sig_kernel_poly_pde_backprop_cpu", "PySigLibSigKernelPolyPdeBackpropCpu"),
        "cuda": ("pysiglib_sig_kernel_poly_pde_backprop_cuda", "PySigLibSigKernelPolyPdeBackpropCuda"),
    },
    "branched_sig_kernel_poly_corrected_scale": {
        "cpu": ("pysiglib_branched_sig_kernel_poly_corrected_scale_cpu", "PySigLibBranchedSigKernelPolyCorrectedScaleCpu"),
        "cuda": ("pysiglib_branched_sig_kernel_poly_corrected_scale_cuda", "PySigLibBranchedSigKernelPolyCorrectedScaleCuda"),
    },
    "branched_sig_kernel_poly_corrected": {
        "cpu": ("pysiglib_branched_sig_kernel_poly_corrected_cpu", "PySigLibBranchedSigKernelPolyCorrectedCpu"),
        "cuda": ("pysiglib_branched_sig_kernel_poly_corrected_cuda", "PySigLibBranchedSigKernelPolyCorrectedCuda"),
    },
    "branched_sig_kernel_poly_corrected_backprop": {
        "cpu": ("pysiglib_branched_sig_kernel_poly_corrected_backprop_cpu", "PySigLibBranchedSigKernelPolyCorrectedBackpropCpu"),
        "cuda": ("pysiglib_branched_sig_kernel_poly_corrected_backprop_cuda", "PySigLibBranchedSigKernelPolyCorrectedBackpropCuda"),
    },
    "branched_sig_kernel_poly_scale": {
        "cpu": ("pysiglib_branched_sig_kernel_poly_scale_cpu", "PySigLibBranchedSigKernelPolyScaleCpu"),
        "cuda": ("pysiglib_branched_sig_kernel_poly_scale_cuda", "PySigLibBranchedSigKernelPolyScaleCuda"),
    },
    "branched_sig_kernel_poly_pde": {
        "cpu": ("pysiglib_branched_sig_kernel_poly_pde_cpu", "PySigLibBranchedSigKernelPolyPdeCpu"),
        "cuda": ("pysiglib_branched_sig_kernel_poly_pde_cuda", "PySigLibBranchedSigKernelPolyPdeCuda"),
    },
    "branched_sig_kernel_poly_pde_backprop": {
        "cpu": ("pysiglib_branched_sig_kernel_poly_pde_backprop_cpu", "PySigLibBranchedSigKernelPolyPdeBackpropCpu"),
        "cuda": ("pysiglib_branched_sig_kernel_poly_pde_backprop_cuda", "PySigLibBranchedSigKernelPolyPdeBackpropCuda"),
    },
    "branched_sig_kernel_pde": {
        "cpu": ("pysiglib_branched_sig_kernel_pde_cpu", "PySigLibBranchedSigKernelPdeCpu"),
        "cuda": ("pysiglib_branched_sig_kernel_pde_cuda", "PySigLibBranchedSigKernelPdeCuda"),
    },
    "branched_sig_kernel_pde_backprop": {
        "cpu": ("pysiglib_branched_sig_kernel_pde_backprop_cpu", "PySigLibBranchedSigKernelPdeBackpropCpu"),
        "cuda": ("pysiglib_branched_sig_kernel_pde_backprop_cuda", "PySigLibBranchedSigKernelPdeBackpropCuda"),
    },
    "logsig_to_sig": {
        "cpu": ("pysiglib_logsig_to_sig_cpu", "PySigLibLogSigToSigCpu"),
        "cuda": ("pysiglib_logsig_to_sig_cuda", "PySigLibLogSigToSigCuda"),
    },
    "logsig_to_sig_backprop": {
        "cpu": ("pysiglib_logsig_to_sig_backprop_cpu", "PySigLibLogSigToSigBackpropCpu"),
        "cuda": ("pysiglib_logsig_to_sig_backprop_cuda", "PySigLibLogSigToSigBackpropCuda"),
    },
    "log_sig_from_path": {
        "cpu": ("pysiglib_log_sig_from_path_cpu", "PySigLibLogSigFromPathCpu"),
        "cuda": ("pysiglib_log_sig_from_path_cuda", "PySigLibLogSigFromPathCuda"),
    },
    "log_sig_from_path_backprop": {
        "cpu": ("pysiglib_log_sig_from_path_backprop_cpu", "PySigLibLogSigFromPathBackpropCpu"),
        "cuda": ("pysiglib_log_sig_from_path_backprop_cuda", "PySigLibLogSigFromPathBackpropCuda"),
    },
    "branched_sig": {
        "cpu": ("pysiglib_branched_sig_cpu", "PySigLibBranchedSigCpu"),
        "cuda": ("pysiglib_branched_sig_cuda", "PySigLibBranchedSigCuda"),
    },
    "branched_sig_backprop": {
        "cpu": ("pysiglib_branched_sig_backprop_cpu", "PySigLibBranchedSigBackpropCpu"),
        "cuda": ("pysiglib_branched_sig_backprop_cuda", "PySigLibBranchedSigBackpropCuda"),
    },
    "branched_sig_coef": {
        "cpu": ("pysiglib_branched_sig_coef_cpu", "PySigLibBranchedSigCoefCpu"),
        "cuda": ("pysiglib_branched_sig_coef_cuda", "PySigLibBranchedSigCoefCuda"),
    },
    "branched_sig_coef_backprop": {
        "cpu": ("pysiglib_branched_sig_coef_backprop_cpu", "PySigLibBranchedSigCoefBackpropCpu"),
        "cuda": ("pysiglib_branched_sig_coef_backprop_cuda", "PySigLibBranchedSigCoefBackpropCuda"),
    },
    "branched_sig_combine": {
        "cpu": ("pysiglib_branched_sig_combine_cpu", "PySigLibBranchedSigCombineCpu"),
        "cuda": ("pysiglib_branched_sig_combine_cuda", "PySigLibBranchedSigCombineCuda"),
    },
    "branched_log_sig_join": {
        "cpu": ("pysiglib_branched_log_sig_join_cpu", "PySigLibBranchedLogSigJoinCpu"),
        "cuda": ("pysiglib_branched_log_sig_join_cuda", "PySigLibBranchedLogSigJoinCuda"),
    },
    "branched_log_sig_join_backprop": {
        "cpu": ("pysiglib_branched_log_sig_join_backprop_cpu", "PySigLibBranchedLogSigJoinBackpropCpu"),
        "cuda": ("pysiglib_branched_log_sig_join_backprop_cuda", "PySigLibBranchedLogSigJoinBackpropCuda"),
    },
    "branched_sig_combine_backprop": {
        "cpu": ("pysiglib_branched_sig_combine_backprop_cpu", "PySigLibBranchedSigCombineBackpropCpu"),
        "cuda": ("pysiglib_branched_sig_combine_backprop_cuda", "PySigLibBranchedSigCombineBackpropCuda"),
    },
    "branched_sig_to_log_sig": {
        "cpu": ("pysiglib_branched_sig_to_log_sig_cpu", "PySigLibBranchedSigToLogSigCpu"),
        "cuda": ("pysiglib_branched_sig_to_log_sig_cuda", "PySigLibBranchedSigToLogSigCuda"),
    },
    "branched_sig_to_log_sig_backprop": {
        "cpu": ("pysiglib_branched_sig_to_log_sig_backprop_cpu", "PySigLibBranchedSigToLogSigBackpropCpu"),
        "cuda": ("pysiglib_branched_sig_to_log_sig_backprop_cuda", "PySigLibBranchedSigToLogSigBackpropCuda"),
    },
    "branched_log_sig_from_path": {
        "cpu": ("pysiglib_branched_log_sig_from_path_cpu", "PySigLibBranchedLogSigFromPathCpu"),
        "cuda": ("pysiglib_branched_log_sig_from_path_cuda", "PySigLibBranchedLogSigFromPathCuda"),
    },
    "branched_log_sig_from_path_backprop": {
        "cpu": ("pysiglib_branched_log_sig_from_path_backprop_cpu", "PySigLibBranchedLogSigFromPathBackpropCpu"),
        "cuda": ("pysiglib_branched_log_sig_from_path_backprop_cuda", "PySigLibBranchedLogSigFromPathBackpropCuda"),
    },
}


def _package_dirs():
    dirs = []
    pkg = sys.modules["pysiglib"]

    pkg_file = getattr(pkg, "__file__", None)
    if pkg_file is not None:
        pkg_dir = os.path.dirname(pkg_file)
        if pkg_dir not in dirs:
            dirs.append(pkg_dir)

    for path in getattr(pkg, "__path__", ()):
        if path not in dirs:
            dirs.append(path)

    return dirs


def _find_native_lib(filename: str) -> str:
    for directory in _package_dirs():
        lib_path = os.path.join(directory, filename)
        if os.path.exists(lib_path):
            return lib_path

    searched = ", ".join(_package_dirs())
    raise OSError(
        f"Could not find native library '{filename}' in pysiglib package paths: {searched}"
    )


def _open_cdll(path: str) -> ctypes.CDLL:
    """ctypes.CDLL wrapper that applies winmode=0 on Windows."""
    if SYSTEM == "Windows":
        return ctypes.CDLL(path, winmode=0)
    return ctypes.CDLL(path)


def _preload_windows_dll(path: str) -> None:
    """winmode=0 disables LOAD_LIBRARY_SEARCH_USER_DIRS, so a freshly-loaded
    DLL cannot resolve its imports from its own install directory. Pre-loading
    the sibling puts its handle in the process table, which satisfies the
    loader when it later resolves imports of a dependent DLL.
    """
    if SYSTEM != "Windows":
        return
    try:
        ctypes.CDLL(path, winmode=0)
    except OSError:
        pass


def _load_cpu_ffi_library() -> ctypes.CDLL:
    """Load the base pysiglib wheel's CPU-only JAX FFI library."""
    global _CPU_LIB
    if _CPU_LIB is not None:
        return _CPU_LIB

    if not BUILT_WITH_JAX_FFI:
        raise RuntimeError(
            "pySigLib was built without JAX FFI support. Rebuild after installing jaxlib "
            "so the XLA FFI headers are available at build time."
        )

    if SYSTEM == "Windows":
        try:
            _preload_windows_dll(_find_native_lib(native_lib_filename("cpsig")))
        except OSError:
            pass

    _CPU_LIB = _open_cdll(_find_native_lib(native_lib_filename("pysiglib_jax_ffi_cpu")))
    return _CPU_LIB


def _plugin_has_jax_ffi() -> bool:
    """True only if the pysiglib-cuda plugin shipped a _config.py declaring
    BUILT_WITH_JAX_FFI=True (i.e. the plugin build found jaxlib headers).
    """
    if PYSIGLIB_CUDA_DIR is None:
        return False
    try:
        from pysiglib_cuda import _config as _plugin_config
    except ImportError:
        return False
    return bool(getattr(_plugin_config, "BUILT_WITH_JAX_FFI", False))


def _load_cuda_ffi_library():
    """Load the pysiglib-cuda plugin's CUDA JAX FFI library, or return None
    if the plugin is not installed, was built without JAX FFI, or is missing
    the expected DLL. `ensure_registered` promotes None to a hard error when
    BUILT_WITH_CUDA is True.
    """
    global _CUDA_LIB
    if _CUDA_LIB is not None:
        return _CUDA_LIB

    if not _plugin_has_jax_ffi():
        return None

    lib_path = os.path.join(PYSIGLIB_CUDA_DIR, native_lib_filename("pysiglib_jax_ffi_cuda"))
    if not os.path.exists(lib_path):
        return None

    if SYSTEM == "Windows":
        cusig_path = os.path.join(PYSIGLIB_CUDA_DIR, native_lib_filename("cusig"))
        if os.path.exists(cusig_path):
            _preload_windows_dll(cusig_path)

    _CUDA_LIB = _open_cdll(lib_path)
    return _CUDA_LIB


def _augmented_dim(dimension, time_aug, lead_lag):
    return (2 * dimension if lead_lag else dimension) + (1 if time_aug else 0)


def _normalize_dtype(dtype) -> np.dtype:
    dtype = np.dtype(dtype)
    if dtype not in {np.dtype(np.float32), np.dtype(np.float64)}:
        raise TypeError(f"Only float32 and float64 are supported, got {dtype}.")
    return dtype


def _check_same_dtype(*arrays) -> np.dtype:
    """Validate that every array has a supported float dtype and that all
    arrays share the same dtype. Returns the common dtype."""
    if not arrays:
        raise ValueError("at least one array required")
    dt = _normalize_dtype(arrays[0].dtype)
    for a in arrays[1:]:
        other = _normalize_dtype(a.dtype)
        if other != dt:
            raise TypeError(f"dtype mismatch: {dt} vs {other}")
    return dt


def _target_name(op: str, platform: str) -> str:
    return _TARGETS[op][platform][0]


def ensure_registered() -> None:
    global _REGISTERED
    if _REGISTERED:
        return

    cpu_lib = _load_cpu_ffi_library()
    for op_targets in _TARGETS.values():
        target_name, symbol_name = op_targets["cpu"]
        _jax_ffi.register_ffi_target(
            target_name,
            _jax_ffi.pycapsule(getattr(cpu_lib, symbol_name)),
            platform="cpu",
        )

    if BUILT_WITH_CUDA:
        cuda_lib = _load_cuda_ffi_library()
        if cuda_lib is None:
            raise RuntimeError(
                "pysiglib-cuda is installed but its JAX FFI CUDA library is missing. "
                "The plugin likely pre-dates the JAX FFI split, or its build could not "
                "locate jaxlib headers. Install jaxlib and reinstall the plugin:\n"
                "    pip install 'jaxlib>=0.9.1'\n"
                "    pip install --no-cache-dir --force-reinstall 'pysiglib-cuda'"
            )
        for op_targets in _TARGETS.values():
            if "cuda" not in op_targets:
                continue
            target_name, symbol_name = op_targets["cuda"]
            _jax_ffi.register_ffi_target(
                target_name,
                _jax_ffi.pycapsule(getattr(cuda_lib, symbol_name)),
                platform="CUDA",
            )

    _REGISTERED = True


def _output_shape(path_shape, out_len, lead_lag, stream) -> tuple[int, ...]:
    steps = (2 if lead_lag else 1) * max(path_shape[-2] - 1, 0)
    return (*path_shape[:-2], *((steps,) if stream else ()), out_len)


def _sig_shape(path_shape, degree: int, time_aug: bool, lead_lag: bool, stream: bool) -> tuple[int, ...]:
    dimension = path_shape[-1]
    out_len = sig_length(_augmented_dim(dimension, time_aug, lead_lag), degree, scalar_term=True)
    if out_len == 0:
        raise ValueError("Signature length overflow.")
    return _output_shape(path_shape, out_len, lead_lag, stream)


def _make_ffi_call(op_name, inputs, out_type, call_kwargs, vmap_method="broadcast_all"):
    cpu_call = _jax_ffi.ffi_call(_target_name(op_name, "cpu"), out_type, vmap_method=vmap_method)
    if BUILT_WITH_CUDA and "cuda" in _TARGETS[op_name]:
        cuda_call = _jax_ffi.ffi_call(_target_name(op_name, "cuda"), out_type, vmap_method=vmap_method)
        return jax.lax.platform_dependent(
            *inputs,
            cpu=lambda *args: cpu_call(*args, **call_kwargs),
            cuda=lambda *args: cuda_call(*args, **call_kwargs),
        )
    return cpu_call(*inputs, **call_kwargs)


# ---------------------------------------------------------------------------
# sig
# ---------------------------------------------------------------------------

def sig_ffi_call(path, correction, degree, time_aug, lead_lag, end_time, n_jobs, method, ps_split, stream):
    _check_same_dtype(path, correction)
    out_type = jax.ShapeDtypeStruct(_sig_shape(path.shape, degree, time_aug, lead_lag, stream), path.dtype)
    call_kwargs = dict(degree=np.int64(degree), time_aug=np.bool_(time_aug), lead_lag=np.bool_(lead_lag),
                       end_time=np.float64(end_time), n_jobs=np.int64(n_jobs),
                       method=np.int32(method), ps_split=np.uint64(ps_split), stream=np.bool_(stream))
    return _make_ffi_call("sig", (path, correction), out_type, call_kwargs,
                          vmap_method="sequential" if correction.size else "broadcast_all")


def sig_backprop_ffi_call(path, sig_, cotangent, correction, degree, time_aug, lead_lag, end_time, n_jobs, method, ps_split, stream):
    _check_same_dtype(path, sig_, cotangent, correction)
    out_type = jax.ShapeDtypeStruct(path.shape, path.dtype)
    call_kwargs = dict(degree=np.int64(degree), time_aug=np.bool_(time_aug), lead_lag=np.bool_(lead_lag),
                       end_time=np.float64(end_time), n_jobs=np.int64(n_jobs),
                       method=np.int32(method), ps_split=np.uint64(ps_split), stream=np.bool_(stream))
    return _make_ffi_call("sig_backprop", (path, sig_, cotangent, correction), out_type, call_kwargs,
                          vmap_method="sequential" if correction.size else "broadcast_all")


# ---------------------------------------------------------------------------
# ew_sig
# ---------------------------------------------------------------------------

def _ew_sig_attributes(degree, time_aug, end_time, dyadic_order, n_jobs, stream):
    return dict(degree=np.int64(degree), time_aug=np.bool_(time_aug), end_time=np.float64(end_time),
                dyadic_order=np.int64(dyadic_order), n_jobs=np.int64(n_jobs), stream=np.bool_(stream))


def ew_sig_ffi_call(path, blocks, clock, degree, time_aug, end_time, dyadic_order, n_jobs, stream):
    _check_same_dtype(path, blocks, clock)
    out_type = jax.ShapeDtypeStruct(_sig_shape(path.shape, degree, time_aug, False, stream), path.dtype)
    return _make_ffi_call("ew_sig", (path, blocks, clock), out_type,
                          _ew_sig_attributes(degree, time_aug, end_time, dyadic_order, n_jobs, stream))


def ew_sig_backprop_ffi_call(path, blocks, clock, sig_, cotangent, degree, time_aug, end_time, dyadic_order, n_jobs, stream):
    _check_same_dtype(path, blocks, clock, sig_, cotangent)
    out_type = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (path, blocks, clock))
    return _make_ffi_call("ew_sig_backprop", (path, blocks, clock, sig_, cotangent), out_type,
                          _ew_sig_attributes(degree, time_aug, end_time, dyadic_order, n_jobs, stream))


# ---------------------------------------------------------------------------
# sig_coef
# ---------------------------------------------------------------------------

def sig_coef_ffi_call(path, words, time_aug, lead_lag, end_time, n_jobs, method, prefixes):
    _normalize_dtype(path.dtype)
    width = sum(max(len(word), 1) for word in words) if prefixes else len(words)
    out_type = jax.ShapeDtypeStruct((*path.shape[:-2], width), path.dtype)
    call_kwargs = dict(
        indices=np.asarray([index for word in words for index in word], dtype=np.uint64),
        degrees=np.asarray([len(word) for word in words], dtype=np.uint64),
        time_aug=np.bool_(time_aug), lead_lag=np.bool_(lead_lag),
        end_time=np.float64(end_time), n_jobs=np.int64(n_jobs), method=np.int64(method),
    )
    return _make_ffi_call("sig_coef", (path,), out_type, call_kwargs)


def sig_coef_backprop_ffi_call(path, coefs, cotangent, words, time_aug, lead_lag, end_time, n_jobs, method):
    _check_same_dtype(path, coefs, cotangent)
    out_type = jax.ShapeDtypeStruct(path.shape, path.dtype)
    call_kwargs = dict(
        indices=np.asarray([index for word in words for index in word], dtype=np.uint64),
        degrees=np.asarray([len(word) for word in words], dtype=np.uint64),
        time_aug=np.bool_(time_aug), lead_lag=np.bool_(lead_lag),
        end_time=np.float64(end_time), n_jobs=np.int64(n_jobs), method=np.int64(method),
    )
    return _make_ffi_call("sig_coef_backprop", (path, coefs, cotangent), out_type, call_kwargs)


# ---------------------------------------------------------------------------
# sig_combine
# ---------------------------------------------------------------------------

def sig_combine_ffi_call(sig1, sig2, dimension, degree, n_jobs):
    _check_same_dtype(sig1, sig2)
    out_type = jax.ShapeDtypeStruct(sig1.shape, sig1.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), degree=np.int64(degree), n_jobs=np.int64(n_jobs))
    return _make_ffi_call("sig_combine", (sig1, sig2), out_type, call_kwargs)


def sig_combine_backprop_ffi_call(cotangent, sig1, sig2, dimension, degree, n_jobs):
    _check_same_dtype(cotangent, sig1, sig2)
    grad_type = jax.ShapeDtypeStruct(sig1.shape, sig1.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), degree=np.int64(degree), n_jobs=np.int64(n_jobs))
    return _make_ffi_call("sig_combine_backprop", (cotangent, sig1, sig2), (grad_type, grad_type), call_kwargs)


# ---------------------------------------------------------------------------
# sig_join
# ---------------------------------------------------------------------------

def sig_join_ffi_call(sig_arr, displacement, dimension, degree, prepend, n_jobs):
    _check_same_dtype(sig_arr, displacement)
    out_type = jax.ShapeDtypeStruct(sig_arr.shape, sig_arr.dtype)
    call_kwargs = dict(
        dimension=np.int64(dimension), degree=np.int64(degree),
        prepend=np.bool_(prepend), n_jobs=np.int64(n_jobs),
    )
    return _make_ffi_call("sig_join", (sig_arr, displacement), out_type, call_kwargs)


def sig_join_backprop_ffi_call(cotangent, sig_arr, displacement, dimension, degree, prepend, n_jobs):
    _check_same_dtype(cotangent, sig_arr, displacement)
    grad_sig = jax.ShapeDtypeStruct(sig_arr.shape, sig_arr.dtype)
    grad_disp = jax.ShapeDtypeStruct(displacement.shape, displacement.dtype)
    call_kwargs = dict(
        dimension=np.int64(dimension), degree=np.int64(degree),
        prepend=np.bool_(prepend), n_jobs=np.int64(n_jobs),
    )
    return _make_ffi_call(
        "sig_join_backprop", (cotangent, sig_arr, displacement), (grad_sig, grad_disp), call_kwargs
    )


# ---------------------------------------------------------------------------
# transform_path
# ---------------------------------------------------------------------------

def _transform_path_out_shape(path_shape, time_aug, lead_lag):
    length = path_shape[-2]
    dimension = path_shape[-1]
    out_length = (2 * length - 1) if lead_lag else length
    return (*path_shape[:-2], out_length, _augmented_dim(dimension, time_aug, lead_lag))


def transform_path_ffi_call(path, time_aug, lead_lag, end_time, n_jobs):
    _normalize_dtype(path.dtype)
    out_type = jax.ShapeDtypeStruct(_transform_path_out_shape(path.shape, time_aug, lead_lag), path.dtype)
    call_kwargs = dict(time_aug=np.bool_(time_aug), lead_lag=np.bool_(lead_lag),
                       end_time=np.float64(end_time), n_jobs=np.int64(n_jobs))
    return _make_ffi_call("transform_path", (path,), out_type, call_kwargs)


def transform_path_backprop_ffi_call(cotangent, orig_dimension, orig_length, time_aug, lead_lag, end_time, n_jobs):
    _normalize_dtype(cotangent.dtype)
    out_shape = (*cotangent.shape[:-2], orig_length, orig_dimension)
    out_type = jax.ShapeDtypeStruct(out_shape, cotangent.dtype)
    call_kwargs = dict(orig_dimension=np.int64(orig_dimension), orig_length=np.int64(orig_length),
                       time_aug=np.bool_(time_aug), lead_lag=np.bool_(lead_lag),
                       end_time=np.float64(end_time), n_jobs=np.int64(n_jobs))
    return _make_ffi_call("transform_path_backprop", (cotangent,), out_type, call_kwargs)


# ---------------------------------------------------------------------------
# sig_to_log_sig
# ---------------------------------------------------------------------------

def sig_to_log_sig_ffi_call(sig_arr, dimension, degree, method, n_jobs):
    _normalize_dtype(sig_arr.dtype)
    if method == 0:
        out_len = sig_length(dimension, degree, scalar_term=True)
    else:
        out_len = log_sig_length(dimension, degree)
    out_type = jax.ShapeDtypeStruct((*sig_arr.shape[:-1], out_len), sig_arr.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), degree=np.int64(degree),
                       method=np.int64(method), n_jobs=np.int64(n_jobs))
    return _make_ffi_call("sig_to_log_sig", (sig_arr,), out_type, call_kwargs)


def sig_to_log_sig_backprop_ffi_call(sig_arr, cotangent, dimension, degree, method, n_jobs):
    _check_same_dtype(sig_arr, cotangent)
    out_type = jax.ShapeDtypeStruct(sig_arr.shape, sig_arr.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), degree=np.int64(degree),
                       method=np.int64(method), n_jobs=np.int64(n_jobs))
    return _make_ffi_call("sig_to_log_sig_backprop", (sig_arr, cotangent), out_type, call_kwargs)


# ---------------------------------------------------------------------------
# log_sig_combine
# ---------------------------------------------------------------------------

def log_sig_combine_ffi_call(ls1, ls2, dimension, degree, n_jobs):
    _check_same_dtype(ls1, ls2)
    out_type = jax.ShapeDtypeStruct(ls1.shape, ls1.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), degree=np.int64(degree), n_jobs=np.int64(n_jobs))
    return _make_ffi_call("log_sig_combine", (ls1, ls2), out_type, call_kwargs)


def log_sig_combine_backprop_ffi_call(cotangent, ls1, ls2, dimension, degree, n_jobs):
    _check_same_dtype(cotangent, ls1, ls2)
    grad_type = jax.ShapeDtypeStruct(ls1.shape, ls1.dtype)
    out_type = (grad_type, grad_type)
    call_kwargs = dict(dimension=np.int64(dimension), degree=np.int64(degree), n_jobs=np.int64(n_jobs))
    return _make_ffi_call("log_sig_combine_backprop", (cotangent, ls1, ls2), out_type, call_kwargs)


# ---------------------------------------------------------------------------
# log_sig_join
# ---------------------------------------------------------------------------

def log_sig_join_ffi_call(log_sig_arr, displacement, dimension, degree, n_jobs):
    _check_same_dtype(log_sig_arr, displacement)
    out_type = jax.ShapeDtypeStruct(log_sig_arr.shape, log_sig_arr.dtype)
    call_kwargs = dict(
        dimension=np.int64(dimension), degree=np.int64(degree), n_jobs=np.int64(n_jobs),
    )
    return _make_ffi_call("log_sig_join", (log_sig_arr, displacement), out_type, call_kwargs)


def log_sig_join_backprop_ffi_call(cotangent, log_sig_arr, displacement, dimension, degree, n_jobs):
    _check_same_dtype(cotangent, log_sig_arr, displacement)
    grad_ls = jax.ShapeDtypeStruct(log_sig_arr.shape, log_sig_arr.dtype)
    grad_disp = jax.ShapeDtypeStruct(displacement.shape, displacement.dtype)
    call_kwargs = dict(
        dimension=np.int64(dimension), degree=np.int64(degree), n_jobs=np.int64(n_jobs),
    )
    return _make_ffi_call(
        "log_sig_join_backprop", (cotangent, log_sig_arr, displacement), (grad_ls, grad_disp), call_kwargs
    )


# ---------------------------------------------------------------------------
# sig_kernel PDE solver
# ---------------------------------------------------------------------------

def sig_kernel_pde_ffi_call(gram, dimension, dyadic_order_1, dyadic_order_2, return_grid, n_jobs):
    _normalize_dtype(gram.dtype)
    if return_grid:
        L1m1, L2m1 = gram.shape[-2], gram.shape[-1]
        gl1 = ((L1m1) << dyadic_order_1) + 1
        gl2 = ((L2m1) << dyadic_order_2) + 1
        out_shape = (*gram.shape[:-2], gl1, gl2)
    else:
        out_shape = gram.shape[:-2]
    out_type = jax.ShapeDtypeStruct(out_shape, gram.dtype)
    call_kwargs = dict(dimension=np.int64(dimension),
                       dyadic_order_1=np.int64(dyadic_order_1),
                       dyadic_order_2=np.int64(dyadic_order_2),
                       return_grid=np.bool_(return_grid), n_jobs=np.int64(n_jobs))
    return _make_ffi_call("sig_kernel_pde", (gram,), out_type, call_kwargs)


def sig_kernel_pde_backprop_ffi_call(gram, derivs, k_grid, dimension, dyadic_order_1, dyadic_order_2, return_grid, n_jobs):
    _check_same_dtype(gram, derivs, k_grid)
    out_type = jax.ShapeDtypeStruct(gram.shape, gram.dtype)
    call_kwargs = dict(dimension=np.int64(dimension),
                       dyadic_order_1=np.int64(dyadic_order_1),
                       dyadic_order_2=np.int64(dyadic_order_2),
                       return_grid=np.bool_(return_grid), n_jobs=np.int64(n_jobs))
    return _make_ffi_call("sig_kernel_pde_backprop", (gram, derivs, k_grid), out_type, call_kwargs)


def sig_kernel_poly_pde_ffi_call(gram, dimension, order, return_grid, n_jobs):
    _normalize_dtype(gram.dtype)
    length1 = gram.shape[-2] + 1
    length2 = gram.shape[-1] + 1
    out_shape = (*gram.shape[:-2], length1, length2) if return_grid else gram.shape[:-2]
    state_shape = (*gram.shape[:-2], gram.shape[-2], gram.shape[-1], 2, order + 1)
    out_type = jax.ShapeDtypeStruct(out_shape, gram.dtype)
    state_type = jax.ShapeDtypeStruct(state_shape, gram.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), order=np.int64(order),
                       return_grid=np.bool_(return_grid), n_jobs=np.int64(n_jobs))
    return _make_ffi_call("sig_kernel_poly_pde", (gram,), (out_type, state_type), call_kwargs)


def sig_kernel_poly_pde_backprop_ffi_call(gram, derivs, state, dimension, order, return_grid, n_jobs):
    _check_same_dtype(gram, derivs, state)
    out_type = jax.ShapeDtypeStruct(gram.shape, gram.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), order=np.int64(order),
                       return_grid=np.bool_(return_grid), n_jobs=np.int64(n_jobs))
    return _make_ffi_call(
        "sig_kernel_poly_pde_backprop", (gram, derivs, state), out_type, call_kwargs)


def _corrected_attributes(dimension, levels, order, n_jobs, **options):
    return dict(dimension=np.int64(dimension), levels=np.int64(levels), order=np.int64(order),
                n_jobs=np.int64(n_jobs), **options)


def branched_sig_kernel_poly_corrected_scale_ffi_call(gen, dimension, levels, order, n_jobs):
    _normalize_dtype(gen.dtype)
    fit = jax.ShapeDtypeStruct((*gen.shape[:-2], 2), gen.dtype)
    return _make_ffi_call("branched_sig_kernel_poly_corrected_scale", (gen,), fit,
                          _corrected_attributes(dimension, levels, order, n_jobs))


def branched_sig_kernel_poly_corrected_ffi_call(gen1, gen2, dimension, levels, order, return_grid, n_jobs):
    _check_same_dtype(gen1, gen2)
    grid = (gen1.shape[-2] + 1, gen2.shape[-2] + 1) if return_grid else ()
    out = jax.ShapeDtypeStruct((*gen1.shape[:-2], *grid), gen1.dtype)
    return _make_ffi_call("branched_sig_kernel_poly_corrected", (gen1, gen2), out,
                          _corrected_attributes(dimension, levels, order, n_jobs, return_grid=np.bool_(return_grid)))


def branched_sig_kernel_poly_corrected_backprop_ffi_call(gen1, gen2, derivs, dimension, levels, order, return_grid, n_jobs):
    """Derivatives with respect to the scaled increments and the logarithms of the scales."""
    _check_same_dtype(gen1, gen2, derivs)
    grads = [jax.ShapeDtypeStruct((*g.shape[:-1], dimension), g.dtype) for g in (gen1, gen2)]
    pulls = [jax.ShapeDtypeStruct(g.shape[:-2], g.dtype) for g in (gen1, gen2)]
    return _make_ffi_call("branched_sig_kernel_poly_corrected_backprop", (gen1, gen2, derivs), (*grads, *pulls),
                          _corrected_attributes(dimension, levels, order, n_jobs, return_grid=np.bool_(return_grid)))


def branched_sig_kernel_poly_scale_ffi_call(gram, n_jobs):
    _normalize_dtype(gram.dtype)
    fit = jax.ShapeDtypeStruct((*gram.shape[:-2], 2), gram.dtype)
    return _make_ffi_call("branched_sig_kernel_poly_scale", (gram,), fit, dict(n_jobs=np.int64(n_jobs)))


def branched_sig_kernel_poly_pde_ffi_call(gram, dimension, return_grid, n_jobs, *, save_state=True):
    _normalize_dtype(gram.dtype)
    length1 = gram.shape[-2] + 1
    length2 = gram.shape[-1] + 1
    out_shape = (*gram.shape[:-2], length1, length2) if return_grid else gram.shape[:-2]
    state_shape = (*gram.shape[:-2], length1, length2) if save_state else (0,)
    out_type = jax.ShapeDtypeStruct(out_shape, gram.dtype)
    state_type = jax.ShapeDtypeStruct(state_shape, gram.dtype)
    call_kwargs = dict(dimension=np.int64(dimension),
                       return_grid=np.bool_(return_grid), n_jobs=np.int64(n_jobs))
    return _make_ffi_call("branched_sig_kernel_poly_pde", (gram,), (out_type, state_type), call_kwargs)


def branched_sig_kernel_poly_pde_backprop_ffi_call(gram, derivs, state, dimension, return_grid, n_jobs):
    _check_same_dtype(gram, derivs, state)
    out_type = jax.ShapeDtypeStruct(gram.shape, gram.dtype)
    call_kwargs = dict(dimension=np.int64(dimension),
                       return_grid=np.bool_(return_grid), n_jobs=np.int64(n_jobs))
    return _make_ffi_call(
        "branched_sig_kernel_poly_pde_backprop", (gram, derivs, state), out_type, call_kwargs)



def branched_sig_kernel_pde_ffi_call(gram, dimension, depth, dyadic_order_1, dyadic_order_2, return_grid, n_jobs):
    _normalize_dtype(gram.dtype)
    if return_grid:
        L1m1, L2m1 = gram.shape[-2], gram.shape[-1]
        gl1 = (L1m1 << dyadic_order_1) + 1
        gl2 = (L2m1 << dyadic_order_2) + 1
        out_shape = (*gram.shape[:-2], gl1, gl2)
    else:
        out_shape = gram.shape[:-2]
    out_type = jax.ShapeDtypeStruct(out_shape, gram.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), depth=np.int64(depth),
                       dyadic_order_1=np.int64(dyadic_order_1),
                       dyadic_order_2=np.int64(dyadic_order_2),
                       return_grid=np.bool_(return_grid), n_jobs=np.int64(n_jobs))
    return _make_ffi_call("branched_sig_kernel_pde", (gram,), out_type, call_kwargs)


def branched_sig_kernel_pde_backprop_ffi_call(gram, derivs, k_stack, dimension, depth, dyadic_order_1, dyadic_order_2, return_grid, n_jobs):
    _check_same_dtype(gram, derivs, k_stack)
    out_type = jax.ShapeDtypeStruct(gram.shape, gram.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), depth=np.int64(depth),
                       dyadic_order_1=np.int64(dyadic_order_1),
                       dyadic_order_2=np.int64(dyadic_order_2),
                       return_grid=np.bool_(return_grid), n_jobs=np.int64(n_jobs))
    return _make_ffi_call("branched_sig_kernel_pde_backprop", (gram, derivs, k_stack), out_type, call_kwargs)


# ---------------------------------------------------------------------------
# logsig_to_sig (tensor exponential)
# ---------------------------------------------------------------------------

def logsig_to_sig_ffi_call(log_sig_arr, dimension, degree, method, n_jobs):
    _normalize_dtype(log_sig_arr.dtype)
    # Output is sig-shaped for every method; for methods 1 and 2 the input
    # is log-sig-shaped (shorter), so `log_sig_arr.shape` can't be reused.
    out_len = sig_length(dimension, degree, scalar_term=True)
    out_type = jax.ShapeDtypeStruct((*log_sig_arr.shape[:-1], out_len), log_sig_arr.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), degree=np.int64(degree),
                       method=np.int64(method), n_jobs=np.int64(n_jobs))
    return _make_ffi_call("logsig_to_sig", (log_sig_arr,), out_type, call_kwargs)


def logsig_to_sig_backprop_ffi_call(log_sig_arr, cotangent, dimension, degree, method, n_jobs):
    _check_same_dtype(log_sig_arr, cotangent)
    out_type = jax.ShapeDtypeStruct(log_sig_arr.shape, log_sig_arr.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), degree=np.int64(degree),
                       method=np.int64(method), n_jobs=np.int64(n_jobs))
    return _make_ffi_call("logsig_to_sig_backprop", (log_sig_arr, cotangent), out_type, call_kwargs)


# ---------------------------------------------------------------------------
# log_sig_from_path (method=3)
# ---------------------------------------------------------------------------

def log_sig_from_path_ffi_call(path, dimension, degree, n_jobs, stream):
    _normalize_dtype(path.dtype)
    out_len = log_sig_length(dimension, degree)
    out_type = jax.ShapeDtypeStruct(_output_shape(path.shape, out_len, False, stream), path.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), degree=np.int64(degree), n_jobs=np.int64(n_jobs), stream=np.bool_(stream))
    return _make_ffi_call("log_sig_from_path", (path,), out_type, call_kwargs)


def log_sig_from_path_backprop_ffi_call(cotangent, path, dimension, degree, n_jobs, stream):
    _check_same_dtype(cotangent, path)
    out_type = jax.ShapeDtypeStruct(path.shape, path.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), degree=np.int64(degree), n_jobs=np.int64(n_jobs), stream=np.bool_(stream))
    return _make_ffi_call("log_sig_from_path_backprop", (cotangent, path), out_type, call_kwargs)


# ---------------------------------------------------------------------------
# branched_sig
# ---------------------------------------------------------------------------

def _branched_sig_shape(path_shape, dimension, max_nodes, time_aug, lead_lag, planar, stream):
    aug_dim = _augmented_dim(dimension, time_aug, lead_lag)
    out_len = branched_sig_length(aug_dim, max_nodes, scalar_term=True, planar=planar)
    if out_len == 0:
        raise ValueError("Branched signature length overflow.")
    return _output_shape(path_shape, out_len, lead_lag, stream)


def branched_sig_ffi_call(path, correction, max_nodes, time_aug, lead_lag, end_time, n_jobs, planar, stream):
    _check_same_dtype(path, correction)
    dimension = path.shape[-1]
    out_type = jax.ShapeDtypeStruct(
        _branched_sig_shape(path.shape, dimension, max_nodes, time_aug, lead_lag, planar, stream), path.dtype)
    call_kwargs = dict(max_nodes=np.int64(max_nodes), time_aug=np.bool_(time_aug), lead_lag=np.bool_(lead_lag),
                       end_time=np.float64(end_time), n_jobs=np.int64(n_jobs), planar=np.bool_(planar),
                       stream=np.bool_(stream))
    return _make_ffi_call("branched_sig", (path, correction), out_type, call_kwargs,
                          vmap_method="sequential" if correction.size else "broadcast_all")


def branched_sig_backprop_ffi_call(path, bsig, cotangent, correction, max_nodes, time_aug, lead_lag, end_time, n_jobs, planar, stream):
    _check_same_dtype(path, bsig, cotangent, correction)
    out_type = jax.ShapeDtypeStruct(path.shape, path.dtype)
    call_kwargs = dict(max_nodes=np.int64(max_nodes), time_aug=np.bool_(time_aug), lead_lag=np.bool_(lead_lag),
                       end_time=np.float64(end_time), n_jobs=np.int64(n_jobs), planar=np.bool_(planar),
                       stream=np.bool_(stream))
    return _make_ffi_call("branched_sig_backprop", (path, bsig, cotangent, correction), out_type, call_kwargs,
                          vmap_method="sequential" if correction.size else "broadcast_all")


def branched_sig_coef_ffi_call(
        path, correction, tree_data, max_nodes, time_aug, lead_lag,
        end_time, n_jobs, planar):
    _check_same_dtype(path, correction)
    out_type = jax.ShapeDtypeStruct(
        (*path.shape[:-2], tree_data[0]), path.dtype)
    call_kwargs = dict(
        max_nodes=np.int64(max_nodes), time_aug=np.bool_(time_aug),
        lead_lag=np.bool_(lead_lag), end_time=np.float64(end_time),
        n_jobs=np.int64(n_jobs), planar=np.bool_(planar),
        tree_data=np.asarray(tree_data, dtype=np.uint64),
    )
    return _make_ffi_call(
        "branched_sig_coef", (path, correction), out_type, call_kwargs,
        vmap_method="sequential" if correction.size else "broadcast_all")


def branched_sig_coef_backprop_ffi_call(
        path, coefs, cotangent, correction, tree_data, max_nodes,
        time_aug, lead_lag, end_time, n_jobs, planar):
    _check_same_dtype(path, coefs, cotangent, correction)
    out_type = jax.ShapeDtypeStruct(path.shape, path.dtype)
    call_kwargs = dict(
        max_nodes=np.int64(max_nodes), time_aug=np.bool_(time_aug),
        lead_lag=np.bool_(lead_lag), end_time=np.float64(end_time),
        n_jobs=np.int64(n_jobs), planar=np.bool_(planar),
        tree_data=np.asarray(tree_data, dtype=np.uint64),
    )
    return _make_ffi_call(
        "branched_sig_coef_backprop",
        (path, coefs, cotangent, correction), out_type, call_kwargs,
        vmap_method="sequential" if correction.size else "broadcast_all")


# ---------------------------------------------------------------------------
# branched_sig_combine
# ---------------------------------------------------------------------------

def branched_sig_combine_ffi_call(bsig1, bsig2, dimension, max_nodes, n_jobs, planar):
    _check_same_dtype(bsig1, bsig2)
    out_type = jax.ShapeDtypeStruct(bsig1.shape, bsig1.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), max_nodes=np.int64(max_nodes),
                       n_jobs=np.int64(n_jobs), planar=np.bool_(planar))
    return _make_ffi_call("branched_sig_combine", (bsig1, bsig2), out_type, call_kwargs)


def branched_log_sig_join_ffi_call(blogsig, displacement, dimension, max_nodes, n_jobs, prepend):
    _check_same_dtype(blogsig, displacement)
    out_type = jax.ShapeDtypeStruct(blogsig.shape, blogsig.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), max_nodes=np.int64(max_nodes),
                       n_jobs=np.int64(n_jobs), prepend=np.bool_(prepend))
    return _make_ffi_call("branched_log_sig_join", (blogsig, displacement), out_type, call_kwargs)


def branched_log_sig_join_backprop_ffi_call(cotangent, blogsig, displacement, dimension, max_nodes, n_jobs, prepend):
    _check_same_dtype(cotangent, blogsig, displacement)
    grad_logsig = jax.ShapeDtypeStruct(blogsig.shape, blogsig.dtype)
    grad_disp = jax.ShapeDtypeStruct(displacement.shape, displacement.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), max_nodes=np.int64(max_nodes),
                       n_jobs=np.int64(n_jobs), prepend=np.bool_(prepend))
    return _make_ffi_call("branched_log_sig_join_backprop", (cotangent, blogsig, displacement), (grad_logsig, grad_disp), call_kwargs)


def branched_sig_combine_backprop_ffi_call(cotangent, bsig1, bsig2, dimension, max_nodes, n_jobs, planar):
    _check_same_dtype(cotangent, bsig1, bsig2)
    grad_type = jax.ShapeDtypeStruct(bsig1.shape, bsig1.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), max_nodes=np.int64(max_nodes),
                       n_jobs=np.int64(n_jobs), planar=np.bool_(planar))
    return _make_ffi_call("branched_sig_combine_backprop", (cotangent, bsig1, bsig2), (grad_type, grad_type), call_kwargs)


# ---------------------------------------------------------------------------
# branched_sig_to_log_sig
# ---------------------------------------------------------------------------

def branched_sig_to_log_sig_ffi_call(
        bsig, dimension, max_nodes, method, n_jobs, planar):
    _normalize_dtype(bsig.dtype)
    out_len = (
        bsig.shape[-1]
        if method == 0
        else branched_log_sig_length(dimension, max_nodes, planar=planar)
    )
    out_type = jax.ShapeDtypeStruct((*bsig.shape[:-1], out_len), bsig.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), max_nodes=np.int64(max_nodes),
                       method=np.int64(method), n_jobs=np.int64(n_jobs),
                       planar=np.bool_(planar))
    return _make_ffi_call("branched_sig_to_log_sig", (bsig,), out_type, call_kwargs)


def branched_sig_to_log_sig_backprop_ffi_call(
        bsig, cotangent, dimension, max_nodes, method, n_jobs, planar):
    _check_same_dtype(bsig, cotangent)
    out_type = jax.ShapeDtypeStruct(bsig.shape, bsig.dtype)
    call_kwargs = dict(dimension=np.int64(dimension), max_nodes=np.int64(max_nodes),
                       method=np.int64(method), n_jobs=np.int64(n_jobs),
                       planar=np.bool_(planar))
    return _make_ffi_call("branched_sig_to_log_sig_backprop", (bsig, cotangent), out_type, call_kwargs)


def branched_log_sig_from_path_ffi_call(
        path, dimension, max_nodes, n_jobs, stream):
    _normalize_dtype(path.dtype)
    out_len = branched_log_sig_length(
        dimension, max_nodes, planar=True)
    out_type = jax.ShapeDtypeStruct(
        _output_shape(path.shape, out_len, False, stream), path.dtype)
    call_kwargs = dict(
        dimension=np.int64(dimension), max_nodes=np.int64(max_nodes),
        n_jobs=np.int64(n_jobs), stream=np.bool_(stream))
    return _make_ffi_call(
        "branched_log_sig_from_path", (path,), out_type, call_kwargs)


def branched_log_sig_from_path_backprop_ffi_call(
        cotangent, path, dimension, max_nodes, n_jobs, stream):
    _check_same_dtype(cotangent, path)
    out_type = jax.ShapeDtypeStruct(path.shape, path.dtype)
    call_kwargs = dict(
        dimension=np.int64(dimension), max_nodes=np.int64(max_nodes),
        n_jobs=np.int64(n_jobs), stream=np.bool_(stream))
    return _make_ffi_call(
        "branched_log_sig_from_path_backprop", (cotangent, path),
        out_type, call_kwargs)
