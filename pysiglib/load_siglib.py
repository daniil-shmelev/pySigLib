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

from __future__ import annotations

import atexit
import ctypes
import os
import platform
import warnings
from ctypes import c_char_p, c_void_p

######################################################
# Figure out how pysiglib was built
######################################################

try:
    from . import _config
    from ._config import SYSTEM, BUILT_WITH_AVX
except ImportError as exc:
    raise RuntimeError("Could not import configuration properties from _config.py - package may not have been built correctly.") from exc

try:
    from ._config import BUILT_WITH_JAX_FFI
except ImportError:
    BUILT_WITH_JAX_FFI = False

if SYSTEM != platform.system():
    raise RuntimeError("System on which pySigLib was built does not match the current system - package may not have been built correctly.")

######################################################
# Load cpsig, nanobind module _pysiglib, and optional cusig plugin
######################################################

def native_lib_filename(base_name):
    """Platform-specific filename for a shared library (no directory prefix)."""
    if SYSTEM == 'Windows':
        return f'{base_name}.dll'
    if SYSTEM == 'Linux':
        return f'lib{base_name}.so'
    if SYSTEM == 'Darwin':
        return f'lib{base_name}.dylib'
    raise RuntimeError(f"Unsupported OS: {SYSTEM}")


# winmode=0 on Windows - see https://github.com/NVIDIA/warp/issues/24
def _load_native_lib(directory, base_name):
    path = os.path.join(directory, native_lib_filename(base_name))
    if SYSTEM == 'Windows':
        try:
            return ctypes.CDLL(path, winmode=0)
        except OSError:
            # Repaired wheels register dependency directories with Windows.
            return ctypes.CDLL(path)
    return ctypes.CDLL(path)


DIR_ = os.path.dirname(_config.__file__)
TBB = None
if SYSTEM == 'Windows':
    tbb_path = os.path.join(DIR_, 'tbb12.dll')
    if os.path.isfile(tbb_path):
        TBB = ctypes.CDLL(tbb_path, winmode=0)
CPSIG = _load_native_lib(DIR_, 'cpsig')

# Preloading tbb12 and cpsig above ensures _pysiglib resolves cpsig on Windows.
from . import _pysiglib

CUSIG = None
BUILT_WITH_CUDA = False
PYSIGLIB_CUDA_DIR = None
try:
    import pysiglib_cuda as _cuda_plugin
except ImportError:
    _cuda_plugin = None
if _cuda_plugin is not None:
    from pysiglib._version import __version__ as _pysiglib_version
    try:
        from importlib.metadata import version as _pkg_version, PackageNotFoundError
        try:
            _installed_plugin = _pkg_version("pysiglib-cuda")
        except PackageNotFoundError:
            _installed_plugin = _pysiglib_version  # editable install: trust
    except ImportError:
        _installed_plugin = _pysiglib_version
    if _installed_plugin != _pysiglib_version:
        raise ImportError(
            "pysiglib-cuda " + _installed_plugin + " is installed but pysiglib " +
            _pysiglib_version + " requires pysiglib-cuda==" + _pysiglib_version +
            ". Reinstall the matching plugin (`pip install --force-reinstall "
            "pysiglib[cuda]`) or uninstall pysiglib-cuda to disable the CUDA "
            "backend."
        )
    try:
        from pysiglib_cuda import _config as _cuda_config
        PYSIGLIB_CUDA_DIR = os.path.dirname(_cuda_config.__file__)
    except ImportError:
        PYSIGLIB_CUDA_DIR = os.path.dirname(_cuda_plugin.__file__)
    _cusig_load_err = None
    try:
        CUSIG = _load_native_lib(PYSIGLIB_CUDA_DIR, 'cusig')
    except OSError as exc:
        _cusig_load_err = exc
        # The NVIDIA wheel may be in a different site-packages directory.
        from importlib.metadata import distribution, PackageNotFoundError
        try:
            _blas_dir = distribution("nvidia-cublas-cu12").locate_file("nvidia/cublas")
            if SYSTEM == 'Windows':
                _blas_dll_directory = os.add_dll_directory(str(_blas_dir / 'bin'))
            elif SYSTEM == 'Linux':
                _blas_lt = ctypes.CDLL(str(_blas_dir / 'lib' / 'libcublasLt.so.12'))
                _blas = ctypes.CDLL(str(_blas_dir / 'lib' / 'libcublas.so.12'))
            CUSIG = _load_native_lib(PYSIGLIB_CUDA_DIR, 'cusig')
        except (PackageNotFoundError, OSError) as fallback_exc:
            _cusig_load_err = fallback_exc
    if CUSIG is None:
        warnings.warn(
            f"pysiglib-cuda is installed but its native library could not be loaded "
            f"({_cusig_load_err}); falling back to CPU-only mode.",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        _pysiglib.init_cuda(os.path.join(PYSIGLIB_CUDA_DIR, native_lib_filename('cusig')))
    BUILT_WITH_CUDA = CUSIG is not None

if hasattr(CPSIG, "cpsig_last_error_message"):
    CPSIG.cpsig_last_error_message.argtypes = ()
    CPSIG.cpsig_last_error_message.restype = c_char_p
if BUILT_WITH_CUDA and hasattr(CUSIG, "cusig_last_error_message"):
    CUSIG.cusig_last_error_message.argtypes = ()
    CUSIG.cusig_last_error_message.restype = c_char_p

if BUILT_WITH_CUDA:
    CUSIG.cusig_set_stream.argtypes = (c_void_p,)
    CUSIG.cusig_set_stream.restype = None

    CUSIG.cusig_get_stream.argtypes = ()
    CUSIG.cusig_get_stream.restype = c_void_p

# Library shutdown.
CPSIG.cpsig_shutdown.argtypes = ()
CPSIG.cpsig_shutdown.restype = None

if BUILT_WITH_CUDA:
    CUSIG.cusig_shutdown.argtypes = ()
    CUSIG.cusig_shutdown.restype = None


def _shutdown():
    try:
        _pysiglib._cleanup()
    except Exception:
        pass
    try:
        CPSIG.cpsig_shutdown()
    except Exception:
        pass
    if CUSIG is not None:
        try:
            CUSIG.cusig_shutdown()
        except Exception:
            pass


# Registered after importing _pysiglib so LIFO atexit releases cached Python
# references before nanobind runs its shutdown leak check.
atexit.register(_shutdown)
