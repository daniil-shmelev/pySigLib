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

from .jax_api import (
    sig, sig_combine, transform_path,
    sig_to_log_sig, logsig_to_sig, log_sig, log_sig_combine,
    sig_join, log_sig_join, linear_sig,
    linear_log_sig, linear_branched_sig, linear_branched_log_sig,
    branched_sig_join, branched_log_sig_join,
    sig_coef, branched_sig_coef, sig_kernel, sig_kernel_gram,
    branched_sig_kernel, branched_sig_kernel_gram,
    sig_score, expected_sig_score, sig_mmd,
    branched_sig_score, expected_branched_sig_score, branched_sig_mmd,
    branched_sig, branched_sig_combine,
    branched_sig_to_log_sig, branched_log_sig,
)
from .static_kernels_jax import (
    LinearKernel, ScaledLinearKernel, RBFKernel,
    PolynomialKernel, Matern12Kernel, Matern32Kernel, Matern52Kernel,
    RationalQuadraticKernel,
)

# Re-export non-differentiable utilities from base pysiglib
from ..sig_length import sig_length, log_sig_length
from ..words import (
    words_of_length, words, lyndon_words_of_length, lyndon_words, is_lyndon,
    word_to_idx, idx_to_word, lyndon_word_to_idx, idx_to_lyndon_word,
)
from ..trees import (
    trees, trees_of_order, tree_to_idx, idx_to_tree,
    forests, forest_to_idx, idx_to_forest,
    lyndon_forests, lyndon_forest_to_idx, idx_to_lyndon_forest,
)
from ..sig_coef import extract_sig_coef
from ..log_sig import set_cache_dir, prepare_log_sig, clear_cache
from ..branched_sig import prepare_branched_sig, branched_sig_length
from ..branched_log_sig import branched_log_sig_length, prepare_branched_log_sig
from ..branched_sig_coef import extract_branched_sig_coef, prepare_branched_sig_coef
from ..load_siglib import SYSTEM, BUILT_WITH_CUDA, BUILT_WITH_AVX, BUILT_WITH_JAX_FFI

# ``Context`` is shared with the base API for API parity; ``StaticKernel`` is
# JAX-native (``__call__(self, x, y) -> gram``; autodiff handles gradients).
from ..static_kernels import Context
from .static_kernels_jax import StaticKernel

from ..streams import (
    SigStream as _SigStream,
    LogSigStream as _LogSigStream,
    SigWindowStream as _SigWindowStream,
    LogSigWindowStream as _LogSigWindowStream,
    BranchedSigStream as _BranchedSigStream,
    BranchedSigWindowStream as _BranchedSigWindowStream,
    BranchedLogSigStream as _BranchedLogSigStream,
    BranchedLogSigWindowStream as _BranchedLogSigWindowStream,
)


class SigStream(_SigStream):
    __doc__ = _SigStream.__doc__

    def __init__(self, dimension: int, degree: int, *, scalar_term: bool = False,
                 method="auto", ps_split=None, n_jobs: int = 1):
        super().__init__(dimension, degree, scalar_term=scalar_term, n_jobs=n_jobs,
                         method=method, ps_split=ps_split,
                         _sig_join=sig_join, _sig_combine=sig_combine, _sig=sig)


class LogSigStream(_LogSigStream):
    __doc__ = _LogSigStream.__doc__

    def __init__(self, dimension: int, degree: int, *, method: int = 2,
                 sig_method="auto", ps_split=None, n_jobs: int = 1):
        super().__init__(dimension, degree, method=method, n_jobs=n_jobs,
                         sig_method=sig_method, ps_split=ps_split,
                         _log_sig_join=log_sig_join, _log_sig_combine=log_sig_combine,
                         _log_sig=log_sig)


class SigWindowStream(_SigWindowStream):
    __doc__ = _SigWindowStream.__doc__

    def __init__(self, dimension: int, degree: int, window_size: int,
                 *,
                 stride: int = 1, scalar_term: bool = False,
                 method="auto", ps_split=None, n_jobs: int = 1):
        super().__init__(dimension, degree, window_size, stride=stride,
                         scalar_term=scalar_term, n_jobs=n_jobs,
                         method=method, ps_split=ps_split, _sig=sig)


class LogSigWindowStream(_LogSigWindowStream):
    __doc__ = _LogSigWindowStream.__doc__

    def __init__(self, dimension: int, degree: int, window_size: int,
                 *,
                 stride: int = 1, method: int = 2,
                 sig_method="auto", ps_split=None, n_jobs: int = 1):
        super().__init__(dimension, degree, window_size, stride=stride,
                         method=method, n_jobs=n_jobs,
                         sig_method=sig_method, ps_split=ps_split, _log_sig=log_sig)


class BranchedSigStream(_BranchedSigStream):
    __doc__ = _BranchedSigStream.__doc__

    def __init__(self, dimension: int, degree: int,
                 *,
                 planar: bool = False, scalar_term: bool = False, n_jobs: int = 1):
        super().__init__(dimension, degree, planar=planar, scalar_term=scalar_term,
                         n_jobs=n_jobs, _branched_sig=branched_sig,
                         _branched_sig_combine=branched_sig_combine)


class BranchedSigWindowStream(_BranchedSigWindowStream):
    __doc__ = _BranchedSigWindowStream.__doc__

    def __init__(self, dimension: int, degree: int, window_size: int,
                 *,
                 stride: int = 1, planar: bool = False, scalar_term: bool = False,
                 n_jobs: int = 1):
        super().__init__(dimension, degree, window_size, stride=stride, planar=planar,
                         scalar_term=scalar_term, n_jobs=n_jobs, _branched_sig=branched_sig)


class BranchedLogSigStream(_BranchedLogSigStream):
    __doc__ = _BranchedLogSigStream.__doc__

    def __init__(self, dimension: int, degree: int,
                 *,
                 planar: bool = False, scalar_term: bool = False,
                 method=None, n_jobs: int = 1):
        super().__init__(dimension, degree, planar=planar, scalar_term=scalar_term,
                         method=method, n_jobs=n_jobs, _branched_sig=branched_sig,
                         _branched_sig_combine=branched_sig_combine,
                         _branched_sig_to_log_sig=branched_sig_to_log_sig)


class BranchedLogSigWindowStream(_BranchedLogSigWindowStream):
    __doc__ = _BranchedLogSigWindowStream.__doc__

    def __init__(self, dimension: int, degree: int, window_size: int,
                 *,
                 stride: int = 1, planar: bool = False, scalar_term: bool = False,
                 method=None, n_jobs: int = 1):
        super().__init__(dimension, degree, window_size, stride=stride, planar=planar,
                         scalar_term=scalar_term, method=method, n_jobs=n_jobs,
                         _branched_log_sig=branched_log_sig)


__all__ = [
    "SYSTEM", "BUILT_WITH_CUDA", "BUILT_WITH_AVX", "BUILT_WITH_JAX_FFI",
    "branched_sig_score", "expected_branched_sig_score", "branched_sig_mmd",
    "sig", "sig_combine", "transform_path",
    "sig_to_log_sig", "logsig_to_sig", "log_sig", "log_sig_combine",
    "sig_join", "log_sig_join", "linear_sig",
    "linear_log_sig", "linear_branched_sig", "linear_branched_log_sig",
    "branched_sig_join", "branched_log_sig_join",
    "sig_kernel", "sig_kernel_gram",
    "branched_sig_kernel", "branched_sig_kernel_gram",
    "sig_coef", "branched_sig_coef",
    "sig_score", "expected_sig_score", "sig_mmd",
    "branched_sig", "branched_sig_combine",
    "branched_sig_to_log_sig", "branched_log_sig",
    "prepare_branched_sig", "prepare_branched_log_sig", "prepare_branched_sig_coef",
    "branched_sig_length", "branched_log_sig_length",
    "sig_length", "log_sig_length",
    "words_of_length", "words", "lyndon_words_of_length", "lyndon_words",
    "is_lyndon", "word_to_idx", "idx_to_word",
    "lyndon_word_to_idx", "idx_to_lyndon_word",
    "trees", "trees_of_order", "tree_to_idx", "idx_to_tree",
    "forests", "forest_to_idx", "idx_to_forest",
    "lyndon_forests", "lyndon_forest_to_idx", "idx_to_lyndon_forest",
    "extract_sig_coef", "extract_branched_sig_coef",
    "set_cache_dir", "prepare_log_sig", "clear_cache",
    "Context", "StaticKernel",
    "LinearKernel", "ScaledLinearKernel", "RBFKernel",
    "PolynomialKernel", "Matern12Kernel", "Matern32Kernel", "Matern52Kernel",
    "RationalQuadraticKernel",
    "SigStream", "LogSigStream", "SigWindowStream", "LogSigWindowStream",
    "BranchedSigStream", "BranchedSigWindowStream",
    "BranchedLogSigStream", "BranchedLogSigWindowStream",
    "signature",
]

signature = sig
