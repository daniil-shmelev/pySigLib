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

from ._sig import sig, sig_combine, transform_path, sig_join, linear_sig, sig_coef
from ._ew_sig import ew_sig, ew_log_sig
from ._log_sig import (
    sig_to_log_sig, logsig_to_sig, log_sig, log_sig_combine,
    log_sig_join, linear_log_sig,
)
from ._branched import (
    branched_sig, branched_sig_combine, branched_sig_coef,
    branched_sig_to_log_sig, branched_log_sig,
    linear_branched_sig, linear_branched_log_sig,
    branched_sig_join, branched_log_sig_join,
)
from ._kernels import (
    sig_kernel, sig_kernel_gram,
    branched_sig_kernel, branched_sig_kernel_gram,
)
from ._metrics import (
    sig_score, expected_sig_score, sig_mmd,
    branched_sig_score, expected_branched_sig_score, branched_sig_mmd,
)
from .static_kernels_jax import (
    StaticKernel, LinearKernel, ScaledLinearKernel, RBFKernel,
    PolynomialKernel, Matern12Kernel, Matern32Kernel, Matern52Kernel,
    RationalQuadraticKernel,
)

# Re-export non-differentiable utilities from base pysiglib
from ..basis.sig_length import sig_length, log_sig_length
from ..basis.words import (
    words_of_length, words, lyndon_words_of_length, lyndon_words, is_lyndon,
    word_to_idx, idx_to_word, lyndon_word_to_idx, idx_to_lyndon_word,
)
from ..basis.trees import (
    trees, trees_of_order, tree_to_idx, idx_to_tree,
    forests, forest_to_idx, idx_to_forest,
    lyndon_forests, lyndon_forest_to_idx, idx_to_lyndon_forest,
)
from ..sig.sig_coef import extract_sig_coef
from ..log_sig.log_sig import set_cache_dir, prepare_log_sig, clear_cache
from ..branched.branched_sig import prepare_branched_sig, branched_sig_length
from ..branched.branched_log_sig import branched_log_sig_length, prepare_branched_log_sig
from ..branched.branched_sig_coef import extract_branched_sig_coef, prepare_branched_sig_coef
from ..load_siglib import SYSTEM, BUILT_WITH_CUDA, BUILT_WITH_AVX, BUILT_WITH_JAX_FFI

# ``Context`` is shared with the base API for API parity; ``StaticKernel`` is
# JAX-native (``__call__(self, x, y) -> gram``; autodiff handles gradients).
from ..kernels.static_kernels import Context
from ..streams import _make_backend_streams

(
    SigStream,
    LogSigStream,
    SigWindowStream,
    LogSigWindowStream,
    BranchedSigStream,
    BranchedSigWindowStream,
    BranchedLogSigStream,
    BranchedLogSigWindowStream,
) = _make_backend_streams(
    sig=sig,
    sig_join=sig_join,
    sig_combine=sig_combine,
    log_sig=log_sig,
    log_sig_join=log_sig_join,
    log_sig_combine=log_sig_combine,
    branched_sig=branched_sig,
    branched_sig_combine=branched_sig_combine,
    branched_sig_to_log_sig=branched_sig_to_log_sig,
    branched_log_sig=branched_log_sig,
    module=__name__,
)

__all__ = [
    "SYSTEM", "BUILT_WITH_CUDA", "BUILT_WITH_AVX", "BUILT_WITH_JAX_FFI",
    "branched_sig_score", "expected_branched_sig_score", "branched_sig_mmd",
    "sig", "sig_combine", "transform_path",
    "ew_sig", "ew_log_sig",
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
