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

from .load_siglib import SYSTEM, BUILT_WITH_CUDA, BUILT_WITH_AVX, BUILT_WITH_JAX_FFI
from .basis.words import (
    words_of_length, words, lyndon_words_of_length, lyndon_words, is_lyndon,
    word_to_idx, idx_to_word, lyndon_word_to_idx, idx_to_lyndon_word,
)
from .basis.trees import (
    trees, trees_of_order, tree_to_idx, idx_to_tree,
    forests, forest_to_idx, idx_to_forest,
    lyndon_forests, lyndon_forest_to_idx, idx_to_lyndon_forest,
)
from .basis.sig_length import sig_length, log_sig_length
from .sig.sig import sig_combine, sig
from .sig.sig_backprop import sig_backprop, sig_combine_backprop
from .sig.ew_sig import ew_sig, ew_log_sig
from .sig.ew_sig_backprop import ew_sig_backprop
from .sig.linear_sig import linear_sig
from .log_sig.linear_log_sig import linear_log_sig, linear_log_sig_backprop
from .branched.linear_branched_sig import linear_branched_sig, linear_branched_sig_backprop
from .branched.linear_branched_log_sig import linear_branched_log_sig, linear_branched_log_sig_backprop
from .branched.branched_sig_join import branched_sig_join, branched_sig_join_backprop
from .branched.branched_log_sig_join import branched_log_sig_join, branched_log_sig_join_backprop
from .sig.sig_join import sig_join
from .sig.sig_join_backprop import sig_join_backprop
from .log_sig.log_sig_join import log_sig_join
from .log_sig.log_sig_join_backprop import log_sig_join_backprop
from .sig.sig_coef import extract_sig_coef, sig_coef
from .sig.sig_coef_backprop import sig_coef_backprop
from .log_sig.log_sig import set_cache_dir, prepare_log_sig, clear_cache, sig_to_log_sig, log_sig
from .log_sig.log_sig_backprop import sig_to_log_sig_backprop
from .log_sig.logsig_to_sig import logsig_to_sig
from .log_sig.logsig_to_sig_backprop import logsig_to_sig_backprop
from .log_sig.log_sig_combine import log_sig_combine, log_sig_combine_backprop
from .kernels.sig_kernel import sig_kernel, sig_kernel_gram
from .kernels.sig_kernel_backprop import sig_kernel_backprop, sig_kernel_gram_backprop
from .kernels.branched_sig_kernel import branched_sig_kernel, branched_sig_kernel_gram
from .kernels.branched_sig_kernel_backprop import branched_sig_kernel_backprop, branched_sig_kernel_gram_backprop
from .kernels.sig_metrics import sig_score, expected_sig_score, sig_mmd
from .kernels.branched_sig_metrics import branched_sig_mmd, branched_sig_score, expected_branched_sig_score
from .sig.transform_path import transform_path
from .sig.transform_path_backprop import transform_path_backprop
from .kernels.static_kernels import Context, StaticKernel, LinearKernel, ScaledLinearKernel, RBFKernel, PolynomialKernel, Matern12Kernel, Matern32Kernel, Matern52Kernel, RationalQuadraticKernel
from .branched.branched_sig import prepare_branched_sig, branched_sig, branched_sig_combine, branched_sig_length
from .branched.branched_sig_backprop import branched_sig_backprop, branched_sig_combine_backprop
from .branched.branched_sig_coef import extract_branched_sig_coef, prepare_branched_sig_coef, branched_sig_coef
from .branched.branched_sig_coef_backprop import branched_sig_coef_backprop
from .branched.branched_log_sig import (branched_log_sig, branched_log_sig_length,
                               branched_sig_to_log_sig, prepare_branched_log_sig)
from .branched.branched_log_sig_backprop import branched_sig_to_log_sig_backprop
from .streams import (SigStream, LogSigStream, BranchedSigStream, BranchedLogSigStream,
                      SigWindowStream, LogSigWindowStream,
                      BranchedSigWindowStream, BranchedLogSigWindowStream)

signature = sig

import pysiglib.models
import pysiglib.torch_api

from ._version import __version__
