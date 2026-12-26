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

from ..load_siglib import _pysiglib


def branched_log_sig_join(blogsig, displacement, dimension: int, degree: int, *,
                          prepend: bool = False, n_jobs: int = 1):
    """Append or prepend a linear segment to a planar branched log signature.

    Accepts scalar-free planar method-2/3 coordinates only. Call
    ``prepare_branched_log_sig(dimension, degree, 3, planar=True)`` first.
    The segment is added through the BCH formula in the same coordinates.

    :param blogsig: Planar method-2/3 log coordinates of shape ``(..., branched_log_sig_length)``.
    :param displacement: Segment displacement of shape ``(..., dimension)``.
        Type, dtype, device, and batch shape must match ``blogsig``.
    :param dimension: Number of channels, including any channels already added by path transforms.
    :param degree: Maximum number of nodes. CUDA supports degree at most 20.
    :param prepend: Prepend the segment if True. Otherwise append it.
    :param n_jobs: Number of CPU threads. Use -1 for all threads. Ignored on CUDA.
    :return: Updated scalar-free planar method-2/3 coordinates.
    """
    return _pysiglib.branched_log_sig_join(
        blogsig, displacement, dimension, degree, prepend, n_jobs)


def branched_log_sig_join_backprop(derivs, blogsig, displacement, dimension: int, degree: int, *,
                                   prepend: bool = False, n_jobs: int = 1):
    """Backpropagate through :func:`branched_log_sig_join`.

    Requires the same method-3 preparation as the forward call.

    :param derivs: Output derivatives, with the same shape as ``blogsig``.
    :param blogsig: Scalar-free planar method-2/3 coordinates used in the forward call.
    :param displacement: Displacement used in the forward call.
    :param dimension: Number of channels.
    :param degree: Maximum number of nodes.
    :param prepend: Segment order used in the forward call.
    :param n_jobs: Number of CPU threads.
    :return: Pair of derivatives with respect to ``blogsig`` and ``displacement``.
    """
    return _pysiglib.branched_log_sig_join_backprop(
        derivs, blogsig, displacement, dimension, degree, prepend, n_jobs)
