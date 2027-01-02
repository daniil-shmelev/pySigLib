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

from typing import Tuple, Union

import numpy as np
import torch

from ..load_siglib import _pysiglib


def branched_log_sig_combine(
        blogsig1: Union[np.ndarray, torch.Tensor],
        blogsig2: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    """
    Combines two planar branched log signatures of the same degree and dimension using the
    Baker-Campbell-Hausdorff (BCH) formula. If the first point of :math:`x_2` is the last point of
    :math:`x_1`, the result is the branched log signature of the concatenation :math:`x_1 * x_2`.

    The inputs are compressed Munthe-Kaas-Wright (MKW) log signatures, computed by :func:`branched_log_sig`
    with ``planar=True`` and ``method=2`` or ``method=3``. Nonplanar branched log signatures have no
    compressed form: use :func:`branched_sig_combine` on the branched signatures instead.

    .. note::

        This function requires a call to
        ``pysiglib.prepare_branched_log_sig(dimension, degree, 3, planar=True)``.

    :param blogsig1: The first planar branched log signature
    :type blogsig1: numpy.ndarray | torch.Tensor
    :param blogsig2: The second planar branched log signature. Must have the same shape as the first.
    :type blogsig2: numpy.ndarray | torch.Tensor
    :param dimension: Dimension of the path after any augmentations.
        If time_aug or lead_lag were used when computing the log signatures,
        this must be the augmented dimension (e.g. d + 1 for time_aug).
    :type dimension: int
    :param degree: Maximum number of nodes. CUDA supports degree at most 20.
    :type degree: int
    :param n_jobs: Number of threads to run in parallel. If n_jobs = 1, the computation
        is run serially. If set to -1, all available threads are used.
    :type n_jobs: int
    :return: Combined planar branched log signature, in the same basis as the inputs
    :rtype: numpy.ndarray | torch.Tensor
    """
    return _pysiglib.branched_log_sig_combine(blogsig1, blogsig2, dimension, degree, n_jobs)


def branched_log_sig_combine_backprop(
        derivs: Union[np.ndarray, torch.Tensor],
        blogsig1: Union[np.ndarray, torch.Tensor],
        blogsig2: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        n_jobs: int = 1
) -> Tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor]]:
    """
    Backpropagates derivatives through ``branched_log_sig_combine``. Requires the same preparation as the forward call.

    :param derivs: Derivatives with respect to the combined branched log signature
    :type derivs: numpy.ndarray | torch.Tensor
    :param blogsig1: The first planar branched log signature
    :type blogsig1: numpy.ndarray | torch.Tensor
    :param blogsig2: The second planar branched log signature
    :type blogsig2: numpy.ndarray | torch.Tensor
    :param dimension: Dimension of the path after any augmentations
    :type dimension: int
    :param degree: Maximum number of nodes
    :type degree: int
    :param n_jobs: Number of threads to run in parallel. If n_jobs = 1, the computation
        is run serially. If set to -1, all available threads are used.
    :type n_jobs: int
    :return: Tuple of derivatives with respect to blogsig1 and blogsig2
    :rtype: tuple[numpy.ndarray | torch.Tensor, numpy.ndarray | torch.Tensor]
    """
    return _pysiglib.branched_log_sig_combine_backprop(derivs, blogsig1, blogsig2, dimension, degree, n_jobs)
