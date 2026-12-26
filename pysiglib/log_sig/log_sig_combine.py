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


def log_sig_combine(
        log_sig1: Union[np.ndarray, torch.Tensor],
        log_sig2: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    """
    Combines two truncated log-signatures (Lyndon basis) of the same degree and dimension
    using the Baker-Campbell-Hausdorff (BCH) formula. In particular, let :math:`x_1, x_2`
    be two paths such that the first point of :math:`x_2` is the last point of :math:`x_1`.
    Let :math:`L(x_1), L(x_2)` be the truncated log-signatures of :math:`x_1, x_2`
    respectively (computed with ``method=2`` or ``method=3``). Then calling this function on
    :math:`L(x_1), L(x_2)` returns the truncated log-signature of the concatenated path,

    .. math::

        L(x_1 * x_2) = \\text{BCH}(L(x_1), L(x_2)).

    .. note::

        This function requires a call to
        ``pysiglib.prepare_log_sig(dimension, degree, method=3)``.

    :param log_sig1: The first truncated log-signature (Lyndon basis, method=2 or method=3)
    :type log_sig1: numpy.ndarray | torch.Tensor
    :param log_sig2: The second truncated log-signature (Lyndon basis, method=2 or method=3).
        Must have the same degree and dimension as the first.
    :type log_sig2: numpy.ndarray | torch.Tensor
    :param dimension: Dimension of the underlying space, :math:`d`.
    :type dimension: int
    :param degree: Truncation level of the log-signatures, :math:`N`
    :type degree: int
    :param time_aug: Whether time augmentation was applied before computing
        the log-signature.
    :type time_aug: bool
    :param lead_lag: Whether the lead lag transformation was applied before computing
        the log-signature.
    :type lead_lag: bool
    :param n_jobs: Number of threads to run in parallel. If n_jobs = 1, the computation
        is run serially. If set to -1, all available threads are used.
    :type n_jobs: int
    :return: Combined log-signature (Lyndon basis)
    :rtype: numpy.ndarray | torch.Tensor
    """
    return _pysiglib.log_sig_combine(
        log_sig1, log_sig2, dimension, degree, time_aug, lead_lag, n_jobs)


def log_sig_combine_backprop(
        deriv: Union[np.ndarray, torch.Tensor],
        ls1: Union[np.ndarray, torch.Tensor],
        ls2: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        n_jobs: int = 1
):
    """
    Backpropagation through :func:`log_sig_combine`. Given derivatives of a scalar
    function :math:`F` with respect to the output of ``log_sig_combine``,
    computes the derivatives with respect to the two input log-signatures.

    :param deriv: Derivative with respect to the combined log-signature
    :type deriv: numpy.ndarray | torch.Tensor
    :param ls1: The first truncated log-signature (Lyndon basis, method=2 or method=3)
    :type ls1: numpy.ndarray | torch.Tensor
    :param ls2: The second truncated log-signature (Lyndon basis, method=2 or method=3)
    :type ls2: numpy.ndarray | torch.Tensor
    :param dimension: Dimension of the underlying space
    :type dimension: int
    :param degree: Truncation level of the log-signatures
    :type degree: int
    :param time_aug: Whether time augmentation was applied
    :type time_aug: bool
    :param lead_lag: Whether the lead-lag transformation was applied
    :type lead_lag: bool
    :param n_jobs: Number of threads (CPU only)
    :type n_jobs: int
    :return: Derivatives with respect to ``ls1`` and ``ls2``
    :rtype: Tuple[numpy.ndarray | torch.Tensor, numpy.ndarray | torch.Tensor]
    """

    return _pysiglib.log_sig_combine_backprop(
        deriv, ls1, ls2, dimension, degree, time_aug, lead_lag, n_jobs)
