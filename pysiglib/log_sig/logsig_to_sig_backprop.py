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

from typing import Union

import numpy as np
import torch

from ..load_siglib import _pysiglib


def logsig_to_sig_backprop(
        log_sig : Union[np.ndarray, torch.Tensor],
        sig_derivs : Union[np.ndarray, torch.Tensor],
        dimension : int,
        degree : int,
        *,
        time_aug : bool = False,
        lead_lag : bool = False,
        method : int = 1,
        scalar_term : bool = False,
        n_jobs : int = 1
) -> Union[np.ndarray, torch.Tensor]:
    """
    Backpropagation through :func:`pysiglib.logsig_to_sig`.

    Given upstream derivatives ``sig_derivs`` (dL/d(sig)), computes the gradient
    dL/d(log_sig).

    Supports all methods (``0``, ``1``, ``2``).

    :param log_sig: The log-signature used in the forward pass.
    :type log_sig: numpy.ndarray | torch.Tensor
    :param sig_derivs: Upstream derivatives dL/d(sig), same shape as the signature output.
    :type sig_derivs: numpy.ndarray | torch.Tensor
    :param dimension: Dimension of the underlying path(s).
    :type dimension: int
    :param degree: Truncation degree.
    :type degree: int
    :param time_aug: Whether the signatures were computed with ``time_aug=True``.
    :type time_aug: bool
    :param lead_lag: Whether the signatures were computed with ``lead_lag=True``.
    :type lead_lag: bool
    :param method: Method to use (``0``, ``1``, or ``2``). Must match the method used in the forward pass.
    :type method: int
    :param scalar_term: For methods ``1`` and ``2``, whether ``sig_derivs`` includes the leading
        constant 1 at index 0 and the returned gradient should too. Ignored for method ``0``:
        the format is inferred from the input ``log_sig`` (which is sig-shaped for method ``0``)
        and the returned gradient matches it.
    :type scalar_term: bool
    :param n_jobs: Number of threads to run in parallel.
    :type n_jobs: int
    :return: Gradient dL/d(log_sig), same shape as ``log_sig``.
    :rtype: numpy.ndarray | torch.Tensor
    """
    return _pysiglib.logsig_to_sig_backprop(
        log_sig, sig_derivs, dimension, degree, time_aug, lead_lag, method, scalar_term, n_jobs)
