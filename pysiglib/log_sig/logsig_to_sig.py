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


def logsig_to_sig(
        log_sig : Union[np.ndarray, torch.Tensor],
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
    Computes the signature from the log-signature via the truncated tensor exponential.
    This is the inverse of :func:`pysiglib.sig_to_log_sig`.

    Supports all methods (``0``, ``1``, ``2``). For methods ``1`` and ``2``,
    ``prepare_log_sig(dimension, degree, method=2)`` must be called first.

    :param log_sig: The log-signature or batch of log-signatures, given as a `numpy.ndarray` or `torch.Tensor`.
        For a single log-signature, this must be of shape ``(sig_length,)``. For a batch, this must be
        of shape ``(batch_size, sig_length)``.
    :type log_sig: numpy.ndarray | torch.Tensor
    :param dimension: Dimension of the underlying path(s).
    :type dimension: int
    :param degree: Truncation degree of the (log) signature(s).
    :type degree: int
    :param time_aug: Whether the signatures were computed with ``time_aug=True``.
    :type time_aug: bool
    :param lead_lag: Whether the signatures were computed with ``lead_lag=True``.
    :type lead_lag: bool
    :param method: Method to use (``0``, ``1``, or ``2``). Must match the method used to compute the log-signature.
    :type method: int
    :param scalar_term: For methods ``1`` and ``2``, controls whether the output sig includes the
        leading constant 1 at index 0. If True, included; if False (default), stripped. Ignored for
        method ``0``: the output format is inferred from the input ``log_sig`` (which is sig-shaped
        for method ``0``) and matches it.
    :type scalar_term: bool
    :param n_jobs: Number of threads to run in parallel.
        If n_jobs = 1, the computation is run serially. If set to -1, all available threads
        are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example
        if n_jobs = -2, all threads but one are used.
    :type n_jobs: int
    :return: Signature or a batch of signatures.
    :rtype: numpy.ndarray | torch.Tensor

    Example usage::

        import pysiglib
        import numpy as np

        path = np.random.uniform(size=(32, 100, 5))
        degree = 4

        sig = pysiglib.sig(path, degree)
        log_sig = pysiglib.sig_to_log_sig(sig, 5, degree, method=0)
        sig_recovered = pysiglib.logsig_to_sig(log_sig, 5, degree, method=0)
        # sig_recovered \approx sig
    """
    return _pysiglib.logsig_to_sig(
        log_sig, dimension, degree, time_aug, lead_lag, method, scalar_term, n_jobs)
