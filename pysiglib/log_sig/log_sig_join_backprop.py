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


def log_sig_join_backprop(
        d_out : Union[np.ndarray, torch.Tensor],
        log_sig : Union[np.ndarray, torch.Tensor],
        displacement : Union[np.ndarray, torch.Tensor],
        dimension : int,
        degree : int,
        *,
        n_jobs : int = 1
):
    """
    This function is required to backpropagate through ``pysiglib.log_sig_join``.
    Given the derivatives of a scalar function :math:`F` with respect to the
    result of ``pysiglib.log_sig_join``, :math:`\\partial F / \\partial L(x * v)`,
    returns the derivatives of :math:`F` with respect to the original log-signature
    and the displacement vector,
    :math:`\\partial F / \\partial L(x)` and :math:`\\partial F / \\partial v`.

    .. note::

        This function requires a call to
        ``pysiglib.prepare_log_sig(dimension, degree, method=3)``.

    :param d_out: Derivative with respect to the output of log_sig_join,
        :math:`\\partial F / \\partial L(x * v)`, of shape ``(..., log_sig_length)``.
    :type d_out: numpy.ndarray | torch.Tensor
    :param log_sig: The original truncated log-signature, :math:`L(x)`,
        of shape ``(..., log_sig_length)``.
    :type log_sig: numpy.ndarray | torch.Tensor
    :param displacement: The displacement vector, :math:`v`, of shape ``(..., dimension)``.
    :type displacement: numpy.ndarray | torch.Tensor
    :param dimension: Dimension of the underlying space, :math:`d`.
    :type dimension: int
    :param degree: Truncation level of the log-signatures, :math:`N`
    :type degree: int
    :param n_jobs: Number of threads to run in parallel. If n_jobs = 1, the computation is run serially.
        If set to -1, all available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs)
        threads are used. For example if n_jobs = -2, all threads but one are used.
    :type n_jobs: int
    :return: Derivatives with respect to ``log_sig`` and ``displacement``
    :rtype: Tuple[numpy.ndarray | torch.Tensor, numpy.ndarray | torch.Tensor]

    Example:
    ---------

    .. code-block:: python

        import numpy as np
        import pysiglib

        dimension, degree = 5, 3
        pysiglib.prepare_log_sig(dimension, degree, method=2)
        pysiglib.prepare_log_sig(dimension, degree, method=3)

        path = np.random.uniform(size=(100, dimension))
        ls = pysiglib.log_sig(path, degree, method=2)
        displacement = np.random.uniform(size=(dimension,))

        extended = pysiglib.log_sig_join(ls, displacement, dimension, degree)
        d_out = np.ones_like(extended)

        d_logsig, d_displacement = pysiglib.log_sig_join_backprop(
            d_out, ls, displacement, dimension, degree
        )
        print(d_logsig.shape, d_displacement.shape)

    """
    return _pysiglib.log_sig_join_backprop(
        d_out, log_sig, displacement, dimension, degree, n_jobs)
