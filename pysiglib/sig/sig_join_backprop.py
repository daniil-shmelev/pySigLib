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


def sig_join_backprop(
        d_out : Union[np.ndarray, torch.Tensor],
        sig : Union[np.ndarray, torch.Tensor],
        displacement : Union[np.ndarray, torch.Tensor],
        dimension : int,
        degree : int,
        *,
        prepend : bool = False,
        n_jobs : int = 1
):
    """
    This function is required to backpropagate through ``pysiglib.sig_join``.
    Given the derivatives of a scalar function :math:`F` with respect to the
    result of ``pysiglib.sig_join``, :math:`\\partial F / \\partial S(x * v)`,
    returns the derivatives of :math:`F` with respect to the original signature
    and the displacement vector,
    :math:`\\partial F / \\partial S(x)` and :math:`\\partial F / \\partial v`.

    :param d_out: Derivative with respect to the output of sig_join,
        :math:`\\partial F / \\partial S(x * v)`
    :type d_out: numpy.ndarray | torch.Tensor
    :param sig: The original truncated signature, :math:`S(x)`
    :type sig: numpy.ndarray | torch.Tensor
    :param displacement: The displacement vector, :math:`v`
    :type displacement: numpy.ndarray | torch.Tensor
    :param dimension: Dimension of the underlying space, :math:`d`.
    :type dimension: int
    :param degree: Truncation level of the signatures, :math:`N`
    :type degree: int
    :param prepend: Must match the value used in the forward ``sig_join`` call. If True, the linear
        segment was prepended to the front of the path rather than appended. Default is False.
    :type prepend: bool
    :param n_jobs: Number of threads to run in parallel. If n_jobs = 1, the computation is run serially.
        If set to -1, all available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs)
        threads are used. For example if n_jobs = -2, all threads but one are used.
    :type n_jobs: int
    :return: Derivatives with respect to ``sig`` and ``displacement``
    :rtype: Tuple[numpy.ndarray | torch.Tensor, numpy.ndarray | torch.Tensor]

    Example:
    ---------

    .. code-block:: python

        import numpy as np
        import pysiglib

        dimension, degree = 5, 3
        path = np.random.uniform(size=(100, dimension))
        sig = pysiglib.sig(path, degree)
        displacement = np.random.uniform(size=(dimension,))

        extended = pysiglib.sig_join(sig, displacement, dimension, degree)
        d_out = np.ones_like(extended)

        d_sig, d_displacement = pysiglib.sig_join_backprop(
            d_out, sig, displacement, dimension, degree
        )
        print(d_sig.shape, d_displacement.shape)

    """
    return _pysiglib.sig_join_backprop(
        d_out, sig, displacement, dimension, degree, prepend, n_jobs)
