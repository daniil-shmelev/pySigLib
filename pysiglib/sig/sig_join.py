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


def sig_join(
        sig : Union[np.ndarray, torch.Tensor],
        displacement : Union[np.ndarray, torch.Tensor],
        dimension : int,
        degree : int,
        *,
        prepend : bool = False,
        n_jobs : int = 1
) -> Union[np.ndarray, torch.Tensor]:
    """
    Extends a truncated signature by a single displacement vector. This is equivalent to
    computing ``sig_combine(sig, linear_sig(displacement))``, but is more efficient as it
    avoids constructing the intermediate linear signature.

    Given a signature :math:`S(x)` and a displacement :math:`v`, this computes

    .. math::

        S(x * v) = S(x) \\otimes S(v),

    where :math:`S(v)` is the signature of the linear path defined by :math:`v`.

    :param sig: The existing truncated signature, of shape ``(sig_length,)`` or ``(batch_size, sig_length)``.
    :type sig: numpy.ndarray | torch.Tensor
    :param displacement: The displacement vector, of shape ``(dimension,)`` or ``(batch_size, dimension)``.
    :type displacement: numpy.ndarray | torch.Tensor
    :param dimension: Dimension of the underlying space, :math:`d`.
    :type dimension: int
    :param degree: Truncation level of the signature, :math:`N`.
    :type degree: int
    :param prepend: If True, prepend the linear segment to the front of the path rather than
        appending it at the end. In that case this computes :math:`S(v) \\otimes S(x) = S(v * x)`.
        Default is False.
    :type prepend: bool
    :param n_jobs: Number of threads to run in parallel. If n_jobs = 1, the computation is run serially.
        If set to -1, all available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs)
        threads are used. For example if n_jobs = -2, all threads but one are used.
    :type n_jobs: int
    :return: Extended signature, :math:`S(x * v)`.
    :rtype: numpy.ndarray | torch.Tensor

    Example usage::

        import pysiglib
        import numpy as np

        dimension = 5
        degree = 3

        path = np.random.uniform(size=(100, dimension))
        sig = pysiglib.sig(path, degree)

        displacement = np.random.uniform(size=(dimension,))
        extended_sig = pysiglib.sig_join(sig, displacement, dimension, degree)
    """

    return _pysiglib.sig_join(
        sig, displacement, dimension, degree, prepend, n_jobs)
