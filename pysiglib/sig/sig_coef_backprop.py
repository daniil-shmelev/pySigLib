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


def sig_coef_backprop(
        path : Union[np.ndarray, torch.Tensor],
        words : Union[tuple[int, ...], list[tuple[int, ...]]],
        coefs : Union[np.ndarray, torch.Tensor],
        derivs : Union[np.ndarray, torch.Tensor],
        *,
        time_aug : bool = False,
        lead_lag : bool = False,
        end_time : float = 1.,
        method = "ps",
        n_jobs : int = 1
) -> Union[np.ndarray, torch.Tensor]:
    """
    This function is required to backpropagate through signature coefficient computation.
    Given the derivatives of a scalar function :math:`F` with respect to the
    signature coefficients, :math:`\\partial F / \\partial S(x)^I`, returns the
    derivatives of :math:`F` with respect to the underlying path,
    :math:`\\partial F / \\partial x`. Each entry in ``derivs`` weights the
    corresponding coefficient in ``coefs``.

    :param path: The underlying path or batch of paths, of shape ``(..., length, dimension)``.
    :type path: numpy.ndarray | torch.Tensor
    :param words: Multi-indices :math:`I` indexing the signature coefficients, given as a list
        of lists of integers in :math:`[0, d-1]`, where :math:`d` is the dimension of the path(s).
    :type words: tuple[int, ...] | list[tuple[int, ...]]
    :param coefs: Coefficients from ``pysiglib.sig_coef`` with ``prefixes=True``.
        With ``method="ps"``, ``prefixes=False`` is also supported and
        uses one coefficient and one derivative per requested word.
    :type coefs: numpy.ndarray | torch.Tensor
    :param derivs: Derivatives of the scalar function :math:`F` with respect to the signature coefficients,
        :math:`\\partial F / \\partial S(x)^I`. This must be an array of the same shape as the
        provided coefficients.
    :type derivs: numpy.ndarray | torch.Tensor
    :param time_aug: Whether the signature coefficients were computed with ``time_aug=True``.
    :type time_aug: bool
    :param lead_lag: Whether the signature coefficients were computed with ``lead_lag=True``.
    :type lead_lag: bool
    :param end_time: End time for time-augmentation, :math:`t_L`.
    :type end_time: float
    :param method: ``"ps"`` (default) contracts word-restricted prefix and suffix factors.
        ``"horner"`` evaluates the coefficient by Horner recursion.
    :type method: str
    :param n_jobs: Number of threads to run in parallel. If n_jobs = 1, the computation is run serially.
        If set to -1, all available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs)
        threads are used. For example if n_jobs = -2, all threads but one are used.
    :type n_jobs: int
    :return: Derivatives of the scalar function :math:`F` with respect to the path(s), :math:`\\partial F / \\partial x`.
        This is an array of the same shape as the provided path(s).
    :rtype: numpy.ndarray | torch.Tensor

    Example:
    ---------

    When passing all prefixes, set the derivatives of the shorter prefixes to zero
    to differentiate only the full word.

    .. code-block:: python

        import numpy as np
        import pysiglib

        path = np.random.default_rng(0).normal(size=(10, 100, 2))
        word = (0, 1, 0)
        coefs = pysiglib.sig_coef(path, word, prefixes=True, method="ps")
        derivs = np.zeros_like(coefs)
        derivs[..., -1] = 1
        path_derivs = pysiglib.sig_coef_backprop(path, word, coefs, derivs, method="ps")
        print(path_derivs)

    .. code-block:: python

        # Differentiate the sum of two word coefficients with time augmentation and lead-lag
        import torch
        import pysiglib

        path = torch.rand((10, 100, 5))
        words = [(0,), (1, 2)]
        coefs = pysiglib.sig_coef(path, words, time_aug=True, lead_lag=True, method="ps")
        derivs = torch.ones_like(coefs)
        path_derivs = pysiglib.sig_coef_backprop(
            path, words, coefs, derivs, time_aug=True, lead_lag=True, method="ps",
        )
        print(path_derivs)

    """
    return _pysiglib.sig_coef_backprop(
        path, words, coefs, derivs, time_aug, lead_lag, end_time, method, n_jobs)
