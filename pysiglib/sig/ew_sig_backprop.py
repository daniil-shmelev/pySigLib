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

from typing import Optional, Tuple, Union

import numpy as np
import torch

from ..load_siglib import _pysiglib

def ew_sig_backprop(
        path : Union[np.ndarray, torch.Tensor],
        sig : Union[np.ndarray, torch.Tensor],
        sig_derivs : Union[np.ndarray, torch.Tensor],
        decay : Union[np.ndarray, torch.Tensor],
        degree : int,
        *,
        clock : Union[np.ndarray, torch.Tensor, None] = None,
        time_aug : bool = False,
        end_time : float = 1.,
        dyadic_order : int = 2,
        n_jobs : int = 1
) -> Tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor], Optional[Union[np.ndarray, torch.Tensor]]]:
    """
    This function is required to backpropagate through ``pysiglib.ew_sig``.
    Given the derivatives of a scalar function :math:`F` with respect to the exponentially weighted signature,
    returns the derivatives of :math:`F` with respect to the path, the decay and the clock.

    :param path: The path or batch of paths passed to ``pysiglib.ew_sig``.
    :type path: numpy.ndarray | torch.Tensor
    :param sig: The output of ``pysiglib.ew_sig``, computed with or without ``stream=True``.
    :type sig: numpy.ndarray | torch.Tensor
    :param sig_derivs: Derivatives of the scalar function :math:`F` with respect to the signature(s).
        This must be an array of the same shape as ``sig``.
    :type sig_derivs: numpy.ndarray | torch.Tensor
    :param decay: The decay passed to ``pysiglib.ew_sig``.
    :type decay: numpy.ndarray | torch.Tensor
    :param degree: The truncation level of the signature, :math:`N`.
    :type degree: int
    :param clock: The clock passed to ``pysiglib.ew_sig``.
    :type clock: numpy.ndarray | torch.Tensor | None
    :param time_aug: Whether the signatures were computed with ``time_aug=True``.
    :type time_aug: bool
    :param end_time: End time for time-augmentation and for the default clock.
    :type end_time: float
    :param dyadic_order: The dyadic order passed to ``pysiglib.ew_sig``.
    :type dyadic_order: int
    :param n_jobs: Number of threads to run in parallel. If n_jobs = 1, the computation is run serially.
        If set to -1, all available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs)
        threads are used. For example if n_jobs = -2, all threads but one are used.
    :type n_jobs: int
    :return: Derivatives with respect to ``path``, ``decay`` and ``clock``, each of the shape of its input. The
        derivatives with respect to a decay or clock shared by a batch are summed over the batch. The last is None if
        ``clock`` is None.
    :rtype: Tuple[numpy.ndarray | torch.Tensor, numpy.ndarray | torch.Tensor, numpy.ndarray | torch.Tensor | None]

    Example:
    ---------

    .. code-block:: python

        import torch
        import pysiglib

        path = torch.rand((10, 100, 4))
        decay = torch.tensor([0.5, 1., 2., 4.])
        clock = torch.linspace(0, 1, 100)
        degree = 3

        sigs = pysiglib.ew_sig(path, decay, degree, clock=clock)
        path_derivs, decay_derivs, clock_derivs = pysiglib.ew_sig_backprop(
            path, sigs, torch.ones_like(sigs), decay, degree, clock=clock)
        print(decay_derivs)

    """
    return _pysiglib.ew_sig_backprop(
        path, sig, sig_derivs, decay, degree, clock, time_aug, end_time, dyadic_order, n_jobs)
