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

from typing import Optional, Union

import numpy as np
import torch

from ..load_siglib import _pysiglib
from .branched_log_sig import _resolve_branched_log_sig_method


def branched_sig_to_log_sig_backprop(
        bsig: Union[np.ndarray, torch.Tensor],
        blogsig_derivs: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        planar: bool = False,
        method: Optional[int] = None,
        n_jobs: int = 1,
) -> Union[np.ndarray, torch.Tensor]:
    """
    Backpropagates through the ``pysiglib.branched_sig_to_log_sig`` function.
    Given the derivatives of a scalar function :math:`F` with respect to the
    branched log signature, returns the derivatives of :math:`F` with respect
    to the branched signature.

    :param bsig: The branched signature or batch of branched signatures used in the forward pass,
        given as a `numpy.ndarray` or `torch.Tensor`. For a single branched signature, this must be
        of shape ``branched_sig_length``. For a batch of paths, this must be of shape
        ``(batch_size, branched_sig_length)``. The leading scalar term may be present or omitted.
    :type bsig: numpy.ndarray | torch.Tensor
    :param blogsig_derivs: Derivatives of the scalar function :math:`F` with respect to the
        branched log signature(s). This must be an array of the same shape as the branched log
        signature(s).
    :type blogsig_derivs: numpy.ndarray | torch.Tensor
    :param dimension: Dimension of the underlying path(s).
    :type dimension: int
    :param degree: Truncation degree of the branched signature(s).
    :type degree: int
    :param time_aug: Whether the branched signature(s) were computed with ``time_aug=True``.
    :type time_aug: bool
    :param lead_lag: Whether the branched signature(s) were computed with ``lead_lag=True``.
    :type lead_lag: bool
    :param planar: If True, use planar branched signatures.
    :type planar: bool
    :param method: Method used in the forward computation. If omitted, method
        0 is used for nonplanar signatures and method 1 is used for planar
        signatures.
    :type method: int | None
    :param n_jobs: Number of CPU threads to run in parallel. CUDA execution
        ignores this value.
        If n_jobs = 1, the computation is run serially. If set to -1, all available threads
        are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example
        if n_jobs = -2, all threads but one are used.
    :type n_jobs: int
    :return: Derivatives of the scalar function :math:`F` with respect to the branched
        signature(s). This is an array of the same shape as ``bsig``.
    :rtype: numpy.ndarray | torch.Tensor

    Example:
    ---------

    .. code-block:: python

        import torch
        import pysiglib

        pysiglib.prepare_branched_log_sig(5, 3, 0)
        path = torch.rand((10, 100, 5))
        bsig = pysiglib.branched_sig(path, 3)
        blogsig = pysiglib.branched_sig_to_log_sig(bsig, 5, 3)
        blogsig_derivs = torch.ones_like(blogsig)
        bsig_derivs = pysiglib.branched_sig_to_log_sig_backprop(
            bsig, blogsig_derivs, 5, 3,
        )
        print(bsig_derivs)
    """
    method = _resolve_branched_log_sig_method(method, planar)
    if method == 3:
        raise ValueError(
            "method=3 is not supported in branched_sig_to_log_sig_backprop. "
            "Use the direct branched_log_sig path backward instead.")
    return _pysiglib.branched_sig_to_log_sig_backprop(
        bsig, blogsig_derivs, dimension, degree, time_aug, lead_lag, planar, method, n_jobs)


def _branched_log_sig_from_path_backprop(
        grad_output: Union[np.ndarray, torch.Tensor],
        path: Union[np.ndarray, torch.Tensor],
        degree: int,
        *,
        n_jobs: int = 1,
) -> Union[np.ndarray, torch.Tensor]:
    """Backpropagates through the MKW method=3 computation."""
    return _pysiglib.branched_log_sig_from_path_backprop(grad_output, path, degree, n_jobs)
