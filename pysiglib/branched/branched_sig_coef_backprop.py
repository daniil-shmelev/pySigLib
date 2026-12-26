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

from .branched_sig_coef import _branched_coef_data
from ..basis.sig_length import aug_dim
from ..load_siglib import _pysiglib
from .._core.param_checks import check_dtype, check_type_multiple


def branched_sig_coef_backprop(
        path: Union[np.ndarray, torch.Tensor],
        trees,
        coefs: Union[np.ndarray, torch.Tensor],
        derivs: Union[np.ndarray, torch.Tensor],
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.0,
        planar: bool = False,
        correction=None,
        n_jobs: int = 1,
) -> Union[np.ndarray, torch.Tensor]:
    """
    Backpropagates through selected branched-signature coefficients.

    The basis elements and options must match the forward call and the preceding
    :func:`prepare_branched_sig_coef` call. ``coefs`` contains only the requested
    forward values.

    :param path: Path or batch of paths used in the forward call, with shape
        ``(..., length, dimension)``.
    :type path: numpy.ndarray | torch.Tensor
    :param trees: Decorated trees or planar ordered forests requested in the
        forward call. See :func:`branched_sig_coef`.
    :type trees: tuple | None | list[tuple | None]
    :param coefs: Forward output from :func:`branched_sig_coef`.
    :type coefs: numpy.ndarray | torch.Tensor
    :param derivs: Derivatives of a scalar objective with respect to ``coefs``.
    :type derivs: numpy.ndarray | torch.Tensor
    :param time_aug: Whether time augmentation was used in the forward call.
    :type time_aug: bool
    :param lead_lag: Whether lead-lag was used in the forward call.
    :type lead_lag: bool
    :param end_time: End time used for time augmentation.
    :type end_time: float
    :param planar: Whether the planar MKW ordered-forest basis was used.
    :type planar: bool
    :param correction: Correction data passed to the forward call. It is treated
        as constant, so this function returns derivatives only for ``path``.
    :type correction: numpy.ndarray | torch.Tensor | None
    :param n_jobs: Number of CPU threads. Ignored for CUDA input. Use 1 for
        serial CPU execution or -1 for all available CPU threads.
    :type n_jobs: int
    :return: Path derivatives with the same shape and container type as ``path``.
    :rtype: numpy.ndarray | torch.Tensor

    Example:
    --------

    .. code-block:: python

        import numpy as np
        import pysiglib

        path = np.random.default_rng(0).normal(size=(100, 2))
        requested = [(0,), ((0,), 1)]
        pysiglib.prepare_branched_sig_coef(2, requested)
        coefs = pysiglib.branched_sig_coef(path, requested)
        grad = pysiglib.branched_sig_coef_backprop(
            path, requested, coefs, np.ones_like(coefs))

    """
    check_type_multiple(path, "path", (np.ndarray, torch.Tensor))
    check_dtype(path, "path")
    if path.ndim < 2:
        raise ValueError(f"path must have at least rank 2, got rank {path.ndim}.")
    if path.shape[-1] == 0:
        raise ValueError("path has 0 channels (dimension). Path dimension must be at least 1.")
    if lead_lag and path.shape[-2] == 0:
        raise ValueError("lead_lag requires a path with at least one point")
    ad = aug_dim(path.shape[-1], time_aug, lead_lag)
    basis_elements, degree, tree_data = _branched_coef_data(trees, ad, planar)
    return _pysiglib.branched_sig_coef_backprop(
        path, tree_data, len(basis_elements), degree, coefs, derivs,
        time_aug, lead_lag, end_time, planar, correction, n_jobs)
