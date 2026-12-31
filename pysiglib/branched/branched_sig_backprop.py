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


def branched_sig_backprop(
        path: Union[np.ndarray, torch.Tensor],
        bsig: Union[np.ndarray, torch.Tensor],
        bsig_derivs: Union[np.ndarray, torch.Tensor],
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.0,
        planar: bool = False,
        correction = None,
        n_jobs: int = 1,
) -> Union[np.ndarray, torch.Tensor]:
    """
    Backpropagates through the branched signature computation.

    Given the forward branched signature
    ``bsig = branched_sig(path, degree, correction=correction)`` and upstream
    derivatives ``bsig_derivs = dF/d(bsig)``, computes ``dF/d(path)``.

    :param path: Input path, shape ``(length, dimension)`` or ``(batch, length, dimension)``.
    :type path: numpy.ndarray | torch.Tensor
    :param bsig: Forward branched signature output, computed with or without ``stream=True``.
    :type bsig: numpy.ndarray | torch.Tensor
    :param bsig_derivs: Upstream derivatives w.r.t. the branched signature.
    :type bsig_derivs: numpy.ndarray | torch.Tensor
    :param degree: Maximum order (must match forward call).
    :type degree: int
    :param time_aug: Whether time augmentation was used in the forward pass.
    :type time_aug: bool
    :param lead_lag: Whether lead-lag was used in the forward pass.
    :type lead_lag: bool
    :param end_time: End time for time augmentation.
    :type end_time: float
    :param planar: If True, backpropagate through planar branched signature.
    :type planar: bool
    :param correction: The same correction supplied to the forward call
        (see :func:`branched_sig` for layout and semantics).
        Treated as a constant: no derivatives are returned with respect to
        ``correction``. Cannot be combined with ``lead_lag=True``.
    :type correction: numpy.ndarray | torch.Tensor | None
    :param n_jobs: Number of parallel threads for batch processing.
    :type n_jobs: int
    :return: Path derivatives, same shape as ``path``.

    Example usage:
    ----------------

    Forward and backward pass through the Ito-lifted branched signature of
    a sampled Brownian path. The same ``correction`` array must be passed to
    both calls.

    .. code-block:: python

        import numpy as np
        import pysiglib

        d, N, T = 2, 3, 1.0
        n_steps = 100
        dt = T / n_steps
        rng = np.random.default_rng(42)

        # 2D standard Brownian motion sample (Sigma = I)
        path = np.zeros((n_steps + 1, d))
        path[1:] = np.cumsum(rng.normal(0, np.sqrt(dt), (n_steps, d)), axis=0)

        # Ito level-2 correction: -0.5 * dt * Sigma per path segment.
        correction = np.broadcast_to(
            (-0.5 * np.eye(d) * dt).reshape(1, -1), (n_steps, d * d)).copy()

        pysiglib.prepare_branched_sig(d, N)
        bsig = pysiglib.branched_sig(
            path, N, correction=correction, end_time=T)
        bsig_derivs = np.ones_like(bsig)
        grad = pysiglib.branched_sig_backprop(
            path, bsig, bsig_derivs, N, correction=correction, end_time=T)
        print(grad.shape)
    """
    return _pysiglib.branched_sig_backprop(
        path, bsig, bsig_derivs, degree, time_aug, lead_lag, end_time,
        planar, correction, n_jobs)


def branched_sig_combine_backprop(
        derivs: Union[np.ndarray, torch.Tensor],
        bsig1: Union[np.ndarray, torch.Tensor],
        bsig2: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        planar: bool = False,
        n_jobs: int = 1,
) -> tuple:
    """
    Backpropagates through the branched signature combine (Butcher product).

    Given ``out = branched_sig_combine(bsig1, bsig2, dimension, degree)``
    and upstream derivatives ``derivs = dF/d(out)``, computes
    ``(dF/d(bsig1), dF/d(bsig2))``.

    :param derivs: Upstream derivatives, same shape as combine output.
    :type derivs: numpy.ndarray | torch.Tensor
    :param bsig1: First branched signature input to the forward combine.
    :type bsig1: numpy.ndarray | torch.Tensor
    :param bsig2: Second branched signature input to the forward combine.
    :type bsig2: numpy.ndarray | torch.Tensor
    :param dimension: Dimension of the underlying path.
    :type dimension: int
    :param degree: Maximum order.
    :type degree: int
    :param planar: If True, backpropagate through planar branched sig combine.
    :type planar: bool
    :param n_jobs: Number of parallel threads for batch processing.
    :type n_jobs: int
    :return: Tuple ``(dF/d(bsig1), dF/d(bsig2))``, in the same scalar-term format as the inputs.
    """
    return _pysiglib.branched_sig_combine_backprop(
        derivs, bsig1, bsig2, dimension, degree, planar, n_jobs)
