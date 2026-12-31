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

from typing import Union

import numpy as np
import torch

from ..load_siglib import _pysiglib
from ..log_sig.log_sig import sig_to_log_sig

def _check_ew_log_sig_method(method):
    if method not in (0, 1, 2):
        raise ValueError("method must be one of 0, 1 or 2 for ew_log_sig. Got " + str(method) + " instead.")

def ew_sig(
        path : Union[np.ndarray, torch.Tensor],
        decay : Union[np.ndarray, torch.Tensor],
        degree : int,
        *,
        clock : Union[np.ndarray, torch.Tensor, None] = None,
        time_aug : bool = False,
        end_time : float = 1.,
        dyadic_order : int = 2,
        scalar_term : bool = False,
        stream : bool = False,
        n_jobs : int = 1
) -> Union[np.ndarray, torch.Tensor]:
    """
    Computes the exponentially weighted signature of a single path or a batch of paths. For a path :math:`x`,
    a decay matrix :math:`A` and a clock :math:`\\theta`, this is the signature on :math:`[0, t]` of the
    path :math:`y^{(t)}` whose increments are discounted by their age,

    .. math::

        dy^{(t)}_u = e^{-(\\theta_t - \\theta_u) A} \\, dx_u.

    Moving :math:`t` forward applies :math:`e^{-\\Delta\\theta A}` to every index of the signature, so it has a fading
    memory of the past, while ``decay=0`` gives :func:`sig`. A diagonal decay forgets every channel at its own rate, and
    off-diagonal entries also rotate and mix the channels. All of ``path``, ``decay`` and ``clock`` are differentiable.

    :param path: The underlying path or batch of paths, given as a `numpy.ndarray` or `torch.Tensor`.
        For a single path, this must be of shape ``(length, dimension)``. For a batch of paths, this may
        have arbitrary leading batch dimensions ``(*batch_shape, length, dimension)``.
    :type path: numpy.ndarray | torch.Tensor
    :param decay: The decay matrix :math:`A`, shared by the batch. For paths with ``d`` channels, including time with
        ``time_aug=True``, this is one of

        - the diagonal of a diagonal matrix, of shape ``(d,)``,
        - the diagonal blocks of a block diagonal matrix, of shape ``(d / b, b, b)``,
        - any matrix, of shape ``(d, d)``.

        Smaller blocks are faster. The past fades if the eigenvalues of :math:`A` have positive real parts.
    :type decay: numpy.ndarray | torch.Tensor
    :param degree: The truncation level of the signature, :math:`N`, at most 16.
    :type degree: int
    :param clock: The values of :math:`\\theta` at the points of the path, of shape ``(length,)``, or
        ``(*batch_shape, length)`` for one clock per path. Only its increments matter. The default is a uniform clock
        from 0 to ``end_time``.
    :type clock: numpy.ndarray | torch.Tensor | None
    :param time_aug: If set to True, will compute the signature of the time-augmented path, :math:`\\hat{x}_t := (x_t, t)`,
        defined as the original path with time, :math:`t`, appended as the last channel. This channel spans :math:`[0, t_L]`,
        where :math:`t_L` is given by the parameter ``end_time``.
    :type time_aug: bool
    :param end_time: End time for time-augmentation and for the default clock, :math:`t_L`.
    :type end_time: float
    :param dyadic_order: The discounted path is curved between two points of a piecewise linear path. It is approximated
        by ``2 ** dyadic_order`` linear pieces per segment, with exact increments. Levels 0 and 1 are exact for any order.
    :type dyadic_order: int
    :param scalar_term: If True, the output includes the leading constant 1 at index 0
        (the empty-word term). If False (default), this leading element is stripped from the output.
    :type scalar_term: bool
    :param stream: If True, returns the signature for every end time :math:`t` instead of only the last, with shape
        ``(*batch_shape, length - 1, sig_length)``. Entry ``i`` only depends on the first ``i + 2`` points.
    :type stream: bool
    :param n_jobs: Number of threads to run in parallel. If n_jobs = 1, the computation is run serially.
        If set to -1, all available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs)
        threads are used. For example if n_jobs = -2, all threads but one are used.
    :type n_jobs: int
    :return: Truncated signature, or a batch of truncated signatures. With ``stream=True``, one signature per segment.
    :rtype: numpy.ndarray | torch.Tensor

    Example:
    ---------

    .. code-block:: python

        import torch
        import pysiglib

        path = torch.rand((10, 100, 4))

        # Every channel has its own rate
        decay = torch.tensor([0.5, 1., 2., 4.])
        sigs = pysiglib.ew_sig(path, decay, degree=3)

        # Two pairs of channels, each rotating as it decays
        decay = torch.tensor([[[1., -5.], [5., 1.]], [[2., -9.], [9., 2.]]])
        sigs = pysiglib.ew_sig(path, decay, degree=3, stream=True)
        print(sigs.shape)  # (10, 99, 84)

    .. code-block:: python

        # Learn the decay and the clock
        import torch
        import pysiglib.torch_api as pysiglib

        path = torch.rand((10, 100, 4))
        decay = torch.ones(4, requires_grad=True)
        log_steps = torch.zeros(99, requires_grad=True)

        clock = torch.nn.functional.pad(log_steps.softmax(0).cumsum(0), (1, 0))
        pysiglib.ew_sig(path, decay, degree=3, clock=clock).sum().backward()
        print(decay.grad, log_steps.grad)

    """
    return _pysiglib.ew_sig(
        path, decay, degree, clock, time_aug, end_time, dyadic_order, scalar_term, stream, n_jobs)

def ew_log_sig(
        path : Union[np.ndarray, torch.Tensor],
        decay : Union[np.ndarray, torch.Tensor],
        degree : int,
        *,
        clock : Union[np.ndarray, torch.Tensor, None] = None,
        time_aug : bool = False,
        end_time : float = 1.,
        dyadic_order : int = 2,
        method : int = 1,
        scalar_term : bool = False,
        stream : bool = False,
        n_jobs : int = 1
) -> Union[np.ndarray, torch.Tensor]:
    """
    Computes the logarithm of the exponentially weighted signature, see :func:`ew_sig`. For details on the methods,
    see the page :doc:`Computing Log Signatures </pages/log_signatures/log_sig_methods>`.

    :param path: The underlying path or batch of paths, of shape ``(*batch_shape, length, dimension)``.
    :type path: numpy.ndarray | torch.Tensor
    :param decay: The decay matrix, of shape ``(d,)``, ``(d / b, b, b)`` or ``(d, d)`` as in :func:`ew_sig`.
    :type decay: numpy.ndarray | torch.Tensor
    :param degree: Truncation degree of the (log) signature(s), at most 16.
    :type degree: int
    :param clock: The clock, of shape ``(length,)`` or ``(*batch_shape, length)`` as in :func:`ew_sig`.
    :type clock: numpy.ndarray | torch.Tensor | None
    :param time_aug: Whether to append time as the last channel, as in :func:`ew_sig`.
    :type time_aug: bool
    :param end_time: End time for time-augmentation and for the default clock.
    :type end_time: float
    :param dyadic_order: The discounted path is approximated by ``2 ** dyadic_order`` linear pieces per segment.
    :type dyadic_order: int
    :param method: Method to use for the log signature computation (`0`, `1` or `2`). Method `3` of :func:`log_sig`
        is not available.
    :type method: int
    :param scalar_term: If True, the output of method ``0`` includes the leading constant at index 0.
        Methods ``1`` and ``2`` produce log-sig-shaped output with no scalar term.
    :type scalar_term: bool
    :param stream: If True, returns the log signature for every end time, as in :func:`ew_sig`, with shape
        ``(*batch_shape, length - 1, log_sig_length)``.
    :type stream: bool
    :param n_jobs: Number of threads to run in parallel. If n_jobs = 1, the computation is run serially.
        If set to -1, all available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs)
        threads are used. For example if n_jobs = -2, all threads but one are used.
    :type n_jobs: int
    :return: Log signature or a batch of log signatures. With ``stream=True``, one log signature per segment.
    :rtype: numpy.ndarray | torch.Tensor

    Example:
    ---------

    .. code-block:: python

        import torch
        import pysiglib

        pysiglib.prepare_log_sig(4, 3, method=2)

        path = torch.rand((10, 100, 4))
        decay = torch.tensor([0.5, 1., 2., 4.])
        log_sigs = pysiglib.ew_log_sig(path, decay, degree=3, method=2, stream=True)
        print(log_sigs.shape)  # (10, 99, 30)

    """
    _check_ew_log_sig_method(method)
    sig_ = ew_sig(path, decay, degree, clock=clock, time_aug=time_aug, end_time=end_time, dyadic_order=dyadic_order,
                  scalar_term=scalar_term, stream=stream, n_jobs=n_jobs)
    return sig_to_log_sig(sig_, path.shape[-1], degree, time_aug=time_aug, method=method, n_jobs=n_jobs)
