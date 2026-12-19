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

from ctypes import c_uint64, POINTER
from itertools import chain
from typing import Union

import numpy as np
import torch

from .param_checks import check_word_or_word_list, check_type, check_non_neg, check_n_jobs
from .error_codes import err_msg
from .sig_length import aug_dim
from .dtypes import CPSIG_SIG_COEF, CUSIG_SIG_COEF
from .data_handlers import SigInputHandler, PathInputHandler, SigOutputHandler


def _check_coef_method(method):
    if method == "ps":
        return 1
    if method == "horner":
        return 0
    raise ValueError("method must be 'horner' or 'ps'")


def _pack_words(words):
    num_words = len(words)
    degrees_arr = np.fromiter((len(w) for w in words), dtype=np.uint64, count=num_words)
    total_idx = int(degrees_arr.sum())
    prefix_len = total_idx + int(np.count_nonzero(degrees_arr == 0))
    multi_indices_arr = np.fromiter(chain.from_iterable(words), dtype=np.uint64, count=total_idx)
    return (
        degrees_arr,
        multi_indices_arr,
        degrees_arr.ctypes.data_as(POINTER(c_uint64)),
        multi_indices_arr.ctypes.data_as(POINTER(c_uint64)),
        prefix_len,
    )


def _call_cuda_sig_coef(fn, device, args):
    with torch.cuda.device(device):
        cur_stream = torch.cuda.current_stream(device)
        default_stream = torch.cuda.default_stream(device)
        if cur_stream != default_stream:
            cur_stream.synchronize()
            err_code = fn(*args)
            cur_stream.wait_stream(default_stream)
            return err_code
        return fn(*args)


def extract_sig_coef(
        sig : Union[np.ndarray, torch.Tensor],
        words: Union[tuple[int, ...], list[tuple[int, ...]]],
        dimension: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        scalar_term: bool = False,
) -> Union[np.ndarray, torch.Tensor]:
    """
    Extracts signature coefficients from a signature or batch of signatures.

    :param sig: The signature or batch of signatures, of shape ``(..., sig_length)``.
    :type sig: numpy.ndarray | torch.Tensor
    :param words: Word or list of words at which to extract coefficients.
    :type words: tuple[int, ...] | list[tuple[int, ...]]]
    :param dimension: Dimension of the underlying path(s).
    :type dimension: int
    :param time_aug: Whether the signatures were computed with ``time_aug=True``.
    :type time_aug: bool
    :param lead_lag: Whether the signatures were computed with ``lead_lag=True``.
    :type lead_lag: bool
    :param scalar_term: Whether ``sig`` includes the leading scalar 1 at index 0.
        Must match the format used to compute ``sig``. Default ``False`` (matches
        the v3 default of :func:`pysiglib.sig`).
    :type scalar_term: bool
    :return: Signature coefficients of shape ``(..., num_words)``, matching the leading
        batch dimensions of ``sig``.
    :rtype: numpy.ndarray | torch.Tensor

    Example:
    ---------

    .. code-block:: python

        import torch
        import pysiglib

        path = torch.rand((10, 100, 5))
        sigs = pysiglib.sig(path, degree=4)
        words = [(0,), (1, 0), (1, 2, 3)]
        coefs = pysiglib.extract_sig_coef(sigs, words, dimension=5)
        print(coefs)

    .. code-block:: python

        # Extract coefficients from signatures computed with time_aug and lead_lag
        import torch
        import pysiglib

        path = torch.rand((10, 100, 5))
        sigs = pysiglib.sig(path, degree=4, time_aug=True, lead_lag=True)

        # With lead_lag the dimension doubles (10), and time_aug adds one (11).
        # Words now index into the augmented dimension.
        words = [(6,), (10, 9)]
        coefs = pysiglib.extract_sig_coef(
            sigs, words, dimension=5, time_aug=True, lead_lag=True
        )
        print(coefs)

    """
    check_type(dimension, "dimension", int)
    check_non_neg(dimension, "dimension")
    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_type(scalar_term, "scalar_term", bool)

    aug_dimension = aug_dim(dimension, time_aug, lead_lag)

    words = check_word_or_word_list(words, aug_dimension, "word")

    sig_len = sig.shape[-1]
    SigInputHandler(sig, sig_len, "sig")  # validates shape/dtype; return unused

    offset = 0 if scalar_term else -1
    idx = []
    for w in words:
        if not w and not scalar_term:
            raise ValueError("The empty word has no index with scalar_term=False")
        pos = 0
        for letter in w:
            pos = pos * aug_dimension + letter + 1
        idx.append(pos + offset)

    return sig[..., idx]

def sig_coef(
        path : Union[np.ndarray, torch.Tensor],
        words : Union[tuple[int, ...], list[tuple[int, ...]]],
        *,
        time_aug : bool = False,
        lead_lag : bool = False,
        end_time : float = 1.,
        prefixes : bool = False,
        method = "ps",
        n_jobs : int = 1
) -> Union[np.ndarray, torch.Tensor]:
    """
    Computes specific signature coefficients for a single path or a batch of paths. For
    a single path :math:`x`, the signature coefficient at a multi-index
    :math:`I = (i_1, i_2, \\ldots, i_k)` is given by

    .. math::

        S(x)^I_{[s,t]} := \\int_{s < t_1 < \\cdots < t_k < t} dx^{i_1}_{t_1} \\otimes dx^{i_2}_{t_2} \\otimes \\cdots \\otimes dx^{i_k}_{t_k}.

    :param path: The underlying path or batch of paths, of shape ``(..., length, dimension)``.
    :type path: numpy.ndarray | torch.Tensor
    :param words: Multi-indices :math:`I` at which to evaluate signature coefficients, given as a list
        of lists of integers in :math:`[0, d-1]`, where :math:`d` is the dimension of the path(s). For example,
        for a 2-dimensional path, one could pass ``[(0,), (1,0), (0,1,1)]`` to compute the coefficients at
        the three multi-indices :math:`I = (0), (1,0), (0,1,1)`.
    :type words: tuple[int, ...] | list[tuple[int, ...]]
    :param time_aug: If set to True, will compute signature coefficients of the time-augmented path, :math:`\\hat{x}_t := (x_t, t)`,
        defined as the original path with time, :math:`t`, appended as the last channel. This channel spans :math:`[0, t_L]`,
        where :math:`t_L` is given by the parameter ``end_time``.
    :type time_aug: bool
    :param lead_lag: If set to True, will compute signature coefficients of the path after applying the lead-lag transformation.
    :type lead_lag: bool
    :param end_time: End time for time-augmentation, :math:`t_L`.
    :type end_time: float
    :param prefixes: By default, return one coefficient per requested word. Set this to
        ``True`` to return a coefficient for each nonempty prefix of each word.
        Explicit Horner backpropagation requires these saved prefixes. Prefix-suffix
        backpropagation also accepts one coefficient and derivative per complete word.
        The Torch and JAX APIs handle these details automatically.
        For example, passing ``words=[(1,2), (3,2,1)]`` with ``prefixes=True`` returns an
        output equivalent to passing ``words=[(1,), (1,2), (3,), (3,2), (3,2,1)]`` with ``prefixes=False``.
    :type prefixes: bool
    :param method: ``"ps"`` (default) contracts word-restricted prefix and suffix factors.
        ``"horner"`` evaluates the coefficient by Horner recursion.
    :type method: str
    :param n_jobs: Number of threads to run in parallel. If n_jobs = 1, the computation is run serially.
        If set to -1, all available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs)
        threads are used. For example if n_jobs = -2, all threads but one are used.
    :type n_jobs: int
    :return: Signature coefficients with the leading batch dimensions of ``path``.
        The last axis has one entry per word, or ``sum(max(1, len(w)) for w in words)``
        entries when ``prefixes=True``. Each requested empty word contributes one entry
        with value one and zero path derivative.
    :rtype: numpy.ndarray | torch.Tensor

    .. note::

        If the number of requested coefficients is large relative to the size of the full truncated signature,
        it is usually faster to call ``pysiglib.signature`` and extract the required coefficients using
        ``pysiglib.extract_sig_coefs``. This function is only faster when a very sparse collection
        of coefficients is required.

    Example:
    ---------

    .. code-block:: python

        import torch
        import pysiglib

        path = torch.rand((10, 100, 5))
        words = [(0,), (1,0), (1,2,3)]
        coefs = pysiglib.sig_coef(path, words)

    .. code-block:: python

        # Using prefixes to return all prefix coefficients
        import torch
        import pysiglib

        path = torch.rand((10, 100, 5))
        words = [(4, 3), (1, 2, 3)]
        coefs = pysiglib.sig_coef(path, words, prefixes=True)
        # Returns coefficients for (4,), (4,3), (1,), (1,2), and (1,2,3)
        print(coefs)

    .. code-block:: python

        # Computing specific coefficients with time_aug and lead_lag
        import torch
        import pysiglib

        path = torch.rand((10, 100, 5))
        # With lead_lag the dimension doubles (10), and time_aug adds one (11).
        # Words now index into the augmented dimension.
        words = [(6,), (10, 9)]
        coefs = pysiglib.sig_coef(path, words, lead_lag=True, time_aug=True, end_time=2.0)
        print(coefs)

    """
    check_type(time_aug, "time_aug", bool)
    check_type(lead_lag, "lead_lag", bool)
    check_type(end_time, "end_time", float)
    check_type(prefixes, "prefixes", bool)
    method_code = _check_coef_method(method)

    data = PathInputHandler(path, time_aug, lead_lag, end_time, "path")

    words = check_word_or_word_list(words, data.dimension, "word")

    if len(words) == 0:
        raise ValueError("words must be a non-empty list of multi-indices.")

    num_multi_indices = len(words)
    degrees_arr, multi_indices_arr, degrees_ptr, multi_indices_ptr, prefix_len = _pack_words(words)
    result_length = prefix_len if prefixes else num_multi_indices

    result = SigOutputHandler(data, result_length)

    if data.batch_size == 0:
        return result.data

    check_n_jobs(n_jobs)
    if data.device == "cpu":
        err_code = CPSIG_SIG_COEF[data.dtype](
            data.data_ptr, result.data_ptr,
            multi_indices_ptr, num_multi_indices, degrees_ptr,
            data.batch_size, data.data_dimension, data.data_length,
            data.time_aug, data.lead_lag, data.end_time, prefixes, n_jobs, method_code)
    else:
        args = (data.data_ptr, result.data_ptr,
                multi_indices_ptr, num_multi_indices, degrees_ptr,
                data.batch_size, data.data_dimension, data.data_length, prefixes,
                data.time_aug, data.lead_lag, data.end_time, method_code)
        err_code = _call_cuda_sig_coef(CUSIG_SIG_COEF[data.dtype], data.path.device, args)
    del degrees_arr, multi_indices_arr
    if err_code:
        raise Exception(
            "Error in pysiglib.sig_coef: "
            + err_msg(err_code, result.device))
    return result.data
