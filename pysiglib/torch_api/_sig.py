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

from ..basis.sig_length import aug_dim
from .._core.param_checks import check_word_or_word_list, displacement_to_path
from ..sig.sig import sig as sig_forward, _check_sig_method
from ..sig.sig import sig_combine as sig_combine_forward
from ..sig.sig_coef import sig_coef as sig_coef_forward, _check_coef_method
from ..sig.transform_path import transform_path as transform_path_forward
from ..sig.linear_sig import linear_sig as linear_sig_forward
from ..sig.sig_join import sig_join as sig_join_forward
from ._common import _reject_forward_ad, _select_op, _use_custom_op
from ._ops import _sig as ops


def sig(
        path: Union[np.ndarray, torch.Tensor],
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.,
        scalar_term: bool = False,
        stream: bool = False,
        correction=None,
        method="auto",
        ps_split=None,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(path, torch.Tensor) or (correction is not None and not isinstance(correction, torch.Tensor)):
        return sig_forward(path, degree, scalar_term=scalar_term, stream=stream, time_aug=time_aug, lead_lag=lead_lag,
                           end_time=end_time, correction=correction, n_jobs=n_jobs,
                           method=method, ps_split=ps_split)
    _reject_forward_ad("Signature computation")
    _, ps_split_int = _check_sig_method(method, ps_split, degree, stream)
    op = _select_op(ops.sig_op, ops.EagerSig, path, correction=correction)
    return op(path, correction, degree, time_aug, lead_lag, end_time, scalar_term, stream, method, ps_split_int, n_jobs)


sig.__doc__ = sig_forward.__doc__


def sig_combine(
        sig1: Union[np.ndarray, torch.Tensor],
        sig2: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(sig1, torch.Tensor) or not isinstance(sig2, torch.Tensor):
        return sig_combine_forward(sig1, sig2, dimension, degree, time_aug=time_aug, lead_lag=lead_lag, n_jobs=n_jobs)
    _reject_forward_ad("sig_combine")
    op = _select_op(ops.sig_combine_op, ops.EagerSigCombine, sig1, sig2)
    return op(sig1, sig2, dimension, degree, time_aug, lead_lag, n_jobs)


sig_combine.__doc__ = sig_combine_forward.__doc__


def sig_coef(
        path: Union[np.ndarray, torch.Tensor],
        words: Union[tuple[int, ...], list[tuple[int, ...]]],
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.,
        prefixes: bool = False,
        method="ps",
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(path, torch.Tensor):
        return sig_coef_forward(path, words, time_aug=time_aug, lead_lag=lead_lag,
                                end_time=end_time, prefixes=prefixes, method=method, n_jobs=n_jobs)
    _reject_forward_ad("Signature coefficient computation")
    _check_coef_method(method)
    if path.ndim < 2 or path.shape[-1] == 0:
        return sig_coef_forward(path, words, time_aug=time_aug, lead_lag=lead_lag,
                                end_time=end_time, prefixes=prefixes, method=method, n_jobs=n_jobs)
    dim = aug_dim(int(path.shape[-1]), time_aug, lead_lag)
    word_list = check_word_or_word_list(words, dim, "word")
    if len(word_list) == 0:
        raise ValueError("words must be a non-empty list of multi-indices.")
    flat_words = [letter for w in word_list for letter in w]
    word_degrees = [len(w) for w in word_list]
    if _use_custom_op(path):
        op = ops.sig_coef_op
    elif torch.is_grad_enabled() and path.requires_grad:
        op = ops.EagerSigCoef.apply
    else:
        return ops.EagerSigCoef.compute(
            path, flat_words, word_degrees, time_aug, lead_lag, end_time, prefixes, method, n_jobs)

    # Horner backprop needs the prefixes even when only the final coefficients were requested.
    save_prefixes = prefixes or method == "horner"
    coefs = op(path, flat_words, word_degrees, time_aug, lead_lag, end_time, save_prefixes, method, n_jobs)
    if prefixes or not save_prefixes:
        return coefs
    indices = []
    end = 0
    for degree in word_degrees:
        end += max(degree, 1)
        indices.append(end - 1)
    return coefs[..., indices].contiguous()


sig_coef.__doc__ = sig_coef_forward.__doc__


def transform_path(
    path: Union[np.ndarray, torch.Tensor],
    *,
    time_aug: bool = False,
    lead_lag: bool = False,
    end_time: float = 1.,
    n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(path, torch.Tensor):
        return transform_path_forward(path, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs)
    if not time_aug and not lead_lag:
        return path
    _reject_forward_ad("transform_path")
    op = _select_op(ops.transform_path_op, ops.EagerTransformPath, path)
    return op(path, time_aug, lead_lag, end_time, n_jobs)


transform_path.__doc__ = transform_path_forward.__doc__


def linear_sig(
        displacement: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        scalar_term: bool = False,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(displacement, torch.Tensor):
        return linear_sig_forward(displacement, dimension, degree, scalar_term=scalar_term, n_jobs=n_jobs)
    path = displacement_to_path(displacement, dimension)
    return sig(path, degree, scalar_term=scalar_term, n_jobs=n_jobs)


linear_sig.__doc__ = linear_sig_forward.__doc__


def sig_join(
        sig: Union[np.ndarray, torch.Tensor],
        displacement: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        prepend: bool = False,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(sig, torch.Tensor) or not isinstance(displacement, torch.Tensor):
        return sig_join_forward(sig, displacement, dimension, degree, prepend=prepend, n_jobs=n_jobs)
    _reject_forward_ad("sig_join")
    op = _select_op(ops.sig_join_op, ops.EagerSigJoin, sig, displacement)
    return op(sig, displacement, dimension, degree, prepend, n_jobs)


sig_join.__doc__ = sig_join_forward.__doc__
