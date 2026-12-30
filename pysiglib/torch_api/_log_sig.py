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

from ..log_sig.log_sig import sig_to_log_sig as sig_to_log_sig_forward
from ..log_sig.log_sig import log_sig as log_sig_forward
from ..log_sig.log_sig_combine import log_sig_combine as log_sig_combine_forward
from ..log_sig.logsig_to_sig import logsig_to_sig as logsig_to_sig_forward
from ..log_sig.log_sig_join import log_sig_join as log_sig_join_forward
from ..log_sig.linear_log_sig import linear_log_sig as linear_log_sig_forward
from ._common import _has_non_empty_correction, _reject_forward_ad, _select_op
from ._ops import _log_sig as ops
from ._sig import sig, transform_path


def sig_to_log_sig(
        sig: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        method: int = 1,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(sig, torch.Tensor):
        return sig_to_log_sig_forward(sig, dimension, degree, time_aug=time_aug, lead_lag=lead_lag, method=method, n_jobs=n_jobs)
    _reject_forward_ad("sig_to_log_sig")
    op = _select_op(ops.sig_to_log_sig_op, ops.EagerSigToLogSig, sig)
    return op(sig, dimension, degree, time_aug, lead_lag, method, n_jobs)


sig_to_log_sig.__doc__ = sig_to_log_sig_forward.__doc__


def log_sig(
        path: Union[np.ndarray, torch.Tensor],
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        end_time: float = 1.,
        method: int = 1,
        scalar_term: bool = False,
        stream: bool = False,
        correction=None,
        sig_method="auto",
        ps_split=None,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if method == 3:
        if not isinstance(path, torch.Tensor) or _has_non_empty_correction(correction):
            return log_sig_forward(
                path, degree, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time,
                method=method, scalar_term=scalar_term, stream=stream, correction=correction, n_jobs=n_jobs)
        _reject_forward_ad("log_sig")
        transformed = transform_path(
            path, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs,
        ) if (time_aug or lead_lag) else path
        op = _select_op(ops.log_sig_from_path_op, ops.EagerLogSigFromPath, transformed)
        return op(transformed, degree, stream, n_jobs)

    sig_ = sig(path, degree, scalar_term=scalar_term, stream=stream, time_aug=time_aug, lead_lag=lead_lag,
               end_time=end_time, correction=correction, n_jobs=n_jobs,
               method=sig_method, ps_split=ps_split)
    dimension = int(path.shape[-1])
    return sig_to_log_sig(sig_, dimension, degree, time_aug=time_aug, lead_lag=lead_lag, method=method, n_jobs=n_jobs)


log_sig.__doc__ = log_sig_forward.__doc__


def log_sig_combine(
        log_sig1: Union[np.ndarray, torch.Tensor],
        log_sig2: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(log_sig1, torch.Tensor) or not isinstance(log_sig2, torch.Tensor):
        return log_sig_combine_forward(
            log_sig1, log_sig2, dimension, degree, time_aug=time_aug, lead_lag=lead_lag, n_jobs=n_jobs)
    _reject_forward_ad("log_sig_combine")
    op = _select_op(ops.log_sig_combine_op, ops.EagerLogSigCombine, log_sig1, log_sig2)
    return op(log_sig1, log_sig2, dimension, degree, time_aug, lead_lag, n_jobs)


log_sig_combine.__doc__ = log_sig_combine_forward.__doc__


def logsig_to_sig(
        log_sig: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        time_aug: bool = False,
        lead_lag: bool = False,
        method: int = 1,
        scalar_term: bool = False,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(log_sig, torch.Tensor):
        return logsig_to_sig_forward(
            log_sig, dimension, degree, time_aug=time_aug, lead_lag=lead_lag,
            method=method, scalar_term=scalar_term, n_jobs=n_jobs)
    _reject_forward_ad("logsig_to_sig")
    op = _select_op(ops.logsig_to_sig_op, ops.EagerLogSigToSig, log_sig)
    return op(log_sig, dimension, degree, time_aug, lead_lag, method, scalar_term, n_jobs)


logsig_to_sig.__doc__ = logsig_to_sig_forward.__doc__


def log_sig_join(
        log_sig: Union[np.ndarray, torch.Tensor],
        displacement: Union[np.ndarray, torch.Tensor],
        dimension: int,
        degree: int,
        *,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(log_sig, torch.Tensor) or not isinstance(displacement, torch.Tensor):
        return log_sig_join_forward(log_sig, displacement, dimension, degree, n_jobs=n_jobs)
    _reject_forward_ad("log_sig_join")
    op = _select_op(ops.log_sig_join_op, ops.EagerLogSigJoin, log_sig, displacement)
    return op(log_sig, displacement, dimension, degree, n_jobs)


log_sig_join.__doc__ = log_sig_join_forward.__doc__


def linear_log_sig(displacement, dimension: int, degree: int, *,
                   method: int = 1, scalar_term: bool = False, n_jobs: int = 1):
    return linear_log_sig_forward(displacement, dimension, degree, method=method, scalar_term=scalar_term, n_jobs=n_jobs)


linear_log_sig.__doc__ = linear_log_sig_forward.__doc__
