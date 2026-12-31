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

from ..sig.ew_sig import ew_sig as ew_sig_forward, ew_log_sig as ew_log_sig_forward, _check_ew_log_sig_method
from ._common import _reject_forward_ad, _select_op
from ._log_sig import sig_to_log_sig
from ._ops import _ew_sig as ops


def ew_sig(
        path: Union[np.ndarray, torch.Tensor],
        decay: Union[np.ndarray, torch.Tensor],
        degree: int,
        *,
        clock: Union[np.ndarray, torch.Tensor, None] = None,
        time_aug: bool = False,
        end_time: float = 1.,
        dyadic_order: int = 2,
        scalar_term: bool = False,
        stream: bool = False,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    tensors = (path, decay) if clock is None else (path, decay, clock)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        return ew_sig_forward(path, decay, degree, clock=clock, time_aug=time_aug, end_time=end_time,
                              dyadic_order=dyadic_order, scalar_term=scalar_term, stream=stream, n_jobs=n_jobs)
    _reject_forward_ad("ew_sig")
    op = _select_op(ops.ew_sig_op, ops.EagerEwSig, *tensors)
    return op(path, decay, clock, degree, time_aug, end_time, dyadic_order, scalar_term, stream, n_jobs)


ew_sig.__doc__ = ew_sig_forward.__doc__


def ew_log_sig(
        path: Union[np.ndarray, torch.Tensor],
        decay: Union[np.ndarray, torch.Tensor],
        degree: int,
        *,
        clock: Union[np.ndarray, torch.Tensor, None] = None,
        time_aug: bool = False,
        end_time: float = 1.,
        dyadic_order: int = 2,
        method: int = 1,
        scalar_term: bool = False,
        stream: bool = False,
        n_jobs: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    _check_ew_log_sig_method(method)
    sig_ = ew_sig(path, decay, degree, clock=clock, time_aug=time_aug, end_time=end_time, dyadic_order=dyadic_order,
                  scalar_term=scalar_term, stream=stream, n_jobs=n_jobs)
    return sig_to_log_sig(sig_, int(path.shape[-1]), degree, time_aug=time_aug, method=method, n_jobs=n_jobs)


ew_log_sig.__doc__ = ew_log_sig_forward.__doc__
