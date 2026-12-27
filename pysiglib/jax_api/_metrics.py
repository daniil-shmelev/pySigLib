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

from __future__ import annotations

from ._common import jnp
from ._sig import transform_path
from ._kernels import sig_kernel_gram, branched_sig_kernel_gram
from ..kernels.sig_metrics import (
    _sig_score,
    _sig_mmd,
    sig_score as sig_score_forward,
    expected_sig_score as expected_sig_score_forward,
    sig_mmd as sig_mmd_forward,
)
from ..kernels.branched_sig_metrics import (
    _branched_sig_score,
    _branched_sig_mmd,
    branched_sig_score as branched_sig_score_forward,
    expected_branched_sig_score as expected_branched_sig_score_forward,
    branched_sig_mmd as branched_sig_mmd_forward,
)


def sig_score(
    sample,
    y,
    *,
    method="finite_difference",
    dyadic_order=None,
    order=None,
    lam: float = 1.0,
    static_kernel=None,
    time_aug: bool = False,
    lead_lag: bool = False,
    end_time: float = 1.0,
    n_jobs: int = 1,
    max_batch: int = -1,
):
    return _sig_score(
        sig_kernel_gram, jnp.asarray, sample, y,
        lam=lam, transform_fn=transform_path,
        dyadic_order=dyadic_order, method=method, order=order,
        static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
        end_time=end_time, n_jobs=n_jobs, max_batch=max_batch,
    )


sig_score.__doc__ = sig_score_forward.__doc__


def expected_sig_score(
    sample1,
    sample2,
    *,
    method="finite_difference",
    dyadic_order=None,
    order=None,
    lam: float = 1.0,
    static_kernel=None,
    time_aug: bool = False,
    lead_lag: bool = False,
    end_time: float = 1.0,
    n_jobs: int = 1,
    max_batch: int = -1,
):
    res = sig_score(sample1, sample2, dyadic_order=dyadic_order, method=method, order=order, lam=lam, static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag, end_time=end_time, n_jobs=n_jobs, max_batch=max_batch)
    return jnp.mean(res).reshape(1)


expected_sig_score.__doc__ = expected_sig_score_forward.__doc__


def sig_mmd(
    sample1,
    sample2,
    *,
    method="finite_difference",
    dyadic_order=None,
    order=None,
    static_kernel=None,
    time_aug: bool = False,
    lead_lag: bool = False,
    end_time: float = 1.0,
    n_jobs: int = 1,
    max_batch: int = -1,
):
    return _sig_mmd(
        sig_kernel_gram, jnp.asarray, sample1, sample2,
        transform_fn=transform_path,
        dyadic_order=dyadic_order, method=method, order=order,
        static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
        end_time=end_time, n_jobs=n_jobs, max_batch=max_batch,
    )


sig_mmd.__doc__ = sig_mmd_forward.__doc__


def branched_sig_score(
    sample1, sample2, depth=None, dyadic_order=None, *,
    method="finite_difference", order=None,
    lam=1.0,
    static_kernel=None, time_aug=False, lead_lag=False, end_time=1.0,
    correction1=None, correction2=None, n_jobs=1, max_batch=-1,
):
    return _branched_sig_score(
        branched_sig_kernel_gram, jnp.asarray, sample1, sample2, depth,
        dyadic_order=dyadic_order, method=method, order=order, lam=lam,
        static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
        end_time=end_time, correction1=correction1, correction2=correction2, n_jobs=n_jobs, max_batch=max_batch)


branched_sig_score.__doc__ = branched_sig_score_forward.__doc__


def expected_branched_sig_score(
    sample1, sample2, depth=None, dyadic_order=None, *,
    method="finite_difference", order=None,
    lam=1.0,
    static_kernel=None, time_aug=False, lead_lag=False, end_time=1.0,
    correction1=None, correction2=None, n_jobs=1, max_batch=-1,
):
    return branched_sig_score(
        sample1, sample2, depth, dyadic_order, method=method, order=order, lam=lam,
        static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
        end_time=end_time, correction1=correction1, correction2=correction2, n_jobs=n_jobs, max_batch=max_batch).mean().reshape(1)


expected_branched_sig_score.__doc__ = expected_branched_sig_score_forward.__doc__


def branched_sig_mmd(
    sample1, sample2, depth=None, dyadic_order=None, *,
    method="finite_difference", order=None,
    static_kernel=None, time_aug=False, lead_lag=False, end_time=1.0,
    correction1=None, correction2=None, n_jobs=1, max_batch=-1,
):
    return _branched_sig_mmd(
        branched_sig_kernel_gram, jnp.asarray, sample1, sample2, depth,
        dyadic_order=dyadic_order, method=method, order=order,
        static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
        end_time=end_time, correction1=correction1, correction2=correction2, n_jobs=n_jobs, max_batch=max_batch)


branched_sig_mmd.__doc__ = branched_sig_mmd_forward.__doc__
