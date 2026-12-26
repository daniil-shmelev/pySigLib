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

"""Branched kernel scores and unbiased squared MMD."""
from functools import partial
import numpy as np
from .branched_sig_kernel import branched_sig_kernel_gram
from .sig_kernel import _ensure_3d
from .sig_metrics import _as_tensor_safe, _off_diagonal_sum


def _flat_correction(asarray, correction):
    """Convert to the array type of the samples, whose batch dimensions are flattened."""
    if correction is None:
        return None
    correction = asarray(correction)
    return correction.reshape(-1, *correction.shape[-2:]) if correction.ndim > 3 else correction


def _branched_sig_score(kernel_gram, asarray, sample1, sample2, depth, lam=1.0, correction1=None, correction2=None, **kwargs):
    sample1, sample2 = asarray(sample1), asarray(sample2)
    correction1 = _flat_correction(asarray, correction1)
    correction2 = _flat_correction(asarray, correction2)
    target_shape = tuple(sample2.shape[:-2])
    sample1, sample2 = _ensure_3d(sample1), _ensure_3d(sample2)
    m, n = sample1.shape[0], sample2.shape[0]
    if m < 2:
        raise ValueError("branched_sig_score requires at least two paths in sample1")
    if n == 0:
        raise ValueError("branched_sig_score requires a nonempty second sample")
    kernel = partial(kernel_gram, depth=depth, **kwargs)
    xx = kernel(sample1, sample1, correction1=correction1, correction2=correction1)
    xy = kernel(sample1, sample2, correction1=correction1, correction2=correction2)
    xx_mean = _off_diagonal_sum(xx) / (m * (m - 1))
    result = lam * xx_mean - 2 * xy.mean(axis=0)
    return result.reshape(target_shape) if target_shape else result.reshape(1)


def _branched_sig_mmd(kernel_gram, asarray, sample1, sample2, depth, correction1=None, correction2=None, **kwargs):
    sample1, sample2 = _ensure_3d(asarray(sample1)), _ensure_3d(asarray(sample2))
    correction1 = _flat_correction(asarray, correction1)
    correction2 = _flat_correction(asarray, correction2)
    m, n = sample1.shape[0], sample2.shape[0]
    if m < 2 or n < 2:
        raise ValueError("branched_sig_mmd requires at least two paths in each sample")
    kernel = partial(kernel_gram, depth=depth, **kwargs)
    xx = kernel(sample1, sample1, correction1=correction1, correction2=correction1)
    xy = kernel(sample1, sample2, correction1=correction1, correction2=correction2)
    yy = kernel(sample2, sample2, correction1=correction2, correction2=correction2)
    xx_mean = _off_diagonal_sum(xx) / (m * (m - 1))
    yy_mean = _off_diagonal_sum(yy) / (n * (n - 1))
    return xx_mean - 2 * xy.mean() + yy_mean


def branched_sig_score(
    sample1, sample2, depth=None, dyadic_order=None, *,
    method="finite_difference", order=None,
    lam=1.0,
    static_kernel=None, time_aug=False, lead_lag=False, end_time=1.0,
    correction1=None, correction2=None, n_jobs=1, max_batch=-1,
):
    """Compute the kernel score for each target path with the BCK kernel.

    ``depth`` truncates tree depth; omit it for ``method="polynomial"``. ``method``, ``dyadic_order``, ``order``,
    static kernels and path transforms follow :func:`branched_sig_kernel`.
    ``correction1`` and ``correction2`` correct the paths of the first and second sample.
    Leading batch dimensions are flattened as distribution samples.
    The first sample must contain at least two paths.
    """
    result = _branched_sig_score(
        branched_sig_kernel_gram, _as_tensor_safe, sample1, sample2, depth,
        dyadic_order=dyadic_order, method=method, order=order, lam=lam,
        static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
        end_time=end_time, correction1=correction1, correction2=correction2, n_jobs=n_jobs, max_batch=max_batch)
    return result.numpy() if isinstance(sample1, np.ndarray) else result


def expected_branched_sig_score(
    sample1, sample2, depth=None, dyadic_order=None, *,
    method="finite_difference", order=None,
    lam=1.0,
    static_kernel=None, time_aug=False, lead_lag=False, end_time=1.0,
    correction1=None, correction2=None, n_jobs=1, max_batch=-1,
):
    """Compute the expected kernel score with the BCK kernel.

    ``depth`` truncates tree depth; omit it for ``method="polynomial"``. ``method``, ``dyadic_order``, ``order``,
    static kernels and path transforms follow :func:`branched_sig_kernel`.
    ``correction1`` and ``correction2`` correct the paths of the first and second sample.
    Leading batch dimensions are flattened as distribution samples.
    The first sample must contain at least two paths.
    """
    return branched_sig_score(
        sample1, sample2, depth, dyadic_order, method=method, order=order, lam=lam,
        static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
        end_time=end_time, correction1=correction1, correction2=correction2, n_jobs=n_jobs, max_batch=max_batch).mean().reshape(1)


def branched_sig_mmd(
    sample1, sample2, depth=None, dyadic_order=None, *,
    method="finite_difference", order=None,
    static_kernel=None, time_aug=False, lead_lag=False, end_time=1.0,
    correction1=None, correction2=None, n_jobs=1, max_batch=-1,
):
    """Compute unbiased squared MMD with the BCK kernel.

    ``depth`` truncates tree depth; omit it for ``method="polynomial"``. ``method``, ``dyadic_order``, ``order``,
    static kernels and path transforms follow :func:`branched_sig_kernel`.
    ``correction1`` and ``correction2`` correct the paths of the first and second sample.
    Leading batch dimensions are flattened as distribution samples.
    Both samples must contain at least two paths; the unbiased estimate can be negative.
    """
    result = _branched_sig_mmd(
        branched_sig_kernel_gram, _as_tensor_safe, sample1, sample2, depth,
        dyadic_order=dyadic_order, method=method, order=order,
        static_kernel=static_kernel, time_aug=time_aug, lead_lag=lead_lag,
        end_time=end_time, correction1=correction1, correction2=correction2, n_jobs=n_jobs, max_batch=max_batch)
    return result.numpy() if isinstance(sample1, np.ndarray) else result
