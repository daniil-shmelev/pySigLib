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

"""
JAX-native static kernels for use with ``jax_api.sig_kernel``.

These are pure JAX implementations - backward passes are handled
automatically by JAX autodiff. Each kernel is a callable that takes
two batched paths ``(B, L, D)`` and returns the double-differenced
gram matrix ``(B, L-1, L-1)``.
"""

from abc import ABC, abstractmethod
import math
import jax.numpy as jnp

from ..kernels.static_kernels import (
    StaticKernel as _BaseStaticKernel,
    LinearKernel as _BaseLinearKernel,
    ScaledLinearKernel as _BaseScaledLinearKernel,
    RBFKernel as _BaseRBFKernel,
    PolynomialKernel as _BasePolynomialKernel,
    Matern12Kernel as _BaseMatern12Kernel,
    Matern32Kernel as _BaseMatern32Kernel,
    Matern52Kernel as _BaseMatern52Kernel,
    RationalQuadraticKernel as _BaseRationalQuadraticKernel,
)


class StaticKernel(ABC):
    __doc__ = _BaseStaticKernel.__doc__

    @abstractmethod
    def __call__(self, x, y):
        """
        Returns the double-differenced gram matrix of static kernels:

        .. math::

            \\{ \\kappa(x_s, y_t) - \\kappa(x_{s-1}, y_t) - \\kappa(x_s, y_{t-1}) + \\kappa(x_{s-1}, y_{t-1}) \\}_{1 \\leq s < L_1, 1 \\leq t < L_2}

        as a JAX array of shape ``(..., length_1 - 1, length_2 - 1)``.
        Gradients are computed automatically by JAX autodiff.
        """
        pass


def _double_diff(K):
    return K[..., 1:, 1:] - K[..., :-1, 1:] - K[..., 1:, :-1] + K[..., :-1, :-1]


def _squared_dist(x, y):
    x2 = jnp.sum(x * x, axis=-1, keepdims=True)
    y2 = jnp.sum(y * y, axis=-1, keepdims=True)
    return jnp.clip(x2 - 2 * jnp.matmul(x, jnp.swapaxes(y, -2, -1)) + jnp.swapaxes(y2, -2, -1), 0)


class LinearKernel(StaticKernel):
    __doc__ = _BaseLinearKernel.__doc__

    def __call__(self, x, y):
        dx = jnp.diff(x, axis=-2)
        dy = jnp.diff(y, axis=-2)
        return jnp.matmul(dx, jnp.swapaxes(dy, -2, -1))


class ScaledLinearKernel(StaticKernel):
    __doc__ = _BaseScaledLinearKernel.__doc__

    def __init__(self, scale: float = 1.):
        if scale < 0:
            raise ValueError(f"ScaledLinearKernel: scale must be >= 0, got {scale}")
        self.scale = scale
        self._scale_sq = scale ** 2

    def __call__(self, x, y):
        dx = jnp.diff(x, axis=-2)
        dy = jnp.diff(y, axis=-2)
        return self._scale_sq * jnp.matmul(dx, jnp.swapaxes(dy, -2, -1))


class RBFKernel(StaticKernel):
    __doc__ = _BaseRBFKernel.__doc__

    def __init__(self, sigma: float):
        if sigma <= 0:
            raise ValueError(f"RBFKernel: sigma must be > 0, got {sigma}")
        self.sigma = sigma
        self._one_over_sigma = 1. / sigma

    def __call__(self, x, y):
        dist2 = _squared_dist(x, y)
        K = jnp.exp(-dist2 * self._one_over_sigma)
        return _double_diff(K)


class PolynomialKernel(StaticKernel):
    __doc__ = _BasePolynomialKernel.__doc__

    def __init__(self, degree: float = 3., gamma: float = 1., scale: float = 1.):
        if degree < 0:
            raise ValueError(f"PolynomialKernel: degree must be >= 0, got {degree}")
        if scale < 0:
            raise ValueError(f"PolynomialKernel: scale must be >= 0, got {scale}")
        self.degree = degree
        self.gamma = gamma
        self.scale = scale
        self._needs_base_clamp = degree != int(degree)

    def __call__(self, x, y):
        inner = jnp.matmul(x, jnp.swapaxes(y, -2, -1))
        if self.degree == 0:
            K = jnp.full(inner.shape, self.scale, dtype=inner.dtype)
        else:
            base = inner + self.gamma
            if self._needs_base_clamp:
                base = jnp.clip(base, 0)
            K = self.scale * jnp.power(base, self.degree)
        return _double_diff(K)


class Matern12Kernel(StaticKernel):
    __doc__ = _BaseMatern12Kernel.__doc__

    def __init__(self, sigma: float):
        if sigma <= 0:
            raise ValueError(f"Matern12Kernel: sigma must be > 0, got {sigma}")
        self.sigma = sigma
        self._one_over_sigma = 1. / sigma

    def __call__(self, x, y):
        dist = jnp.sqrt(_squared_dist(x, y) + 1e-30)
        K = jnp.exp(-dist * self._one_over_sigma)
        return _double_diff(K)


class Matern32Kernel(StaticKernel):
    __doc__ = _BaseMatern32Kernel.__doc__

    def __init__(self, sigma: float):
        if sigma <= 0:
            raise ValueError(f"Matern32Kernel: sigma must be > 0, got {sigma}")
        self.sigma = sigma
        self._sqrt3_over_sigma = math.sqrt(3.) / sigma

    def __call__(self, x, y):
        D_scaled = jnp.sqrt(_squared_dist(x, y) + 1e-30) * self._sqrt3_over_sigma
        K = (1. + D_scaled) * jnp.exp(-D_scaled)
        return _double_diff(K)


class Matern52Kernel(StaticKernel):
    __doc__ = _BaseMatern52Kernel.__doc__

    def __init__(self, sigma: float):
        if sigma <= 0:
            raise ValueError(f"Matern52Kernel: sigma must be > 0, got {sigma}")
        self.sigma = sigma
        self._sqrt5_over_sigma = math.sqrt(5.) / sigma

    def __call__(self, x, y):
        u = jnp.sqrt(_squared_dist(x, y) + 1e-30) * self._sqrt5_over_sigma
        K = (1. + u + u * u / 3.) * jnp.exp(-u)
        return _double_diff(K)


class RationalQuadraticKernel(StaticKernel):
    __doc__ = _BaseRationalQuadraticKernel.__doc__

    def __init__(self, sigma: float, alpha: float = 1.):
        if sigma <= 0:
            raise ValueError(f"RationalQuadraticKernel: sigma must be > 0, got {sigma}")
        if alpha <= 0:
            raise ValueError(f"RationalQuadraticKernel: alpha must be > 0, got {alpha}")
        self.sigma = sigma
        self.alpha = alpha
        self._c = 2. * alpha * sigma ** 2

    def __call__(self, x, y):
        dist2 = _squared_dist(x, y)
        base = 1. + dist2 / self._c
        K = jnp.power(base, -self.alpha)
        return _double_diff(K)
