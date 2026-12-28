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

import inspect

import numpy as np
import torch


def _is_default_value(value, default):
    if value is default:
        return True
    if isinstance(value, (np.ndarray, torch.Tensor)) or isinstance(default, (np.ndarray, torch.Tensor)):
        return False
    try:
        return bool(value == default)
    except Exception:
        return False


class _BaseEstimator:
    """Lightweight scikit-learn-compatible base class with no sklearn dependency."""

    @classmethod
    def _get_param_names(cls):
        init = cls.__init__
        if init is object.__init__:
            return []
        sig = inspect.signature(init)
        parameters = [
            p for p in sig.parameters.values()
            if p.name != "self" and p.kind != p.VAR_KEYWORD
        ]
        for p in parameters:
            if p.kind == p.VAR_POSITIONAL:
                raise RuntimeError(
                    f"{cls.__name__}.__init__ should not take varargs (*args)."
                )
        return [p.name for p in parameters]

    def get_params(self, deep=True):
        """Get parameters for this estimator.

        :param deep: If True, return parameters for nested estimators as well.
        :type deep: bool
        :return: Parameter names mapped to their current values.
        :rtype: dict
        """
        out = {}
        for key in self._get_param_names():
            value = getattr(self, key)
            if deep and hasattr(value, "get_params") and not isinstance(value, type):
                deep_items = value.get_params().items()
                out.update((f"{key}__{k}", val) for k, val in deep_items)
            out[key] = value
        return out

    def set_params(self, **params):
        """Set the parameters of this estimator.

        :param params: Estimator parameters to update.
        :return: Estimator instance.
        :rtype: self
        """
        if not params:
            return self
        valid_params = self.get_params(deep=True)
        nested = {}
        for key, value in params.items():
            key_head, delim, sub_key = key.partition("__")
            if key_head not in valid_params:
                raise ValueError(
                    f"Invalid parameter {key!r} for estimator {type(self).__name__}."
                )
            if delim:
                nested.setdefault(key_head, {})[sub_key] = value
            else:
                setattr(self, key, value)
        for key_head, sub_params in nested.items():
            valid_params[key_head].set_params(**sub_params)
        return self

    def _check_is_fitted(self, attributes=("words_",)):
        for attr in attributes:
            if not hasattr(self, attr):
                raise RuntimeError(
                    f"This {type(self).__name__} instance is not fitted yet. "
                    "Call 'fit' before using this estimator."
                )

    def __repr__(self):
        sig = inspect.signature(type(self).__init__)
        parts = []
        for name in self._get_param_names():
            value = getattr(self, name)
            default = sig.parameters[name].default
            if default is inspect.Parameter.empty or not _is_default_value(value, default):
                parts.append(f"{name}={value!r}")
        return f"{type(self).__name__}({', '.join(parts)})"
