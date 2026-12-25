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

import numpy as np
import torch


def _has_non_empty_correction(correction):
    if correction is None:
        return False
    if isinstance(correction, torch.Tensor):
        return correction.numel() != 0
    return np.asarray(correction).size != 0


def _require_first_order(op_name: str) -> None:
    if torch.is_grad_enabled():
        raise NotImplementedError(f"{op_name} supports first-order reverse differentiation only")
