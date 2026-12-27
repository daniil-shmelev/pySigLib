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

import os
import numpy as np
import torch

from .dtypes import SUPPORTED_DTYPES, SUPPORTED_DTYPES_STR

def get_type_str(type_):
    try:
        if hasattr(type_, '__name__'):
            return type_.__name__
        return str(type_)
    except Exception:
        return "UNKNOWN"

def check_type(param, param_name, type_):
    if not isinstance(param, type_):
        raise TypeError(param_name + " must be of type " + get_type_str(type_) + ", got " + get_type_str(type(param)) + " instead")

def check_type_multiple(param, param_name, type_tuple):
    if not isinstance(param, type_tuple):
        type_tuple_str = ' or '.join(get_type_str(type_) for type_ in type_tuple)
        raise TypeError(param_name + " must be of type " + type_tuple_str + ", got " + get_type_str(type(param)) + " instead")

def check_non_neg(param, param_name):
    if param < 0:
        raise ValueError(param_name + " must be a non-negative integer, got " + param_name + " = " + str(param))

def _check_basis_parameters(dimension, degree):
    check_type(dimension, "dimension", int)
    check_type(degree, "degree", int)
    check_non_neg(dimension, "dimension")
    check_non_neg(degree, "degree")

def _check_basis_index(idx, size):
    check_type(idx, "idx", int)
    if not 0 <= idx < size:
        raise ValueError("idx is out of range for the requested coordinate family")

def check_pos(param, param_name):
    if param <= 0:
        raise ValueError(param_name + " must be a positive integer, got " + param_name + " = " + str(param))

def check_n_jobs(n_jobs):
    check_type(n_jobs, "n_jobs", int)
    if n_jobs == 0:
        raise ValueError("n_jobs cannot be 0")

def check_dtype(arr, arr_name):
    if arr.dtype not in SUPPORTED_DTYPES:
        raise TypeError(arr_name + ".dtype must be " + SUPPORTED_DTYPES_STR + ", got " + str(arr.dtype) + " instead")

def ensure_contiguous_storage(arr):
    if isinstance(arr, torch.Tensor):
        return arr.contiguous()

    if isinstance(arr, np.ndarray):
        if arr.flags['C_CONTIGUOUS'] and arr.flags['ALIGNED'] and arr.flags['WRITEABLE']:
            return arr
        return np.array(arr, order='C', copy=True)

    raise TypeError("Unexpected error in ensure_contiguous_storage: arr must be of type torch.Tensor or numpy.ndarray")

def should_check_cuda_warnings(tensor):
    """Return True if host-side warning checks should run on ``tensor``.

    CPU arrays and tensors are always checked. CUDA tensors skip
    host-stalling reductions by default, unless ``PYSIGLIB_CUDA_CHECK_FINITE``
    is set to a truthy value (``1``, ``true``, ``yes``, ``on``) and the
    current CUDA stream is not capturing a graph.
    """
    if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
        return True
    flag = os.environ.get("PYSIGLIB_CUDA_CHECK_FINITE", "").strip().lower()
    if flag not in ("1", "true", "yes", "on"):
        return False
    return not torch.cuda.is_current_stream_capturing()

def parse_dyadic_order(dyadic_order):
    if isinstance(dyadic_order, tuple) and len(dyadic_order) == 2:
        do1, do2 = dyadic_order
    elif isinstance(dyadic_order, int):
        do1 = do2 = dyadic_order
    else:
        raise TypeError("dyadic_order must be an integer or a tuple of length 2")
    if do1 < 0 or do2 < 0:
        raise ValueError("dyadic_order must be a non-negative integer or tuple of non-negative integers")
    return do1, do2

def dyadic_grid_length(path_length, dyadic_order):
    return ((path_length - 1) * (1 << dyadic_order)) + 1

def check_log_sig_method(method):
    if method < 0 or method > 3:
        raise ValueError("method must be one of 0, 1, 2 or 3. Got " + str(method) + " instead.")

def check_word(word, max_val, word_name):
    if type(word) is not tuple and not isinstance(word, tuple):
        raise TypeError(word_name + " must be a tuple of integers.")

    for i in word:
        if type(i) is not int and not isinstance(i, int):
            raise TypeError(
                word_name + " must be a tuple of integers. Found element of type " + str(type(i)) + " instead.")
        if not 0 <= i < max_val:
            raise ValueError(word_name + " must only contain letters in the range [0, " + str(max_val) + ")")

def check_word_list(arr, max_val, arr_name):
    if type(arr) is not list and not isinstance(arr, list):
        raise TypeError(arr_name + " must be a list of tuples of integers.")

    for word in arr:
        if type(word) is not tuple and not isinstance(word, tuple):
            raise TypeError("Every word in " + arr_name + " must be a tuple of integers.")
        for i in word:
            if type(i) is not int and not isinstance(i, int):
                raise TypeError(
                    "Every word in " + arr_name + " must be a tuple of integers. Found element of type " + str(type(i)) + " instead.")
            if not 0 <= i < max_val:
                raise ValueError("Every word in " + arr_name + " must only contain letters in the range [0, " + str(max_val) + ")")

def check_word_or_word_list(param, max_val, param_name):
    try:
        if isinstance(param, tuple):
            check_word(param, max_val, param_name)
            return [param]
        if isinstance(param, list):
            check_word_list(param, max_val, param_name)
            return param
    except Exception as e:
        raise type(e)("Error processing words: " + str(e)) from e

    raise TypeError(param_name + " must be a tuple of integers or a list of tuples of integers.")
