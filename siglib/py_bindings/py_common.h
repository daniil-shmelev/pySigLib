/* Copyright 2026 Daniil Shmelev
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ========================================================================= */

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "cpsig.h"

namespace nb = nanobind;

namespace pysiglib_nb {

enum class DType : uint8_t { F32, F64 };
enum class ArrayKind : uint8_t { NumPy, Torch };
enum class DeviceKind : uint8_t { CPU, CUDA };

template <typename Fn>
decltype(auto) dispatch_dtype(DType dt, Fn&& fn) {
    if (dt == DType::F32) {
        return fn.template operator()<float>();
    }
    return fn.template operator()<double>();
}

struct SmallShape {
    static constexpr int MAX_DIMS = 16;
    std::array<int64_t, MAX_DIMS> dims{};
    int ndim = 0;

    void push(int64_t d) {
        if (ndim >= MAX_DIMS) {
            throw nb::value_error("Array exceeds maximum supported rank (16).");
        }
        dims[static_cast<size_t>(ndim++)] = d;
    }

    int64_t operator[](int i) const { return dims[static_cast<size_t>(i)]; }
    int64_t back(int from_end = 1) const { return dims[static_cast<size_t>(ndim - from_end)]; }

    SmallShape leading(int drop_trailing) const {
        SmallShape out;
        int keep = ndim - drop_trailing;
        for (int i = 0; i < keep; ++i) {
            out.push(dims[static_cast<size_t>(i)]);
        }
        return out;
    }

    uint64_t product() const {
        uint64_t p = 1;
        for (int i = 0; i < ndim; ++i) {
            p *= static_cast<uint64_t>(dims[static_cast<size_t>(i)]);
        }
        return p;
    }

    bool operator==(const SmallShape& other) const {
        if (ndim != other.ndim) return false;
        for (int i = 0; i < ndim; ++i) {
            if (dims[static_cast<size_t>(i)] != other.dims[static_cast<size_t>(i)]) return false;
        }
        return true;
    }

    bool operator!=(const SmallShape& other) const { return !(*this == other); }

    std::string to_string() const;
    nb::tuple to_tuple() const;
};

struct ArrayView {
    nb::object owner;
    nb::object torch_device;
    void* data = nullptr;
    SmallShape shape;
    uint64_t numel = 0;
    DType dtype = DType::F64;
    ArrayKind kind = ArrayKind::NumPy;
    DeviceKind device = DeviceKind::CPU;
    Py_buffer pybuf{};
    bool has_pybuf = false;

    ArrayView() = default;
    ~ArrayView() { release(); }

    ArrayView(const ArrayView&) = delete;
    ArrayView& operator=(const ArrayView&) = delete;

    ArrayView(ArrayView&& other) noexcept
        : owner(std::move(other.owner)),
          torch_device(std::move(other.torch_device)),
          data(other.data),
          shape(other.shape),
          numel(other.numel),
          dtype(other.dtype),
          kind(other.kind),
          device(other.device),
          pybuf(other.pybuf),
          has_pybuf(other.has_pybuf) {
        other.data = nullptr;
        other.has_pybuf = false;
    }

    ArrayView& operator=(ArrayView&& other) noexcept {
        if (this != &other) {
            release();
            owner = std::move(other.owner);
            torch_device = std::move(other.torch_device);
            data = other.data;
            shape = other.shape;
            numel = other.numel;
            dtype = other.dtype;
            kind = other.kind;
            device = other.device;
            pybuf = other.pybuf;
            has_pybuf = other.has_pybuf;
            other.data = nullptr;
            other.has_pybuf = false;
        }
        return *this;
    }

    void release() noexcept {
        if (has_pybuf) {
            PyBuffer_Release(&pybuf);
            has_pybuf = false;
        }
    }

    template <typename T>
    const T* cptr() const noexcept {
        return reinterpret_cast<const T*>(data);
    }

    template <typename T>
    T* mptr() noexcept {
        return reinterpret_cast<T*>(data);
    }
};

struct PathView {
    ArrayView arr;
    SmallShape batch_shape;
    uint64_t batch_size = 1;
    uint64_t data_length = 0;
    uint64_t data_dimension = 0;
    uint64_t length = 0;
    uint64_t dimension = 0;
    bool time_aug = false;
    bool lead_lag = false;
    double end_time = 1.0;
};

struct SigView {
    ArrayView arr;
    SmallShape batch_shape;
    uint64_t batch_size = 1;
    uint64_t width = 0;
};

struct CorrectionView {
    ArrayView arr;
    bool has_data = false;
    uint64_t length = 0;
    uint64_t batch_stride = 0;
    uint64_t segment_stride = 0;

    template <typename T>
    const T* cptr() const noexcept {
        return has_data ? arr.cptr<T>() : nullptr;
    }
};

// =========================================================================
// Cached Python module/type/attribute handles (cleared on shutdown)
// =========================================================================

struct PyCache {
    bool initialized = false;
    PyObject* np_module = nullptr;
    PyObject* np_ndarray_type = nullptr;
    PyObject* np_array_fn = nullptr;
    PyObject* np_empty_fn = nullptr;
    PyObject* np_zeros_fn = nullptr;
    PyObject* np_float32 = nullptr;
    PyObject* np_float64 = nullptr;

    PyObject* torch_module = nullptr;
    PyObject* torch_tensor_type = nullptr;
    PyObject* torch_empty_fn = nullptr;
    PyObject* torch_zeros_fn = nullptr;
    PyObject* torch_float32 = nullptr;
    PyObject* torch_float64 = nullptr;
    PyObject* torch_aminmax_fn = nullptr;
    PyObject* torch_stack_fn = nullptr;
    PyObject* torch_cuda_device = nullptr;
    PyObject* torch_cuda_current_stream = nullptr;
    PyObject* torch_cuda_is_capturing = nullptr;
    PyObject* os_environ_get = nullptr;
    PyObject* str_cuda_check_finite = nullptr;

    PyObject* attr_dtype = nullptr;
    PyObject* attr_shape = nullptr;
    PyObject* attr_device = nullptr;
    PyObject* attr_type = nullptr;
    PyObject* attr_is_contiguous = nullptr;
    PyObject* attr_contiguous = nullptr;
    PyObject* attr_data_ptr = nullptr;
    PyObject* attr_cuda_stream = nullptr;
    PyObject* attr_enter = nullptr;
    PyObject* attr_exit = nullptr;
    PyObject* attr_tolist = nullptr;

    void ensure_initialized();
    void clear() noexcept;
};

PyCache& py_cache();

// =========================================================================
// Dynamic CUDA API table (loaded via init_cuda(cusig_path))
// =========================================================================

template <typename FnF, typename FnD>
struct CudaFnPair {
    FnF f = nullptr;
    FnD d = nullptr;

    template <typename T>
    auto get() const noexcept {
        if constexpr (std::is_same_v<T, float>) return f;
        else return d;
    }
};

struct CudaApi {
    bool loaded = false;
    void* handle = nullptr;

    const char* (*last_error_message)() noexcept = nullptr;
    void (*shutdown)() noexcept = nullptr;
    void (*set_stream)(void*) noexcept = nullptr;
    void* (*get_stream)() noexcept = nullptr;
    int (*set_cache_dir)(const char*) noexcept = nullptr;
    int (*clear_cache)(bool) noexcept = nullptr;
    int (*prepare_log_sig)(uint64_t, uint64_t, int, bool) noexcept = nullptr;
    int (*prepare_branched_sig)(uint64_t, uint64_t, bool, bool) noexcept = nullptr;
    int (*prepare_branched_log_sig)(uint64_t, uint64_t, int, bool, bool) noexcept = nullptr;
    int (*prepare_branched_sig_coef)(const uint64_t*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool) noexcept = nullptr;

    #define PYSIGLIB_DECL_CUDA_PAIR(NAME, ARGS_F, ARGS_D) \
        CudaFnPair<int (*) ARGS_F noexcept, int (*) ARGS_D noexcept> NAME;

    PYSIGLIB_DECL_CUDA_PAIR(transform_path,
        (const float*, float*, uint64_t, uint64_t, uint64_t, bool, bool, float),
        (const double*, double*, uint64_t, uint64_t, uint64_t, bool, bool, double))
    PYSIGLIB_DECL_CUDA_PAIR(transform_path_backprop,
        (const float*, float*, uint64_t, uint64_t, uint64_t, bool, bool, float),
        (const double*, double*, uint64_t, uint64_t, uint64_t, bool, bool, double))
    PYSIGLIB_DECL_CUDA_PAIR(signature,
        (const float*, float*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, float, bool, const float*, uint64_t, uint64_t, uint64_t, int, uint64_t),
        (const double*, double*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, double, bool, const double*, uint64_t, uint64_t, uint64_t, int, uint64_t))
    PYSIGLIB_DECL_CUDA_PAIR(sig_backprop,
        (const float*, float*, const float*, const float*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, float, bool, const float*, uint64_t, uint64_t, uint64_t, int, uint64_t),
        (const double*, double*, const double*, const double*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, double, bool, const double*, uint64_t, uint64_t, uint64_t, int, uint64_t))
    PYSIGLIB_DECL_CUDA_PAIR(sig_combine,
        (const float*, const float*, float*, uint64_t, uint64_t, uint64_t, bool),
        (const double*, const double*, double*, uint64_t, uint64_t, uint64_t, bool))
    PYSIGLIB_DECL_CUDA_PAIR(sig_combine_backprop,
        (const float*, float*, float*, const float*, const float*, uint64_t, uint64_t, uint64_t, bool),
        (const double*, double*, double*, const double*, const double*, uint64_t, uint64_t, uint64_t, bool))
    PYSIGLIB_DECL_CUDA_PAIR(linear_sig,
        (const float*, float*, uint64_t, uint64_t, uint64_t, bool),
        (const double*, double*, uint64_t, uint64_t, uint64_t, bool))
    PYSIGLIB_DECL_CUDA_PAIR(sig_join,
        (const float*, const float*, float*, uint64_t, uint64_t, uint64_t, bool, bool),
        (const double*, const double*, double*, uint64_t, uint64_t, uint64_t, bool, bool))
    PYSIGLIB_DECL_CUDA_PAIR(sig_join_backprop,
        (const float*, float*, float*, const float*, const float*, uint64_t, uint64_t, uint64_t, bool, bool),
        (const double*, double*, double*, const double*, const double*, uint64_t, uint64_t, uint64_t, bool, bool))
    PYSIGLIB_DECL_CUDA_PAIR(sig_coef,
        (const float*, float*, const uint64_t*, uint64_t, const uint64_t*, uint64_t, uint64_t, uint64_t, bool, bool, float, bool, int),
        (const double*, double*, const uint64_t*, uint64_t, const uint64_t*, uint64_t, uint64_t, uint64_t, bool, bool, double, bool, int))
    PYSIGLIB_DECL_CUDA_PAIR(sig_coef_backprop,
        (const float*, float*, const float*, const float*, const uint64_t*, uint64_t, const uint64_t*, uint64_t, uint64_t, uint64_t, bool, bool, float, int),
        (const double*, double*, const double*, const double*, const uint64_t*, uint64_t, const uint64_t*, uint64_t, uint64_t, uint64_t, bool, bool, double, int))

    PYSIGLIB_DECL_CUDA_PAIR(sig_to_log_sig,
        (const float*, float*, uint64_t, uint64_t, uint64_t, int, bool),
        (const double*, double*, uint64_t, uint64_t, uint64_t, int, bool))
    PYSIGLIB_DECL_CUDA_PAIR(sig_to_log_sig_backprop,
        (const float*, float*, const float*, uint64_t, uint64_t, uint64_t, int, bool),
        (const double*, double*, const double*, uint64_t, uint64_t, uint64_t, int, bool))
    PYSIGLIB_DECL_CUDA_PAIR(log_sig_combine,
        (const float*, const float*, float*, uint64_t, uint64_t, uint64_t),
        (const double*, const double*, double*, uint64_t, uint64_t, uint64_t))
    PYSIGLIB_DECL_CUDA_PAIR(log_sig_combine_backprop,
        (const float*, float*, float*, const float*, const float*, uint64_t, uint64_t, uint64_t),
        (const double*, double*, double*, const double*, const double*, uint64_t, uint64_t, uint64_t))
    PYSIGLIB_DECL_CUDA_PAIR(log_sig_from_path,
        (const float*, float*, uint64_t, uint64_t, uint64_t, uint64_t),
        (const double*, double*, uint64_t, uint64_t, uint64_t, uint64_t))
    PYSIGLIB_DECL_CUDA_PAIR(log_sig_from_path_backprop,
        (const float*, float*, const float*, uint64_t, uint64_t, uint64_t, uint64_t),
        (const double*, double*, const double*, uint64_t, uint64_t, uint64_t, uint64_t))
    PYSIGLIB_DECL_CUDA_PAIR(logsig_to_sig,
        (const float*, float*, uint64_t, uint64_t, uint64_t, int, bool),
        (const double*, double*, uint64_t, uint64_t, uint64_t, int, bool))
    PYSIGLIB_DECL_CUDA_PAIR(logsig_to_sig_backprop,
        (const float*, float*, const float*, uint64_t, uint64_t, uint64_t, int, bool),
        (const double*, double*, const double*, uint64_t, uint64_t, uint64_t, int, bool))
    PYSIGLIB_DECL_CUDA_PAIR(log_sig_join,
        (const float*, const float*, float*, uint64_t, uint64_t, uint64_t),
        (const double*, const double*, double*, uint64_t, uint64_t, uint64_t))
    PYSIGLIB_DECL_CUDA_PAIR(log_sig_join_backprop,
        (const float*, float*, float*, const float*, const float*, uint64_t, uint64_t, uint64_t),
        (const double*, double*, double*, const double*, const double*, uint64_t, uint64_t, uint64_t))

    PYSIGLIB_DECL_CUDA_PAIR(branched_sig,
        (const float*, float*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, float, bool, bool, const float*, uint64_t, uint64_t, uint64_t),
        (const double*, double*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, double, bool, bool, const double*, uint64_t, uint64_t, uint64_t))
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_backprop,
        (const float*, float*, const float*, const float*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, float, bool, bool, const float*, uint64_t, uint64_t, uint64_t),
        (const double*, double*, const double*, const double*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, double, bool, bool, const double*, uint64_t, uint64_t, uint64_t))
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_combine,
        (const float*, const float*, float*, uint64_t, uint64_t, uint64_t, bool, bool),
        (const double*, const double*, double*, uint64_t, uint64_t, uint64_t, bool, bool))
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_combine_backprop,
        (const float*, const float*, const float*, float*, float*, uint64_t, uint64_t, uint64_t, bool, bool),
        (const double*, const double*, const double*, double*, double*, uint64_t, uint64_t, uint64_t, bool, bool))
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_to_log_sig,
        (const float*, float*, uint64_t, uint64_t, uint64_t, int, bool, bool),
        (const double*, double*, uint64_t, uint64_t, uint64_t, int, bool, bool))
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_to_log_sig_backprop,
        (const float*, const float*, float*, uint64_t, uint64_t, uint64_t, int, bool, bool),
        (const double*, const double*, double*, uint64_t, uint64_t, uint64_t, int, bool, bool))
    PYSIGLIB_DECL_CUDA_PAIR(branched_log_sig_from_path,
        (const float*, float*, uint64_t, uint64_t, uint64_t, uint64_t),
        (const double*, double*, uint64_t, uint64_t, uint64_t, uint64_t))
    PYSIGLIB_DECL_CUDA_PAIR(branched_log_sig_from_path_backprop,
        (const float*, float*, const float*, uint64_t, uint64_t, uint64_t, uint64_t),
        (const double*, double*, const double*, uint64_t, uint64_t, uint64_t, uint64_t))
    PYSIGLIB_DECL_CUDA_PAIR(branched_log_sig_join,
        (const float*, const float*, float*, uint64_t, uint64_t, uint64_t, bool),
        (const double*, const double*, double*, uint64_t, uint64_t, uint64_t, bool))
    PYSIGLIB_DECL_CUDA_PAIR(branched_log_sig_join_backprop,
        (const float*, float*, float*, const float*, const float*, uint64_t, uint64_t, uint64_t, bool),
        (const double*, double*, double*, const double*, const double*, uint64_t, uint64_t, uint64_t, bool))
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_coef,
        (const float*, float*, const uint64_t*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, float, bool, const float*, uint64_t, uint64_t, uint64_t),
        (const double*, double*, const uint64_t*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, double, bool, const double*, uint64_t, uint64_t, uint64_t))
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_coef_backprop,
        (const float*, float*, const float*, const float*, const uint64_t*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, float, bool, const float*, uint64_t, uint64_t, uint64_t),
        (const double*, double*, const double*, const double*, const uint64_t*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, double, bool, const double*, uint64_t, uint64_t, uint64_t))

    PYSIGLIB_DECL_CUDA_PAIR(sig_kernel,
        (const float*, float*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool),
        (const double*, double*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool))
    PYSIGLIB_DECL_CUDA_PAIR(sig_kernel_backprop,
        (const float*, float*, const float*, const float*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool),
        (const double*, double*, const double*, const double*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool))
    PYSIGLIB_DECL_CUDA_PAIR(sig_kernel_paths,
        (const float*, const float*, float*, uint64_t, uint64_t, bool, bool, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int, float),
        (const double*, const double*, double*, uint64_t, uint64_t, bool, bool, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int, double))
    PYSIGLIB_DECL_CUDA_PAIR(sig_kernel_paths_backprop,
        (const float*, const float*, const float*, float*, float*, uint64_t, uint64_t, bool, bool, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int, float),
        (const double*, const double*, const double*, double*, double*, uint64_t, uint64_t, bool, bool, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int, double))
    PYSIGLIB_DECL_CUDA_PAIR(sig_kernel_poly,
        (const float*, float*, float*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool),
        (const double*, double*, double*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool))
    PYSIGLIB_DECL_CUDA_PAIR(sig_kernel_poly_backprop,
        (const float*, float*, const float*, const float*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool),
        (const double*, double*, const double*, const double*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool))
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_kernel,
        (const float*, float*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool),
        (const double*, double*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool))
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_kernel_backprop,
        (const float*, float*, const float*, const float*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool),
        (const double*, double*, const double*, const double*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool))
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_kernel_poly_scale,
        (const float*, float*, uint64_t, uint64_t),
        (const double*, double*, uint64_t, uint64_t))
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_kernel_poly_scale_linear,
        (const float*, float*, uint64_t, uint64_t, uint64_t),
        (const double*, double*, uint64_t, uint64_t, uint64_t))
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_kernel_poly,
        (const float*, float*, float*, uint64_t, uint64_t, uint64_t, uint64_t, bool),
        (const double*, double*, double*, uint64_t, uint64_t, uint64_t, uint64_t, bool))
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_kernel_poly_backprop,
        (const float*, float*, const float*, const float*, uint64_t, uint64_t, uint64_t, uint64_t, bool),
        (const double*, double*, const double*, const double*, uint64_t, uint64_t, uint64_t, uint64_t, bool))
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_kernel_poly_corrected_scale,
        (const float*, float*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t),
        (const double*, double*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t))
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_kernel_poly_corrected,
        (const float*, const float*, float*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool),
        (const double*, const double*, double*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool))
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_kernel_poly_corrected_backprop,
        (const float*, const float*, const float*, float*, float*, float*, float*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool),
        (const double*, const double*, const double*, double*, double*, double*, double*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool))

    #undef PYSIGLIB_DECL_CUDA_PAIR
};

CudaApi& cuda_api();
void init_cuda(const std::string& lib_path);

// =========================================================================
// Validation, extraction, allocation, CUDA guard, and error helpers
// =========================================================================

uint64_t check_non_neg(int64_t val, const char* name);
uint64_t check_pos(int64_t val, const char* name);
void check_n_jobs(int n_jobs);
uint64_t aug_dim(uint64_t dimension, bool time_aug, bool lead_lag);
uint64_t checked_sig_length(uint64_t dimension, uint64_t degree, bool scalar_term);
uint64_t checked_log_sig_length(uint64_t dimension, uint64_t degree);
uint64_t checked_branched_sig_length(uint64_t dimension, uint64_t degree, bool planar, bool scalar_term);
uint64_t checked_branched_log_sig_length(uint64_t dimension, uint64_t degree, bool planar);

ArrayView extract_array(nb::handle obj, const char* param_name);
PathView extract_path(nb::handle obj, bool time_aug, bool lead_lag, double end_time, const char* param_name);
SigView extract_sig(nb::handle obj, uint64_t expected_len, const char* param_name, bool allow_scalar_strip = false);
CorrectionView extract_correction(nb::handle corr_obj, const PathView& path_data, uint64_t degree);

bool infer_scalar_term(nb::handle sig_obj, uint64_t dimension, uint64_t degree, bool time_aug, bool lead_lag);
bool infer_branched_scalar_term(nb::handle bsig_obj, uint64_t dimension, uint64_t degree, bool planar);

void check_compatible(
    const ArrayView& lhs,
    const ArrayView& rhs,
    const SmallShape& lhs_batch,
    const SmallShape& rhs_batch,
    const char* names_desc,
    bool check_batch = true
);

ArrayView alloc_output(
    const ArrayView& tmpl,
    const SmallShape& full_shape,
    bool zero = false
);

ArrayView alloc_output_kind(
    ArrayKind kind,
    DType dtype,
    const nb::object& torch_device,
    const SmallShape& full_shape,
    bool zero = false
);

std::pair<int, uint64_t> parse_sig_method(nb::handle method_obj, nb::handle ps_split_obj, uint64_t degree);
int parse_coef_method(nb::handle method_obj);

std::string format_native_error(int err_code, DeviceKind device);
void throw_native_error(const char* fn_name, int err_code, DeviceKind device);
void warn_if_non_finite(const ArrayView& out_view, const char* message);

struct CudaStreamGuard {
    nb::object dev_ctx;
    void* prev_stream = nullptr;
    bool changed_stream = false;
    bool entered = false;

    explicit CudaStreamGuard(const nb::object& torch_device);
    ~CudaStreamGuard();

    CudaStreamGuard(const CudaStreamGuard&) = delete;
    CudaStreamGuard& operator=(const CudaStreamGuard&) = delete;
};

template <typename Fn>
int run_cuda_op(const nb::object& torch_device, Fn&& fn) {
    CudaStreamGuard guard(torch_device);
    nb::gil_scoped_release release;
    return fn();
}

template <typename Fn>
int run_cpu_op(Fn&& fn) {
    nb::gil_scoped_release release;
    return fn();
}

// Module registration hooks implemented in separate translation units
void bind_signature(nb::module_& m);
void bind_log_sig(nb::module_& m);
void bind_branched(nb::module_& m);
void bind_kernels(nb::module_& m);

} // namespace pysiglib_nb
