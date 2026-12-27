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
#include "cusig.h"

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
    static constexpr int INLINE_DIMS = 16;
    std::array<int64_t, INLINE_DIMS> inline_dims{};
    std::vector<int64_t> heap_dims;
    int ndim = 0;

    void push(int64_t d) {
        if (heap_dims.empty()) {
            if (ndim < INLINE_DIMS) {
                inline_dims[static_cast<size_t>(ndim++)] = d;
                return;
            }
            heap_dims.reserve(static_cast<size_t>(INLINE_DIMS) * 2);
            heap_dims.assign(inline_dims.begin(), inline_dims.end());
        }
        heap_dims.push_back(d);
        ++ndim;
    }

    const int64_t* data() const noexcept {
        return heap_dims.empty() ? inline_dims.data() : heap_dims.data();
    }

    int64_t operator[](int i) const noexcept { return data()[static_cast<size_t>(i)]; }
    int64_t back(int from_end = 1) const noexcept { return data()[static_cast<size_t>(ndim - from_end)]; }

    SmallShape leading(int drop_trailing) const {
        SmallShape out;
        int keep = ndim - drop_trailing;
        const int64_t* ptr = data();
        for (int i = 0; i < keep; ++i) {
            out.push(ptr[static_cast<size_t>(i)]);
        }
        return out;
    }

    uint64_t product() const noexcept {
        uint64_t p = 1;
        const int64_t* ptr = data();
        for (int i = 0; i < ndim; ++i) {
            p *= static_cast<uint64_t>(ptr[static_cast<size_t>(i)]);
        }
        return p;
    }

    bool operator==(const SmallShape& other) const noexcept {
        if (ndim != other.ndim) return false;
        const int64_t* a = data();
        const int64_t* b = other.data();
        for (int i = 0; i < ndim; ++i) {
            if (a[static_cast<size_t>(i)] != b[static_cast<size_t>(i)]) return false;
        }
        return true;
    }

    bool operator!=(const SmallShape& other) const noexcept { return !(*this == other); }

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
          shape(std::move(other.shape)),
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
            shape = std::move(other.shape);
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

    decltype(&::cusig_last_error_message) last_error_message = nullptr;
    decltype(&::cusig_shutdown) shutdown = nullptr;
    decltype(&::cusig_set_stream) set_stream = nullptr;
    decltype(&::cusig_get_stream) get_stream = nullptr;
    decltype(&::set_cache_dir_cuda) set_cache_dir = nullptr;
    decltype(&::clear_cache_cuda) clear_cache = nullptr;
    decltype(&::prepare_log_sig_cuda) prepare_log_sig = nullptr;
    decltype(&::prepare_branched_sig_cuda) prepare_branched_sig = nullptr;
    decltype(&::prepare_branched_log_sig_cuda) prepare_branched_log_sig = nullptr;
    decltype(&::prepare_branched_sig_coef_cuda) prepare_branched_sig_coef = nullptr;

    #define PYSIGLIB_DECL_CUDA_PAIR(FIELD, CNAME) \
        CudaFnPair<decltype(&::CNAME##_cuda_f), decltype(&::CNAME##_cuda_d)> FIELD;

    PYSIGLIB_DECL_CUDA_PAIR(transform_path, transform_path)
    PYSIGLIB_DECL_CUDA_PAIR(transform_path_backprop, transform_path_backprop)
    PYSIGLIB_DECL_CUDA_PAIR(signature, signature)
    PYSIGLIB_DECL_CUDA_PAIR(sig_backprop, sig_backprop)
    PYSIGLIB_DECL_CUDA_PAIR(sig_combine, sig_combine)
    PYSIGLIB_DECL_CUDA_PAIR(sig_combine_backprop, sig_combine_backprop)
    PYSIGLIB_DECL_CUDA_PAIR(linear_sig, linear_sig)
    PYSIGLIB_DECL_CUDA_PAIR(sig_join, sig_join)
    PYSIGLIB_DECL_CUDA_PAIR(sig_join_backprop, sig_join_backprop)
    PYSIGLIB_DECL_CUDA_PAIR(sig_coef, sig_coef)
    PYSIGLIB_DECL_CUDA_PAIR(sig_coef_backprop, sig_coef_backprop)

    PYSIGLIB_DECL_CUDA_PAIR(sig_to_log_sig, sig_to_log_sig)
    PYSIGLIB_DECL_CUDA_PAIR(sig_to_log_sig_backprop, sig_to_log_sig_backprop)
    PYSIGLIB_DECL_CUDA_PAIR(log_sig_combine, log_sig_combine)
    PYSIGLIB_DECL_CUDA_PAIR(log_sig_combine_backprop, log_sig_combine_backprop)
    PYSIGLIB_DECL_CUDA_PAIR(log_sig_from_path, log_sig_from_path)
    PYSIGLIB_DECL_CUDA_PAIR(log_sig_from_path_backprop, log_sig_from_path_backprop)
    PYSIGLIB_DECL_CUDA_PAIR(logsig_to_sig, logsig_to_sig)
    PYSIGLIB_DECL_CUDA_PAIR(logsig_to_sig_backprop, logsig_to_sig_backprop)
    PYSIGLIB_DECL_CUDA_PAIR(log_sig_join, log_sig_join)
    PYSIGLIB_DECL_CUDA_PAIR(log_sig_join_backprop, log_sig_join_backprop)

    PYSIGLIB_DECL_CUDA_PAIR(branched_sig, branched_sig)
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_backprop, branched_sig_backprop)
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_combine, branched_sig_combine)
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_combine_backprop, branched_sig_combine_backprop)
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_to_log_sig, branched_sig_to_log_sig)
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_to_log_sig_backprop, branched_sig_to_log_sig_backprop)
    PYSIGLIB_DECL_CUDA_PAIR(branched_log_sig_from_path, branched_log_sig_from_path)
    PYSIGLIB_DECL_CUDA_PAIR(branched_log_sig_from_path_backprop, branched_log_sig_from_path_backprop)
    PYSIGLIB_DECL_CUDA_PAIR(branched_log_sig_join, branched_log_sig_join)
    PYSIGLIB_DECL_CUDA_PAIR(branched_log_sig_join_backprop, branched_log_sig_join_backprop)
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_coef, branched_sig_coef)
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_coef_backprop, branched_sig_coef_backprop)

    PYSIGLIB_DECL_CUDA_PAIR(sig_kernel, sig_kernel)
    PYSIGLIB_DECL_CUDA_PAIR(sig_kernel_backprop, sig_kernel_backprop)
    PYSIGLIB_DECL_CUDA_PAIR(sig_kernel_paths, sig_kernel_paths)
    PYSIGLIB_DECL_CUDA_PAIR(sig_kernel_paths_backprop, sig_kernel_paths_backprop)
    PYSIGLIB_DECL_CUDA_PAIR(sig_kernel_poly, sig_kernel_poly)
    PYSIGLIB_DECL_CUDA_PAIR(sig_kernel_poly_backprop, sig_kernel_poly_backprop)
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_kernel, branched_sig_kernel)
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_kernel_backprop, branched_sig_kernel_backprop)
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_kernel_poly_scale, branched_sig_kernel_polynomial_scale)
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_kernel_poly_scale_linear, branched_sig_kernel_polynomial_scale_linear)
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_kernel_poly, branched_sig_kernel_polynomial)
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_kernel_poly_backprop, branched_sig_kernel_polynomial_backprop)
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_kernel_poly_corrected_scale, branched_sig_kernel_polynomial_corrected_scale)
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_kernel_poly_corrected, branched_sig_kernel_polynomial_corrected)
    PYSIGLIB_DECL_CUDA_PAIR(branched_sig_kernel_poly_corrected_backprop, branched_sig_kernel_polynomial_corrected_backprop)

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
