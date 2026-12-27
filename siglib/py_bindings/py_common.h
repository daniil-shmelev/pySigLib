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

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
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

using Shape = std::vector<uint64_t>;

uint64_t shape_product(const Shape& shape);

struct ArrayView {
    nb::object owner;
    nb::object torch_device;
    nb::ndarray<nb::c_contig> storage;
    Shape shape;
    DType dtype = DType::F64;
    ArrayKind kind = ArrayKind::NumPy;
    DeviceKind device = DeviceKind::CPU;

    template <typename T>
    const T* cptr() const noexcept {
        return static_cast<const T*>(storage.data());
    }

    template <typename T>
    T* mptr() noexcept {
        return static_cast<T*>(storage.data());
    }
};

struct PathView {
    ArrayView arr;
    Shape batch_shape;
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
    Shape batch_shape;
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
// Dynamic CUDA API table (loaded via init_cuda(cusig_path))
// =========================================================================

template <typename FnF, typename FnD>
struct FnPair {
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
        FnPair<decltype(&::CNAME##_cuda_f), decltype(&::CNAME##_cuda_d)> FIELD;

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

ArrayView extract_input(nb::handle obj, const char* param_name);
ArrayView extract_output(nb::handle obj, const char* param_name, const ArrayView& tmpl, const Shape& shape);
PathView extract_path(nb::handle obj, bool time_aug, bool lead_lag, double end_time, const char* param_name);
SigView extract_sig(nb::handle obj, uint64_t expected_len, const char* param_name, bool allow_scalar_strip = false);
CorrectionView extract_correction(nb::handle corr_obj, const PathView& path_data, uint64_t degree);

bool infer_scalar_term(nb::handle sig_obj, uint64_t dimension, uint64_t degree, bool time_aug, bool lead_lag);
bool infer_branched_scalar_term(nb::handle bsig_obj, uint64_t dimension, uint64_t degree, bool planar);

void check_compatible(
    const ArrayView& lhs,
    const ArrayView& rhs,
    const Shape& lhs_batch,
    const Shape& rhs_batch,
    const char* names_desc,
    bool check_batch = true
);

ArrayView alloc_output(const ArrayView& tmpl, const Shape& shape, ArrayKind kind);

inline ArrayView alloc_output(const ArrayView& tmpl, const Shape& shape) {
    return alloc_output(tmpl, shape, tmpl.kind);
}

std::pair<int, uint64_t> parse_sig_method(nb::handle method_obj, nb::handle ps_split_obj, uint64_t degree);
int parse_coef_method(nb::handle method_obj);

std::string format_native_error(int err_code, DeviceKind device);
void throw_native_error(const char* fn_name, int err_code, DeviceKind device);
void warn_if_non_finite(const ArrayView& out_view, const char* message);

struct CudaStreamGuard {
    nb::object dev_ctx;
    void* prev_stream = nullptr;
    bool changed_stream = false;

    explicit CudaStreamGuard(const nb::object& torch_device);
    ~CudaStreamGuard();

    CudaStreamGuard(const CudaStreamGuard&) = delete;
    CudaStreamGuard& operator=(const CudaStreamGuard&) = delete;
};

template <typename Fn, typename... Args>
int run_native(Fn fn, Args... args) {
    nb::gil_scoped_release release;
    return fn(args...);
}

template <typename Fn, typename... Args>
int run_cuda_op(const nb::object& torch_device, Fn fn, Args... args) {
    CudaStreamGuard guard(torch_device);
    return run_native(fn, args...);
}

template <typename T, typename Cpu, typename Cuda, typename... Args>
int run_batched(const ArrayView& input, int n_jobs, Cpu cpu, Cuda cuda, Args... args) {
    if (input.device == DeviceKind::CPU) {
        return run_native(cpu.template get<T>(), args..., n_jobs);
    }
    return run_cuda_op(input.torch_device, cuda.template get<T>(), args...);
}

// Module registration hooks implemented in separate translation units
void bind_signature(nb::module_& m);
void bind_log_sig(nb::module_& m);
void bind_branched(nb::module_& m);
void bind_kernels(nb::module_& m);

} // namespace pysiglib_nb
