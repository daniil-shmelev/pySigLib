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

#include "xla/ffi/api/ffi.h"

#include <cstdint>
#include <sstream>
#include <string>
#include <utility>

#ifdef PYSIGLIB_JAX_WITH_CPU
#include "cpsig.h"
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
#include "cusig.h"
#include <cuda_runtime_api.h>
#endif

namespace pysiglib_ffi {

namespace ffi = xla::ffi;

inline ffi::Error InvalidArgument(const std::string& message) {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, message);
}

inline ffi::Error InternalError(const std::string& message) {
    return ffi::Error(ffi::ErrorCode::kInternal, message);
}

inline ffi::Error NativeCallError(
    const char* fn_name, int err_code, const char* native_detail
) {
    std::ostringstream oss;
    oss << fn_name << " failed with native error code " << err_code;
    if (native_detail != nullptr && native_detail[0] != '\0')
        oss << ": " << native_detail;
    return InternalError(oss.str());
}

#ifdef PYSIGLIB_JAX_WITH_CPU
inline ffi::Error NativeCallErrorCpu(const char* fn_name, int err_code) {
    return NativeCallError(fn_name, err_code, cpsig_last_error_message());
}
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
inline ffi::Error NativeCallErrorCuda(const char* fn_name, int err_code) {
    return NativeCallError(fn_name, err_code, cusig_last_error_message());
}

struct ScopedCusigStream {
    void* previous = nullptr;
    explicit ScopedCusigStream(void* stream) noexcept : previous(cusig_get_stream()) {
        cusig_set_stream(stream);
    }
    ~ScopedCusigStream() noexcept {
        cusig_set_stream(previous);
    }
    ScopedCusigStream(const ScopedCusigStream&) = delete;
    ScopedCusigStream& operator=(const ScopedCusigStream&) = delete;
};
#endif

inline std::string UnsupportedDtypeMessage(ffi::DataType dtype) {
    std::ostringstream oss;
    oss << "only float32 and float64 are supported, got " << dtype;
    return oss.str();
}

struct PathSpec {
    bool is_batch = false;
    std::uint64_t batch_size = 1;
    std::uint64_t length = 0;
    std::uint64_t dimension = 0;
};

struct SigSpec {
    bool is_batch = false;
    std::uint64_t batch_size = 1;
    std::uint64_t sig_len = 0;
};

struct GramSpec {
    bool is_batch = false;
    std::uint64_t batch_size = 1;
    std::uint64_t length1 = 0;
    std::uint64_t length2 = 0;
};

struct CorrectionSpec {
    std::uint64_t len = 0;
    std::uint64_t batch_stride = 0;
    std::uint64_t segment_stride = 0;
};

template <typename BufferT>
auto BufferDims(BufferT& buffer) {
    return buffer.dimensions();
}

template <typename T>
auto BufferDims(ffi::Result<T>& buffer) {
    return buffer->dimensions();
}

template <typename BufferT>
ffi::DataType BufferElementType(BufferT& buffer) {
    return buffer.element_type();
}

template <typename T>
ffi::DataType BufferElementType(ffi::Result<T>& buffer) {
    return buffer->element_type();
}

template <typename T, typename BufferT>
T* BufferData(BufferT& buffer) {
    return buffer.template typed_data<T>();
}

template <typename T, typename U>
T* BufferData(ffi::Result<U>& buffer) {
    return buffer->template typed_data<T>();
}

template <typename BufferT>
std::uint64_t BufferElementCount(BufferT& buf) {
    std::uint64_t count = 1;
    for (const auto dim : BufferDims(buf)) {
        count *= static_cast<std::uint64_t>(dim);
    }
    return count;
}

inline bool IsSupportedFloatType(ffi::DataType dtype) {
    return dtype == ffi::DataType::F32 || dtype == ffi::DataType::F64;
}

template <typename BufferT>
std::string ValidateFloatBuffer(const char* name, BufferT& buffer) {
    const auto dtype = BufferElementType(buffer);
    if (!IsSupportedFloatType(dtype)) {
        std::ostringstream oss;
        oss << name << " has unsupported dtype " << dtype;
        return oss.str();
    }
    return {};
}

template <typename LhsBuffer, typename RhsBuffer>
std::string ValidateSameFloatDtype(
    const char* lhs_name, LhsBuffer& lhs, const char* rhs_name, RhsBuffer& rhs
) {
    const auto lhs_dtype = BufferElementType(lhs);
    if (!IsSupportedFloatType(lhs_dtype)) {
        std::ostringstream oss;
        oss << lhs_name << " has unsupported dtype " << lhs_dtype;
        return oss.str();
    }

    const auto rhs_dtype = BufferElementType(rhs);
    if (!IsSupportedFloatType(rhs_dtype)) {
        std::ostringstream oss;
        oss << rhs_name << " has unsupported dtype " << rhs_dtype;
        return oss.str();
    }

    if (lhs_dtype != rhs_dtype) {
        std::ostringstream oss;
        oss << lhs_name << " has dtype " << lhs_dtype << " but "
            << rhs_name << " has dtype " << rhs_dtype;
        return oss.str();
    }

    return {};
}

template <typename BufferT>
std::string GetPathSpec(BufferT& path, PathSpec& spec) {
    const auto dims = BufferDims(path);
    if (dims.size() < 2) {
        std::ostringstream oss;
        oss << "path must have at least rank 2, got rank " << dims.size();
        return oss.str();
    }

    spec.length = static_cast<std::uint64_t>(dims[dims.size() - 2]);
    spec.dimension = static_cast<std::uint64_t>(dims[dims.size() - 1]);

    if (dims.size() == 2) {
        spec.is_batch = false;
        spec.batch_size = 1;
    } else {
        spec.is_batch = true;
        spec.batch_size = 1;
        for (size_t i = 0; i < dims.size() - 2; ++i) {
            spec.batch_size *= static_cast<std::uint64_t>(dims[i]);
        }
    }
    return {};
}

template <typename BufferT>
std::string GetSigSpec(BufferT& buf, SigSpec& spec) {
    const auto dims = BufferDims(buf);
    if (dims.size() < 1) {
        return "signature must have at least rank 1";
    }

    spec.sig_len = static_cast<std::uint64_t>(dims[dims.size() - 1]);

    if (dims.size() == 1) {
        spec.is_batch = false;
        spec.batch_size = 1;
    } else {
        spec.is_batch = true;
        spec.batch_size = 1;
        for (size_t i = 0; i < dims.size() - 1; ++i) {
            spec.batch_size *= static_cast<std::uint64_t>(dims[i]);
        }
    }
    return {};
}

template <typename BufferT>
std::string GetGramSpec(BufferT& buf, GramSpec& spec) {
    const auto dims = BufferDims(buf);
    if (dims.size() < 2) {
        return "gram must have at least rank 2";
    }

    spec.length1 = static_cast<std::uint64_t>(dims[dims.size() - 2]);
    spec.length2 = static_cast<std::uint64_t>(dims[dims.size() - 1]);

    if (dims.size() == 2) {
        spec.is_batch = false;
        spec.batch_size = 1;
    } else {
        spec.is_batch = true;
        spec.batch_size = 1;
        for (size_t i = 0; i < dims.size() - 2; ++i) {
            spec.batch_size *= static_cast<std::uint64_t>(dims[i]);
        }
    }
    return {};
}

// Correction is empty, constant, shared per-segment, or batch-specific per-segment.
template <typename PathBufferT, typename CorrectionBufferT>
std::string GetCorrectionSpec(
    PathBufferT& path,
    CorrectionBufferT& correction,
    CorrectionSpec& spec
) {
    const auto path_dims = BufferDims(path);
    const auto corr_dims = BufferDims(correction);

    for (const auto dim : corr_dims) {
        if (dim == 0) {
            spec = {};
            return {};
        }
    }

    const std::uint64_t path_segments =
        path_dims[path_dims.size() - 2] > 0
            ? static_cast<std::uint64_t>(path_dims[path_dims.size() - 2] - 1)
            : 0;

    if (corr_dims.size() == 1) {
        spec.len = static_cast<std::uint64_t>(corr_dims[0]);
        spec.batch_stride = 0;
        spec.segment_stride = 0;
        return {};
    }

    if (corr_dims.size() == 2 &&
        static_cast<std::uint64_t>(corr_dims[0]) == path_segments) {
        const auto correction_width = static_cast<std::uint64_t>(corr_dims[1]);
        spec.len = correction_width;
        spec.batch_stride = 0;
        spec.segment_stride = correction_width;
        return {};
    }

    if (corr_dims.size() != path_dims.size()) {
        std::ostringstream oss;
        oss << "correction must have shape (C,), (path.shape[-2] - 1, C), or "
               "path.shape[:-2] + (path.shape[-2] - 1, C), got rank "
            << corr_dims.size() << " for path rank " << path_dims.size();
        return oss.str();
    }

    if (static_cast<std::uint64_t>(corr_dims[corr_dims.size() - 2]) != path_segments) {
        std::ostringstream oss;
        oss << "correction segment dim " << corr_dims[corr_dims.size() - 2]
            << " does not match path segments " << path_segments;
        return oss.str();
    }

    for (size_t i = 0; i < path_dims.size() - 2; ++i) {
        if (corr_dims[i] != path_dims[i]) {
            std::ostringstream oss;
            oss << "correction batch dim " << i << " is " << corr_dims[i]
                << " but path batch dim is " << path_dims[i];
            return oss.str();
        }
    }

    const auto correction_width =
        static_cast<std::uint64_t>(corr_dims[corr_dims.size() - 1]);
    spec.len = correction_width;
    spec.batch_stride = path_segments * correction_width;
    spec.segment_stride = correction_width;
    return {};
}

template <typename BufferT>
std::string CheckSigOutputShape(BufferT& out, const PathSpec& spec, std::uint64_t sig_len, std::uint64_t rows = 1) {
    const auto dims = BufferDims(out);
    if (dims.size() < 1) return "unexpected signature output shape";

    if (static_cast<std::uint64_t>(dims[dims.size() - 1]) != sig_len) {
        return "unexpected signature output shape";
    }

    std::uint64_t leading = 1;
    for (size_t i = 0; i < dims.size() - 1; ++i) {
        leading *= static_cast<std::uint64_t>(dims[i]);
    }
    if (leading != spec.batch_size * rows) {
        return "unexpected signature output shape";
    }
    return {};
}

template <typename BufferT>
std::string CheckGradOutputShape(BufferT& out, const PathSpec& spec) {
    const auto dims = BufferDims(out);
    if (dims.size() < 2) return "unexpected signature backprop output shape";

    if (static_cast<std::uint64_t>(dims[dims.size() - 2]) != spec.length ||
        static_cast<std::uint64_t>(dims[dims.size() - 1]) != spec.dimension) {
        return "unexpected signature backprop output shape";
    }

    std::uint64_t leading = 1;
    for (size_t i = 0; i < dims.size() - 2; ++i) {
        leading *= static_cast<std::uint64_t>(dims[i]);
    }
    if (leading != spec.batch_size) {
        return "unexpected signature backprop output shape";
    }
    return {};
}

inline std::string ValidateArgs(std::int64_t degree, std::int64_t n_jobs, const PathSpec& spec) {
    if (degree < 0) {
        return "degree must be non-negative";
    }
    if (n_jobs == 0) {
        return "n_jobs cannot be 0";
    }
    if (spec.dimension == 0) {
        return "path dimension must be positive";
    }
    return {};
}

inline std::uint64_t AugmentedDimension(std::uint64_t dimension, bool time_aug, bool lead_lag) {
    return (lead_lag ? 2 * dimension : dimension) + (time_aug ? 1 : 0);
}

template <typename F>
ffi::Error DispatchFloatDtype(ffi::DataType dtype, F&& f) {
    switch (dtype) {
        case ffi::DataType::F32:
            return std::forward<F>(f).template operator()<float>();
        case ffi::DataType::F64:
            return std::forward<F>(f).template operator()<double>();
        default:
            return InvalidArgument(UnsupportedDtypeMessage(dtype));
    }
}

}  // namespace pysiglib_ffi
