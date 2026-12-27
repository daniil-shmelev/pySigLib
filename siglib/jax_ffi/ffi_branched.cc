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

#include "ffi_common.h"

namespace {

using namespace pysiglib_ffi;

#ifdef PYSIGLIB_JAX_WITH_CPU
template <typename T>
struct BranchedCpuFns;

template <>
struct BranchedCpuFns<float> {
    static constexpr auto bsig = branched_sig_f;
    static constexpr auto bsig_backprop = branched_sig_backprop_f;
    static constexpr auto bsig_coef = branched_sig_coef_f;
    static constexpr auto bsig_coef_backprop = branched_sig_coef_backprop_f;
    static constexpr auto blogsig_join = branched_log_sig_join_f;
    static constexpr auto blogsig_join_backprop = branched_log_sig_join_backprop_f;
    static constexpr auto bsig_combine = branched_sig_combine_f;
    static constexpr auto bsig_combine_backprop = branched_sig_combine_backprop_f;
    static constexpr auto bsig_to_log_sig = branched_sig_to_log_sig_f;
    static constexpr auto bsig_to_log_sig_backprop = branched_sig_to_log_sig_backprop_f;
    static constexpr auto branched_log_sig_from_path = branched_log_sig_from_path_f;
    static constexpr auto branched_log_sig_from_path_backprop = branched_log_sig_from_path_backprop_f;
};

template <>
struct BranchedCpuFns<double> {
    static constexpr auto bsig = branched_sig_d;
    static constexpr auto bsig_backprop = branched_sig_backprop_d;
    static constexpr auto bsig_coef = branched_sig_coef_d;
    static constexpr auto bsig_coef_backprop = branched_sig_coef_backprop_d;
    static constexpr auto blogsig_join = branched_log_sig_join_d;
    static constexpr auto blogsig_join_backprop = branched_log_sig_join_backprop_d;
    static constexpr auto bsig_combine = branched_sig_combine_d;
    static constexpr auto bsig_combine_backprop = branched_sig_combine_backprop_d;
    static constexpr auto bsig_to_log_sig = branched_sig_to_log_sig_d;
    static constexpr auto bsig_to_log_sig_backprop = branched_sig_to_log_sig_backprop_d;
    static constexpr auto branched_log_sig_from_path = branched_log_sig_from_path_d;
    static constexpr auto branched_log_sig_from_path_backprop = branched_log_sig_from_path_backprop_d;
};
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
template <typename T>
struct BranchedCudaFns;

template <>
struct BranchedCudaFns<float> {
    static constexpr auto bsig = branched_sig_cuda_f;
    static constexpr auto bsig_backprop = branched_sig_backprop_cuda_f;
    static constexpr auto bsig_coef = branched_sig_coef_cuda_f;
    static constexpr auto bsig_coef_backprop = branched_sig_coef_backprop_cuda_f;
    static constexpr auto blogsig_join = branched_log_sig_join_cuda_f;
    static constexpr auto blogsig_join_backprop = branched_log_sig_join_backprop_cuda_f;
    static constexpr auto bsig_combine = branched_sig_combine_cuda_f;
    static constexpr auto bsig_combine_backprop = branched_sig_combine_backprop_cuda_f;
    static constexpr auto bsig_to_log_sig = branched_sig_to_log_sig_cuda_f;
    static constexpr auto bsig_to_log_sig_backprop = branched_sig_to_log_sig_backprop_cuda_f;
    static constexpr auto branched_log_sig_from_path = branched_log_sig_from_path_cuda_f;
    static constexpr auto branched_log_sig_from_path_backprop = branched_log_sig_from_path_backprop_cuda_f;
};

template <>
struct BranchedCudaFns<double> {
    static constexpr auto bsig = branched_sig_cuda_d;
    static constexpr auto bsig_backprop = branched_sig_backprop_cuda_d;
    static constexpr auto bsig_coef = branched_sig_coef_cuda_d;
    static constexpr auto bsig_coef_backprop = branched_sig_coef_backprop_cuda_d;
    static constexpr auto blogsig_join = branched_log_sig_join_cuda_d;
    static constexpr auto blogsig_join_backprop = branched_log_sig_join_backprop_cuda_d;
    static constexpr auto bsig_combine = branched_sig_combine_cuda_d;
    static constexpr auto bsig_combine_backprop = branched_sig_combine_backprop_cuda_d;
    static constexpr auto bsig_to_log_sig = branched_sig_to_log_sig_cuda_d;
    static constexpr auto bsig_to_log_sig_backprop = branched_sig_to_log_sig_backprop_cuda_d;
    static constexpr auto branched_log_sig_from_path = branched_log_sig_from_path_cuda_d;
    static constexpr auto branched_log_sig_from_path_backprop = branched_log_sig_from_path_backprop_cuda_d;
};
#endif

// ---------------------------------------------------------------------------
// branched_sig
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error BranchedSigImpl(
    [[maybe_unused]] void* stream,
    std::int64_t max_nodes,
    bool time_aug,
    bool lead_lag,
    double end_time,
    [[maybe_unused]] std::int64_t n_jobs,
    bool planar,
    bool keep_rows,
    ffi::AnyBuffer& path,
    ffi::AnyBuffer& correction,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("path", path, "correction", correction); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "out", out); !msg.empty())
        return InvalidArgument(msg);

    PathSpec spec;
    if (auto msg = GetPathSpec(path, spec); !msg.empty()) return InvalidArgument(msg);
    CorrectionSpec corr_spec;
    if (auto msg = GetCorrectionSpec(path, correction, corr_spec); !msg.empty())
        return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(path), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = BranchedCudaFns<T>::bsig(
                BufferData<T>(path), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                spec.dimension, spec.length,
                static_cast<std::uint64_t>(max_nodes),
                time_aug, lead_lag, static_cast<T>(end_time), planar, true,
                BufferData<T>(correction), corr_spec.len,
                corr_spec.batch_stride, corr_spec.segment_stride, keep_rows
            );
            return err_code ? NativeCallErrorCuda("branched_sig_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = BranchedCpuFns<T>::bsig(
                BufferData<T>(path), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                spec.dimension, spec.length,
                static_cast<std::uint64_t>(max_nodes), static_cast<int>(n_jobs),
                time_aug, lead_lag, static_cast<T>(end_time), planar, true,
                BufferData<T>(correction), corr_spec.len,
                corr_spec.batch_stride, corr_spec.segment_stride, keep_rows
            );
            return err_code ? NativeCallErrorCpu("branched_sig", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error BranchedSigBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t max_nodes,
    bool time_aug,
    bool lead_lag,
    double end_time,
    [[maybe_unused]] std::int64_t n_jobs,
    bool planar,
    bool keep_rows,
    ffi::AnyBuffer& path,
    ffi::AnyBuffer& bsig,
    ffi::AnyBuffer& cotangent,
    ffi::AnyBuffer& correction,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("path", path, "bsig", bsig); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "cotangent", cotangent); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "correction", correction); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "out", out); !msg.empty())
        return InvalidArgument(msg);

    PathSpec spec;
    if (auto msg = GetPathSpec(path, spec); !msg.empty()) return InvalidArgument(msg);
    CorrectionSpec corr_spec;
    if (auto msg = GetCorrectionSpec(path, correction, corr_spec); !msg.empty())
        return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(path), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = BranchedCudaFns<T>::bsig_backprop(
                BufferData<T>(path), BufferData<T>(out),
                BufferData<T>(cotangent), BufferData<T>(bsig),
                spec.is_batch ? spec.batch_size : 1,
                spec.dimension, spec.length,
                static_cast<std::uint64_t>(max_nodes),
                time_aug, lead_lag, static_cast<T>(end_time), planar, true,
                BufferData<T>(correction), corr_spec.len,
                corr_spec.batch_stride, corr_spec.segment_stride, keep_rows
            );
            return err_code ? NativeCallErrorCuda("branched_sig_backprop_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = BranchedCpuFns<T>::bsig_backprop(
                BufferData<T>(path), BufferData<T>(out),
                BufferData<T>(cotangent), BufferData<T>(bsig),
                spec.is_batch ? spec.batch_size : 1,
                spec.dimension, spec.length,
                static_cast<std::uint64_t>(max_nodes), static_cast<int>(n_jobs),
                time_aug, lead_lag, static_cast<T>(end_time), planar, true,
                BufferData<T>(correction), corr_spec.len,
                corr_spec.batch_stride, corr_spec.segment_stride, keep_rows
            );
            return err_code ? NativeCallErrorCpu("branched_sig_backprop", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

// ---------------------------------------------------------------------------
// branched_sig_coef
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error BranchedSigCoefImpl(
    [[maybe_unused]] void* stream,
    std::int64_t max_nodes,
    bool time_aug,
    bool lead_lag,
    double end_time,
    [[maybe_unused]] std::int64_t n_jobs,
    bool planar,
    ffi::Span<const std::uint64_t> tree_data,
    ffi::AnyBuffer& path,
    ffi::AnyBuffer& correction,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (max_nodes < 0) return InvalidArgument("max_nodes must be non-negative");
    if (tree_data.size() == 0) return InvalidArgument("tree_data must be non-empty");
    if (auto msg = ValidateSameFloatDtype("path", path, "correction", correction); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "out", out); !msg.empty())
        return InvalidArgument(msg);

    PathSpec spec;
    if (auto msg = GetPathSpec(path, spec); !msg.empty()) return InvalidArgument(msg);
    CorrectionSpec corr_spec;
    if (auto msg = GetCorrectionSpec(path, correction, corr_spec); !msg.empty())
        return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(path), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = BranchedCudaFns<T>::bsig_coef(
                BufferData<T>(path), BufferData<T>(out), tree_data.begin(),
                static_cast<std::uint64_t>(tree_data.size()),
                spec.is_batch ? spec.batch_size : 1,
                spec.dimension, spec.length, static_cast<std::uint64_t>(max_nodes),
                time_aug, lead_lag, static_cast<T>(end_time), planar,
                BufferData<T>(correction), corr_spec.len,
                corr_spec.batch_stride, corr_spec.segment_stride
            );
            return err_code ? NativeCallErrorCuda("branched_sig_coef_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = BranchedCpuFns<T>::bsig_coef(
                BufferData<T>(path), BufferData<T>(out), tree_data.begin(),
                static_cast<std::uint64_t>(tree_data.size()),
                spec.is_batch ? spec.batch_size : 1,
                spec.dimension, spec.length, static_cast<std::uint64_t>(max_nodes),
                static_cast<int>(n_jobs), time_aug, lead_lag, static_cast<T>(end_time),
                planar, BufferData<T>(correction), corr_spec.len,
                corr_spec.batch_stride, corr_spec.segment_stride
            );
            return err_code ? NativeCallErrorCpu("branched_sig_coef", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error BranchedSigCoefBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t max_nodes,
    bool time_aug,
    bool lead_lag,
    double end_time,
    [[maybe_unused]] std::int64_t n_jobs,
    bool planar,
    ffi::Span<const std::uint64_t> tree_data,
    ffi::AnyBuffer& path,
    ffi::AnyBuffer& coefs,
    ffi::AnyBuffer& cotangent,
    ffi::AnyBuffer& correction,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (max_nodes < 0) return InvalidArgument("max_nodes must be non-negative");
    if (tree_data.size() == 0) return InvalidArgument("tree_data must be non-empty");
    if (auto msg = ValidateSameFloatDtype("path", path, "coefs", coefs); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "cotangent", cotangent); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "correction", correction); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "out", out); !msg.empty())
        return InvalidArgument(msg);

    PathSpec spec;
    if (auto msg = GetPathSpec(path, spec); !msg.empty()) return InvalidArgument(msg);
    CorrectionSpec corr_spec;
    if (auto msg = GetCorrectionSpec(path, correction, corr_spec); !msg.empty())
        return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(path), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = BranchedCudaFns<T>::bsig_coef_backprop(
                BufferData<T>(path), BufferData<T>(out), BufferData<T>(coefs),
                BufferData<T>(cotangent), tree_data.begin(),
                static_cast<std::uint64_t>(tree_data.size()),
                spec.is_batch ? spec.batch_size : 1,
                spec.dimension, spec.length, static_cast<std::uint64_t>(max_nodes),
                time_aug, lead_lag, static_cast<T>(end_time), planar,
                BufferData<T>(correction), corr_spec.len,
                corr_spec.batch_stride, corr_spec.segment_stride
            );
            return err_code ? NativeCallErrorCuda("branched_sig_coef_backprop_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = BranchedCpuFns<T>::bsig_coef_backprop(
                BufferData<T>(path), BufferData<T>(out), BufferData<T>(coefs),
                BufferData<T>(cotangent), tree_data.begin(),
                static_cast<std::uint64_t>(tree_data.size()),
                spec.is_batch ? spec.batch_size : 1,
                spec.dimension, spec.length, static_cast<std::uint64_t>(max_nodes),
                static_cast<int>(n_jobs), time_aug, lead_lag, static_cast<T>(end_time),
                planar, BufferData<T>(correction), corr_spec.len,
                corr_spec.batch_stride, corr_spec.segment_stride
            );
            return err_code ? NativeCallErrorCpu("branched_sig_coef_backprop", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

// ---------------------------------------------------------------------------
// branched_log_sig_join
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error BranchedLogSigJoinImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t max_nodes,
    [[maybe_unused]] std::int64_t n_jobs,
    bool prepend,
    ffi::AnyBuffer& logsig,
    ffi::AnyBuffer& displacement,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("logsig", logsig, "displacement", displacement); !msg.empty())
        return InvalidArgument(msg);
    SigSpec spec;
    if (auto msg = GetSigSpec(logsig, spec); !msg.empty()) return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(logsig), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = BranchedCudaFns<T>::blogsig_join(
                BufferData<T>(logsig), BufferData<T>(displacement), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(max_nodes), prepend
            );
            return err_code ? NativeCallErrorCuda("branched_log_sig_join_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = BranchedCpuFns<T>::blogsig_join(
                BufferData<T>(logsig), BufferData<T>(displacement), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(max_nodes), prepend, static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("branched_log_sig_join", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error BranchedLogSigJoinBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t max_nodes,
    [[maybe_unused]] std::int64_t n_jobs,
    bool prepend,
    ffi::AnyBuffer& cotangent,
    ffi::AnyBuffer& logsig,
    ffi::AnyBuffer& displacement,
    ffi::Result<ffi::AnyBuffer>& grad1,
    ffi::Result<ffi::AnyBuffer>& grad2
) {
    if (auto msg = ValidateSameFloatDtype("logsig", logsig, "displacement", displacement); !msg.empty())
        return InvalidArgument(msg);
    SigSpec spec;
    if (auto msg = GetSigSpec(logsig, spec); !msg.empty()) return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(logsig), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = BranchedCudaFns<T>::blogsig_join_backprop(
                BufferData<T>(cotangent), BufferData<T>(grad1), BufferData<T>(grad2),
                BufferData<T>(logsig), BufferData<T>(displacement),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(max_nodes), prepend
            );
            return err_code ? NativeCallErrorCuda("branched_log_sig_join_backprop_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = BranchedCpuFns<T>::blogsig_join_backprop(
                BufferData<T>(cotangent), BufferData<T>(grad1), BufferData<T>(grad2),
                BufferData<T>(logsig), BufferData<T>(displacement),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(max_nodes), prepend, static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("branched_log_sig_join_backprop", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

// ---------------------------------------------------------------------------
// branched_sig_combine
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error BranchedSigCombineImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t max_nodes,
    [[maybe_unused]] std::int64_t n_jobs,
    bool planar,
    ffi::AnyBuffer& bsig1,
    ffi::AnyBuffer& bsig2,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("bsig1", bsig1, "bsig2", bsig2); !msg.empty())
        return InvalidArgument(msg);
    SigSpec spec;
    if (auto msg = GetSigSpec(bsig1, spec); !msg.empty()) return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(bsig1), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = BranchedCudaFns<T>::bsig_combine(
                BufferData<T>(bsig1), BufferData<T>(bsig2), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(max_nodes), planar, true
            );
            return err_code ? NativeCallErrorCuda("branched_sig_combine_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = BranchedCpuFns<T>::bsig_combine(
                BufferData<T>(bsig1), BufferData<T>(bsig2), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(max_nodes),
                static_cast<int>(n_jobs), planar, true
            );
            return err_code ? NativeCallErrorCpu("branched_sig_combine", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error BranchedSigCombineBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t max_nodes,
    [[maybe_unused]] std::int64_t n_jobs,
    bool planar,
    ffi::AnyBuffer& cotangent,
    ffi::AnyBuffer& bsig1,
    ffi::AnyBuffer& bsig2,
    ffi::Result<ffi::AnyBuffer>& grad1,
    ffi::Result<ffi::AnyBuffer>& grad2
) {
    if (auto msg = ValidateSameFloatDtype("bsig1", bsig1, "bsig2", bsig2); !msg.empty())
        return InvalidArgument(msg);
    SigSpec spec;
    if (auto msg = GetSigSpec(bsig1, spec); !msg.empty()) return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(bsig1), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = BranchedCudaFns<T>::bsig_combine_backprop(
                BufferData<T>(bsig1), BufferData<T>(bsig2), BufferData<T>(cotangent),
                BufferData<T>(grad1), BufferData<T>(grad2),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(max_nodes), planar, true
            );
            return err_code ? NativeCallErrorCuda("branched_sig_combine_backprop_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = BranchedCpuFns<T>::bsig_combine_backprop(
                BufferData<T>(bsig1), BufferData<T>(bsig2), BufferData<T>(cotangent),
                BufferData<T>(grad1), BufferData<T>(grad2),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(max_nodes),
                static_cast<int>(n_jobs), planar, true
            );
            return err_code ? NativeCallErrorCpu("branched_sig_combine_backprop", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

// ---------------------------------------------------------------------------
// branched_sig_to_log_sig
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error BranchedSigToLogSigImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t max_nodes,
    std::int64_t method,
    [[maybe_unused]] std::int64_t n_jobs,
    bool planar,
    ffi::AnyBuffer& bsig,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateFloatBuffer("bsig", bsig); !msg.empty())
        return InvalidArgument(msg);
    SigSpec spec;
    if (auto msg = GetSigSpec(bsig, spec); !msg.empty()) return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(bsig), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = BranchedCudaFns<T>::bsig_to_log_sig(
                BufferData<T>(bsig), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(max_nodes),
                static_cast<int>(method), planar, true
            );
            return err_code ? NativeCallErrorCuda("branched_sig_to_log_sig_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = BranchedCpuFns<T>::bsig_to_log_sig(
                BufferData<T>(bsig), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(max_nodes),
                static_cast<int>(method), static_cast<int>(n_jobs), planar, true
            );
            return err_code ? NativeCallErrorCpu("branched_sig_to_log_sig", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error BranchedSigToLogSigBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t max_nodes,
    std::int64_t method,
    [[maybe_unused]] std::int64_t n_jobs,
    bool planar,
    ffi::AnyBuffer& bsig,
    ffi::AnyBuffer& cotangent,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("bsig", bsig, "cotangent", cotangent); !msg.empty())
        return InvalidArgument(msg);
    SigSpec spec;
    if (auto msg = GetSigSpec(bsig, spec); !msg.empty()) return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(bsig), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = BranchedCudaFns<T>::bsig_to_log_sig_backprop(
                BufferData<T>(bsig), BufferData<T>(cotangent), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(max_nodes),
                static_cast<int>(method), planar, true
            );
            return err_code ? NativeCallErrorCuda("branched_sig_to_log_sig_backprop_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = BranchedCpuFns<T>::bsig_to_log_sig_backprop(
                BufferData<T>(bsig), BufferData<T>(cotangent), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(max_nodes),
                static_cast<int>(method), static_cast<int>(n_jobs), planar, true
            );
            return err_code ? NativeCallErrorCpu("branched_sig_to_log_sig_backprop", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

// ---------------------------------------------------------------------------
// branched_log_sig_from_path (method=3)
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error BranchedLogSigFromPathImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t max_nodes,
    [[maybe_unused]] std::int64_t n_jobs,
    bool keep_rows,
    ffi::AnyBuffer& path,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateFloatBuffer("path", path); !msg.empty())
        return InvalidArgument(msg);
    PathSpec spec;
    if (auto msg = GetPathSpec(path, spec); !msg.empty()) return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(path), [&]<typename T>() -> ffi::Error {
        const std::uint64_t batch = spec.is_batch ? spec.batch_size : 1;
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = BranchedCudaFns<T>::branched_log_sig_from_path(
                BufferData<T>(path), BufferData<T>(out), batch, spec.length,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(max_nodes), keep_rows
            );
            return err_code ? NativeCallErrorCuda("branched_log_sig_from_path_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = BranchedCpuFns<T>::branched_log_sig_from_path(
                BufferData<T>(path), BufferData<T>(out), batch, spec.length,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(max_nodes), static_cast<int>(n_jobs), keep_rows
            );
            return err_code ? NativeCallErrorCpu("branched_log_sig_from_path", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error BranchedLogSigFromPathBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t max_nodes,
    [[maybe_unused]] std::int64_t n_jobs,
    bool keep_rows,
    ffi::AnyBuffer& cotangent,
    ffi::AnyBuffer& path,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("cotangent", cotangent, "path", path); !msg.empty())
        return InvalidArgument(msg);
    PathSpec spec;
    if (auto msg = GetPathSpec(path, spec); !msg.empty()) return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(path), [&]<typename T>() -> ffi::Error {
        const std::uint64_t batch = spec.is_batch ? spec.batch_size : 1;
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = BranchedCudaFns<T>::branched_log_sig_from_path_backprop(
                BufferData<T>(cotangent), BufferData<T>(out), BufferData<T>(path),
                batch, spec.length,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(max_nodes), keep_rows
            );
            return err_code ? NativeCallErrorCuda("branched_log_sig_from_path_backprop_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = BranchedCpuFns<T>::branched_log_sig_from_path_backprop(
                BufferData<T>(cotangent), BufferData<T>(out), BufferData<T>(path),
                batch, spec.length,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(max_nodes), static_cast<int>(n_jobs), keep_rows
            );
            return err_code ? NativeCallErrorCpu("branched_log_sig_from_path_backprop", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

#ifdef PYSIGLIB_JAX_WITH_CPU
ffi::Error BranchedSigCpu(
    std::int64_t max_nodes, bool time_aug, bool lead_lag, double end_time,
    std::int64_t n_jobs, bool planar, bool keep_rows,
    ffi::AnyBuffer path, ffi::AnyBuffer correction, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigImpl<false>(
        nullptr, max_nodes, time_aug, lead_lag, end_time, n_jobs, planar, keep_rows,
        path, correction, out
    );
}

ffi::Error BranchedSigBackpropCpu(
    std::int64_t max_nodes, bool time_aug, bool lead_lag, double end_time,
    std::int64_t n_jobs, bool planar, bool keep_rows,
    ffi::AnyBuffer path, ffi::AnyBuffer bsig, ffi::AnyBuffer cotangent,
    ffi::AnyBuffer correction, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigBackpropImpl<false>(
        nullptr, max_nodes, time_aug, lead_lag, end_time, n_jobs, planar, keep_rows,
        path, bsig, cotangent, correction, out
    );
}

ffi::Error BranchedSigCoefCpu(
    std::int64_t max_nodes, bool time_aug, bool lead_lag, double end_time,
    std::int64_t n_jobs, bool planar, ffi::Span<const std::uint64_t> tree_data,
    ffi::AnyBuffer path, ffi::AnyBuffer correction, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigCoefImpl<false>(
        nullptr, max_nodes, time_aug, lead_lag, end_time, n_jobs, planar, tree_data,
        path, correction, out
    );
}

ffi::Error BranchedSigCoefBackpropCpu(
    std::int64_t max_nodes, bool time_aug, bool lead_lag, double end_time,
    std::int64_t n_jobs, bool planar, ffi::Span<const std::uint64_t> tree_data,
    ffi::AnyBuffer path, ffi::AnyBuffer coefs, ffi::AnyBuffer cotangent,
    ffi::AnyBuffer correction, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigCoefBackpropImpl<false>(
        nullptr, max_nodes, time_aug, lead_lag, end_time, n_jobs, planar, tree_data,
        path, coefs, cotangent, correction, out
    );
}

ffi::Error BranchedLogSigJoinCpu(
    std::int64_t dimension, std::int64_t max_nodes, std::int64_t n_jobs, bool prepend,
    ffi::AnyBuffer logsig, ffi::AnyBuffer displacement, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedLogSigJoinImpl<false>(
        nullptr, dimension, max_nodes, n_jobs, prepend, logsig, displacement, out
    );
}

ffi::Error BranchedLogSigJoinBackpropCpu(
    std::int64_t dimension, std::int64_t max_nodes, std::int64_t n_jobs, bool prepend,
    ffi::AnyBuffer cotangent, ffi::AnyBuffer logsig, ffi::AnyBuffer displacement,
    ffi::Result<ffi::AnyBuffer> grad1, ffi::Result<ffi::AnyBuffer> grad2
) {
    return BranchedLogSigJoinBackpropImpl<false>(
        nullptr, dimension, max_nodes, n_jobs, prepend, cotangent, logsig, displacement,
        grad1, grad2
    );
}

ffi::Error BranchedSigCombineCpu(
    std::int64_t dimension, std::int64_t max_nodes, std::int64_t n_jobs, bool planar,
    ffi::AnyBuffer bsig1, ffi::AnyBuffer bsig2, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigCombineImpl<false>(
        nullptr, dimension, max_nodes, n_jobs, planar, bsig1, bsig2, out
    );
}

ffi::Error BranchedSigCombineBackpropCpu(
    std::int64_t dimension, std::int64_t max_nodes, std::int64_t n_jobs, bool planar,
    ffi::AnyBuffer cotangent, ffi::AnyBuffer bsig1, ffi::AnyBuffer bsig2,
    ffi::Result<ffi::AnyBuffer> grad1, ffi::Result<ffi::AnyBuffer> grad2
) {
    return BranchedSigCombineBackpropImpl<false>(
        nullptr, dimension, max_nodes, n_jobs, planar, cotangent, bsig1, bsig2, grad1, grad2
    );
}

ffi::Error BranchedSigToLogSigCpu(
    std::int64_t dimension, std::int64_t max_nodes, std::int64_t method,
    std::int64_t n_jobs, bool planar,
    ffi::AnyBuffer bsig, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigToLogSigImpl<false>(
        nullptr, dimension, max_nodes, method, n_jobs, planar, bsig, out
    );
}

ffi::Error BranchedSigToLogSigBackpropCpu(
    std::int64_t dimension, std::int64_t max_nodes, std::int64_t method,
    std::int64_t n_jobs, bool planar,
    ffi::AnyBuffer bsig, ffi::AnyBuffer cotangent, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigToLogSigBackpropImpl<false>(
        nullptr, dimension, max_nodes, method, n_jobs, planar, bsig, cotangent, out
    );
}

ffi::Error BranchedLogSigFromPathCpu(
    std::int64_t dimension, std::int64_t max_nodes, std::int64_t n_jobs, bool keep_rows,
    ffi::AnyBuffer path, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedLogSigFromPathImpl<false>(nullptr, dimension, max_nodes, n_jobs, keep_rows, path, out);
}

ffi::Error BranchedLogSigFromPathBackpropCpu(
    std::int64_t dimension, std::int64_t max_nodes, std::int64_t n_jobs, bool keep_rows,
    ffi::AnyBuffer cotangent, ffi::AnyBuffer path, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedLogSigFromPathBackpropImpl<false>(
        nullptr, dimension, max_nodes, n_jobs, keep_rows, cotangent, path, out
    );
}
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
ffi::Error BranchedSigCuda(
    cudaStream_t stream,
    std::int64_t max_nodes, bool time_aug, bool lead_lag, double end_time,
    std::int64_t n_jobs, bool planar, bool keep_rows,
    ffi::AnyBuffer path, ffi::AnyBuffer correction, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigImpl<true>(
        stream, max_nodes, time_aug, lead_lag, end_time, n_jobs, planar, keep_rows,
        path, correction, out
    );
}

ffi::Error BranchedSigBackpropCuda(
    cudaStream_t stream,
    std::int64_t max_nodes, bool time_aug, bool lead_lag, double end_time,
    std::int64_t n_jobs, bool planar, bool keep_rows,
    ffi::AnyBuffer path, ffi::AnyBuffer bsig, ffi::AnyBuffer cotangent,
    ffi::AnyBuffer correction, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigBackpropImpl<true>(
        stream, max_nodes, time_aug, lead_lag, end_time, n_jobs, planar, keep_rows,
        path, bsig, cotangent, correction, out
    );
}

ffi::Error BranchedSigCoefCuda(
    cudaStream_t stream,
    std::int64_t max_nodes, bool time_aug, bool lead_lag, double end_time,
    std::int64_t n_jobs, bool planar, ffi::Span<const std::uint64_t> tree_data,
    ffi::AnyBuffer path, ffi::AnyBuffer correction, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigCoefImpl<true>(
        stream, max_nodes, time_aug, lead_lag, end_time, n_jobs, planar, tree_data,
        path, correction, out
    );
}

ffi::Error BranchedSigCoefBackpropCuda(
    cudaStream_t stream,
    std::int64_t max_nodes, bool time_aug, bool lead_lag, double end_time,
    std::int64_t n_jobs, bool planar, ffi::Span<const std::uint64_t> tree_data,
    ffi::AnyBuffer path, ffi::AnyBuffer coefs, ffi::AnyBuffer cotangent,
    ffi::AnyBuffer correction, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigCoefBackpropImpl<true>(
        stream, max_nodes, time_aug, lead_lag, end_time, n_jobs, planar, tree_data,
        path, coefs, cotangent, correction, out
    );
}

ffi::Error BranchedLogSigJoinCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t max_nodes, std::int64_t n_jobs, bool prepend,
    ffi::AnyBuffer logsig, ffi::AnyBuffer displacement, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedLogSigJoinImpl<true>(
        stream, dimension, max_nodes, n_jobs, prepend, logsig, displacement, out
    );
}

ffi::Error BranchedLogSigJoinBackpropCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t max_nodes, std::int64_t n_jobs, bool prepend,
    ffi::AnyBuffer cotangent, ffi::AnyBuffer logsig, ffi::AnyBuffer displacement,
    ffi::Result<ffi::AnyBuffer> grad1, ffi::Result<ffi::AnyBuffer> grad2
) {
    return BranchedLogSigJoinBackpropImpl<true>(
        stream, dimension, max_nodes, n_jobs, prepend, cotangent, logsig, displacement,
        grad1, grad2
    );
}

ffi::Error BranchedSigCombineCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t max_nodes, std::int64_t n_jobs, bool planar,
    ffi::AnyBuffer bsig1, ffi::AnyBuffer bsig2, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigCombineImpl<true>(
        stream, dimension, max_nodes, n_jobs, planar, bsig1, bsig2, out
    );
}

ffi::Error BranchedSigCombineBackpropCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t max_nodes, std::int64_t n_jobs, bool planar,
    ffi::AnyBuffer cotangent, ffi::AnyBuffer bsig1, ffi::AnyBuffer bsig2,
    ffi::Result<ffi::AnyBuffer> grad1, ffi::Result<ffi::AnyBuffer> grad2
) {
    return BranchedSigCombineBackpropImpl<true>(
        stream, dimension, max_nodes, n_jobs, planar, cotangent, bsig1, bsig2, grad1, grad2
    );
}

ffi::Error BranchedSigToLogSigCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t max_nodes, std::int64_t method,
    std::int64_t n_jobs, bool planar,
    ffi::AnyBuffer bsig, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigToLogSigImpl<true>(
        stream, dimension, max_nodes, method, n_jobs, planar, bsig, out
    );
}

ffi::Error BranchedSigToLogSigBackpropCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t max_nodes, std::int64_t method,
    std::int64_t n_jobs, bool planar,
    ffi::AnyBuffer bsig, ffi::AnyBuffer cotangent, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigToLogSigBackpropImpl<true>(
        stream, dimension, max_nodes, method, n_jobs, planar, bsig, cotangent, out
    );
}

ffi::Error BranchedLogSigFromPathCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t max_nodes, std::int64_t n_jobs, bool keep_rows,
    ffi::AnyBuffer path, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedLogSigFromPathImpl<true>(stream, dimension, max_nodes, n_jobs, keep_rows, path, out);
}

ffi::Error BranchedLogSigFromPathBackpropCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t max_nodes, std::int64_t n_jobs, bool keep_rows,
    ffi::AnyBuffer cotangent, ffi::AnyBuffer path, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedLogSigFromPathBackpropImpl<true>(
        stream, dimension, max_nodes, n_jobs, keep_rows, cotangent, path, out
    );
}
#endif

}  // namespace

namespace ffi = xla::ffi;

#ifdef PYSIGLIB_JAX_WITH_CPU
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigCpu,
    BranchedSigCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("max_nodes")
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("planar")
        .Attr<bool>("stream")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigBackpropCpu,
    BranchedSigBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("max_nodes")
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("planar")
        .Attr<bool>("stream")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigCoefCpu,
    BranchedSigCoefCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("max_nodes")
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("planar")
        .Attr<ffi::Span<const std::uint64_t>>("tree_data")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigCoefBackpropCpu,
    BranchedSigCoefBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("max_nodes")
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("planar")
        .Attr<ffi::Span<const std::uint64_t>>("tree_data")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedLogSigJoinCpu,
    BranchedLogSigJoinCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("max_nodes")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("prepend")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedLogSigJoinBackpropCpu,
    BranchedLogSigJoinBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("max_nodes")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("prepend")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigCombineCpu,
    BranchedSigCombineCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("max_nodes")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("planar")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigCombineBackpropCpu,
    BranchedSigCombineBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("max_nodes")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("planar")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigToLogSigCpu,
    BranchedSigToLogSigCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("max_nodes")
        .Attr<std::int64_t>("method")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("planar")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigToLogSigBackpropCpu,
    BranchedSigToLogSigBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("max_nodes")
        .Attr<std::int64_t>("method")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("planar")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedLogSigFromPathCpu,
    BranchedLogSigFromPathCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("max_nodes")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("stream")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedLogSigFromPathBackpropCpu,
    BranchedLogSigFromPathBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("max_nodes")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("stream")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigCuda,
    BranchedSigCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("max_nodes")
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("planar")
        .Attr<bool>("stream")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigBackpropCuda,
    BranchedSigBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("max_nodes")
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("planar")
        .Attr<bool>("stream")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigCoefCuda,
    BranchedSigCoefCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("max_nodes")
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("planar")
        .Attr<ffi::Span<const std::uint64_t>>("tree_data")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigCoefBackpropCuda,
    BranchedSigCoefBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("max_nodes")
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("planar")
        .Attr<ffi::Span<const std::uint64_t>>("tree_data")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedLogSigJoinCuda,
    BranchedLogSigJoinCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("max_nodes")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("prepend")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedLogSigJoinBackpropCuda,
    BranchedLogSigJoinBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("max_nodes")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("prepend")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigCombineCuda,
    BranchedSigCombineCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("max_nodes")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("planar")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigCombineBackpropCuda,
    BranchedSigCombineBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("max_nodes")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("planar")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigToLogSigCuda,
    BranchedSigToLogSigCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("max_nodes")
        .Attr<std::int64_t>("method")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("planar")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigToLogSigBackpropCuda,
    BranchedSigToLogSigBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("max_nodes")
        .Attr<std::int64_t>("method")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("planar")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedLogSigFromPathCuda,
    BranchedLogSigFromPathCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("max_nodes")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("stream")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedLogSigFromPathBackpropCuda,
    BranchedLogSigFromPathBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("max_nodes")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("stream")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);
#endif
