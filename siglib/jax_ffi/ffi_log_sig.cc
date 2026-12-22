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
struct LogSigCpuFns;

template <>
struct LogSigCpuFns<float> {
    static constexpr auto sig_to_log_sig = sig_to_log_sig_f;
    static constexpr auto sig_to_log_sig_backprop = sig_to_log_sig_backprop_f;
    static constexpr auto log_sig_combine = log_sig_combine_f;
    static constexpr auto log_sig_combine_backprop = log_sig_combine_backprop_f;
    static constexpr auto log_sig_join = log_sig_join_f;
    static constexpr auto log_sig_join_backprop = log_sig_join_backprop_f;
    static constexpr auto log_sig_from_path = log_sig_from_path_f;
    static constexpr auto log_sig_from_path_backprop = log_sig_from_path_backprop_f;
    static constexpr auto logsig_to_sig = logsig_to_sig_f;
    static constexpr auto logsig_to_sig_backprop = logsig_to_sig_backprop_f;
};

template <>
struct LogSigCpuFns<double> {
    static constexpr auto sig_to_log_sig = sig_to_log_sig_d;
    static constexpr auto sig_to_log_sig_backprop = sig_to_log_sig_backprop_d;
    static constexpr auto log_sig_combine = log_sig_combine_d;
    static constexpr auto log_sig_combine_backprop = log_sig_combine_backprop_d;
    static constexpr auto log_sig_join = log_sig_join_d;
    static constexpr auto log_sig_join_backprop = log_sig_join_backprop_d;
    static constexpr auto log_sig_from_path = log_sig_from_path_d;
    static constexpr auto log_sig_from_path_backprop = log_sig_from_path_backprop_d;
    static constexpr auto logsig_to_sig = logsig_to_sig_d;
    static constexpr auto logsig_to_sig_backprop = logsig_to_sig_backprop_d;
};
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
template <typename T>
struct LogSigCudaFns;

template <>
struct LogSigCudaFns<float> {
    static constexpr auto sig_to_log_sig = sig_to_log_sig_cuda_f;
    static constexpr auto sig_to_log_sig_backprop = sig_to_log_sig_backprop_cuda_f;
    static constexpr auto log_sig_combine = log_sig_combine_cuda_f;
    static constexpr auto log_sig_combine_backprop = log_sig_combine_backprop_cuda_f;
    static constexpr auto log_sig_join = log_sig_join_cuda_f;
    static constexpr auto log_sig_join_backprop = log_sig_join_backprop_cuda_f;
    static constexpr auto log_sig_from_path = log_sig_from_path_cuda_f;
    static constexpr auto log_sig_from_path_backprop = log_sig_from_path_backprop_cuda_f;
    static constexpr auto logsig_to_sig = logsig_to_sig_cuda_f;
    static constexpr auto logsig_to_sig_backprop = logsig_to_sig_backprop_cuda_f;
};

template <>
struct LogSigCudaFns<double> {
    static constexpr auto sig_to_log_sig = sig_to_log_sig_cuda_d;
    static constexpr auto sig_to_log_sig_backprop = sig_to_log_sig_backprop_cuda_d;
    static constexpr auto log_sig_combine = log_sig_combine_cuda_d;
    static constexpr auto log_sig_combine_backprop = log_sig_combine_backprop_cuda_d;
    static constexpr auto log_sig_join = log_sig_join_cuda_d;
    static constexpr auto log_sig_join_backprop = log_sig_join_backprop_cuda_d;
    static constexpr auto log_sig_from_path = log_sig_from_path_cuda_d;
    static constexpr auto log_sig_from_path_backprop = log_sig_from_path_backprop_cuda_d;
    static constexpr auto logsig_to_sig = logsig_to_sig_cuda_d;
    static constexpr auto logsig_to_sig_backprop = logsig_to_sig_backprop_cuda_d;
};
#endif

// ---------------------------------------------------------------------------
// sig_to_log_sig
// Python passes the pre-augmented dimension directly; CPU takes time_aug/lead_lag
// as false/false and CUDA ignores n_jobs.
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error SigToLogSigImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t degree,
    std::int64_t method,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& sig_buf,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateFloatBuffer("sig", sig_buf); !msg.empty())
        return InvalidArgument(msg);
    SigSpec spec;
    if (auto msg = GetSigSpec(sig_buf, spec); !msg.empty()) return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(sig_buf), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            if (auto msg = SyncCudaStream(stream); !msg.empty()) return InternalError(msg);
            const int err_code = LogSigCudaFns<T>::sig_to_log_sig(
                BufferData<T>(sig_buf), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree),
                static_cast<int>(method), true
            );
            return err_code ? NativeCallErrorCuda("sig_to_log_sig_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = LogSigCpuFns<T>::sig_to_log_sig(
                BufferData<T>(sig_buf), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree),
                false, false, static_cast<int>(method), true, static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("sig_to_log_sig", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error SigToLogSigBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t degree,
    std::int64_t method,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& sig_buf,
    ffi::AnyBuffer& cotangent,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("sig", sig_buf, "cotangent", cotangent); !msg.empty())
        return InvalidArgument(msg);
    SigSpec spec;
    if (auto msg = GetSigSpec(sig_buf, spec); !msg.empty()) return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(sig_buf), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            if (auto msg = SyncCudaStream(stream); !msg.empty()) return InternalError(msg);
            const int err_code = LogSigCudaFns<T>::sig_to_log_sig_backprop(
                BufferData<T>(sig_buf), BufferData<T>(out), BufferData<T>(cotangent),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree),
                static_cast<int>(method), true
            );
            return err_code ? NativeCallErrorCuda("sig_to_log_sig_backprop_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = LogSigCpuFns<T>::sig_to_log_sig_backprop(
                BufferData<T>(sig_buf), BufferData<T>(out), BufferData<T>(cotangent),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree),
                false, false, static_cast<int>(method), true, static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("sig_to_log_sig_backprop", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

// ---------------------------------------------------------------------------
// log_sig_combine
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error LogSigCombineImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t degree,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& ls1,
    ffi::AnyBuffer& ls2,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("ls1", ls1, "ls2", ls2); !msg.empty())
        return InvalidArgument(msg);
    SigSpec spec;
    if (auto msg = GetSigSpec(ls1, spec); !msg.empty()) return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(ls1), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            if (auto msg = SyncCudaStream(stream); !msg.empty()) return InternalError(msg);
            const int err_code = LogSigCudaFns<T>::log_sig_combine(
                BufferData<T>(ls1), BufferData<T>(ls2), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree)
            );
            return err_code ? NativeCallErrorCuda("log_sig_combine_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = LogSigCpuFns<T>::log_sig_combine(
                BufferData<T>(ls1), BufferData<T>(ls2), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree),
                static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("log_sig_combine", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error LogSigCombineBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t degree,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& cotangent,
    ffi::AnyBuffer& ls1,
    ffi::AnyBuffer& ls2,
    ffi::Result<ffi::AnyBuffer>& grad1,
    ffi::Result<ffi::AnyBuffer>& grad2
) {
    if (auto msg = ValidateSameFloatDtype("ls1", ls1, "ls2", ls2); !msg.empty())
        return InvalidArgument(msg);
    SigSpec spec;
    if (auto msg = GetSigSpec(ls1, spec); !msg.empty()) return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(ls1), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            if (auto msg = SyncCudaStream(stream); !msg.empty()) return InternalError(msg);
            const int err_code = LogSigCudaFns<T>::log_sig_combine_backprop(
                BufferData<T>(cotangent), BufferData<T>(grad1), BufferData<T>(grad2),
                BufferData<T>(ls1), BufferData<T>(ls2),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree)
            );
            return err_code ? NativeCallErrorCuda("log_sig_combine_backprop_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = LogSigCpuFns<T>::log_sig_combine_backprop(
                BufferData<T>(cotangent), BufferData<T>(grad1), BufferData<T>(grad2),
                BufferData<T>(ls1), BufferData<T>(ls2),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree),
                static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("log_sig_combine_backprop", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

// ---------------------------------------------------------------------------
// log_sig_join
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error LogSigJoinImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t degree,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& log_sig,
    ffi::AnyBuffer& displacement,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (dimension < 0 || degree < 0)
        return InvalidArgument("dimension and degree must be non-negative");
    if (n_jobs == 0)
        return InvalidArgument("n_jobs cannot be 0");
    if (auto msg = ValidateSameFloatDtype("log_sig", log_sig, "displacement", displacement); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("log_sig", log_sig, "out", out); !msg.empty())
        return InvalidArgument(msg);

    SigSpec ls_spec;
    if (auto msg = GetSigSpec(log_sig, ls_spec); !msg.empty()) return InvalidArgument(msg);
    SigSpec disp_spec;
    if (auto msg = GetSigSpec(displacement, disp_spec); !msg.empty()) return InvalidArgument(msg);
    if (disp_spec.sig_len != static_cast<std::uint64_t>(dimension))
        return InvalidArgument("displacement length does not match dimension");

    const std::uint64_t batch = ls_spec.is_batch ? ls_spec.batch_size : 1;
    const std::uint64_t disp_batch = disp_spec.is_batch ? disp_spec.batch_size : 1;
    if (batch != disp_batch)
        return InvalidArgument("log_sig and displacement batch sizes do not match");
    if (batch == 0) return ffi::Error::Success();

    return DispatchFloatDtype(BufferElementType(log_sig), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            if (auto msg = SyncCudaStream(stream); !msg.empty()) return InternalError(msg);
            const int err_code = LogSigCudaFns<T>::log_sig_join(
                BufferData<T>(log_sig), BufferData<T>(displacement), BufferData<T>(out),
                batch,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree)
            );
            return err_code ? NativeCallErrorCuda("log_sig_join_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = LogSigCpuFns<T>::log_sig_join(
                BufferData<T>(log_sig), BufferData<T>(displacement), BufferData<T>(out),
                batch,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree),
                static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("log_sig_join", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error LogSigJoinBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t degree,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& cotangent,
    ffi::AnyBuffer& log_sig,
    ffi::AnyBuffer& displacement,
    ffi::Result<ffi::AnyBuffer>& grad_log_sig,
    ffi::Result<ffi::AnyBuffer>& grad_disp
) {
    if (dimension < 0 || degree < 0)
        return InvalidArgument("dimension and degree must be non-negative");
    if (n_jobs == 0)
        return InvalidArgument("n_jobs cannot be 0");
    if (auto msg = ValidateSameFloatDtype("log_sig", log_sig, "displacement", displacement); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("log_sig", log_sig, "cotangent", cotangent); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("log_sig", log_sig, "grad_log_sig", grad_log_sig); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("log_sig", log_sig, "grad_disp", grad_disp); !msg.empty())
        return InvalidArgument(msg);

    SigSpec ls_spec;
    if (auto msg = GetSigSpec(log_sig, ls_spec); !msg.empty()) return InvalidArgument(msg);
    SigSpec disp_spec;
    if (auto msg = GetSigSpec(displacement, disp_spec); !msg.empty()) return InvalidArgument(msg);
    if (disp_spec.sig_len != static_cast<std::uint64_t>(dimension))
        return InvalidArgument("displacement length does not match dimension");

    const std::uint64_t batch = ls_spec.is_batch ? ls_spec.batch_size : 1;
    const std::uint64_t disp_batch = disp_spec.is_batch ? disp_spec.batch_size : 1;
    if (batch != disp_batch)
        return InvalidArgument("log_sig and displacement batch sizes do not match");
    if (batch == 0) return ffi::Error::Success();

    return DispatchFloatDtype(BufferElementType(log_sig), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            if (auto msg = SyncCudaStream(stream); !msg.empty()) return InternalError(msg);
            const int err_code = LogSigCudaFns<T>::log_sig_join_backprop(
                BufferData<T>(cotangent), BufferData<T>(grad_log_sig), BufferData<T>(grad_disp),
                BufferData<T>(log_sig), BufferData<T>(displacement),
                batch,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree)
            );
            return err_code ? NativeCallErrorCuda("log_sig_join_backprop_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = LogSigCpuFns<T>::log_sig_join_backprop(
                BufferData<T>(cotangent), BufferData<T>(grad_log_sig), BufferData<T>(grad_disp),
                BufferData<T>(log_sig), BufferData<T>(displacement),
                batch,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree),
                static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("log_sig_join_backprop", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

// ---------------------------------------------------------------------------
// log_sig_from_path (method=3)
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error LogSigFromPathImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t degree,
    [[maybe_unused]] std::int64_t n_jobs,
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
            if (auto msg = SyncCudaStream(stream); !msg.empty()) return InternalError(msg);
            const int err_code = LogSigCudaFns<T>::log_sig_from_path(
                BufferData<T>(path), BufferData<T>(out),
                batch, spec.length,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree)
            );
            return err_code ? NativeCallErrorCuda("log_sig_from_path_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = LogSigCpuFns<T>::log_sig_from_path(
                BufferData<T>(path), BufferData<T>(out),
                batch, spec.length,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree),
                static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("log_sig_from_path", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error LogSigFromPathBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t degree,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& cotangent,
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
            if (auto msg = SyncCudaStream(stream); !msg.empty()) return InternalError(msg);
            const int err_code = LogSigCudaFns<T>::log_sig_from_path_backprop(
                BufferData<T>(cotangent), BufferData<T>(out), BufferData<T>(path),
                batch, spec.length,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree)
            );
            return err_code ? NativeCallErrorCuda("log_sig_from_path_backprop_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = LogSigCpuFns<T>::log_sig_from_path_backprop(
                BufferData<T>(cotangent), BufferData<T>(out), BufferData<T>(path),
                batch, spec.length,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree),
                static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("log_sig_from_path_backprop", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

// ---------------------------------------------------------------------------
// logsig_to_sig (tensor exponential)
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error LogSigToSigImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t degree,
    std::int64_t method,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& log_sig,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("log_sig", log_sig, "out", out); !msg.empty())
        return InvalidArgument(msg);
    SigSpec spec;
    if (auto msg = GetSigSpec(log_sig, spec); !msg.empty()) return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(log_sig), [&]<typename T>() -> ffi::Error {
        const std::uint64_t batch = spec.is_batch ? spec.batch_size : 1;
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            if (auto msg = SyncCudaStream(stream); !msg.empty()) return InternalError(msg);
            const int err_code = LogSigCudaFns<T>::logsig_to_sig(
                BufferData<T>(log_sig), BufferData<T>(out),
                batch,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree),
                static_cast<int>(method), true
            );
            return err_code ? NativeCallErrorCuda("logsig_to_sig_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = LogSigCpuFns<T>::logsig_to_sig(
                BufferData<T>(log_sig), BufferData<T>(out),
                batch,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree),
                false, false, static_cast<int>(method), true, static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("logsig_to_sig", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error LogSigToSigBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t degree,
    std::int64_t method,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& log_sig,
    ffi::AnyBuffer& cotangent,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("log_sig", log_sig, "cotangent", cotangent); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("log_sig", log_sig, "out", out); !msg.empty())
        return InvalidArgument(msg);
    SigSpec spec;
    if (auto msg = GetSigSpec(log_sig, spec); !msg.empty()) return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(log_sig), [&]<typename T>() -> ffi::Error {
        const std::uint64_t batch = spec.is_batch ? spec.batch_size : 1;
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            if (auto msg = SyncCudaStream(stream); !msg.empty()) return InternalError(msg);
            const int err_code = LogSigCudaFns<T>::logsig_to_sig_backprop(
                BufferData<T>(log_sig), BufferData<T>(out), BufferData<T>(cotangent),
                batch,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree),
                static_cast<int>(method), true
            );
            return err_code ? NativeCallErrorCuda("logsig_to_sig_backprop_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = LogSigCpuFns<T>::logsig_to_sig_backprop(
                BufferData<T>(log_sig), BufferData<T>(out), BufferData<T>(cotangent),
                batch,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree),
                false, false, static_cast<int>(method), true, static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("logsig_to_sig_backprop", err_code)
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
ffi::Error SigToLogSigCpu(
    std::int64_t dimension, std::int64_t degree, std::int64_t method, std::int64_t n_jobs,
    ffi::AnyBuffer sig_buf, ffi::Result<ffi::AnyBuffer> out
) {
    return SigToLogSigImpl<false>(nullptr, dimension, degree, method, n_jobs, sig_buf, out);
}

ffi::Error SigToLogSigBackpropCpu(
    std::int64_t dimension, std::int64_t degree, std::int64_t method, std::int64_t n_jobs,
    ffi::AnyBuffer sig_buf, ffi::AnyBuffer cotangent, ffi::Result<ffi::AnyBuffer> out
) {
    return SigToLogSigBackpropImpl<false>(
        nullptr, dimension, degree, method, n_jobs, sig_buf, cotangent, out
    );
}

ffi::Error LogSigCombineCpu(
    std::int64_t dimension, std::int64_t degree, std::int64_t n_jobs,
    ffi::AnyBuffer ls1, ffi::AnyBuffer ls2, ffi::Result<ffi::AnyBuffer> out
) {
    return LogSigCombineImpl<false>(nullptr, dimension, degree, n_jobs, ls1, ls2, out);
}

ffi::Error LogSigCombineBackpropCpu(
    std::int64_t dimension, std::int64_t degree, std::int64_t n_jobs,
    ffi::AnyBuffer cotangent, ffi::AnyBuffer ls1, ffi::AnyBuffer ls2,
    ffi::Result<ffi::AnyBuffer> grad1, ffi::Result<ffi::AnyBuffer> grad2
) {
    return LogSigCombineBackpropImpl<false>(
        nullptr, dimension, degree, n_jobs, cotangent, ls1, ls2, grad1, grad2
    );
}

ffi::Error LogSigJoinCpu(
    std::int64_t dimension, std::int64_t degree, std::int64_t n_jobs,
    ffi::AnyBuffer log_sig, ffi::AnyBuffer displacement, ffi::Result<ffi::AnyBuffer> out
) {
    return LogSigJoinImpl<false>(
        nullptr, dimension, degree, n_jobs, log_sig, displacement, out
    );
}

ffi::Error LogSigJoinBackpropCpu(
    std::int64_t dimension, std::int64_t degree, std::int64_t n_jobs,
    ffi::AnyBuffer cotangent, ffi::AnyBuffer log_sig, ffi::AnyBuffer displacement,
    ffi::Result<ffi::AnyBuffer> grad_log_sig, ffi::Result<ffi::AnyBuffer> grad_disp
) {
    return LogSigJoinBackpropImpl<false>(
        nullptr, dimension, degree, n_jobs,
        cotangent, log_sig, displacement, grad_log_sig, grad_disp
    );
}

ffi::Error LogSigFromPathCpu(
    std::int64_t dimension, std::int64_t degree, std::int64_t n_jobs,
    ffi::AnyBuffer path, ffi::Result<ffi::AnyBuffer> out
) {
    return LogSigFromPathImpl<false>(nullptr, dimension, degree, n_jobs, path, out);
}

ffi::Error LogSigFromPathBackpropCpu(
    std::int64_t dimension, std::int64_t degree, std::int64_t n_jobs,
    ffi::AnyBuffer cotangent, ffi::AnyBuffer path, ffi::Result<ffi::AnyBuffer> out
) {
    return LogSigFromPathBackpropImpl<false>(
        nullptr, dimension, degree, n_jobs, cotangent, path, out
    );
}

ffi::Error LogSigToSigCpu(
    std::int64_t dimension, std::int64_t degree, std::int64_t method, std::int64_t n_jobs,
    ffi::AnyBuffer log_sig, ffi::Result<ffi::AnyBuffer> out
) {
    return LogSigToSigImpl<false>(nullptr, dimension, degree, method, n_jobs, log_sig, out);
}

ffi::Error LogSigToSigBackpropCpu(
    std::int64_t dimension, std::int64_t degree, std::int64_t method, std::int64_t n_jobs,
    ffi::AnyBuffer log_sig, ffi::AnyBuffer cotangent, ffi::Result<ffi::AnyBuffer> out
) {
    return LogSigToSigBackpropImpl<false>(
        nullptr, dimension, degree, method, n_jobs, log_sig, cotangent, out
    );
}
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
ffi::Error SigToLogSigCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t degree, std::int64_t method, std::int64_t n_jobs,
    ffi::AnyBuffer sig_buf, ffi::Result<ffi::AnyBuffer> out
) {
    return SigToLogSigImpl<true>(stream, dimension, degree, method, n_jobs, sig_buf, out);
}

ffi::Error SigToLogSigBackpropCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t degree, std::int64_t method, std::int64_t n_jobs,
    ffi::AnyBuffer sig_buf, ffi::AnyBuffer cotangent, ffi::Result<ffi::AnyBuffer> out
) {
    return SigToLogSigBackpropImpl<true>(
        stream, dimension, degree, method, n_jobs, sig_buf, cotangent, out
    );
}

ffi::Error LogSigCombineCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t degree, std::int64_t n_jobs,
    ffi::AnyBuffer ls1, ffi::AnyBuffer ls2, ffi::Result<ffi::AnyBuffer> out
) {
    return LogSigCombineImpl<true>(stream, dimension, degree, n_jobs, ls1, ls2, out);
}

ffi::Error LogSigCombineBackpropCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t degree, std::int64_t n_jobs,
    ffi::AnyBuffer cotangent, ffi::AnyBuffer ls1, ffi::AnyBuffer ls2,
    ffi::Result<ffi::AnyBuffer> grad1, ffi::Result<ffi::AnyBuffer> grad2
) {
    return LogSigCombineBackpropImpl<true>(
        stream, dimension, degree, n_jobs, cotangent, ls1, ls2, grad1, grad2
    );
}

ffi::Error LogSigJoinCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t degree, std::int64_t n_jobs,
    ffi::AnyBuffer log_sig, ffi::AnyBuffer displacement, ffi::Result<ffi::AnyBuffer> out
) {
    return LogSigJoinImpl<true>(
        stream, dimension, degree, n_jobs, log_sig, displacement, out
    );
}

ffi::Error LogSigJoinBackpropCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t degree, std::int64_t n_jobs,
    ffi::AnyBuffer cotangent, ffi::AnyBuffer log_sig, ffi::AnyBuffer displacement,
    ffi::Result<ffi::AnyBuffer> grad_log_sig, ffi::Result<ffi::AnyBuffer> grad_disp
) {
    return LogSigJoinBackpropImpl<true>(
        stream, dimension, degree, n_jobs,
        cotangent, log_sig, displacement, grad_log_sig, grad_disp
    );
}

ffi::Error LogSigFromPathCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t degree, std::int64_t n_jobs,
    ffi::AnyBuffer path, ffi::Result<ffi::AnyBuffer> out
) {
    return LogSigFromPathImpl<true>(stream, dimension, degree, n_jobs, path, out);
}

ffi::Error LogSigFromPathBackpropCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t degree, std::int64_t n_jobs,
    ffi::AnyBuffer cotangent, ffi::AnyBuffer path, ffi::Result<ffi::AnyBuffer> out
) {
    return LogSigFromPathBackpropImpl<true>(
        stream, dimension, degree, n_jobs, cotangent, path, out
    );
}

ffi::Error LogSigToSigCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t degree, std::int64_t method, std::int64_t n_jobs,
    ffi::AnyBuffer log_sig, ffi::Result<ffi::AnyBuffer> out
) {
    return LogSigToSigImpl<true>(stream, dimension, degree, method, n_jobs, log_sig, out);
}

ffi::Error LogSigToSigBackpropCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t degree, std::int64_t method, std::int64_t n_jobs,
    ffi::AnyBuffer log_sig, ffi::AnyBuffer cotangent, ffi::Result<ffi::AnyBuffer> out
) {
    return LogSigToSigBackpropImpl<true>(
        stream, dimension, degree, method, n_jobs, log_sig, cotangent, out
    );
}
#endif

}  // namespace

namespace ffi = xla::ffi;

#ifdef PYSIGLIB_JAX_WITH_CPU
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigToLogSigCpu,
    SigToLogSigCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("method")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigToLogSigBackpropCpu,
    SigToLogSigBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("method")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibLogSigCombineCpu,
    LogSigCombineCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibLogSigCombineBackpropCpu,
    LogSigCombineBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibLogSigJoinCpu,
    LogSigJoinCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibLogSigJoinBackpropCpu,
    LogSigJoinBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibLogSigFromPathCpu,
    LogSigFromPathCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibLogSigFromPathBackpropCpu,
    LogSigFromPathBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibLogSigToSigCpu,
    LogSigToSigCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("method")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibLogSigToSigBackpropCpu,
    LogSigToSigBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("method")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigToLogSigCuda,
    SigToLogSigCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("method")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigToLogSigBackpropCuda,
    SigToLogSigBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("method")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibLogSigCombineCuda,
    LogSigCombineCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibLogSigCombineBackpropCuda,
    LogSigCombineBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibLogSigJoinCuda,
    LogSigJoinCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibLogSigJoinBackpropCuda,
    LogSigJoinBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibLogSigFromPathCuda,
    LogSigFromPathCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibLogSigFromPathBackpropCuda,
    LogSigFromPathBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibLogSigToSigCuda,
    LogSigToSigCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("method")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibLogSigToSigBackpropCuda,
    LogSigToSigBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("method")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);
#endif
