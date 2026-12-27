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
#include "../shared/signature_rows.h"

#include <climits>

#include "preparation/log_sig/tensor_basis.h"
#include "signature_method.h"
#include "word_coefficient.h"

namespace {

using namespace pysiglib_ffi;

#ifdef PYSIGLIB_JAX_WITH_CPU
template <typename T>
struct SigCpuFns;

template <>
struct SigCpuFns<float> {
    static constexpr auto sig = signature_f;
    static constexpr auto backprop = sig_backprop_f;
    static constexpr const char* sig_name = "signature_f";
    static constexpr const char* backprop_name = "sig_backprop_f";
    static constexpr auto coef = sig_coef_f;
    static constexpr auto coef_backprop = sig_coef_backprop_f;
    static constexpr auto sig_combine = sig_combine_f;
    static constexpr auto sig_combine_backprop = sig_combine_backprop_f;
    static constexpr auto sig_join = sig_join_f;
    static constexpr auto sig_join_backprop = sig_join_backprop_f;
    static constexpr auto transform_path = transform_path_f;
    static constexpr auto transform_path_backprop = transform_path_backprop_f;
};

template <>
struct SigCpuFns<double> {
    static constexpr auto sig = signature_d;
    static constexpr auto backprop = sig_backprop_d;
    static constexpr const char* sig_name = "signature_d";
    static constexpr const char* backprop_name = "sig_backprop_d";
    static constexpr auto coef = sig_coef_d;
    static constexpr auto coef_backprop = sig_coef_backprop_d;
    static constexpr auto sig_combine = sig_combine_d;
    static constexpr auto sig_combine_backprop = sig_combine_backprop_d;
    static constexpr auto sig_join = sig_join_d;
    static constexpr auto sig_join_backprop = sig_join_backprop_d;
    static constexpr auto transform_path = transform_path_d;
    static constexpr auto transform_path_backprop = transform_path_backprop_d;
};
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
template <typename T>
struct SigCudaFns;

template <>
struct SigCudaFns<float> {
    static constexpr auto sig = signature_cuda_f;
    static constexpr auto backprop = sig_backprop_cuda_f;
    static constexpr const char* sig_name = "signature_cuda_f";
    static constexpr const char* backprop_name = "sig_backprop_cuda_f";
    static constexpr auto coef = sig_coef_cuda_f;
    static constexpr auto coef_backprop = sig_coef_backprop_cuda_f;
    static constexpr auto sig_combine = sig_combine_cuda_f;
    static constexpr auto sig_combine_backprop = sig_combine_backprop_cuda_f;
    static constexpr auto sig_join = sig_join_cuda_f;
    static constexpr auto sig_join_backprop = sig_join_backprop_cuda_f;
    static constexpr auto transform_path = transform_path_cuda_f;
    static constexpr auto transform_path_backprop = transform_path_backprop_cuda_f;
};

template <>
struct SigCudaFns<double> {
    static constexpr auto sig = signature_cuda_d;
    static constexpr auto backprop = sig_backprop_cuda_d;
    static constexpr const char* sig_name = "signature_cuda_d";
    static constexpr const char* backprop_name = "sig_backprop_cuda_d";
    static constexpr auto coef = sig_coef_cuda_d;
    static constexpr auto coef_backprop = sig_coef_backprop_cuda_d;
    static constexpr auto sig_combine = sig_combine_cuda_d;
    static constexpr auto sig_combine_backprop = sig_combine_backprop_cuda_d;
    static constexpr auto sig_join = sig_join_cuda_d;
    static constexpr auto sig_join_backprop = sig_join_backprop_cuda_d;
    static constexpr auto transform_path = transform_path_cuda_d;
    static constexpr auto transform_path_backprop = transform_path_backprop_cuda_d;
};
#endif

// ---------------------------------------------------------------------------
// signature
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error SigImpl(
    [[maybe_unused]] void* stream,
    std::int64_t degree,
    bool time_aug,
    bool lead_lag,
    double end_time,
    std::int64_t n_jobs,
    std::int32_t method,
    std::uint64_t ps_split,
    bool keep_rows,
    ffi::AnyBuffer& path,
    ffi::AnyBuffer& correction,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("path", path, "out", out); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "correction", correction); !msg.empty())
        return InvalidArgument(msg);

    PathSpec spec;
    if (auto msg = GetPathSpec(path, spec); !msg.empty()) return InvalidArgument(msg);
    if (auto msg = ValidateArgs(degree, n_jobs, spec); !msg.empty()) return InvalidArgument(msg);
    CorrectionSpec corr_spec;
    if (auto msg = GetCorrectionSpec(path, correction, corr_spec); !msg.empty())
        return InvalidArgument(msg);

    const auto sig_len = tensor_sig_length(
        AugmentedDimension(spec.dimension, time_aug, lead_lag),
        static_cast<std::uint64_t>(degree)
    );
    if (sig_len == 0) return InvalidArgument("signature length overflow");
    const auto rows = SignatureRows::make(spec.length, lead_lag, sig_len, true, keep_rows).count();
    if (auto msg = CheckSigOutputShape(out, spec, sig_len, rows); !msg.empty())
        return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(path), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = SigCudaFns<T>::sig(
                BufferData<T>(path), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                spec.dimension, spec.length, static_cast<std::uint64_t>(degree),
                time_aug, lead_lag, static_cast<T>(end_time), true,
                BufferData<T>(correction), corr_spec.len,
                corr_spec.batch_stride, corr_spec.segment_stride,
                method, ps_split, keep_rows
            );
            return err_code ? NativeCallErrorCuda(SigCudaFns<T>::sig_name, err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = SigCpuFns<T>::sig(
                BufferData<T>(path), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                spec.dimension, spec.length, static_cast<std::uint64_t>(degree),
                time_aug, lead_lag, static_cast<T>(end_time), true,
                static_cast<int>(n_jobs),
                BufferData<T>(correction), corr_spec.len,
                corr_spec.batch_stride, corr_spec.segment_stride,
                method, ps_split, keep_rows
            );
            return err_code ? NativeCallErrorCpu(SigCpuFns<T>::sig_name, err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error SigBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t degree,
    bool time_aug,
    bool lead_lag,
    double end_time,
    std::int64_t n_jobs,
    std::int32_t method,
    std::uint64_t ps_split,
    bool keep_rows,
    ffi::AnyBuffer& path,
    ffi::AnyBuffer& sig,
    ffi::AnyBuffer& cotangent,
    ffi::AnyBuffer& correction,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("path", path, "sig", sig); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "cotangent", cotangent); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "correction", correction); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "out", out); !msg.empty())
        return InvalidArgument(msg);

    PathSpec spec;
    if (auto msg = GetPathSpec(path, spec); !msg.empty()) return InvalidArgument(msg);
    if (auto msg = ValidateArgs(degree, n_jobs, spec); !msg.empty()) return InvalidArgument(msg);
    CorrectionSpec corr_spec;
    if (auto msg = GetCorrectionSpec(path, correction, corr_spec); !msg.empty())
        return InvalidArgument(msg);

    const auto sig_len = tensor_sig_length(
        AugmentedDimension(spec.dimension, time_aug, lead_lag),
        static_cast<std::uint64_t>(degree)
    );
    if (sig_len == 0) return InvalidArgument("signature length overflow");
    const auto rows = SignatureRows::make(spec.length, lead_lag, sig_len, true, keep_rows).count();
    if (method != signature_method::prefix_suffix) {
        if (auto msg = CheckSigOutputShape(sig, spec, sig_len, rows); !msg.empty())
            return InvalidArgument(msg);
    }
    if (auto msg = CheckSigOutputShape(cotangent, spec, sig_len, rows); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = CheckGradOutputShape(out, spec); !msg.empty())
        return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(path), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = SigCudaFns<T>::backprop(
                BufferData<T>(path), BufferData<T>(out),
                BufferData<T>(cotangent), BufferData<T>(sig),
                spec.is_batch ? spec.batch_size : 1,
                spec.dimension, spec.length, static_cast<std::uint64_t>(degree),
                time_aug, lead_lag, static_cast<T>(end_time), true,
                BufferData<T>(correction), corr_spec.len,
                corr_spec.batch_stride, corr_spec.segment_stride,
                method, ps_split, keep_rows
            );
            return err_code ? NativeCallErrorCuda(SigCudaFns<T>::backprop_name, err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = SigCpuFns<T>::backprop(
                BufferData<T>(path), BufferData<T>(out),
                BufferData<T>(cotangent), BufferData<T>(sig),
                spec.is_batch ? spec.batch_size : 1,
                spec.dimension, spec.length, static_cast<std::uint64_t>(degree),
                time_aug, lead_lag, static_cast<T>(end_time), true,
                static_cast<int>(n_jobs),
                BufferData<T>(correction), corr_spec.len,
                corr_spec.batch_stride, corr_spec.segment_stride,
                method, ps_split, keep_rows
            );
            return err_code ? NativeCallErrorCpu(SigCpuFns<T>::backprop_name, err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

// ---------------------------------------------------------------------------
// sig_coef
// ---------------------------------------------------------------------------

template <bool Cuda, bool Backward>
ffi::Error SigCoefImpl(
    [[maybe_unused]] void* stream,
    ffi::Span<const std::uint64_t> indices,
    ffi::Span<const std::uint64_t> degrees,
    bool time_aug,
    bool lead_lag,
    double end_time,
    std::int64_t n_jobs,
    std::int64_t method,
    ffi::AnyBuffer& path,
    ffi::AnyBuffer* coefs,
    ffi::AnyBuffer* cotangent,
    ffi::Result<ffi::AnyBuffer>& out
) {
    PathSpec spec;
    if (auto msg = GetPathSpec(path, spec); !msg.empty()) return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "out", out); !msg.empty())
        return InvalidArgument(msg);
    if (method < 0 || method > word_coefficient::prefix_suffix ||
        n_jobs == 0 || n_jobs < INT_MIN || n_jobs > INT_MAX)
        return InvalidArgument("Invalid coefficient method or n_jobs");
    try {
        std::uint64_t size = 0;
        for (auto degree : degrees) size = word_coefficient::add(size, degree);
        if (size != indices.size())
            return InvalidArgument("Coefficient word metadata size mismatch");
        const auto dims = Backward ? BufferDims(*coefs) : BufferDims(out);
        const bool terminal = method == word_coefficient::prefix_suffix && dims.size() &&
            static_cast<std::uint64_t>(dims[dims.size() - 1]) == degrees.size();
        word_coefficient::Words words(
            indices.begin(), degrees.begin(), degrees.size(),
            word_coefficient::add(
                word_coefficient::mul(spec.dimension, lead_lag ? 2 : 1),
                time_aug ? 1 : 0
            ),
            !terminal
        );
        if constexpr (Backward) {
            if (auto msg = CheckGradOutputShape(out, spec); !msg.empty())
                return InvalidArgument(msg);
            if (auto msg = ValidateSameFloatDtype("path", path, "coefs", *coefs); !msg.empty())
                return InvalidArgument(msg);
            if (auto msg = ValidateSameFloatDtype("path", path, "cotangent", *cotangent); !msg.empty())
                return InvalidArgument(msg);
            if (auto msg = CheckSigOutputShape(*coefs, spec, words.width); !msg.empty())
                return InvalidArgument(msg);
            if (auto msg = CheckSigOutputShape(*cotangent, spec, words.width); !msg.empty())
                return InvalidArgument(msg);
        } else if (auto msg = CheckSigOutputShape(out, spec, words.width); !msg.empty()) {
            return InvalidArgument(msg);
        }
        return DispatchFloatDtype(BufferElementType(path), [&]<typename T>() -> ffi::Error {
            int err_code = 0;
            const char* fn_name = Backward ? "sig_coef_backprop" : "sig_coef";
            if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
                ScopedCusigStream stream_guard(stream);
                if constexpr (Backward) {
                    err_code = SigCudaFns<T>::coef_backprop(
                        BufferData<T>(path), BufferData<T>(out),
                        terminal ? nullptr : BufferData<T>(*coefs),
                        BufferData<T>(*cotangent), indices.begin(), degrees.size(),
                        degrees.begin(), spec.batch_size, spec.dimension, spec.length,
                        time_aug, lead_lag, static_cast<T>(end_time), static_cast<int>(method)
                    );
                } else {
                    err_code = SigCudaFns<T>::coef(
                        BufferData<T>(path), BufferData<T>(out), indices.begin(),
                        degrees.size(), degrees.begin(), spec.batch_size, spec.dimension,
                        spec.length, time_aug, lead_lag, static_cast<T>(end_time),
                        !terminal, static_cast<int>(method)
                    );
                }
                return err_code ? NativeCallErrorCuda(fn_name, err_code) : ffi::Error::Success();
#else
                return InternalError("CUDA FFI support is not enabled");
#endif
            } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
                if constexpr (Backward) {
                    err_code = SigCpuFns<T>::coef_backprop(
                        BufferData<T>(path), BufferData<T>(out),
                        terminal ? nullptr : BufferData<T>(*coefs),
                        BufferData<T>(*cotangent), indices.begin(), degrees.size(),
                        degrees.begin(), spec.batch_size, spec.dimension, spec.length,
                        time_aug, lead_lag, static_cast<T>(end_time),
                        static_cast<int>(n_jobs), static_cast<int>(method)
                    );
                } else {
                    err_code = SigCpuFns<T>::coef(
                        BufferData<T>(path), BufferData<T>(out), indices.begin(),
                        degrees.size(), degrees.begin(), spec.batch_size, spec.dimension,
                        spec.length, time_aug, lead_lag, static_cast<T>(end_time),
                        !terminal, static_cast<int>(n_jobs), static_cast<int>(method)
                    );
                }
                return err_code ? NativeCallErrorCpu(fn_name, err_code) : ffi::Error::Success();
#else
                return InternalError("CPU FFI support is not enabled");
#endif
            }
        });
    } catch (const std::exception& e) {
        return InvalidArgument(e.what());
    }
}

// ---------------------------------------------------------------------------
// sig_combine
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error SigCombineImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t degree,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& sig1,
    ffi::AnyBuffer& sig2,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("sig1", sig1, "sig2", sig2); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("sig1", sig1, "out", out); !msg.empty())
        return InvalidArgument(msg);

    SigSpec spec;
    if (auto msg = GetSigSpec(sig1, spec); !msg.empty()) return InvalidArgument(msg);

    const auto expected_len = tensor_sig_length(
        static_cast<std::uint64_t>(dimension),
        static_cast<std::uint64_t>(degree)
    );
    if (expected_len == 0) return InvalidArgument("signature length overflow");
    if (spec.sig_len != expected_len)
        return InvalidArgument("sig1 length does not match dimension and degree");

    return DispatchFloatDtype(BufferElementType(sig1), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = SigCudaFns<T>::sig_combine(
                BufferData<T>(sig1), BufferData<T>(sig2), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree), true
            );
            return err_code ? NativeCallErrorCuda("sig_combine_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = SigCpuFns<T>::sig_combine(
                BufferData<T>(sig1), BufferData<T>(sig2), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree), true, static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("sig_combine", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error SigCombineBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t degree,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& cotangent,
    ffi::AnyBuffer& sig1,
    ffi::AnyBuffer& sig2,
    ffi::Result<ffi::AnyBuffer>& grad_sig1,
    ffi::Result<ffi::AnyBuffer>& grad_sig2
) {
    if (auto msg = ValidateSameFloatDtype("sig1", sig1, "sig2", sig2); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("sig1", sig1, "cotangent", cotangent); !msg.empty())
        return InvalidArgument(msg);

    SigSpec spec;
    if (auto msg = GetSigSpec(sig1, spec); !msg.empty()) return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(sig1), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = SigCudaFns<T>::sig_combine_backprop(
                BufferData<T>(cotangent), BufferData<T>(grad_sig1), BufferData<T>(grad_sig2),
                BufferData<T>(sig1), BufferData<T>(sig2),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree), true
            );
            return err_code ? NativeCallErrorCuda("sig_combine_backprop_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = SigCpuFns<T>::sig_combine_backprop(
                BufferData<T>(cotangent), BufferData<T>(grad_sig1), BufferData<T>(grad_sig2),
                BufferData<T>(sig1), BufferData<T>(sig2),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree), true, static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("sig_combine_backprop", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

// ---------------------------------------------------------------------------
// sig_join
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error SigJoinImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t degree,
    bool prepend,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& sig,
    ffi::AnyBuffer& displacement,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (dimension < 0 || degree < 0)
        return InvalidArgument("dimension and degree must be non-negative");
    if (n_jobs == 0)
        return InvalidArgument("n_jobs cannot be 0");
    if (auto msg = ValidateSameFloatDtype("sig", sig, "displacement", displacement); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("sig", sig, "out", out); !msg.empty())
        return InvalidArgument(msg);

    SigSpec sig_spec;
    if (auto msg = GetSigSpec(sig, sig_spec); !msg.empty()) return InvalidArgument(msg);
    SigSpec disp_spec;
    if (auto msg = GetSigSpec(displacement, disp_spec); !msg.empty()) return InvalidArgument(msg);

    const auto expected_len = tensor_sig_length(
        static_cast<std::uint64_t>(dimension),
        static_cast<std::uint64_t>(degree)
    );
    if (expected_len == 0) return InvalidArgument("signature length overflow");
    if (sig_spec.sig_len != expected_len)
        return InvalidArgument("sig length does not match dimension and degree");
    if (disp_spec.sig_len != static_cast<std::uint64_t>(dimension))
        return InvalidArgument("displacement length does not match dimension");

    const std::uint64_t batch = sig_spec.is_batch ? sig_spec.batch_size : 1;
    const std::uint64_t disp_batch = disp_spec.is_batch ? disp_spec.batch_size : 1;
    if (batch != disp_batch)
        return InvalidArgument("sig and displacement batch sizes do not match");
    if (batch == 0) return ffi::Error::Success();

    return DispatchFloatDtype(BufferElementType(sig), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = SigCudaFns<T>::sig_join(
                BufferData<T>(sig), BufferData<T>(displacement), BufferData<T>(out),
                batch,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree),
                prepend, true
            );
            return err_code ? NativeCallErrorCuda("sig_join_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = SigCpuFns<T>::sig_join(
                BufferData<T>(sig), BufferData<T>(displacement), BufferData<T>(out),
                batch,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree),
                prepend, true, static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("sig_join", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error SigJoinBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t degree,
    bool prepend,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& cotangent,
    ffi::AnyBuffer& sig,
    ffi::AnyBuffer& displacement,
    ffi::Result<ffi::AnyBuffer>& grad_sig,
    ffi::Result<ffi::AnyBuffer>& grad_disp
) {
    if (dimension < 0 || degree < 0)
        return InvalidArgument("dimension and degree must be non-negative");
    if (n_jobs == 0)
        return InvalidArgument("n_jobs cannot be 0");
    if (auto msg = ValidateSameFloatDtype("sig", sig, "displacement", displacement); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("sig", sig, "cotangent", cotangent); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("sig", sig, "grad_sig", grad_sig); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("sig", sig, "grad_disp", grad_disp); !msg.empty())
        return InvalidArgument(msg);

    SigSpec sig_spec;
    if (auto msg = GetSigSpec(sig, sig_spec); !msg.empty()) return InvalidArgument(msg);
    SigSpec disp_spec;
    if (auto msg = GetSigSpec(displacement, disp_spec); !msg.empty()) return InvalidArgument(msg);

    const std::uint64_t batch = sig_spec.is_batch ? sig_spec.batch_size : 1;
    const std::uint64_t disp_batch = disp_spec.is_batch ? disp_spec.batch_size : 1;
    if (batch != disp_batch)
        return InvalidArgument("sig and displacement batch sizes do not match");
    if (batch == 0) return ffi::Error::Success();

    return DispatchFloatDtype(BufferElementType(sig), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = SigCudaFns<T>::sig_join_backprop(
                BufferData<T>(cotangent), BufferData<T>(grad_sig), BufferData<T>(grad_disp),
                BufferData<T>(sig), BufferData<T>(displacement),
                batch,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree),
                prepend, true
            );
            return err_code ? NativeCallErrorCuda("sig_join_backprop_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = SigCpuFns<T>::sig_join_backprop(
                BufferData<T>(cotangent), BufferData<T>(grad_sig), BufferData<T>(grad_disp),
                BufferData<T>(sig), BufferData<T>(displacement),
                batch,
                static_cast<std::uint64_t>(dimension),
                static_cast<std::uint64_t>(degree),
                prepend, true, static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("sig_join_backprop", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

// ---------------------------------------------------------------------------
// transform_path
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error TransformPathImpl(
    [[maybe_unused]] void* stream,
    bool time_aug,
    bool lead_lag,
    double end_time,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& path,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateFloatBuffer("path", path); !msg.empty())
        return InvalidArgument(msg);

    PathSpec spec;
    if (auto msg = GetPathSpec(path, spec); !msg.empty()) return InvalidArgument(msg);

    return DispatchFloatDtype(BufferElementType(path), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = SigCudaFns<T>::transform_path(
                BufferData<T>(path), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                spec.dimension, spec.length,
                time_aug, lead_lag, static_cast<T>(end_time)
            );
            return err_code ? NativeCallErrorCuda("transform_path_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = SigCpuFns<T>::transform_path(
                BufferData<T>(path), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                spec.dimension, spec.length,
                time_aug, lead_lag, static_cast<T>(end_time),
                static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("transform_path", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error TransformPathBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t orig_dimension,
    std::int64_t orig_length,
    bool time_aug,
    bool lead_lag,
    double end_time,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& cotangent,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateFloatBuffer("cotangent", cotangent); !msg.empty())
        return InvalidArgument(msg);

    // cotangent has transformed shape; out has original shape.
    // Native backprop takes original dimension and length.
    const auto dims = BufferDims(cotangent);
    std::uint64_t batch_size = 1;
    for (size_t i = 0; i + 2 < dims.size(); ++i) {
        batch_size *= static_cast<std::uint64_t>(dims[i]);
    }

    return DispatchFloatDtype(BufferElementType(cotangent), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            ScopedCusigStream stream_guard(stream);
            const int err_code = SigCudaFns<T>::transform_path_backprop(
                BufferData<T>(cotangent), BufferData<T>(out),
                batch_size,
                static_cast<std::uint64_t>(orig_dimension),
                static_cast<std::uint64_t>(orig_length),
                time_aug, lead_lag, static_cast<T>(end_time)
            );
            return err_code ? NativeCallErrorCuda("transform_path_backprop_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = SigCpuFns<T>::transform_path_backprop(
                BufferData<T>(cotangent), BufferData<T>(out),
                batch_size,
                static_cast<std::uint64_t>(orig_dimension),
                static_cast<std::uint64_t>(orig_length),
                time_aug, lead_lag, static_cast<T>(end_time),
                static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("transform_path_backprop", err_code)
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
ffi::Error SigCpu(
    std::int64_t degree, bool time_aug, bool lead_lag, double end_time,
    std::int64_t n_jobs, std::int32_t method, std::uint64_t ps_split, bool keep_rows,
    ffi::AnyBuffer path, ffi::AnyBuffer correction, ffi::Result<ffi::AnyBuffer> out
) {
    return SigImpl<false>(
        nullptr, degree, time_aug, lead_lag, end_time, n_jobs, method, ps_split, keep_rows,
        path, correction, out
    );
}

ffi::Error SigBackpropCpu(
    std::int64_t degree, bool time_aug, bool lead_lag, double end_time,
    std::int64_t n_jobs, std::int32_t method, std::uint64_t ps_split, bool keep_rows,
    ffi::AnyBuffer path, ffi::AnyBuffer sig, ffi::AnyBuffer cotangent,
    ffi::AnyBuffer correction, ffi::Result<ffi::AnyBuffer> out
) {
    return SigBackpropImpl<false>(
        nullptr, degree, time_aug, lead_lag, end_time, n_jobs, method, ps_split, keep_rows,
        path, sig, cotangent, correction, out
    );
}

ffi::Error SigCoefCpu(
    ffi::Span<const std::uint64_t> indices, ffi::Span<const std::uint64_t> degrees,
    bool time_aug, bool lead_lag, double end_time, std::int64_t n_jobs, std::int64_t method,
    ffi::AnyBuffer path, ffi::Result<ffi::AnyBuffer> out
) {
    return SigCoefImpl<false, false>(
        nullptr, indices, degrees, time_aug, lead_lag, end_time, n_jobs, method,
        path, nullptr, nullptr, out
    );
}

ffi::Error SigCoefBackpropCpu(
    ffi::Span<const std::uint64_t> indices, ffi::Span<const std::uint64_t> degrees,
    bool time_aug, bool lead_lag, double end_time, std::int64_t n_jobs, std::int64_t method,
    ffi::AnyBuffer path, ffi::AnyBuffer coefs, ffi::AnyBuffer cotangent,
    ffi::Result<ffi::AnyBuffer> out
) {
    return SigCoefImpl<false, true>(
        nullptr, indices, degrees, time_aug, lead_lag, end_time, n_jobs, method,
        path, &coefs, &cotangent, out
    );
}

ffi::Error SigCombineCpu(
    std::int64_t dimension, std::int64_t degree, std::int64_t n_jobs,
    ffi::AnyBuffer sig1, ffi::AnyBuffer sig2, ffi::Result<ffi::AnyBuffer> out
) {
    return SigCombineImpl<false>(nullptr, dimension, degree, n_jobs, sig1, sig2, out);
}

ffi::Error SigCombineBackpropCpu(
    std::int64_t dimension, std::int64_t degree, std::int64_t n_jobs,
    ffi::AnyBuffer cotangent, ffi::AnyBuffer sig1, ffi::AnyBuffer sig2,
    ffi::Result<ffi::AnyBuffer> grad_sig1, ffi::Result<ffi::AnyBuffer> grad_sig2
) {
    return SigCombineBackpropImpl<false>(
        nullptr, dimension, degree, n_jobs, cotangent, sig1, sig2, grad_sig1, grad_sig2
    );
}

ffi::Error SigJoinCpu(
    std::int64_t dimension, std::int64_t degree, bool prepend, std::int64_t n_jobs,
    ffi::AnyBuffer sig, ffi::AnyBuffer displacement, ffi::Result<ffi::AnyBuffer> out
) {
    return SigJoinImpl<false>(
        nullptr, dimension, degree, prepend, n_jobs, sig, displacement, out
    );
}

ffi::Error SigJoinBackpropCpu(
    std::int64_t dimension, std::int64_t degree, bool prepend, std::int64_t n_jobs,
    ffi::AnyBuffer cotangent, ffi::AnyBuffer sig, ffi::AnyBuffer displacement,
    ffi::Result<ffi::AnyBuffer> grad_sig, ffi::Result<ffi::AnyBuffer> grad_disp
) {
    return SigJoinBackpropImpl<false>(
        nullptr, dimension, degree, prepend, n_jobs,
        cotangent, sig, displacement, grad_sig, grad_disp
    );
}

ffi::Error TransformPathCpu(
    bool time_aug, bool lead_lag, double end_time, std::int64_t n_jobs,
    ffi::AnyBuffer path, ffi::Result<ffi::AnyBuffer> out
) {
    return TransformPathImpl<false>(nullptr, time_aug, lead_lag, end_time, n_jobs, path, out);
}

ffi::Error TransformPathBackpropCpu(
    std::int64_t orig_dimension, std::int64_t orig_length,
    bool time_aug, bool lead_lag, double end_time, std::int64_t n_jobs,
    ffi::AnyBuffer cotangent, ffi::Result<ffi::AnyBuffer> out
) {
    return TransformPathBackpropImpl<false>(
        nullptr, orig_dimension, orig_length, time_aug, lead_lag, end_time, n_jobs,
        cotangent, out
    );
}
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
ffi::Error SigCuda(
    cudaStream_t stream,
    std::int64_t degree, bool time_aug, bool lead_lag, double end_time,
    std::int64_t n_jobs, std::int32_t method, std::uint64_t ps_split, bool keep_rows,
    ffi::AnyBuffer path, ffi::AnyBuffer correction, ffi::Result<ffi::AnyBuffer> out
) {
    return SigImpl<true>(
        stream, degree, time_aug, lead_lag, end_time, n_jobs, method, ps_split, keep_rows,
        path, correction, out
    );
}

ffi::Error SigBackpropCuda(
    cudaStream_t stream,
    std::int64_t degree, bool time_aug, bool lead_lag, double end_time,
    std::int64_t n_jobs, std::int32_t method, std::uint64_t ps_split, bool keep_rows,
    ffi::AnyBuffer path, ffi::AnyBuffer sig, ffi::AnyBuffer cotangent,
    ffi::AnyBuffer correction, ffi::Result<ffi::AnyBuffer> out
) {
    return SigBackpropImpl<true>(
        stream, degree, time_aug, lead_lag, end_time, n_jobs, method, ps_split, keep_rows,
        path, sig, cotangent, correction, out
    );
}

ffi::Error SigCoefCuda(
    cudaStream_t stream,
    ffi::Span<const std::uint64_t> indices, ffi::Span<const std::uint64_t> degrees,
    bool time_aug, bool lead_lag, double end_time, std::int64_t n_jobs, std::int64_t method,
    ffi::AnyBuffer path, ffi::Result<ffi::AnyBuffer> out
) {
    return SigCoefImpl<true, false>(
        stream, indices, degrees, time_aug, lead_lag, end_time, n_jobs, method,
        path, nullptr, nullptr, out
    );
}

ffi::Error SigCoefBackpropCuda(
    cudaStream_t stream,
    ffi::Span<const std::uint64_t> indices, ffi::Span<const std::uint64_t> degrees,
    bool time_aug, bool lead_lag, double end_time, std::int64_t n_jobs, std::int64_t method,
    ffi::AnyBuffer path, ffi::AnyBuffer coefs, ffi::AnyBuffer cotangent,
    ffi::Result<ffi::AnyBuffer> out
) {
    return SigCoefImpl<true, true>(
        stream, indices, degrees, time_aug, lead_lag, end_time, n_jobs, method,
        path, &coefs, &cotangent, out
    );
}

ffi::Error SigCombineCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t degree, std::int64_t n_jobs,
    ffi::AnyBuffer sig1, ffi::AnyBuffer sig2, ffi::Result<ffi::AnyBuffer> out
) {
    return SigCombineImpl<true>(stream, dimension, degree, n_jobs, sig1, sig2, out);
}

ffi::Error SigCombineBackpropCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t degree, std::int64_t n_jobs,
    ffi::AnyBuffer cotangent, ffi::AnyBuffer sig1, ffi::AnyBuffer sig2,
    ffi::Result<ffi::AnyBuffer> grad_sig1, ffi::Result<ffi::AnyBuffer> grad_sig2
) {
    return SigCombineBackpropImpl<true>(
        stream, dimension, degree, n_jobs, cotangent, sig1, sig2, grad_sig1, grad_sig2
    );
}

ffi::Error SigJoinCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t degree, bool prepend, std::int64_t n_jobs,
    ffi::AnyBuffer sig, ffi::AnyBuffer displacement, ffi::Result<ffi::AnyBuffer> out
) {
    return SigJoinImpl<true>(
        stream, dimension, degree, prepend, n_jobs, sig, displacement, out
    );
}

ffi::Error SigJoinBackpropCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t degree, bool prepend, std::int64_t n_jobs,
    ffi::AnyBuffer cotangent, ffi::AnyBuffer sig, ffi::AnyBuffer displacement,
    ffi::Result<ffi::AnyBuffer> grad_sig, ffi::Result<ffi::AnyBuffer> grad_disp
) {
    return SigJoinBackpropImpl<true>(
        stream, dimension, degree, prepend, n_jobs,
        cotangent, sig, displacement, grad_sig, grad_disp
    );
}

ffi::Error TransformPathCuda(
    cudaStream_t stream,
    bool time_aug, bool lead_lag, double end_time, std::int64_t n_jobs,
    ffi::AnyBuffer path, ffi::Result<ffi::AnyBuffer> out
) {
    return TransformPathImpl<true>(stream, time_aug, lead_lag, end_time, n_jobs, path, out);
}

ffi::Error TransformPathBackpropCuda(
    cudaStream_t stream,
    std::int64_t orig_dimension, std::int64_t orig_length,
    bool time_aug, bool lead_lag, double end_time, std::int64_t n_jobs,
    ffi::AnyBuffer cotangent, ffi::Result<ffi::AnyBuffer> out
) {
    return TransformPathBackpropImpl<true>(
        stream, orig_dimension, orig_length, time_aug, lead_lag, end_time, n_jobs,
        cotangent, out
    );
}
#endif

}  // namespace

namespace ffi = xla::ffi;

#ifdef PYSIGLIB_JAX_WITH_CPU
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigCpu,
    SigCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("degree")
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Attr<std::int32_t>("method")
        .Attr<std::uint64_t>("ps_split")
        .Attr<bool>("stream")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigBackpropCpu,
    SigBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("degree")
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Attr<std::int32_t>("method")
        .Attr<std::uint64_t>("ps_split")
        .Attr<bool>("stream")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigCoefCpu,
    SigCoefCpu,
    ffi::Ffi::Bind()
        .Attr<ffi::Span<const std::uint64_t>>("indices")
        .Attr<ffi::Span<const std::uint64_t>>("degrees")
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Attr<std::int64_t>("method")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigCoefBackpropCpu,
    SigCoefBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<ffi::Span<const std::uint64_t>>("indices")
        .Attr<ffi::Span<const std::uint64_t>>("degrees")
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Attr<std::int64_t>("method")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigCombineCpu,
    SigCombineCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigCombineBackpropCpu,
    SigCombineBackpropCpu,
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
    PySigLibSigJoinCpu,
    SigJoinCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<bool>("prepend")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigJoinBackpropCpu,
    SigJoinBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<bool>("prepend")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibTransformPathCpu,
    TransformPathCpu,
    ffi::Ffi::Bind()
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibTransformPathBackpropCpu,
    TransformPathBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("orig_dimension")
        .Attr<std::int64_t>("orig_length")
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigCuda,
    SigCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("degree")
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Attr<std::int32_t>("method")
        .Attr<std::uint64_t>("ps_split")
        .Attr<bool>("stream")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigBackpropCuda,
    SigBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("degree")
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Attr<std::int32_t>("method")
        .Attr<std::uint64_t>("ps_split")
        .Attr<bool>("stream")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigCoefCuda,
    SigCoefCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<ffi::Span<const std::uint64_t>>("indices")
        .Attr<ffi::Span<const std::uint64_t>>("degrees")
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Attr<std::int64_t>("method")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigCoefBackpropCuda,
    SigCoefBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<ffi::Span<const std::uint64_t>>("indices")
        .Attr<ffi::Span<const std::uint64_t>>("degrees")
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Attr<std::int64_t>("method")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigCombineCuda,
    SigCombineCuda,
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
    PySigLibSigCombineBackpropCuda,
    SigCombineBackpropCuda,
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
    PySigLibSigJoinCuda,
    SigJoinCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<bool>("prepend")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigJoinBackpropCuda,
    SigJoinBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("degree")
        .Attr<bool>("prepend")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibTransformPathCuda,
    TransformPathCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibTransformPathBackpropCuda,
    TransformPathBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("orig_dimension")
        .Attr<std::int64_t>("orig_length")
        .Attr<bool>("time_aug")
        .Attr<bool>("lead_lag")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);
#endif
