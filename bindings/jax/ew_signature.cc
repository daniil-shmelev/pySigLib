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

#include "common.h"
#include "signature_rows.h"

#include "preparation/log_sig/tensor_basis.h"

#include <type_traits>

namespace {

using namespace pysiglib_ffi;

template <typename T, typename F, typename D>
constexpr auto SelectFn(F f, D d) {
    if constexpr (std::is_same_v<T, float>) return f;
    else return d;
}

// ---------------------------------------------------------------------------
// ew_sig
// ---------------------------------------------------------------------------

// The path has shape [*V, *batch, length, dimension] and the decay [*V, d / b, b, b], where V are the
// dimensions added by vmap. The clock has shape [*V, length] or [*V, *batch, length] and is empty if
// it is uniform. Every decay belongs to a group of consecutive paths.
struct EwSpec {
    PathSpec path;
    std::uint64_t sig_len = 0;
    std::uint64_t rows = 0;
    std::uint64_t block = 0;
    std::uint64_t calls = 1;  // each for the paths of one decay, or for all paths
    std::uint64_t batch = 0;  // paths per call
    bool has_clock = false;
    bool batch_decay = false;
    bool batch_clock = false;

    std::uint64_t path_stride() const { return batch * path.length * path.dimension; }
    std::uint64_t sig_stride() const { return batch * rows * sig_len; }
    std::uint64_t decay_stride(bool time_aug) const { return AugmentedDimension(path.dimension, time_aug, false) * block; }
    std::uint64_t clock_stride() const { return has_clock ? (batch_clock ? batch : 1) * path.length : 0; }
};

std::string GetEwSpec(
    ffi::AnyBuffer& path, ffi::AnyBuffer& decay, ffi::AnyBuffer& clock,
    std::int64_t degree, bool time_aug, std::int64_t dyadic_order, std::int64_t n_jobs, bool keep_rows, EwSpec& spec
) {
    if (auto msg = ValidateSameFloatDtype("path", path, "decay", decay); !msg.empty()) return msg;
    if (auto msg = ValidateSameFloatDtype("path", path, "clock", clock); !msg.empty()) return msg;
    if (auto msg = GetPathSpec(path, spec.path); !msg.empty()) return msg;
    if (auto msg = ValidateArgs(degree, n_jobs, spec.path); !msg.empty()) return msg;
    if (dyadic_order < 0) return "dyadic_order must be non-negative";

    const std::uint64_t channels = AugmentedDimension(spec.path.dimension, time_aug, false);
    spec.sig_len = tensor_sig_length(channels, static_cast<std::uint64_t>(degree));
    if (spec.sig_len == 0) return "signature length overflow";
    spec.rows = SignatureRows::make(spec.path.length, false, spec.sig_len, true, keep_rows).count();

    const auto decay_dims = BufferDims(decay);
    const auto rank = decay_dims.size();
    if (rank < 3) return "decay must have at least rank 3";
    spec.block = static_cast<std::uint64_t>(decay_dims[rank - 1]);
    if (decay_dims[rank - 2] != decay_dims[rank - 1] ||
        static_cast<std::uint64_t>(decay_dims[rank - 3]) * spec.block != channels)
        return "unexpected decay shape";

    const std::uint64_t paths = spec.path.batch_size;
    const std::uint64_t decays = BufferElementCount(decay) / (channels * spec.block);
    if (decays == 0 || paths % decays != 0) return decays == paths ? "" : "decay and path have different batch shapes";
    spec.batch_decay = decays > 1 && decays == paths;
    spec.calls = spec.batch_decay ? 1 : decays;
    spec.batch = paths / spec.calls;

    spec.has_clock = BufferElementCount(clock) != 0;
    if (!spec.has_clock) return {};
    const auto clock_dims = BufferDims(clock);
    if (static_cast<std::uint64_t>(clock_dims[clock_dims.size() - 1]) != spec.path.length) return "unexpected clock shape";
    const std::uint64_t clocks = BufferElementCount(clock) / spec.path.length;
    spec.batch_clock = clocks != spec.calls;
    if (spec.batch_clock && clocks != paths) return "clock and path have different batch shapes";
    return {};
}

template <bool Cuda>
ffi::Error EwSigImpl(
    [[maybe_unused]] void* stream,
    std::int64_t degree,
    bool time_aug,
    double end_time,
    std::int64_t dyadic_order,
    std::int64_t n_jobs,
    bool keep_rows,
    ffi::AnyBuffer& path,
    ffi::AnyBuffer& decay,
    ffi::AnyBuffer& clock,
    ffi::Result<ffi::AnyBuffer>& out
) {
    EwSpec spec;
    if (auto msg = GetEwSpec(path, decay, clock, degree, time_aug, dyadic_order, n_jobs, keep_rows, spec); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "out", out); !msg.empty()) return InvalidArgument(msg);
    if (auto msg = CheckSigOutputShape(out, spec.path, spec.sig_len, spec.rows); !msg.empty()) return InvalidArgument(msg);
    if (spec.path.batch_size == 0) return ffi::Error::Success();

    return DispatchFloatDtype(BufferElementType(path), [&]<typename T>() -> ffi::Error {
#ifdef PYSIGLIB_JAX_WITH_CUDA
        ScopedCusigStream stream_guard(stream);
#endif
        for (std::uint64_t i = 0; i < spec.calls; ++i) {
            auto call = [&](auto fn, auto... jobs) {
                return fn(
                    BufferData<T>(path) + i * spec.path_stride(),
                    BufferData<T>(decay) + i * spec.decay_stride(time_aug),
                    spec.has_clock ? BufferData<T>(clock) + i * spec.clock_stride() : nullptr,
                    BufferData<T>(out) + i * spec.sig_stride(),
                    spec.batch, spec.path.dimension, spec.path.length, static_cast<std::uint64_t>(degree),
                    spec.block, spec.batch_decay, spec.batch_clock, static_cast<std::uint64_t>(dyadic_order),
                    time_aug, static_cast<T>(end_time), true, keep_rows, jobs...
                );
            };
            if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
                if (const int err = call(SelectFn<T>(ew_sig_cuda_f, ew_sig_cuda_d))) return NativeCallErrorCuda("ew_sig_cuda", err);
#endif
            } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
                if (const int err = call(SelectFn<T>(ew_sig_f, ew_sig_d), static_cast<int>(n_jobs))) return NativeCallErrorCpu("ew_sig", err);
#endif
            }
        }
        return ffi::Error::Success();
    });
}

template <bool Cuda>
ffi::Error EwSigBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t degree,
    bool time_aug,
    double end_time,
    std::int64_t dyadic_order,
    std::int64_t n_jobs,
    bool keep_rows,
    ffi::AnyBuffer& path,
    ffi::AnyBuffer& decay,
    ffi::AnyBuffer& clock,
    ffi::AnyBuffer& sig,
    ffi::AnyBuffer& cotangent,
    ffi::Result<ffi::AnyBuffer>& path_out,
    ffi::Result<ffi::AnyBuffer>& decay_out,
    ffi::Result<ffi::AnyBuffer>& clock_out
) {
    EwSpec spec;
    if (auto msg = GetEwSpec(path, decay, clock, degree, time_aug, dyadic_order, n_jobs, keep_rows, spec); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "sig", sig); !msg.empty()) return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "cotangent", cotangent); !msg.empty()) return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "path_out", path_out); !msg.empty()) return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "decay_out", decay_out); !msg.empty()) return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("path", path, "clock_out", clock_out); !msg.empty()) return InvalidArgument(msg);
    if (auto msg = CheckSigOutputShape(sig, spec.path, spec.sig_len, spec.rows); !msg.empty()) return InvalidArgument(msg);
    if (auto msg = CheckSigOutputShape(cotangent, spec.path, spec.sig_len, spec.rows); !msg.empty()) return InvalidArgument(msg);
    if (auto msg = CheckGradOutputShape(path_out, spec.path); !msg.empty()) return InvalidArgument(msg);
    if (BufferElementCount(decay_out) != BufferElementCount(decay) || BufferElementCount(clock_out) != BufferElementCount(clock))
        return InvalidArgument("unexpected ew_sig backprop output shape");
    if (BufferElementCount(decay) == 0) return ffi::Error::Success();

    return DispatchFloatDtype(BufferElementType(path), [&]<typename T>() -> ffi::Error {
#ifdef PYSIGLIB_JAX_WITH_CUDA
        ScopedCusigStream stream_guard(stream);
#endif
        for (std::uint64_t i = 0; i < spec.calls; ++i) {
            auto call = [&](auto fn, auto... jobs) {
                const std::uint64_t clock_offset = i * spec.clock_stride();
                return fn(
                    BufferData<T>(path) + i * spec.path_stride(),
                    BufferData<T>(decay) + i * spec.decay_stride(time_aug),
                    spec.has_clock ? BufferData<T>(clock) + clock_offset : nullptr,
                    BufferData<T>(path_out) + i * spec.path_stride(),
                    BufferData<T>(decay_out) + i * spec.decay_stride(time_aug),
                    spec.has_clock ? BufferData<T>(clock_out) + clock_offset : nullptr,
                    BufferData<T>(cotangent) + i * spec.sig_stride(),
                    BufferData<T>(sig) + i * spec.sig_stride(),
                    spec.batch, spec.path.dimension, spec.path.length, static_cast<std::uint64_t>(degree),
                    spec.block, spec.batch_decay, spec.batch_clock, static_cast<std::uint64_t>(dyadic_order),
                    time_aug, static_cast<T>(end_time), true, keep_rows, jobs...
                );
            };
            if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
                if (const int err = call(SelectFn<T>(ew_sig_backprop_cuda_f, ew_sig_backprop_cuda_d)))
                    return NativeCallErrorCuda("ew_sig_backprop_cuda", err);
#endif
            } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
                if (const int err = call(SelectFn<T>(ew_sig_backprop_f, ew_sig_backprop_d), static_cast<int>(n_jobs)))
                    return NativeCallErrorCpu("ew_sig_backprop", err);
#endif
            }
        }
        return ffi::Error::Success();
    });
}

#ifdef PYSIGLIB_JAX_WITH_CPU
ffi::Error EwSigCpu(
    std::int64_t degree, bool time_aug, double end_time, std::int64_t dyadic_order, std::int64_t n_jobs, bool keep_rows,
    ffi::AnyBuffer path, ffi::AnyBuffer decay, ffi::AnyBuffer clock, ffi::Result<ffi::AnyBuffer> out
) {
    return EwSigImpl<false>(
        nullptr, degree, time_aug, end_time, dyadic_order, n_jobs, keep_rows, path, decay, clock, out
    );
}

ffi::Error EwSigBackpropCpu(
    std::int64_t degree, bool time_aug, double end_time, std::int64_t dyadic_order, std::int64_t n_jobs, bool keep_rows,
    ffi::AnyBuffer path, ffi::AnyBuffer decay, ffi::AnyBuffer clock, ffi::AnyBuffer sig, ffi::AnyBuffer cotangent,
    ffi::Result<ffi::AnyBuffer> path_out, ffi::Result<ffi::AnyBuffer> decay_out, ffi::Result<ffi::AnyBuffer> clock_out
) {
    return EwSigBackpropImpl<false>(
        nullptr, degree, time_aug, end_time, dyadic_order, n_jobs, keep_rows, path, decay, clock, sig, cotangent,
        path_out, decay_out, clock_out
    );
}
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
ffi::Error EwSigCuda(
    cudaStream_t stream,
    std::int64_t degree, bool time_aug, double end_time, std::int64_t dyadic_order, std::int64_t n_jobs, bool keep_rows,
    ffi::AnyBuffer path, ffi::AnyBuffer decay, ffi::AnyBuffer clock, ffi::Result<ffi::AnyBuffer> out
) {
    return EwSigImpl<true>(
        stream, degree, time_aug, end_time, dyadic_order, n_jobs, keep_rows, path, decay, clock, out
    );
}

ffi::Error EwSigBackpropCuda(
    cudaStream_t stream,
    std::int64_t degree, bool time_aug, double end_time, std::int64_t dyadic_order, std::int64_t n_jobs, bool keep_rows,
    ffi::AnyBuffer path, ffi::AnyBuffer decay, ffi::AnyBuffer clock, ffi::AnyBuffer sig, ffi::AnyBuffer cotangent,
    ffi::Result<ffi::AnyBuffer> path_out, ffi::Result<ffi::AnyBuffer> decay_out, ffi::Result<ffi::AnyBuffer> clock_out
) {
    return EwSigBackpropImpl<true>(
        stream, degree, time_aug, end_time, dyadic_order, n_jobs, keep_rows, path, decay, clock, sig, cotangent,
        path_out, decay_out, clock_out
    );
}
#endif

}  // namespace

#ifdef PYSIGLIB_JAX_WITH_CPU
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibEwSigCpu,
    EwSigCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("degree")
        .Attr<bool>("time_aug")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("dyadic_order")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("stream")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibEwSigBackpropCpu,
    EwSigBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("degree")
        .Attr<bool>("time_aug")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("dyadic_order")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("stream")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibEwSigCuda,
    EwSigCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("degree")
        .Attr<bool>("time_aug")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("dyadic_order")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("stream")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibEwSigBackpropCuda,
    EwSigBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("degree")
        .Attr<bool>("time_aug")
        .Attr<double>("end_time")
        .Attr<std::int64_t>("dyadic_order")
        .Attr<std::int64_t>("n_jobs")
        .Attr<bool>("stream")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);
#endif
