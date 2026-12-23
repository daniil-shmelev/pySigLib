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
struct KernelCpuFns;

template <>
struct KernelCpuFns<float> {
    static constexpr auto sig_kernel = sig_kernel_f;
    static constexpr auto sig_kernel_backprop = sig_kernel_backprop_f;
    static constexpr auto sig_kernel_poly = sig_kernel_poly_f;
    static constexpr auto sig_kernel_poly_backprop = sig_kernel_poly_backprop_f;
    static constexpr auto branched_sig_kernel_poly = branched_sig_kernel_poly_f;
    static constexpr auto branched_sig_kernel_poly_backprop = branched_sig_kernel_poly_backprop_f;
    static constexpr auto branched_sig_kernel = branched_sig_kernel_f;
    static constexpr auto branched_sig_kernel_backprop = branched_sig_kernel_backprop_f;
};

template <>
struct KernelCpuFns<double> {
    static constexpr auto sig_kernel = sig_kernel_d;
    static constexpr auto sig_kernel_backprop = sig_kernel_backprop_d;
    static constexpr auto sig_kernel_poly = sig_kernel_poly_d;
    static constexpr auto sig_kernel_poly_backprop = sig_kernel_poly_backprop_d;
    static constexpr auto branched_sig_kernel_poly = branched_sig_kernel_poly_d;
    static constexpr auto branched_sig_kernel_poly_backprop = branched_sig_kernel_poly_backprop_d;
    static constexpr auto branched_sig_kernel = branched_sig_kernel_d;
    static constexpr auto branched_sig_kernel_backprop = branched_sig_kernel_backprop_d;
};
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
template <typename T>
struct KernelCudaFns;

template <>
struct KernelCudaFns<float> {
    static constexpr auto sig_kernel = sig_kernel_cuda_f;
    static constexpr auto sig_kernel_backprop = sig_kernel_backprop_cuda_f;
    static constexpr auto sig_kernel_poly = sig_kernel_poly_cuda_f;
    static constexpr auto sig_kernel_poly_backprop = sig_kernel_poly_backprop_cuda_f;
    static constexpr auto branched_sig_kernel_poly = branched_sig_kernel_poly_cuda_f;
    static constexpr auto branched_sig_kernel_poly_backprop = branched_sig_kernel_poly_backprop_cuda_f;
    static constexpr auto branched_sig_kernel = branched_sig_kernel_cuda_f;
    static constexpr auto branched_sig_kernel_backprop = branched_sig_kernel_backprop_cuda_f;
};

template <>
struct KernelCudaFns<double> {
    static constexpr auto sig_kernel = sig_kernel_cuda_d;
    static constexpr auto sig_kernel_backprop = sig_kernel_backprop_cuda_d;
    static constexpr auto sig_kernel_poly = sig_kernel_poly_cuda_d;
    static constexpr auto sig_kernel_poly_backprop = sig_kernel_poly_backprop_cuda_d;
    static constexpr auto branched_sig_kernel_poly = branched_sig_kernel_poly_cuda_d;
    static constexpr auto branched_sig_kernel_poly_backprop = branched_sig_kernel_poly_backprop_cuda_d;
    static constexpr auto branched_sig_kernel = branched_sig_kernel_cuda_d;
    static constexpr auto branched_sig_kernel_backprop = branched_sig_kernel_backprop_cuda_d;
};
#endif

// ---------------------------------------------------------------------------
// sig_kernel PDE solver
// gram shape is (L1-1, L2-1) from double-diff; native code expects original lengths.
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error SigKernelPdeImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t dyadic_order_1,
    std::int64_t dyadic_order_2,
    bool return_grid,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& gram,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("gram", gram, "out", out); !msg.empty())
        return InvalidArgument(msg);
    GramSpec spec;
    if (auto msg = GetGramSpec(gram, spec); !msg.empty()) return InvalidArgument(msg);

    const auto length1 = spec.length1 + 1;
    const auto length2 = spec.length2 + 1;

    return DispatchFloatDtype(BufferElementType(gram), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            if (auto msg = SyncCudaStream(stream); !msg.empty()) return InternalError(msg);
            const int err_code = KernelCudaFns<T>::sig_kernel(
                BufferData<T>(gram), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension), length1, length2,
                static_cast<std::uint64_t>(dyadic_order_1),
                static_cast<std::uint64_t>(dyadic_order_2), return_grid
            );
            return err_code ? NativeCallErrorCuda("sig_kernel_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = KernelCpuFns<T>::sig_kernel(
                BufferData<T>(gram), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension), length1, length2,
                static_cast<std::uint64_t>(dyadic_order_1),
                static_cast<std::uint64_t>(dyadic_order_2), return_grid,
                static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("sig_kernel", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error SigKernelPdeBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t dyadic_order_1,
    std::int64_t dyadic_order_2,
    bool return_grid,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& gram,
    ffi::AnyBuffer& derivs,
    ffi::AnyBuffer& k_grid,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("gram", gram, "derivs", derivs); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("gram", gram, "k_grid", k_grid); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("gram", gram, "out", out); !msg.empty())
        return InvalidArgument(msg);

    GramSpec spec;
    if (auto msg = GetGramSpec(gram, spec); !msg.empty()) return InvalidArgument(msg);

    const auto length1 = spec.length1 + 1;
    const auto length2 = spec.length2 + 1;

    return DispatchFloatDtype(BufferElementType(gram), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            if (auto msg = SyncCudaStream(stream); !msg.empty()) return InternalError(msg);
            const int err_code = KernelCudaFns<T>::sig_kernel_backprop(
                BufferData<T>(gram), BufferData<T>(out),
                BufferData<T>(derivs), BufferData<T>(k_grid),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension), length1, length2,
                static_cast<std::uint64_t>(dyadic_order_1),
                static_cast<std::uint64_t>(dyadic_order_2), return_grid
            );
            return err_code ? NativeCallErrorCuda("sig_kernel_backprop_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = KernelCpuFns<T>::sig_kernel_backprop(
                BufferData<T>(gram), BufferData<T>(out),
                BufferData<T>(derivs), BufferData<T>(k_grid),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension), length1, length2,
                static_cast<std::uint64_t>(dyadic_order_1),
                static_cast<std::uint64_t>(dyadic_order_2), return_grid,
                static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("sig_kernel_backprop", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

// ---------------------------------------------------------------------------
// sig_kernel polynomial PDE solver
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error SigKernelPolyPdeImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t order,
    bool return_grid,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& gram,
    ffi::Result<ffi::AnyBuffer>& out,
    ffi::Result<ffi::AnyBuffer>& state
) {
    if (auto msg = ValidateSameFloatDtype("gram", gram, "out", out); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("gram", gram, "state", state); !msg.empty())
        return InvalidArgument(msg);

    GramSpec spec;
    if (auto msg = GetGramSpec(gram, spec); !msg.empty()) return InvalidArgument(msg);

    const auto length1 = spec.length1 + 1;
    const auto length2 = spec.length2 + 1;

    return DispatchFloatDtype(BufferElementType(gram), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            if (auto msg = SyncCudaStream(stream); !msg.empty()) return InternalError(msg);
            const int err_code = KernelCudaFns<T>::sig_kernel_poly(
                BufferData<T>(gram), BufferData<T>(out), BufferData<T>(state),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension), length1, length2,
                static_cast<std::uint64_t>(order), return_grid
            );
            return err_code ? NativeCallErrorCuda("sig_kernel_poly_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = KernelCpuFns<T>::sig_kernel_poly(
                BufferData<T>(gram), BufferData<T>(out), BufferData<T>(state),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension), length1, length2,
                static_cast<std::uint64_t>(order), return_grid, static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("sig_kernel_poly", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error SigKernelPolyPdeBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t order,
    bool return_grid,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& gram,
    ffi::AnyBuffer& derivs,
    ffi::AnyBuffer& state,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("gram", gram, "derivs", derivs); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("gram", gram, "state", state); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("gram", gram, "out", out); !msg.empty())
        return InvalidArgument(msg);

    GramSpec spec;
    if (auto msg = GetGramSpec(gram, spec); !msg.empty()) return InvalidArgument(msg);

    const auto length1 = spec.length1 + 1;
    const auto length2 = spec.length2 + 1;

    return DispatchFloatDtype(BufferElementType(gram), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            if (auto msg = SyncCudaStream(stream); !msg.empty()) return InternalError(msg);
            const int err_code = KernelCudaFns<T>::sig_kernel_poly_backprop(
                BufferData<T>(gram), BufferData<T>(out), BufferData<T>(derivs),
                BufferData<T>(state), spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension), length1, length2,
                static_cast<std::uint64_t>(order), return_grid
            );
            return err_code ? NativeCallErrorCuda("sig_kernel_poly_backprop_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = KernelCpuFns<T>::sig_kernel_poly_backprop(
                BufferData<T>(gram), BufferData<T>(out), BufferData<T>(derivs),
                BufferData<T>(state), spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension), length1, length2,
                static_cast<std::uint64_t>(order), return_grid, static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("sig_kernel_poly_backprop", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

// ---------------------------------------------------------------------------
// branched_sig_kernel polynomial PDE solver
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error BranchedSigKernelPolyPdeImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t depth,
    std::int64_t order,
    bool return_grid,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& gram,
    ffi::Result<ffi::AnyBuffer>& out,
    ffi::Result<ffi::AnyBuffer>& state
) {
    if (auto msg = ValidateSameFloatDtype("gram", gram, "out", out); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("gram", gram, "state", state); !msg.empty())
        return InvalidArgument(msg);

    GramSpec spec;
    if (auto msg = GetGramSpec(gram, spec); !msg.empty()) return InvalidArgument(msg);

    const auto length1 = spec.length1 + 1;
    const auto length2 = spec.length2 + 1;

    return DispatchFloatDtype(BufferElementType(gram), [&]<typename T>() -> ffi::Error {
        T* state_ptr = BufferElementCount(state) == 0 ? nullptr : BufferData<T>(state);
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            if (auto msg = SyncCudaStream(stream); !msg.empty()) return InternalError(msg);
            const int err_code = KernelCudaFns<T>::branched_sig_kernel_poly(
                BufferData<T>(gram), BufferData<T>(out), state_ptr,
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension), length1, length2,
                static_cast<std::uint64_t>(depth), static_cast<std::uint64_t>(order),
                return_grid
            );
            return err_code ? NativeCallErrorCuda("branched_sig_kernel_poly_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = KernelCpuFns<T>::branched_sig_kernel_poly(
                BufferData<T>(gram), BufferData<T>(out), state_ptr,
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension), length1, length2,
                static_cast<std::uint64_t>(depth), static_cast<std::uint64_t>(order),
                return_grid, static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("branched_sig_kernel_poly", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error BranchedSigKernelPolyPdeBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t depth,
    std::int64_t order,
    bool return_grid,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& gram,
    ffi::AnyBuffer& derivs,
    ffi::AnyBuffer& state,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("gram", gram, "derivs", derivs); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("gram", gram, "state", state); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("gram", gram, "out", out); !msg.empty())
        return InvalidArgument(msg);

    GramSpec spec;
    if (auto msg = GetGramSpec(gram, spec); !msg.empty()) return InvalidArgument(msg);

    const auto length1 = spec.length1 + 1;
    const auto length2 = spec.length2 + 1;

    return DispatchFloatDtype(BufferElementType(gram), [&]<typename T>() -> ffi::Error {
        const T* state_ptr = BufferElementCount(state) == 0 ? nullptr : BufferData<T>(state);
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            if (auto msg = SyncCudaStream(stream); !msg.empty()) return InternalError(msg);
            const int err_code = KernelCudaFns<T>::branched_sig_kernel_poly_backprop(
                BufferData<T>(gram), BufferData<T>(out), BufferData<T>(derivs),
                state_ptr, spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension), length1, length2,
                static_cast<std::uint64_t>(depth), static_cast<std::uint64_t>(order),
                return_grid
            );
            return err_code ? NativeCallErrorCuda("branched_sig_kernel_poly_backprop_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = KernelCpuFns<T>::branched_sig_kernel_poly_backprop(
                BufferData<T>(gram), BufferData<T>(out), BufferData<T>(derivs),
                state_ptr, spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension), length1, length2,
                static_cast<std::uint64_t>(depth), static_cast<std::uint64_t>(order),
                return_grid, static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("branched_sig_kernel_poly_backprop", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

// ---------------------------------------------------------------------------
// branched_sig_kernel PDE solver
// ---------------------------------------------------------------------------

template <bool Cuda>
ffi::Error BranchedSigKernelPdeImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t depth,
    std::int64_t dyadic_order_1,
    std::int64_t dyadic_order_2,
    bool return_grid,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& gram,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("gram", gram, "out", out); !msg.empty())
        return InvalidArgument(msg);

    GramSpec spec;
    if (auto msg = GetGramSpec(gram, spec); !msg.empty()) return InvalidArgument(msg);

    const auto length1 = spec.length1 + 1;
    const auto length2 = spec.length2 + 1;

    return DispatchFloatDtype(BufferElementType(gram), [&]<typename T>() -> ffi::Error {
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            if (auto msg = SyncCudaStream(stream); !msg.empty()) return InternalError(msg);
            const int err_code = KernelCudaFns<T>::branched_sig_kernel(
                BufferData<T>(gram), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension), length1, length2,
                static_cast<std::uint64_t>(depth),
                static_cast<std::uint64_t>(dyadic_order_1),
                static_cast<std::uint64_t>(dyadic_order_2), return_grid
            );
            return err_code ? NativeCallErrorCuda("branched_sig_kernel_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = KernelCpuFns<T>::branched_sig_kernel(
                BufferData<T>(gram), BufferData<T>(out),
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension), length1, length2,
                static_cast<std::uint64_t>(depth),
                static_cast<std::uint64_t>(dyadic_order_1),
                static_cast<std::uint64_t>(dyadic_order_2), return_grid,
                static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("branched_sig_kernel", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CPU FFI support is not enabled");
#endif
        }
    });
}

template <bool Cuda>
ffi::Error BranchedSigKernelPdeBackpropImpl(
    [[maybe_unused]] void* stream,
    std::int64_t dimension,
    std::int64_t depth,
    std::int64_t dyadic_order_1,
    std::int64_t dyadic_order_2,
    bool return_grid,
    [[maybe_unused]] std::int64_t n_jobs,
    ffi::AnyBuffer& gram,
    ffi::AnyBuffer& derivs,
    ffi::AnyBuffer& k_stack,
    ffi::Result<ffi::AnyBuffer>& out
) {
    if (auto msg = ValidateSameFloatDtype("gram", gram, "derivs", derivs); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("gram", gram, "k_stack", k_stack); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("gram", gram, "out", out); !msg.empty())
        return InvalidArgument(msg);

    GramSpec spec;
    if (auto msg = GetGramSpec(gram, spec); !msg.empty()) return InvalidArgument(msg);

    const auto length1 = spec.length1 + 1;
    const auto length2 = spec.length2 + 1;

    return DispatchFloatDtype(BufferElementType(gram), [&]<typename T>() -> ffi::Error {
        const T* stack_ptr = BufferElementCount(k_stack) == 0 ? nullptr : BufferData<T>(k_stack);
        if constexpr (Cuda) {
#ifdef PYSIGLIB_JAX_WITH_CUDA
            if (auto msg = SyncCudaStream(stream); !msg.empty()) return InternalError(msg);
            const int err_code = KernelCudaFns<T>::branched_sig_kernel_backprop(
                BufferData<T>(gram), BufferData<T>(out),
                BufferData<T>(derivs), stack_ptr,
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension), length1, length2,
                static_cast<std::uint64_t>(depth),
                static_cast<std::uint64_t>(dyadic_order_1),
                static_cast<std::uint64_t>(dyadic_order_2), return_grid
            );
            return err_code ? NativeCallErrorCuda("branched_sig_kernel_backprop_cuda", err_code)
                            : ffi::Error::Success();
#else
            return InternalError("CUDA FFI support is not enabled");
#endif
        } else {
#ifdef PYSIGLIB_JAX_WITH_CPU
            const int err_code = KernelCpuFns<T>::branched_sig_kernel_backprop(
                BufferData<T>(gram), BufferData<T>(out),
                BufferData<T>(derivs), stack_ptr,
                spec.is_batch ? spec.batch_size : 1,
                static_cast<std::uint64_t>(dimension), length1, length2,
                static_cast<std::uint64_t>(depth),
                static_cast<std::uint64_t>(dyadic_order_1),
                static_cast<std::uint64_t>(dyadic_order_2), return_grid,
                static_cast<int>(n_jobs)
            );
            return err_code ? NativeCallErrorCpu("branched_sig_kernel_backprop", err_code)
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
ffi::Error SigKernelPdeCpu(
    std::int64_t dimension, std::int64_t dyadic_order_1, std::int64_t dyadic_order_2,
    bool return_grid, std::int64_t n_jobs,
    ffi::AnyBuffer gram, ffi::Result<ffi::AnyBuffer> out
) {
    return SigKernelPdeImpl<false>(
        nullptr, dimension, dyadic_order_1, dyadic_order_2, return_grid, n_jobs, gram, out
    );
}

ffi::Error SigKernelPdeBackpropCpu(
    std::int64_t dimension, std::int64_t dyadic_order_1, std::int64_t dyadic_order_2,
    bool return_grid, std::int64_t n_jobs,
    ffi::AnyBuffer gram, ffi::AnyBuffer derivs, ffi::AnyBuffer k_grid,
    ffi::Result<ffi::AnyBuffer> out
) {
    return SigKernelPdeBackpropImpl<false>(
        nullptr, dimension, dyadic_order_1, dyadic_order_2, return_grid, n_jobs,
        gram, derivs, k_grid, out
    );
}

ffi::Error SigKernelPolyPdeCpu(
    std::int64_t dimension, std::int64_t order, bool return_grid,
    std::int64_t n_jobs, ffi::AnyBuffer gram,
    ffi::Result<ffi::AnyBuffer> out, ffi::Result<ffi::AnyBuffer> state
) {
    return SigKernelPolyPdeImpl<false>(
        nullptr, dimension, order, return_grid, n_jobs, gram, out, state
    );
}

ffi::Error SigKernelPolyPdeBackpropCpu(
    std::int64_t dimension, std::int64_t order, bool return_grid,
    std::int64_t n_jobs, ffi::AnyBuffer gram, ffi::AnyBuffer derivs,
    ffi::AnyBuffer state, ffi::Result<ffi::AnyBuffer> out
) {
    return SigKernelPolyPdeBackpropImpl<false>(
        nullptr, dimension, order, return_grid, n_jobs, gram, derivs, state, out
    );
}

ffi::Error BranchedSigKernelPolyPdeCpu(
    std::int64_t dimension, std::int64_t depth, std::int64_t order, bool return_grid,
    std::int64_t n_jobs, ffi::AnyBuffer gram,
    ffi::Result<ffi::AnyBuffer> out, ffi::Result<ffi::AnyBuffer> state
) {
    return BranchedSigKernelPolyPdeImpl<false>(
        nullptr, dimension, depth, order, return_grid, n_jobs, gram, out, state
    );
}

ffi::Error BranchedSigKernelPolyPdeBackpropCpu(
    std::int64_t dimension, std::int64_t depth, std::int64_t order, bool return_grid,
    std::int64_t n_jobs, ffi::AnyBuffer gram, ffi::AnyBuffer derivs,
    ffi::AnyBuffer state, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigKernelPolyPdeBackpropImpl<false>(
        nullptr, dimension, depth, order, return_grid, n_jobs, gram, derivs, state, out
    );
}

ffi::Error BranchedSigKernelPdeCpu(
    std::int64_t dimension, std::int64_t depth,
    std::int64_t dyadic_order_1, std::int64_t dyadic_order_2,
    bool return_grid, std::int64_t n_jobs,
    ffi::AnyBuffer gram, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigKernelPdeImpl<false>(
        nullptr, dimension, depth, dyadic_order_1, dyadic_order_2, return_grid, n_jobs, gram, out
    );
}

ffi::Error BranchedSigKernelPdeBackpropCpu(
    std::int64_t dimension, std::int64_t depth,
    std::int64_t dyadic_order_1, std::int64_t dyadic_order_2,
    bool return_grid, std::int64_t n_jobs,
    ffi::AnyBuffer gram, ffi::AnyBuffer derivs, ffi::AnyBuffer k_stack,
    ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigKernelPdeBackpropImpl<false>(
        nullptr, dimension, depth, dyadic_order_1, dyadic_order_2, return_grid, n_jobs,
        gram, derivs, k_stack, out
    );
}
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
ffi::Error SigKernelPdeCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t dyadic_order_1, std::int64_t dyadic_order_2,
    bool return_grid, std::int64_t n_jobs,
    ffi::AnyBuffer gram, ffi::Result<ffi::AnyBuffer> out
) {
    return SigKernelPdeImpl<true>(
        stream, dimension, dyadic_order_1, dyadic_order_2, return_grid, n_jobs, gram, out
    );
}

ffi::Error SigKernelPdeBackpropCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t dyadic_order_1, std::int64_t dyadic_order_2,
    bool return_grid, std::int64_t n_jobs,
    ffi::AnyBuffer gram, ffi::AnyBuffer derivs, ffi::AnyBuffer k_grid,
    ffi::Result<ffi::AnyBuffer> out
) {
    return SigKernelPdeBackpropImpl<true>(
        stream, dimension, dyadic_order_1, dyadic_order_2, return_grid, n_jobs,
        gram, derivs, k_grid, out
    );
}

ffi::Error SigKernelPolyPdeCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t order, bool return_grid,
    std::int64_t n_jobs, ffi::AnyBuffer gram,
    ffi::Result<ffi::AnyBuffer> out, ffi::Result<ffi::AnyBuffer> state
) {
    return SigKernelPolyPdeImpl<true>(
        stream, dimension, order, return_grid, n_jobs, gram, out, state
    );
}

ffi::Error SigKernelPolyPdeBackpropCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t order, bool return_grid,
    std::int64_t n_jobs, ffi::AnyBuffer gram, ffi::AnyBuffer derivs,
    ffi::AnyBuffer state, ffi::Result<ffi::AnyBuffer> out
) {
    return SigKernelPolyPdeBackpropImpl<true>(
        stream, dimension, order, return_grid, n_jobs, gram, derivs, state, out
    );
}

ffi::Error BranchedSigKernelPolyPdeCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t depth, std::int64_t order, bool return_grid,
    std::int64_t n_jobs, ffi::AnyBuffer gram,
    ffi::Result<ffi::AnyBuffer> out, ffi::Result<ffi::AnyBuffer> state
) {
    return BranchedSigKernelPolyPdeImpl<true>(
        stream, dimension, depth, order, return_grid, n_jobs, gram, out, state
    );
}

ffi::Error BranchedSigKernelPolyPdeBackpropCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t depth, std::int64_t order, bool return_grid,
    std::int64_t n_jobs, ffi::AnyBuffer gram, ffi::AnyBuffer derivs,
    ffi::AnyBuffer state, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigKernelPolyPdeBackpropImpl<true>(
        stream, dimension, depth, order, return_grid, n_jobs, gram, derivs, state, out
    );
}

ffi::Error BranchedSigKernelPdeCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t depth,
    std::int64_t dyadic_order_1, std::int64_t dyadic_order_2,
    bool return_grid, std::int64_t n_jobs,
    ffi::AnyBuffer gram, ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigKernelPdeImpl<true>(
        stream, dimension, depth, dyadic_order_1, dyadic_order_2, return_grid, n_jobs, gram, out
    );
}

ffi::Error BranchedSigKernelPdeBackpropCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t depth,
    std::int64_t dyadic_order_1, std::int64_t dyadic_order_2,
    bool return_grid, std::int64_t n_jobs,
    ffi::AnyBuffer gram, ffi::AnyBuffer derivs, ffi::AnyBuffer k_stack,
    ffi::Result<ffi::AnyBuffer> out
) {
    return BranchedSigKernelPdeBackpropImpl<true>(
        stream, dimension, depth, dyadic_order_1, dyadic_order_2, return_grid, n_jobs,
        gram, derivs, k_stack, out
    );
}
#endif

}  // namespace

namespace ffi = xla::ffi;

#ifdef PYSIGLIB_JAX_WITH_CPU
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigKernelPdeCpu,
    SigKernelPdeCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("dyadic_order_1")
        .Attr<std::int64_t>("dyadic_order_2")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigKernelPdeBackpropCpu,
    SigKernelPdeBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("dyadic_order_1")
        .Attr<std::int64_t>("dyadic_order_2")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigKernelPolyPdeCpu,
    SigKernelPolyPdeCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("order")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPolyPdeCpu,
    BranchedSigKernelPolyPdeCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("depth")
        .Attr<std::int64_t>("order")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigKernelPolyPdeBackpropCpu,
    SigKernelPolyPdeBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("order")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPolyPdeBackpropCpu,
    BranchedSigKernelPolyPdeBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("depth")
        .Attr<std::int64_t>("order")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPdeCpu,
    BranchedSigKernelPdeCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("depth")
        .Attr<std::int64_t>("dyadic_order_1")
        .Attr<std::int64_t>("dyadic_order_2")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPdeBackpropCpu,
    BranchedSigKernelPdeBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("depth")
        .Attr<std::int64_t>("dyadic_order_1")
        .Attr<std::int64_t>("dyadic_order_2")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigKernelPdeCuda,
    SigKernelPdeCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("dyadic_order_1")
        .Attr<std::int64_t>("dyadic_order_2")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigKernelPdeBackpropCuda,
    SigKernelPdeBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("dyadic_order_1")
        .Attr<std::int64_t>("dyadic_order_2")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigKernelPolyPdeCuda,
    SigKernelPolyPdeCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("order")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPolyPdeCuda,
    BranchedSigKernelPolyPdeCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("depth")
        .Attr<std::int64_t>("order")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibSigKernelPolyPdeBackpropCuda,
    SigKernelPolyPdeBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("order")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPolyPdeBackpropCuda,
    BranchedSigKernelPolyPdeBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("depth")
        .Attr<std::int64_t>("order")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPdeCuda,
    BranchedSigKernelPdeCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("depth")
        .Attr<std::int64_t>("dyadic_order_1")
        .Attr<std::int64_t>("dyadic_order_2")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPdeBackpropCuda,
    BranchedSigKernelPdeBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("depth")
        .Attr<std::int64_t>("dyadic_order_1")
        .Attr<std::int64_t>("dyadic_order_2")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);
#endif
