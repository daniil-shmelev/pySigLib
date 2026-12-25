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

#include <algorithm>
#include <climits>
#include <cstddef>
#include <vector>

namespace {

using namespace pysiglib_ffi;

// ---------------------------------------------------------------------------
// Native functions. Every call ends with n_jobs on the CPU, and uses the
// active CUDA stream via ScopedCusigStream on CUDA.
// ---------------------------------------------------------------------------

#define PYSIGLIB_POLY_FUNCTIONS(SUFFIX)                                                             \
    static constexpr auto scale = branched_sig_kernel_polynomial_scale##SUFFIX;                     \
    static constexpr auto kernel = branched_sig_kernel_polynomial##SUFFIX;                          \
    static constexpr auto kernel_backprop = branched_sig_kernel_polynomial_backprop##SUFFIX;        \
    static constexpr auto corrected_scale = branched_sig_kernel_polynomial_corrected_scale##SUFFIX; \
    static constexpr auto corrected = branched_sig_kernel_polynomial_corrected##SUFFIX;             \
    static constexpr auto corrected_backprop = branched_sig_kernel_polynomial_corrected_backprop##SUFFIX;

#ifdef PYSIGLIB_JAX_WITH_CPU
template <typename T>
struct PolyCpuFns;
template <>
struct PolyCpuFns<float> { PYSIGLIB_POLY_FUNCTIONS(_f) };
template <>
struct PolyCpuFns<double> { PYSIGLIB_POLY_FUNCTIONS(_d) };

struct Cpu {
    template <typename T>
    using Fns = PolyCpuFns<T>;
    using Context = int;
    template <typename Fn, typename... Args>
    static ffi::Error Call(const char* name, Context n_jobs, Fn fn, Args&&... args) {
        const int err_code = fn(std::forward<Args>(args)..., n_jobs);
        return err_code ? NativeCallErrorCpu(name, err_code) : ffi::Error::Success();
    }
};
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
template <typename T>
struct PolyCudaFns;
template <>
struct PolyCudaFns<float> { PYSIGLIB_POLY_FUNCTIONS(_cuda_f) };
template <>
struct PolyCudaFns<double> { PYSIGLIB_POLY_FUNCTIONS(_cuda_d) };

struct Cuda {
    template <typename T>
    using Fns = PolyCudaFns<T>;
    using Context = cudaStream_t;
    template <typename Fn, typename... Args>
    static ffi::Error Call(const char* name, Context stream, Fn fn, Args&&... args) {
        ScopedCusigStream stream_guard(stream);
        const int err_code = fn(std::forward<Args>(args)...);
        return err_code ? NativeCallErrorCuda(name, err_code) : ffi::Error::Success();
    }
};
#endif

#undef PYSIGLIB_POLY_FUNCTIONS

std::string ValidateJobs(std::int64_t n_jobs) {
    return n_jobs == -1 || (n_jobs > 0 && n_jobs <= INT_MAX) ? "" : "n_jobs must be -1 or a positive int32";
}

// ---------------------------------------------------------------------------
// Kernel without corrections, from scaled increments
// ---------------------------------------------------------------------------

enum class PolyShape { Fit, Increments, Vertices, Terminal, OptionalVertices };

template <typename BufferT>
std::string ValidatePolyBuffer(const char* name, ffi::AnyBuffer& gram, BufferT& buffer, PolyShape shape) {
    if (auto msg = ValidateSameFloatDtype("gram", gram, name, buffer); !msg.empty()) return msg;
    const auto input = BufferDims(gram), actual = BufferDims(buffer);
    if (input.size() < 2) return "gram must have at least rank 2";
    // vmap prepends batch dimensions to the empty state of a call without gradients.
    if (shape == PolyShape::OptionalVertices && std::find(actual.begin(), actual.end(), 0) != actual.end()) return {};
    std::vector<std::int64_t> expected(input.begin(), input.end());
    if (shape == PolyShape::Terminal) {
        expected.resize(expected.size() - 2);
    } else if (shape == PolyShape::Fit) {
        if (expected.back() != expected[expected.size() - 2]) return "self increments must be square";
        expected.pop_back();
        expected.back() = 2;
    } else if (shape != PolyShape::Increments) {
        for (std::size_t i = expected.size() - 2; i < expected.size(); ++i) ++expected[i];
    }
    if (actual.size() != expected.size() || !std::equal(actual.begin(), actual.end(), expected.begin()))
        return std::string(name) + " has an invalid shape for the branched polynomial kernel";
    return {};
}

template <typename Backend>
ffi::Error BranchedSigKernelPolyScaleImpl(
    typename Backend::Context context, ffi::AnyBuffer& gram, ffi::Result<ffi::AnyBuffer>& fit
) {
    if (auto msg = ValidatePolyBuffer("fit", gram, fit, PolyShape::Fit); !msg.empty()) return InvalidArgument(msg);
    GramSpec spec;
    if (auto msg = GetGramSpec(gram, spec); !msg.empty()) return InvalidArgument(msg);
    return DispatchFloatDtype(BufferElementType(gram), [&]<typename T>() -> ffi::Error {
        return Backend::Call("branched_sig_kernel_polynomial_scale", context, Backend::template Fns<T>::scale,
            BufferData<T>(gram), BufferData<T>(fit), spec.batch_size, spec.length1);
    });
}

template <typename Backend>
ffi::Error BranchedSigKernelPolyPdeImpl(
    typename Backend::Context context, std::int64_t dimension, bool return_grid,
    ffi::AnyBuffer& gram, ffi::Result<ffi::AnyBuffer>& out, ffi::Result<ffi::AnyBuffer>& state
) {
    if (dimension <= 0) return InvalidArgument("dimension must be positive");
    const auto shape = return_grid ? PolyShape::Vertices : PolyShape::Terminal;
    if (auto msg = ValidatePolyBuffer("out", gram, out, shape); !msg.empty()) return InvalidArgument(msg);
    if (auto msg = ValidatePolyBuffer("state", gram, state, PolyShape::OptionalVertices); !msg.empty())
        return InvalidArgument(msg);
    GramSpec spec;
    if (auto msg = GetGramSpec(gram, spec); !msg.empty()) return InvalidArgument(msg);
    return DispatchFloatDtype(BufferElementType(gram), [&]<typename T>() -> ffi::Error {
        T* state_ptr = BufferElementCount(state) == 0 ? nullptr : BufferData<T>(state);
        return Backend::Call("branched_sig_kernel_polynomial", context, Backend::template Fns<T>::kernel,
            BufferData<T>(gram), BufferData<T>(out), state_ptr, spec.batch_size,
            static_cast<std::uint64_t>(dimension), spec.length1 + 1, spec.length2 + 1, return_grid);
    });
}

template <typename Backend>
ffi::Error BranchedSigKernelPolyPdeBackpropImpl(
    typename Backend::Context context, std::int64_t dimension, bool return_grid,
    ffi::AnyBuffer& gram, ffi::AnyBuffer& derivs, ffi::AnyBuffer& state, ffi::Result<ffi::AnyBuffer>& out
) {
    if (dimension <= 0) return InvalidArgument("dimension must be positive");
    const auto shape = return_grid ? PolyShape::Vertices : PolyShape::Terminal;
    if (auto msg = ValidatePolyBuffer("out", gram, out, PolyShape::Increments); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidatePolyBuffer("derivs", gram, derivs, shape); !msg.empty()) return InvalidArgument(msg);
    if (auto msg = ValidatePolyBuffer("state", gram, state, PolyShape::OptionalVertices); !msg.empty())
        return InvalidArgument(msg);
    GramSpec spec;
    if (auto msg = GetGramSpec(gram, spec); !msg.empty()) return InvalidArgument(msg);
    return DispatchFloatDtype(BufferElementType(gram), [&]<typename T>() -> ffi::Error {
        const T* state_ptr = BufferElementCount(state) == 0 ? nullptr : BufferData<T>(state);
        return Backend::Call("branched_sig_kernel_polynomial_backprop", context, Backend::template Fns<T>::kernel_backprop,
            BufferData<T>(gram), BufferData<T>(out), BufferData<T>(derivs), state_ptr, spec.batch_size,
            static_cast<std::uint64_t>(dimension), spec.length1 + 1, spec.length2 + 1, return_grid);
    });
}

// ---------------------------------------------------------------------------
// Kernel with corrections, from scaled generators
// ---------------------------------------------------------------------------

struct CorrectedSpec {
    std::uint64_t batch = 1, dim = 0, levels = 0, segments1 = 0, segments2 = 0, order = 0;
    bool grid = false;

    std::uint64_t output() const { return batch * (grid ? (segments1 + 1) * (segments2 + 1) : 1); }
};

std::string GetCorrectedSpec(
    ffi::AnyBuffer& gen1, ffi::AnyBuffer& gen2, std::int64_t dimension, std::int64_t levels,
    std::int64_t order, bool return_grid, CorrectedSpec& spec
) {
    if (dimension <= 0 || levels <= 0 || order < 0) return "invalid corrected kernel attributes";
    if (auto msg = ValidateSameFloatDtype("gen1", gen1, "gen2", gen2); !msg.empty()) return msg;
    const auto dims1 = BufferDims(gen1), dims2 = BufferDims(gen2);
    if (dims1.size() < 2 || dims1.size() != dims2.size()) return "generators must have equal rank of at least 2";
    for (std::size_t i = 0; i + 2 < dims1.size(); ++i) {
        if (dims1[i] != dims2[i]) return "generators must have equal batch dimensions";
        spec.batch *= static_cast<std::uint64_t>(dims1[i]);
    }
    if (dims2.back() != dims1.back()) return "generators must have equal width";
    const auto width = static_cast<std::uint64_t>(dims1.back());
    std::uint64_t count = 1, total = 0;
    for (std::int64_t k = 0; k < levels && total <= width; ++k) {
        count *= static_cast<std::uint64_t>(dimension);
        total += count;
    }
    if (total != width) return "generator width does not match its levels";
    spec.dim = static_cast<std::uint64_t>(dimension);
    spec.levels = static_cast<std::uint64_t>(levels);
    spec.segments1 = static_cast<std::uint64_t>(dims1[dims1.size() - 2]);
    spec.segments2 = static_cast<std::uint64_t>(dims2[dims2.size() - 2]);
    spec.order = static_cast<std::uint64_t>(order);
    spec.grid = return_grid;
    return {};
}

template <typename Backend>
ffi::Error BranchedSigKernelPolyCorrectedScaleImpl(
    typename Backend::Context context, std::int64_t dimension, std::int64_t levels, std::int64_t order,
    ffi::AnyBuffer& gen, ffi::Result<ffi::AnyBuffer>& fit
) {
    CorrectedSpec s;
    if (auto msg = GetCorrectedSpec(gen, gen, dimension, levels, order, false, s); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("gen", gen, "fit", fit); !msg.empty()) return InvalidArgument(msg);
    if (BufferElementCount(fit) != 2 * s.batch) return InvalidArgument("unexpected scale output shape");
    return DispatchFloatDtype(BufferElementType(gen), [&]<typename T>() -> ffi::Error {
        return Backend::Call("branched_sig_kernel_polynomial_corrected_scale", context, Backend::template Fns<T>::corrected_scale,
            BufferData<T>(gen), BufferData<T>(fit), s.batch, s.segments1, s.dim, s.levels, s.order);
    });
}

template <typename Backend>
ffi::Error BranchedSigKernelPolyCorrectedImpl(
    typename Backend::Context context, std::int64_t dimension, std::int64_t levels, std::int64_t order,
    bool return_grid, ffi::AnyBuffer& gen1, ffi::AnyBuffer& gen2, ffi::Result<ffi::AnyBuffer>& out
) {
    CorrectedSpec s;
    if (auto msg = GetCorrectedSpec(gen1, gen2, dimension, levels, order, return_grid, s); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("gen1", gen1, "out", out); !msg.empty()) return InvalidArgument(msg);
    if (BufferElementCount(out) != s.output()) return InvalidArgument("unexpected corrected kernel output shape");
    return DispatchFloatDtype(BufferElementType(gen1), [&]<typename T>() -> ffi::Error {
        return Backend::Call("branched_sig_kernel_polynomial_corrected", context, Backend::template Fns<T>::corrected,
            BufferData<T>(gen1), BufferData<T>(gen2), BufferData<T>(out), s.batch, s.dim, s.levels,
            s.segments1, s.segments2, s.order, s.grid);
    });
}

template <typename Backend>
ffi::Error BranchedSigKernelPolyCorrectedBackpropImpl(
    typename Backend::Context context, std::int64_t dimension, std::int64_t levels, std::int64_t order,
    bool return_grid, ffi::AnyBuffer& gen1, ffi::AnyBuffer& gen2, ffi::AnyBuffer& derivs,
    ffi::Result<ffi::AnyBuffer>& grad1, ffi::Result<ffi::AnyBuffer>& grad2,
    ffi::Result<ffi::AnyBuffer>& pull1, ffi::Result<ffi::AnyBuffer>& pull2
) {
    CorrectedSpec s;
    if (auto msg = GetCorrectedSpec(gen1, gen2, dimension, levels, order, return_grid, s); !msg.empty())
        return InvalidArgument(msg);
    if (auto msg = ValidateSameFloatDtype("gen1", gen1, "derivs", derivs); !msg.empty()) return InvalidArgument(msg);
    if (BufferElementCount(derivs) != s.output()
        || BufferElementCount(grad1) != s.batch * s.segments1 * s.dim
        || BufferElementCount(grad2) != s.batch * s.segments2 * s.dim
        || BufferElementCount(pull1) != s.batch || BufferElementCount(pull2) != s.batch)
        return InvalidArgument("unexpected corrected kernel backprop shape");
    return DispatchFloatDtype(BufferElementType(gen1), [&]<typename T>() -> ffi::Error {
        return Backend::Call("branched_sig_kernel_polynomial_corrected_backprop", context, Backend::template Fns<T>::corrected_backprop,
            BufferData<T>(gen1), BufferData<T>(gen2), BufferData<T>(derivs), BufferData<T>(grad1),
            BufferData<T>(grad2), BufferData<T>(pull1), BufferData<T>(pull2), s.batch, s.dim, s.levels,
            s.segments1, s.segments2, s.order, s.grid);
    });
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

#ifdef PYSIGLIB_JAX_WITH_CPU
ffi::Error BranchedSigKernelPolyScaleCpu(
    std::int64_t n_jobs,
    ffi::AnyBuffer gram,
    ffi::Result<ffi::AnyBuffer> fit
) {
    if (auto msg = ValidateJobs(n_jobs); !msg.empty()) return InvalidArgument(msg);
    return BranchedSigKernelPolyScaleImpl<Cpu>(
        static_cast<int>(n_jobs),
        gram, fit
    );
}

ffi::Error BranchedSigKernelPolyPdeCpu(
    std::int64_t dimension, bool return_grid, std::int64_t n_jobs,
    ffi::AnyBuffer gram,
    ffi::Result<ffi::AnyBuffer> out, ffi::Result<ffi::AnyBuffer> state
) {
    if (auto msg = ValidateJobs(n_jobs); !msg.empty()) return InvalidArgument(msg);
    return BranchedSigKernelPolyPdeImpl<Cpu>(
        static_cast<int>(n_jobs), dimension, return_grid,
        gram, out, state
    );
}

ffi::Error BranchedSigKernelPolyPdeBackpropCpu(
    std::int64_t dimension, bool return_grid, std::int64_t n_jobs,
    ffi::AnyBuffer gram, ffi::AnyBuffer derivs, ffi::AnyBuffer state,
    ffi::Result<ffi::AnyBuffer> out
) {
    if (auto msg = ValidateJobs(n_jobs); !msg.empty()) return InvalidArgument(msg);
    return BranchedSigKernelPolyPdeBackpropImpl<Cpu>(
        static_cast<int>(n_jobs), dimension, return_grid,
        gram, derivs, state, out
    );
}

ffi::Error BranchedSigKernelPolyCorrectedScaleCpu(
    std::int64_t dimension, std::int64_t levels, std::int64_t order, std::int64_t n_jobs,
    ffi::AnyBuffer gen,
    ffi::Result<ffi::AnyBuffer> fit
) {
    if (auto msg = ValidateJobs(n_jobs); !msg.empty()) return InvalidArgument(msg);
    return BranchedSigKernelPolyCorrectedScaleImpl<Cpu>(
        static_cast<int>(n_jobs), dimension, levels, order,
        gen, fit
    );
}

ffi::Error BranchedSigKernelPolyCorrectedCpu(
    std::int64_t dimension, std::int64_t levels, std::int64_t order, bool return_grid, std::int64_t n_jobs,
    ffi::AnyBuffer gen1, ffi::AnyBuffer gen2,
    ffi::Result<ffi::AnyBuffer> out
) {
    if (auto msg = ValidateJobs(n_jobs); !msg.empty()) return InvalidArgument(msg);
    return BranchedSigKernelPolyCorrectedImpl<Cpu>(
        static_cast<int>(n_jobs), dimension, levels, order, return_grid,
        gen1, gen2, out
    );
}

ffi::Error BranchedSigKernelPolyCorrectedBackpropCpu(
    std::int64_t dimension, std::int64_t levels, std::int64_t order, bool return_grid, std::int64_t n_jobs,
    ffi::AnyBuffer gen1, ffi::AnyBuffer gen2, ffi::AnyBuffer derivs,
    ffi::Result<ffi::AnyBuffer> grad1, ffi::Result<ffi::AnyBuffer> grad2,
    ffi::Result<ffi::AnyBuffer> pull1, ffi::Result<ffi::AnyBuffer> pull2
) {
    if (auto msg = ValidateJobs(n_jobs); !msg.empty()) return InvalidArgument(msg);
    return BranchedSigKernelPolyCorrectedBackpropImpl<Cpu>(
        static_cast<int>(n_jobs), dimension, levels, order, return_grid,
        gen1, gen2, derivs, grad1, grad2, pull1, pull2
    );
}
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
ffi::Error BranchedSigKernelPolyScaleCuda(
    cudaStream_t stream,
    std::int64_t n_jobs,
    ffi::AnyBuffer gram,
    ffi::Result<ffi::AnyBuffer> fit
) {
    if (auto msg = ValidateJobs(n_jobs); !msg.empty()) return InvalidArgument(msg);
    return BranchedSigKernelPolyScaleImpl<Cuda>(
        stream,
        gram, fit
    );
}

ffi::Error BranchedSigKernelPolyPdeCuda(
    cudaStream_t stream,
    std::int64_t dimension, bool return_grid, std::int64_t n_jobs,
    ffi::AnyBuffer gram,
    ffi::Result<ffi::AnyBuffer> out, ffi::Result<ffi::AnyBuffer> state
) {
    if (auto msg = ValidateJobs(n_jobs); !msg.empty()) return InvalidArgument(msg);
    return BranchedSigKernelPolyPdeImpl<Cuda>(
        stream, dimension, return_grid,
        gram, out, state
    );
}

ffi::Error BranchedSigKernelPolyPdeBackpropCuda(
    cudaStream_t stream,
    std::int64_t dimension, bool return_grid, std::int64_t n_jobs,
    ffi::AnyBuffer gram, ffi::AnyBuffer derivs, ffi::AnyBuffer state,
    ffi::Result<ffi::AnyBuffer> out
) {
    if (auto msg = ValidateJobs(n_jobs); !msg.empty()) return InvalidArgument(msg);
    return BranchedSigKernelPolyPdeBackpropImpl<Cuda>(
        stream, dimension, return_grid,
        gram, derivs, state, out
    );
}

ffi::Error BranchedSigKernelPolyCorrectedScaleCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t levels, std::int64_t order, std::int64_t n_jobs,
    ffi::AnyBuffer gen,
    ffi::Result<ffi::AnyBuffer> fit
) {
    if (auto msg = ValidateJobs(n_jobs); !msg.empty()) return InvalidArgument(msg);
    return BranchedSigKernelPolyCorrectedScaleImpl<Cuda>(
        stream, dimension, levels, order,
        gen, fit
    );
}

ffi::Error BranchedSigKernelPolyCorrectedCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t levels, std::int64_t order, bool return_grid, std::int64_t n_jobs,
    ffi::AnyBuffer gen1, ffi::AnyBuffer gen2,
    ffi::Result<ffi::AnyBuffer> out
) {
    if (auto msg = ValidateJobs(n_jobs); !msg.empty()) return InvalidArgument(msg);
    return BranchedSigKernelPolyCorrectedImpl<Cuda>(
        stream, dimension, levels, order, return_grid,
        gen1, gen2, out
    );
}

ffi::Error BranchedSigKernelPolyCorrectedBackpropCuda(
    cudaStream_t stream,
    std::int64_t dimension, std::int64_t levels, std::int64_t order, bool return_grid, std::int64_t n_jobs,
    ffi::AnyBuffer gen1, ffi::AnyBuffer gen2, ffi::AnyBuffer derivs,
    ffi::Result<ffi::AnyBuffer> grad1, ffi::Result<ffi::AnyBuffer> grad2,
    ffi::Result<ffi::AnyBuffer> pull1, ffi::Result<ffi::AnyBuffer> pull2
) {
    if (auto msg = ValidateJobs(n_jobs); !msg.empty()) return InvalidArgument(msg);
    return BranchedSigKernelPolyCorrectedBackpropImpl<Cuda>(
        stream, dimension, levels, order, return_grid,
        gen1, gen2, derivs, grad1, grad2, pull1, pull2
    );
}
#endif

}  // namespace

namespace ffi = xla::ffi;

#ifdef PYSIGLIB_JAX_WITH_CPU
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPolyScaleCpu,
    BranchedSigKernelPolyScaleCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPolyPdeCpu,
    BranchedSigKernelPolyPdeCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPolyPdeBackpropCpu,
    BranchedSigKernelPolyPdeBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPolyCorrectedScaleCpu,
    BranchedSigKernelPolyCorrectedScaleCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("levels")
        .Attr<std::int64_t>("order")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPolyCorrectedCpu,
    BranchedSigKernelPolyCorrectedCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("levels")
        .Attr<std::int64_t>("order")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPolyCorrectedBackpropCpu,
    BranchedSigKernelPolyCorrectedBackpropCpu,
    ffi::Ffi::Bind()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("levels")
        .Attr<std::int64_t>("order")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);
#endif

#ifdef PYSIGLIB_JAX_WITH_CUDA
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPolyScaleCuda,
    BranchedSigKernelPolyScaleCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPolyPdeCuda,
    BranchedSigKernelPolyPdeCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPolyPdeBackpropCuda,
    BranchedSigKernelPolyPdeBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPolyCorrectedScaleCuda,
    BranchedSigKernelPolyCorrectedScaleCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("levels")
        .Attr<std::int64_t>("order")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPolyCorrectedCuda,
    BranchedSigKernelPolyCorrectedCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("levels")
        .Attr<std::int64_t>("order")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PySigLibBranchedSigKernelPolyCorrectedBackpropCuda,
    BranchedSigKernelPolyCorrectedBackpropCuda,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("dimension")
        .Attr<std::int64_t>("levels")
        .Attr<std::int64_t>("order")
        .Attr<bool>("return_grid")
        .Attr<std::int64_t>("n_jobs")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
);
#endif
