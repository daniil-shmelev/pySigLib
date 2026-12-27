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

#include "cusig.h"
#include "common/cu_utils.h"
#include "common/cu_macros.h"
#include "kernels/cu_branched_polynomial.cuh"
#include "../../shared/branched_polynomial_corrected.h"

namespace {
#include "../../shared/branched_polynomial_corrected-inl.h"

// One row of a cell. The rows of a cell run on consecutive lanes of one warp
// and exchange values by shuffles.
template<class S>
struct RowShape {
    static constexpr bool split = true;
    const S& shape;
    const decltype(S::rule)& rule;
    int row, base;
    unsigned mask;
    __device__ __forceinline__ RowShape(const S& s, int lane)
        : shape(s), rule(s.rule), row(lane%s.nodes()), base(lane-row), mask(((1u << s.nodes())-1u) << base) {}
    __device__ __forceinline__ int levels() const { return shape.levels(); }
    __device__ __forceinline__ int nodes() const { return shape.nodes(); }
    __device__ __forceinline__ int rows() const { return 1; }
    __device__ __forceinline__ uint64_t words(int k) const { return shape.words(k); }
    __device__ __forceinline__ uint64_t offset(int k) const { return shape.offset(k); }
    __device__ __forceinline__ int node(int) const { return row; }
    __device__ __forceinline__ bool owns(int k) const { return k == row; }
    __device__ __forceinline__ double from_row(int k, double x) const { return __shfl_sync(mask, x, base+k); }
    __device__ __forceinline__ double sum(double x) const {
        double total = 0.;
        for (int k = 0; k < nodes(); ++k) total += from_row(k, x);
        return total;
    }
    __device__ __forceinline__ double largest(double x) const {
        double top = x;
        for (int k = 0; k < nodes(); ++k) top = fmax(top, from_row(k, x));
        return top;
    }
};

// Slots for cells in a block. Lanes left over at the end of a warp are idle.
template<class S>
struct CellSlots {
    uint64_t slot, count;
    int lane;
    bool active;
    __device__ __forceinline__ explicit CellSlots(const S& s) {
        const unsigned per_warp = 32u/s.nodes(), place = (threadIdx.x%32)/s.nodes();
        lane = threadIdx.x%32;
        active = place < per_warp;
        slot = threadIdx.x/32*per_warp+place;
        count = blockDim.x/32*per_warp;
    }
    // Loop bounds over cells first..last. Idle lanes start past the end.
    __device__ __forceinline__ uint64_t first(uint64_t from, uint64_t last) const { return active ? from+slot : last+1; }
};

template<class S>
uint64_t threads_for(const S& s, uint64_t cells) {
    const uint64_t per_warp = 32/s.nodes();
    return std::max<uint64_t>(1, (cells+per_warp-1)/per_warp)*32;
}

// Doubles that one row needs for the scratch space and the values of its points.
template<class S> __host__ __device__ __forceinline__ uint64_t row_scratch(const S& s) { return s.nodes()*(5+8*corrected_fields(s)); }
template<class S> __host__ __device__ __forceinline__ uint64_t row_values(const S& s) { return s.nodes()*(1+2*corrected_fields(s))+1; }

// Cells with i + j = n, indexed along the shorter path. They use different
// edges and different segments, so each edge is updated in place and gradients
// need no atomics.
struct CellDiagonals {
    uint64_t width, length, count;
    bool short_rows;
    __device__ CellDiagonals(uint64_t rows, uint64_t cols)
        : width(rows < cols ? rows : cols), length(rows < cols ? cols : rows),
          count(width ? rows+cols-1 : 0), short_rows(rows < cols) {}
    __device__ __forceinline__ uint64_t first(uint64_t n) const { return n < length ? 0 : n-length+1; }
    __device__ __forceinline__ uint64_t last(uint64_t n) const { return n < width ? n : width-1; }
    __device__ __forceinline__ uint64_t row(uint64_t n, uint64_t k) const { return short_rows ? k : n-k; }
};

// Scratch space and values of the current row. Shapes known at compile time
// use local memory, others a part of the workspace.
template<class S, bool = S::fixed>
struct RowSize { static constexpr uint64_t value = 1; };
template<class S>
struct RowSize<S, true> { static constexpr uint64_t value = S::nodes()*S::per_point(); };

template<class S>
struct RowMemory {
    double local_scratch[RowSize<S>::value], local_values[RowSize<S>::value];
    double *scratch, *values;
    __device__ __forceinline__ RowMemory(const S& s, double* workspace, uint64_t words) {
        if constexpr (S::fixed) {
            scratch = local_scratch;
            values = local_values;
        } else {
            scratch = workspace+threadIdx.x*words;
            values = scratch+row_scratch(s);
        }
    }
};

// Doubles per thread in the workspace.
template<class S>
uint64_t thread_words(const S& s) { return S::fixed ? 0 : row_scratch(s)+row_values(s); }

__device__ __forceinline__ void clear(double* values, uint64_t count) {
    for (uint64_t k = threadIdx.x; k < count; k += blockDim.x) values[k] = 0.;
    __syncthreads();
}

// The edges along path 1 come first. Keeps the values of every cell if saved is set.
template<class S, class T>
__device__ bool corrected_pair(const S& s, const T* gen1, const T* gen2, T* out, const CorrectedDims& d,
                               double* edges, double* saved, RowMemory<S>& memory, int* status) {
    const uint64_t width = corrected_generators(s), edge = corrected_edge(s), size = row_values(s);
    const CorrectedPowers one(s.levels(), 1.);
    const CellDiagonals g(d.segments1, d.segments2);
    const CellSlots<S> slots(s);
    const RowShape<S> rows(s, slots.lane);
    clear(edges, (d.segments1+d.segments2)*edge);
    for (uint64_t n = 0; n < g.count; ++n) {
        int error = 0;
        for (uint64_t k = slots.first(g.first(n), g.last(n)); k <= g.last(n); k += slots.count) {
            const uint64_t i = g.row(n,k), j = n-i;
            double* edge1 = edges+i*edge;
            if (!corrected_cell(rows, CorrectedSegment<T>{gen1+i*width, one.power}, CorrectedSegment<T>{gen2+j*width, one.power},
                                edge1, edges+(d.segments1+j)*edge, memory.values, memory.scratch, 1.e-15)) {
                error |= 4;
                continue;
            }
            if (saved) {
                double* to = saved+((i*d.segments2+j)*s.nodes()+rows.row)*size;
                for (uint64_t c = 0; c < size; ++c) to[c] = memory.values[c];
            }
            const int64_t target = out && rows.owns(0) ? d.target(i,j) : -1;
            if (target >= 0) {
                out[target] = T(exp(memory.values[size-1]));
                if (!isfinite(out[target])) error |= 8;
            }
        }
        if (__syncthreads_or(error)) {
            if (error) atomicOr(status, error);
            return false;
        }
    }
    return true;
}

template<class S, class T>
__global__ void corrected_forward(S s, const T* gen1, const T* gen2, T* out, CorrectedDims d, double* work,
                                  uint64_t elements, uint64_t words, int* status, uint64_t offset, uint64_t count) {
    const uint64_t local = cuda_batch_index();
    if (local >= count) return;
    const uint64_t b = local+offset, width = corrected_generators(s);
    extern __shared__ double shared[];
    double* own = work+local*elements;
    double* edges = elements > blockDim.x*words ? own+blockDim.x*words : shared;
    RowMemory<S> memory(s, own, words);
    out += b*d.output;
    for (uint64_t k = threadIdx.x; k < d.output; k += blockDim.x) if (d.border(k)) out[k] = T(1);
    corrected_pair(s, gen1+b*d.segments1*width, gen2+b*d.segments2*width, out, d, edges, nullptr, memory, status);
}

// The workspace holds the values of all cells, the gradients of the increments
// and the two pullbacks, then the memory of the threads and the edges unless
// those fit in shared memory.
template<class S, class T>
__global__ void corrected_backward(S s, const T* gen1, const T* gen2, const T* derivs, T* grad1, T* grad2,
                                   T* pull1, T* pull2, CorrectedDims d, double* work, uint64_t elements, uint64_t saved,
                                   uint64_t words, int* status, uint64_t offset, uint64_t count) {
    const uint64_t local = cuda_batch_index();
    if (local >= count) return;
    const uint64_t b = local+offset, width = corrected_generators(s), edge = corrected_edge(s), size = row_values(s);
    extern __shared__ double shared[];
    double* values = work+local*elements;
    const uint64_t used = saved+blockDim.x*words;
    double* edges = elements > used ? values+used : shared;
    RowMemory<S> memory(s, values+saved, words);
    const T* x = gen1+b*d.segments1*width;
    const T* y = gen2+b*d.segments2*width;
    if (!corrected_pair(s, x, y, static_cast<T*>(nullptr), d, edges, values, memory, status)) return;

    double* gx = values+d.segments1*d.segments2*s.nodes()*size;
    double* gy = gx+d.segments1*d.dim;
    double* pulls = gy+d.segments2*d.dim;
    clear(gx, (d.segments1+d.segments2)*d.dim+2);
    clear(edges, (d.segments1+d.segments2)*edge);
    const CorrectedPowers one(s.levels(), 1.);
    const CellDiagonals g(d.segments1, d.segments2);
    const CellSlots<S> slots(s);
    const RowShape<S> rows(s, slots.lane);
    double pull_x = 0., pull_y = 0.;
    for (uint64_t n = g.count; n--;) {
        int error = 0;
        for (uint64_t k = slots.first(g.first(n), g.last(n)); k <= g.last(n); k += slots.count) {
            const uint64_t i = g.row(n,k), j = n-i;
            const double* from = values+((i*d.segments2+j)*s.nodes()+rows.row)*size;
            for (uint64_t c = 0; c < size; ++c) memory.values[c] = from[c];
            double* edge1 = edges+i*edge;
            const int64_t target = d.target(i,j);
            if (target >= 0) {
                if (rows.owns(0)) corrected_hi(s, edge1) += derivs[b*d.output+target]*exp(memory.values[size-1]);
                __syncwarp(rows.mask);
            }
            if (!corrected_cell_adjoint(rows, CorrectedSegment<T>{x+i*width, one.power}, CorrectedSegment<T>{y+j*width, one.power},
                                        edge1, edges+(d.segments1+j)*edge, memory.values, memory.scratch,
                                        CorrectedSink<double>{gx+i*d.dim, &pull_x}, CorrectedSink<double>{gy+j*d.dim, &pull_y}))
                error = 4;
        }
        if (__syncthreads_or(error)) {
            if (error) atomicOr(status, error);
            return;
        }
    }
    atomicAdd(pulls, pull_x);
    atomicAdd(pulls+1, pull_y);
    __syncthreads();
    if (grad1) for (uint64_t k = threadIdx.x; k < d.segments1*d.dim; k += blockDim.x) grad1[b*d.segments1*d.dim+k] = T(gx[k]);
    if (grad2) for (uint64_t k = threadIdx.x; k < d.segments2*d.dim; k += blockDim.x) grad2[b*d.segments2*d.dim+k] = T(gy[k]);
    if (!threadIdx.x) {
        if (pull1) pull1[b] = T(pulls[0]);
        if (pull2) pull2[b] = T(pulls[1]);
    }
}

// The smallest K(s, s)^(-1/2) over the vertices, or 0 if a cell fails. By
// symmetry only the lower triangle is needed: the edge along path 2 that enters
// a diagonal cell equals the one along path 1.
template<class S, class T>
__device__ double corrected_self(const S& s, const T* gen, uint64_t segments, double a, double tol,
                                 double* edges, double* values, double* scratch, uint64_t& active) {
    const uint64_t width = corrected_generators(s), edge = corrected_edge(s);
    const CorrectedPowers powers(s.levels(), a);
    const CellSlots<S> slots(s);
    const RowShape<S> rows(s, slots.lane);
    clear(edges, 2*segments*edge);
    for (uint64_t n = 0; n+1 < 2*segments; ++n) {
        bool invalid = false;
        for (uint64_t j = slots.first(n < segments ? 0 : n-segments+1, n/2); j <= n/2; j += slots.count) {
            const uint64_t i = n-j;
            double* edge1 = edges+i*edge;
            double* edge2 = edges+(segments+j)*edge;
            if (i == j) {
                for (uint64_t k = rows.row; k < edge; k += s.nodes()) edge2[k] = edge1[k];
                __syncwarp(rows.mask);
            }
            if (!corrected_cell(rows, CorrectedSegment<T>{gen+i*width, powers.power}, CorrectedSegment<T>{gen+j*width, powers.power},
                                edge1, edge2, values, scratch, tol)) invalid = true;
        }
        if (__syncthreads_or(invalid)) return 0.;
    }
    // Row i ended at its diagonal cell.
    double largest = 0.;
    bool valid = true;
    active = 0;
    for (uint64_t i = 0; i < segments; ++i) {
        const double vertex = corrected_hi(s, edges+i*edge);
        // K(s, s) >= 1 holds for every path.
        if (!(vertex > -1.e-3)) valid = false;
        if (vertex > largest) {
            largest = vertex;
            active = i+1;
        }
    }
    __syncthreads();
    if (!valid) return 0.;
    return exp(-.5*largest);
}

template<class S, class C, class T>
__global__ void corrected_scale(S s, C coarse, const T* gen, T* fit, CorrectedDims d, double* work, uint64_t elements,
                                uint64_t words, int* status, uint64_t offset, uint64_t count) {
    const uint64_t local = cuda_batch_index();
    if (local >= count) return;
    const uint64_t b = local+offset, width = corrected_generators(s), segments = d.segments1;
    const T* x = gen+b*segments*width;
    extern __shared__ double shared[];
    double* own = work+local*elements;
    double* edges = elements > blockDim.x*words ? own+blockDim.x*words : shared;
    RowMemory<S> memory(s, own, words);

    // Every thread finds the largest prefix displacement.
    double largest = 0.;
    clear(edges, segments);
    for (uint64_t k = threadIdx.x; k < d.dim; k += blockDim.x) {
        double position = 0.;
        for (uint64_t i = 0; i < segments; ++i) {
            position += x[i*width+k];
            atomicAdd(edges+i, position*position);
        }
    }
    __syncthreads();
    for (uint64_t i = 0; i < segments; ++i) {
        if (!isfinite(edges[i])) largest = -1.;
        else if (largest >= 0.) largest = fmax(largest, edges[i]);
    }
    __syncthreads();
    if (largest < 0.) {
        if (!threadIdx.x) atomicOr(status, 1);
        return;
    }
    CorrectedScaleSearch search(sqrt(largest));
    uint64_t active = 0;
    double w;
    do w = search.coarse ? corrected_self(coarse, x, segments, search.a, search.tol(), edges, memory.values, memory.scratch, active)
                         : corrected_self(s, x, segments, search.a, search.tol(), edges, memory.values, memory.scratch, active);
    while (!search.update(w));
    if (threadIdx.x) return;
    if (!search.a) atomicOr(status, 2);
    fit[2*b] = T(search.a);
    fit[2*b+1] = T(active);
}

template<class T>
void branched_sig_kernel_polynomial_corrected_scale_(const T* gen, T* fit, uint64_t batch, uint64_t segments, uint64_t dim, uint64_t levels, uint64_t order, cudaStream_t stream) {
    const CorrectedDims d(batch, dim, segments, segments, false);
    if (!batch) return;
    if (!fit || (segments && !gen)) throw std::invalid_argument("null corrected scale buffer");
    with_corrected_shape(dim, levels, order, [&](const auto& s) {
        const auto coarse = s.coarse();
        const auto kernel = corrected_scale<std::decay_t<decltype(s)>, std::decay_t<decltype(coarse)>, T>;
        const uint64_t words = thread_words(s);
        run_branched_poly(kernel, batch, threads_for(s, (segments+1)/2),
                  std::max<uint64_t>(1, 2*segments*corrected_edge(s)), 0, stream,
            [&](CudaBatchGridChunk chunk, unsigned threads, size_t shared, double* work, uint64_t elements, int* status) {
                kernel<<<chunk.grid, threads, shared, stream>>>(
                    s, coarse, gen, fit, d, work, elements, words, status, chunk.offset, chunk.size);
            }, words);
    });
}

template<class T>
void branched_sig_kernel_polynomial_corrected_(const T* gen1, const T* gen2, T* out, uint64_t batch, uint64_t dim, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool grid, cudaStream_t stream) {
    const CorrectedDims d(batch, dim, segments1, segments2, grid);
    if (!batch) return;
    if (!out || (segments1 && !gen1) || (segments2 && !gen2)) throw std::invalid_argument("null corrected kernel buffer");
    with_corrected_shape(dim, levels, order, [&](const auto& s) {
        const auto kernel = corrected_forward<std::decay_t<decltype(s)>, T>;
        const uint64_t words = thread_words(s);
        run_branched_poly(kernel, batch, threads_for(s, std::min(segments1, segments2)),
                  std::max<uint64_t>(1, (segments1+segments2)*corrected_edge(s)), 0, stream,
            [&](CudaBatchGridChunk chunk, unsigned threads, size_t shared, double* work, uint64_t elements, int* status) {
                kernel<<<chunk.grid, threads, shared, stream>>>(
                    s, gen1, gen2, out, d, work, elements, words, status, chunk.offset, chunk.size);
            }, words);
    });
}

template<class T>
void branched_sig_kernel_polynomial_corrected_backprop_(const T* gen1, const T* gen2, const T* derivs, T* grad1, T* grad2, T* pull1, T* pull2, uint64_t batch, uint64_t dim, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool grid, cudaStream_t stream) {
    const CorrectedDims d(batch, dim, segments1, segments2, grid);
    if (!batch) return;
    if (!derivs || (segments1 && !gen1) || (segments2 && !gen2) || (grad1 && !pull1) || (grad2 && !pull2))
        throw std::invalid_argument("null corrected kernel backward buffer");
    with_corrected_shape(dim, levels, order, [&](const auto& s) {
        const auto kernel = corrected_backward<std::decay_t<decltype(s)>, T>;
        const uint64_t words = thread_words(s);
        const uint64_t saved = branched_poly_mul(segments1*segments2, s.nodes()*row_values(s))+(segments1+segments2)*dim+2;
        run_branched_poly(kernel, batch, threads_for(s, std::min(segments1, segments2)),
                  std::max<uint64_t>(1, (segments1+segments2)*corrected_edge(s)), saved, stream,
            [&](CudaBatchGridChunk chunk, unsigned threads, size_t shared, double* work, uint64_t elements, int* status) {
                kernel<<<chunk.grid, threads, shared, stream>>>(
                    s, gen1, gen2, derivs, grad1, grad2, pull1, pull2, d, work, elements, saved, words, status, chunk.offset, chunk.size);
            }, words);
    });
}
} // namespace

#define CORRECTED_API(T, suffix) \
extern "C" CUSIG_API int branched_sig_kernel_polynomial_corrected_scale_cuda_##suffix( \
    const T* gen, T* fit, uint64_t batch, uint64_t segments, uint64_t dim, uint64_t levels, uint64_t order, void* stream) noexcept { \
    CUDA_SAFE_CALL(branched_sig_kernel_polynomial_corrected_scale_(gen, fit, batch, segments, dim, levels, order, static_cast<cudaStream_t>(stream))); \
} \
extern "C" CUSIG_API int branched_sig_kernel_polynomial_corrected_cuda_##suffix( \
    const T* gen1, const T* gen2, T* out, uint64_t batch, uint64_t dim, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool grid, void* stream) noexcept { \
    CUDA_SAFE_CALL(branched_sig_kernel_polynomial_corrected_(gen1, gen2, out, batch, dim, levels, segments1, segments2, order, grid, static_cast<cudaStream_t>(stream))); \
} \
extern "C" CUSIG_API int branched_sig_kernel_polynomial_corrected_backprop_cuda_##suffix( \
    const T* gen1, const T* gen2, const T* derivs, T* grad1, T* grad2, T* pull1, T* pull2, uint64_t batch, uint64_t dim, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool grid, void* stream) noexcept { \
    CUDA_SAFE_CALL(branched_sig_kernel_polynomial_corrected_backprop_(gen1, gen2, derivs, grad1, grad2, pull1, pull2, batch, dim, levels, segments1, segments2, order, grid, static_cast<cudaStream_t>(stream))); \
}
CORRECTED_API(float, f)
CORRECTED_API(double, d)
#undef CORRECTED_API
