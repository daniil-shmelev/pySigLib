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
#include "../../shared/branched_polynomial.h"

DeviceWorkspacePool<CudaBatchWorkspaceSlot>& branched_poly_workspaces() {
    static DeviceWorkspacePool<CudaBatchWorkspaceSlot> workspaces;
    return workspaces;
}

void release_branched_sig_kernel_poly_state() {
    branched_poly_workspaces().release();
}

namespace {
// One block owns each pair and keeps three diagonals of W in double precision.
template<class T>
__device__ bool poly_pair(const T* gram, T* out, T* state, double* work,
                          BranchedPolyDims d, bool grid, int* status) {
    const bool transpose = d.rows < d.cols;
    const uint64_t rows = transpose ? d.cols : d.rows;
    const uint64_t cols = transpose ? d.rows : d.cols;
    for (uint64_t s = 0; s < rows+cols-1; ++s) {
        int error = 0;
        double* w = work+(s%3)*cols;
        const double* prev = work+((s+2)%3)*cols;
        const double* prev2 = work+((s+1)%3)*cols;
        const uint64_t first = s < rows ? 0 : s-rows+1;
        const uint64_t last = s < cols ? s : cols-1;
        for (uint64_t j = first+threadIdx.x; j <= last; j += blockDim.x) {
            const uint64_t i = s-j;
            const uint64_t x = transpose ? j : i, y = transpose ? i : j;
            double val = 1.;
            if (i && j) {
                const double delta = gram[(x-1)*(d.cols-1)+y-1];
                if (!isfinite(delta)) error |= 1;
                val = fma(prev[j-1], prev[j], -.5*delta)/prev2[j-1];
                if (!(val > 0.) || !isfinite(val)) error |= 4;
            }
            w[j] = val;
            const uint64_t k = x*d.cols+y;
            if (state) state[k] = T(val);
            if (out && (grid || k == d.vertices-1)) {
                const T result = T(1./val/val);
                out[grid ? k : 0] = result;
                if (!isfinite(result)) error |= 8;
            }
        }
        if (__syncthreads_or(error)) {
            if (error) atomicOr(status, error);
            return false;
        }
    }
    return true;
}

template<class T>
__global__ void forward_kernel(const T* gram, T* out, T* state, double* work,
                               BranchedPolyDims d, bool grid, uint64_t elements,
                               int* status, uint64_t offset, uint64_t count) {
    const uint64_t local = cuda_batch_index();
    if (local >= count) return;
    const uint64_t b = local+offset;
    extern __shared__ double ring[];
    poly_pair(gram+b*d.cells, out+b*d.output,
               state ? state+b*d.vertices : nullptr, elements ? work+local*elements : ring,
               d, grid, status);
}

// Pack the optional forward state in the double-aligned workspace.
template<class T>
__host__ __device__ uint64_t state_words(BranchedPolyDims d) {
    return (d.vertices*sizeof(T)+sizeof(double)-1)/sizeof(double);
}

template<class T>
__global__ void backward_kernel(const T* gram, T* grad, const T* derivs,
                                const T* state, double* work, BranchedPolyDims d,
                                bool grid, uint64_t elements, int* status,
                                uint64_t offset, uint64_t count) {
    const uint64_t local = cuda_batch_index();
    if (local >= count) return;
    const uint64_t b = local+offset;
    extern __shared__ double ring[];
    const bool short_rows = d.rows < d.cols;
    const uint64_t width = short_rows ? d.rows : d.cols;
    double* scratch = work+local*elements;
    T* recomputed = reinterpret_cast<T*>(scratch);
    const uint64_t saved = state ? 0 : state_words<T>(d);
    double* row = elements > saved ? scratch+saved : ring;
    const T* w = state ? state+b*d.vertices : recomputed;
    if (!state && !poly_pair(gram+b*d.cells, static_cast<T*>(nullptr), recomputed, row, d, false, status))
        return;

    bool invalid = false;
    for (uint64_t k = threadIdx.x; k < d.vertices; k += blockDim.x)
        invalid |= !(w[k] > 0) || !isfinite(w[k]);
    for (uint64_t i = threadIdx.x; i < d.rows; i += blockDim.x)
        invalid |= w[i*d.cols] != T(1);
    for (uint64_t j = threadIdx.x; j < d.cols; j += blockDim.x)
        invalid |= w[j] != T(1);
    if (__syncthreads_or(invalid)) {
        if (!threadIdx.x) atomicOr(status, 16);
        return;
    }

    const T* seed = derivs+b*d.output;
    for (uint64_t s = d.rows+d.cols-1; s-- > 2;) {
        double* current = row+(s%3)*width;
        const double* next = row+((s+1)%3)*width;
        const double* next2 = row+((s+2)%3)*width;
        const uint64_t first = s < d.rows ? 1 : s-d.rows+1;
        const uint64_t last = s-1 < d.cols ? s-1 : d.cols-1;
        for (uint64_t j = first+threadIdx.x; j <= last; j += blockDim.x) {
            const uint64_t i = s-j, k = i*d.cols+j;
            // Index each diagonal along the shorter axis.
            const uint64_t q = short_rows ? i : j;
            const double down = i+1 < d.rows ? next[short_rows ? q+1 : q] : 0.;
            const double right = j+1 < d.cols ? next[short_rows ? q : q+1] : 0.;
            const double diagonal = i+1 < d.rows && j+1 < d.cols ? next2[q+1] : 0.;
            const double v = grid ? seed[k] : (k == d.vertices-1 ? seed[0] : 0.);
            const double g = branched_poly_gradient(w, v, down, right, diagonal, i, j, d.rows, d.cols);
            current[q] = g;
            grad[b*d.cells+(i-1)*(d.cols-1)+j-1] = T(g);
        }
        __syncthreads();
    }
}

// Reuse the increments of narrow linear paths across all root trials.
// Other kernels supply a dense matrix of feature increment inner products.
template<class T, bool Linear>
struct SelfIncrements {
    const T* values;
    uint64_t stride;

    __device__ double operator()(uint64_t i, uint64_t j) const {
        if constexpr (!Linear) return values[i*stride+j];
        double value = 0.;
        for (uint64_t k = 0; k < stride; ++k)
            value += double(values[i*stride+k])*values[j*stride+k];
        return value;
    }
};

// Traverse the lower triangle by antidiagonals. Thread zero owns every
// diagonal vertex, including the first maximising prefix in case of ties.
template<class T, bool Linear>
__global__ void scale_kernel(const T* gram, T* fit, uint64_t n, uint64_t stride, double* work, uint64_t elements,
                             int* status, uint64_t offset, uint64_t count) {
    const uint64_t local = cuda_batch_index();
    if (local >= count) return;
    const uint64_t b = local+offset, width = n+1;
    extern __shared__ double ring[];
    double* row = elements ? work+local*elements : ring;
    const SelfIncrements<T, Linear> g{n ? gram+b*n*stride : nullptr, stride};
    BranchedScaleSearch root;
    if (!threadIdx.x) {
        double largest = 0.;
        for (uint64_t i = 0; i < n; ++i) largest = fmax(largest, g(i,i));
        if (largest > 1.) root.a = root.hi = fmin(1., 2.*sqrt(log(4.)/largest));
        row[0] = root.a;
    }
    __syncthreads();
    double a = row[0];
    __syncthreads();
    while (true) {
        double w = 1.;
        uint64_t active = 0;
        const double h = -.5*a*a;
        for (uint64_t s = 0; s <= 2*n; ++s) {
            double* current = row+(s%3)*width;
            const double* previous = row+((s+2)%3)*width;
            const double* corner = row+((s+1)%3)*width;
            const uint64_t first = s > n ? s-n : 0;
            bool invalid = false;
            for (uint64_t k = threadIdx.x; k <= s/2-first; k += blockDim.x) {
                const uint64_t j = s/2-k, i = s-j;
                double v = 1.;
                if (j) {
                    const double up = previous[i == j ? j-1 : j];
                    const double delta = g(i-1,j-1);
                    if (!isfinite(delta)) atomicOr(status, 1);
                    v = fma(previous[j-1], up, h*delta)/corner[j-1];
                    invalid |= !(v > 0.) || !isfinite(v);
                }
                current[j] = v;
                if (i == j && v < w) { w = v; active = i; }
            }
            if (__syncthreads_or(invalid)) { w = 0.; break; }
        }
        if (!threadIdx.x) {
            const bool done = root.update(w, sizeof(T) == 4 ? 1.e-8 : 2.e-13);
            if (done) {
                if (!root.a) atomicOr(status, 2);
                fit[2*b] = T(root.a);
                fit[2*b+1] = T(active);
            }
            row[0] = done ? 0. : root.a;
        }
        __syncthreads();
        a = row[0];
        __syncthreads();
        if (!a) return;
    }
}

template<bool Linear, class T>
void fit_scales(const T* gram, T* fit, uint64_t batch, uint64_t n, uint64_t stride, cudaStream_t stream) {
    const BranchedPolyDims dims(n+1, n+1, false, batch, 1);
    if (!batch) return;
    if (!fit || (n && !gram)) throw std::invalid_argument("null branched scale buffer");
    if (Linear && !stride) throw std::invalid_argument("linear dimension must be positive");
    branched_poly_mul(branched_poly_mul(n, batch), branched_poly_mul(stride, sizeof(T)));
    run_branched_poly(scale_kernel<T, Linear>, batch, dims.rows, 3*dims.rows, 0, stream,
        [&](CudaBatchGridChunk chunk, unsigned threads, size_t shared, double* work, uint64_t elements, int* status) {
            scale_kernel<T, Linear><<<chunk.grid, threads, shared, stream>>>(
                gram, fit, n, stride, work, elements, status, chunk.offset, chunk.size);
        });
}

template<class T>
void forward(const T* gram, T* out, T* state, uint64_t batch, uint64_t dim,
             uint64_t l1, uint64_t l2, bool grid, cudaStream_t stream) {
    const BranchedPolyDims d(l1, l2, grid, batch, dim);
    if (!batch) return;
    if (!out || (d.cells && !gram)) throw std::invalid_argument("null branched polynomial kernel buffer");
    const uint64_t width = std::min(l1, l2);
    run_branched_poly(forward_kernel<T>, batch, width, 3*width, 0, stream,
        [&](CudaBatchGridChunk chunk, unsigned threads, size_t shared, double* work, uint64_t elements, int* status) {
            forward_kernel<<<chunk.grid, threads, shared, stream>>>(
                gram, out, state, work, d, grid, elements, status, chunk.offset, chunk.size);
        });
}

template<class T>
void backward(const T* gram, T* grad, const T* derivs, const T* state,
              uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2, bool grid, cudaStream_t stream) {
    const BranchedPolyDims d(l1, l2, grid, batch, dim);
    if (!batch || !d.cells) return;
    if (!gram || !derivs || !grad) throw std::invalid_argument("null branched polynomial kernel backward buffer");
    const uint64_t width = std::min(l1, l2);
    run_branched_poly(backward_kernel<T>, batch, width, 3*width, state ? 0 : state_words<T>(d), stream,
        [&](CudaBatchGridChunk chunk, unsigned threads, size_t shared, double* work, uint64_t elements, int* status) {
            backward_kernel<<<chunk.grid, threads, shared, stream>>>(
                gram, grad, derivs, state, work, d, grid, elements, status, chunk.offset, chunk.size);
        });
}
} // namespace

#define POLY_API(T, suffix) \
extern "C" CUSIG_API int branched_sig_kernel_polynomial_scale_cuda_##suffix( \
    const T* gram, T* fit, uint64_t batch, uint64_t n, void* stream) noexcept { \
    CUDA_SAFE_CALL(fit_scales<false>(gram, fit, batch, n, n, static_cast<cudaStream_t>(stream))); \
} \
extern "C" CUSIG_API int branched_sig_kernel_polynomial_scale_linear_cuda_##suffix( \
    const T* increments, T* fit, uint64_t batch, uint64_t n, uint64_t dim, void* stream) noexcept { \
    CUDA_SAFE_CALL(fit_scales<true>(increments, fit, batch, n, dim, static_cast<cudaStream_t>(stream))); \
} \
extern "C" CUSIG_API int branched_sig_kernel_polynomial_cuda_##suffix( \
    const T* gram, T* out, T* state, uint64_t batch, uint64_t dim, \
    uint64_t l1, uint64_t l2, bool grid, void* stream) noexcept { \
    CUDA_SAFE_CALL(forward(gram, out, state, batch, dim, l1, l2, grid, static_cast<cudaStream_t>(stream))); \
} \
extern "C" CUSIG_API int branched_sig_kernel_polynomial_backprop_cuda_##suffix( \
    const T* gram, T* grad, const T* derivs, const T* state, uint64_t batch, \
    uint64_t dim, uint64_t l1, uint64_t l2, bool grid, void* stream) noexcept { \
    CUDA_SAFE_CALL(backward(gram, grad, derivs, state, batch, dim, l1, l2, grid, static_cast<cudaStream_t>(stream))); \
}
POLY_API(float, f)
POLY_API(double, d)
#undef POLY_API
