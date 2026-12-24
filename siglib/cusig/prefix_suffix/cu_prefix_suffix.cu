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

#include "signature/cu_signature.h"
#include "common/cu_macros.h"
#include "cache_lifecycle/cu_workspace_pool.h"
#include "prefix_suffix.h"
#include "prefix_suffix_legendre.h"
#include <cmath>
#include "prefix_suffix/cu_prefix_suffix_backprop.cuh"
#include <cublas_v2.h>
#include <climits>
#include <cstring>
#include <type_traits>

namespace {
using namespace prefix_suffix;

void blas_check(cublasStatus_t code) {
    if (code != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("prefix-suffix cuBLAS error " + std::to_string(static_cast<int>(code)));
}

struct Resources;

DeviceWorkspacePool<std::unique_ptr<Resources>>& prefix_suffix_workspaces() {
    static DeviceWorkspacePool<std::unique_ptr<Resources>> workspaces;
    return workspaces;
}

struct Resources {
    int device;
    cublasHandle_t handle = nullptr;
    std::unique_ptr<CudaBatchWorkspace<std::byte>> storage;
    uint64_t requested_bytes = 0;
    CudaBuf<std::byte> blas_workspace;
    explicit Resources(int device_) : device(device_), blas_workspace(4ULL << 20) {
        blas_check(cublasCreate(&handle));
    }
    // The caller holds the registry lock until the stream has finished.
    static Resources& get(int device) {
        auto& state = prefix_suffix_workspaces().devices[device];
        if (!state) state = std::make_unique<Resources>(device);
        return *state;
    }

    uint64_t reserved() const {
        return storage ? mul(storage->row_elements(), storage->capacity()) : 0;
    }

    uint64_t reserve(uint64_t paths, uint64_t row_bytes, uint64_t max_cached, const char* name) {
        const uint64_t requested = mul(paths, row_bytes);
        const uint64_t allocated = reserved();
        if (allocated < row_bytes || allocated > max_cached || (requested > requested_bytes && allocated < requested)) {
            storage.reset();
            storage = std::make_unique<CudaBatchWorkspace<std::byte>>(paths, row_bytes, name);
            requested_bytes = requested;
        }
        return std::min(paths, reserved() / row_bytes);
    }

    ~Resources() {
        int previous = device;
        (void)cudaGetDevice(&previous);
        (void)cudaSetDevice(device);
        if (handle) (void)cublasDestroy(handle);
        storage.reset(); blas_workspace.reset();
        (void)cudaSetDevice(previous);
    }
};

template<typename T, bool UseBlas = true, typename Run>
void with_factor_workspace(const Layout& l, int device, uint64_t batch, uint64_t max_paths,
    uint64_t stride, uint64_t metadata_bytes, uint64_t blas_charge, bool trim_cache, const char* name,
    cudaStream_t stream, Run run, const void* metadata = nullptr, uint64_t reserved_bytes = 0) {
    const uint64_t row_bytes = add(mul(stride, sizeof(T)), metadata_bytes);
    const uint64_t configured = option("PYSIGLIB_PS_WORKSPACE_BYTES", UINT64_MAX);
    const uint64_t budget = configured - std::min(reserved_bytes, configured);
    const uint64_t required = add(row_bytes, blas_charge);
    if (required > budget) throw std::runtime_error(std::string("CUDA ") + name + " requires "
        + std::to_string(required) + " workspace bytes for one path; configured limit is " + std::to_string(budget));
    const uint64_t available = budget - blas_charge;
    const uint64_t paths = std::min({batch, max_paths, available / row_bytes});
    std::lock_guard lock(prefix_suffix_workspaces().mutex);
    Resources& resources = Resources::get(device);
    const uint64_t capacity = resources.reserve(paths, row_bytes, trim_cache ? available : UINT64_MAX, name);
    T* memory = reinterpret_cast<T*>(resources.storage->get());
    // Store metadata after the last sample; all numeric sample strides stay equal.
    auto* power = metadata_bytes ? reinterpret_cast<uint64_t*>(memory + capacity * stride) : nullptr;
    auto* offset = power ? power + l.power.size() : nullptr;
    try {
        if (metadata) {
            CUDA_CHECK(cudaMemcpyAsync(power, metadata, metadata_bytes, cudaMemcpyHostToDevice, stream));
        } else if (power) {
            CUDA_CHECK(cudaMemcpyAsync(power, l.power.data(), l.power.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(offset, l.offset.data(), l.offset.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        }
        if constexpr (UseBlas) {
            blas_check(cublasSetStream(resources.handle, stream));
            blas_check(cublasSetWorkspace(resources.handle, resources.blas_workspace.get(), 4ULL << 20));
            blas_check(cublasSetMathMode(resources.handle, CUBLAS_PEDANTIC_MATH));
        }
        run(resources.handle, capacity, memory, power, offset);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } catch (...) {
        (void)cudaStreamSynchronize(stream);
        throw;
    }
}

template<typename T>
__device__ T point_value(const T* path, uint64_t vertex, uint64_t channel, uint64_t dimension,
    uint64_t points, bool time_aug, bool lead_lag, T end_time) {
    if (time_aug && channel == (lead_lag ? 2 : 1) * dimension)
        return points > 1 ? T(vertex) * (end_time / T(points - 1)) : T(0);
    const uint64_t index = lead_lag ? vertex / 2 + ((vertex % 2) && channel >= dimension) : vertex;
    return path[index * dimension + channel % dimension];
}

template<typename T>
__global__ void increments_kernel(const T* path, T* increments, uint64_t batch, uint64_t dimension,
    uint64_t length, uint64_t d, uint64_t n, uint64_t stride, bool ta, bool ll, T end_time) {
    const uint64_t total = batch * n * d;
    for (uint64_t x = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; x < total; x += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t sample = x / (n * d), i = x / d % n, c = x % d;
        const T* p = path + sample * length * dimension;
        increments[sample * stride + i * d + c] = point_value(p, i + 1, c, dimension, n + 1, ta, ll, end_time) - point_value(p, i, c, dimension, n + 1, ta, ll, end_time);
    }
}

template<typename T>
__global__ void linear_factors_kernel(const T* path, T* increments, T* prefixes, T* suffixes, T* output,
    uint64_t batch, uint64_t dimension, uint64_t length, uint64_t d, uint64_t n, uint64_t plen, uint64_t qlen,
    uint64_t stride, uint64_t output_stride, bool scalar, bool ta, bool ll, T end_time) {
    const uint64_t total = batch * (n + 1) * d;
    for (uint64_t x = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; x < total; x += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t sample = x / ((n + 1) * d), i = x / d % (n + 1), c = x % d;
        const T* p = path + sample * length * dimension;
        const T current = point_value(p, i, c, dimension, n + 1, ta, ll, end_time);
        const T first = point_value(p, 0, c, dimension, n + 1, ta, ll, end_time);
        const T last = point_value(p, n, c, dimension, n + 1, ta, ll, end_time);
        if (plen > 1) prefixes[sample * stride + i * plen + 1 + c] = current - first;
        suffixes[sample * stride + i * qlen + 1 + c] = last - current;
        if (!c) prefixes[sample * stride + i * plen] = suffixes[sample * stride + i * qlen] = 1;
        if (i < n) increments[sample * stride + i * d + c] = point_value(p, i + 1, c, dimension, n + 1, ta, ll, end_time) - current;
        if (output && !i) {
            output[sample * output_stride + (scalar ? 1 : 0) + c] = last - first;
            if (scalar && !c) output[sample * output_stride] = 1;
        }
    }
}

template<typename T>
__global__ void trivial_kernel(const T* path, T* out, uint64_t batch, uint64_t dimension, uint64_t length,
    uint64_t d, uint64_t points, uint64_t degree, uint64_t stride, bool scalar, bool ta, bool ll, T end_time) {
    for (uint64_t x = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; x < batch * stride; x += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t sample = x / stride;
        uint64_t word = x % stride + (scalar ? 0 : 1), size = 1, level = 0;
        while (word >= size && level < degree) { word -= size; size *= d; ++level; }
        T value = level && points < 2 ? T(0) : T(1);
        const T* p = path + sample * length * dimension;
        if (points >= 2) for (uint64_t j = 1; j <= level; ++j) {
            const uint64_t c = word % d; word /= d;
            value *= (point_value(p, points - 1, c, dimension, points, ta, ll, end_time) - point_value(p, 0, c, dimension, points, ta, ll, end_time)) / T(j);
        }
        out[x] = value;
    }
}

template<typename T>
__device__ void fused_step(T* state, const T* v, T* first, T* second, uint64_t d,
    uint64_t h, const uint64_t* power, const uint64_t* offset, bool prepend) {
    for (uint64_t k = h; k > 1; --k) {
        for (uint64_t x = threadIdx.x; x < d; x += blockDim.x) first[x] = v[x] / T(k);
        __syncthreads();
        T* a = first; T* b = second;
        for (uint64_t level = 1; level < k; ++level) {
            const uint64_t previous = power[level];
            for (uint64_t x = threadIdx.x; x < power[level + 1]; x += blockDim.x) {
                const uint64_t parent = prepend ? x % previous : x / d;
                const uint64_t c = prepend ? x / previous : x % d;
                const T value = (state[offset[level] + parent] + a[parent]) * v[c] / T(k - level);
                if (level + 1 == k) state[offset[k] + x] += value;
                else b[x] = value;
            }
            __syncthreads();
            T* temp = a; a = b; b = temp;
        }
    }
    for (uint64_t x = threadIdx.x; x < d; x += blockDim.x) state[1 + x] += v[x];
    __syncthreads();
}

template<typename T>
__global__ void scan_kernel(const T* increments, T* prefixes, T* suffixes, T* scratch, T* output,
    uint64_t batch, uint64_t d, uint64_t n, uint64_t h, uint64_t plen, uint64_t qlen,
    uint64_t stride, uint64_t output_stride, bool scalar, bool reverse,
    const uint64_t* power, const uint64_t* offset, bool local_state) {
    extern __shared__ unsigned char scan_raw[];
    for (uint64_t sample = blockIdx.x; sample < batch; sample += gridDim.x) {
        T* state = local_state ? reinterpret_cast<T*>(scan_raw) : scratch + sample * stride;
        T* work = state + qlen;
        for (uint64_t x = threadIdx.x; x < qlen; x += blockDim.x) state[x] = T(x == 0);
        __syncthreads();
        for (uint64_t t = 0; t < n; ++t) {
            const uint64_t i = reverse ? n - 1 - t : t;
            T* destination = reverse ? suffixes + sample * stride + (i + 1) * qlen : prefixes + sample * stride + i * plen;
            for (uint64_t x = threadIdx.x; x < (reverse ? qlen : plen); x += blockDim.x) destination[x] = state[x];
            __syncthreads();
            fused_step(state, increments + sample * stride + i * d, work, work + power[h], d, h, power, offset, reverse);
        }
        if (!reverse && output) {
            for (uint64_t x = threadIdx.x + (scalar ? 0 : 1); x < qlen; x += blockDim.x)
                output[sample * output_stride + x - (scalar ? 0 : 1)] = state[x];
        }
        __syncthreads();
    }
}

template<typename T>
void prepare_scans(const T* path, T* increments, T* prefixes, T* suffixes, T* output, T* work,
    uint64_t count, uint64_t dimension, uint64_t length, const Layout& l, uint64_t n, uint64_t plen,
    uint64_t qlen, uint64_t stride, uint64_t output_stride, bool scalar, bool ta, bool ll, T end_time,
    const uint64_t* power, const uint64_t* offset, bool local_scan, unsigned threads, uint64_t shared,
    cudaStream_t stream) {
    if (l.scan_degree == 1) {
        linear_factors_kernel<<<make_cuda_1d_grid(mul(count, mul(n + 1, l.d)), 256), 256, 0, stream>>>(
            path, increments, prefixes, suffixes, output, count, dimension, length, l.d, n,
            plen, qlen, stride, output_stride, scalar, ta, ll, end_time);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    increments_kernel<<<make_cuda_1d_grid(mul(count, mul(n, l.d)), 256), 256, 0, stream>>>(
        path, increments, count, dimension, length, l.d, n, stride, ta, ll, end_time);
    CUDA_CHECK(cudaGetLastError());
    for (bool reverse : {false, true}) {
        scan_kernel<<<make_cuda_1d_grid(count, 1), threads, shared, stream>>>(increments, prefixes, suffixes,
            work, output, count, l.d, n, l.scan_degree, plen, qlen, stride, output_stride, scalar, reverse,
            power, offset, local_scan);
        CUDA_CHECK(cudaGetLastError());
    }
}

template<typename T> struct FactorCoefficients {
    T inverse[64], factorial[64];
    FactorCoefficients() {
        inverse[0] = 0; factorial[0] = 1;
        for (int i = 1; i < 64; ++i) {
            inverse[i] = T(1) / T(i);
            factorial[i] = factorial[i - 1] / T(i);
        }
    }
};

template<typename T>
__device__ T coefficient_right(const T* suffix, const T* v, uint64_t word, uint64_t d,
    uint64_t j, uint64_t b, const FactorCoefficients<T>& coefficients) {
    uint64_t index = 0, previous = 1, offset = 1;
    T value = 1;
    for (uint64_t level = 1; level <= b; ++level) {
        const uint64_t channel = word % d; word /= d;
        index += channel * previous;
        value = suffix[offset + index] + v[channel] * value * coefficients.inverse[j + b - level + 2];
        previous *= d; offset += previous;
    }
    return value * coefficients.factorial[j + 1];
}

template<typename T>
__global__ void coefficient_factors_kernel(const T* prefixes, const T* suffixes, const T* increments,
    T* left, T* right, uint64_t batch, uint64_t d, uint64_t plen, uint64_t qlen,
    uint64_t a, uint64_t b, uint64_t p, uint64_t q, uint64_t base, uint64_t rows,
    uint64_t stride, const uint64_t* offset, FactorCoefficients<T> coefficients) {
    const unsigned lane = threadIdx.x % 32;
    for (uint64_t task = uint64_t(blockIdx.x) * 8 + threadIdx.x / 32; task < batch * rows; task += uint64_t(gridDim.x) * 8) {
        const uint64_t sample = task / rows, row = task % rows, i = (base + row) / a, j = (base + row) % a;
        const T* v = increments + sample * stride + i * d;
        const T* prefix = prefixes + sample * stride + i * plen + offset[a - 1 - j];
        const T* suffix = suffixes + sample * stride + (i + 1) * qlen;
        for (uint64_t word = lane; word < p + q; word += 32) {
            if (word < p) {
                uint64_t index = word;
                T value = 1;
                for (uint64_t level = 0; level <= j; ++level) { value *= v[index % d]; index /= d; }
                left[sample * stride + row * p + word] = prefix[index] * value;
            } else right[sample * stride + row * q + word - p] = coefficient_right(suffix, v, word - p, d, j, b, coefficients);
        }
    }
}

template<typename T>
__global__ void zero_adjoints_kernel(T* data, uint64_t batch, uint64_t width, uint64_t stride) {
    for (uint64_t x = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; x < batch * width;
        x += uint64_t(gridDim.x) * blockDim.x)
        data[(x / width) * stride + x % width] = 0;
}

template<typename T> struct CudaMatrices {
    cublasHandle_t handle;
    uint64_t batch;
    void gemm(Matrix<T> a, Matrix<T> b, Matrix<T> c, bool first) {
        const T beta = first ? T(0) : T(1);
        const auto op_a = a.rs == 1 ? CUBLAS_OP_T : CUBLAS_OP_N;
        const auto op_b = b.rs == 1 ? CUBLAS_OP_T : CUBLAS_OP_N;
        constexpr auto dtype = std::is_same_v<T, float> ? CUDA_R_32F : CUDA_R_64F;
        const auto compute = std::is_same_v<T, float> ? CUBLAS_COMPUTE_32F_PEDANTIC : CUBLAS_COMPUTE_64F_PEDANTIC;
        const T alpha = 1;
        if (batch == 1) blas_check(cublasGemmEx_64(handle, op_b, op_a, b.cols, a.rows, a.cols, &alpha,
            b.data, dtype, b.leading_dimension(), a.data, dtype, a.leading_dimension(), &beta, c.data, dtype, c.rs, compute, CUBLAS_GEMM_DEFAULT));
        else blas_check(cublasGemmStridedBatchedEx_64(handle, op_b, op_a, b.cols, a.rows, a.cols, &alpha,
            b.data, dtype, b.leading_dimension(), b.bs, a.data, dtype, a.leading_dimension(), a.bs, &beta, c.data, dtype, c.rs, c.bs,
            batch, compute, CUBLAS_GEMM_DEFAULT));
    }
};

#include "prefix_suffix/cu_prefix_suffix_split_k.cuh"
#include "prefix_suffix/cu_prefix_suffix_legendre.cuh"
#include "prefix_suffix/cu_prefix_suffix_midpoint.cuh"
#include "prefix_suffix/cu_prefix_suffix_correction.cuh"
} // namespace

void release_prefix_suffix_state() {
    prefix_suffix_workspaces().release();
}

template<bool Backward, typename T>
void signature_prefix_suffix_correction_cuda(const T* path, T* out, const T* deriv, uint64_t batch,
    uint64_t dimension, uint64_t length, uint64_t degree, bool ta, T end_time, bool scalar, cudaStream_t stream,
    uint64_t split, const T* correction, uint64_t correction_len, uint64_t batch_stride, uint64_t segment_stride) {
    gpu_correction::compute<Backward>(path, out, deriv, batch, dimension, length, degree, ta, end_time, scalar,
        stream, split, correction, correction_len, batch_stride, segment_stride);
}

template void signature_prefix_suffix_correction_cuda<false, float>(const float*, float*, const float*, uint64_t, uint64_t, uint64_t, uint64_t, bool, float, bool, cudaStream_t, uint64_t, const float*, uint64_t, uint64_t, uint64_t);
template void signature_prefix_suffix_correction_cuda<true, float>(const float*, float*, const float*, uint64_t, uint64_t, uint64_t, uint64_t, bool, float, bool, cudaStream_t, uint64_t, const float*, uint64_t, uint64_t, uint64_t);
template void signature_prefix_suffix_correction_cuda<false, double>(const double*, double*, const double*, uint64_t, uint64_t, uint64_t, uint64_t, bool, double, bool, cudaStream_t, uint64_t, const double*, uint64_t, uint64_t, uint64_t);
template void signature_prefix_suffix_correction_cuda<true, double>(const double*, double*, const double*, uint64_t, uint64_t, uint64_t, uint64_t, bool, double, bool, cudaStream_t, uint64_t, const double*, uint64_t, uint64_t, uint64_t);

template<typename T>
void signature_prefix_suffix_backprop_cuda(const T* path, T* out, const T* deriv, uint64_t batch,
    uint64_t dimension, uint64_t length, uint64_t degree, bool ta, bool ll, T end_time, bool scalar, cudaStream_t stream, uint64_t ps_split) {
    if (!dimension) throw std::invalid_argument("path has zero channels");
    int device = 0; CUDA_CHECK(cudaGetDevice(&device));
    const uint64_t d = add(mul(dimension, ll ? 2 : 1), ta ? 1 : 0), points = ll && length ? add(length, length - 1) : length;
    Layout l(d, degree, ps_split);
    const uint64_t sig_stride = l.offset[degree + 1] - (scalar ? 0 : 1), path_stride = mul(length, dimension);
    mul(mul(batch, sig_stride), sizeof(T)); mul(mul(batch, path_stride), sizeof(T));
    if (!batch || !path_stride) return;
    if (points < 2 || degree < 2 || d == 1) {
        cuda_detail::trivial_backprop_kernel<<<make_cuda_1d_grid(mul(batch, path_stride), 256), 256, 0, stream>>>(
            path, deriv, out, batch, dimension, length, d, degree, sig_stride, scalar, ll);
        CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }
    if (degree >= 4
        && allow_automatic(degree >= 7 && points > 1024)
        && !option("PYSIGLIB_PS_FACTOR_BYTES", 0)
        && gpu_legendre::compute<true>(path, deriv, out, l, device, batch, points - 1, scalar, stream, dimension, ta, ll, end_time, unsigned(ps_split))) return;
    if (degree <= 3 && !ta && !ll
        && (!ps_split || ps_split == 2 || (degree == 2 && ps_split == 1))
        && allow_automatic()
        && !option("PYSIGLIB_PS_FACTOR_BYTES", 0)) {
        if (degree == 2 && d <= 64) {
            signature_degree_two_backprop_cuda(path, deriv, out, batch, d, length, sig_stride, scalar, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return;
        }
        if (gpu_midpoint::fits<T>(l, points - 1)) {
            gpu_midpoint::compute<true>(path, deriv, out, l, device, batch, points - 1, scalar, stream);
            return;
        }
    }
    const uint64_t n = points - 1, qlen = l.offset[l.scan_degree + 1], scan_power = l.power[l.scan_degree];
    const uint64_t maxp = l.power[l.left_degree(degree)], maxq = l.power[l.right_degree(degree)];
    const uint64_t factor_bytes = option("PYSIGLIB_PS_FACTOR_BYTES", (batch >= 8 ? 32ULL : 128ULL) << 20);
    const uint64_t rows = std::max<uint64_t>(1, std::min(mul(n, l.left_degree(degree)),
        factor_bytes / mul(mul(2, add(maxp, maxq)), sizeof(T))));
    const uint64_t temporary = l.offset[std::max(l.scan_degree, l.left_degree(degree)) + 1];
    const uint64_t slots = std::max<uint64_t>(1, std::min({n, uint64_t(256), factor_bytes / mul(mul(4, temporary), sizeof(T))}));
    const uint64_t inc_count = mul(n, d), scan_count = mul(add(n, 1), qlen);
    const uint64_t scan_size = add(qlen, mul(2, scan_power));
    const bool local_scan = scan_size <= 32768 / sizeof(T);
    const uint64_t work_count = std::max({local_scan ? 0 : scan_size,
        qlen <= 32768 / (3 * sizeof(T)) ? 0 : mul(3, qlen), mul(4, mul(slots, temporary))});
    uint64_t stride = add(add(mul(2, inc_count), mul(4, scan_count)), work_count);
    stride = add(stride, mul(rows, add(add(maxp, maxq), std::min(maxp, maxq))));
    stride = mul(add(stride, 63) / 64, 64);
    const uint64_t metadata_bytes = mul(add(l.power.size(), l.offset.size()), sizeof(uint64_t));
    const FactorCoefficients<T> coefficients;
    const unsigned scan_threads = scan_power <= 64 ? 32 : 128;
    const uint64_t scan_shared = local_scan ? scan_size * sizeof(T) : 0;
    with_factor_workspace<T>(l, device, batch, 32, stride, mul(add(metadata_bytes, 255) / 256, 256),
        4ULL << 20, false, "prefix-suffix backprop", stream,
        [&](cublasHandle_t handle, uint64_t capacity, T* memory, uint64_t* power, uint64_t* offset) {
        for (uint64_t base_batch = 0; base_batch < batch; base_batch += capacity) {
            const uint64_t count = std::min(capacity, batch - base_batch);
            T* inc = memory; T* prefixes = inc + inc_count; T* suffixes = prefixes + scan_count;
            T* dprefix = suffixes + scan_count; T* dsuffix = dprefix + scan_count;
            T* dinc = dsuffix + scan_count; T* work = dinc + inc_count;
            T* left = work + work_count; T* right = left + rows * maxp; T* extra = right + rows * maxq;
            T* dleft = maxp >= maxq ? left : extra;
            T* dright = maxp >= maxq ? extra : right;
            const T* input = path + base_batch * path_stride;
            const T* gradient = deriv + base_batch * sig_stride;
            CudaMatrices<T> matrices{handle, count};
            const uint64_t zero_count = add(mul(2, scan_count), inc_count);
            zero_adjoints_kernel<<<make_cuda_1d_grid(mul(count, zero_count), 256), 256, 0, stream>>>(
                dprefix, count, zero_count, stride);
            CUDA_CHECK(cudaGetLastError());
            prepare_scans(input, inc, prefixes, suffixes, static_cast<T*>(nullptr), work,
                count, dimension, length, l, n, qlen, qlen, stride, stride, true, ta, ll,
                end_time, power, offset, local_scan, scan_threads, scan_shared, stream);
            for (uint64_t k = l.scan_degree + 1; k <= degree; ++k) {
                const uint64_t a = l.left_degree(k), b = l.right_degree(k), p = l.power[a], q = l.power[b], total = mul(n, a);
                for (uint64_t base = 0; base < total; base += rows) {
                    const uint64_t nr = std::min(rows, total - base);
                    coefficient_factors_kernel<<<make_cuda_1d_grid(mul(count, nr), 8), 256, 0, stream>>>(
                        prefixes, suffixes, inc, left, right, count, d, qlen, qlen, a, b, p, q, base, nr, stride, offset, coefficients);
                    CUDA_CHECK(cudaGetLastError());
                    T* g = const_cast<T*>(gradient + l.offset[k] - !scalar);
                    auto left_derivative = [&] {
                        matrices.gemm(Matrix<T>{right, nr, q, q, 1, stride}, Matrix<T>{g, q, p, 1, q, sig_stride},
                            Matrix<T>{dleft, nr, p, p, 1, stride}, true);
                    };
                    auto right_derivative = [&] {
                        matrices.gemm(Matrix<T>{left, nr, p, p, 1, stride}, Matrix<T>{g, p, q, q, 1, sig_stride},
                            Matrix<T>{dright, nr, q, q, 1, stride}, true);
                    };
                    if (maxp >= maxq) { right_derivative(); left_derivative(); }
                    else { left_derivative(); right_derivative(); }
                    const uint64_t segments = (base + nr - 1) / a - base / a + 1;
                    const uint64_t active_slots = std::min(slots, segments);
                    cuda_detail::factors_backprop_kernel<T><<<make_cuda_1d_grid(mul(count, active_slots), 1), 128, 0, stream>>>(
                        prefixes, suffixes, inc, dleft, dright, dprefix, dsuffix, dinc, work,
                        count, d, qlen, a, b, base, nr, active_slots, temporary, stride, power, offset);
                    CUDA_CHECK(cudaGetLastError());
                }
            }
            auto reverse_scan = [&]<bool Prepend>() {
                const bool seed = Prepend != (l.prefix_degree == l.scan_degree);
                const unsigned h = unsigned(seed ? l.scan_degree : Prepend ? l.right_degree(degree) : l.prefix_degree);
                if (!h) return;
                const uint64_t words = l.offset[h + 1];
                const bool local = words <= 32768 / (3 * sizeof(T));
                cuda_detail::scans_backprop_kernel<Prepend><<<make_cuda_1d_grid(count, 1), scan_threads,
                    local ? 3 * words * sizeof(T) : 0, stream>>>(Prepend ? suffixes : prefixes, inc,
                    Prepend ? dsuffix : dprefix, gradient, dinc, work, count, d, n, h, qlen, stride, sig_stride,
                    scalar, power, offset, local, words, seed);
                CUDA_CHECK(cudaGetLastError());
            };
            reverse_scan.template operator()<false>();
            reverse_scan.template operator()<true>();
            cuda_detail::path_backprop_kernel<<<make_cuda_1d_grid(mul(count, path_stride), 256), 256, 0, stream>>>(
                dinc, out + base_batch * path_stride, count, dimension, length, d, n, stride, ll);
            CUDA_CHECK(cudaGetLastError());
        }
    });
}

template<typename T>
void signature_prefix_suffix_cuda(const T* path, T* out, uint64_t batch, uint64_t dimension, uint64_t length,
    uint64_t degree, bool ta, bool ll, T end_time, bool scalar, cudaStream_t stream, uint64_t ps_split) {
    if (!dimension) throw std::invalid_argument("path has zero channels");
    int device = 0; CUDA_CHECK(cudaGetDevice(&device));
    const uint64_t d = add(mul(dimension, ll ? 2 : 1), ta ? 1 : 0), points = ll && length ? add(length, length - 1) : length;
    Layout l(d, degree, ps_split);
    const uint64_t output_stride = l.offset[degree + 1] - (scalar ? 0 : 1), path_stride = mul(length, dimension);
    mul(mul(batch, output_stride), sizeof(T)); mul(mul(batch, path_stride), sizeof(T));
    if (!batch || !output_stride) return;
    if (points < 2 || degree < 2 || points == 2 || d == 1) {
        trivial_kernel<<<make_cuda_1d_grid(mul(batch, output_stride), 256), 256, 0, stream>>>(path, out, batch, dimension, length, d, points, degree, output_stride, scalar, ta, ll, end_time);
        CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }
    if (degree >= 4
        && allow_automatic(degree >= 7 && points > 1024)
        && !option("PYSIGLIB_PS_FACTOR_BYTES", 0)
        && gpu_legendre::compute<false>(path, static_cast<const T*>(nullptr), out, l, device, batch,
            points - 1, scalar, stream, dimension, ta, ll, end_time, unsigned(ps_split))) return;
    if (degree <= 3 && !ta && !ll
        && (!ps_split || ps_split == 2 || (degree == 2 && ps_split == 1))
        && allow_automatic()
        && !option("PYSIGLIB_PS_FACTOR_BYTES", 0)) {
        if (degree == 3 && points > 128 && d >= 6 && d <= (std::is_same_v<T, double> ? 16 : 24)) {
            gpu_midpoint::cubic_forward(path, out, l, device, batch, points - 1, scalar, stream);
            return;
        }
        if (d <= 4 || (degree == 2 && d <= 8 && (std::is_same_v<T, double> || points <= 257)) || (d <= 8 && points <= 257)) {
            gpu_midpoint::direct<<<make_cuda_1d_grid(mul(batch, output_stride), 4), 128, 0, stream>>>(
                path, out, batch, points - 1, unsigned(d), output_stride, scalar);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return;
        }
        if (gpu_midpoint::fits<T>(l, points - 1)) {
            gpu_midpoint::compute<false>(path, static_cast<const T*>(nullptr), out, l, device, batch, points - 1,
                scalar, stream);
            return;
        }
    }
    const uint64_t n = points - 1, plen = l.offset[l.prefix_degree + 1], qlen = l.offset[l.scan_degree + 1];
    const uint64_t scan_power = l.power[l.scan_degree];
    const uint64_t maxp = l.power[l.left_degree(degree)], maxq = l.power[l.right_degree(degree)];
    const uint64_t rows = std::max<uint64_t>(1, std::min(mul(n, l.left_degree(degree)), option("PYSIGLIB_PS_FACTOR_BYTES", 128ULL << 20) / mul(add(maxp, maxq), sizeof(T))));
    const FactorCoefficients<T> coefficients;
    const uint64_t inc_count = mul(n, d), p_count = mul(add(n, 1), plen), q_count = mul(add(n, 1), qlen);
    const uint64_t scan_size = add(qlen, mul(2, scan_power));
    const bool local_scan = mul(scan_size, sizeof(T)) <= 32768;
    const uint64_t scan_shared = local_scan ? mul(scan_size, sizeof(T)) : 0;
    const unsigned scan_threads = scan_power <= 64 ? 32 : 128;
    const uint64_t scan_work = local_scan || l.scan_degree == 1 ? 0 : scan_size;
    uint64_t stride = add(add(inc_count, add(p_count, q_count)), add(scan_work, mul(rows, add(maxp, maxq))));
    const uint64_t metadata_bytes = mul(add(l.power.size(), l.offset.size()), sizeof(uint64_t));
    // Align each sample and the metadata for cuBLAS and uint64_t access.
    stride = add(stride, 63) / 64 * 64;
    with_factor_workspace<T>(l, device, batch, degree <= 6 ? 256 : 32, stride, mul(add(metadata_bytes, 255) / 256, 256),
        0, false, "prefix-suffix", stream,
        [&](cublasHandle_t handle, uint64_t capacity, T* memory, uint64_t* power, uint64_t* offset) {
        for (uint64_t base_batch = 0; base_batch < batch; base_batch += capacity) {
            const uint64_t count = std::min(capacity, batch - base_batch);
            T* inc = memory; T* prefixes = inc + inc_count; T* suffixes = prefixes + p_count;
            T* work = suffixes + q_count; T* left = work + scan_work; T* right = left + rows * maxp;
            T* output = out + base_batch * output_stride;
            prepare_scans(path + base_batch * path_stride, inc, prefixes, suffixes, output, work,
                count, dimension, length, l, n, plen, qlen, stride, output_stride, scalar, ta, ll,
                end_time, power, offset, local_scan, scan_threads, scan_shared, stream);
            CudaMatrices<T> matrices{handle, count};
            for (uint64_t k = l.scan_degree + 1; k <= degree; ++k) {
                const uint64_t a = l.left_degree(k), b = l.right_degree(k), p = l.power[a], q = l.power[b], total = mul(n, a);
                for (uint64_t base = 0; base < total; base += rows) {
                    const uint64_t nr = std::min(rows, total - base);
                    coefficient_factors_kernel<<<make_cuda_1d_grid(mul(count, nr), 8), 256, 0, stream>>>(
                        prefixes, suffixes, inc, left, right, count, d, plen, qlen, a, b, p, q, base, nr, stride, offset, coefficients);
                    CUDA_CHECK(cudaGetLastError());
                    T* result = output + l.offset[k] - !scalar;
                    matrices.gemm({left, p, nr, 1, p, stride}, {right, nr, q, q, 1, stride},
                        {result, p, q, q, 1, output_stride}, base == 0);
                }
            }
        }
    });
}
template void signature_prefix_suffix_cuda<float>(const float*, float*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, float, bool, cudaStream_t, uint64_t);
template void signature_prefix_suffix_backprop_cuda<float>(const float*, float*, const float*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, float, bool, cudaStream_t, uint64_t);
template void signature_prefix_suffix_cuda<double>(const double*, double*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, double, bool, cudaStream_t, uint64_t);
template void signature_prefix_suffix_backprop_cuda<double>(const double*, double*, const double*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, double, bool, cudaStream_t, uint64_t);
