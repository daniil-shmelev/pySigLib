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

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace cusig_lasso {

inline constexpr uint32_t kMaxTargets = 10;
inline constexpr uint32_t kProjPanels = 4;
inline constexpr uint32_t kLeafPlanes = kProjPanels + 1;       // 5: 4 means + 1 rem
inline constexpr uint32_t kBoxPlanes = 2 * kProjPanels + 1;    // 9: 4 (mid, halfwidth) + 1 max_rem
inline constexpr uint32_t kGroupWidth = 8;
inline constexpr uint32_t kBlockSize = 256;

struct PairU32 {
    uint32_t first;
    uint32_t second;
};

struct HitTriple {
    uint32_t first;
    uint32_t second;
    uint32_t third;
};

struct ContractTile {
    uint32_t mb_idx;       // index into surv_mb (for q=2) or pref_idx (for q=1)
    uint16_t a[4];
    uint16_t cnt;
    uint16_t pad;
    uint16_t t_mask[4];
    float nb_env[4];       // upper bound on max_t (s_nb_dot[u][t] / mul[t])
    float he_env[4];       // upper bound on max_t (s_he_dot[u][t] / mul[t])
};

struct GpuQueryParams {
    uint64_t n;
    uint64_t n_pad;
    uint64_t l;
    uint64_t d;
    uint32_t n_targets;
    uint32_t single_mode;
    uint32_t count_bounds;
    double rounding;
    double slack;
    double tiny;
    double r_scale;
    double scale_q;
    double score_scale;
    double pad_f;
    double mul[kMaxTargets];
    double tiny_f[kMaxTargets];
};

__device__ __forceinline__ double nextafter_up_d(double x) {
    return ::nextafter(x, __longlong_as_double(0x7ff0000000000000LL));
}

__device__ __forceinline__ uint16_t upper_bf16_from_double(double x) {
    if (!(x > 0.0)) return 0;
    float f = __double2float_ru(x);
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u) return static_cast<uint16_t>(u >> 16);
    return static_cast<uint16_t>((u + 0xFFFFu) >> 16);
}

__device__ __forceinline__ float bf16_to_float(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ void atomic_max_nonneg_float(float* addr, float val) {
    if (!(val > 0.0f)) return;
    int ival = __float_as_int(val);
    int* iaddr = reinterpret_cast<int*>(addr);
    if (*iaddr < ival) atomicMax(iaddr, ival);
}

__device__ __forceinline__ void atomic_max_double(double* addr, double val) {
    if (!(val > 0.0)) return;
    auto* uaddr = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *uaddr;
    while (__longlong_as_double(static_cast<long long>(old)) < val) {
        unsigned long long desired = static_cast<unsigned long long>(__double_as_longlong(val));
        unsigned long long prev = atomicCAS(uaddr, old, desired);
        if (prev == old) break;
        old = prev;
    }
}

__device__ __forceinline__ float4 load_f4(const float* ptr, uint64_t i4) {
    return reinterpret_cast<const float4*>(ptr)[i4];
}

__device__ __forceinline__ void store_f4(float* ptr, uint64_t i4, float4 v) {
    reinterpret_cast<float4*>(ptr)[i4] = v;
}

__device__ __forceinline__ float fma4_ru(float4 a, float4 b, float acc) {
    acc = __fmaf_ru(a.x, b.x, acc);
    acc = __fmaf_ru(a.y, b.y, acc);
    acc = __fmaf_ru(a.z, b.z, acc);
    acc = __fmaf_ru(a.w, b.w, acc);
    return acc;
}

__device__ __forceinline__ float4 mul4_ru(float4 a, float4 b) {
    return make_float4(__fmul_ru(a.x, b.x), __fmul_ru(a.y, b.y), __fmul_ru(a.z, b.z), __fmul_ru(a.w, b.w));
}

__device__ __forceinline__ float warp_reduce_sum_f_ru(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v = __fadd_ru(v, __shfl_down_sync(0xffffffffu, v, offset));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_f(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ float block_reduce_sum_f_ru(float v, float* smem_warp) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    v = warp_reduce_sum_f_ru(v);
    if (lane == 0) smem_warp[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const uint32_t n_warps = blockDim.x >> 5;
        total = (lane < n_warps) ? smem_warp[lane] : 0.0f;
        total = warp_reduce_sum_f_ru(total);
    }
    return total;
}

__device__ __forceinline__ float block_reduce_sum_f(float v, float* smem_warp) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    v = warp_reduce_sum_f(v);
    if (lane == 0) smem_warp[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const uint32_t n_warps = blockDim.x >> 5;
        total = (lane < n_warps) ? smem_warp[lane] : 0.0f;
        total = warp_reduce_sum_f(total);
    }
    return total;
}

__device__ __forceinline__ double warp_reduce_sum_d(double v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ double warp_reduce_max_d(double v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        double o = __shfl_down_sync(0xffffffffu, v, offset);
        v = fmax(v, o);
    }
    return v;
}

__device__ __forceinline__ double block_reduce_sum_d(double v, double* smem_warp) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    v = warp_reduce_sum_d(v);
    if (lane == 0) smem_warp[warp] = v;
    __syncthreads();
    double total = 0.0;
    if (warp == 0) {
        const uint32_t n_warps = blockDim.x >> 5;
        total = (lane < n_warps) ? smem_warp[lane] : 0.0;
        total = warp_reduce_sum_d(total);
    }
    return total;
}

__device__ __forceinline__ uint64_t suffix_plane_dev(uint64_t m, uint64_t q, uint64_t a) {
    return (q - 1) * (2 * m - q) / 2 + a - 1;
}

// =========================================================================
// Preparation & Validation Kernels (Coalesced Shared-Memory Tiling!)
// =========================================================================

template<typename T>
__global__ void validate_y_kernel(const T* y, double* y_out, uint64_t total, uint32_t loss, int* err_code) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const double v = static_cast<double>(y[idx]);
    if (!isfinite(v)) { atomicMin(err_code, 1); return; }
    if (loss == 1 && v != 0.0 && v != 1.0) { atomicMin(err_code, 2); return; }
    if (loss == 2 && (v < 0.0 || floor(v) != v)) { atomicMin(err_code, 3); return; }
    y_out[idx] = v;
}

template<typename T>
__global__ void check_finite_array_kernel(const T* data, uint64_t count, int* err_code) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    if (!isfinite(static_cast<double>(data[idx]))) atomicMin(err_code, 1);
}

// Coalesced path total-variation kernel:
// - For d <= 32: 1 warp per sample loads contiguous chunks of path into dynamic shared memory (100% coalesced,
//   zero wasted lanes, zero per-step warp reductions -> 1 single warp_reduce_sum_d at the end!).
// - For 32 < d <= 128: caches prev row in 4 registers per lane (halving DRAM reads).
// Launch with 4 warps/block (128 threads), dynamic smem = (d <= 32 ? 4 * 544 * sizeof(T) : 0).
template<typename T>
__global__ void compute_variation_kernel(
    const T* __restrict__ path,
    double* __restrict__ total_v,
    double* __restrict__ inv_v,
    uint64_t n, uint64_t length, uint64_t d,
    int* __restrict__ err_code
) {
    const uint64_t warp_global = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t warp_in_blk = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (warp_global >= n) return;
    const T* sample = path + warp_global * length * d;

    bool bad = false;
    double total = 0.0;
    const uint64_t segments = length - 1;

    if (segments == 0) {
        for (uint64_t a = lane; a < d; a += 32) {
            if (!isfinite(static_cast<double>(sample[a]))) bad = true;
        }
    } else if (d <= 32) {
        extern __shared__ unsigned char smem_raw[];
        T* s_w = reinterpret_cast<T*>(smem_raw) + static_cast<size_t>(warp_in_blk) * 544;
        const uint32_t chunk_segs = (d <= 16) ? 32u : 16u;
        double my_total = 0.0;

        for (uint64_t j0 = 0; j0 < segments; j0 += chunk_segs) {
            const uint32_t cur_segs = static_cast<uint32_t>((j0 + chunk_segs <= segments) ? chunk_segs : (segments - j0));
            const uint32_t elems = static_cast<uint32_t>((cur_segs + 1) * d);
            const T* base = sample + j0 * d;
            for (uint32_t k = lane; k < elems; k += 32) s_w[k] = base[k];
            __syncwarp();

            if (lane < cur_segs) {
                const T* r0 = s_w + static_cast<size_t>(lane) * d;
                const T* r1 = r0 + d;
                double seg_max = 0.0;
                for (uint64_t a = 0; a < d; ++a) {
                    const double pv = static_cast<double>(r0[a]);
                    const double nv = static_cast<double>(r1[a]);
                    if (!isfinite(pv) || !isfinite(nv)) bad = true;
                    const double diff = nv - pv;
                    if (!isfinite(diff)) bad = true;
                    seg_max = fmax(seg_max, fabs(diff));
                }
                my_total += seg_max;
            }
            __syncwarp();
        }
        total = warp_reduce_sum_d(my_total);
        if (lane == 0 && !isfinite(total)) bad = true;
    } else if (d <= 128) {
        double prev[4];
        #pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
            const uint64_t a = lane + r * 32;
            prev[r] = (a < d) ? static_cast<double>(sample[a]) : 0.0;
            if (a < d && !isfinite(prev[r])) bad = true;
        }
        for (uint64_t j = 0; j < segments; ++j) {
            double seg_max = 0.0;
            const T* next_row = sample + (j + 1) * d;
            #pragma unroll
            for (uint32_t r = 0; r < 4; ++r) {
                const uint64_t a = lane + r * 32;
                if (a < d) {
                    const double nv = static_cast<double>(next_row[a]);
                    if (!isfinite(nv)) bad = true;
                    const double diff = nv - prev[r];
                    if (!isfinite(diff)) bad = true;
                    seg_max = fmax(seg_max, fabs(diff));
                    prev[r] = nv;
                }
            }
            seg_max = warp_reduce_max_d(seg_max);
            if (lane == 0) {
                total += seg_max;
                if (!isfinite(total)) bad = true;
            }
        }
    } else {
        for (uint64_t a = lane; a < d; a += 32) {
            if (!isfinite(static_cast<double>(sample[a]))) bad = true;
        }
        for (uint64_t j = 0; j < segments; ++j) {
            const T* prev_row = sample + j * d;
            const T* next_row = sample + (j + 1) * d;
            double seg_max = 0.0;
            for (uint64_t a = lane; a < d; a += 32) {
                const double nv = static_cast<double>(next_row[a]);
                const double pv = static_cast<double>(prev_row[a]);
                if (!isfinite(nv)) bad = true;
                const double diff = nv - pv;
                if (!isfinite(diff)) bad = true;
                seg_max = fmax(seg_max, fabs(diff));
            }
            seg_max = warp_reduce_max_d(seg_max);
            if (lane == 0) {
                total += seg_max;
                if (!isfinite(total)) bad = true;
            }
        }
    }

    if (__any_sync(0xffffffffu, bad)) {
        if (lane == 0) atomicMin(err_code, 1);
        return;
    }
    if (lane == 0) {
        total_v[warp_global] = total;
        inv_v[warp_global] = (total != 0.0) ? (1.0 / total) : 0.0;
    }
}

// Coalesced shared-memory-tiled increment extraction:
// Block dim: (32, 8) = 256 threads. Grid: (ceil(n_pad / 32), ceil(eff_d / 32)).
template<typename T>
__global__ void extract_increments_tiled_kernel(
    const T* __restrict__ path,
    const double* __restrict__ total_v,
    const double* __restrict__ inv_v,
    double* __restrict__ inc_raw_d,
    double* __restrict__ ch_energy,
    const uint64_t* __restrict__ active_letters,
    uint64_t n, uint64_t n_pad, uint64_t length, uint64_t d, uint64_t eff_d
) {
    const uint64_t i0 = static_cast<uint64_t>(blockIdx.x) * 32;
    const uint64_t s0 = static_cast<uint64_t>(blockIdx.y) * 32;
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint64_t l = length - 1;
    const uint32_t ns = static_cast<uint32_t>((s0 + 32 <= eff_d) ? 32 : (eff_d - s0));

    __shared__ double s_tile[32][33];
    __shared__ double s_x0[32][33];
    __shared__ double s_tot[32];
    __shared__ double s_inv[32];
    __shared__ uint64_t s_ch[32];

    if (ty == 0) {
        const uint64_t gi = i0 + tx;
        s_tot[tx] = (gi < n) ? total_v[gi] : 0.0;
        s_inv[tx] = (gi < n) ? inv_v[gi] : 0.0;
        if (tx < ns) s_ch[tx] = active_letters ? active_letters[s0 + tx] : (s0 + tx);
    }
    __syncthreads();

    for (uint32_t si = ty; si < 32; si += 8) {
        const uint64_t gi = i0 + si;
        if (gi < n && tx < ns) {
            s_x0[si][tx] = static_cast<double>(path[gi * length * d + s_ch[tx]]);
        } else {
            s_x0[si][tx] = 0.0;
        }
    }
    __syncthreads();

    double prev_pos[4] = {0.0, 0.0, 0.0, 0.0};
    double energy[4] = {0.0, 0.0, 0.0, 0.0};
    const uint64_t gi_write = i0 + tx;
    const bool valid_i = (gi_write < n);
    const double tot = s_tot[tx];
    const double inv = s_inv[tx];
    const bool inv_fin = isfinite(inv);

    for (uint64_t j = 0; j < l; ++j) {
        for (uint32_t si = ty; si < 32; si += 8) {
            const uint64_t gi = i0 + si;
            if (gi < n && tx < ns) {
                s_tile[si][tx] = static_cast<double>(path[(gi * length + (j + 1)) * d + s_ch[tx]]);
            } else {
                s_tile[si][tx] = 0.0;
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
            const uint32_t u = ty + r * 8;
            if (u < ns && gi_write < n_pad) {
                double step = 0.0;
                if (valid_i) {
                    const double delta = s_tile[tx][u] - s_x0[tx][u];
                    const double pos = (tot != 0.0) ? (inv_fin ? (delta * inv) : (delta / tot)) : 0.0;
                    step = pos - prev_pos[r];
                    prev_pos[r] = pos;
                    energy[r] += step * step;
                }
                inc_raw_d[((s0 + u) * l + j) * n_pad + gi_write] = step;
            }
        }
        __syncthreads();
    }

    if (ch_energy) {
        #pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
            const uint32_t u = ty + r * 8;
            if (u < ns) {
                const double wsum = warp_reduce_sum_d(energy[r]);
                if (tx == 0 && wsum != 0.0) atomicAdd(&ch_energy[s0 + u], wsum);
            }
        }
    }
}

__global__ void compute_normalized_tv_kernel(
    const double* __restrict__ inc_raw_d,
    double* __restrict__ tv_out,
    uint64_t n, uint64_t n_pad, uint64_t l, uint64_t d
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double norm_tot = 0.0;
    for (uint64_t j = 0; j < l; ++j) {
        double seg_max = 0.0;
        for (uint64_t a = 0; a < d; ++a)
            seg_max = fmax(seg_max, fabs(inc_raw_d[(a * l + j) * n_pad + i]));
        norm_tot += seg_max;
    }
    tv_out[i] = norm_tot;
}

__global__ void permute_and_cast_increments_kernel(
    const double* __restrict__ inc_raw_d,
    double* __restrict__ inc_d,
    float* __restrict__ inc_f,
    float* __restrict__ tail_inc_f,
    const uint64_t* __restrict__ ext_of_int,
    uint64_t n, uint64_t n_pad, uint64_t l, uint64_t d
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t r = blockIdx.y;
    if (i >= n_pad || r >= d) return;
    const uint64_t src_r = ext_of_int ? ext_of_int[r] : r;
    float tv = 0.0f;
    for (uint64_t j = l; j-- > 0;) {
        const double v = (i < n) ? inc_raw_d[(src_r * l + j) * n_pad + i] : 0.0;
        const float vf = static_cast<float>(v);
        tv += vf;
        if (inc_d && inc_d != inc_raw_d) inc_d[(r * l + j) * n_pad + i] = v;
        if (inc_f) inc_f[(r * l + j) * n_pad + i] = vf;
        if (tail_inc_f) tail_inc_f[(r * l + j) * n_pad + i] = tv;
    }
}

__global__ void prepare_leaf_stats_kernel(
    const double* __restrict__ inc_d,
    float* __restrict__ term_norms,
    float* __restrict__ tail_l2,
    double* __restrict__ endpoints,
    float* __restrict__ leaf_boxes,
    uint64_t n, uint64_t n_pad, uint64_t l, uint64_t d,
    double err, double tiny_l
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t r = blockIdx.y;
    if (i >= n_pad || r >= d) return;

    if (i >= n) {
        term_norms[r * n_pad + i] = 0.0f;
        if (tail_l2) tail_l2[r * n_pad + i] = 0.0f;
        if (endpoints) endpoints[r * n_pad + i] = 0.0;
        if (leaf_boxes) {
            for (uint32_t p = 0; p < kLeafPlanes; ++p)
                leaf_boxes[(r * kLeafPlanes + p) * n_pad + i] = 0.0f;
        }
        return;
    }

    double norm_sq = 0.0, end_val = 0.0, tail_sq = 0.0;
    for (uint64_t j = l; j-- > 0;) {
        const double dx = inc_d[(r * l + j) * n_pad + i];
        norm_sq += dx * dx;
        end_val += dx;
        if (tail_l2 && j > 0) tail_sq += end_val * end_val;
    }
    if (endpoints) endpoints[r * n_pad + i] = end_val;
    const double nrm = sqrt(norm_sq + tiny_l) * (1.0 + err);
    term_norms[r * n_pad + i] = __double2float_ru(nrm);
    if (tail_l2) {
        const double ft = sqrt(tail_sq + end_val * end_val) * (1.0 + err) + err * static_cast<double>(l) * nrm;
        tail_l2[r * n_pad + i] = __double2float_ru(ft);
    }
    if (leaf_boxes) {
        double rem = 0.0;
        for (uint32_t p = 0; p < kProjPanels; ++p) {
            const uint64_t first = (p * l) / kProjPanels;
            const uint64_t stop = ((p + 1) * l) / kProjPanels;
            const double plen = static_cast<double>((stop > first) ? (stop - first) : 1);
            double mean = 0.0;
            for (uint64_t j = first; j < stop; ++j) mean += inc_d[(r * l + j) * n_pad + i];
            mean /= plen;
            const float mf = static_cast<float>(mean);
            leaf_boxes[(r * kLeafPlanes + p) * n_pad + i] = mf;
            const double diff = mean - static_cast<double>(mf);
            rem += plen * diff * diff;
            for (uint64_t j = first; j < stop; ++j) {
                const double delta = inc_d[(r * l + j) * n_pad + i] - mean;
                rem += delta * delta;
            }
        }
        leaf_boxes[(r * kLeafPlanes + kProjPanels) * n_pad + i] =
            __double2float_ru(sqrt(rem + DBL_MIN) * (1.0 + err));
    }
}

__global__ void prepare_compact_panels_kernel(
    const double* __restrict__ inc_d,
    uint16_t* __restrict__ leaf_panels,
    uint64_t n, uint64_t n_pad, uint64_t l, uint64_t d,
    uint64_t pw, uint64_t n_panels
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t r = blockIdx.y;
    if (i >= n_pad || r >= d) return;
    for (uint64_t g = 0; g < n_panels; ++g) {
        uint16_t code = 0;
        if (i < n) {
            const uint64_t j0 = g * pw;
            const uint64_t j1 = (j0 + pw < l) ? (j0 + pw) : l;
            for (uint64_t j = j0; j < j1; ++j) {
                const uint16_t c = upper_bf16_from_double(fabs(inc_d[(r * l + j) * n_pad + i]));
                if (c > code) code = c;
            }
        }
        leaf_panels[(r * n_panels + g) * n_pad + i] = code;
    }
}

__global__ void prepare_group_envelopes_kernel(
    const float* __restrict__ term_norms,
    const float* __restrict__ tail_l2,
    const uint16_t* __restrict__ leaf_panels,
    const float* __restrict__ leaf_boxes,
    float* __restrict__ root_norm,
    float* __restrict__ root_tail,
    float* __restrict__ group_norms,
    float* __restrict__ group_tail,
    uint16_t* __restrict__ group_panels,
    float* __restrict__ group_boxes,
    uint64_t n, uint64_t n_pad, uint64_t d, uint64_t n_groups, uint64_t n_panels
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_pad) return;
    float r_nrm = 0.0f, r_tl = 0.0f;
    for (uint64_t grp = 0; grp < n_groups; ++grp) {
        const uint64_t r0 = grp * kGroupWidth;
        const uint64_t r1 = (r0 + kGroupWidth < d) ? (r0 + kGroupWidth) : d;
        float gn = 0.0f, gt = 0.0f;
        for (uint64_t r = r0; r < r1; ++r) {
            gn = fmaxf(gn, term_norms[r * n_pad + i]);
            if (tail_l2) gt = fmaxf(gt, tail_l2[r * n_pad + i]);
        }
        if (group_norms) group_norms[grp * n_pad + i] = gn;
        if (group_tail) group_tail[grp * n_pad + i] = gt;
        r_nrm = fmaxf(r_nrm, gn);
        r_tl = fmaxf(r_tl, gt);
        if (group_panels && leaf_panels) {
            for (uint64_t p = 0; p < n_panels; ++p) {
                uint16_t gp = 0;
                for (uint64_t r = r0; r < r1; ++r) {
                    const uint16_t c = leaf_panels[(r * n_panels + p) * n_pad + i];
                    if (c > gp) gp = c;
                }
                group_panels[(grp * n_panels + p) * n_pad + i] = gp;
            }
        }
        if (group_boxes && leaf_boxes) {
            if (i >= n) {
                for (uint32_t pl = 0; pl < kBoxPlanes; ++pl)
                    group_boxes[(grp * kBoxPlanes + pl) * n_pad + i] = 0.0f;
            } else {
                for (uint32_t p = 0; p < kProjPanels; ++p) {
                    double lo = static_cast<double>(leaf_boxes[(r0 * kLeafPlanes + p) * n_pad + i]);
                    double hi = lo;
                    for (uint64_t r = r0 + 1; r < r1; ++r) {
                        const double v = static_cast<double>(leaf_boxes[(r * kLeafPlanes + p) * n_pad + i]);
                        lo = fmin(lo, v);
                        hi = fmax(hi, v);
                    }
                    const float mid = static_cast<float>(0.5 * (lo + hi));
                    const float hw = __double2float_ru(fmax(hi - static_cast<double>(mid), static_cast<double>(mid) - lo));
                    group_boxes[(grp * kBoxPlanes + 2 * p) * n_pad + i] = mid;
                    group_boxes[(grp * kBoxPlanes + 2 * p + 1) * n_pad + i] = hw;
                }
                float max_rem = 0.0f;
                for (uint64_t r = r0; r < r1; ++r)
                    max_rem = fmaxf(max_rem, leaf_boxes[(r * kLeafPlanes + kProjPanels) * n_pad + i]);
                group_boxes[(grp * kBoxPlanes + (kBoxPlanes - 1)) * n_pad + i] = max_rem;
            }
        }
    }
    root_norm[i] = r_nrm;
    if (root_tail) root_tail[i] = r_tl;
}

__global__ void prepare_tt_q1_kernel(
    const double* __restrict__ inc_d,
    float* __restrict__ tt_suffix,
    const double* __restrict__ inv_weights,
    uint64_t n, uint64_t n_pad, uint64_t l, uint64_t d, uint64_t m,
    double eps1
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (uint64_t c = blockIdx.y; c < d; c += gridDim.y) {
        double st = 0.0, at = 0.0;
        for (uint64_t j = l; j-- > 0;) {
            const double dx = inc_d[(c * l + j) * n_pad + i];
            const double adx = fabs(dx);
            for (uint64_t a = 1; a + 1 <= m; ++a) {
                const double inv_a1 = inv_weights[a + 1];
                const double inv_a = inv_weights[a];
                const double val = dx * inv_a1 + st * inv_a;
                const double err = eps1 * (adx * inv_a1 + at * inv_a);
                const float cand = __double2float_ru(fabs(val) + err);
                const uint64_t pl = suffix_plane_dev(m, 1, a);
                atomic_max_nonneg_float(&tt_suffix[(pl * l + j) * n_pad + i], cand);
            }
            st += dx;
            at += adx;
        }
    }
}

__global__ void prepare_tt_q_kernel(
    const double* __restrict__ inc_d,
    float* __restrict__ tt_suffix,
    const double* __restrict__ inv_weights,
    uint64_t n, uint64_t n_pad, uint64_t l, uint64_t d, uint64_t m, uint64_t q
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t pl_p1 = suffix_plane_dev(m, q - 1, 1);
    for (uint64_t c = blockIdx.y; c < d; c += gridDim.y) {
        double st = 0.0;
        for (uint64_t j = l; j-- > 0;) {
            const double adx = fabs(inc_d[(c * l + j) * n_pad + i]);
            for (uint64_t a = 1; a + q <= m; ++a) {
                const uint64_t pl_next = suffix_plane_dev(m, q - 1, a + 1);
                const double next_v = static_cast<double>(tt_suffix[(pl_next * l + j) * n_pad + i]);
                const float cand = __double2float_ru(adx * next_v + st * inv_weights[a]);
                const uint64_t pl_out = suffix_plane_dev(m, q, a);
                atomic_max_nonneg_float(&tt_suffix[(pl_out * l + j) * n_pad + i], cand);
            }
            const double p1 = static_cast<double>(tt_suffix[(pl_p1 * l + j) * n_pad + i]);
            st += adx * p1;
        }
    }
}

// =========================================================================
// Query Residual Preparation & Root Moments
// =========================================================================

__global__ void prepare_query_residuals_kernel(
    const double* __restrict__ res_d,
    const double* __restrict__ tv_d,
    float* __restrict__ batch_abs_f,
    float* __restrict__ env_f,
    float* __restrict__ res_signed_f,
    float* __restrict__ res_abs_f,
    double* __restrict__ stats_out,
    GpuQueryParams qp,
    uint64_t degree
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double mass = 0.0, cap0 = 0.0, cap1 = 0.0;
    const double inv_r = (qp.r_scale > 0.0) ? (1.0 / qp.r_scale) : 0.0;
    if (i < qp.n_pad) {
        double e = 0.0;
        for (uint32_t t = 0; t < qp.n_targets; ++t) {
            const double rv = (i < qp.n) ? (res_d[t * qp.n_pad + i] * qp.mul[t]) : 0.0;
            const double av = fabs(rv);
            batch_abs_f[t * qp.n_pad + i] = __double2float_ru(av);
            if (res_signed_f) res_signed_f[t * qp.n_pad + i] = static_cast<float>(rv * inv_r);
            if (res_abs_f) res_abs_f[t * qp.n_pad + i] = __double2float_ru(av * inv_r);
            e = fmax(e, av);
        }
        env_f[i] = __double2float_ru(e);
        if (i < qp.n) {
            mass = e;
            if (tv_d && qp.l > 0) {
                const double v = tv_d[i];
                double vm1 = 1.0, base = v;
                uint64_t p = (degree > 1) ? (degree - 1) : 0;
                while (p) {
                    if (p & 1ull) vm1 *= base;
                    p >>= 1;
                    if (p) base *= base;
                }
                if (degree > 1) cap0 = e * vm1;
                cap1 = e * (vm1 * v);
            }
        }
    }
    __shared__ double s0[8], s1[8], s2[8];
    const double bm = block_reduce_sum_d(mass, s0); __syncthreads();
    const double bc0 = block_reduce_sum_d(cap0, s1); __syncthreads();
    const double bc1 = block_reduce_sum_d(cap1, s2);
    if (threadIdx.x == 0) {
        if (bm != 0.0) atomicAdd(&stats_out[0], bm);
        if (bc0 != 0.0) atomicAdd(&stats_out[1], bc0);
        if (bc1 != 0.0) atomicAdd(&stats_out[2], bc1);
    }
}

__global__ void compute_root_moments_kernel(
    const float* __restrict__ tt_suffix,
    const double* __restrict__ weights,
    float* __restrict__ moments_f,
    float* __restrict__ moment_l2_f,
    uint64_t n, uint64_t n_pad, uint64_t l, uint64_t m,
    uint64_t q_begin, uint64_t n_planes, uint64_t pw, uint64_t n_panels,
    double l2_pad, double tiny
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t plane = blockIdx.y;
    if (i >= n_pad || plane >= n_planes) return;
    if (i >= n) {
        for (uint64_t g = 0; g < n_panels; ++g)
            moments_f[(plane * n_panels + g) * n_pad + i] = 0.0f;
        moment_l2_f[plane * n_pad + i] = 0.0f;
        return;
    }
    const uint64_t q = q_begin + plane;
    const double scale = weights[q] / static_cast<double>(n);
    const uint64_t suf_pl = (q > 1) ? suffix_plane_dev(m, q - 1, 1) : 0;
    double l2_acc = 0.0;
    for (uint64_t g = 0; g < n_panels; ++g) {
        const uint64_t j0 = g * pw;
        const uint64_t j1 = (j0 + pw < l) ? (j0 + pw) : l;
        double pacc = 0.0;
        for (uint64_t j = j0; j < j1; ++j) {
            const double val = (q > 1) ? static_cast<double>(tt_suffix[(suf_pl * l + j) * n_pad + i]) : 1.0;
            const double sc = val * scale;
            pacc += sc;
            l2_acc += sc * sc;
        }
        moments_f[(plane * n_panels + g) * n_pad + i] = __double2float_ru(pacc);
    }
    moment_l2_f[plane * n_pad + i] = __double2float_ru(sqrt(l2_acc + tiny) * l2_pad);
}

// =========================================================================
// Internal Tree Screening & Expansion (float4 + Pure FP32 Reductions!)
// =========================================================================

template<bool SingleTarget>
__global__ void screen_internal_kernel(
    const float* __restrict__ moments_f,
    const float* __restrict__ moment_l2_f,
    const uint16_t* __restrict__ panels,
    const float* __restrict__ block_norms,
    const float* __restrict__ batch_abs_f,
    const double* __restrict__ target_cut_d,
    const PairU32* __restrict__ group_tasks, // optional: (p, grp) -> expands to kGroupWidth leaves inline!
    uint64_t n_tasks,
    uint64_t n_blocks,
    uint64_t n_planes,
    uint64_t first_plane,
    uint64_t stop_plane,
    uint64_t n_panels,
    GpuQueryParams qp,
    PairU32* __restrict__ surv_out,
    uint32_t* __restrict__ surv_count,
    double* __restrict__ omitted_d,
    uint32_t* __restrict__ pruned_count
) {
    const uint64_t tid = blockIdx.x;
    if (tid >= n_tasks) return;
    uint32_t p, blk;
    if (group_tasks) {
        const uint64_t gtid = tid / kGroupWidth;
        const uint64_t u = tid % kGroupWidth;
        p = group_tasks[gtid].first;
        blk = static_cast<uint32_t>(static_cast<uint64_t>(group_tasks[gtid].second) * kGroupWidth + u);
        if (blk >= qp.d) return;
    } else {
        p = static_cast<uint32_t>(tid / n_blocks);
        blk = static_cast<uint32_t>(tid % n_blocks);
    }

    const uint64_t n4 = qp.n_pad >> 2;
    __shared__ float smem[8];
    __shared__ int s_survived;
    if (threadIdx.x == 0) s_survived = 0;
    __syncthreads();

    double max_pruned = 0.0;
    for (uint64_t pl = first_plane; pl < stop_plane; ++pl) {
        const float* mom_base = moments_f + ((static_cast<uint64_t>(p) * n_planes + pl) * n_panels) * qp.n_pad;
        const float* ml2 = moment_l2_f + (static_cast<uint64_t>(p) * n_planes + pl) * qp.n_pad;
        const uint16_t* pan_base = panels + (static_cast<uint64_t>(blk) * n_panels) * qp.n_pad;
        const float* bnrm = block_norms + static_cast<uint64_t>(blk) * qp.n_pad;

        if constexpr (SingleTarget) {
            float d0 = 0.0f;
            for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
                float4 maj = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (uint64_t g = 0; g < n_panels; ++g) {
                    const float4 mv = load_f4(mom_base + g * qp.n_pad, i4);
                    const ushort4 pv = reinterpret_cast<const ushort4*>(pan_base + g * qp.n_pad)[i4];
                    maj.x = __fmaf_ru(mv.x, bf16_to_float(pv.x), maj.x);
                    maj.y = __fmaf_ru(mv.y, bf16_to_float(pv.y), maj.y);
                    maj.z = __fmaf_ru(mv.z, bf16_to_float(pv.z), maj.z);
                    maj.w = __fmaf_ru(mv.w, bf16_to_float(pv.w), maj.w);
                }
                const float4 l2 = mul4_ru(load_f4(ml2, i4), load_f4(bnrm, i4));
                maj.x = fminf(maj.x, l2.x);
                maj.y = fminf(maj.y, l2.y);
                maj.z = fminf(maj.z, l2.z);
                maj.w = fminf(maj.w, l2.w);
                d0 = fma4_ru(maj, load_f4(batch_abs_f, i4), d0);
            }
            const float bdot_f = block_reduce_sum_f_ru(d0, smem);
            if (threadIdx.x == 0) {
                const double bnd = (static_cast<double>(bdot_f) + qp.slack) * (1.0 + 1e-10);
                if (!isfinite(bnd) || !(bnd < target_cut_d[0])) s_survived = 1;
                else max_pruned = fmax(max_pruned, bnd);
            }
        } else {
            float dots[kMaxTargets];
            #pragma unroll
            for (uint32_t t = 0; t < kMaxTargets; ++t) dots[t] = 0.0f;
            for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
                float4 maj = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (uint64_t g = 0; g < n_panels; ++g) {
                    const float4 mv = load_f4(mom_base + g * qp.n_pad, i4);
                    const ushort4 pv = reinterpret_cast<const ushort4*>(pan_base + g * qp.n_pad)[i4];
                    maj.x = __fmaf_ru(mv.x, bf16_to_float(pv.x), maj.x);
                    maj.y = __fmaf_ru(mv.y, bf16_to_float(pv.y), maj.y);
                    maj.z = __fmaf_ru(mv.z, bf16_to_float(pv.z), maj.z);
                    maj.w = __fmaf_ru(mv.w, bf16_to_float(pv.w), maj.w);
                }
                const float4 l2 = mul4_ru(load_f4(ml2, i4), load_f4(bnrm, i4));
                maj.x = fminf(maj.x, l2.x);
                maj.y = fminf(maj.y, l2.y);
                maj.z = fminf(maj.z, l2.z);
                maj.w = fminf(maj.w, l2.w);
                for (uint32_t t = 0; t < qp.n_targets; ++t)
                    dots[t] = fma4_ru(maj, load_f4(batch_abs_f + t * qp.n_pad, i4), dots[t]);
            }
            for (uint32_t t = 0; t < qp.n_targets; ++t) {
                const float bdot_f = block_reduce_sum_f_ru(dots[t], smem);
                __syncthreads();
                if (threadIdx.x == 0) {
                    const double bnd = (static_cast<double>(bdot_f) + qp.slack) * (1.0 + 1e-10);
                    if (!isfinite(bnd) || !(bnd < target_cut_d[t])) s_survived = 1;
                    else max_pruned = fmax(max_pruned, bnd);
                }
            }
        }
        __syncthreads();
        if (s_survived) break;
    }

    if (threadIdx.x == 0) {
        if (s_survived) {
            const uint32_t pos = atomicAdd(surv_count, 1u);
            surv_out[pos] = {p, blk};
        } else {
            atomicAdd(pruned_count, 1u);
            if (qp.single_mode) atomic_max_double(omitted_d, nextafter_up_d(max_pruned));
        }
    }
}

__global__ void expand_internal_children_kernel(
    const double* __restrict__ inc_d,
    const double* __restrict__ parent_coeff_d,
    const double* __restrict__ parent_tt_d,
    const double* __restrict__ parent_integrals_d,
    const PairU32* __restrict__ children,
    const double* __restrict__ inv_weights,
    double* __restrict__ child_val_d,
    double* __restrict__ child_coeff_d,
    double* __restrict__ child_tt_d,
    double* __restrict__ child_integrals_d,
    float* __restrict__ child_q1_moments_f,
    float* __restrict__ child_q1_l2_f,
    uint64_t c_count, uint64_t k, uint64_t n, uint64_t n_pad, uint64_t l,
    uint64_t n_planes, uint64_t pw, uint64_t n_panels,
    double q1_scale, double eps_k1, double l2_pad, double tiny
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t c = blockIdx.y;
    if (i >= n_pad || c >= c_count) return;
    const uint64_t p = children[c].first;
    const uint64_t letter = children[c].second;
    const uint64_t ck = k + 1;

    if (i >= n) {
        child_val_d[c * n_pad + i] = 0.0;
        for (uint64_t j = 0; j < l; ++j) {
            child_coeff_d[(c * l + j) * n_pad + i] = 0.0;
            child_integrals_d[(c * l + j) * n_pad + i] = 0.0;
            for (uint64_t a = 0; a < ck; ++a)
                child_tt_d[((c * ck + a) * l + j) * n_pad + i] = 0.0;
        }
        if (child_q1_moments_f) {
            for (uint64_t g = 0; g < n_panels; ++g)
                child_q1_moments_f[(c * n_planes * n_panels + g) * n_pad + i] = 0.0f;
            child_q1_l2_f[(c * n_planes) * n_pad + i] = 0.0f;
        }
        return;
    }

    double val = 0.0, l2_acc = 0.0, pacc = 0.0;
    uint64_t cur_g = 0, next_panel_j = pw;

    for (uint64_t j = 0; j < l; ++j) {
        const double start_val = val;
        child_coeff_d[(c * l + j) * n_pad + i] = start_val;
        const double dx = inc_d[(letter * l + j) * n_pad + i];
        val += (k == 0) ? dx : (dx * parent_integrals_d[(p * l + j) * n_pad + i]);

        double iv = start_val, av = fabs(start_val);
        if (k == 0) {
            child_tt_d[((c * ck + 0) * l + j) * n_pad + i] = dx;
            const double ci = inv_weights[2];
            iv += ci * dx;
            av += ci * fabs(dx);
        } else {
            const double tt0 = parent_coeff_d[(p * l + j) * n_pad + i] * dx;
            child_tt_d[((c * ck + 0) * l + j) * n_pad + i] = tt0;
            const double ci0 = inv_weights[2];
            iv += ci0 * tt0;
            av += ci0 * fabs(tt0);
            for (uint64_t a = 1; a < ck; ++a) {
                const double tta = parent_tt_d[((p * k + (a - 1)) * l + j) * n_pad + i] * dx;
                child_tt_d[((c * ck + a) * l + j) * n_pad + i] = tta;
                const double ci = inv_weights[a + 2];
                iv += ci * tta;
                av += ci * fabs(tta);
            }
        }
        child_integrals_d[(c * l + j) * n_pad + i] = iv;

        if (child_q1_moments_f) {
            const double sc = (fabs(iv) + eps_k1 * av) * q1_scale;
            pacc += sc;
            l2_acc += sc * sc;
            if (j + 1 == next_panel_j || j + 1 == l) {
                child_q1_moments_f[(c * n_planes * n_panels + cur_g) * n_pad + i] = __double2float_ru(pacc);
                pacc = 0.0;
                ++cur_g;
                next_panel_j += pw;
            }
        }
    }
    child_val_d[c * n_pad + i] = val;
    if (child_q1_moments_f)
        child_q1_l2_f[(c * n_planes) * n_pad + i] = __double2float_ru(sqrt(l2_acc + tiny) * l2_pad);
}

__global__ void compute_internal_tt_moments_kernel(
    const double* __restrict__ child_coeff_d,
    const double* __restrict__ child_tt_d,
    const float* __restrict__ tt_suffix,
    const double* __restrict__ weights,
    float* __restrict__ child_moments_f,
    float* __restrict__ child_l2_f,
    uint64_t c_count, uint64_t ck, uint64_t n, uint64_t n_pad, uint64_t l, uint64_t m,
    uint64_t q_begin, uint64_t p_start, uint64_t n_planes, uint64_t pw, uint64_t n_panels,
    double l2_pad, double tiny
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t n_todo = n_planes - p_start;
    const uint64_t c = blockIdx.y / n_todo;
    const uint64_t pl = p_start + (blockIdx.y % n_todo);
    if (i >= n_pad || c >= c_count) return;
    if (i >= n) {
        for (uint64_t g = 0; g < n_panels; ++g)
            child_moments_f[((c * n_planes + pl) * n_panels + g) * n_pad + i] = 0.0f;
        child_l2_f[(c * n_planes + pl) * n_pad + i] = 0.0f;
        return;
    }

    const uint64_t q = q_begin + pl;
    const double scale = weights[ck + q] / static_cast<double>(n);
    const uint64_t suf1_pl = (q > 1) ? suffix_plane_dev(m, q - 1, 1) : 0;
    double l2_acc = 0.0;
    for (uint64_t g = 0; g < n_panels; ++g) {
        const uint64_t j0 = g * pw;
        const uint64_t j1 = (j0 + pw < l) ? (j0 + pw) : l;
        double pacc = 0.0;
        for (uint64_t j = j0; j < j1; ++j) {
            double val = fabs(child_coeff_d[(c * l + j) * n_pad + i]) *
                ((q > 1) ? static_cast<double>(tt_suffix[(suf1_pl * l + j) * n_pad + i]) : 1.0);
            for (uint64_t a = 1; a <= ck; ++a) {
                const double mult = (q > 1)
                    ? static_cast<double>(tt_suffix[(suffix_plane_dev(m, q - 1, a + 1) * l + j) * n_pad + i])
                    : (1.0 / weights[a + 1]);
                val += fabs(child_tt_d[((c * ck + (a - 1)) * l + j) * n_pad + i]) * mult;
            }
            const double sc = val * scale;
            pacc += sc;
            l2_acc += sc * sc;
        }
        child_moments_f[((c * n_planes + pl) * n_panels + g) * n_pad + i] = __double2float_ru(pacc);
    }
    child_l2_f[(c * n_planes + pl) * n_pad + i] = __double2float_ru(sqrt(l2_acc + tiny) * l2_pad);
}

// =========================================================================
// Terminal-2-Level Pipeline Kernels (float4 + Pure FP32 + GEMM Contraction!)
// =========================================================================

// At depth sdeg - 3 only the terminal basis and the last three bounds are needed.
// Consume each coefficient immediately instead of writing and rereading the whole tensor.
__global__ void expand_terminal_parents_kernel(
    const double* __restrict__ inc_d,
    const double* __restrict__ parent_coeff_d,
    const double* __restrict__ parent_tt_d,
    const double* __restrict__ parent_integrals_d,
    const PairU32* __restrict__ children,
    const double* __restrict__ inv_weights,
    const float* __restrict__ tt_suffix,
    double* __restrict__ child_val_d,
    double* __restrict__ child_integrals_d,
    double* __restrict__ bI_d,
    double* __restrict__ bJ_d,
    float* __restrict__ moments_f,
    float* __restrict__ l2_f,
    uint64_t k, uint64_t n, uint64_t n_pad, uint64_t l, uint64_t m,
    uint64_t n_planes, uint64_t pw, uint64_t n_panels,
    double scale1, double scale2, double scale3, double eps_k1, double l2_pad, double tiny
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t c = blockIdx.y;
    if (i >= n_pad) return;
    if (i >= n) {
        child_val_d[c * n_pad + i] = 0.0;
        for (uint64_t j = 0; j < l; ++j) {
            const uint64_t idx = (c * l + j) * n_pad + i;
            child_integrals_d[idx] = bI_d[idx] = bJ_d[idx] = 0.0;
        }
        for (uint64_t pl = 0; pl < n_planes; ++pl) {
            const uint64_t row = c * n_planes + pl;
            for (uint64_t g = 0; g < n_panels; ++g)
                moments_f[(row * n_panels + g) * n_pad + i] = 0.0f;
            l2_f[row * n_pad + i] = 0.0f;
        }
        return;
    }

    const uint64_t p = children[c].first;
    const uint64_t letter = children[c].second;
    const uint64_t stride = l * n_pad;
    const double* basis = inv_weights + m + 1;
    const float* suffix2 = tt_suffix + suffix_plane_dev(m, 1, 1) * stride;
    const float* suffix3 = tt_suffix + suffix_plane_dev(m, 2, 1) * stride;
    const bool all = n_planes == 3;
    double val = 0.0, l2_1 = 0.0, l2_2 = 0.0, l2_3 = 0.0;
    for (uint64_t g = 0; g < n_panels; ++g) {
        const uint64_t end = (g + 1) * pw < l ? (g + 1) * pw : l;
        double p1 = 0.0, p2 = 0.0, p3 = 0.0;
        for (uint64_t j = g * pw; j < end; ++j) {
            const uint64_t off = j * n_pad + i;
            const double dx = inc_d[letter * stride + off];
            double iv = val, av = fabs(val);
            double bi = val * 0.5, bj = val / 3.0;
            double v2 = all ? av * suffix2[off] : 0.0;
            double v3 = av * suffix3[off];
            val += k == 0 ? dx : dx * parent_integrals_d[p * stride + off];

            for (uint64_t a = 0; a <= k; ++a) {
                const double prev = a == 0 ? (k == 0 ? 1.0 : parent_coeff_d[p * stride + off])
                                           : parent_tt_d[(p * k + a - 1) * stride + off];
                const double t = prev * dx;
                const double at = fabs(t);
                iv += inv_weights[a + 2] * t;
                bi += basis[2 * a] * t;
                bj += basis[2 * a + 1] * t;
                if (all) {
                    av += inv_weights[a + 2] * at;
                    v2 += at * suffix2[(a + 1) * stride + off];
                }
                v3 += at * suffix3[(a + 1) * stride + off];
            }
            child_integrals_d[c * stride + off] = iv;
            bI_d[c * stride + off] = bi;
            bJ_d[c * stride + off] = bj;
            if (all) {
                const double sc1 = (fabs(iv) + eps_k1 * av) * scale1;
                const double sc2 = v2 * scale2;
                p1 += sc1;
                p2 += sc2;
                l2_1 += sc1 * sc1;
                l2_2 += sc2 * sc2;
            }
            const double sc3 = v3 * scale3;
            p3 += sc3;
            l2_3 += sc3 * sc3;
        }
        const uint64_t idx = (c * n_planes * n_panels + g) * n_pad + i;
        if (all) {
            moments_f[idx] = __double2float_ru(p1);
            moments_f[idx + n_panels * n_pad] = __double2float_ru(p2);
        }
        moments_f[idx + (n_planes - 1) * n_panels * n_pad] = __double2float_ru(p3);
    }
    const uint64_t idx = c * n_planes * n_pad + i;
    if (all) {
        l2_f[idx] = __double2float_ru(sqrt(l2_1 + tiny) * l2_pad);
        l2_f[idx + n_pad] = __double2float_ru(sqrt(l2_2 + tiny) * l2_pad);
    }
    l2_f[idx + (n_planes - 1) * n_pad] = __double2float_ru(sqrt(l2_3 + tiny) * l2_pad);
    child_val_d[c * n_pad + i] = val;
}

// T1b: Expand B_p terminal prefixes at depth k_term >= 1.
// Keeps cv / i_out / j_out accurate in FP64, computes all pruning statistics in pure FP32 with upward rounding!
__global__ void expand_terminal_prefixes_kernel(
    const double* __restrict__ inc_d,
    const double* __restrict__ parent_I_d,
    const double* __restrict__ bI_d,
    const double* __restrict__ bJ_d,
    const PairU32* __restrict__ prefs,
    double* __restrict__ val_d,            // optional [B_p, n_pad]
    float* __restrict__ I_f,               // [B_p, l, n_pad]
    float* __restrict__ J_f,               // [B_p, l, n_pad]
    float* __restrict__ norms_f,           // [B_p, n_pad]
    float* __restrict__ ops_f,             // [B_p, n_pad]
    float* __restrict__ maxI_f,            // [B_p, n_pad]
    float* __restrict__ maxJ_f,            // [B_p, n_pad]
    float* __restrict__ proj_I_f,          // optional [B_p, 5, n_pad]
    uint64_t b_p, uint64_t k_term, uint64_t n, uint64_t n_pad, uint64_t l,
    float perp_pad_f, float tiny_f
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t m = blockIdx.y;
    if (i >= n_pad || m >= b_p) return;
    if (i >= n) {
        if (val_d) val_d[m * n_pad + i] = 0.0;
        norms_f[m * n_pad + i] = 0.0f;
        ops_f[m * n_pad + i] = 0.0f;
        maxI_f[m * n_pad + i] = 0.0f;
        maxJ_f[m * n_pad + i] = 0.0f;
        for (uint64_t j = 0; j < l; ++j) {
            I_f[(m * l + j) * n_pad + i] = 0.0f;
            J_f[(m * l + j) * n_pad + i] = 0.0f;
        }
        if (proj_I_f) {
            for (uint32_t p = 0; p < kLeafPlanes; ++p)
                proj_I_f[(m * kLeafPlanes + p) * n_pad + i] = 0.0f;
        }
        return;
    }

    const uint64_t par = prefs[m].first;
    const uint64_t letter = prefs[m].second;
    const bool par_root = (k_term == 1);
    const float cast_pad = 1.0f + 4.0f * FLT_EPSILON;

    double cv = 0.0;
    float ns_ru = 0.0f, os_ru = 0.0f, mI = 0.0f, mJ = 0.0f, proj_s_rd = 0.0f;
    for (uint32_t p = 0; p < kProjPanels; ++p) {
        const uint64_t j0 = (p * l) / kProjPanels;
        const uint64_t j1 = ((p + 1) * l) / kProjPanels;
        float sp = 0.0f;
        for (uint64_t j = j0; j < j1; ++j) {
            const double dv = inc_d[(letter * l + j) * n_pad + i];
            const double bi = par_root ? 0.5 : bI_d[(par * l + j) * n_pad + i];
            const double bj = par_root ? (1.0 / 3.0) : bJ_d[(par * l + j) * n_pad + i];
            const double i_out = cv + dv * bi;
            const double j_out = 0.5 * cv + dv * bj;
            const float i_f = static_cast<float>(i_out);
            const float j_f = static_cast<float>(j_out);
            I_f[(m * l + j) * n_pad + i] = i_f;
            J_f[(m * l + j) * n_pad + i] = j_f;

            const float ai = fabsf(i_f), aj = fabsf(j_f);
            const float i2 = __fmul_ru(i_f, i_f);
            ns_ru = __fadd_ru(ns_ru, i2);
            const float diag = __fadd_ru(fabsf(i_f - j_f), __fmul_ru(2.0f * FLT_EPSILON, __fadd_ru(ai, aj)));
            os_ru = __fmaf_ru(diag, diag, __fmaf_ru(static_cast<float>(l - j - 1), i2, os_ru));
            mI = fmaxf(mI, ai);
            mJ = fmaxf(mJ, aj);
            if (proj_I_f) sp += i_f;
            cv += par_root ? dv : (dv * parent_I_d[(par * l + j) * n_pad + i]);
        }
        if (proj_I_f) {
            proj_I_f[(m * kLeafPlanes + p) * n_pad + i] = sp;
            if (j1 > j0) {
                const float inv_plen_rd = __fdiv_rd(1.0f, static_cast<float>(j1 - j0));
                proj_s_rd = __fadd_rd(proj_s_rd, __fmul_rd(__fmul_rd(sp, sp), inv_plen_rd));
            }
        }
    }
    if (val_d) val_d[m * n_pad + i] = cv;
    norms_f[m * n_pad + i] = __fmul_ru(__fsqrt_ru(__fadd_ru(ns_ru, tiny_f)), cast_pad);
    ops_f[m * n_pad + i] = __fmul_ru(__fsqrt_ru(__fadd_ru(os_ru, tiny_f)), cast_pad);
    maxI_f[m * n_pad + i] = __fmul_ru(mI, cast_pad);
    maxJ_f[m * n_pad + i] = __fmul_ru(mJ, cast_pad);
    if (proj_I_f) {
        const float rem_sq = __fadd_ru(__fadd_ru(fmaxf(0.0f, __fsub_ru(ns_ru, proj_s_rd)), __fmul_ru(perp_pad_f, ns_ru)), tiny_f);
        proj_I_f[(m * kLeafPlanes + kProjPanels) * n_pad + i] = __fmul_ru(__fsqrt_ru(rem_sq), cast_pad);
    }
}

// T2a: Prefix-level skip_pairs check (float4 + Pure FP32 reduction!)
template<bool SingleTarget>
__global__ void screen_prefix_skip_pairs_kernel(
    const float* __restrict__ ops_f,
    const float* __restrict__ maxI_f,
    const float* __restrict__ maxJ_f,
    const float* __restrict__ root_norm_f,
    const float* __restrict__ root_tail_f,
    const float* __restrict__ batch_abs_f,
    const double* __restrict__ target_cut_d,
    uint64_t b_p,
    float root_op,
    GpuQueryParams qp,
    uint32_t* __restrict__ alive_prefs,
    uint32_t* __restrict__ alive_count,
    double* __restrict__ omitted_d
) {
    const uint64_t m = blockIdx.x;
    if (m >= b_p) return;

    const float* op_p = ops_f ? (ops_f + m * qp.n_pad) : nullptr;
    const float* mI_p = maxI_f ? (maxI_f + m * qp.n_pad) : nullptr;
    const float* mJ_p = maxJ_f ? (maxJ_f + m * qp.n_pad) : nullptr;
    const uint64_t n4 = qp.n_pad >> 2;

    __shared__ float smem[8];
    bool survived = false;
    double max_pruned = 0.0;

    auto compute_mv4 = [&](uint64_t i4) -> float4 {
        const float4 fn = load_f4(root_norm_f, i4);
        const float4 op = op_p ? load_f4(op_p, i4) : make_float4(root_op, root_op, root_op, root_op);
        float4 mv = mul4_ru(mul4_ru(op, fn), fn);
        if (root_tail_f) {
            const float4 rt = load_f4(root_tail_f, i4);
            const float4 mI = mI_p ? load_f4(mI_p, i4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 mJ = mJ_p ? load_f4(mJ_p, i4) : make_float4(0.5f, 0.5f, 0.5f, 0.5f);
            mv.x = fminf(mv.x, __fmul_ru(fn.x, __fmaf_ru(mI.x, rt.x, __fmul_ru(mJ.x, fn.x))));
            mv.y = fminf(mv.y, __fmul_ru(fn.y, __fmaf_ru(mI.y, rt.y, __fmul_ru(mJ.y, fn.y))));
            mv.z = fminf(mv.z, __fmul_ru(fn.z, __fmaf_ru(mI.z, rt.z, __fmul_ru(mJ.z, fn.z))));
            mv.w = fminf(mv.w, __fmul_ru(fn.w, __fmaf_ru(mI.w, rt.w, __fmul_ru(mJ.w, fn.w))));
        }
        return mv;
    };

    if constexpr (SingleTarget) {
        float d0 = 0.0f;
        for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x)
            d0 = fma4_ru(compute_mv4(i4), load_f4(batch_abs_f, i4), d0);
        const float bdot = block_reduce_sum_f_ru(d0, smem);
        if (threadIdx.x == 0) {
            const double bnd = (static_cast<double>(bdot) + qp.tiny) * qp.scale_q + qp.slack;
            if (!isfinite(bnd) || !(bnd < target_cut_d[0])) survived = true;
            else max_pruned = bnd;
        }
    } else {
        float dots[kMaxTargets];
        #pragma unroll
        for (uint32_t t = 0; t < kMaxTargets; ++t) dots[t] = 0.0f;
        for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
            const float4 mv = compute_mv4(i4);
            for (uint32_t t = 0; t < qp.n_targets; ++t)
                dots[t] = fma4_ru(mv, load_f4(batch_abs_f + t * qp.n_pad, i4), dots[t]);
        }
        for (uint32_t t = 0; t < qp.n_targets; ++t) {
            const float bdot = block_reduce_sum_f_ru(dots[t], smem);
            __syncthreads();
            if (threadIdx.x == 0) {
                const double bnd = (static_cast<double>(bdot) + qp.tiny) * qp.scale_q + qp.slack;
                if (!isfinite(bnd) || !(bnd < target_cut_d[t])) survived = true;
                else max_pruned = fmax(max_pruned, bnd);
            }
        }
    }

    if (threadIdx.x == 0) {
        if (survived) {
            const uint32_t pos = atomicAdd(alive_count, 1u);
            alive_prefs[pos] = static_cast<uint32_t>(m);
        } else if (qp.single_mode) {
            atomic_max_double(omitted_d, max_pruned);
        }
    }
}

// Use the high word of the existing append counter to count partial groups.
__device__ __forceinline__ uint32_t append_group(uint32_t* counter, uint64_t group, const GpuQueryParams& qp) {
    if (!qp.count_bounds) return atomicAdd(counter, 1u);
    const auto partial = static_cast<unsigned long long>((group + 1) * kGroupWidth > qp.d);
    return static_cast<uint32_t>(atomicAdd(reinterpret_cast<unsigned long long*>(counter), 1ull + (partial << 32)));
}

// T2b: Screen (pref m, second-letter block/channel b) pairs (float4 + Pure FP32 + inline group expansion!)
template<bool SingleTarget>
__global__ void screen_second_letters_kernel(
    const float* __restrict__ ops_f,
    const float* __restrict__ maxI_f,
    const float* __restrict__ maxJ_f,
    const float* __restrict__ root_norm_f,
    const float* __restrict__ b_norms_f,
    const float* __restrict__ b_tails_f,
    const float* __restrict__ batch_abs_f,
    const double* __restrict__ target_cut_d,
    const uint32_t* __restrict__ alive_prefs,
    const PairU32* __restrict__ group_tasks, // optional: (m, grp) -> expands to kGroupWidth leaves inline!
    uint64_t n_tasks,
    uint64_t n_blocks,
    float root_op,
    GpuQueryParams qp,
    PairU32* __restrict__ surv_mb,
    uint32_t* __restrict__ surv_count,
    double* __restrict__ omitted_d
) {
    const uint64_t tid = blockIdx.x;
    if (tid >= n_tasks) return;
    uint32_t m, b;
    if (group_tasks) {
        const uint64_t gtid = tid / kGroupWidth;
        const uint64_t u = tid % kGroupWidth;
        m = group_tasks[gtid].first;
        b = static_cast<uint32_t>(static_cast<uint64_t>(group_tasks[gtid].second) * kGroupWidth + u);
        if (b >= qp.d) return;
    } else {
        m = alive_prefs[tid / n_blocks];
        b = static_cast<uint32_t>(tid % n_blocks);
    }

    const float* op_p = ops_f ? (ops_f + static_cast<uint64_t>(m) * qp.n_pad) : nullptr;
    const float* mI_p = maxI_f ? (maxI_f + static_cast<uint64_t>(m) * qp.n_pad) : nullptr;
    const float* mJ_p = maxJ_f ? (maxJ_f + static_cast<uint64_t>(m) * qp.n_pad) : nullptr;
    const float* bn_p = b_norms_f + static_cast<uint64_t>(b) * qp.n_pad;
    const float* bt_p = b_tails_f ? (b_tails_f + static_cast<uint64_t>(b) * qp.n_pad) : nullptr;
    const uint64_t n4 = qp.n_pad >> 2;

    __shared__ float smem[8];
    bool survived = false;
    double max_pruned = 0.0;

    auto compute_mv4 = [&](uint64_t i4) -> float4 {
        const float4 fn = load_f4(root_norm_f, i4);
        const float4 bn = load_f4(bn_p, i4);
        const float4 op = op_p ? load_f4(op_p, i4) : make_float4(root_op, root_op, root_op, root_op);
        float4 mv = mul4_ru(mul4_ru(op, fn), bn);
        if (bt_p) {
            const float4 bt = load_f4(bt_p, i4);
            const float4 mI = mI_p ? load_f4(mI_p, i4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 mJ = mJ_p ? load_f4(mJ_p, i4) : make_float4(0.5f, 0.5f, 0.5f, 0.5f);
            mv.x = fminf(mv.x, __fmul_ru(fn.x, __fmaf_ru(mI.x, bt.x, __fmul_ru(mJ.x, bn.x))));
            mv.y = fminf(mv.y, __fmul_ru(fn.y, __fmaf_ru(mI.y, bt.y, __fmul_ru(mJ.y, bn.y))));
            mv.z = fminf(mv.z, __fmul_ru(fn.z, __fmaf_ru(mI.z, bt.z, __fmul_ru(mJ.z, bn.z))));
            mv.w = fminf(mv.w, __fmul_ru(fn.w, __fmaf_ru(mI.w, bt.w, __fmul_ru(mJ.w, bn.w))));
        }
        return mv;
    };

    if constexpr (SingleTarget) {
        float d0 = 0.0f;
        for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x)
            d0 = fma4_ru(compute_mv4(i4), load_f4(batch_abs_f, i4), d0);
        const float bdot = block_reduce_sum_f_ru(d0, smem);
        if (threadIdx.x == 0) {
            const double bnd = (static_cast<double>(bdot) + qp.tiny) * qp.scale_q + qp.slack;
            if (!isfinite(bnd) || !(bnd < target_cut_d[0])) survived = true;
            else max_pruned = bnd;
        }
    } else {
        float dots[kMaxTargets];
        #pragma unroll
        for (uint32_t t = 0; t < kMaxTargets; ++t) dots[t] = 0.0f;
        for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
            const float4 mv = compute_mv4(i4);
            for (uint32_t t = 0; t < qp.n_targets; ++t)
                dots[t] = fma4_ru(mv, load_f4(batch_abs_f + t * qp.n_pad, i4), dots[t]);
        }
        for (uint32_t t = 0; t < qp.n_targets; ++t) {
            const float bdot = block_reduce_sum_f_ru(dots[t], smem);
            __syncthreads();
            if (threadIdx.x == 0) {
                const double bnd = (static_cast<double>(bdot) + qp.tiny) * qp.scale_q + qp.slack;
                if (!isfinite(bnd) || !(bnd < target_cut_d[t])) survived = true;
                else max_pruned = fmax(max_pruned, bnd);
            }
        }
    }

    if (threadIdx.x == 0) {
        if (survived) {
            const uint32_t pos = n_blocks != qp.d ? append_group(surv_count, b, qp) : atomicAdd(surv_count, 1u);
            surv_mb[pos] = {m, b};
        } else if (qp.single_mode) {
            atomic_max_double(omitted_d, max_pruned);
        }
    }
}

// Helper: Pure-FP32 vectorized float4 backward H scan for 4 consecutive samples [4*i4 .. 4*i4+3].
// ZERO H_f DRAM writes! Rigorously bounds FP32 scan cancellation via h_err_out and zeroes padded lanes >= n!
__device__ __forceinline__ void scan_H_stats_f4(
    const float* __restrict__ inc_b,
    const float* __restrict__ I_m,   // null if root
    const float* __restrict__ J_m,   // null if root
    uint64_t i4, uint64_t n, uint64_t n_pad, uint64_t l,
    float kappa_l_f, float tiny_f, float perp_pad_f,
    float4& norm_b_out, float4& h_err_out,
    float4 sp_out[4], float4& perp_out,
    bool need_proj
) {
    float tv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float atv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float nv_ru[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float err_sq_ru[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float proj_s_rd[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int p = static_cast<int>(kProjPanels) - 1; p >= 0; --p) {
        const uint64_t j0 = (static_cast<uint64_t>(p) * l) / kProjPanels;
        const uint64_t j1 = (static_cast<uint64_t>(p + 1) * l) / kProjPanels;
        float sp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint64_t j = j1; j-- > j0;) {
            const float4 st4 = load_f4(inc_b + j * n_pad, i4);
            const float st[4] = {st4.x, st4.y, st4.z, st4.w};
            float iv[4], lv[4];
            if (I_m) {
                const float4 iv4 = load_f4(I_m + j * n_pad, i4);
                const float4 lv4 = load_f4(J_m + j * n_pad, i4);
                iv[0] = iv4.x; iv[1] = iv4.y; iv[2] = iv4.z; iv[3] = iv4.w;
                lv[0] = lv4.x; lv[1] = lv4.y; lv[2] = lv4.z; lv[3] = lv4.w;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float s = st[c];
                const float as = fabsf(s);
                tv[c] += s;
                atv[c] = __fadd_ru(atv[c], as);
                float hv, mag;
                if (I_m) {
                    hv = fmaf(iv[c], tv[c], -lv[c] * s);
                    mag = __fmaf_ru(fabsf(iv[c]), atv[c], __fmul_ru(fabsf(lv[c]), as));
                } else {
                    hv = fmaf(1.0f, tv[c], -0.5f * s);
                    mag = __fmaf_ru(1.0f, atv[c], __fmul_ru(0.5f, as));
                }
                nv_ru[c] = __fmaf_ru(hv, hv, nv_ru[c]);
                err_sq_ru[c] = __fmaf_ru(mag, mag, err_sq_ru[c]);
                if (need_proj) sp[c] += hv;
            }
        }
        if (need_proj) {
            sp_out[p] = make_float4(sp[0], sp[1], sp[2], sp[3]);
            if (j1 > j0) {
                const float inv_plen_rd = __fdiv_rd(1.0f, static_cast<float>(j1 - j0));
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    proj_s_rd[c] = __fadd_rd(proj_s_rd[c], __fmul_rd(__fmul_rd(sp[c], sp[c]), inv_plen_rd));
            }
        }
    }

    float nb[4], he[4], pp[4];
    const uint64_t base_i = i4 << 2;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (base_i + c < n) {
            he[c] = __fadd_ru(__fmul_ru(kappa_l_f, __fsqrt_ru(err_sq_ru[c])), tiny_f);
            nb[c] = __fadd_ru(__fsqrt_ru(__fadd_ru(nv_ru[c], tiny_f)), he[c]);
            if (need_proj) {
                const float rem_sq = __fadd_ru(__fadd_ru(fmaxf(0.0f, __fsub_ru(nv_ru[c], proj_s_rd[c])),
                                                         __fmul_ru(perp_pad_f, nv_ru[c])), tiny_f);
                pp[c] = __fsqrt_ru(rem_sq);
            } else {
                pp[c] = 0.0f;
            }
        } else {
            nb[c] = 0.0f;
            he[c] = 0.0f;
            pp[c] = 0.0f;
        }
    }
    norm_b_out = make_float4(nb[0], nb[1], nb[2], nb[3]);
    h_err_out = make_float4(he[0], he[1], he[2], he[3]);
    perp_out = make_float4(pp[0], pp[1], pp[2], pp[3]);
}

// T3+T3b FUSED (for N <= 1024): 1 block (256 threads) per (m, b), 1 float4 per thread in registers!
// Pure-FP32 block_reduce_sum_f_ru + coalesced float4 stores ONLY for surviving rows!
template<bool SingleTarget>
__global__ void build_and_screen_mb_fused_kernel(
    const float* __restrict__ inc_f,
    const float* __restrict__ I_f,
    const float* __restrict__ J_f,
    const PairU32* __restrict__ surv_mb_in,
    uint64_t m_chunk,
    const float* __restrict__ root_norm_f,
    const float* __restrict__ batch_abs_f,
    const double* __restrict__ target_cut_d,
    GpuQueryParams qp,
    float kappa_l_f, float tiny_f_sc, float perp_pad_f,
    bool need_proj,
    uint32_t* __restrict__ alive_orig_idx,
    float* __restrict__ norm_b_out,
    float* __restrict__ h_err_out,
    float* __restrict__ proj_b_out,
    uint32_t* __restrict__ alive_count,
    double* __restrict__ omitted_d
) {
    const uint64_t idx = blockIdx.x;
    if (idx >= m_chunk) return;
    const uint64_t m = surv_mb_in[idx].first;
    const uint64_t b = surv_mb_in[idx].second;
    const float* inc_b = inc_f + b * qp.l * qp.n_pad;
    const float* I_m = I_f ? (I_f + m * qp.l * qp.n_pad) : nullptr;
    const float* J_m = J_f ? (J_f + m * qp.l * qp.n_pad) : nullptr;
    const uint64_t n4 = qp.n_pad >> 2;
    const uint64_t i4 = threadIdx.x;

    float4 nb4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 he4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sp4[4];
    float4 pp4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i4 < n4) {
        scan_H_stats_f4(inc_b, I_m, J_m, i4, qp.n, qp.n_pad, qp.l, kappa_l_f, tiny_f_sc, perp_pad_f,
                        nb4, he4, sp4, pp4, need_proj);
    }

    __shared__ float smem[8];
    __shared__ uint32_t s_slot;
    __shared__ int s_survived;
    if (threadIdx.x == 0) { s_survived = 0; s_slot = 0; }
    __syncthreads();

    if constexpr (SingleTarget) {
        float d0 = 0.0f;
        if (i4 < n4) {
            const float4 mv = mul4_ru(nb4, load_f4(root_norm_f, i4));
            d0 = fma4_ru(mv, load_f4(batch_abs_f, i4), 0.0f);
        }
        const float bdot = block_reduce_sum_f_ru(d0, smem);
        if (threadIdx.x == 0) {
            const double bnd = (static_cast<double>(bdot) + qp.tiny) * qp.scale_q + qp.slack;
            if (!isfinite(bnd) || !(bnd < target_cut_d[0])) {
                s_survived = 1;
                s_slot = atomicAdd(alive_count, 1u);
                alive_orig_idx[s_slot] = static_cast<uint32_t>(idx);
            } else if (qp.single_mode) {
                atomic_max_double(omitted_d, bnd);
            }
        }
    } else {
        float dots[kMaxTargets];
        #pragma unroll
        for (uint32_t t = 0; t < kMaxTargets; ++t) dots[t] = 0.0f;
        if (i4 < n4) {
            const float4 mv = mul4_ru(nb4, load_f4(root_norm_f, i4));
            for (uint32_t t = 0; t < qp.n_targets; ++t)
                dots[t] = fma4_ru(mv, load_f4(batch_abs_f + t * qp.n_pad, i4), 0.0f);
        }
        bool surv = false;
        double max_p = 0.0;
        for (uint32_t t = 0; t < qp.n_targets; ++t) {
            const float bdot = block_reduce_sum_f_ru(dots[t], smem);
            __syncthreads();
            if (threadIdx.x == 0) {
                const double bnd = (static_cast<double>(bdot) + qp.tiny) * qp.scale_q + qp.slack;
                if (!isfinite(bnd) || !(bnd < target_cut_d[t])) surv = true;
                else max_p = fmax(max_p, bnd);
            }
        }
        if (threadIdx.x == 0) {
            if (surv) {
                s_survived = 1;
                s_slot = atomicAdd(alive_count, 1u);
                alive_orig_idx[s_slot] = static_cast<uint32_t>(idx);
            } else if (qp.single_mode) {
                atomic_max_double(omitted_d, max_p);
            }
        }
    }
    __syncthreads();
    if (!s_survived || i4 >= n4) return;

    const uint64_t slot = s_slot;
    store_f4(norm_b_out + slot * qp.n_pad, i4, nb4);
    store_f4(h_err_out + slot * qp.n_pad, i4, he4);
    if (need_proj && proj_b_out) {
        for (uint32_t p = 0; p < kProjPanels; ++p)
            store_f4(proj_b_out + (slot * kLeafPlanes + p) * qp.n_pad, i4, sp4[p]);
        store_f4(proj_b_out + (slot * kLeafPlanes + kProjPanels) * qp.n_pad, i4, pp4);
    }
}

// T3 (General N > 1024): Pure-FP32 float4 norm + h_err + proj_b (ZERO H_f writes!)
__global__ void compute_norm_proj_f_kernel(
    const float* __restrict__ inc_f,
    const float* __restrict__ I_f,
    const float* __restrict__ J_f,
    const PairU32* __restrict__ surv_mb,
    float* __restrict__ norm_b_f,
    float* __restrict__ h_err_f,
    float* __restrict__ proj_b_f,
    uint64_t m_chunk, uint64_t n, uint64_t n_pad, uint64_t l,
    float kappa_l_f, float tiny_f_sc, float perp_pad_f
) {
    const uint64_t n4 = n_pad >> 2;
    const uint64_t i4 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t idx = blockIdx.y;
    if (i4 >= n4 || idx >= m_chunk) return;

    const uint64_t m = surv_mb[idx].first;
    const uint64_t b = surv_mb[idx].second;
    const float* inc_b = inc_f + b * l * n_pad;
    const float* I_m = I_f ? (I_f + m * l * n_pad) : nullptr;
    const float* J_m = J_f ? (J_f + m * l * n_pad) : nullptr;

    float4 nb4, he4, sp4[4], pp4;
    scan_H_stats_f4(inc_b, I_m, J_m, i4, n, n_pad, l, kappa_l_f, tiny_f_sc, perp_pad_f,
                    nb4, he4, sp4, pp4, proj_b_f != nullptr);
    store_f4(norm_b_f + idx * n_pad, i4, nb4);
    store_f4(h_err_f + idx * n_pad, i4, he4);
    if (proj_b_f) {
        for (uint32_t p = 0; p < kProjPanels; ++p)
            store_f4(proj_b_f + (idx * kLeafPlanes + p) * n_pad, i4, sp4[p]);
        store_f4(proj_b_f + (idx * kLeafPlanes + kProjPanels) * n_pad, i4, pp4);
    }
}

// T3b (General N > 1024): Whole-row norm screen (float4 + Pure FP32 reduction!)
template<bool SingleTarget>
__global__ void screen_mb_whole_row_kernel(
    const float* __restrict__ norm_b_f,
    const float* __restrict__ root_norm_f,
    const float* __restrict__ batch_abs_f,
    const double* __restrict__ target_cut_d,
    uint64_t m_chunk,
    GpuQueryParams qp,
    uint32_t* __restrict__ alive_mb,
    uint32_t* __restrict__ alive_count,
    double* __restrict__ omitted_d
) {
    const uint64_t idx = blockIdx.x;
    if (idx >= m_chunk) return;
    const float* nb = norm_b_f + idx * qp.n_pad;
    const uint64_t n4 = qp.n_pad >> 2;

    __shared__ float smem[8];
    bool survived = false;
    double max_pruned = 0.0;

    if constexpr (SingleTarget) {
        float d0 = 0.0f;
        for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x)
            d0 = fma4_ru(mul4_ru(load_f4(nb, i4), load_f4(root_norm_f, i4)), load_f4(batch_abs_f, i4), d0);
        const float bdot = block_reduce_sum_f_ru(d0, smem);
        if (threadIdx.x == 0) {
            const double bnd = (static_cast<double>(bdot) + qp.tiny) * qp.scale_q + qp.slack;
            if (!isfinite(bnd) || !(bnd < target_cut_d[0])) survived = true;
            else max_pruned = bnd;
        }
    } else {
        float dots[kMaxTargets];
        #pragma unroll
        for (uint32_t t = 0; t < kMaxTargets; ++t) dots[t] = 0.0f;
        for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
            const float4 mv = mul4_ru(load_f4(nb, i4), load_f4(root_norm_f, i4));
            for (uint32_t t = 0; t < qp.n_targets; ++t)
                dots[t] = fma4_ru(mv, load_f4(batch_abs_f + t * qp.n_pad, i4), dots[t]);
        }
        for (uint32_t t = 0; t < qp.n_targets; ++t) {
            const float bdot = block_reduce_sum_f_ru(dots[t], smem);
            __syncthreads();
            if (threadIdx.x == 0) {
                const double bnd = (static_cast<double>(bdot) + qp.tiny) * qp.scale_q + qp.slack;
                if (!isfinite(bnd) || !(bnd < target_cut_d[t])) survived = true;
                else max_pruned = fmax(max_pruned, bnd);
            }
        }
    }
    if (threadIdx.x == 0) {
        if (survived) {
            const uint32_t pos = atomicAdd(alive_count, 1u);
            alive_mb[pos] = static_cast<uint32_t>(idx);
        } else if (qp.single_mode) {
            atomic_max_double(omitted_d, max_pruned);
        }
    }
}

// Helper for 4-panel group box projection (M, W) across 4 samples (float4)
__device__ __forceinline__ void eval_group_box_f4(
    float4 s0, float4 s1, float4 s2, float4 s3, float4 pp,
    float4 m0, float4 w0, float4 m1, float4 w1, float4 m2, float4 w2, float4 m3, float4 w3, float4 rm,
    float4& M_out, float4& W_out
) {
    M_out.x = fmaf(s3.x, m3.x, fmaf(s2.x, m2.x, fmaf(s1.x, m1.x, s0.x * m0.x)));
    M_out.y = fmaf(s3.y, m3.y, fmaf(s2.y, m2.y, fmaf(s1.y, m1.y, s0.y * m0.y)));
    M_out.z = fmaf(s3.z, m3.z, fmaf(s2.z, m2.z, fmaf(s1.z, m1.z, s0.z * m0.z)));
    M_out.w = fmaf(s3.w, m3.w, fmaf(s2.w, m2.w, fmaf(s1.w, m1.w, s0.w * m0.w)));

    W_out.x = __fmaf_ru(fabsf(s3.x), w3.x, __fmaf_ru(fabsf(s2.x), w2.x, __fmaf_ru(fabsf(s1.x), w1.x, __fmaf_ru(fabsf(s0.x), w0.x, __fmul_ru(pp.x, rm.x)))));
    W_out.y = __fmaf_ru(fabsf(s3.y), w3.y, __fmaf_ru(fabsf(s2.y), w2.y, __fmaf_ru(fabsf(s1.y), w1.y, __fmaf_ru(fabsf(s0.y), w0.y, __fmul_ru(pp.y, rm.y)))));
    W_out.z = __fmaf_ru(fabsf(s3.z), w3.z, __fmaf_ru(fabsf(s2.z), w2.z, __fmaf_ru(fabsf(s1.z), w1.z, __fmaf_ru(fabsf(s0.z), w0.z, __fmul_ru(pp.z, rm.z)))));
    W_out.w = __fmaf_ru(fabsf(s3.w), w3.w, __fmaf_ru(fabsf(s2.w), w2.w, __fmaf_ru(fabsf(s1.w), w1.w, __fmaf_ru(fabsf(s0.w), w0.w, __fmul_ru(pp.w, rm.w)))));
}

// Helper for 4-panel leaf box projection (M, W) across 4 samples (float4)
__device__ __forceinline__ void eval_leaf_box_f4(
    float4 s0, float4 s1, float4 s2, float4 s3, float4 pp,
    const float* lb, uint64_t np, uint64_t i4,
    float4& M_out, float4& W_out
) {
    const float4 b0 = load_f4(lb, i4);
    const float4 b1 = load_f4(lb + np, i4);
    const float4 b2 = load_f4(lb + 2 * np, i4);
    const float4 b3 = load_f4(lb + 3 * np, i4);
    const float4 rm = load_f4(lb + 4 * np, i4);
    M_out.x = fmaf(s3.x, b3.x, fmaf(s2.x, b2.x, fmaf(s1.x, b1.x, s0.x * b0.x)));
    M_out.y = fmaf(s3.y, b3.y, fmaf(s2.y, b2.y, fmaf(s1.y, b1.y, s0.y * b0.y)));
    M_out.z = fmaf(s3.z, b3.z, fmaf(s2.z, b2.z, fmaf(s1.z, b1.z, s0.z * b0.z)));
    M_out.w = fmaf(s3.w, b3.w, fmaf(s2.w, b2.w, fmaf(s1.w, b1.w, s0.w * b0.w)));
    W_out = mul4_ru(pp, rm);
}

__device__ __forceinline__ float fma4_rn(float4 a, float4 b, float acc) {
    acc = fmaf(a.x, b.x, acc);
    acc = fmaf(a.y, b.y, acc);
    acc = fmaf(a.z, b.z, acc);
    acc = fmaf(a.w, b.w, acc);
    return acc;
}

// T4a-WARP (n <= 4096): 1 warp per (row, grp) task, 8 warps/block! ZERO smem, ZERO __syncthreads(), ZERO FP64 reductions!
template<bool SingleTarget>
__global__ void screen_first_letter_groups_warp_kernel(
    const uint32_t* __restrict__ alive_rows,
    uint64_t m_alive,
    uint64_t n_groups,
    const float* __restrict__ norm_b_f,
    const float* __restrict__ h_err_f,
    const float* __restrict__ proj_b_f,
    const float* __restrict__ group_norms_f,
    const float* __restrict__ group_boxes_f,
    const float* __restrict__ batch_abs_f,
    const float* __restrict__ res_signed_f,
    const float* __restrict__ res_abs_f,
    const double* __restrict__ target_cut_d,
    GpuQueryParams qp,
    PairU32* __restrict__ surv_row_grp,
    uint32_t* __restrict__ surv_count,
    double* __restrict__ omitted_d
) {
    const uint64_t task_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (task_id >= m_alive * n_groups) return;

    const uint64_t row = task_id / n_groups;
    const uint64_t grp = task_id % n_groups;
    const uint32_t slot = alive_rows ? alive_rows[row] : static_cast<uint32_t>(row);
    const uint64_t n4 = qp.n_pad >> 2;
    const float* nb_p = norm_b_f + static_cast<uint64_t>(slot) * qp.n_pad;
    const float* he_p = h_err_f ? (h_err_f + static_cast<uint64_t>(slot) * qp.n_pad) : nullptr;
    const float* gn_p = group_norms_f + grp * qp.n_pad;

    double nb_dot_t[SingleTarget ? 1 : kMaxTargets];
    uint32_t mask = 0;
    double max_pruned = 0.0;

    // Pass 1: Pure FP32 float4 norm bound (skips he_p!)
    if constexpr (SingleTarget) {
        float d0 = 0.0f;
        for (uint64_t i4 = lane; i4 < n4; i4 += 32)
            d0 = fma4_ru(mul4_ru(load_f4(nb_p, i4), load_f4(gn_p, i4)), load_f4(batch_abs_f, i4), d0);
        const float bdot = warp_reduce_sum_f_ru(d0);
        if (lane == 0) {
            nb_dot_t[0] = static_cast<double>(bdot);
            const double bnd = (nb_dot_t[0] + qp.tiny) * qp.scale_q + qp.slack;
            if (!isfinite(bnd) || !(bnd < target_cut_d[0])) mask = 1u;
            else max_pruned = bnd;
        }
    } else {
        float dots[kMaxTargets];
        #pragma unroll
        for (uint32_t t = 0; t < kMaxTargets; ++t) dots[t] = 0.0f;
        for (uint64_t i4 = lane; i4 < n4; i4 += 32) {
            const float4 pn = mul4_ru(load_f4(nb_p, i4), load_f4(gn_p, i4));
            for (uint32_t t = 0; t < qp.n_targets; ++t)
                dots[t] = fma4_ru(pn, load_f4(batch_abs_f + t * qp.n_pad, i4), dots[t]);
        }
        for (uint32_t t = 0; t < qp.n_targets; ++t) {
            const float bdot = warp_reduce_sum_f_ru(dots[t]);
            if (lane == 0) {
                nb_dot_t[t] = static_cast<double>(bdot);
                const double bnd = (nb_dot_t[t] + qp.tiny) * qp.scale_q + qp.slack;
                if (!isfinite(bnd) || !(bnd < target_cut_d[t])) mask |= (1u << t);
                else max_pruned = fmax(max_pruned, bnd);
            }
        }
    }

    mask = __shfl_sync(0xffffffffu, mask, 0);
    if (!mask) {
        if (lane == 0 && qp.single_mode) atomic_max_double(omitted_d, max_pruned);
        return;
    }

    // Pass 2: 9-plane group box projected bound (pure FP32 float4!)
    if (proj_b_f && group_boxes_f && qp.l >= 6 && qp.r_scale > 0.0) {
        const uint64_t np = qp.n_pad;
        const float* pb = proj_b_f + static_cast<uint64_t>(slot) * kLeafPlanes * np;
        const float* gb = group_boxes_f + grp * kBoxPlanes * np;
        const uint64_t s_per_thr = (qp.n + 31) >> 5;
        const double flt_pad = (static_cast<double>(s_per_thr + qp.l) + 64.0) * static_cast<double>(FLT_EPSILON)
                             + 64.0 * static_cast<double>(qp.n + 1) * DBL_EPSILON;
        const double c_tiny = 64.0 * static_cast<double>(qp.n + 1) * static_cast<double>(qp.l + 1) * qp.r_scale * static_cast<double>(FLT_MIN);
        const double r_scale_up = qp.r_scale * (1.0 + 4.0 * DBL_EPSILON);

        if constexpr (SingleTarget) {
            float cs = 0.0f, ws = 0.0f, hs = 0.0f;
            for (uint64_t i4 = lane; i4 < n4; i4 += 32) {
                float4 M, W;
                eval_group_box_f4(
                    load_f4(pb, i4), load_f4(pb + np, i4), load_f4(pb + 2 * np, i4), load_f4(pb + 3 * np, i4), load_f4(pb + 4 * np, i4),
                    load_f4(gb, i4), load_f4(gb + np, i4), load_f4(gb + 2 * np, i4), load_f4(gb + 3 * np, i4),
                    load_f4(gb + 4 * np, i4), load_f4(gb + 5 * np, i4), load_f4(gb + 6 * np, i4), load_f4(gb + 7 * np, i4), load_f4(gb + 8 * np, i4),
                    M, W);
                const float4 rs = load_f4(res_signed_f, i4);
                const float4 ra = load_f4(res_abs_f, i4);
                cs = fma4_rn(rs, M, cs);
                ws = fma4_ru(ra, W, ws);
                if (he_p) hs = fma4_ru(mul4_ru(load_f4(he_p, i4), load_f4(gn_p, i4)), ra, hs);
            }
            const float bcs = warp_reduce_sum_f(cs);
            const float bws = warp_reduce_sum_f_ru(ws);
            const float bhs = he_p ? warp_reduce_sum_f_ru(hs) : 0.0f;
            if (lane == 0) {
                const double val = (fabs(static_cast<double>(bcs)) + static_cast<double>(bws)) * qp.r_scale
                                 + flt_pad * nb_dot_t[0] + static_cast<double>(bhs) * r_scale_up + c_tiny;
                const double bnd = (val + qp.tiny) * qp.scale_q + qp.slack;
                if (isfinite(bnd) && (bnd < target_cut_d[0])) {
                    mask = 0;
                    max_pruned = bnd;
                }
            }
        } else {
            float cs[kMaxTargets], ws[kMaxTargets], hs[kMaxTargets];
            #pragma unroll
            for (uint32_t t = 0; t < kMaxTargets; ++t) { cs[t] = 0.0f; ws[t] = 0.0f; hs[t] = 0.0f; }
            for (uint64_t i4 = lane; i4 < n4; i4 += 32) {
                float4 M, W;
                eval_group_box_f4(
                    load_f4(pb, i4), load_f4(pb + np, i4), load_f4(pb + 2 * np, i4), load_f4(pb + 3 * np, i4), load_f4(pb + 4 * np, i4),
                    load_f4(gb, i4), load_f4(gb + np, i4), load_f4(gb + 2 * np, i4), load_f4(gb + 3 * np, i4),
                    load_f4(gb + 4 * np, i4), load_f4(gb + 5 * np, i4), load_f4(gb + 6 * np, i4), load_f4(gb + 7 * np, i4), load_f4(gb + 8 * np, i4),
                    M, W);
                const float4 ph = he_p ? mul4_ru(load_f4(he_p, i4), load_f4(gn_p, i4)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (uint32_t t = 0; t < qp.n_targets; ++t) {
                    if (mask & (1u << t)) {
                        const float4 rs = load_f4(res_signed_f + t * np, i4);
                        const float4 ra = load_f4(res_abs_f + t * np, i4);
                        cs[t] = fma4_rn(rs, M, cs[t]);
                        ws[t] = fma4_ru(ra, W, ws[t]);
                        if (he_p) hs[t] = fma4_ru(ph, ra, hs[t]);
                    }
                }
            }
            uint32_t new_mask = 0;
            for (uint32_t t = 0; t < qp.n_targets; ++t) {
                if (!(mask & (1u << t))) continue;
                const float bcs = warp_reduce_sum_f(cs[t]);
                const float bws = warp_reduce_sum_f_ru(ws[t]);
                const float bhs = he_p ? warp_reduce_sum_f_ru(hs[t]) : 0.0f;
                if (lane == 0) {
                    const double val = (fabs(static_cast<double>(bcs)) + static_cast<double>(bws)) * qp.r_scale
                                     + flt_pad * nb_dot_t[t] + static_cast<double>(bhs) * r_scale_up + c_tiny;
                    const double bnd = (val + qp.tiny) * qp.scale_q + qp.slack;
                    if (!isfinite(bnd) || !(bnd < target_cut_d[t])) new_mask |= (1u << t);
                    else max_pruned = fmax(max_pruned, bnd);
                }
            }
            if (lane == 0) mask = new_mask;
        }
    }

    if (lane == 0) {
        if (mask) {
            const uint32_t pos = append_group(surv_count, grp, qp);
            surv_row_grp[pos] = {slot, static_cast<uint32_t>(grp)};
        } else if (qp.single_mode) {
            atomic_max_double(omitted_d, max_pruned);
        }
    }
}

// T4a-BLOCK (n > 4096): 256 threads per (row, grp), float4 + Pure FP32 reductions!
template<bool SingleTarget>
__global__ void screen_first_letter_groups_block_kernel(
    const uint32_t* __restrict__ alive_rows,
    uint64_t m_alive,
    uint64_t n_groups,
    const float* __restrict__ norm_b_f,
    const float* __restrict__ h_err_f,
    const float* __restrict__ proj_b_f,
    const float* __restrict__ group_norms_f,
    const float* __restrict__ group_boxes_f,
    const float* __restrict__ batch_abs_f,
    const float* __restrict__ res_signed_f,
    const float* __restrict__ res_abs_f,
    const double* __restrict__ target_cut_d,
    GpuQueryParams qp,
    PairU32* __restrict__ surv_row_grp,
    uint32_t* __restrict__ surv_count,
    double* __restrict__ omitted_d
) {
    const uint64_t row = blockIdx.x / n_groups;
    const uint64_t grp = blockIdx.x % n_groups;
    if (row >= m_alive) return;

    const uint32_t slot = alive_rows ? alive_rows[row] : static_cast<uint32_t>(row);
    const uint64_t n4 = qp.n_pad >> 2;
    const float* nb_p = norm_b_f + static_cast<uint64_t>(slot) * qp.n_pad;
    const float* he_p = h_err_f ? (h_err_f + static_cast<uint64_t>(slot) * qp.n_pad) : nullptr;
    const float* gn_p = group_norms_f + grp * qp.n_pad;

    __shared__ float smem[8];
    __shared__ uint16_t s_tmask;
    __shared__ double s_nb_dot[SingleTarget ? 1 : kMaxTargets];
    if (threadIdx.x == 0) s_tmask = 0;
    __syncthreads();

    double max_pruned = 0.0;
    if constexpr (SingleTarget) {
        float d0 = 0.0f;
        for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x)
            d0 = fma4_ru(mul4_ru(load_f4(nb_p, i4), load_f4(gn_p, i4)), load_f4(batch_abs_f, i4), d0);
        const float bdot = block_reduce_sum_f_ru(d0, smem);
        if (threadIdx.x == 0) {
            s_nb_dot[0] = static_cast<double>(bdot);
            const double bnd = (s_nb_dot[0] + qp.tiny) * qp.scale_q + qp.slack;
            if (!isfinite(bnd) || !(bnd < target_cut_d[0])) s_tmask = 1u;
            else max_pruned = bnd;
        }
    } else {
        float dots[kMaxTargets];
        #pragma unroll
        for (uint32_t t = 0; t < kMaxTargets; ++t) dots[t] = 0.0f;
        for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
            const float4 pn = mul4_ru(load_f4(nb_p, i4), load_f4(gn_p, i4));
            for (uint32_t t = 0; t < qp.n_targets; ++t)
                dots[t] = fma4_ru(pn, load_f4(batch_abs_f + t * qp.n_pad, i4), dots[t]);
        }
        uint16_t mask = 0;
        for (uint32_t t = 0; t < qp.n_targets; ++t) {
            const float bdot = block_reduce_sum_f_ru(dots[t], smem);
            __syncthreads();
            if (threadIdx.x == 0) {
                s_nb_dot[t] = static_cast<double>(bdot);
                const double bnd = (s_nb_dot[t] + qp.tiny) * qp.scale_q + qp.slack;
                if (!isfinite(bnd) || !(bnd < target_cut_d[t])) mask |= static_cast<uint16_t>(1u << t);
                else max_pruned = fmax(max_pruned, bnd);
            }
        }
        if (threadIdx.x == 0) s_tmask = mask;
    }
    __syncthreads();

    uint16_t mask = s_tmask;
    if (!mask) {
        if (threadIdx.x == 0 && qp.single_mode) atomic_max_double(omitted_d, max_pruned);
        return;
    }

    if (proj_b_f && group_boxes_f && qp.l >= 6 && qp.r_scale > 0.0) {
        const uint64_t np = qp.n_pad;
        const float* pb = proj_b_f + static_cast<uint64_t>(slot) * kLeafPlanes * np;
        const float* gb = group_boxes_f + grp * kBoxPlanes * np;
        const uint64_t s_per_thr = (qp.n + blockDim.x - 1) / blockDim.x;
        const double flt_pad = (static_cast<double>(s_per_thr + qp.l) + 64.0) * static_cast<double>(FLT_EPSILON)
                             + 64.0 * static_cast<double>(qp.n + 1) * DBL_EPSILON;
        const double c_tiny = 64.0 * static_cast<double>(qp.n + 1) * static_cast<double>(qp.l + 1) * qp.r_scale * static_cast<double>(FLT_MIN);
        const double r_scale_up = qp.r_scale * (1.0 + 4.0 * DBL_EPSILON);

        if constexpr (SingleTarget) {
            float cs = 0.0f, ws = 0.0f, hs = 0.0f;
            for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
                float4 M, W;
                eval_group_box_f4(
                    load_f4(pb, i4), load_f4(pb + np, i4), load_f4(pb + 2 * np, i4), load_f4(pb + 3 * np, i4), load_f4(pb + 4 * np, i4),
                    load_f4(gb, i4), load_f4(gb + np, i4), load_f4(gb + 2 * np, i4), load_f4(gb + 3 * np, i4),
                    load_f4(gb + 4 * np, i4), load_f4(gb + 5 * np, i4), load_f4(gb + 6 * np, i4), load_f4(gb + 7 * np, i4), load_f4(gb + 8 * np, i4),
                    M, W);
                const float4 rs = load_f4(res_signed_f, i4);
                const float4 ra = load_f4(res_abs_f, i4);
                cs = fma4_rn(rs, M, cs);
                ws = fma4_ru(ra, W, ws);
                if (he_p) hs = fma4_ru(mul4_ru(load_f4(he_p, i4), load_f4(gn_p, i4)), ra, hs);
            }
            const float bcs = block_reduce_sum_f(cs, smem); __syncthreads();
            const float bws = block_reduce_sum_f_ru(ws, smem); __syncthreads();
            const float bhs = he_p ? block_reduce_sum_f_ru(hs, smem) : 0.0f;
            if (threadIdx.x == 0) {
                const double val = (fabs(static_cast<double>(bcs)) + static_cast<double>(bws)) * qp.r_scale
                                 + flt_pad * s_nb_dot[0] + static_cast<double>(bhs) * r_scale_up + c_tiny;
                const double bnd = (val + qp.tiny) * qp.scale_q + qp.slack;
                if (isfinite(bnd) && (bnd < target_cut_d[0])) {
                    s_tmask = 0;
                    max_pruned = bnd;
                }
            }
        } else {
            float cs[kMaxTargets], ws[kMaxTargets], hs[kMaxTargets];
            #pragma unroll
            for (uint32_t t = 0; t < kMaxTargets; ++t) { cs[t] = 0.0f; ws[t] = 0.0f; hs[t] = 0.0f; }
            for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
                float4 M, W;
                eval_group_box_f4(
                    load_f4(pb, i4), load_f4(pb + np, i4), load_f4(pb + 2 * np, i4), load_f4(pb + 3 * np, i4), load_f4(pb + 4 * np, i4),
                    load_f4(gb, i4), load_f4(gb + np, i4), load_f4(gb + 2 * np, i4), load_f4(gb + 3 * np, i4),
                    load_f4(gb + 4 * np, i4), load_f4(gb + 5 * np, i4), load_f4(gb + 6 * np, i4), load_f4(gb + 7 * np, i4), load_f4(gb + 8 * np, i4),
                    M, W);
                const float4 ph = he_p ? mul4_ru(load_f4(he_p, i4), load_f4(gn_p, i4)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (uint32_t t = 0; t < qp.n_targets; ++t) {
                    if (mask & (1u << t)) {
                        const float4 rs = load_f4(res_signed_f + t * np, i4);
                        const float4 ra = load_f4(res_abs_f + t * np, i4);
                        cs[t] = fma4_rn(rs, M, cs[t]);
                        ws[t] = fma4_ru(ra, W, ws[t]);
                        if (he_p) hs[t] = fma4_ru(ph, ra, hs[t]);
                    }
                }
            }
            uint16_t new_mask = 0;
            for (uint32_t t = 0; t < qp.n_targets; ++t) {
                if (!(mask & (1u << t))) continue;
                const float bcs = block_reduce_sum_f(cs[t], smem); __syncthreads();
                const float bws = block_reduce_sum_f_ru(ws[t], smem); __syncthreads();
                const float bhs = he_p ? block_reduce_sum_f_ru(hs[t], smem) : 0.0f;
                if (he_p) __syncthreads();
                if (threadIdx.x == 0) {
                    const double val = (fabs(static_cast<double>(bcs)) + static_cast<double>(bws)) * qp.r_scale
                                     + flt_pad * s_nb_dot[t] + static_cast<double>(bhs) * r_scale_up + c_tiny;
                    const double bnd = (val + qp.tiny) * qp.scale_q + qp.slack;
                    if (!isfinite(bnd) || !(bnd < target_cut_d[t])) new_mask |= static_cast<uint16_t>(1u << t);
                    else max_pruned = fmax(max_pruned, bnd);
                }
            }
            if (threadIdx.x == 0) s_tmask = new_mask;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        if (s_tmask) {
            const uint32_t pos = append_group(surv_count, grp, qp);
            surv_row_grp[pos] = {slot, static_cast<uint32_t>(grp)};
        } else if (qp.single_mode) {
            atomic_max_double(omitted_d, max_pruned);
        }
    }
}

// T4b-WARP (n <= 4096): 1 warp per 4-letter tile (8 tiles per 256-thread block)!
// ZERO shared memory, ZERO __syncthreads(), ZERO FP64 reductions, float4 loads, skips he_p in Pass 1!
// Emits tiles_out, increments tile_counters[0] (+1 tile) and tile_counters[1] (+cnt pairs)!
template<bool SingleTarget>
__global__ void screen_first_letters_warp_kernel(
    const uint32_t* __restrict__ row_to_slot,
    const uint32_t* __restrict__ slot_to_orig,
    const PairU32* __restrict__ group_tasks,
    uint64_t n_tasks_total,
    uint64_t m_alive,
    const float* __restrict__ norm_b_f,
    const float* __restrict__ h_err_f,
    const float* __restrict__ proj_b_f,
    const float* __restrict__ term_norms_f,
    const float* __restrict__ leaf_boxes_f,
    const float* __restrict__ batch_abs_f,
    const float* __restrict__ res_signed_f,
    const float* __restrict__ res_abs_f,
    const double* __restrict__ target_cut_d,
    GpuQueryParams qp,
    ContractTile* __restrict__ tiles_out,
    uint32_t* __restrict__ tile_counters, // [0]=n_tiles, [1]=n_pairs
    double* __restrict__ omitted_d
) {
    const uint64_t tid = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (tid >= n_tasks_total) return;

    uint32_t slot;
    uint64_t a0;
    if (group_tasks) {
        const uint64_t gtid = tid >> 1;
        const uint64_t half = tid & 1u;
        slot = group_tasks[gtid].first;
        a0 = static_cast<uint64_t>(group_tasks[gtid].second) * kGroupWidth + (half << 2);
        if (a0 >= qp.d) return;
    } else {
        const uint64_t n_a_blocks = (qp.d + 3) >> 2;
        const uint64_t row = tid / n_a_blocks;
        const uint64_t ablk = tid % n_a_blocks;
        if (row >= m_alive) return;
        slot = row_to_slot ? row_to_slot[row] : static_cast<uint32_t>(row);
        a0 = ablk << 2;
    }
    const uint32_t orig_mb = slot_to_orig ? slot_to_orig[slot] : slot;
    const uint32_t na = static_cast<uint32_t>((a0 + 4 <= qp.d) ? 4 : (qp.d - a0));
    const uint64_t np = qp.n_pad;
    const uint64_t n4 = np >> 2;

    const float* nb_p = norm_b_f + static_cast<uint64_t>(slot) * np;
    const float* he_p = h_err_f ? (h_err_f + static_cast<uint64_t>(slot) * np) : nullptr;
    const float* an0 = term_norms_f + (a0 + 0) * np;
    const float* an1 = term_norms_f + (na > 1 ? a0 + 1 : a0) * np;
    const float* an2 = term_norms_f + (na > 2 ? a0 + 2 : a0) * np;
    const float* an3 = term_norms_f + (na > 3 ? a0 + 3 : a0) * np;

    uint16_t tmask[4] = {0, 0, 0, 0};
    double nb_dot[4][SingleTarget ? 1 : kMaxTargets];
    double he_dot[4][SingleTarget ? 1 : kMaxTargets];
    double max_pruned = 0.0;

    if (lane == 0) {
        for (uint32_t u = 0; u < 4; ++u) {
            for (uint32_t t = 0; t < (SingleTarget ? 1u : qp.n_targets); ++t) {
                nb_dot[u][t] = 0.0;
                he_dot[u][t] = 0.0;
            }
        }
    }

    // Pass 1: Pure FP32 float4 norm bound (skips he_p!)
    if constexpr (SingleTarget) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint64_t i4 = lane; i4 < n4; i4 += 32) {
            const float4 nbra = mul4_ru(load_f4(nb_p, i4), load_f4(batch_abs_f, i4));
            d0 = fma4_ru(nbra, load_f4(an0, i4), d0);
            if (na > 1) d1 = fma4_ru(nbra, load_f4(an1, i4), d1);
            if (na > 2) d2 = fma4_ru(nbra, load_f4(an2, i4), d2);
            if (na > 3) d3 = fma4_ru(nbra, load_f4(an3, i4), d3);
        }
        const float dv[4] = {d0, d1, d2, d3};
        for (uint32_t u = 0; u < na; ++u) {
            const float bdot = warp_reduce_sum_f_ru(dv[u]);
            if (lane == 0) {
                nb_dot[u][0] = static_cast<double>(bdot);
                const double bnd = (nb_dot[u][0] + qp.tiny) * qp.scale_q + qp.slack;
                if (!isfinite(bnd) || !(bnd < target_cut_d[0])) tmask[u] = 1u;
                else max_pruned = fmax(max_pruned, bnd);
            }
        }
        uint32_t packed = (lane == 0) ? (tmask[0] | (tmask[1] << 1) | (tmask[2] << 2) | (tmask[3] << 3)) : 0u;
        packed = __shfl_sync(0xffffffffu, packed, 0);
        if (!packed) {
            if (lane == 0 && qp.single_mode) atomic_max_double(omitted_d, max_pruned);
            return;
        }
        tmask[0] = packed & 1u;
        tmask[1] = (packed >> 1) & 1u;
        tmask[2] = (packed >> 2) & 1u;
        tmask[3] = (packed >> 3) & 1u;
    } else {
        const float* an_p[4] = {an0, an1, an2, an3};
        for (uint32_t u = 0; u < na; ++u) {
            float dots[kMaxTargets];
            #pragma unroll
            for (uint32_t t = 0; t < kMaxTargets; ++t) dots[t] = 0.0f;
            for (uint64_t i4 = lane; i4 < n4; i4 += 32) {
                const float4 pn = mul4_ru(load_f4(nb_p, i4), load_f4(an_p[u], i4));
                for (uint32_t t = 0; t < qp.n_targets; ++t)
                    dots[t] = fma4_ru(pn, load_f4(batch_abs_f + t * np, i4), dots[t]);
            }
            uint16_t mask = 0;
            double local_p = 0.0;
            for (uint32_t t = 0; t < qp.n_targets; ++t) {
                const float bdot = warp_reduce_sum_f_ru(dots[t]);
                if (lane == 0) {
                    nb_dot[u][t] = static_cast<double>(bdot);
                    const double bnd = (nb_dot[u][t] + qp.tiny) * qp.scale_q + qp.slack;
                    if (!isfinite(bnd) || !(bnd < target_cut_d[t])) mask |= static_cast<uint16_t>(1u << t);
                    else local_p = fmax(local_p, bnd);
                }
            }
            if (lane == 0) {
                tmask[u] = mask;
                if (!mask) max_pruned = fmax(max_pruned, local_p);
            }
        }
        uint32_t m01 = (lane == 0) ? (static_cast<uint32_t>(tmask[0]) | (static_cast<uint32_t>(tmask[1]) << 16)) : 0u;
        uint32_t m23 = (lane == 0) ? (static_cast<uint32_t>(tmask[2]) | (static_cast<uint32_t>(tmask[3]) << 16)) : 0u;
        m01 = __shfl_sync(0xffffffffu, m01, 0);
        m23 = __shfl_sync(0xffffffffu, m23, 0);
        if (!(m01 | m23)) {
            if (lane == 0 && qp.single_mode) atomic_max_double(omitted_d, max_pruned);
            return;
        }
        tmask[0] = static_cast<uint16_t>(m01 & 0xffffu);
        tmask[1] = static_cast<uint16_t>(m01 >> 16);
        tmask[2] = static_cast<uint16_t>(m23 & 0xffffu);
        tmask[3] = static_cast<uint16_t>(m23 >> 16);
    }

    // Pass 2: Pure FP32 float4 4-panel projected bound + lazy he_dot ONLY for survivors!
    const bool do_proj = (proj_b_f && leaf_boxes_f && qp.l >= 6 && qp.r_scale > 0.0);
    if (do_proj) {
        const float* pb = proj_b_f + static_cast<uint64_t>(slot) * kLeafPlanes * np;
        const uint64_t s_per_thr = (qp.n + 31) >> 5;
        const double flt_pad = (static_cast<double>(s_per_thr + qp.l) + 64.0) * static_cast<double>(FLT_EPSILON)
                             + 64.0 * static_cast<double>(qp.n + 1) * DBL_EPSILON;
        const double c_tiny = 64.0 * static_cast<double>(qp.n + 1) * static_cast<double>(qp.l + 1) * qp.r_scale * static_cast<double>(FLT_MIN);
        const double r_scale_up = qp.r_scale * (1.0 + 4.0 * DBL_EPSILON);

        if constexpr (SingleTarget) {
            float cs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float ws[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float hs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const float* lb0 = leaf_boxes_f + (a0 + 0) * kLeafPlanes * np;
            const float* lb1 = leaf_boxes_f + (na > 1 ? a0 + 1 : a0) * kLeafPlanes * np;
            const float* lb2 = leaf_boxes_f + (na > 2 ? a0 + 2 : a0) * kLeafPlanes * np;
            const float* lb3 = leaf_boxes_f + (na > 3 ? a0 + 3 : a0) * kLeafPlanes * np;

            for (uint64_t i4 = lane; i4 < n4; i4 += 32) {
                const float4 s0 = load_f4(pb, i4);
                const float4 s1 = load_f4(pb + np, i4);
                const float4 s2 = load_f4(pb + 2 * np, i4);
                const float4 s3 = load_f4(pb + 3 * np, i4);
                const float4 pp = load_f4(pb + 4 * np, i4);
                const float4 rs = load_f4(res_signed_f, i4);
                const float4 ra = load_f4(res_abs_f, i4);
                const float4 hera = he_p ? mul4_ru(load_f4(he_p, i4), ra) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (tmask[0]) {
                    float4 M, W; eval_leaf_box_f4(s0, s1, s2, s3, pp, lb0, np, i4, M, W);
                    cs[0] = fma4_rn(rs, M, cs[0]); ws[0] = fma4_ru(ra, W, ws[0]);
                    if (he_p) hs[0] = fma4_ru(hera, load_f4(an0, i4), hs[0]);
                }
                if (tmask[1]) {
                    float4 M, W; eval_leaf_box_f4(s0, s1, s2, s3, pp, lb1, np, i4, M, W);
                    cs[1] = fma4_rn(rs, M, cs[1]); ws[1] = fma4_ru(ra, W, ws[1]);
                    if (he_p) hs[1] = fma4_ru(hera, load_f4(an1, i4), hs[1]);
                }
                if (tmask[2]) {
                    float4 M, W; eval_leaf_box_f4(s0, s1, s2, s3, pp, lb2, np, i4, M, W);
                    cs[2] = fma4_rn(rs, M, cs[2]); ws[2] = fma4_ru(ra, W, ws[2]);
                    if (he_p) hs[2] = fma4_ru(hera, load_f4(an2, i4), hs[2]);
                }
                if (tmask[3]) {
                    float4 M, W; eval_leaf_box_f4(s0, s1, s2, s3, pp, lb3, np, i4, M, W);
                    cs[3] = fma4_rn(rs, M, cs[3]); ws[3] = fma4_ru(ra, W, ws[3]);
                    if (he_p) hs[3] = fma4_ru(hera, load_f4(an3, i4), hs[3]);
                }
            }
            for (uint32_t u = 0; u < na; ++u) {
                if (!tmask[u]) continue;
                const float bcs = warp_reduce_sum_f(cs[u]);
                const float bws = warp_reduce_sum_f_ru(ws[u]);
                const float bhs = he_p ? warp_reduce_sum_f_ru(hs[u]) : 0.0f;
                if (lane == 0) {
                    he_dot[u][0] = static_cast<double>(bhs) * r_scale_up;
                    const double val = (fabs(static_cast<double>(bcs)) + static_cast<double>(bws)) * qp.r_scale
                                     + flt_pad * nb_dot[u][0] + he_dot[u][0] + c_tiny;
                    const double bnd = (val + qp.tiny) * qp.scale_q + qp.slack;
                    if (isfinite(bnd) && (bnd < target_cut_d[0])) {
                        tmask[u] = 0;
                        max_pruned = fmax(max_pruned, bnd);
                    }
                }
            }
        } else {
            const float* an_p[4] = {an0, an1, an2, an3};
            for (uint32_t u = 0; u < na; ++u) {
                const uint16_t mask = tmask[u];
                if (!mask) continue;
                const float* lb = leaf_boxes_f + (a0 + u) * kLeafPlanes * np;
                float cs[kMaxTargets], ws[kMaxTargets], hs[kMaxTargets];
                #pragma unroll
                for (uint32_t t = 0; t < kMaxTargets; ++t) { cs[t] = 0.0f; ws[t] = 0.0f; hs[t] = 0.0f; }
                for (uint64_t i4 = lane; i4 < n4; i4 += 32) {
                    float4 M, W;
                    eval_leaf_box_f4(load_f4(pb, i4), load_f4(pb + np, i4), load_f4(pb + 2 * np, i4),
                                     load_f4(pb + 3 * np, i4), load_f4(pb + 4 * np, i4), lb, np, i4, M, W);
                    const float4 ph = he_p ? mul4_ru(load_f4(he_p, i4), load_f4(an_p[u], i4)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (uint32_t t = 0; t < qp.n_targets; ++t) {
                        if (mask & (1u << t)) {
                            const float4 rs = load_f4(res_signed_f + t * np, i4);
                            const float4 ra = load_f4(res_abs_f + t * np, i4);
                            cs[t] = fma4_rn(rs, M, cs[t]);
                            ws[t] = fma4_ru(ra, W, ws[t]);
                            if (he_p) hs[t] = fma4_ru(ph, ra, hs[t]);
                        }
                    }
                }
                uint16_t new_mask = 0;
                double local_p = 0.0;
                for (uint32_t t = 0; t < qp.n_targets; ++t) {
                    if (!(mask & (1u << t))) continue;
                    const float bcs = warp_reduce_sum_f(cs[t]);
                    const float bws = warp_reduce_sum_f_ru(ws[t]);
                    const float bhs = he_p ? warp_reduce_sum_f_ru(hs[t]) : 0.0f;
                    if (lane == 0) {
                        he_dot[u][t] = static_cast<double>(bhs) * r_scale_up;
                        const double val = (fabs(static_cast<double>(bcs)) + static_cast<double>(bws)) * qp.r_scale
                                         + flt_pad * nb_dot[u][t] + he_dot[u][t] + c_tiny;
                        const double bnd = (val + qp.tiny) * qp.scale_q + qp.slack;
                        if (!isfinite(bnd) || !(bnd < target_cut_d[t])) new_mask |= static_cast<uint16_t>(1u << t);
                        else local_p = fmax(local_p, bnd);
                    }
                }
                if (lane == 0) {
                    tmask[u] = new_mask;
                    if (!new_mask) max_pruned = fmax(max_pruned, local_p);
                }
            }
        }
    } else if (he_p) {
        // Short-path fallback (l < 6): compute he_dot directly for Pass 1 survivors
        const float* an_p[4] = {an0, an1, an2, an3};
        for (uint32_t u = 0; u < na; ++u) {
            const uint16_t mask = tmask[u];
            if (!mask) continue;
            if constexpr (SingleTarget) {
                float h0 = 0.0f;
                for (uint64_t i4 = lane; i4 < n4; i4 += 32)
                    h0 = fma4_ru(mul4_ru(load_f4(he_p, i4), load_f4(an_p[u], i4)), load_f4(batch_abs_f, i4), h0);
                const float bh = warp_reduce_sum_f_ru(h0);
                if (lane == 0) he_dot[u][0] = static_cast<double>(bh);
            } else {
                float hs[kMaxTargets];
                #pragma unroll
                for (uint32_t t = 0; t < kMaxTargets; ++t) hs[t] = 0.0f;
                for (uint64_t i4 = lane; i4 < n4; i4 += 32) {
                    const float4 ph = mul4_ru(load_f4(he_p, i4), load_f4(an_p[u], i4));
                    for (uint32_t t = 0; t < qp.n_targets; ++t)
                        if (mask & (1u << t)) hs[t] = fma4_ru(ph, load_f4(batch_abs_f + t * np, i4), hs[t]);
                }
                for (uint32_t t = 0; t < qp.n_targets; ++t) {
                    if (!(mask & (1u << t))) continue;
                    const float bh = warp_reduce_sum_f_ru(hs[t]);
                    if (lane == 0) he_dot[u][t] = static_cast<double>(bh);
                }
            }
        }
    }

    if (lane == 0) {
        if (qp.single_mode && max_pruned > 0.0) atomic_max_double(omitted_d, max_pruned);
        ContractTile tile{};
        tile.mb_idx = orig_mb;
        uint16_t cnt = 0;
        for (uint32_t u = 0; u < na; ++u) {
            if (!tmask[u]) continue;
            tile.a[cnt] = static_cast<uint16_t>(a0 + u);
            tile.t_mask[cnt] = tmask[u];
            double nb_e = 0.0, he_e = 0.0;
            if constexpr (SingleTarget) {
                const double inv_m = 1.0 / qp.mul[0];
                nb_e = nb_dot[u][0] * inv_m;
                he_e = he_dot[u][0] * inv_m;
            } else {
                for (uint32_t t = 0; t < qp.n_targets; ++t) {
                    if (tmask[u] & (1u << t)) {
                        const double inv_m = 1.0 / qp.mul[t];
                        nb_e = fmax(nb_e, nb_dot[u][t] * inv_m);
                        he_e = fmax(he_e, he_dot[u][t] * inv_m);
                    }
                }
            }
            tile.nb_env[cnt] = __double2float_ru(nb_e);
            tile.he_env[cnt] = __double2float_ru(he_e);
            ++cnt;
        }
        if (cnt > 0) {
            tile.cnt = cnt;
            const uint32_t pos = atomicAdd(&tile_counters[0], 1u);
            atomicAdd(&tile_counters[1], static_cast<uint32_t>(cnt));
            tiles_out[pos] = tile;
        }
    }
}

// T4b-BLOCK (n > 4096): 256 threads per 4-letter tile, float4 + Pure FP32 reductions!
template<bool SingleTarget>
__global__ void screen_first_letters_block_kernel(
    const uint32_t* __restrict__ row_to_slot,
    const uint32_t* __restrict__ slot_to_orig,
    const PairU32* __restrict__ group_tasks,
    uint64_t n_blocks_total,
    uint64_t m_alive,
    const float* __restrict__ norm_b_f,
    const float* __restrict__ h_err_f,
    const float* __restrict__ proj_b_f,
    const float* __restrict__ term_norms_f,
    const float* __restrict__ leaf_boxes_f,
    const float* __restrict__ batch_abs_f,
    const float* __restrict__ res_signed_f,
    const float* __restrict__ res_abs_f,
    const double* __restrict__ target_cut_d,
    GpuQueryParams qp,
    ContractTile* __restrict__ tiles_out,
    uint32_t* __restrict__ tile_counters,
    double* __restrict__ omitted_d
) {
    if (blockIdx.x >= n_blocks_total) return;

    uint32_t slot;
    uint64_t a0;
    if (group_tasks) {
        const uint64_t gtid = blockIdx.x >> 1;
        const uint64_t half = blockIdx.x & 1u;
        slot = group_tasks[gtid].first;
        a0 = static_cast<uint64_t>(group_tasks[gtid].second) * kGroupWidth + (half << 2);
        if (a0 >= qp.d) return;
    } else {
        const uint64_t n_a_blocks = (qp.d + 3) >> 2;
        const uint64_t row = blockIdx.x / n_a_blocks;
        const uint64_t ablk = blockIdx.x % n_a_blocks;
        if (row >= m_alive) return;
        slot = row_to_slot ? row_to_slot[row] : static_cast<uint32_t>(row);
        a0 = ablk << 2;
    }
    const uint32_t orig_mb = slot_to_orig ? slot_to_orig[slot] : slot;
    const uint32_t na = static_cast<uint32_t>((a0 + 4 <= qp.d) ? 4 : (qp.d - a0));
    const uint64_t np = qp.n_pad;
    const uint64_t n4 = np >> 2;

    const float* nb_p = norm_b_f + static_cast<uint64_t>(slot) * np;
    const float* he_p = h_err_f ? (h_err_f + static_cast<uint64_t>(slot) * np) : nullptr;
    const float* an0 = term_norms_f + (a0 + 0) * np;
    const float* an1 = term_norms_f + (na > 1 ? a0 + 1 : a0) * np;
    const float* an2 = term_norms_f + (na > 2 ? a0 + 2 : a0) * np;
    const float* an3 = term_norms_f + (na > 3 ? a0 + 3 : a0) * np;

    __shared__ float smem[8];
    __shared__ uint16_t s_tmask[4];
    __shared__ double s_nb_dot[4][SingleTarget ? 1 : kMaxTargets];
    __shared__ double s_he_dot[4][SingleTarget ? 1 : kMaxTargets];
    __shared__ double s_max_pruned;
    if (threadIdx.x == 0) {
        s_tmask[0] = s_tmask[1] = s_tmask[2] = s_tmask[3] = 0;
        s_max_pruned = 0.0;
        for (uint32_t u = 0; u < 4; ++u)
            for (uint32_t t = 0; t < (SingleTarget ? 1u : qp.n_targets); ++t)
                s_he_dot[u][t] = 0.0;
    }
    __syncthreads();

    if constexpr (SingleTarget) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
            const float4 nbra = mul4_ru(load_f4(nb_p, i4), load_f4(batch_abs_f, i4));
            d0 = fma4_ru(nbra, load_f4(an0, i4), d0);
            if (na > 1) d1 = fma4_ru(nbra, load_f4(an1, i4), d1);
            if (na > 2) d2 = fma4_ru(nbra, load_f4(an2, i4), d2);
            if (na > 3) d3 = fma4_ru(nbra, load_f4(an3, i4), d3);
        }
        const float dv[4] = {d0, d1, d2, d3};
        for (uint32_t u = 0; u < na; ++u) {
            const float bdot = block_reduce_sum_f_ru(dv[u], smem);
            __syncthreads();
            if (threadIdx.x == 0) {
                s_nb_dot[u][0] = static_cast<double>(bdot);
                const double bnd = (s_nb_dot[u][0] + qp.tiny) * qp.scale_q + qp.slack;
                if (!isfinite(bnd) || !(bnd < target_cut_d[0])) s_tmask[u] = 1u;
                else s_max_pruned = fmax(s_max_pruned, bnd);
            }
        }
    } else {
        const float* an_p[4] = {an0, an1, an2, an3};
        for (uint32_t u = 0; u < na; ++u) {
            float dots[kMaxTargets];
            #pragma unroll
            for (uint32_t t = 0; t < kMaxTargets; ++t) dots[t] = 0.0f;
            for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
                const float4 pn = mul4_ru(load_f4(nb_p, i4), load_f4(an_p[u], i4));
                for (uint32_t t = 0; t < qp.n_targets; ++t)
                    dots[t] = fma4_ru(pn, load_f4(batch_abs_f + t * np, i4), dots[t]);
            }
            uint16_t mask = 0;
            double local_p = 0.0;
            for (uint32_t t = 0; t < qp.n_targets; ++t) {
                const float bdot = block_reduce_sum_f_ru(dots[t], smem);
                __syncthreads();
                if (threadIdx.x == 0) {
                    s_nb_dot[u][t] = static_cast<double>(bdot);
                    const double bnd = (s_nb_dot[u][t] + qp.tiny) * qp.scale_q + qp.slack;
                    if (!isfinite(bnd) || !(bnd < target_cut_d[t])) mask |= static_cast<uint16_t>(1u << t);
                    else local_p = fmax(local_p, bnd);
                }
            }
            if (threadIdx.x == 0) {
                s_tmask[u] = mask;
                if (!mask) s_max_pruned = fmax(s_max_pruned, local_p);
            }
        }
    }
    __syncthreads();

    if (!(s_tmask[0] | s_tmask[1] | s_tmask[2] | s_tmask[3])) {
        if (threadIdx.x == 0 && qp.single_mode) atomic_max_double(omitted_d, s_max_pruned);
        return;
    }

    const bool do_proj = (proj_b_f && leaf_boxes_f && qp.l >= 6 && qp.r_scale > 0.0);
    if (do_proj) {
        const float* pb = proj_b_f + static_cast<uint64_t>(slot) * kLeafPlanes * np;
        const uint64_t s_per_thr = (qp.n + blockDim.x - 1) / blockDim.x;
        const double flt_pad = (static_cast<double>(s_per_thr + qp.l) + 64.0) * static_cast<double>(FLT_EPSILON)
                             + 64.0 * static_cast<double>(qp.n + 1) * DBL_EPSILON;
        const double c_tiny = 64.0 * static_cast<double>(qp.n + 1) * static_cast<double>(qp.l + 1) * qp.r_scale * static_cast<double>(FLT_MIN);
        const double r_scale_up = qp.r_scale * (1.0 + 4.0 * DBL_EPSILON);

        if constexpr (SingleTarget) {
            float cs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float ws[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float hs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t m0 = s_tmask[0], m1 = s_tmask[1], m2 = s_tmask[2], m3 = s_tmask[3];
            const float* lb0 = leaf_boxes_f + (a0 + 0) * kLeafPlanes * np;
            const float* lb1 = leaf_boxes_f + (na > 1 ? a0 + 1 : a0) * kLeafPlanes * np;
            const float* lb2 = leaf_boxes_f + (na > 2 ? a0 + 2 : a0) * kLeafPlanes * np;
            const float* lb3 = leaf_boxes_f + (na > 3 ? a0 + 3 : a0) * kLeafPlanes * np;

            for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
                const float4 s0 = load_f4(pb, i4);
                const float4 s1 = load_f4(pb + np, i4);
                const float4 s2 = load_f4(pb + 2 * np, i4);
                const float4 s3 = load_f4(pb + 3 * np, i4);
                const float4 pp = load_f4(pb + 4 * np, i4);
                const float4 rs = load_f4(res_signed_f, i4);
                const float4 ra = load_f4(res_abs_f, i4);
                const float4 hera = he_p ? mul4_ru(load_f4(he_p, i4), ra) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (m0) { float4 M, W; eval_leaf_box_f4(s0, s1, s2, s3, pp, lb0, np, i4, M, W); cs[0] = fma4_rn(rs, M, cs[0]); ws[0] = fma4_ru(ra, W, ws[0]); if (he_p) hs[0] = fma4_ru(hera, load_f4(an0, i4), hs[0]); }
                if (m1) { float4 M, W; eval_leaf_box_f4(s0, s1, s2, s3, pp, lb1, np, i4, M, W); cs[1] = fma4_rn(rs, M, cs[1]); ws[1] = fma4_ru(ra, W, ws[1]); if (he_p) hs[1] = fma4_ru(hera, load_f4(an1, i4), hs[1]); }
                if (m2) { float4 M, W; eval_leaf_box_f4(s0, s1, s2, s3, pp, lb2, np, i4, M, W); cs[2] = fma4_rn(rs, M, cs[2]); ws[2] = fma4_ru(ra, W, ws[2]); if (he_p) hs[2] = fma4_ru(hera, load_f4(an2, i4), hs[2]); }
                if (m3) { float4 M, W; eval_leaf_box_f4(s0, s1, s2, s3, pp, lb3, np, i4, M, W); cs[3] = fma4_rn(rs, M, cs[3]); ws[3] = fma4_ru(ra, W, ws[3]); if (he_p) hs[3] = fma4_ru(hera, load_f4(an3, i4), hs[3]); }
            }
            for (uint32_t u = 0; u < na; ++u) {
                if (!s_tmask[u]) continue;
                const float bcs = block_reduce_sum_f(cs[u], smem); __syncthreads();
                const float bws = block_reduce_sum_f_ru(ws[u], smem); __syncthreads();
                const float bhs = he_p ? block_reduce_sum_f_ru(hs[u], smem) : 0.0f;
                if (he_p) __syncthreads();
                if (threadIdx.x == 0) {
                    s_he_dot[u][0] = static_cast<double>(bhs) * r_scale_up;
                    const double val = (fabs(static_cast<double>(bcs)) + static_cast<double>(bws)) * qp.r_scale
                                     + flt_pad * s_nb_dot[u][0] + s_he_dot[u][0] + c_tiny;
                    const double bnd = (val + qp.tiny) * qp.scale_q + qp.slack;
                    if (isfinite(bnd) && (bnd < target_cut_d[0])) {
                        s_tmask[u] = 0;
                        s_max_pruned = fmax(s_max_pruned, bnd);
                    }
                }
            }
        } else {
            const float* an_p[4] = {an0, an1, an2, an3};
            for (uint32_t u = 0; u < na; ++u) {
                const uint16_t mask = s_tmask[u];
                if (!mask) continue;
                const float* lb = leaf_boxes_f + (a0 + u) * kLeafPlanes * np;
                float cs[kMaxTargets], ws[kMaxTargets], hs[kMaxTargets];
                #pragma unroll
                for (uint32_t t = 0; t < kMaxTargets; ++t) { cs[t] = 0.0f; ws[t] = 0.0f; hs[t] = 0.0f; }
                for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
                    float4 M, W;
                    eval_leaf_box_f4(load_f4(pb, i4), load_f4(pb + np, i4), load_f4(pb + 2 * np, i4),
                                     load_f4(pb + 3 * np, i4), load_f4(pb + 4 * np, i4), lb, np, i4, M, W);
                    const float4 ph = he_p ? mul4_ru(load_f4(he_p, i4), load_f4(an_p[u], i4)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (uint32_t t = 0; t < qp.n_targets; ++t) {
                        if (mask & (1u << t)) {
                            const float4 rs = load_f4(res_signed_f + t * np, i4);
                            const float4 ra = load_f4(res_abs_f + t * np, i4);
                            cs[t] = fma4_rn(rs, M, cs[t]);
                            ws[t] = fma4_ru(ra, W, ws[t]);
                            if (he_p) hs[t] = fma4_ru(ph, ra, hs[t]);
                        }
                    }
                }
                uint16_t new_mask = 0;
                double local_p = 0.0;
                for (uint32_t t = 0; t < qp.n_targets; ++t) {
                    if (!(mask & (1u << t))) continue;
                    const float bcs = block_reduce_sum_f(cs[t], smem); __syncthreads();
                    const float bws = block_reduce_sum_f_ru(ws[t], smem); __syncthreads();
                    const float bhs = he_p ? block_reduce_sum_f_ru(hs[t], smem) : 0.0f;
                    if (he_p) __syncthreads();
                    if (threadIdx.x == 0) {
                        s_he_dot[u][t] = static_cast<double>(bhs) * r_scale_up;
                        const double val = (fabs(static_cast<double>(bcs)) + static_cast<double>(bws)) * qp.r_scale
                                         + flt_pad * s_nb_dot[u][t] + s_he_dot[u][t] + c_tiny;
                        const double bnd = (val + qp.tiny) * qp.scale_q + qp.slack;
                        if (!isfinite(bnd) || !(bnd < target_cut_d[t])) new_mask |= static_cast<uint16_t>(1u << t);
                        else local_p = fmax(local_p, bnd);
                    }
                }
                if (threadIdx.x == 0) {
                    s_tmask[u] = new_mask;
                    if (!new_mask) s_max_pruned = fmax(s_max_pruned, local_p);
                }
                __syncthreads();
            }
        }
        __syncthreads();
    } else if (he_p) {
        const float* an_p[4] = {an0, an1, an2, an3};
        for (uint32_t u = 0; u < na; ++u) {
            const uint16_t mask = s_tmask[u];
            if (!mask) continue;
            if constexpr (SingleTarget) {
                float h0 = 0.0f;
                for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x)
                    h0 = fma4_ru(mul4_ru(load_f4(he_p, i4), load_f4(an_p[u], i4)), load_f4(batch_abs_f, i4), h0);
                const float bh = block_reduce_sum_f_ru(h0, smem);
                __syncthreads();
                if (threadIdx.x == 0) s_he_dot[u][0] = static_cast<double>(bh);
            } else {
                float hs[kMaxTargets];
                #pragma unroll
                for (uint32_t t = 0; t < kMaxTargets; ++t) hs[t] = 0.0f;
                for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
                    const float4 ph = mul4_ru(load_f4(he_p, i4), load_f4(an_p[u], i4));
                    for (uint32_t t = 0; t < qp.n_targets; ++t)
                        if (mask & (1u << t)) hs[t] = fma4_ru(ph, load_f4(batch_abs_f + t * np, i4), hs[t]);
                }
                for (uint32_t t = 0; t < qp.n_targets; ++t) {
                    if (!(mask & (1u << t))) continue;
                    const float bh = block_reduce_sum_f_ru(hs[t], smem);
                    __syncthreads();
                    if (threadIdx.x == 0) s_he_dot[u][t] = static_cast<double>(bh);
                }
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        if (qp.single_mode && s_max_pruned > 0.0) atomic_max_double(omitted_d, s_max_pruned);
        ContractTile tile{};
        tile.mb_idx = orig_mb;
        uint16_t cnt = 0;
        for (uint32_t u = 0; u < na; ++u) {
            if (!s_tmask[u]) continue;
            tile.a[cnt] = static_cast<uint16_t>(a0 + u);
            tile.t_mask[cnt] = s_tmask[u];
            double nb_e = 0.0, he_e = 0.0;
            if constexpr (SingleTarget) {
                const double inv_m = 1.0 / qp.mul[0];
                nb_e = s_nb_dot[u][0] * inv_m;
                he_e = s_he_dot[u][0] * inv_m;
            } else {
                for (uint32_t t = 0; t < qp.n_targets; ++t) {
                    if (s_tmask[u] & (1u << t)) {
                        const double inv_m = 1.0 / qp.mul[t];
                        nb_e = fmax(nb_e, s_nb_dot[u][t] * inv_m);
                        he_e = fmax(he_e, s_he_dot[u][t] * inv_m);
                    }
                }
            }
            tile.nb_env[cnt] = __double2float_ru(nb_e);
            tile.he_env[cnt] = __double2float_ru(he_e);
            ++cnt;
        }
        if (cnt > 0) {
            tile.cnt = cnt;
            const uint32_t pos = atomicAdd(&tile_counters[0], 1u);
            atomicAdd(&tile_counters[1], static_cast<uint32_t>(cnt));
            tiles_out[pos] = tile;
        }
    }
}

// =========================================================================
// Double-Buffered LDS.128 Batched FP32 TN GEMM (Powers T4 Screening!)
// =========================================================================
// Computes: Out_f[n, m] = sum_{k=0}^{K-1} A[m, k] * B[n, k]
// Requires K, ldA, ldB multiples of 16 and 16-byte aligned (all n_pad are multiples of 32!).
// Instantiated with (BM=16, BN=128) for M <= 20, (BM=32, BN=128) for 20 < M <= 32,
// and (BM=64, BN=64) for M > 32 (halves B traffic for wide-d / multi-target!).
// Block dim: 128 threads. Grid: (ceil(N / BN), ceil(M / BM), 1).
template<int BM, int BN, int BK>
__global__ void gemm_tn_t4_f_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ Out_f,
    uint64_t M, uint64_t N, uint64_t K,
    uint64_t ldA, uint64_t ldB
) {
    static_assert(BK == 16 && ((BM == 16 && BN == 128) || (BM == 32 && BN == 128) || (BM == 64 && BN == 64)),
                  "Unsupported tile shape");
    constexpr int NA_LOAD = (BM == 64) ? 2 : 1;
    constexpr int NB_LOAD = BN / 32;            // 4 (BN=128) or 2 (BN=64)
    constexpr int RM_ROWS = (BM == 64) ? 8 : 4;
    constexpr int RN_COLS = (BM == 32) ? 8 : 4;
    constexpr int SA_STRIDE = BM + 4;           // 20, 36, or 68 (16-byte aligned for LDS.128!)
    constexpr int SB_STRIDE = BN + 4;           // 132 or 68 (16-byte aligned for LDS.128!)

    __shared__ __align__(16) float sA[2][BK][SA_STRIDE];
    __shared__ __align__(16) float sB[2][BK][SB_STRIDE];

    const uint64_t n0 = static_cast<uint64_t>(blockIdx.x) * BN;
    const uint64_t m0 = static_cast<uint64_t>(blockIdx.y) * BM;
    const uint32_t tid = threadIdx.x;

    const uint32_t k4 = tid & 3u;
    const uint32_t row_base = tid >> 2; // 0..31

    const uint32_t tm = (BM == 16) ? (tid & 3u) : (tid & 7u);
    const uint32_t tn = (BM == 16) ? (tid >> 2) : (tid >> 3);

    float acc[RM_ROWS][RN_COLS];
    #pragma unroll
    for (int rm = 0; rm < RM_ROWS; ++rm)
        #pragma unroll
        for (int rn = 0; rn < RN_COLS; ++rn)
            acc[rm][rn] = 0.0f;

    auto load_tile_to_regs = [&](uint64_t k0, float4 pA[NA_LOAD], float4 pB[NB_LOAD]) {
        #pragma unroll
        for (int s = 0; s < NA_LOAD; ++s) {
            const uint32_t rb = row_base + s * 32;
            const uint64_t gm_ld = m0 + rb;
            pA[s] = (rb < BM && gm_ld < M) ? load_f4(A + gm_ld * ldA + k0, k4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        #pragma unroll
        for (int s = 0; s < NB_LOAD; ++s) {
            const uint64_t gn_ld = n0 + row_base + s * 32;
            pB[s] = (gn_ld < N) ? load_f4(B + gn_ld * ldB + k0, k4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };

    auto store_regs_to_smem = [&](uint32_t buf, const float4 pA[NA_LOAD], const float4 pB[NB_LOAD]) {
        #pragma unroll
        for (int s = 0; s < NA_LOAD; ++s) {
            const uint32_t rb = row_base + s * 32;
            if (rb < BM) {
                sA[buf][k4 * 4 + 0][rb] = pA[s].x;
                sA[buf][k4 * 4 + 1][rb] = pA[s].y;
                sA[buf][k4 * 4 + 2][rb] = pA[s].z;
                sA[buf][k4 * 4 + 3][rb] = pA[s].w;
            }
        }
        #pragma unroll
        for (int s = 0; s < NB_LOAD; ++s) {
            const uint32_t rb = row_base + s * 32;
            sB[buf][k4 * 4 + 0][rb] = pB[s].x;
            sB[buf][k4 * 4 + 1][rb] = pB[s].y;
            sB[buf][k4 * 4 + 2][rb] = pB[s].z;
            sB[buf][k4 * 4 + 3][rb] = pB[s].w;
        }
    };

    if (K > 0) {
        float4 pA0[NA_LOAD], pB0[NB_LOAD];
        load_tile_to_regs(0, pA0, pB0);
        store_regs_to_smem(0, pA0, pB0);
    }
    __syncthreads();

    uint32_t buf = 0;
    for (uint64_t k0 = 0; k0 < K; k0 += BK) {
        const uint64_t k_next = k0 + BK;
        float4 pA_next[NA_LOAD], pB_next[NB_LOAD];
        if (k_next < K) load_tile_to_regs(k_next, pA_next, pB_next);

        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float4 a0 = *reinterpret_cast<const float4*>(&sA[buf][kk][tm * 4]);
            const float4 b0 = *reinterpret_cast<const float4*>(&sB[buf][kk][tn * 4]);
            if constexpr (BM == 64) {
                const float4 a1 = *reinterpret_cast<const float4*>(&sA[buf][kk][(tm + 8) * 4]);
                const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                #pragma unroll
                for (int rm = 0; rm < 8; ++rm) {
                    const float a = av[rm];
                    acc[rm][0] = fmaf(a, b0.x, acc[rm][0]);
                    acc[rm][1] = fmaf(a, b0.y, acc[rm][1]);
                    acc[rm][2] = fmaf(a, b0.z, acc[rm][2]);
                    acc[rm][3] = fmaf(a, b0.w, acc[rm][3]);
                }
            } else if constexpr (BM == 32) {
                const float av[4] = {a0.x, a0.y, a0.z, a0.w};
                const float4 b1 = *reinterpret_cast<const float4*>(&sB[buf][kk][(tn + 16) * 4]);
                #pragma unroll
                for (int rm = 0; rm < 4; ++rm) {
                    const float a = av[rm];
                    acc[rm][0] = fmaf(a, b0.x, acc[rm][0]);
                    acc[rm][1] = fmaf(a, b0.y, acc[rm][1]);
                    acc[rm][2] = fmaf(a, b0.z, acc[rm][2]);
                    acc[rm][3] = fmaf(a, b0.w, acc[rm][3]);
                    acc[rm][4] = fmaf(a, b1.x, acc[rm][4]);
                    acc[rm][5] = fmaf(a, b1.y, acc[rm][5]);
                    acc[rm][6] = fmaf(a, b1.z, acc[rm][6]);
                    acc[rm][7] = fmaf(a, b1.w, acc[rm][7]);
                }
            } else {
                const float av[4] = {a0.x, a0.y, a0.z, a0.w};
                #pragma unroll
                for (int rm = 0; rm < 4; ++rm) {
                    const float a = av[rm];
                    acc[rm][0] = fmaf(a, b0.x, acc[rm][0]);
                    acc[rm][1] = fmaf(a, b0.y, acc[rm][1]);
                    acc[rm][2] = fmaf(a, b0.z, acc[rm][2]);
                    acc[rm][3] = fmaf(a, b0.w, acc[rm][3]);
                }
            }
        }

        if (k_next < K) {
            buf ^= 1u;
            store_regs_to_smem(buf, pA_next, pB_next);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int rm = 0; rm < RM_ROWS; ++rm) {
        const uint64_t gm = m0 + ((rm < 4) ? (tm * 4 + rm) : ((tm + 8) * 4 + (rm - 4)));
        if (gm >= M) continue;
        #pragma unroll
        for (int rn = 0; rn < RN_COLS; ++rn) {
            const uint64_t gn = n0 + ((rn < 4) ? (tn * 4 + rn) : ((tn + 16) * 4 + (rn - 4)));
            if (gn >= N) continue;
            Out_f[gn * M + gm] = acc[rm][rn];
        }
    }
}

// =========================================================================
// Fused Double-Buffered LDS.128 Batched FP32 TN GEMM for T5 Contraction!
// =========================================================================
// Computes H on the fly directly into shared memory using precomputed tail_inc_f:
//   H[m, b, j, i] = fmaf(I_m[j, i], tail_inc_f[b, j, i], -J_m[j, i] * inc_f[b, j, i])   (IsQ2)
//   H[m, j, i]    = I_m[j, i]                                                             (!IsQ2)
// COMPLETELY ELIMINATES H_slab DRAM materialization, build_H_slab_kernel, and m_slab splitting!
// Accumulates directly in FP64 into Out_d[T, N, d_act] with stacked-target A = C_slab[B, M, l, n_tile].
template<int BM, int BN, int BK, bool IsQ2>
__global__ void gemm_tn_t5_fused_kernel(
    const float* __restrict__ C_slab,     // [B_slab, M, K] where K = l * n_tile
    const float* __restrict__ inc_f,      // [d, l, n_pad] (IsQ2)
    const float* __restrict__ tail_inc_f, // [d, l, n_pad] (IsQ2)
    const float* __restrict__ I_f,        // [B_p, l, n_pad] or null if root & IsQ2
    const float* __restrict__ J_f,        // [B_p, l, n_pad] or null if root & IsQ2
    const PairU32* __restrict__ surv_mb,  // (IsQ2)
    const uint32_t* __restrict__ dense_mb,// [N] (shifted by m_start)
    double* __restrict__ Out_d,           // [T, N, d_act]
    uint64_t M, uint64_t N, uint64_t d_act,
    uint64_t b_start, uint64_t n_tile,
    uint64_t n_pad, uint64_t l
) {
    static_assert(BK == 16 && ((BM == 16 && BN == 128) || (BM == 32 && BN == 128) || (BM == 64 && BN == 64)),
                  "Unsupported tile shape");
    constexpr int NA_LOAD = (BM == 64) ? 2 : 1;
    constexpr int NB_LOAD = BN / 32;
    constexpr int RM_ROWS = (BM == 64) ? 8 : 4;
    constexpr int RN_COLS = (BM == 32) ? 8 : 4;
    constexpr int SA_STRIDE = BM + 4;
    constexpr int SB_STRIDE = BN + 4;

    __shared__ __align__(16) float sA[2][BK][SA_STRIDE];
    __shared__ __align__(16) float sB[2][BK][SB_STRIDE];

    const uint64_t batch = blockIdx.z;
    const uint64_t n0 = static_cast<uint64_t>(blockIdx.x) * BN;
    const uint64_t m0 = static_cast<uint64_t>(blockIdx.y) * BM;
    const uint32_t tid = threadIdx.x;

    const uint64_t K = l * n_tile;
    const uint64_t t4 = n_tile >> 2;
    const uint64_t n_pad4 = n_pad >> 2;
    const uint64_t l_n_pad = l * n_pad;
    const uint64_t gi4_batch = (b_start + batch) * t4;
    const float* A_b = C_slab + batch * M * K;

    const uint32_t k4 = tid & 3u;
    const uint32_t row_base = tid >> 2; // 0..31

    const uint32_t tm = (BM == 16) ? (tid & 3u) : (tid & 7u);
    const uint32_t tn = (BM == 16) ? (tid >> 2) : (tid >> 3);

    // Pre-fetch per-thread B row indices once before the K-loop!
    uint32_t b_m[NB_LOAD];
    uint32_t b_b[NB_LOAD];
    #pragma unroll
    for (int s = 0; s < NB_LOAD; ++s) {
        const uint64_t gn_ld = n0 + row_base + s * 32;
        if (gn_ld < N) {
            const uint32_t orig_mb = dense_mb[gn_ld];
            if constexpr (IsQ2) {
                const PairU32 mb = surv_mb[orig_mb];
                b_m[s] = mb.first;
                b_b[s] = mb.second;
            } else {
                b_m[s] = orig_mb;
                b_b[s] = 0u;
            }
        } else {
            b_m[s] = 0u;
            b_b[s] = 0u;
        }
    }

    float acc[RM_ROWS][RN_COLS];
    #pragma unroll
    for (int rm = 0; rm < RM_ROWS; ++rm)
        #pragma unroll
        for (int rn = 0; rn < RN_COLS; ++rn)
            acc[rm][rn] = 0.0f;

    auto load_tile_to_regs = [&](uint64_t j, uint64_t li4, uint64_t k0, float4 pA[NA_LOAD], float4 pB[NB_LOAD]) {
        #pragma unroll
        for (int s = 0; s < NA_LOAD; ++s) {
            const uint32_t rb = row_base + s * 32;
            const uint64_t gm_ld = m0 + rb;
            pA[s] = (rb < BM && gm_ld < M) ? load_f4(A_b + gm_ld * K + k0, k4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        const uint64_t gi4 = gi4_batch + li4 + k4;
        const bool valid_gi = (gi4 < n_pad4);
        const uint64_t off_j = j * n_pad;
        #pragma unroll
        for (int s = 0; s < NB_LOAD; ++s) {
            const uint64_t gn_ld = n0 + row_base + s * 32;
            if (gn_ld < N && valid_gi) {
                if constexpr (IsQ2) {
                    const uint64_t boff = static_cast<uint64_t>(b_b[s]) * l_n_pad + off_j;
                    const float4 st = load_f4(inc_f + boff, gi4);
                    const float4 tv = load_f4(tail_inc_f + boff, gi4);
                    if (I_f) {
                        const uint64_t moff = static_cast<uint64_t>(b_m[s]) * l_n_pad + off_j;
                        const float4 iv = load_f4(I_f + moff, gi4);
                        const float4 lv = load_f4(J_f + moff, gi4);
                        pB[s] = make_float4(
                            fmaf(iv.x, tv.x, -lv.x * st.x),
                            fmaf(iv.y, tv.y, -lv.y * st.y),
                            fmaf(iv.z, tv.z, -lv.z * st.z),
                            fmaf(iv.w, tv.w, -lv.w * st.w));
                    } else {
                        pB[s] = make_float4(
                            fmaf(1.0f, tv.x, -0.5f * st.x),
                            fmaf(1.0f, tv.y, -0.5f * st.y),
                            fmaf(1.0f, tv.z, -0.5f * st.z),
                            fmaf(1.0f, tv.w, -0.5f * st.w));
                    }
                } else {
                    const uint64_t moff = static_cast<uint64_t>(b_m[s]) * l_n_pad + off_j;
                    pB[s] = load_f4(I_f + moff, gi4);
                }
            } else {
                pB[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    };

    auto store_regs_to_smem = [&](uint32_t buf, const float4 pA[NA_LOAD], const float4 pB[NB_LOAD]) {
        #pragma unroll
        for (int s = 0; s < NA_LOAD; ++s) {
            const uint32_t rb = row_base + s * 32;
            if (rb < BM) {
                sA[buf][k4 * 4 + 0][rb] = pA[s].x;
                sA[buf][k4 * 4 + 1][rb] = pA[s].y;
                sA[buf][k4 * 4 + 2][rb] = pA[s].z;
                sA[buf][k4 * 4 + 3][rb] = pA[s].w;
            }
        }
        #pragma unroll
        for (int s = 0; s < NB_LOAD; ++s) {
            const uint32_t rb = row_base + s * 32;
            sB[buf][k4 * 4 + 0][rb] = pB[s].x;
            sB[buf][k4 * 4 + 1][rb] = pB[s].y;
            sB[buf][k4 * 4 + 2][rb] = pB[s].z;
            sB[buf][k4 * 4 + 3][rb] = pB[s].w;
        }
    };

    const uint64_t total_steps = l * (t4 >> 2);
    if (total_steps > 0) {
        float4 pA0[NA_LOAD], pB0[NB_LOAD];
        load_tile_to_regs(0, 0, 0, pA0, pB0);
        store_regs_to_smem(0, pA0, pB0);
    }
    __syncthreads();

    uint32_t buf = 0;
    uint64_t next_j = 0, next_li4 = 4, next_k0 = 16;
    if (next_li4 == t4) { next_li4 = 0; ++next_j; }

    for (uint64_t step = 0; step < total_steps; ++step) {
        float4 pA_next[NA_LOAD], pB_next[NB_LOAD];
        if (step + 1 < total_steps)
            load_tile_to_regs(next_j, next_li4, next_k0, pA_next, pB_next);

        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float4 a0 = *reinterpret_cast<const float4*>(&sA[buf][kk][tm * 4]);
            const float4 b0 = *reinterpret_cast<const float4*>(&sB[buf][kk][tn * 4]);
            if constexpr (BM == 64) {
                const float4 a1 = *reinterpret_cast<const float4*>(&sA[buf][kk][(tm + 8) * 4]);
                const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                #pragma unroll
                for (int rm = 0; rm < 8; ++rm) {
                    const float a = av[rm];
                    acc[rm][0] = fmaf(a, b0.x, acc[rm][0]);
                    acc[rm][1] = fmaf(a, b0.y, acc[rm][1]);
                    acc[rm][2] = fmaf(a, b0.z, acc[rm][2]);
                    acc[rm][3] = fmaf(a, b0.w, acc[rm][3]);
                }
            } else if constexpr (BM == 32) {
                const float av[4] = {a0.x, a0.y, a0.z, a0.w};
                const float4 b1 = *reinterpret_cast<const float4*>(&sB[buf][kk][(tn + 16) * 4]);
                #pragma unroll
                for (int rm = 0; rm < 4; ++rm) {
                    const float a = av[rm];
                    acc[rm][0] = fmaf(a, b0.x, acc[rm][0]);
                    acc[rm][1] = fmaf(a, b0.y, acc[rm][1]);
                    acc[rm][2] = fmaf(a, b0.z, acc[rm][2]);
                    acc[rm][3] = fmaf(a, b0.w, acc[rm][3]);
                    acc[rm][4] = fmaf(a, b1.x, acc[rm][4]);
                    acc[rm][5] = fmaf(a, b1.y, acc[rm][5]);
                    acc[rm][6] = fmaf(a, b1.z, acc[rm][6]);
                    acc[rm][7] = fmaf(a, b1.w, acc[rm][7]);
                }
            } else {
                const float av[4] = {a0.x, a0.y, a0.z, a0.w};
                #pragma unroll
                for (int rm = 0; rm < 4; ++rm) {
                    const float a = av[rm];
                    acc[rm][0] = fmaf(a, b0.x, acc[rm][0]);
                    acc[rm][1] = fmaf(a, b0.y, acc[rm][1]);
                    acc[rm][2] = fmaf(a, b0.z, acc[rm][2]);
                    acc[rm][3] = fmaf(a, b0.w, acc[rm][3]);
                }
            }
        }

        if (step + 1 < total_steps) {
            buf ^= 1u;
            store_regs_to_smem(buf, pA_next, pB_next);
            __syncthreads();
            next_k0 += 16;
            next_li4 += 4;
            if (next_li4 == t4) { next_li4 = 0; ++next_j; }
        }
    }

    #pragma unroll
    for (int rm = 0; rm < RM_ROWS; ++rm) {
        const uint64_t gm = m0 + ((rm < 4) ? (tm * 4 + rm) : ((tm + 8) * 4 + (rm - 4)));
        if (gm >= M) continue;
        const uint64_t t = gm / d_act;
        const uint64_t a_d = gm % d_act;
        #pragma unroll
        for (int rn = 0; rn < RN_COLS; ++rn) {
            const uint64_t gn = n0 + ((rn < 4) ? (tn * 4 + rn) : ((tn + 16) * 4 + (rn - 4)));
            if (gn >= N) continue;
            const uint64_t out_idx = (t * N + gn) * d_act + a_d;
            if (gridDim.z > 1) atomicAdd(&Out_d[out_idx], static_cast<double>(acc[rm][rn]));
            else Out_d[out_idx] += static_cast<double>(acc[rm][rn]);
        }
    }
}

// =========================================================================
// GEMM-Accelerated T4 First-Letter Screening Kernels (for N <= 4096!)
// =========================================================================

// Precomputes per-query weighted leaf matrices once per search pass!
// Grid: (ceil(n_pad / 4 / 256), d), Block: 256.
__global__ void prepare_t4_gemm_weights_kernel(
    const float* __restrict__ term_norms_f,  // [d, n_pad]
    const float* __restrict__ leaf_boxes_f,  // optional [d, 5, n_pad]
    const float* __restrict__ batch_abs_f,   // [T, n_pad]
    const float* __restrict__ res_signed_f,  // [T, n_pad]
    const float* __restrict__ res_abs_f,     // [T, n_pad]
    float* __restrict__ w_norm_f,            // [T*d, n_pad]
    float* __restrict__ w_he_f,              // [T*d, n_pad]
    float* __restrict__ w_bm_f,              // optional [T*d, 4*n_pad]
    float* __restrict__ w_rem_f,             // optional [T*d, n_pad]
    uint64_t d, uint32_t n_targets, uint64_t n_pad
) {
    const uint64_t n4 = n_pad >> 2;
    const uint64_t i4 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t a = blockIdx.y;
    if (i4 >= n4 || a >= d) return;

    const float4 tn = load_f4(term_norms_f + a * n_pad, i4);
    float4 lb0, lb1, lb2, lb3, lbr;
    if (w_bm_f && leaf_boxes_f) {
        const float* lb = leaf_boxes_f + a * kLeafPlanes * n_pad;
        lb0 = load_f4(lb, i4);
        lb1 = load_f4(lb + n_pad, i4);
        lb2 = load_f4(lb + 2 * n_pad, i4);
        lb3 = load_f4(lb + 3 * n_pad, i4);
        lbr = load_f4(lb + 4 * n_pad, i4);
    }

    for (uint32_t t = 0; t < n_targets; ++t) {
        const uint64_t m_idx = static_cast<uint64_t>(t) * d + a;
        const float4 ba = load_f4(batch_abs_f + t * n_pad, i4);
        const float4 ra = load_f4(res_abs_f + t * n_pad, i4);
        store_f4(w_norm_f + m_idx * n_pad, i4, mul4_ru(ba, tn));
        store_f4(w_he_f + m_idx * n_pad, i4, mul4_ru(ra, tn));
        if (w_bm_f && leaf_boxes_f) {
            const float4 rs = load_f4(res_signed_f + t * n_pad, i4);
            float* dst_bm = w_bm_f + m_idx * 4 * n_pad;
            store_f4(dst_bm, i4, make_float4(rs.x * lb0.x, rs.y * lb0.y, rs.z * lb0.z, rs.w * lb0.w));
            store_f4(dst_bm + n_pad, i4, make_float4(rs.x * lb1.x, rs.y * lb1.y, rs.z * lb1.z, rs.w * lb1.w));
            store_f4(dst_bm + 2 * n_pad, i4, make_float4(rs.x * lb2.x, rs.y * lb2.y, rs.z * lb2.z, rs.w * lb2.w));
            store_f4(dst_bm + 3 * n_pad, i4, make_float4(rs.x * lb3.x, rs.y * lb3.y, rs.z * lb3.z, rs.w * lb3.w));
            store_f4(w_rem_f + m_idx * n_pad, i4, mul4_ru(ra, lbr));
        }
    }
}

// Compacts surviving rows norm_b / h_err / proj_b into contiguous [m_alive, ...] for GEMM-T4!
// Grid: (ceil(n_pad / 4 / 256), m_alive), Block: 256.
__global__ void compact_mb_rows_kernel(
    const uint32_t* __restrict__ alive_mb,
    const float* __restrict__ norm_in,
    const float* __restrict__ he_in,
    const float* __restrict__ proj_in,
    float* __restrict__ norm_out,
    float* __restrict__ he_out,
    float* __restrict__ proj_out,
    uint64_t m_alive, uint64_t n_pad
) {
    const uint64_t n4 = n_pad >> 2;
    const uint64_t i4 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t s = blockIdx.y;
    if (i4 >= n4 || s >= m_alive) return;
    const uint64_t src = alive_mb[s];
    store_f4(norm_out + s * n_pad, i4, load_f4(norm_in + src * n_pad, i4));
    if (he_in && he_out)
        store_f4(he_out + s * n_pad, i4, load_f4(he_in + src * n_pad, i4));
    if (proj_in && proj_out) {
        #pragma unroll
        for (uint32_t p = 0; p < kLeafPlanes; ++p)
            store_f4(proj_out + (s * kLeafPlanes + p) * n_pad, i4, load_f4(proj_in + (src * kLeafPlanes + p) * n_pad, i4));
    }
}

// Evaluates Pass 1 + Pass 2 bounds from GEMM-T4 outputs [m_alive, T*d] and emits ContractTiles!
// 1 thread per (slot, a_block_of_4).
__global__ void emit_gemm_t4_tiles_kernel(
    const uint32_t* __restrict__ slot_to_orig,
    const float* __restrict__ Bdot,
    const float* __restrict__ Bcs,
    const float* __restrict__ Bws,
    const float* __restrict__ Bhs,
    const double* __restrict__ target_cut_d,
    uint64_t m_alive,
    double nn_pad_t4, double nn_tiny_t4, double flt_pad_gemm_t4, double c_tiny,
    GpuQueryParams qp,
    ContractTile* __restrict__ tiles_out,
    uint32_t* __restrict__ tile_counters, // [0]=n_tiles, [1]=n_pairs
    double* __restrict__ omitted_d
) {
    const uint64_t n_a_blocks = (qp.d + 3) >> 2;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= m_alive * n_a_blocks) return;

    const uint64_t slot = tid / n_a_blocks;
    const uint64_t a0 = (tid % n_a_blocks) << 2;
    const uint32_t na = static_cast<uint32_t>((a0 + 4 <= qp.d) ? 4 : (qp.d - a0));
    const uint32_t orig_mb = slot_to_orig ? slot_to_orig[slot] : static_cast<uint32_t>(slot);
    const uint64_t M_t4 = static_cast<uint64_t>(qp.n_targets) * qp.d;
    const uint64_t row_off = slot * M_t4;
    const bool do_proj = (Bcs != nullptr && Bws != nullptr && qp.r_scale > 0.0);
    const double r_scale_up = qp.r_scale * (1.0 + 4.0 * DBL_EPSILON);

    ContractTile tile{};
    tile.mb_idx = orig_mb;
    uint16_t cnt = 0;
    double max_pruned = 0.0;

    for (uint32_t u = 0; u < na; ++u) {
        const uint64_t a = a0 + u;
        uint16_t mask = 0;
        double nb_e = 0.0, he_e = 0.0;
        double local_p = 0.0;

        for (uint32_t t = 0; t < qp.n_targets; ++t) {
            const uint64_t idx = row_off + static_cast<uint64_t>(t) * qp.d + a;
            const double bdot = static_cast<double>(Bdot[idx]) * nn_pad_t4 + nn_tiny_t4;
            const double bnd1 = (bdot + qp.tiny) * qp.scale_q + qp.slack;
            if (isfinite(bnd1) && (bnd1 < target_cut_d[t])) {
                local_p = fmax(local_p, bnd1);
                continue;
            }
            const double bhs = Bhs ? ((static_cast<double>(Bhs[idx]) * nn_pad_t4 + nn_tiny_t4) * r_scale_up) : 0.0;
            if (do_proj) {
                const double bcs = static_cast<double>(Bcs[idx]);
                const double bws = static_cast<double>(Bws[idx]) * nn_pad_t4 + nn_tiny_t4;
                const double val = (fabs(bcs) + bws) * qp.r_scale + flt_pad_gemm_t4 * bdot + bhs + c_tiny;
                const double bnd2 = (val + qp.tiny) * qp.scale_q + qp.slack;
                if (isfinite(bnd2) && (bnd2 < target_cut_d[t])) {
                    local_p = fmax(local_p, bnd2);
                    continue;
                }
            }
            mask |= static_cast<uint16_t>(1u << t);
            const double inv_m = 1.0 / qp.mul[t];
            nb_e = fmax(nb_e, bdot * inv_m);
            he_e = fmax(he_e, bhs * inv_m);
        }

        if (mask) {
            tile.a[cnt] = static_cast<uint16_t>(a);
            tile.t_mask[cnt] = mask;
            tile.nb_env[cnt] = __double2float_ru(nb_e);
            tile.he_env[cnt] = __double2float_ru(he_e);
            ++cnt;
        } else {
            max_pruned = fmax(max_pruned, local_p);
        }
    }

    if (qp.single_mode && max_pruned > 0.0) atomic_max_double(omitted_d, max_pruned);
    if (cnt > 0) {
        tile.cnt = cnt;
        const uint32_t pos = atomicAdd(&tile_counters[0], 1u);
        atomicAdd(&tile_counters[1], static_cast<uint32_t>(cnt));
        tiles_out[pos] = tile;
    }
}

// =========================================================================
// T5 Dense GEMM Contraction Helpers (Stacked-Target, Direct FP64 Accum!)
// =========================================================================

__global__ void compact_contract_tiles_kernel(
    const ContractTile* __restrict__ tiles,
    uint64_t n_tiles,
    uint32_t* __restrict__ mb_seen,
    uint32_t* __restrict__ a_seen,
    uint32_t* __restrict__ mb_to_dense,
    uint32_t* __restrict__ a_to_dense,
    uint32_t* __restrict__ dense_mb,
    uint32_t* __restrict__ dense_a,
    uint32_t* __restrict__ counts  // [0]=m_contract, [1]=d_act
) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= n_tiles) return;
    const ContractTile tile = tiles[tid];
    const uint32_t mb = tile.mb_idx;
    if (atomicCAS(&mb_seen[mb], 0u, 1u) == 0u) {
        const uint32_t id = atomicAdd(&counts[0], 1u);
        dense_mb[id] = mb;
        mb_to_dense[mb] = id;
    }
    for (uint32_t u = 0; u < tile.cnt; ++u) {
        const uint32_t a = tile.a[u];
        if (atomicCAS(&a_seen[a], 0u, 1u) == 0u) {
            const uint32_t aid = atomicAdd(&counts[1], 1u);
            dense_a[aid] = a;
            a_to_dense[a] = aid;
        }
    }
}

// Builds stacked-target C_slab[B_slab, T * d_act, l, n_tile] with vectorized float4 loads & stores (128 thr/block)!
__global__ void build_C_slab_kernel(
    const float* __restrict__ inc_f,
    const float* __restrict__ res_signed_f,
    const uint32_t* __restrict__ dense_a,
    float* __restrict__ C_slab,
    uint64_t d_act, uint32_t n_targets,
    uint64_t b_start, uint64_t B_slab,
    uint64_t n_tile, uint64_t n, uint64_t n_pad, uint64_t l
) {
    const uint64_t t4 = n_tile >> 2;
    const uint64_t M_tot = static_cast<uint64_t>(n_targets) * d_act;
    const uint64_t id = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= B_slab * M_tot * t4) return;

    const uint64_t li4 = id % t4;
    const uint64_t bm = id / t4;
    const uint64_t b_loc = bm / M_tot;
    const uint64_t m_idx = bm % M_tot;
    const uint64_t t = m_idx / d_act;
    const uint64_t a_d = m_idx % d_act;
    const uint64_t gi4 = (b_start + b_loc) * t4 + li4;
    const uint64_t gi0 = gi4 << 2;
    const uint64_t K = l * n_tile;
    float* dst = C_slab + (b_loc * M_tot + m_idx) * K;
    if (gi0 >= n) {
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint64_t j = 0; j < l; ++j) store_f4(dst + j * n_tile, li4, z);
        return;
    }
    const float4 rs = load_f4(res_signed_f + t * n_pad, gi4);
    const float* inc_a = inc_f + static_cast<uint64_t>(dense_a[a_d]) * l * n_pad;
    for (uint64_t j = 0; j < l; ++j) {
        const float4 c = load_f4(inc_a + j * n_pad, gi4);
        store_f4(dst + j * n_tile, li4, make_float4(c.x * rs.x, c.y * rs.y, c.z * rs.z, c.w * rs.w));
    }
}

template<bool IsQ2>
__global__ void check_gemm_tiles_kernel(
    const ContractTile* __restrict__ tiles,
    uint64_t n_tiles,
    const PairU32* __restrict__ surv_mb,
    const uint32_t* __restrict__ mb_to_dense,
    const uint32_t* __restrict__ a_to_dense,
    const double* __restrict__ acc_d,
    const double* __restrict__ target_raw_cut_d,
    uint64_t m_start, uint64_t m_slab, uint64_t d_act,
    double pad_gemm,
    GpuQueryParams qp,
    HitTriple* __restrict__ hits_out,
    uint32_t* __restrict__ hit_count,
    double* __restrict__ omitted_d
) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= n_tiles) return;
    const ContractTile tile = tiles[tid];
    const uint32_t r = mb_to_dense[tile.mb_idx];
    if (r < m_start || r >= m_start + m_slab) return;
    const uint64_t r_loc = r - m_start;
    const uint64_t t_stride = m_slab * d_act;

    double max_om = 0.0;
    for (uint32_t u = 0; u < tile.cnt; ++u) {
        const uint64_t a_d = a_to_dense[tile.a[u]];
        const double err_base = pad_gemm * static_cast<double>(tile.nb_env[u]) + static_cast<double>(tile.he_env[u]);
        bool is_hit = false;
        for (uint32_t t = 0; t < qp.n_targets; ++t) {
            if (!(tile.t_mask[u] & (1u << t))) continue;
            const double sum = acc_d[static_cast<uint64_t>(t) * t_stride + r_loc * d_act + a_d] * (qp.r_scale / qp.mul[t]);
            const double err_pad = err_base + qp.tiny_f[t];
            const double upper = nextafter_up_d((fabs(sum) + err_pad) * qp.score_scale);
            if (!isfinite(upper) || (qp.single_mode ? !(upper < target_raw_cut_d[t]) : (upper >= target_raw_cut_d[t]))) {
                is_hit = true;
            } else if (qp.single_mode) {
                max_om = fmax(max_om, upper);
            }
        }
        if (is_hit) {
            const uint32_t pos = atomicAdd(hit_count, 1u);
            if constexpr (IsQ2) {
                const PairU32 mb = surv_mb[tile.mb_idx];
                hits_out[pos] = {mb.first, mb.second, static_cast<uint32_t>(tile.a[u])};
            } else {
                hits_out[pos] = {tile.mb_idx, static_cast<uint32_t>(tile.a[u]), 0u};
            }
        }
    }
    if (qp.single_mode && max_om > 0.0) atomic_max_double(omitted_d, max_om);
}

// =========================================================================
// T5 Sparse On-the-Fly Contraction Kernel (ZERO H_f DRAM!)
// =========================================================================

template<bool SingleTarget, bool IsQ2>
__global__ void contract_tiles_onthefly_kernel(
    const ContractTile* __restrict__ tiles,
    uint64_t n_tiles,
    const PairU32* __restrict__ surv_mb,
    const float* __restrict__ I_f,
    const float* __restrict__ J_f,
    const float* __restrict__ inc_f,
    const double* __restrict__ res_d,
    const double* __restrict__ target_raw_cut_d,
    GpuQueryParams qp,
    double* __restrict__ tile_dots_d,
    HitTriple* __restrict__ hits_out,
    uint32_t* __restrict__ hit_count,
    double* __restrict__ omitted_d
) {
    const uint64_t tid = blockIdx.x;
    if (tid >= n_tiles) return;
    const ContractTile tile = tiles[tid];
    const uint32_t cnt = tile.cnt;
    const uint64_t l = qp.l;
    const uint64_t n_pad = qp.n_pad;

    const float* inc_b = nullptr;
    const float* I_m = nullptr;
    const float* J_m = nullptr;
    PairU32 mb_val{tile.mb_idx, 0u};
    if constexpr (IsQ2) {
        mb_val = surv_mb[tile.mb_idx];
        inc_b = inc_f + static_cast<uint64_t>(mb_val.second) * l * n_pad;
        if (I_f) {
            I_m = I_f + static_cast<uint64_t>(mb_val.first) * l * n_pad;
            J_m = J_f + static_cast<uint64_t>(mb_val.first) * l * n_pad;
        }
    } else {
        I_m = I_f + static_cast<uint64_t>(tile.mb_idx) * l * n_pad;
    }

    const float* c0 = inc_f + static_cast<uint64_t>(tile.a[0]) * l * n_pad;
    const float* c1 = (cnt > 1) ? (inc_f + static_cast<uint64_t>(tile.a[1]) * l * n_pad) : c0;
    const float* c2 = (cnt > 2) ? (inc_f + static_cast<uint64_t>(tile.a[2]) * l * n_pad) : c0;
    const float* c3 = (cnt > 3) ? (inc_f + static_cast<uint64_t>(tile.a[3]) * l * n_pad) : c0;

    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.y;
    const uint64_t i_start = static_cast<uint64_t>(blockIdx.y) * blockDim.x + threadIdx.x;

    auto compute_v = [&](uint64_t i, float& v0, float& v1, float& v2, float& v3) {
        v0 = v1 = v2 = v3 = 0.0f;
        if constexpr (IsQ2) {
            float tv = 0.0f;
            for (uint64_t j = l; j-- > 0;) {
                const uint64_t off = j * n_pad + i;
                const float st = inc_b[off];
                tv += st;
                const float h = I_m ? fmaf(I_m[off], tv, -J_m[off] * st) : fmaf(1.0f, tv, -0.5f * st);
                v0 = fmaf(h, c0[off], v0);
                if (cnt > 1) v1 = fmaf(h, c1[off], v1);
                if (cnt > 2) v2 = fmaf(h, c2[off], v2);
                if (cnt > 3) v3 = fmaf(h, c3[off], v3);
            }
        } else {
            for (uint64_t j = 0; j < l; ++j) {
                const uint64_t off = j * n_pad + i;
                const float h = I_m[off];
                v0 = fmaf(h, c0[off], v0);
                if (cnt > 1) v1 = fmaf(h, c1[off], v1);
                if (cnt > 2) v2 = fmaf(h, c2[off], v2);
                if (cnt > 3) v3 = fmaf(h, c3[off], v3);
            }
        }
    };

    if constexpr (SingleTarget) {
        double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
        for (uint64_t i = i_start; i < qp.n; i += stride) {
            float v0, v1, v2, v3;
            compute_v(i, v0, v1, v2, v3);
            const double r0 = res_d[i];
            acc0 += static_cast<double>(v0) * r0;
            if (cnt > 1) acc1 += static_cast<double>(v1) * r0;
            if (cnt > 2) acc2 += static_cast<double>(v2) * r0;
            if (cnt > 3) acc3 += static_cast<double>(v3) * r0;
        }
        __shared__ double smem[8];
        double dots[4];
        dots[0] = block_reduce_sum_d(acc0, smem); __syncthreads();
        if (cnt > 1) { dots[1] = block_reduce_sum_d(acc1, smem); __syncthreads(); }
        if (cnt > 2) { dots[2] = block_reduce_sum_d(acc2, smem); __syncthreads(); }
        if (cnt > 3) { dots[3] = block_reduce_sum_d(acc3, smem); __syncthreads(); }

        if (threadIdx.x == 0) {
            if (gridDim.y > 1) {
                for (uint32_t u = 0; u < cnt; ++u)
                    atomicAdd(&tile_dots_d[tid * 4 + u], dots[u]);
            } else {
                const double cut0 = target_raw_cut_d[0];
                double max_om = 0.0;
                for (uint32_t u = 0; u < cnt; ++u) {
                    const double err_pad = qp.pad_f * static_cast<double>(tile.nb_env[u]) + static_cast<double>(tile.he_env[u]) + qp.tiny_f[0];
                    const double upper = nextafter_up_d((fabs(dots[u]) + err_pad) * qp.score_scale);
                    if (!isfinite(upper) || !(upper < cut0)) {
                        const uint32_t pos = atomicAdd(hit_count, 1u);
                        if constexpr (IsQ2) hits_out[pos] = {mb_val.first, mb_val.second, static_cast<uint32_t>(tile.a[u])};
                        else hits_out[pos] = {tile.mb_idx, static_cast<uint32_t>(tile.a[u]), 0u};
                    } else {
                        max_om = fmax(max_om, upper);
                    }
                }
                if (max_om > 0.0) atomic_max_double(omitted_d, max_om);
            }
        }
    } else {
        const uint32_t warp = threadIdx.x >> 5;
        const uint32_t lane = threadIdx.x & 31u;
        const uint16_t t_union = tile.t_mask[0]
            | (cnt > 1 ? tile.t_mask[1] : 0)
            | (cnt > 2 ? tile.t_mask[2] : 0)
            | (cnt > 3 ? tile.t_mask[3] : 0);

        __shared__ double smem_warp[8][kMaxTargets * 4];
        for (uint32_t idx_s = threadIdx.x; idx_s < 8 * qp.n_targets * 4; idx_s += blockDim.x)
            smem_warp[idx_s / (qp.n_targets * 4)][idx_s % (qp.n_targets * 4)] = 0.0;
        __syncthreads();

        for (uint64_t i0 = static_cast<uint64_t>(blockIdx.y) * blockDim.x; i0 < qp.n; i0 += stride) {
            const uint64_t i = i0 + threadIdx.x;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (i < qp.n) compute_v(i, v0, v1, v2, v3);
            for (uint32_t t = 0; t < qp.n_targets; ++t) {
                if (!(t_union & (1u << t))) continue;
                const double rt = (i < qp.n) ? res_d[t * n_pad + i] : 0.0;
                const double w0 = warp_reduce_sum_d(static_cast<double>(v0) * rt);
                if (lane == 0) smem_warp[warp][t * 4 + 0] += w0;
                if (cnt > 1) { const double w1 = warp_reduce_sum_d(static_cast<double>(v1) * rt); if (lane == 0) smem_warp[warp][t * 4 + 1] += w1; }
                if (cnt > 2) { const double w2 = warp_reduce_sum_d(static_cast<double>(v2) * rt); if (lane == 0) smem_warp[warp][t * 4 + 2] += w2; }
                if (cnt > 3) { const double w3 = warp_reduce_sum_d(static_cast<double>(v3) * rt); if (lane == 0) smem_warp[warp][t * 4 + 3] += w3; }
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            const uint32_t n_warps = blockDim.x >> 5;
            for (uint32_t u = 0; u < cnt; ++u) {
                const double err_base = qp.pad_f * static_cast<double>(tile.nb_env[u]) + static_cast<double>(tile.he_env[u]);
                bool is_hit = false;
                for (uint32_t t = 0; t < qp.n_targets; ++t) {
                    if (!(tile.t_mask[u] & (1u << t))) continue;
                    double sum = 0.0;
                    for (uint32_t w = 0; w < n_warps; ++w) sum += smem_warp[w][t * 4 + u];
                    if (gridDim.y > 1) {
                        atomicAdd(&tile_dots_d[(tid * 4 + u) * qp.n_targets + t], sum);
                    } else {
                        const double upper = (fabs(sum) + err_base + qp.tiny_f[t]) * qp.score_scale;
                        if (!isfinite(upper) || upper >= target_raw_cut_d[t]) is_hit = true;
                    }
                }
                if (gridDim.y == 1 && is_hit) {
                    const uint32_t pos = atomicAdd(hit_count, 1u);
                    if constexpr (IsQ2) hits_out[pos] = {mb_val.first, mb_val.second, static_cast<uint32_t>(tile.a[u])};
                    else hits_out[pos] = {tile.mb_idx, static_cast<uint32_t>(tile.a[u]), 0u};
                }
            }
        }
    }
}

template<bool IsQ2>
__global__ void check_tile_dots_kernel(
    const ContractTile* __restrict__ tiles,
    uint64_t n_tiles,
    const PairU32* __restrict__ surv_mb,
    const double* __restrict__ tile_dots_d,
    const double* __restrict__ target_raw_cut_d,
    GpuQueryParams qp,
    HitTriple* __restrict__ hits_out,
    uint32_t* __restrict__ hit_count,
    double* __restrict__ omitted_d
) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= n_tiles) return;
    const ContractTile tile = tiles[tid];
    double max_om = 0.0;
    for (uint32_t u = 0; u < tile.cnt; ++u) {
        const double err_base = qp.pad_f * static_cast<double>(tile.nb_env[u]) + static_cast<double>(tile.he_env[u]);
        bool is_hit = false;
        for (uint32_t t = 0; t < qp.n_targets; ++t) {
            if (!(tile.t_mask[u] & (1u << t))) continue;
            const double sum = tile_dots_d[(tid * 4 + u) * qp.n_targets + t];
            const double upper = nextafter_up_d((fabs(sum) + err_base + qp.tiny_f[t]) * qp.score_scale);
            if (!isfinite(upper) || (qp.single_mode ? !(upper < target_raw_cut_d[t]) : (upper >= target_raw_cut_d[t]))) {
                is_hit = true;
            } else if (qp.single_mode) {
                max_om = fmax(max_om, upper);
            }
        }
        if (is_hit) {
            const uint32_t pos = atomicAdd(hit_count, 1u);
            if constexpr (IsQ2) {
                const PairU32 mb = surv_mb[tile.mb_idx];
                hits_out[pos] = {mb.first, mb.second, static_cast<uint32_t>(tile.a[u])};
            } else {
                hits_out[pos] = {tile.mb_idx, static_cast<uint32_t>(tile.a[u]), 0u};
            }
        }
    }
    if (qp.single_mode && max_om > 0.0) atomic_max_double(omitted_d, max_om);
}

// =========================================================================
// Exact FP64 Word Evaluation, Scoring, Probing & Prediction Kernels
// =========================================================================

__global__ void eval_words_horner_d_kernel(
    const double* __restrict__ inc_d,
    const uint64_t* __restrict__ letters,
    const uint64_t* __restrict__ offsets,
    const double* __restrict__ inv_weights,
    const double* __restrict__ weights,
    double* __restrict__ out_cols_d,
    uint64_t n_words, uint64_t n, uint64_t n_pad, uint64_t l,
    bool scale_by_factorial
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t h = cuda_batch_index();
    if (i >= n_pad || h >= n_words) return;
    if (i >= n || l == 0) { out_cols_d[h * n_pad + i] = 0.0; return; }

    const uint64_t off0 = offsets[h];
    const uint64_t deg = offsets[h + 1] - off0;
    uint64_t w[16];
    for (uint64_t a = 0; a < deg; ++a) w[a] = letters[off0 + a];

    double sig[17];
    sig[0] = 1.0;
    for (uint64_t e = 1; e <= deg; ++e) sig[e] = 0.0;

    for (uint64_t j = 0; j < l; ++j) {
        double steps[16];
        for (uint64_t a = 0; a < deg; ++a) steps[a] = inc_d[(w[a] * l + j) * n_pad + i];
        for (uint64_t end = deg; end > 0; --end) {
            double prod = 1.0;
            double val = sig[end];
            for (uint64_t cut = end; cut-- > 0;) {
                prod *= steps[cut];
                val += (prod * inv_weights[end - cut]) * sig[cut];
            }
            sig[end] = val;
        }
    }
    out_cols_d[h * n_pad + i] = sig[deg] * (scale_by_factorial ? weights[deg] : 1.0);
}

__global__ void eval_words_general_d_kernel(
    const double* __restrict__ inc_d,
    const uint64_t* __restrict__ letters,
    const uint64_t* __restrict__ offsets,
    const double* __restrict__ inv_weights,
    const double* __restrict__ weights,
    double* __restrict__ scratch_d,
    double* __restrict__ out_cols_d,
    uint64_t n_words, uint64_t max_deg, uint64_t n, uint64_t n_pad, uint64_t l,
    bool scale_by_factorial
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t h = cuda_batch_index();
    if (i >= n_pad || h >= n_words) return;
    if (i >= n || l == 0) { out_cols_d[h * n_pad + i] = 0.0; return; }

    const uint64_t off0 = offsets[h];
    const uint64_t deg = offsets[h + 1] - off0;
    const uint64_t stride = max_deg + 1;
    double* sig_base = scratch_d + (h * stride) * n_pad + i;
    sig_base[0] = 1.0;
    for (uint64_t e = 1; e <= deg; ++e) sig_base[e * n_pad] = 0.0;

    for (uint64_t j = 0; j < l; ++j) {
        for (uint64_t end = deg; end > 0; --end) {
            double prod = 1.0;
            double val = sig_base[end * n_pad];
            for (uint64_t cut = end; cut-- > 0;) {
                const uint64_t ch = letters[off0 + cut];
                prod *= inc_d[(ch * l + j) * n_pad + i];
                val += (prod * inv_weights[end - cut]) * sig_base[cut * n_pad];
            }
            sig_base[end * n_pad] = val;
        }
    }
    out_cols_d[h * n_pad + i] = sig_base[deg * n_pad] * (scale_by_factorial ? weights[deg] : 1.0);
}

__global__ void score_columns_exact_d_kernel(
    const double* __restrict__ cols_d,
    const double* __restrict__ res_d,
    double* __restrict__ dots_out,
    uint64_t n_cols, uint32_t n_targets, uint64_t n, uint64_t n_pad
) {
    const uint64_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (h >= n_cols || t >= n_targets) return;

    const double* col = cols_d + h * n_pad;
    const double* res = res_d + static_cast<uint64_t>(t) * n_pad;

    double sum = 0.0, err = 0.0;
    for (uint64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const double prod = col[i] * res[i];
        const double next = sum + prod;
        err += (fabs(sum) >= fabs(prod)) ? ((sum - next) + prod) : ((prod - next) + sum);
        sum = next;
    }
    __shared__ double smem[8];
    const double total = block_reduce_sum_d(sum + err, smem);
    if (threadIdx.x == 0) dots_out[h * n_targets + t] = total;
}

__global__ void score_and_filter_cols_d_kernel(
    const double* __restrict__ cols_d,
    const double* __restrict__ res_d,
    const double* __restrict__ target_raw_cut_d,
    double score_scale,
    uint64_t n_cols, uint32_t n_targets, uint64_t n, uint64_t n_pad,
    bool single_mode,
    uint32_t* __restrict__ hit_indices,
    uint32_t* __restrict__ hit_count,
    double* __restrict__ omitted_d
) {
    const uint64_t c = blockIdx.x;
    if (c >= n_cols) return;
    const double* col = cols_d + c * n_pad;

    double sums[kMaxTargets], errs[kMaxTargets];
    for (uint32_t t = 0; t < n_targets; ++t) { sums[t] = 0.0; errs[t] = 0.0; }

    for (uint64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const double cv = col[i];
        for (uint32_t t = 0; t < n_targets; ++t) {
            const double prod = cv * res_d[static_cast<uint64_t>(t) * n_pad + i];
            const double next = sums[t] + prod;
            errs[t] += (fabs(sums[t]) >= fabs(prod)) ? ((sums[t] - next) + prod) : ((prod - next) + sums[t]);
            sums[t] = next;
        }
    }

    __shared__ double smem[8];
    bool is_hit = false;
    double max_om = 0.0;
    for (uint32_t t = 0; t < n_targets; ++t) {
        const double bdot = block_reduce_sum_d(sums[t] + errs[t], smem);
        __syncthreads();
        if (threadIdx.x == 0) {
            const double score = fabs(bdot) * score_scale;
            if (!isfinite(score) || score >= target_raw_cut_d[t]) is_hit = true;
            else if (single_mode) max_om = fmax(max_om, nextafter_up_d(score));
        }
    }
    if (threadIdx.x == 0) {
        if (is_hit) {
            const uint32_t pos = atomicAdd(hit_count, 1u);
            hit_indices[pos] = static_cast<uint32_t>(c);
        } else if (single_mode && max_om > 0.0) {
            atomic_max_double(omitted_d, max_om);
        }
    }
}

__global__ void probe_endpoint_powers_kernel(
    const double* __restrict__ endpoints,
    const double* __restrict__ res_d,
    double* __restrict__ out_scores,
    uint64_t probe_d, uint64_t m, double inv_m_fact, double scale_1, double scale_m,
    uint64_t n_t, uint64_t n, uint64_t n_pad, bool exact_deg
) {
    const uint64_t a = blockIdx.x;
    const uint64_t t = blockIdx.y;
    if (a >= probe_d || t >= n_t) return;
    const double* ep = endpoints + a * n_pad;
    const double* res = res_d + t * n_pad;

    double s1 = 0.0, sm = 0.0;
    for (uint64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const double e = ep[i], r = res[i];
        if (!exact_deg || m == 1) s1 += e * r;
        if (m > 1) {
            double p = 1.0, base = e;
            uint64_t k = m;
            while (k) {
                if (k & 1ull) p *= base;
                k >>= 1;
                if (k) base *= base;
            }
            sm += (p * inv_m_fact) * r;
        }
    }
    __shared__ double smem[8];
    const double b1 = block_reduce_sum_d(s1, smem);
    __syncthreads();
    const double bm = block_reduce_sum_d(sm, smem);
    if (threadIdx.x == 0) {
        out_scores[(a * 2 + 0) * n_t + t] = (!exact_deg || m == 1) ? (fabs(b1) * scale_1) : 0.0;
        out_scores[(a * 2 + 1) * n_t + t] = (m > 1) ? (fabs(bm) * scale_m) : 0.0;
    }
}

template<typename T>
__global__ void cast_array_to_double_kernel(const T* src, double* dst, uint64_t count, int* err_code) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const double v = static_cast<double>(src[idx]);
    if (!isfinite(v)) atomicMin(err_code, 1);
    dst[idx] = v;
}

template<typename T>
__global__ void broadcast_intercept_kernel(const T* intercept, T* output, uint64_t n, uint64_t targets) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n * targets) return;
    output[idx] = intercept[idx % targets];
}

template<typename T>
__global__ void predict_linear_combine_kernel(
    const double* __restrict__ phi_d,       // [words, cnt_pad]
    const double* __restrict__ coef_d,      // [words, targets]
    const double* __restrict__ intercept_d, // [targets]
    T* __restrict__ output,                 // [cnt, targets]
    uint64_t cnt, uint64_t cnt_pad, uint64_t words, uint64_t targets,
    int* __restrict__ err_code
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t t = blockIdx.y;
    if (i >= cnt || t >= targets) return;
    double acc = intercept_d[t];
    for (uint64_t w = 0; w < words; ++w)
        acc = fma(phi_d[w * cnt_pad + i], coef_d[w * targets + t], acc);
    const T out_v = static_cast<T>(acc);
    if (!isfinite(static_cast<double>(out_v))) atomicMin(err_code, 1);
    output[i * targets + t] = out_v;
}

} // namespace cusig_lasso
