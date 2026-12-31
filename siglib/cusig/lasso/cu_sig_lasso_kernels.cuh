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
inline constexpr uint32_t kGroupWidth = 8;
inline constexpr uint32_t kBlockSize = 256;

struct PairU32 { uint32_t first, second; };
struct HitTriple { uint32_t first, second, third; };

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
    uint64_t n, n_pad, l, d;
    uint32_t n_targets, single_mode, count_bounds;
    double slack, tiny, r_scale, scale_q, score_scale, pad_f;
    double mul[kMaxTargets];
    double tiny_f[kMaxTargets];
};

// =========================================================================
// Device Math, Vector & Reduction Primitives
// =========================================================================

__device__ __forceinline__ double nextafter_up_d(double x) {
    return ::nextafter(x, __longlong_as_double(0x7ff0000000000000LL));
}

__device__ __forceinline__ uint16_t upper_bf16_from_double(double x) {
    if (!(x > 0.0)) return 0;
    const uint32_t u = __float_as_uint(__double2float_ru(x));
    return static_cast<uint16_t>(((u & 0x7F800000u) == 0x7F800000u ? u : (u + 0xFFFFu)) >> 16);
}

__device__ __forceinline__ float bf16_to_float(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ void atomic_max_nonneg_float(float* addr, float val) {
    if (!(val > 0.0f)) return;
    const int ival = __float_as_int(val);
    int* iaddr = reinterpret_cast<int*>(addr);
    if (*iaddr < ival) atomicMax(iaddr, ival);
}

__device__ __forceinline__ void atomic_max_double(double* addr, double val) {
    if (!(val > 0.0)) return;
    auto* uaddr = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *uaddr;
    while (__longlong_as_double(static_cast<long long>(old)) < val) {
        const unsigned long long prev = atomicCAS(uaddr, old, static_cast<unsigned long long>(__double_as_longlong(val)));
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
    return __fmaf_ru(a.w, b.w, __fmaf_ru(a.z, b.z, __fmaf_ru(a.y, b.y, __fmaf_ru(a.x, b.x, acc))));
}

__device__ __forceinline__ float fma4_rn(float4 a, float4 b, float acc) {
    return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, acc))));
}

__device__ __forceinline__ float4 mul4_ru(float4 a, float4 b) {
    return make_float4(__fmul_ru(a.x, b.x), __fmul_ru(a.y, b.y), __fmul_ru(a.z, b.z), __fmul_ru(a.w, b.w));
}

template<bool RoundUp>
__device__ __forceinline__ float warp_reduce_sum_f(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float o = __shfl_down_sync(0xffffffffu, v, offset);
        v = RoundUp ? __fadd_ru(v, o) : (v + o);
    }
    return v;
}

template<bool RoundUp>
__device__ __forceinline__ float block_reduce_sum_f(float v, float* smem_warp) {
    v = warp_reduce_sum_f<RoundUp>(v);
    if (blockDim.x == 32) return v;
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    if (lane == 0) smem_warp[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < (blockDim.x >> 5)) ? smem_warp[lane] : 0.0f;
        total = warp_reduce_sum_f<RoundUp>(total);
    }
    return total;
}

__device__ __forceinline__ double warp_reduce_sum_d(double v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ double warp_reduce_max_d(double v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v = fmax(v, __shfl_down_sync(0xffffffffu, v, offset));
    return v;
}

__device__ __forceinline__ double block_reduce_sum_d(double v, double* smem_warp) {
    v = warp_reduce_sum_d(v);
    if (blockDim.x == 32) return v;
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    if (lane == 0) smem_warp[warp] = v;
    __syncthreads();
    double total = 0.0;
    if (warp == 0) {
        total = (lane < (blockDim.x >> 5)) ? smem_warp[lane] : 0.0;
        total = warp_reduce_sum_d(total);
    }
    return total;
}

__device__ __forceinline__ uint64_t suffix_plane_dev(uint64_t m, uint64_t q, uint64_t a) {
    return (q - 1) * (2 * m - q) / 2 + a - 1;
}

// Use the high word of the existing append counter to count partial groups.
__device__ __forceinline__ uint32_t append_group(uint32_t* counter, uint64_t group, const GpuQueryParams& qp) {
    if (!qp.count_bounds) return atomicAdd(counter, 1u);
    const auto partial = static_cast<unsigned long long>((group + 1) * kGroupWidth > qp.d);
    return static_cast<uint32_t>(atomicAdd(reinterpret_cast<unsigned long long*>(counter), 1ull + (partial << 32)));
}

// Shared block-level norm-bound screen across 1 or multiple targets.
template<bool SingleTarget, bool InternalFormula = false, bool SyncAfterSingle = false>
__device__ __forceinline__ uint16_t screen_norm_dots(
    const float dots[SingleTarget ? 1 : kMaxTargets], const double* __restrict__ target_cut_d,
    const GpuQueryParams& qp, float* smem, double* out_dots, double& max_pruned
) {
    const uint32_t n_t = SingleTarget ? 1u : qp.n_targets;
    uint16_t mask = 0;
    for (uint32_t t = 0; t < n_t; ++t) {
        const float bdot = block_reduce_sum_f<true>(dots[t], smem);
        if constexpr (!SingleTarget || SyncAfterSingle) __syncthreads();
        if (threadIdx.x == 0) {
            const double dv = static_cast<double>(bdot);
            if (out_dots) out_dots[t] = dv;
            const double bnd = InternalFormula
                ? (dv + qp.slack) * (1.0 + 1e-10)
                : (dv + qp.tiny) * qp.scale_q + qp.slack;
            if (!isfinite(bnd) || !(bnd < target_cut_d[t])) mask |= static_cast<uint16_t>(1u << t);
            else max_pruned = fmax(max_pruned, bnd);
        }
    }
    return mask;
}

// Shared block-level reduction for 4-panel projected box bounds (T4a / T4b Pass 2).
__device__ __forceinline__ bool reduce_proj_bound(
    float cs, float ws, float hs, bool has_he, double nb_dot,
    double flt_pad, double c_tiny, double r_scale_up, double cut,
    const GpuQueryParams& qp, float* smem, double* he_out, double& max_pruned
) {
    const float bcs = block_reduce_sum_f<false>(cs, smem); __syncthreads();
    const float bws = block_reduce_sum_f<true>(ws, smem); __syncthreads();
    const float bhs = has_he ? block_reduce_sum_f<true>(hs, smem) : 0.0f;
    if (has_he) __syncthreads();
    if (threadIdx.x != 0) return false;
    const double he_v = static_cast<double>(bhs) * r_scale_up;
    if (he_out) *he_out = he_v;
    const double val = (fabs(static_cast<double>(bcs)) + static_cast<double>(bws)) * qp.r_scale
                     + flt_pad * nb_dot + he_v + c_tiny;
    const double bnd = (val + qp.tiny) * qp.scale_q + qp.slack;
    if (!isfinite(bnd) || !(bnd < cut)) return true;
    max_pruned = fmax(max_pruned, bnd);
    return false;
}

template<bool IsQ2>
__device__ __forceinline__ void emit_contract_hit(
    const ContractTile& tile, uint32_t u, const PairU32* surv_mb, HitTriple* hits_out, uint32_t* hit_count
) {
    const uint32_t pos = atomicAdd(hit_count, 1u);
    if constexpr (IsQ2) {
        const PairU32 mb = surv_mb[tile.mb_idx];
        hits_out[pos] = {mb.first, mb.second, static_cast<uint32_t>(tile.a[u])};
    } else {
        hits_out[pos] = {tile.mb_idx, static_cast<uint32_t>(tile.a[u]), 0u};
    }
}

// =========================================================================
// Preparation & Validation Kernels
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

// Coalesced path total-variation kernel (4 warps/block = 128 threads; smem = 4*544*sizeof(T) for d <= 32).
template<typename T>
__global__ void compute_variation_kernel(
    const T* __restrict__ path, double* __restrict__ total_v, double* __restrict__ inv_v,
    uint64_t n, uint64_t length, uint64_t d, int* __restrict__ err_code
) {
    const uint64_t warp_global = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t warp_in_blk = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    if (warp_global >= n) return;
    const T* sample = path + warp_global * length * d;

    bool bad = false;
    double total = 0.0;
    const uint64_t segments = length - 1;

    if (segments == 0) {
        for (uint64_t a = lane; a < d; a += 32)
            if (!isfinite(static_cast<double>(sample[a]))) bad = true;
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
                    const double pv = static_cast<double>(r0[a]), nv = static_cast<double>(r1[a]);
                    const double diff = nv - pv;
                    if (!isfinite(pv) || !isfinite(nv) || !isfinite(diff)) bad = true;
                    seg_max = fmax(seg_max, fabs(diff));
                }
                my_total += seg_max;
            }
            __syncwarp();
        }
        total = warp_reduce_sum_d(my_total);
        if (lane == 0 && !isfinite(total)) bad = true;
    } else {
        for (uint64_t a = lane; a < d; a += 32)
            if (!isfinite(static_cast<double>(sample[a]))) bad = true;
        for (uint64_t j = 0; j < segments; ++j) {
            const T* prev_row = sample + j * d;
            const T* next_row = sample + (j + 1) * d;
            double seg_max = 0.0;
            for (uint64_t a = lane; a < d; a += 32) {
                const double nv = static_cast<double>(next_row[a]), pv = static_cast<double>(prev_row[a]);
                const double diff = nv - pv;
                if (!isfinite(nv) || !isfinite(diff)) bad = true;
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

// Coalesced shared-memory-tiled increment extraction. Block: (32, 8), Grid: (ceil(n_pad/32), ceil(eff_d/32)).
template<typename T>
__global__ void extract_increments_tiled_kernel(
    const T* __restrict__ path, const double* __restrict__ total_v, const double* __restrict__ inv_v,
    double* __restrict__ inc_raw_d, double* __restrict__ ch_energy, const uint64_t* __restrict__ active_letters,
    uint64_t n, uint64_t n_pad, uint64_t length, uint64_t d, uint64_t eff_d
) {
    const uint64_t i0 = static_cast<uint64_t>(blockIdx.x) * 32, s0 = static_cast<uint64_t>(blockIdx.y) * 32;
    const uint32_t tx = threadIdx.x, ty = threadIdx.y;
    const uint64_t l = length - 1;
    const uint32_t ns = static_cast<uint32_t>((s0 + 32 <= eff_d) ? 32 : (eff_d - s0));

    __shared__ double s_tile[32][33], s_x0[32][33], s_tot[32], s_inv[32];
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
        s_x0[si][tx] = (gi < n && tx < ns) ? static_cast<double>(path[gi * length * d + s_ch[tx]]) : 0.0;
    }
    __syncthreads();

    double prev_pos[4] = {0.0, 0.0, 0.0, 0.0}, energy[4] = {0.0, 0.0, 0.0, 0.0};
    const uint64_t gi_write = i0 + tx;
    const bool valid_i = (gi_write < n), inv_fin = isfinite(s_inv[tx]);
    const double tot = s_tot[tx], inv = s_inv[tx];

    for (uint64_t j = 0; j < l; ++j) {
        for (uint32_t si = ty; si < 32; si += 8) {
            const uint64_t gi = i0 + si;
            s_tile[si][tx] = (gi < n && tx < ns) ? static_cast<double>(path[(gi * length + (j + 1)) * d + s_ch[tx]]) : 0.0;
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
    const double* __restrict__ inc_raw_d, double* __restrict__ tv_out, uint64_t n, uint64_t n_pad, uint64_t l, uint64_t d
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double norm_tot = 0.0;
    for (uint64_t j = 0; j < l; ++j) {
        double seg_max = 0.0;
        for (uint64_t a = 0; a < d; ++a) seg_max = fmax(seg_max, fabs(inc_raw_d[(a * l + j) * n_pad + i]));
        norm_tot += seg_max;
    }
    tv_out[i] = norm_tot;
}

__global__ void permute_and_cast_increments_kernel(
    const double* __restrict__ inc_raw_d, double* __restrict__ inc_d, float* __restrict__ inc_f,
    float* __restrict__ tail_inc_f, const uint64_t* __restrict__ ext_of_int,
    uint64_t n, uint64_t n_pad, uint64_t l, uint64_t d
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x, r = blockIdx.y;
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
    const double* __restrict__ inc_d, float* __restrict__ term_norms, float* __restrict__ tail_l2,
    double* __restrict__ endpoints, float* __restrict__ leaf_boxes,
    uint64_t n, uint64_t n_pad, uint64_t l, uint64_t d, double err, double tiny_l
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= n_pad || r >= d) return;
    if (i >= n) {
        term_norms[r * n_pad + i] = 0.0f;
        if (tail_l2) tail_l2[r * n_pad + i] = 0.0f;
        if (endpoints) endpoints[r * n_pad + i] = 0.0;
        if (leaf_boxes)
            for (uint32_t p = 0; p < kLeafPlanes; ++p) leaf_boxes[(r * kLeafPlanes + p) * n_pad + i] = 0.0f;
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
    if (tail_l2)
        tail_l2[r * n_pad + i] = __double2float_ru(sqrt(tail_sq + end_val * end_val) * (1.0 + err) + err * static_cast<double>(l) * nrm);
    if (leaf_boxes) {
        double rem = 0.0;
        for (uint32_t p = 0; p < kProjPanels; ++p) {
            const uint64_t first = (p * l) / kProjPanels, stop = ((p + 1) * l) / kProjPanels;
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
        leaf_boxes[(r * kLeafPlanes + kProjPanels) * n_pad + i] = __double2float_ru(sqrt(rem + DBL_MIN) * (1.0 + err));
    }
}

__global__ void prepare_compact_panels_kernel(
    const double* __restrict__ inc_d, uint16_t* __restrict__ leaf_panels,
    uint64_t n, uint64_t n_pad, uint64_t l, uint64_t d, uint64_t pw, uint64_t n_panels
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= n_pad || r >= d) return;
    for (uint64_t g = 0; g < n_panels; ++g) {
        uint16_t code = 0;
        if (i < n) {
            const uint64_t j0 = g * pw, j1 = (j0 + pw < l) ? (j0 + pw) : l;
            for (uint64_t j = j0; j < j1; ++j) {
                const uint16_t c = upper_bf16_from_double(fabs(inc_d[(r * l + j) * n_pad + i]));
                if (c > code) code = c;
            }
        }
        leaf_panels[(r * n_panels + g) * n_pad + i] = code;
    }
}

__global__ void prepare_group_envelopes_kernel(
    const float* __restrict__ term_norms, const float* __restrict__ tail_l2,
    const uint16_t* __restrict__ leaf_panels,
    float* __restrict__ root_norm, float* __restrict__ root_tail,
    float* __restrict__ group_norms, float* __restrict__ group_tail, uint16_t* __restrict__ group_panels,
    uint64_t n_pad, uint64_t d, uint64_t n_groups, uint64_t n_panels
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_pad) return;
    float r_nrm = 0.0f, r_tl = 0.0f;
    for (uint64_t grp = 0; grp < n_groups; ++grp) {
        const uint64_t r0 = grp * kGroupWidth, r1 = (r0 + kGroupWidth < d) ? (r0 + kGroupWidth) : d;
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
    }
    root_norm[i] = r_nrm;
    if (root_tail) root_tail[i] = r_tl;
}

__global__ void prepare_tt_q1_kernel(
    const double* __restrict__ inc_d, float* __restrict__ tt_suffix, const double* __restrict__ inv_weights,
    uint64_t n, uint64_t n_pad, uint64_t l, uint64_t d, uint64_t m, double eps1
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (uint64_t c = blockIdx.y; c < d; c += gridDim.y) {
        double st = 0.0, at = 0.0;
        for (uint64_t j = l; j-- > 0;) {
            const double dx = inc_d[(c * l + j) * n_pad + i], adx = fabs(dx);
            for (uint64_t a = 1; a + 1 <= m; ++a) {
                const double inv_a1 = inv_weights[a + 1], inv_a = inv_weights[a];
                const double val = dx * inv_a1 + st * inv_a;
                const double err = eps1 * (adx * inv_a1 + at * inv_a);
                atomic_max_nonneg_float(&tt_suffix[(suffix_plane_dev(m, 1, a) * l + j) * n_pad + i],
                                        __double2float_ru(fabs(val) + err));
            }
            st += dx; at += adx;
        }
    }
}

__global__ void prepare_tt_q_kernel(
    const double* __restrict__ inc_d, float* __restrict__ tt_suffix, const double* __restrict__ inv_weights,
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
                const double next_v = static_cast<double>(tt_suffix[(suffix_plane_dev(m, q - 1, a + 1) * l + j) * n_pad + i]);
                atomic_max_nonneg_float(&tt_suffix[(suffix_plane_dev(m, q, a) * l + j) * n_pad + i],
                                        __double2float_ru(adx * next_v + st * inv_weights[a]));
            }
            st += adx * static_cast<double>(tt_suffix[(pl_p1 * l + j) * n_pad + i]);
        }
    }
}

// =========================================================================
// Query Residual Preparation & Root Moments
// =========================================================================

__global__ void prepare_query_residuals_kernel(
    const double* __restrict__ res_d, const double* __restrict__ tv_d,
    float* __restrict__ batch_abs_f, float* __restrict__ res_signed_f, float* __restrict__ res_abs_f,
    double* __restrict__ stats_out, GpuQueryParams qp, uint64_t degree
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
        if (i < qp.n) {
            mass = e;
            if (tv_d && qp.l > 0) {
                const double v = tv_d[i];
                double vm1 = 1.0, base = v;
                for (uint64_t p = (degree > 1) ? (degree - 1) : 0; p; p >>= 1) {
                    if (p & 1ull) vm1 *= base;
                    if (p > 1) base *= base;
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
    const float* __restrict__ tt_suffix, const double* __restrict__ weights,
    float* __restrict__ moments_f, float* __restrict__ moment_l2_f,
    uint64_t n, uint64_t n_pad, uint64_t l, uint64_t m,
    uint64_t q_begin, uint64_t n_planes, uint64_t pw, uint64_t n_panels, double l2_pad, double tiny
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x, plane = blockIdx.y;
    if (i >= n_pad || plane >= n_planes) return;
    if (i >= n) {
        for (uint64_t g = 0; g < n_panels; ++g) moments_f[(plane * n_panels + g) * n_pad + i] = 0.0f;
        moment_l2_f[plane * n_pad + i] = 0.0f;
        return;
    }
    const uint64_t q = q_begin + plane;
    const double scale = weights[q] / static_cast<double>(n);
    const uint64_t suf_pl = (q > 1) ? suffix_plane_dev(m, q - 1, 1) : 0;
    double l2_acc = 0.0;
    for (uint64_t g = 0; g < n_panels; ++g) {
        const uint64_t j0 = g * pw, j1 = (j0 + pw < l) ? (j0 + pw) : l;
        double pacc = 0.0;
        for (uint64_t j = j0; j < j1; ++j) {
            const double sc = ((q > 1) ? static_cast<double>(tt_suffix[(suf_pl * l + j) * n_pad + i]) : 1.0) * scale;
            pacc += sc; l2_acc += sc * sc;
        }
        moments_f[(plane * n_panels + g) * n_pad + i] = __double2float_ru(pacc);
    }
    moment_l2_f[plane * n_pad + i] = __double2float_ru(sqrt(l2_acc + tiny) * l2_pad);
}

// =========================================================================
// Internal Tree Screening & Expansion
// =========================================================================

template<bool SingleTarget>
__global__ void screen_internal_kernel(
    const float* __restrict__ moments_f, const float* __restrict__ moment_l2_f,
    const uint16_t* __restrict__ panels, const float* __restrict__ block_norms,
    const float* __restrict__ batch_abs_f, const double* __restrict__ target_cut_d,
    const PairU32* __restrict__ group_tasks, uint64_t n_tasks, uint64_t n_blocks,
    uint64_t n_planes, uint64_t first_plane, uint64_t stop_plane, uint64_t n_panels,
    GpuQueryParams qp, PairU32* __restrict__ surv_out, uint32_t* __restrict__ surv_count,
    double* __restrict__ omitted_d, uint32_t* __restrict__ pruned_count
) {
    const uint64_t tid = blockIdx.x;
    if (tid >= n_tasks) return;
    uint32_t p, blk;
    if (group_tasks) {
        p = group_tasks[tid / kGroupWidth].first;
        blk = static_cast<uint32_t>(static_cast<uint64_t>(group_tasks[tid / kGroupWidth].second) * kGroupWidth + (tid % kGroupWidth));
        if (blk >= qp.d) return;
    } else {
        p = static_cast<uint32_t>(tid / n_blocks);
        blk = static_cast<uint32_t>(tid % n_blocks);
    }

    constexpr uint32_t MAX_T = SingleTarget ? 1u : kMaxTargets;
    const uint32_t n_t = SingleTarget ? 1u : qp.n_targets;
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

        float dots[MAX_T];
        #pragma unroll
        for (uint32_t t = 0; t < MAX_T; ++t) dots[t] = 0.0f;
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
            maj = make_float4(fminf(maj.x, l2.x), fminf(maj.y, l2.y), fminf(maj.z, l2.z), fminf(maj.w, l2.w));
            for (uint32_t t = 0; t < n_t; ++t)
                dots[t] = fma4_ru(maj, load_f4(batch_abs_f + t * qp.n_pad, i4), dots[t]);
        }
        const uint16_t mask = screen_norm_dots<SingleTarget, true>(dots, target_cut_d, qp, smem, nullptr, max_pruned);
        if (threadIdx.x == 0 && mask) s_survived = 1;
        __syncthreads();
        if (s_survived) break;
    }

    if (threadIdx.x == 0) {
        if (s_survived) {
            surv_out[atomicAdd(surv_count, 1u)] = {p, blk};
        } else {
            atomicAdd(pruned_count, 1u);
            if (qp.single_mode) atomic_max_double(omitted_d, nextafter_up_d(max_pruned));
        }
    }
}

__global__ void expand_internal_children_kernel(
    const double* __restrict__ inc_d, const double* __restrict__ parent_coeff_d,
    const double* __restrict__ parent_tt_d, const double* __restrict__ parent_integrals_d,
    const PairU32* __restrict__ children, const double* __restrict__ inv_weights,
    double* __restrict__ child_val_d, double* __restrict__ child_coeff_d,
    double* __restrict__ child_tt_d, double* __restrict__ child_integrals_d,
    float* __restrict__ child_q1_moments_f, float* __restrict__ child_q1_l2_f,
    uint64_t c_count, uint64_t k, uint64_t n, uint64_t n_pad, uint64_t l,
    uint64_t n_planes, uint64_t pw, uint64_t n_panels,
    double q1_scale, double eps_k1, double l2_pad, double tiny
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x, c = blockIdx.y;
    if (i >= n_pad || c >= c_count) return;
    const uint64_t p = children[c].first, letter = children[c].second, ck = k + 1;

    if (i >= n) {
        child_val_d[c * n_pad + i] = 0.0;
        for (uint64_t j = 0; j < l; ++j) {
            child_coeff_d[(c * l + j) * n_pad + i] = child_integrals_d[(c * l + j) * n_pad + i] = 0.0;
            for (uint64_t a = 0; a < ck; ++a) child_tt_d[((c * ck + a) * l + j) * n_pad + i] = 0.0;
        }
        if (child_q1_moments_f) {
            for (uint64_t g = 0; g < n_panels; ++g) child_q1_moments_f[(c * n_planes * n_panels + g) * n_pad + i] = 0.0f;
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
        for (uint64_t a = 0; a < ck; ++a) {
            const double prev = (a == 0) ? (k == 0 ? 1.0 : parent_coeff_d[(p * l + j) * n_pad + i])
                                         : parent_tt_d[((p * k + (a - 1)) * l + j) * n_pad + i];
            const double tta = prev * dx;
            child_tt_d[((c * ck + a) * l + j) * n_pad + i] = tta;
            const double ci = inv_weights[a + 2];
            iv += ci * tta;
            av += ci * fabs(tta);
        }
        child_integrals_d[(c * l + j) * n_pad + i] = iv;

        if (child_q1_moments_f) {
            const double sc = (fabs(iv) + eps_k1 * av) * q1_scale;
            pacc += sc; l2_acc += sc * sc;
            if (j + 1 == next_panel_j || j + 1 == l) {
                child_q1_moments_f[(c * n_planes * n_panels + cur_g) * n_pad + i] = __double2float_ru(pacc);
                pacc = 0.0; ++cur_g; next_panel_j += pw;
            }
        }
    }
    child_val_d[c * n_pad + i] = val;
    if (child_q1_moments_f)
        child_q1_l2_f[(c * n_planes) * n_pad + i] = __double2float_ru(sqrt(l2_acc + tiny) * l2_pad);
}

__global__ void compute_internal_tt_moments_kernel(
    const double* __restrict__ child_coeff_d, const double* __restrict__ child_tt_d,
    const float* __restrict__ tt_suffix, const double* __restrict__ weights,
    float* __restrict__ child_moments_f, float* __restrict__ child_l2_f,
    uint64_t c_count, uint64_t ck, uint64_t n, uint64_t n_pad, uint64_t l, uint64_t m,
    uint64_t q_begin, uint64_t p_start, uint64_t n_planes, uint64_t pw, uint64_t n_panels, double l2_pad, double tiny
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t n_todo = n_planes - p_start, c = blockIdx.y / n_todo, pl = p_start + (blockIdx.y % n_todo);
    if (i >= n_pad || c >= c_count) return;
    if (i >= n) {
        for (uint64_t g = 0; g < n_panels; ++g) child_moments_f[((c * n_planes + pl) * n_panels + g) * n_pad + i] = 0.0f;
        child_l2_f[(c * n_planes + pl) * n_pad + i] = 0.0f;
        return;
    }

    const uint64_t q = q_begin + pl;
    const double scale = weights[ck + q] / static_cast<double>(n);
    const uint64_t suf1_pl = (q > 1) ? suffix_plane_dev(m, q - 1, 1) : 0;
    double l2_acc = 0.0;
    for (uint64_t g = 0; g < n_panels; ++g) {
        const uint64_t j0 = g * pw, j1 = (j0 + pw < l) ? (j0 + pw) : l;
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
            pacc += sc; l2_acc += sc * sc;
        }
        child_moments_f[((c * n_planes + pl) * n_panels + g) * n_pad + i] = __double2float_ru(pacc);
    }
    child_l2_f[(c * n_planes + pl) * n_pad + i] = __double2float_ru(sqrt(l2_acc + tiny) * l2_pad);
}

// =========================================================================
// Terminal-2-Level Pipeline Kernels
// =========================================================================

// At depth sdeg - 3 only the terminal basis and the last three bounds are needed.
__global__ void expand_terminal_parents_kernel(
    const double* __restrict__ inc_d, const double* __restrict__ parent_coeff_d,
    const double* __restrict__ parent_tt_d, const double* __restrict__ parent_integrals_d,
    const PairU32* __restrict__ children, const double* __restrict__ inv_weights, const float* __restrict__ tt_suffix,
    double* __restrict__ child_val_d, double* __restrict__ child_integrals_d,
    double* __restrict__ bI_d, double* __restrict__ bJ_d, float* __restrict__ moments_f, float* __restrict__ l2_f,
    uint64_t k, uint64_t n, uint64_t n_pad, uint64_t l, uint64_t m,
    uint64_t n_planes, uint64_t pw, uint64_t n_panels,
    double scale1, double scale2, double scale3, double eps_k1, double l2_pad, double tiny
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x, c = blockIdx.y;
    if (i >= n_pad) return;
    if (i >= n) {
        child_val_d[c * n_pad + i] = 0.0;
        for (uint64_t j = 0; j < l; ++j) {
            const uint64_t idx = (c * l + j) * n_pad + i;
            child_integrals_d[idx] = bI_d[idx] = bJ_d[idx] = 0.0;
        }
        for (uint64_t pl = 0; pl < n_planes; ++pl) {
            const uint64_t row = c * n_planes + pl;
            for (uint64_t g = 0; g < n_panels; ++g) moments_f[(row * n_panels + g) * n_pad + i] = 0.0f;
            l2_f[row * n_pad + i] = 0.0f;
        }
        return;
    }

    const uint64_t p = children[c].first, letter = children[c].second, stride = l * n_pad;
    const double* basis = inv_weights + m + 1;
    const float* suffix2 = tt_suffix + suffix_plane_dev(m, 1, 1) * stride;
    const float* suffix3 = tt_suffix + suffix_plane_dev(m, 2, 1) * stride;
    const bool all = (n_planes == 3);
    double val = 0.0, l2_1 = 0.0, l2_2 = 0.0, l2_3 = 0.0;
    for (uint64_t g = 0; g < n_panels; ++g) {
        const uint64_t end = (g + 1) * pw < l ? (g + 1) * pw : l;
        double p1 = 0.0, p2 = 0.0, p3 = 0.0;
        for (uint64_t j = g * pw; j < end; ++j) {
            const uint64_t off = j * n_pad + i;
            const double dx = inc_d[letter * stride + off];
            double iv = val, av = fabs(val), bi = val * 0.5, bj = val / 3.0;
            double v2 = all ? av * suffix2[off] : 0.0, v3 = av * suffix3[off];
            val += k == 0 ? dx : dx * parent_integrals_d[p * stride + off];
            for (uint64_t a = 0; a <= k; ++a) {
                const double prev = a == 0 ? (k == 0 ? 1.0 : parent_coeff_d[p * stride + off])
                                           : parent_tt_d[(p * k + a - 1) * stride + off];
                const double t = prev * dx, at = fabs(t);
                iv += inv_weights[a + 2] * t;
                bi += basis[2 * a] * t;
                bj += basis[2 * a + 1] * t;
                if (all) { av += inv_weights[a + 2] * at; v2 += at * suffix2[(a + 1) * stride + off]; }
                v3 += at * suffix3[(a + 1) * stride + off];
            }
            child_integrals_d[c * stride + off] = iv;
            bI_d[c * stride + off] = bi;
            bJ_d[c * stride + off] = bj;
            if (all) {
                const double sc1 = (fabs(iv) + eps_k1 * av) * scale1, sc2 = v2 * scale2;
                p1 += sc1; p2 += sc2; l2_1 += sc1 * sc1; l2_2 += sc2 * sc2;
            }
            const double sc3 = v3 * scale3;
            p3 += sc3; l2_3 += sc3 * sc3;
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
__global__ void expand_terminal_prefixes_kernel(
    const double* __restrict__ inc_d, const double* __restrict__ parent_I_d,
    const double* __restrict__ bI_d, const double* __restrict__ bJ_d, const PairU32* __restrict__ prefs,
    double* __restrict__ val_d, float* __restrict__ I_f, float* __restrict__ J_f,
    float* __restrict__ norms_f, float* __restrict__ ops_f, float* __restrict__ maxI_f, float* __restrict__ maxJ_f,
    float* __restrict__ proj_I_f, uint64_t b_p, uint64_t k_term, uint64_t n, uint64_t n_pad, uint64_t l,
    float perp_pad_f, float tiny_f
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x, m = blockIdx.y;
    if (i >= n_pad || m >= b_p) return;
    if (i >= n) {
        if (val_d) val_d[m * n_pad + i] = 0.0;
        norms_f[m * n_pad + i] = ops_f[m * n_pad + i] = maxI_f[m * n_pad + i] = maxJ_f[m * n_pad + i] = 0.0f;
        for (uint64_t j = 0; j < l; ++j) I_f[(m * l + j) * n_pad + i] = J_f[(m * l + j) * n_pad + i] = 0.0f;
        if (proj_I_f)
            for (uint32_t p = 0; p < kLeafPlanes; ++p) proj_I_f[(m * kLeafPlanes + p) * n_pad + i] = 0.0f;
        return;
    }

    const uint64_t par = prefs[m].first, letter = prefs[m].second;
    const bool par_root = (k_term == 1);
    const float cast_pad = 1.0f + 4.0f * FLT_EPSILON;
    double cv = 0.0;
    float ns_ru = 0.0f, os_ru = 0.0f, mI = 0.0f, mJ = 0.0f, proj_s_rd = 0.0f;
    for (uint32_t p = 0; p < kProjPanels; ++p) {
        const uint64_t j0 = (p * l) / kProjPanels, j1 = ((p + 1) * l) / kProjPanels;
        float sp = 0.0f;
        for (uint64_t j = j0; j < j1; ++j) {
            const double dv = inc_d[(letter * l + j) * n_pad + i];
            const double bi = par_root ? 0.5 : bI_d[(par * l + j) * n_pad + i];
            const double bj = par_root ? (1.0 / 3.0) : bJ_d[(par * l + j) * n_pad + i];
            const float i_f = static_cast<float>(cv + dv * bi);
            const float j_f = static_cast<float>(0.5 * cv + dv * bj);
            I_f[(m * l + j) * n_pad + i] = i_f;
            J_f[(m * l + j) * n_pad + i] = j_f;
            const float ai = fabsf(i_f), aj = fabsf(j_f), i2 = __fmul_ru(i_f, i_f);
            ns_ru = __fadd_ru(ns_ru, i2);
            const float diag = __fadd_ru(fabsf(i_f - j_f), __fmul_ru(2.0f * FLT_EPSILON, __fadd_ru(ai, aj)));
            os_ru = __fmaf_ru(diag, diag, __fmaf_ru(static_cast<float>(l - j - 1), i2, os_ru));
            mI = fmaxf(mI, ai); mJ = fmaxf(mJ, aj);
            if (proj_I_f) sp += i_f;
            cv += par_root ? dv : (dv * parent_I_d[(par * l + j) * n_pad + i]);
        }
        if (proj_I_f) {
            proj_I_f[(m * kLeafPlanes + p) * n_pad + i] = sp;
            if (j1 > j0)
                proj_s_rd = __fadd_rd(proj_s_rd, __fmul_rd(__fmul_rd(sp, sp), __fdiv_rd(1.0f, static_cast<float>(j1 - j0))));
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

// Unified T2a (prefix skip_pairs when alive_prefs_out != nullptr) & T2b (second-letter group/leaf screen).
template<bool SingleTarget>
__global__ void screen_second_letters_kernel(
    const float* __restrict__ ops_f, const float* __restrict__ maxI_f, const float* __restrict__ maxJ_f,
    const float* __restrict__ root_norm_f, const float* __restrict__ b_norms_f, const float* __restrict__ b_tails_f,
    const float* __restrict__ batch_abs_f, const double* __restrict__ target_cut_d,
    const uint32_t* __restrict__ alive_prefs_in, const PairU32* __restrict__ group_tasks,
    uint64_t n_tasks, uint64_t n_blocks, float root_op, GpuQueryParams qp,
    uint32_t* __restrict__ alive_prefs_out, PairU32* __restrict__ surv_mb_out,
    uint32_t* __restrict__ surv_count, double* __restrict__ omitted_d
) {
    const uint64_t tid = blockIdx.x;
    if (tid >= n_tasks) return;
    uint32_t m, b;
    if (alive_prefs_out) {
        m = static_cast<uint32_t>(tid);
        b = 0;
    } else if (group_tasks) {
        m = group_tasks[tid / kGroupWidth].first;
        b = static_cast<uint32_t>(static_cast<uint64_t>(group_tasks[tid / kGroupWidth].second) * kGroupWidth + (tid % kGroupWidth));
        if (b >= qp.d) return;
    } else {
        m = alive_prefs_in[tid / n_blocks];
        b = static_cast<uint32_t>(tid % n_blocks);
    }

    const float* op_p = ops_f ? (ops_f + static_cast<uint64_t>(m) * qp.n_pad) : nullptr;
    const float* mI_p = maxI_f ? (maxI_f + static_cast<uint64_t>(m) * qp.n_pad) : nullptr;
    const float* mJ_p = maxJ_f ? (maxJ_f + static_cast<uint64_t>(m) * qp.n_pad) : nullptr;
    const float* bn_p = b_norms_f + static_cast<uint64_t>(b) * qp.n_pad;
    const float* bt_p = b_tails_f ? (b_tails_f + static_cast<uint64_t>(b) * qp.n_pad) : nullptr;

    constexpr uint32_t MAX_T = SingleTarget ? 1u : kMaxTargets;
    const uint32_t n_t = SingleTarget ? 1u : qp.n_targets;
    const uint64_t n4 = qp.n_pad >> 2;
    float dots[MAX_T];
    #pragma unroll
    for (uint32_t t = 0; t < MAX_T; ++t) dots[t] = 0.0f;

    for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
        const float4 fn = load_f4(root_norm_f, i4);
        const float4 bn = alive_prefs_out ? fn : load_f4(bn_p, i4);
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
        for (uint32_t t = 0; t < n_t; ++t)
            dots[t] = fma4_ru(mv, load_f4(batch_abs_f + t * qp.n_pad, i4), dots[t]);
    }

    __shared__ float smem[8];
    double max_pruned = 0.0;
    const uint16_t mask = screen_norm_dots<SingleTarget>(dots, target_cut_d, qp, smem, nullptr, max_pruned);
    if (threadIdx.x == 0) {
        if (mask) {
            if (alive_prefs_out) {
                alive_prefs_out[atomicAdd(surv_count, 1u)] = m;
            } else {
                const uint32_t pos = (n_blocks != qp.d) ? append_group(surv_count, b, qp) : atomicAdd(surv_count, 1u);
                surv_mb_out[pos] = {m, b};
            }
        } else if (qp.single_mode) {
            atomic_max_double(omitted_d, max_pruned);
        }
    }
}

// Vectorized float4 backward H scan for 4 consecutive samples [4*i4 .. 4*i4+3] (ZERO H_f DRAM writes).
__device__ __forceinline__ void scan_H_stats_f4(
    const float* __restrict__ inc_b, const float* __restrict__ I_m, const float* __restrict__ J_m,
    uint64_t i4, uint64_t n, uint64_t n_pad, uint64_t l,
    float kappa_l_f, float tiny_f, float perp_pad_f,
    float4& norm_b_out, float4& h_err_out, float4 sp_out[4], float4& perp_out, bool need_proj
) {
    float tv[4] = {}, atv[4] = {}, nv_ru[4] = {}, err_sq_ru[4] = {}, proj_s_rd[4] = {};
    for (int p = static_cast<int>(kProjPanels) - 1; p >= 0; --p) {
        const uint64_t j0 = (static_cast<uint64_t>(p) * l) / kProjPanels;
        const uint64_t j1 = (static_cast<uint64_t>(p + 1) * l) / kProjPanels;
        float sp[4] = {};
        for (uint64_t j = j1; j-- > j0;) {
            const float4 st4 = load_f4(inc_b + j * n_pad, i4);
            const float st[4] = {st4.x, st4.y, st4.z, st4.w};
            float iv[4], lv[4];
            if (I_m) {
                const float4 iv4 = load_f4(I_m + j * n_pad, i4), lv4 = load_f4(J_m + j * n_pad, i4);
                iv[0] = iv4.x; iv[1] = iv4.y; iv[2] = iv4.z; iv[3] = iv4.w;
                lv[0] = lv4.x; lv[1] = lv4.y; lv[2] = lv4.z; lv[3] = lv4.w;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float s = st[c], as = fabsf(s);
                tv[c] += s;
                atv[c] = __fadd_ru(atv[c], as);
                const float hv = I_m ? fmaf(iv[c], tv[c], -lv[c] * s) : fmaf(1.0f, tv[c], -0.5f * s);
                const float mag = I_m ? __fmaf_ru(fabsf(iv[c]), atv[c], __fmul_ru(fabsf(lv[c]), as))
                                      : __fmaf_ru(1.0f, atv[c], __fmul_ru(0.5f, as));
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
            pp[c] = need_proj
                ? __fsqrt_ru(__fadd_ru(__fadd_ru(fmaxf(0.0f, __fsub_ru(nv_ru[c], proj_s_rd[c])),
                                                 __fmul_ru(perp_pad_f, nv_ru[c])), tiny_f))
                : 0.0f;
        } else {
            nb[c] = he[c] = pp[c] = 0.0f;
        }
    }
    norm_b_out = make_float4(nb[0], nb[1], nb[2], nb[3]);
    h_err_out = make_float4(he[0], he[1], he[2], he[3]);
    perp_out = make_float4(pp[0], pp[1], pp[2], pp[3]);
}

// T3+T3b FUSED (N <= 1024): 1 block (256 threads) per (m, b), writes ONLY surviving rows compacted!
template<bool SingleTarget>
__global__ void build_and_screen_mb_fused_kernel(
    const float* __restrict__ inc_f, const float* __restrict__ I_f, const float* __restrict__ J_f,
    const PairU32* __restrict__ surv_mb_in, uint64_t m_chunk,
    const float* __restrict__ root_norm_f, const float* __restrict__ batch_abs_f,
    const double* __restrict__ target_cut_d, GpuQueryParams qp,
    float kappa_l_f, float tiny_f_sc, float perp_pad_f, bool need_proj,
    uint32_t* __restrict__ alive_orig_idx, float* __restrict__ norm_b_out,
    float* __restrict__ h_err_out, float* __restrict__ proj_b_out,
    uint32_t* __restrict__ alive_count, double* __restrict__ omitted_d
) {
    const uint64_t idx = blockIdx.x;
    if (idx >= m_chunk) return;
    const uint64_t m = surv_mb_in[idx].first, b = surv_mb_in[idx].second;
    const uint64_t n4 = qp.n_pad >> 2, i4 = threadIdx.x;

    float4 nb4 = {}, he4 = {}, sp4[4], pp4 = {};
    if (i4 < n4) {
        scan_H_stats_f4(inc_f + b * qp.l * qp.n_pad,
                        I_f ? (I_f + m * qp.l * qp.n_pad) : nullptr,
                        J_f ? (J_f + m * qp.l * qp.n_pad) : nullptr,
                        i4, qp.n, qp.n_pad, qp.l, kappa_l_f, tiny_f_sc, perp_pad_f, nb4, he4, sp4, pp4, need_proj);
    }

    constexpr uint32_t MAX_T = SingleTarget ? 1u : kMaxTargets;
    const uint32_t n_t = SingleTarget ? 1u : qp.n_targets;
    float dots[MAX_T];
    #pragma unroll
    for (uint32_t t = 0; t < MAX_T; ++t) dots[t] = 0.0f;
    if (i4 < n4) {
        const float4 mv = mul4_ru(nb4, load_f4(root_norm_f, i4));
        for (uint32_t t = 0; t < n_t; ++t)
            dots[t] = fma4_ru(mv, load_f4(batch_abs_f + t * qp.n_pad, i4), 0.0f);
    }

    __shared__ float smem[8];
    __shared__ uint32_t s_slot;
    __shared__ int s_survived;
    if (threadIdx.x == 0) { s_survived = 0; s_slot = 0; }
    __syncthreads();

    double max_pruned = 0.0;
    const uint16_t mask = screen_norm_dots<SingleTarget>(dots, target_cut_d, qp, smem, nullptr, max_pruned);
    if (threadIdx.x == 0) {
        if (mask) {
            s_survived = 1;
            s_slot = atomicAdd(alive_count, 1u);
            alive_orig_idx[s_slot] = static_cast<uint32_t>(idx);
        } else if (qp.single_mode) {
            atomic_max_double(omitted_d, max_pruned);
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

// T3 (General N > 1024): float4 norm + h_err + proj_b.
__global__ void compute_norm_proj_f_kernel(
    const float* __restrict__ inc_f, const float* __restrict__ I_f, const float* __restrict__ J_f,
    const PairU32* __restrict__ surv_mb, float* __restrict__ norm_b_f, float* __restrict__ h_err_f,
    float* __restrict__ proj_b_f, uint64_t m_chunk, uint64_t n, uint64_t n_pad, uint64_t l,
    float kappa_l_f, float tiny_f_sc, float perp_pad_f
) {
    const uint64_t n4 = n_pad >> 2, i4 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x, idx = blockIdx.y;
    if (i4 >= n4 || idx >= m_chunk) return;
    const uint64_t m = surv_mb[idx].first, b = surv_mb[idx].second;
    float4 nb4, he4, sp4[4], pp4;
    scan_H_stats_f4(inc_f + b * l * n_pad, I_f ? (I_f + m * l * n_pad) : nullptr, J_f ? (J_f + m * l * n_pad) : nullptr,
                    i4, n, n_pad, l, kappa_l_f, tiny_f_sc, perp_pad_f, nb4, he4, sp4, pp4, proj_b_f != nullptr);
    store_f4(norm_b_f + idx * n_pad, i4, nb4);
    store_f4(h_err_f + idx * n_pad, i4, he4);
    if (proj_b_f) {
        for (uint32_t p = 0; p < kProjPanels; ++p) store_f4(proj_b_f + (idx * kLeafPlanes + p) * n_pad, i4, sp4[p]);
        store_f4(proj_b_f + (idx * kLeafPlanes + kProjPanels) * n_pad, i4, pp4);
    }
}

// Unified T3b whole-row screen (surv_row_grp == nullptr) and T4a first-letter group screen.
template<bool SingleTarget>
__global__ void screen_norm_rows_kernel(
    const uint32_t* __restrict__ alive_rows, uint64_t m_rows, uint64_t n_groups,
    const float* __restrict__ norm_b_f, const float* __restrict__ norms_rhs_f,
    const float* __restrict__ batch_abs_f, const double* __restrict__ target_cut_d,
    GpuQueryParams qp, uint32_t* __restrict__ alive_mb_out, PairU32* __restrict__ surv_row_grp,
    uint32_t* __restrict__ surv_count, double* __restrict__ omitted_d
) {
    const uint64_t row = blockIdx.x / n_groups, grp = blockIdx.x % n_groups;
    if (row >= m_rows) return;
    const uint32_t slot = alive_rows ? alive_rows[row] : static_cast<uint32_t>(row);
    const uint64_t np = qp.n_pad, n4 = np >> 2;
    const float* nb_p = norm_b_f + static_cast<uint64_t>(slot) * np;
    const float* gn_p = norms_rhs_f + grp * np;

    constexpr uint32_t MAX_T = SingleTarget ? 1u : kMaxTargets;
    const uint32_t n_t = SingleTarget ? 1u : qp.n_targets;
    float dots[MAX_T];
    #pragma unroll
    for (uint32_t t = 0; t < MAX_T; ++t) dots[t] = 0.0f;
    for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
        const float4 mv = mul4_ru(load_f4(nb_p, i4), load_f4(gn_p, i4));
        for (uint32_t t = 0; t < n_t; ++t)
            dots[t] = fma4_ru(mv, load_f4(batch_abs_f + t * np, i4), dots[t]);
    }
    __shared__ float smem[8];
    double max_pruned = 0.0;
    const uint16_t mask = screen_norm_dots<SingleTarget>(dots, target_cut_d, qp, smem, nullptr, max_pruned);
    if (threadIdx.x == 0) {
        if (mask) {
            if (surv_row_grp) surv_row_grp[append_group(surv_count, grp, qp)] = {slot, static_cast<uint32_t>(grp)};
            else alive_mb_out[atomicAdd(surv_count, 1u)] = slot;
        } else if (qp.single_mode) {
            atomic_max_double(omitted_d, max_pruned);
        }
    }
}

__device__ __forceinline__ void eval_leaf_box_f4(
    float4 s0, float4 s1, float4 s2, float4 s3, float4 pp,
    const float* lb, uint64_t np, uint64_t i4, float4& M, float4& W
) {
    const float4 b0 = load_f4(lb, i4), b1 = load_f4(lb + np, i4), b2 = load_f4(lb + 2 * np, i4),
                 b3 = load_f4(lb + 3 * np, i4), rm = load_f4(lb + 4 * np, i4);
    M = make_float4(
        fmaf(s3.x, b3.x, fmaf(s2.x, b2.x, fmaf(s1.x, b1.x, s0.x * b0.x))),
        fmaf(s3.y, b3.y, fmaf(s2.y, b2.y, fmaf(s1.y, b1.y, s0.y * b0.y))),
        fmaf(s3.z, b3.z, fmaf(s2.z, b2.z, fmaf(s1.z, b1.z, s0.z * b0.z))),
        fmaf(s3.w, b3.w, fmaf(s2.w, b2.w, fmaf(s1.w, b1.w, s0.w * b0.w))));
    W = mul4_ru(pp, rm);
}

// T4b-BLOCK (adaptive blockDim 32/64/128/256): 1 block per 4-letter tile.
template<bool SingleTarget>
__global__ void screen_first_letters_block_kernel(
    const uint32_t* __restrict__ row_to_slot, const uint32_t* __restrict__ slot_to_orig,
    const PairU32* __restrict__ group_tasks, uint64_t n_blocks_total, uint64_t m_alive,
    const float* __restrict__ norm_b_f, const float* __restrict__ h_err_f, const float* __restrict__ proj_b_f,
    const float* __restrict__ term_norms_f, const float* __restrict__ leaf_boxes_f,
    const float* __restrict__ batch_abs_f, const float* __restrict__ res_signed_f, const float* __restrict__ res_abs_f,
    const double* __restrict__ target_cut_d, GpuQueryParams qp,
    ContractTile* __restrict__ tiles_out, uint32_t* __restrict__ tile_counters, double* __restrict__ omitted_d
) {
    if (blockIdx.x >= n_blocks_total) return;
    uint32_t slot;
    uint64_t a0;
    if (group_tasks) {
        slot = group_tasks[blockIdx.x >> 1].first;
        a0 = static_cast<uint64_t>(group_tasks[blockIdx.x >> 1].second) * kGroupWidth + ((blockIdx.x & 1u) << 2);
        if (a0 >= qp.d) return;
    } else {
        const uint64_t n_a_blocks = (qp.d + 3) >> 2, row = blockIdx.x / n_a_blocks, ablk = blockIdx.x % n_a_blocks;
        if (row >= m_alive) return;
        slot = row_to_slot ? row_to_slot[row] : static_cast<uint32_t>(row);
        a0 = ablk << 2;
    }
    const uint32_t orig_mb = slot_to_orig ? slot_to_orig[slot] : slot;
    const uint32_t na = static_cast<uint32_t>((a0 + 4 <= qp.d) ? 4 : (qp.d - a0));
    const uint64_t np = qp.n_pad, n4 = np >> 2;
    const float* nb_p = norm_b_f + static_cast<uint64_t>(slot) * np;
    const float* he_p = h_err_f ? (h_err_f + static_cast<uint64_t>(slot) * np) : nullptr;

    constexpr uint32_t MAX_T = SingleTarget ? 1u : kMaxTargets;
    const uint32_t n_t = SingleTarget ? 1u : qp.n_targets;
    __shared__ float smem[8];
    __shared__ uint16_t s_tmask[4];
    __shared__ double s_nb_dot[4][MAX_T], s_he_dot[4][MAX_T], s_max_pruned;
    if (threadIdx.x == 0) {
        s_max_pruned = 0.0;
        for (uint32_t u = 0; u < 4; ++u) {
            s_tmask[u] = 0;
            for (uint32_t t = 0; t < n_t; ++t) s_he_dot[u][t] = 0.0;
        }
    }
    __syncthreads();

    // Pass 1: norm bound
    for (uint32_t u = 0; u < na; ++u) {
        const float* an = term_norms_f + (a0 + u) * np;
        float dots[MAX_T];
        #pragma unroll
        for (uint32_t t = 0; t < MAX_T; ++t) dots[t] = 0.0f;
        for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
            const float4 pn = mul4_ru(load_f4(nb_p, i4), load_f4(an, i4));
            for (uint32_t t = 0; t < n_t; ++t) dots[t] = fma4_ru(pn, load_f4(batch_abs_f + t * np, i4), dots[t]);
        }
        double local_p = 0.0;
        const uint16_t m = screen_norm_dots<SingleTarget, false, true>(dots, target_cut_d, qp, smem, s_nb_dot[u], local_p);
        if (threadIdx.x == 0) { s_tmask[u] = m; if (!m) s_max_pruned = fmax(s_max_pruned, local_p); }
    }
    __syncthreads();

    if (!(s_tmask[0] | s_tmask[1] | s_tmask[2] | s_tmask[3])) {
        if (threadIdx.x == 0 && qp.single_mode) atomic_max_double(omitted_d, s_max_pruned);
        return;
    }

    // Pass 2: 4-panel projected bound + lazy he_dot ONLY for survivors
    if (proj_b_f && leaf_boxes_f && qp.l >= 6 && qp.r_scale > 0.0) {
        const float* pb = proj_b_f + static_cast<uint64_t>(slot) * kLeafPlanes * np;
        const uint64_t s_per_thr = (qp.n + blockDim.x - 1) / blockDim.x;
        const double flt_pad = (static_cast<double>(s_per_thr + qp.l) + 64.0) * static_cast<double>(FLT_EPSILON)
                             + 64.0 * static_cast<double>(qp.n + 1) * DBL_EPSILON;
        const double c_tiny = 64.0 * static_cast<double>(qp.n + 1) * static_cast<double>(qp.l + 1) * qp.r_scale * static_cast<double>(FLT_MIN);
        const double r_scale_up = qp.r_scale * (1.0 + 4.0 * DBL_EPSILON);

        for (uint32_t u = 0; u < na; ++u) {
            const uint16_t mask = s_tmask[u];
            if (!mask) continue;
            const float* lb = leaf_boxes_f + (a0 + u) * kLeafPlanes * np;
            const float* an = term_norms_f + (a0 + u) * np;
            float cs[MAX_T], ws[MAX_T], hs[MAX_T];
            #pragma unroll
            for (uint32_t t = 0; t < MAX_T; ++t) cs[t] = ws[t] = hs[t] = 0.0f;
            for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
                float4 M, W;
                eval_leaf_box_f4(load_f4(pb, i4), load_f4(pb + np, i4), load_f4(pb + 2 * np, i4),
                                 load_f4(pb + 3 * np, i4), load_f4(pb + 4 * np, i4), lb, np, i4, M, W);
                const float4 ph = he_p ? mul4_ru(load_f4(he_p, i4), load_f4(an, i4)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (uint32_t t = 0; t < n_t; ++t) {
                    if (SingleTarget || (mask & (1u << t))) {
                        const float4 rs = load_f4(res_signed_f + t * np, i4), ra = load_f4(res_abs_f + t * np, i4);
                        cs[t] = fma4_rn(rs, M, cs[t]);
                        ws[t] = fma4_ru(ra, W, ws[t]);
                        if (he_p) hs[t] = fma4_ru(ph, ra, hs[t]);
                    }
                }
            }
            uint16_t new_mask = 0;
            double local_p = 0.0;
            for (uint32_t t = 0; t < n_t; ++t) {
                if (!SingleTarget && !(mask & (1u << t))) continue;
                if (reduce_proj_bound(cs[t], ws[t], hs[t], he_p != nullptr, s_nb_dot[u][t],
                                      flt_pad, c_tiny, r_scale_up, target_cut_d[t], qp, smem, &s_he_dot[u][t], local_p))
                    new_mask |= static_cast<uint16_t>(1u << t);
            }
            if (threadIdx.x == 0) { s_tmask[u] = new_mask; if (!new_mask) s_max_pruned = fmax(s_max_pruned, local_p); }
            __syncthreads();
        }
    } else if (he_p) {
        for (uint32_t u = 0; u < na; ++u) {
            const uint16_t mask = s_tmask[u];
            if (!mask) continue;
            const float* an = term_norms_f + (a0 + u) * np;
            float hs[MAX_T];
            #pragma unroll
            for (uint32_t t = 0; t < MAX_T; ++t) hs[t] = 0.0f;
            for (uint64_t i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
                const float4 ph = mul4_ru(load_f4(he_p, i4), load_f4(an, i4));
                for (uint32_t t = 0; t < n_t; ++t)
                    if (SingleTarget || (mask & (1u << t))) hs[t] = fma4_ru(ph, load_f4(batch_abs_f + t * np, i4), hs[t]);
            }
            for (uint32_t t = 0; t < n_t; ++t) {
                if (!SingleTarget && !(mask & (1u << t))) continue;
                const float bh = block_reduce_sum_f<true>(hs[t], smem);
                __syncthreads();
                if (threadIdx.x == 0) s_he_dot[u][t] = static_cast<double>(bh);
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
            for (uint32_t t = 0; t < n_t; ++t) {
                if (SingleTarget || (s_tmask[u] & (1u << t))) {
                    const double inv_m = 1.0 / qp.mul[t];
                    nb_e = fmax(nb_e, s_nb_dot[u][t] * inv_m);
                    he_e = fmax(he_e, s_he_dot[u][t] * inv_m);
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
// Shared Double-Buffered LDS.128 TN GEMM Core (Powers BOTH T4 & Fused T5!)
// =========================================================================

template<int BM, int BN, int BK, typename LoadStepFn, typename StoreOutFn>
__device__ __forceinline__ void gemm_tn_core(uint64_t M, uint64_t N, uint64_t total_steps, LoadStepFn load_step, StoreOutFn store_out) {
    static_assert(BK == 16 && ((BM == 16 && BN == 128) || (BM == 32 && BN == 128) || (BM == 64 && BN == 64)),
                  "Unsupported tile shape");
    constexpr int NA_LOAD = (BM == 64) ? 2 : 1, NB_LOAD = BN / 32;
    constexpr int RM_ROWS = (BM == 64) ? 8 : 4, RN_COLS = (BM == 32) ? 8 : 4;
    constexpr int RM_VEC = RM_ROWS / 4, RN_VEC = RN_COLS / 4;

    __shared__ __align__(16) float sA[2][BK][BM + 4];
    __shared__ __align__(16) float sB[2][BK][BN + 4];

    const uint64_t n0 = static_cast<uint64_t>(blockIdx.x) * BN, m0 = static_cast<uint64_t>(blockIdx.y) * BM;
    const uint32_t tid = threadIdx.x, k4 = tid & 3u, row_base = tid >> 2;
    const uint32_t tm = (BM == 16) ? (tid & 3u) : (tid & 7u), tn = (BM == 16) ? (tid >> 2) : (tid >> 3);

    float acc[RM_ROWS][RN_COLS];
    #pragma unroll
    for (int rm = 0; rm < RM_ROWS; ++rm)
        #pragma unroll
        for (int rn = 0; rn < RN_COLS; ++rn) acc[rm][rn] = 0.0f;

    auto store_smem = [&](uint32_t buf, const float4 pA[NA_LOAD], const float4 pB[NB_LOAD]) {
        #pragma unroll
        for (int s = 0; s < NA_LOAD; ++s) {
            const uint32_t rb = row_base + s * 32;
            if (rb < BM) {
                sA[buf][k4 * 4 + 0][rb] = pA[s].x; sA[buf][k4 * 4 + 1][rb] = pA[s].y;
                sA[buf][k4 * 4 + 2][rb] = pA[s].z; sA[buf][k4 * 4 + 3][rb] = pA[s].w;
            }
        }
        #pragma unroll
        for (int s = 0; s < NB_LOAD; ++s) {
            const uint32_t rb = row_base + s * 32;
            sB[buf][k4 * 4 + 0][rb] = pB[s].x; sB[buf][k4 * 4 + 1][rb] = pB[s].y;
            sB[buf][k4 * 4 + 2][rb] = pB[s].z; sB[buf][k4 * 4 + 3][rb] = pB[s].w;
        }
    };

    if (total_steps > 0) {
        float4 pA0[NA_LOAD], pB0[NB_LOAD];
        load_step(pA0, pB0);
        store_smem(0, pA0, pB0);
    }
    __syncthreads();

    uint32_t buf = 0;
    for (uint64_t step = 0; step < total_steps; ++step) {
        float4 pA_next[NA_LOAD], pB_next[NB_LOAD];
        if (step + 1 < total_steps) load_step(pA_next, pB_next);

        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float4 av[RM_VEC], bv[RN_VEC];
            #pragma unroll
            for (int r = 0; r < RM_VEC; ++r) av[r] = *reinterpret_cast<const float4*>(&sA[buf][kk][(tm + r * 8) * 4]);
            #pragma unroll
            for (int c = 0; c < RN_VEC; ++c) bv[c] = *reinterpret_cast<const float4*>(&sB[buf][kk][(tn + c * 16) * 4]);
            #pragma unroll
            for (int r = 0; r < RM_VEC; ++r) {
                const float a4[4] = {av[r].x, av[r].y, av[r].z, av[r].w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int rm = r * 4 + i;
                    #pragma unroll
                    for (int c = 0; c < RN_VEC; ++c) {
                        acc[rm][c * 4 + 0] = fmaf(a4[i], bv[c].x, acc[rm][c * 4 + 0]);
                        acc[rm][c * 4 + 1] = fmaf(a4[i], bv[c].y, acc[rm][c * 4 + 1]);
                        acc[rm][c * 4 + 2] = fmaf(a4[i], bv[c].z, acc[rm][c * 4 + 2]);
                        acc[rm][c * 4 + 3] = fmaf(a4[i], bv[c].w, acc[rm][c * 4 + 3]);
                    }
                }
            }
        }
        if (step + 1 < total_steps) {
            buf ^= 1u;
            store_smem(buf, pA_next, pB_next);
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
            if (gn < N) store_out(gm, gn, acc[rm][rn]);
        }
    }
}

template<int BM, int BN, int BK>
__global__ void gemm_tn_t4_f_kernel(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ Out_f,
    uint64_t M, uint64_t N, uint64_t K, uint64_t ldA, uint64_t ldB
) {
    constexpr int NA_LOAD = (BM == 64) ? 2 : 1, NB_LOAD = BN / 32;
    const uint64_t n0 = static_cast<uint64_t>(blockIdx.x) * BN, m0 = static_cast<uint64_t>(blockIdx.y) * BM;
    const uint32_t k4 = threadIdx.x & 3u, row_base = threadIdx.x >> 2;
    uint64_t cur_k0 = 0;
    gemm_tn_core<BM, BN, BK>(M, N, K / BK,
        [&](float4 pA[NA_LOAD], float4 pB[NB_LOAD]) {
            #pragma unroll
            for (int s = 0; s < NA_LOAD; ++s) {
                const uint32_t rb = row_base + s * 32;
                pA[s] = (rb < BM && m0 + rb < M) ? load_f4(A + (m0 + rb) * ldA + cur_k0, k4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            #pragma unroll
            for (int s = 0; s < NB_LOAD; ++s) {
                const uint64_t gn_ld = n0 + row_base + s * 32;
                pB[s] = (gn_ld < N) ? load_f4(B + gn_ld * ldB + cur_k0, k4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            cur_k0 += BK;
        },
        [&](uint64_t gm, uint64_t gn, float val) { Out_f[gn * M + gm] = val; });
}

template<int BM, int BN, int BK, bool IsQ2>
__global__ void gemm_tn_t5_fused_kernel(
    const float* __restrict__ C_slab, const float* __restrict__ inc_f, const float* __restrict__ tail_inc_f,
    const float* __restrict__ I_f, const float* __restrict__ J_f,
    const PairU32* __restrict__ surv_mb, const uint32_t* __restrict__ dense_mb, double* __restrict__ Out_d,
    uint64_t M, uint64_t N, uint64_t d_act, uint64_t b_start, uint64_t n_tile, uint64_t n_pad, uint64_t l
) {
    constexpr int NA_LOAD = (BM == 64) ? 2 : 1, NB_LOAD = BN / 32;
    const uint64_t batch = blockIdx.z, n0 = static_cast<uint64_t>(blockIdx.x) * BN, m0 = static_cast<uint64_t>(blockIdx.y) * BM;
    const uint32_t k4 = threadIdx.x & 3u, row_base = threadIdx.x >> 2;
    const uint64_t K = l * n_tile, t4 = n_tile >> 2, n_pad4 = n_pad >> 2, l_n_pad = l * n_pad;
    const uint64_t gi4_batch = (b_start + batch) * t4;
    const float* A_b = C_slab + batch * M * K;

    uint32_t b_m[NB_LOAD], b_b[NB_LOAD];
    #pragma unroll
    for (int s = 0; s < NB_LOAD; ++s) {
        const uint64_t gn_ld = n0 + row_base + s * 32;
        if (gn_ld < N) {
            const uint32_t orig_mb = dense_mb[gn_ld];
            if constexpr (IsQ2) { const PairU32 mb = surv_mb[orig_mb]; b_m[s] = mb.first; b_b[s] = mb.second; }
            else { b_m[s] = orig_mb; b_b[s] = 0u; }
        } else {
            b_m[s] = b_b[s] = 0u;
        }
    }

    uint64_t cur_j = 0, cur_li4 = 0, cur_k0 = 0;
    gemm_tn_core<BM, BN, BK>(M, N, l * (t4 >> 2),
        [&](float4 pA[NA_LOAD], float4 pB[NB_LOAD]) {
            #pragma unroll
            for (int s = 0; s < NA_LOAD; ++s) {
                const uint32_t rb = row_base + s * 32;
                pA[s] = (rb < BM && m0 + rb < M) ? load_f4(A_b + (m0 + rb) * K + cur_k0, k4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            const uint64_t gi4 = gi4_batch + cur_li4 + k4, off_j = cur_j * n_pad;
            const bool valid_gi = (gi4 < n_pad4);
            #pragma unroll
            for (int s = 0; s < NB_LOAD; ++s) {
                const uint64_t gn_ld = n0 + row_base + s * 32;
                if (gn_ld < N && valid_gi) {
                    if constexpr (IsQ2) {
                        const uint64_t boff = static_cast<uint64_t>(b_b[s]) * l_n_pad + off_j;
                        const float4 st = load_f4(inc_f + boff, gi4), tv = load_f4(tail_inc_f + boff, gi4);
                        if (I_f) {
                            const uint64_t moff = static_cast<uint64_t>(b_m[s]) * l_n_pad + off_j;
                            const float4 iv = load_f4(I_f + moff, gi4), lv = load_f4(J_f + moff, gi4);
                            pB[s] = make_float4(fmaf(iv.x, tv.x, -lv.x * st.x), fmaf(iv.y, tv.y, -lv.y * st.y),
                                                fmaf(iv.z, tv.z, -lv.z * st.z), fmaf(iv.w, tv.w, -lv.w * st.w));
                        } else {
                            pB[s] = make_float4(fmaf(1.0f, tv.x, -0.5f * st.x), fmaf(1.0f, tv.y, -0.5f * st.y),
                                                fmaf(1.0f, tv.z, -0.5f * st.z), fmaf(1.0f, tv.w, -0.5f * st.w));
                        }
                    } else {
                        pB[s] = load_f4(I_f + static_cast<uint64_t>(b_m[s]) * l_n_pad + off_j, gi4);
                    }
                } else {
                    pB[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            cur_k0 += BK;
            cur_li4 += 4;
            if (cur_li4 == t4) { cur_li4 = 0; ++cur_j; }
        },
        [&](uint64_t gm, uint64_t gn, float val) {
            const uint64_t out_idx = ((gm / d_act) * N + gn) * d_act + (gm % d_act);
            if (gridDim.z > 1) atomicAdd(&Out_d[out_idx], static_cast<double>(val));
            else Out_d[out_idx] += static_cast<double>(val);
        });
}

// =========================================================================
// GEMM-Accelerated T4 & T5 Contraction Helpers
// =========================================================================

__global__ void prepare_t4_gemm_weights_kernel(
    const float* __restrict__ term_norms_f, const float* __restrict__ leaf_boxes_f,
    const float* __restrict__ batch_abs_f, const float* __restrict__ res_signed_f, const float* __restrict__ res_abs_f,
    float* __restrict__ w_norm_f, float* __restrict__ w_he_f, float* __restrict__ w_bm_f, float* __restrict__ w_rem_f,
    uint64_t d, uint32_t n_targets, uint64_t n_pad
) {
    const uint64_t i4 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x, a = blockIdx.y;
    if (i4 >= (n_pad >> 2) || a >= d) return;

    const float4 tn = load_f4(term_norms_f + a * n_pad, i4);
    float4 lb[5];
    if (w_bm_f && leaf_boxes_f) {
        const float* src = leaf_boxes_f + a * kLeafPlanes * n_pad;
        #pragma unroll
        for (uint32_t p = 0; p < 5; ++p) lb[p] = load_f4(src + p * n_pad, i4);
    }
    for (uint32_t t = 0; t < n_targets; ++t) {
        const uint64_t m_idx = static_cast<uint64_t>(t) * d + a;
        const float4 ba = load_f4(batch_abs_f + t * n_pad, i4), ra = load_f4(res_abs_f + t * n_pad, i4);
        store_f4(w_norm_f + m_idx * n_pad, i4, mul4_ru(ba, tn));
        store_f4(w_he_f + m_idx * n_pad, i4, mul4_ru(ra, tn));
        if (w_bm_f && leaf_boxes_f) {
            const float4 rs = load_f4(res_signed_f + t * n_pad, i4);
            float* dst_bm = w_bm_f + m_idx * 4 * n_pad;
            #pragma unroll
            for (uint32_t p = 0; p < 4; ++p)
                store_f4(dst_bm + p * n_pad, i4, make_float4(rs.x * lb[p].x, rs.y * lb[p].y, rs.z * lb[p].z, rs.w * lb[p].w));
            store_f4(w_rem_f + m_idx * n_pad, i4, mul4_ru(ra, lb[4]));
        }
    }
}

__global__ void compact_mb_rows_kernel(
    const uint32_t* __restrict__ alive_mb, const float* __restrict__ norm_in,
    const float* __restrict__ he_in, const float* __restrict__ proj_in,
    float* __restrict__ norm_out, float* __restrict__ he_out, float* __restrict__ proj_out,
    uint64_t m_alive, uint64_t n_pad
) {
    const uint64_t i4 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x, s = blockIdx.y;
    if (i4 >= (n_pad >> 2) || s >= m_alive) return;
    const uint64_t src = alive_mb[s];
    store_f4(norm_out + s * n_pad, i4, load_f4(norm_in + src * n_pad, i4));
    if (he_in && he_out) store_f4(he_out + s * n_pad, i4, load_f4(he_in + src * n_pad, i4));
    if (proj_in && proj_out) {
        #pragma unroll
        for (uint32_t p = 0; p < kLeafPlanes; ++p)
            store_f4(proj_out + (s * kLeafPlanes + p) * n_pad, i4, load_f4(proj_in + (src * kLeafPlanes + p) * n_pad, i4));
    }
}

__global__ void emit_gemm_t4_tiles_kernel(
    const uint32_t* __restrict__ slot_to_orig, const float* __restrict__ Bdot,
    const float* __restrict__ Bcs, const float* __restrict__ Bws, const float* __restrict__ Bhs,
    const double* __restrict__ target_cut_d, uint64_t m_alive,
    double nn_pad_t4, double nn_tiny_t4, double flt_pad_gemm_t4, double c_tiny, GpuQueryParams qp,
    ContractTile* __restrict__ tiles_out, uint32_t* __restrict__ tile_counters, double* __restrict__ omitted_d
) {
    const uint64_t n_a_blocks = (qp.d + 3) >> 2, tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= m_alive * n_a_blocks) return;

    const uint64_t slot = tid / n_a_blocks, a0 = (tid % n_a_blocks) << 2;
    const uint32_t na = static_cast<uint32_t>((a0 + 4 <= qp.d) ? 4 : (qp.d - a0));
    const uint64_t row_off = slot * static_cast<uint64_t>(qp.n_targets) * qp.d;
    const bool do_proj = (Bcs != nullptr && Bws != nullptr && qp.r_scale > 0.0);
    const double r_scale_up = qp.r_scale * (1.0 + 4.0 * DBL_EPSILON);

    ContractTile tile{};
    tile.mb_idx = slot_to_orig ? slot_to_orig[slot] : static_cast<uint32_t>(slot);
    uint16_t cnt = 0;
    double max_pruned = 0.0;

    for (uint32_t u = 0; u < na; ++u) {
        const uint64_t a = a0 + u;
        uint16_t mask = 0;
        double nb_e = 0.0, he_e = 0.0, local_p = 0.0;
        for (uint32_t t = 0; t < qp.n_targets; ++t) {
            const uint64_t idx = row_off + static_cast<uint64_t>(t) * qp.d + a;
            const double bdot = static_cast<double>(Bdot[idx]) * nn_pad_t4 + nn_tiny_t4;
            const double bnd1 = (bdot + qp.tiny) * qp.scale_q + qp.slack;
            if (isfinite(bnd1) && (bnd1 < target_cut_d[t])) { local_p = fmax(local_p, bnd1); continue; }
            const double bhs = Bhs ? ((static_cast<double>(Bhs[idx]) * nn_pad_t4 + nn_tiny_t4) * r_scale_up) : 0.0;
            if (do_proj) {
                const double bws = static_cast<double>(Bws[idx]) * nn_pad_t4 + nn_tiny_t4;
                const double val = (fabs(static_cast<double>(Bcs[idx])) + bws) * qp.r_scale + flt_pad_gemm_t4 * bdot + bhs + c_tiny;
                const double bnd2 = (val + qp.tiny) * qp.scale_q + qp.slack;
                if (isfinite(bnd2) && (bnd2 < target_cut_d[t])) { local_p = fmax(local_p, bnd2); continue; }
            }
            mask |= static_cast<uint16_t>(1u << t);
            const double inv_m = 1.0 / qp.mul[t];
            nb_e = fmax(nb_e, bdot * inv_m);
            he_e = fmax(he_e, bhs * inv_m);
        }
        if (mask) {
            tile.a[cnt] = static_cast<uint16_t>(a); tile.t_mask[cnt] = mask;
            tile.nb_env[cnt] = __double2float_ru(nb_e); tile.he_env[cnt] = __double2float_ru(he_e);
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

__global__ void compact_contract_tiles_kernel(
    const ContractTile* __restrict__ tiles, uint64_t n_tiles,
    uint32_t* __restrict__ mb_seen, uint32_t* __restrict__ a_seen,
    uint32_t* __restrict__ mb_to_dense, uint32_t* __restrict__ a_to_dense,
    uint32_t* __restrict__ dense_mb, uint32_t* __restrict__ dense_a, uint32_t* __restrict__ counts
) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= n_tiles) return;
    const ContractTile tile = tiles[tid];
    const uint32_t mb = tile.mb_idx;
    if (atomicCAS(&mb_seen[mb], 0u, 1u) == 0u) {
        const uint32_t id = atomicAdd(&counts[0], 1u);
        dense_mb[id] = mb; mb_to_dense[mb] = id;
    }
    for (uint32_t u = 0; u < tile.cnt; ++u) {
        const uint32_t a = tile.a[u];
        if (atomicCAS(&a_seen[a], 0u, 1u) == 0u) {
            const uint32_t aid = atomicAdd(&counts[1], 1u);
            dense_a[aid] = a; a_to_dense[a] = aid;
        }
    }
}

__global__ void build_C_slab_kernel(
    const float* __restrict__ inc_f, const float* __restrict__ res_signed_f,
    const uint32_t* __restrict__ dense_a, float* __restrict__ C_slab,
    uint64_t d_act, uint32_t n_targets, uint64_t b_start, uint64_t B_slab,
    uint64_t n_tile, uint64_t n, uint64_t n_pad, uint64_t l
) {
    const uint64_t t4 = n_tile >> 2, M_tot = static_cast<uint64_t>(n_targets) * d_act;
    const uint64_t id = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= B_slab * M_tot * t4) return;

    const uint64_t li4 = id % t4, bm = id / t4, b_loc = bm / M_tot, m_idx = bm % M_tot;
    const uint64_t t = m_idx / d_act, a_d = m_idx % d_act, gi4 = (b_start + b_loc) * t4 + li4;
    float* dst = C_slab + (b_loc * M_tot + m_idx) * (l * n_tile);
    if ((gi4 << 2) >= n) {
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

// Unified T5 hit checker for both GEMM slabs (mb_to_dense != nullptr) and split-Y sparse tile dots.
template<bool IsQ2>
__global__ void check_contract_dots_kernel(
    const ContractTile* __restrict__ tiles, uint64_t n_tiles, const PairU32* __restrict__ surv_mb,
    const uint32_t* __restrict__ mb_to_dense, const uint32_t* __restrict__ a_to_dense,
    const double* __restrict__ dots_d, const double* __restrict__ target_raw_cut_d,
    uint64_t m_start, uint64_t m_slab, uint64_t d_act, double pad_err, GpuQueryParams qp,
    HitTriple* __restrict__ hits_out, uint32_t* __restrict__ hit_count, double* __restrict__ omitted_d
) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= n_tiles) return;
    const ContractTile tile = tiles[tid];
    uint64_t r_loc = 0, t_stride = 0;
    if (mb_to_dense) {
        const uint32_t r = mb_to_dense[tile.mb_idx];
        if (r < m_start || r >= m_start + m_slab) return;
        r_loc = r - m_start;
        t_stride = m_slab * d_act;
    }

    double max_om = 0.0;
    for (uint32_t u = 0; u < tile.cnt; ++u) {
        const uint64_t a_d = a_to_dense ? a_to_dense[tile.a[u]] : 0;
        const double err_base = pad_err * static_cast<double>(tile.nb_env[u]) + static_cast<double>(tile.he_env[u]);
        bool is_hit = false;
        for (uint32_t t = 0; t < qp.n_targets; ++t) {
            if (!(tile.t_mask[u] & (1u << t))) continue;
            const double sum = mb_to_dense
                ? (dots_d[static_cast<uint64_t>(t) * t_stride + r_loc * d_act + a_d] * (qp.r_scale / qp.mul[t]))
                : dots_d[(tid * 4 + u) * qp.n_targets + t];
            const double upper = nextafter_up_d((fabs(sum) + err_base + qp.tiny_f[t]) * qp.score_scale);
            if (!isfinite(upper) || (qp.single_mode ? !(upper < target_raw_cut_d[t]) : (upper >= target_raw_cut_d[t])))
                is_hit = true;
            else if (qp.single_mode) max_om = fmax(max_om, upper);
        }
        if (is_hit) emit_contract_hit<IsQ2>(tile, u, surv_mb, hits_out, hit_count);
    }
    if (qp.single_mode && max_om > 0.0) atomic_max_double(omitted_d, max_om);
}

// T5 Sparse On-the-Fly Contraction Kernel (ZERO H_f DRAM; always feeds check_contract_dots_kernel).
template<bool IsQ2>
__global__ void contract_tiles_onthefly_kernel(
    const ContractTile* __restrict__ tiles, uint64_t n_tiles, const PairU32* __restrict__ surv_mb,
    const float* __restrict__ I_f, const float* __restrict__ J_f, const float* __restrict__ inc_f,
    const double* __restrict__ res_d, GpuQueryParams qp, double* __restrict__ tile_dots_d
) {
    const uint64_t tid = blockIdx.x;
    if (tid >= n_tiles) return;
    const ContractTile tile = tiles[tid];
    const uint32_t cnt = tile.cnt, warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint64_t l = qp.l, n_pad = qp.n_pad;

    const float *inc_b = nullptr, *I_m = nullptr, *J_m = nullptr;
    if constexpr (IsQ2) {
        const PairU32 mb = surv_mb[tile.mb_idx];
        inc_b = inc_f + static_cast<uint64_t>(mb.second) * l * n_pad;
        if (I_f) { I_m = I_f + static_cast<uint64_t>(mb.first) * l * n_pad; J_m = J_f + static_cast<uint64_t>(mb.first) * l * n_pad; }
    } else {
        I_m = I_f + static_cast<uint64_t>(tile.mb_idx) * l * n_pad;
    }
    const float* cp[4] = {
        inc_f + static_cast<uint64_t>(tile.a[0]) * l * n_pad,
        inc_f + static_cast<uint64_t>(cnt > 1 ? tile.a[1] : tile.a[0]) * l * n_pad,
        inc_f + static_cast<uint64_t>(cnt > 2 ? tile.a[2] : tile.a[0]) * l * n_pad,
        inc_f + static_cast<uint64_t>(cnt > 3 ? tile.a[3] : tile.a[0]) * l * n_pad
    };

    const uint16_t t_union = tile.t_mask[0] | (cnt > 1 ? tile.t_mask[1] : 0) | (cnt > 2 ? tile.t_mask[2] : 0) | (cnt > 3 ? tile.t_mask[3] : 0);
    __shared__ double smem_warp[8][kMaxTargets * 4];
    for (uint32_t s = threadIdx.x; s < 8 * qp.n_targets * 4; s += blockDim.x)
        smem_warp[s / (qp.n_targets * 4)][s % (qp.n_targets * 4)] = 0.0;
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.y;
    for (uint64_t i0 = static_cast<uint64_t>(blockIdx.y) * blockDim.x; i0 < qp.n; i0 += stride) {
        const uint64_t i = i0 + threadIdx.x;
        float v[4] = {};
        if (i < qp.n) {
            if constexpr (IsQ2) {
                float tv = 0.0f;
                for (uint64_t j = l; j-- > 0;) {
                    const uint64_t off = j * n_pad + i;
                    const float st = inc_b[off];
                    tv += st;
                    const float h = I_m ? fmaf(I_m[off], tv, -J_m[off] * st) : fmaf(1.0f, tv, -0.5f * st);
                    #pragma unroll
                    for (uint32_t u = 0; u < 4; ++u) if (u < cnt) v[u] = fmaf(h, cp[u][off], v[u]);
                }
            } else {
                for (uint64_t j = 0; j < l; ++j) {
                    const uint64_t off = j * n_pad + i;
                    const float h = I_m[off];
                    #pragma unroll
                    for (uint32_t u = 0; u < 4; ++u) if (u < cnt) v[u] = fmaf(h, cp[u][off], v[u]);
                }
            }
        }
        for (uint32_t t = 0; t < qp.n_targets; ++t) {
            if (!(t_union & (1u << t))) continue;
            const double rt = (i < qp.n) ? res_d[t * n_pad + i] : 0.0;
            for (uint32_t u = 0; u < cnt; ++u) {
                const double wu = warp_reduce_sum_d(static_cast<double>(v[u]) * rt);
                if (lane == 0) smem_warp[warp][t * 4 + u] += wu;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const uint32_t n_warps = blockDim.x >> 5;
        for (uint32_t u = 0; u < cnt; ++u) {
            for (uint32_t t = 0; t < qp.n_targets; ++t) {
                if (!(tile.t_mask[u] & (1u << t))) continue;
                double sum = 0.0;
                for (uint32_t w = 0; w < n_warps; ++w) sum += smem_warp[w][t * 4 + u];
                double* dst = &tile_dots_d[(tid * 4 + u) * qp.n_targets + t];
                if (gridDim.y > 1) atomicAdd(dst, sum);
                else *dst = sum;
            }
        }
    }
}

// =========================================================================
// Exact FP64 Word Evaluation, Scoring, Probing & Prediction Kernels
// =========================================================================

__global__ void eval_words_horner_d_kernel(
    const double* __restrict__ inc_d, const uint64_t* __restrict__ letters, const uint64_t* __restrict__ offsets,
    const double* __restrict__ inv_weights, const double* __restrict__ weights, double* __restrict__ out_cols_d,
    uint64_t n_words, uint64_t n, uint64_t n_pad, uint64_t l, bool scale_by_factorial
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x, h = cuda_batch_index();
    if (i >= n_pad || h >= n_words) return;
    if (i >= n || l == 0) { out_cols_d[h * n_pad + i] = 0.0; return; }

    const uint64_t off0 = offsets[h], deg = offsets[h + 1] - off0;
    uint64_t w[16];
    for (uint64_t a = 0; a < deg; ++a) w[a] = letters[off0 + a];
    double sig[17];
    sig[0] = 1.0;
    for (uint64_t e = 1; e <= deg; ++e) sig[e] = 0.0;

    for (uint64_t j = 0; j < l; ++j) {
        double steps[16];
        for (uint64_t a = 0; a < deg; ++a) steps[a] = inc_d[(w[a] * l + j) * n_pad + i];
        for (uint64_t end = deg; end > 0; --end) {
            double prod = 1.0, val = sig[end];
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
    const double* __restrict__ inc_d, const uint64_t* __restrict__ letters, const uint64_t* __restrict__ offsets,
    const double* __restrict__ inv_weights, const double* __restrict__ weights,
    double* __restrict__ scratch_d, double* __restrict__ out_cols_d,
    uint64_t n_words, uint64_t max_deg, uint64_t n, uint64_t n_pad, uint64_t l, bool scale_by_factorial
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x, h = cuda_batch_index();
    if (i >= n_pad || h >= n_words) return;
    if (i >= n || l == 0) { out_cols_d[h * n_pad + i] = 0.0; return; }

    const uint64_t off0 = offsets[h], deg = offsets[h + 1] - off0;
    double* sig_base = scratch_d + (h * (max_deg + 1)) * n_pad + i;
    sig_base[0] = 1.0;
    for (uint64_t e = 1; e <= deg; ++e) sig_base[e * n_pad] = 0.0;

    for (uint64_t j = 0; j < l; ++j) {
        for (uint64_t end = deg; end > 0; --end) {
            double prod = 1.0, val = sig_base[end * n_pad];
            for (uint64_t cut = end; cut-- > 0;) {
                prod *= inc_d[(letters[off0 + cut] * l + j) * n_pad + i];
                val += (prod * inv_weights[end - cut]) * sig_base[cut * n_pad];
            }
            sig_base[end * n_pad] = val;
        }
    }
    out_cols_d[h * n_pad + i] = sig_base[deg * n_pad] * (scale_by_factorial ? weights[deg] : 1.0);
}

__global__ void score_columns_exact_d_kernel(
    const double* __restrict__ cols_d, const double* __restrict__ res_d, double* __restrict__ dots_out,
    uint64_t n_cols, uint32_t n_targets, uint64_t n, uint64_t n_pad
) {
    const uint64_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (h >= n_cols || t >= n_targets) return;
    const double* col = cols_d + h * n_pad;
    const double* res = res_d + static_cast<uint64_t>(t) * n_pad;
    double sum = 0.0, err = 0.0;
    for (uint64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const double prod = col[i] * res[i], next = sum + prod;
        err += (fabs(sum) >= fabs(prod)) ? ((sum - next) + prod) : ((prod - next) + sum);
        sum = next;
    }
    __shared__ double smem[8];
    const double total = block_reduce_sum_d(sum + err, smem);
    if (threadIdx.x == 0) dots_out[h * n_targets + t] = total;
}

__global__ void score_and_filter_cols_d_kernel(
    const double* __restrict__ cols_d, const double* __restrict__ res_d, const double* __restrict__ target_raw_cut_d,
    double score_scale, uint64_t n_cols, uint32_t n_targets, uint64_t n, uint64_t n_pad, bool single_mode,
    uint32_t* __restrict__ hit_indices, uint32_t* __restrict__ hit_count, double* __restrict__ omitted_d
) {
    const uint64_t c = blockIdx.x;
    if (c >= n_cols) return;
    const double* col = cols_d + c * n_pad;
    double sums[kMaxTargets] = {}, errs[kMaxTargets] = {};
    for (uint64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const double cv = col[i];
        for (uint32_t t = 0; t < n_targets; ++t) {
            const double prod = cv * res_d[static_cast<uint64_t>(t) * n_pad + i], next = sums[t] + prod;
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
        if (is_hit) hit_indices[atomicAdd(hit_count, 1u)] = static_cast<uint32_t>(c);
        else if (single_mode && max_om > 0.0) atomic_max_double(omitted_d, max_om);
    }
}

__global__ void probe_endpoint_powers_kernel(
    const double* __restrict__ endpoints, const double* __restrict__ res_d, double* __restrict__ out_scores,
    uint64_t probe_d, uint64_t m, double inv_m_fact, double scale_1, double scale_m,
    uint64_t n_t, uint64_t n, uint64_t n_pad, bool exact_deg
) {
    const uint64_t a = blockIdx.x, t = blockIdx.y;
    if (a >= probe_d || t >= n_t) return;
    const double* ep = endpoints + a * n_pad;
    const double* res = res_d + t * n_pad;
    double s1 = 0.0, sm = 0.0;
    for (uint64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const double e = ep[i], r = res[i];
        if (!exact_deg || m == 1) s1 += e * r;
        if (m > 1) {
            double p = 1.0, base = e;
            for (uint64_t k = m; k; k >>= 1) {
                if (k & 1ull) p *= base;
                if (k > 1) base *= base;
            }
            sm += (p * inv_m_fact) * r;
        }
    }
    __shared__ double smem[8];
    const double b1 = block_reduce_sum_d(s1, smem); __syncthreads();
    const double bm = block_reduce_sum_d(sm, smem);
    if (threadIdx.x == 0) {
        out_scores[(a * 2 + 0) * n_t + t] = (!exact_deg || m == 1) ? (fabs(b1) * scale_1) : 0.0;
        out_scores[(a * 2 + 1) * n_t + t] = (m > 1) ? (fabs(bm) * scale_m) : 0.0;
    }
}

template<typename T>
__global__ void cast_or_check_finite_kernel(const T* src, double* dst, uint64_t count, int* err_code) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const double v = static_cast<double>(src[idx]);
    if (!isfinite(v)) atomicMin(err_code, 1);
    if (dst) dst[idx] = v;
}

template<typename T>
__global__ void broadcast_intercept_kernel(const T* intercept, T* output, uint64_t n, uint64_t targets) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n * targets) output[idx] = intercept[idx % targets];
}

template<typename T>
__global__ void predict_linear_combine_kernel(
    const double* __restrict__ phi_d, const double* __restrict__ coef_d, const double* __restrict__ intercept_d,
    T* __restrict__ output, uint64_t cnt, uint64_t cnt_pad, uint64_t words, uint64_t targets, int* __restrict__ err_code
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= cnt || t >= targets) return;
    double acc = intercept_d[t];
    for (uint64_t w = 0; w < words; ++w) acc = fma(phi_d[w * cnt_pad + i], coef_d[w * targets + t], acc);
    const T out_v = static_cast<T>(acc);
    if (!isfinite(static_cast<double>(out_v))) atomicMin(err_code, 1);
    output[i * targets + t] = out_v;
}

} // namespace cusig_lasso
