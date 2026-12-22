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

#include "cache_lifecycle/cu_workspace_pool.h"

#include <utility>

namespace cuda_horner {

inline DeviceWorkspacePool<std::unique_ptr<CudaBatchWorkspace<std::byte>>>& signature_horner_workspaces() {
	static DeviceWorkspacePool<std::unique_ptr<CudaBatchWorkspace<std::byte>>> workspaces;
	return workspaces;
}

__host__ __device__ constexpr uint64_t power(int dimension, int level) {
	uint64_t result = 1;
	for (int i = 0; i < level; ++i) result *= static_cast<uint64_t>(dimension);
	return result;
}

template<int N, typename Fn, int... Is>
__device__ __forceinline__ void static_for_impl(Fn&& fn, std::integer_sequence<int, Is...>) {
	(fn.template operator()<Is>(), ...);
}

template<int N, typename Fn>
__device__ __forceinline__ void static_for(Fn&& fn) {
	static_for_impl<N>(std::forward<Fn>(fn), std::make_integer_sequence<int, N>{});
}

inline std::byte* acquire_sig_workspace_(
	std::unique_ptr<CudaBatchWorkspace<std::byte>>& buffer,
	size_t needed_bytes,
	const char* op_name
) {
	const size_t allocated = buffer ? buffer->capacity() * buffer->row_elements() : 0;
	if (needed_bytes > allocated) {
		buffer.reset();
		buffer = std::make_unique<CudaBatchWorkspace<std::byte>>(1, needed_bytes, op_name);
	}
	return buffer->get();
}

// =========================================================================
// 1. Register-Tiled Degree-2 Forward & Backward
// =========================================================================

template<typename T, int TM, int TN, int TK, int BM, int BN>
__global__ void deg2_fwd_tiled_kernel(
	const T* __restrict__ path,
	T* __restrict__ out,
	int t_dim,
	int t_steps,
	uint64_t sig_stride,
	SignaturePath<T> input,
	bool scalar_term,
	uint64_t batch_offset,
	uint64_t count
) {
	const uint64_t local_b = cuda_batch_index();
	if (local_b >= count) return;
	const uint64_t b = batch_offset + local_b;
	const T* bp = path + b * input.stride;
	T* bo = out + b * sig_stride;

	const int tiles_j = (t_dim + TN - 1) / TN;
	const int ti = static_cast<int>(blockIdx.x) / tiles_j;
	const int tj = static_cast<int>(blockIdx.x) - ti * tiles_j;
	const int i0 = ti * TM;
	const int j0 = tj * TN;
	const bool plain = !input.time_aug && !input.lead_lag;

	constexpr int NTHREADS = BM * BN;
	constexpr int RM = TM / BM;
	constexpr int RN = TN / BN;
	const int ty = threadIdx.x / BN;
	const int tx = threadIdx.x - ty * BN;

	__shared__ T sm_x0_i[TM];
	__shared__ T sm_mid[TK][TM + 1];
	__shared__ T sm_dz[TK][TN + 1];

	for (int i = threadIdx.x; i < TM; i += NTHREADS) {
		if (i0 + i < t_dim)
			sm_x0_i[i] = plain ? bp[i0 + i] : input.at(bp, 0, i0 + i);
		else
			sm_x0_i[i] = T(0);
	}

	if (blockIdx.x == 0) {
		if (scalar_term && threadIdx.x == 0) bo[0] = T(1);
		const int sc = scalar_term ? 1 : 0;
		for (int c = threadIdx.x; c < t_dim; c += NTHREADS) {
			bo[sc + c] = plain
				? (bp[static_cast<uint64_t>(t_steps) * t_dim + c] - bp[c])
				: (input.at(bp, t_steps, c) - input.at(bp, 0, c));
		}
	}
	__syncthreads();

	T acc[RM][RN];
	#pragma unroll
	for (int r = 0; r < RM; ++r)
		#pragma unroll
		for (int c = 0; c < RN; ++c) acc[r][c] = T(0);

	for (int t0 = 0; t0 < t_steps; t0 += TK) {
		const int tlen = min(TK, t_steps - t0);
		if (plain) {
			for (int idx = threadIdx.x; idx < tlen * TM; idx += NTHREADS) {
				const int tk = idx / TM, ii = idx - tk * TM, gi = i0 + ii;
				if (gi < t_dim) {
					const uint64_t p = static_cast<uint64_t>(t0 + tk) * t_dim + gi;
					sm_mid[tk][ii] = T(0.5) * (bp[p] + bp[p + t_dim]) - sm_x0_i[ii];
				} else {
					sm_mid[tk][ii] = T(0);
				}
			}
			for (int idx = threadIdx.x; idx < tlen * TN; idx += NTHREADS) {
				const int tk = idx / TN, jj = idx - tk * TN, gj = j0 + jj;
				if (gj < t_dim) {
					const uint64_t p = static_cast<uint64_t>(t0 + tk) * t_dim + gj;
					sm_dz[tk][jj] = bp[p + t_dim] - bp[p];
				} else {
					sm_dz[tk][jj] = T(0);
				}
			}
		} else {
			for (int idx = threadIdx.x; idx < tlen * TM; idx += NTHREADS) {
				const int tk = idx / TM, ii = idx - tk * TM, gi = i0 + ii;
				sm_mid[tk][ii] = (gi < t_dim)
					? (T(0.5) * (input.at(bp, t0 + tk, gi) + input.at(bp, t0 + tk + 1, gi)) - sm_x0_i[ii])
					: T(0);
			}
			for (int idx = threadIdx.x; idx < tlen * TN; idx += NTHREADS) {
				const int tk = idx / TN, jj = idx - tk * TN, gj = j0 + jj;
				sm_dz[tk][jj] = (gj < t_dim)
					? input.template increment<false>(nullptr, bp, t0 + tk, gj)
					: T(0);
			}
		}
		__syncthreads();

		for (int tk = 0; tk < tlen; ++tk) {
			T a_reg[RM], b_reg[RN];
			#pragma unroll
			for (int r = 0; r < RM; ++r) a_reg[r] = sm_mid[tk][ty + r * BM];
			#pragma unroll
			for (int c = 0; c < RN; ++c) b_reg[c] = sm_dz[tk][tx + c * BN];
			#pragma unroll
			for (int r = 0; r < RM; ++r)
				#pragma unroll
				for (int c = 0; c < RN; ++c)
					acc[r][c] = fma(a_reg[r], b_reg[c], acc[r][c]);
		}
		__syncthreads();
	}

	T* l2 = bo + (scalar_term ? 1 : 0) + t_dim;
	#pragma unroll
	for (int r = 0; r < RM; ++r) {
		const int gi = i0 + ty + r * BM;
		if (gi < t_dim) {
			#pragma unroll
			for (int c = 0; c < RN; ++c) {
				const int gj = j0 + tx + c * BN;
				if (gj < t_dim) l2[static_cast<uint64_t>(gi) * t_dim + gj] = acc[r][c];
			}
		}
	}
}

template<typename T, int TM, int TN, int TK, int BM, int BN>
__global__ void deg2_bwd_tiled_kernel(
	const T* __restrict__ path,
	const T* __restrict__ seeds,
	T* __restrict__ out,
	int t_dim,
	int out_dim,
	int t_length,
	uint64_t sig_stride,
	SignaturePath<T> input,
	bool scalar_term,
	uint64_t batch_offset,
	uint64_t count
) {
	const uint64_t local_b = cuda_batch_index();
	if (local_b >= count) return;
	const uint64_t b = batch_offset + local_b;
	const T* bp = path + b * input.stride;
	const T* s1 = seeds + b * sig_stride + (scalar_term ? 1 : 0);
	const T* s2 = s1 + t_dim;
	T* bo = out + (input.lead_lag ? local_b : b) * static_cast<uint64_t>(t_length) * out_dim;

	const int tiles_j = (out_dim + TN - 1) / TN;
	const int tp = static_cast<int>(blockIdx.x) / tiles_j;
	const int tj = static_cast<int>(blockIdx.x) - tp * tiles_j;
	const int p0 = tp * TM;
	const int j0 = tj * TN;
	const bool plain = !input.time_aug && !input.lead_lag;

	constexpr int NTHREADS = BM * BN;
	constexpr int RM = TM / BM;
	constexpr int RN = TN / BN;
	const int ty = threadIdx.x / BN;
	const int tx = threadIdx.x - ty * BN;

	__shared__ T sm_span[TM][TK + 1];
	__shared__ T sm_skew[TK][TN + 1];
	__shared__ int sm_any_nonfinite;

	if (threadIdx.x == 0) sm_any_nonfinite = 0;
	__syncthreads();

	T acc[RM][RN];
	#pragma unroll
	for (int r = 0; r < RM; ++r)
		#pragma unroll
		for (int c = 0; c < RN; ++c) acc[r][c] = T(0);

	for (int k0 = 0; k0 < t_dim; k0 += TK) {
		const int klen = min(TK, t_dim - k0);
		if (plain) {
			for (int idx = threadIdx.x; idx < TM * klen; idx += NTHREADS) {
				const int rr = idx / klen, kk = idx - rr * klen, pt = p0 + rr;
				sm_span[rr][kk] = (pt > 0 && pt + 1 < t_length)
					? (bp[static_cast<uint64_t>(pt + 1) * t_dim + (k0 + kk)]
						- bp[static_cast<uint64_t>(pt - 1) * t_dim + (k0 + kk)]) * T(0.5)
					: T(0);
			}
		} else {
			for (int idx = threadIdx.x; idx < TM * klen; idx += NTHREADS) {
				const int rr = idx / klen, kk = idx - rr * klen, pt = p0 + rr;
				sm_span[rr][kk] = (pt > 0 && pt + 1 < t_length)
					? (input.at(bp, pt + 1, k0 + kk) - input.at(bp, pt - 1, k0 + kk)) * T(0.5)
					: T(0);
			}
		}
		for (int idx = threadIdx.x; idx < klen * TN; idx += NTHREADS) {
			const int kk = idx / TN, jj = idx - kk * TN, gj = j0 + jj;
			if (gj < out_dim) {
				const int gk = k0 + kk;
				const T sk = s2[static_cast<uint64_t>(gj) * t_dim + gk]
					- s2[static_cast<uint64_t>(gk) * t_dim + gj];
				if (!isfinite(sk)) sm_any_nonfinite = 1;
				sm_skew[kk][jj] = sk;
			} else {
				sm_skew[kk][jj] = T(0);
			}
		}
		__syncthreads();

		if (!sm_any_nonfinite) {
			for (int kk = 0; kk < klen; ++kk) {
				T a_reg[RM], b_reg[RN];
				#pragma unroll
				for (int r = 0; r < RM; ++r) a_reg[r] = sm_span[ty + r * BM][kk];
				#pragma unroll
				for (int c = 0; c < RN; ++c) b_reg[c] = sm_skew[kk][tx + c * BN];
				#pragma unroll
				for (int r = 0; r < RM; ++r)
					#pragma unroll
					for (int c = 0; c < RN; ++c)
						acc[r][c] = fma(a_reg[r], b_reg[c], acc[r][c]);
			}
		} else {
			for (int r = 0; r < RM; ++r) {
				const int pt = p0 + ty + r * BM;
				if (pt <= 0 || pt + 1 >= t_length) continue;
				for (int c = 0; c < RN; ++c) {
					const int gj = j0 + tx + c * BN;
					if (gj >= out_dim) continue;
					T g = acc[r][c];
					for (int kk = 0; kk < klen; ++kk) {
						const int gk = k0 + kk;
						const T hs = sm_span[ty + r * BM][kk];
						const T sk = sm_skew[kk][tx + c * BN];
						g = isfinite(sk) ? fma(sk, hs, g)
							: g + s2[static_cast<uint64_t>(gj) * t_dim + gk] * hs
								- s2[static_cast<uint64_t>(gk) * t_dim + gj] * hs;
					}
					acc[r][c] = g;
				}
			}
		}
		__syncthreads();
	}

	#pragma unroll
	for (int r = 0; r < RM; ++r) {
		const int pt = p0 + ty + r * BM;
		if (pt >= t_length) continue;
		#pragma unroll
		for (int c = 0; c < RN; ++c) {
			const int gj = j0 + tx + c * BN;
			if (gj >= out_dim) continue;
			if (pt > 0 && pt + 1 < t_length) {
				bo[static_cast<uint64_t>(pt) * out_dim + gj] = acc[r][c];
			} else {
				const bool first = (pt == 0);
				const int left_t = first ? 0 : (t_length - 2);
				const int right_t = left_t + 1;
				const int sp_s = first ? right_t : 0;
				const int sp_e = first ? (t_length - 1) : left_t;
				const T* row = s2 + static_cast<uint64_t>(gj) * t_dim;
				const T* col = s2 + gj;
				T grad = s1[gj];
				for (int other = 0; other < t_dim; ++other) {
					const T half_inc = (plain
						? (bp[static_cast<uint64_t>(right_t) * t_dim + other] - bp[static_cast<uint64_t>(left_t) * t_dim + other])
						: (input.at(bp, right_t, other) - input.at(bp, left_t, other))) * T(0.5);
					const T span = plain
						? (bp[static_cast<uint64_t>(sp_e) * t_dim + other] - bp[static_cast<uint64_t>(sp_s) * t_dim + other])
						: (input.at(bp, sp_e, other) - input.at(bp, sp_s, other));
					const T tr = col[static_cast<uint64_t>(other) * t_dim];
					grad += row[other] * half_inc + tr * half_inc + (first ? row[other] : tr) * span;
				}
				bo[static_cast<uint64_t>(pt) * out_dim + gj] = first ? -grad : grad;
			}
		}
	}
}

template<typename T>
__global__ void fold_lead_lag_grad_kernel(
	const T* __restrict__ tr_grad,
	T* __restrict__ out,
	int orig_length,
	int data_dim,
	uint64_t batch_offset,
	uint64_t count
) {
	const uint64_t local_b = cuda_batch_index();
	if (local_b >= count) return;
	const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(orig_length) * data_dim;
	if (idx >= total) return;
	const int k = static_cast<int>(idx / data_dim);
	const int j = static_cast<int>(idx - static_cast<uint64_t>(k) * data_dim);
	const int ll_dim = 2 * data_dim;
	const int t_length = 2 * orig_length - 1;
	const T* src = tr_grad + local_b * static_cast<uint64_t>(t_length) * ll_dim;
	T sum = src[static_cast<uint64_t>(2 * k) * ll_dim + j]
		+ src[static_cast<uint64_t>(2 * k) * ll_dim + data_dim + j];
	if (k + 1 < orig_length) sum += src[static_cast<uint64_t>(2 * k + 1) * ll_dim + j];
	if (k >= 1) sum += src[static_cast<uint64_t>(2 * k - 1) * ll_dim + data_dim + j];
	out[(batch_offset + local_b) * total + idx] = sum;
}

template<typename T, int TM, int TN, int TK, int BM, int BN>
void launch_deg2_fwd_tile_(
	const T* path, T* out, uint64_t batch_size, int t_dim, int t_steps,
	uint64_t sig_stride, SignaturePath<T> input, bool scalar_term, cudaStream_t stream
) {
	const uint64_t gx = static_cast<uint64_t>((t_dim + TM - 1) / TM) * ((t_dim + TN - 1) / TN);
	for (uint64_t off = 0; off < batch_size;) {
		const auto chunk = make_cuda_batch_grid_chunk(gx, batch_size, off);
		deg2_fwd_tiled_kernel<T, TM, TN, TK, BM, BN><<<chunk.grid, BM * BN, 0, stream>>>(
			path, out, t_dim, t_steps, sig_stride, input, scalar_term, chunk.offset, chunk.size);
		off += chunk.size;
	}
}

template<typename T>
void forward_degree_two(
	const T* path, T* out, uint64_t batch_size, int t_dim, int t_steps,
	uint64_t sig_stride, SignaturePath<T> input, bool scalar_term, cudaStream_t stream = nullptr
) {
	if (t_dim <= 16)
		launch_deg2_fwd_tile_<T, 16, 16, 32, 8, 8>(path, out, batch_size, t_dim, t_steps, sig_stride, input, scalar_term, stream);
	else
		launch_deg2_fwd_tile_<T, 32, 32, 32, 16, 16>(path, out, batch_size, t_dim, t_steps, sig_stride, input, scalar_term, stream);
	check_cuda_kernel_launch();
}

template<typename T, int TM, int TN, int TK, int BM, int BN>
void launch_deg2_bwd_tile_(
	const T* path, const T* seeds, T* dst, uint64_t off, uint64_t sz,
	int t_dim, int out_dim, int t_length, uint64_t sig_stride,
	SignaturePath<T> input, bool scalar_term, cudaStream_t stream
) {
	const uint64_t gx = static_cast<uint64_t>((t_length + TM - 1) / TM) * ((out_dim + TN - 1) / TN);
	for (uint64_t sub = 0; sub < sz;) {
		const auto chunk = make_cuda_batch_grid_chunk(gx, off + sz, off + sub);
		deg2_bwd_tiled_kernel<T, TM, TN, TK, BM, BN><<<chunk.grid, BM * BN, 0, stream>>>(
			path, seeds, dst + (input.lead_lag ? sub * static_cast<uint64_t>(t_length) * out_dim : 0),
			t_dim, out_dim, t_length, sig_stride, input, scalar_term, chunk.offset, chunk.size);
		sub += chunk.size;
	}
}

template<typename T>
void backward_degree_two(
	const T* path, const T* seeds, T* out, uint64_t batch_size,
	int t_dim, int t_length, uint64_t sig_stride, SignaturePath<T> input,
	bool scalar_term, cudaStream_t stream
) {
	const int out_dim = input.lead_lag ? static_cast<int>(2 * input.dimension)
		: static_cast<int>(input.dimension);
	auto launch_tiles = [&](T* dst, uint64_t off, uint64_t sz) {
		if (t_dim <= 16)
			launch_deg2_bwd_tile_<T, 16, 16, 16, 8, 8>(path, seeds, dst, off, sz, t_dim, out_dim, t_length, sig_stride, input, scalar_term, stream);
		else
			launch_deg2_bwd_tile_<T, 32, 32, 32, 16, 16>(path, seeds, dst, off, sz, t_dim, out_dim, t_length, sig_stride, input, scalar_term, stream);
	};

	if (!input.lead_lag) {
		launch_tiles(out, 0, batch_size);
		check_cuda_kernel_launch();
		return;
	}

	const int orig_length = static_cast<int>(input.stride / input.dimension);
	const size_t row_elems = checked_cuda_size_mul(static_cast<size_t>(t_length), out_dim, "CUDA degree-two backprop");
	const size_t row_bytes = checked_cuda_size_mul(row_elems, sizeof(T), "CUDA degree-two backprop");
	const uint64_t fold_gx = (static_cast<uint64_t>(orig_length) * input.dimension + 255) / 256;
	auto& workspaces = signature_horner_workspaces();
	std::lock_guard lock(workspaces.mutex);
	int device = 0;
	CUDA_CHECK(cudaGetDevice(&device));
	auto& buffer = workspaces.devices[device];
	const uint64_t cap = std::max<uint64_t>(1, std::min<uint64_t>(batch_size, (size_t(64) << 20) / std::max<size_t>(1, row_bytes)));
	T* scratch = reinterpret_cast<T*>(acquire_sig_workspace_(buffer, cap * row_bytes, "CUDA degree-two backprop"));
	for (uint64_t off = 0; off < batch_size;) {
		const uint64_t sz = std::min<uint64_t>(cap, batch_size - off);
		launch_tiles(scratch, off, sz);
		for (uint64_t sub = 0; sub < sz;) {
			const auto fchunk = make_cuda_batch_grid_chunk(fold_gx, off + sz, off + sub);
			fold_lead_lag_grad_kernel<T><<<fchunk.grid, 256, 0, stream>>>(
				scratch + sub * row_elems, out, orig_length, static_cast<int>(input.dimension),
				fchunk.offset, fchunk.size);
			sub += fchunk.size;
		}
		off += sz;
	}
	check_cuda_kernel_launch();
}

// =========================================================================
// 2. 1-Thread-Per-Sample Backward for (t_dim == 3, degree == 3, large batch)
// =========================================================================

template<typename T>
__global__ void bwd_1thread_d3_m3_kernel(
	const T* __restrict__ path,
	const T* __restrict__ sig,
	const T* __restrict__ seeds,
	T* __restrict__ out,
	uint64_t batch_size,
	int steps,
	uint64_t sig_stride,
	SignaturePath<T> input,
	bool scalar_term
) {
	const uint64_t b = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (b >= batch_size) return;

	constexpr int D = 3;
	const int sc = scalar_term ? 1 : 0;
	const int data_dim = static_cast<int>(input.dimension);
	const T* bp = path + b * input.stride;
	const T* bs = sig + b * sig_stride + sc;
	const T* bd = seeds + b * sig_stride + sc;
	T* bo = out + b * input.stride;

	T s1[D], s2[D * D], a1[D], a2[D * D];
	#pragma unroll
	for (int i = 0; i < D; ++i) { s1[i] = bs[i]; a1[i] = bd[i]; }
	#pragma unroll
	for (int i = 0; i < D * D; ++i) { s2[i] = bs[D + i]; a2[i] = bd[D + i]; }
	const T* a3 = bd + D + D * D;

	T prev_dz[D];
	for (int t = steps - 1; t >= 0; --t) {
		T z[D];
		#pragma unroll
		for (int i = 0; i < D; ++i) z[i] = input.template increment<false>(nullptr, bp, t, i);

		T u1[D];
		#pragma unroll
		for (int i = 0; i < D; ++i) u1[i] = fma(-T(0.5), z[i], s1[i]);
		#pragma unroll
		for (int i = 0; i < D; ++i)
			#pragma unroll
			for (int j = 0; j < D; ++j)
				s2[i * D + j] = fma(-u1[i], z[j], s2[i * D + j]);
		#pragma unroll
		for (int i = 0; i < D; ++i) s1[i] -= z[i];

		T dz[D];
		#pragma unroll
		for (int i = 0; i < D; ++i) dz[i] = a1[i];

		#pragma unroll
		for (int i = 0; i < D; ++i) {
			const T h1 = fma(T(0.5), z[i], s1[i]);
			T da = T(0);
			#pragma unroll
			for (int j = 0; j < D; ++j) {
				const T a = a2[i * D + j];
				dz[j] = fma(a, h1, dz[j]);
				da = fma(a, z[j], da);
			}
			a1[i] += da;
			dz[i] = fma(da, T(0.5), dz[i]);
		}

		constexpr T inv3 = T(1) / T(3);
		#pragma unroll
		for (int i = 0; i < D; ++i) {
			const T h1 = fma(inv3, z[i], s1[i]);
			T da1 = T(0);
			#pragma unroll
			for (int j = 0; j < D; ++j) {
				const T h2 = fma(h1 * T(0.5), z[j], s2[i * D + j]);
				const T* row3 = a3 + (i * D + j) * D;
				T da2 = T(0);
				#pragma unroll
				for (int k = 0; k < D; ++k) {
					const T a = row3[k];
					dz[k] = fma(a, h2, dz[k]);
					da2 = fma(a, z[k], da2);
				}
				a2[i * D + j] += da2;
				const T half_da2 = da2 * T(0.5);
				dz[j] = fma(half_da2, h1, dz[j]);
				da1 = fma(half_da2, z[j], da1);
			}
			a1[i] += da1;
			dz[i] = fma(da1, inv3, dz[i]);
		}

		#pragma unroll
		for (int i = 0; i < D; ++i) {
			if (i < data_dim) {
				if (t == steps - 1) bo[static_cast<uint64_t>(steps) * data_dim + i] = dz[i];
				else bo[static_cast<uint64_t>(t + 1) * data_dim + i] = dz[i] - prev_dz[i];
				prev_dz[i] = dz[i];
				if (t == 0) bo[i] = -dz[i];
			}
		}
	}
}

// =========================================================================
// 3. Unified Time-Chunked Chen Scan (Forward Combine & Backward Prefix/Adjoint)
// =========================================================================

template<typename T, bool USE_SMEM, bool BACKWARD>
__global__ void chen_chunk_scan_kernel(
	const T* __restrict__ chunk_sigs,
	const T* __restrict__ seeds,
	T* __restrict__ out_or_prefix,
	T* __restrict__ chunk_adjoints,
	T* __restrict__ gmem_scratch,
	int num_chunks,
	int dim,
	int degree,
	uint64_t sig_stride,
	bool scalar_term,
	uint64_t batch_offset,
	uint64_t count
) {
	const uint64_t local_b = cuda_batch_index();
	if (local_b >= count) return;
	const uint64_t b = batch_offset + local_b;
	const int tid = threadIdx.x;
	const int nthreads = blockDim.x;
	const int sc = scalar_term ? 1 : 0;

	__shared__ uint64_t off[17];
	__shared__ uint64_t sz[17];
	if (tid == 0) {
		off[0] = 0; sz[0] = 1;
		uint64_t acc = 0, p = static_cast<uint64_t>(dim);
		for (int l = 1; l <= degree; ++l) { off[l] = acc; sz[l] = p; acc += p; p *= static_cast<uint64_t>(dim); }
		off[degree + 1] = acc;
	}
	__syncthreads();
	const uint64_t n_elems = off[degree + 1];

	extern __shared__ char raw_smem[];
	T* cur = USE_SMEM ? reinterpret_cast<T*>(raw_smem)
		: (gmem_scratch + local_b * 2 * n_elems);
	T* rhs = cur + n_elems;

	const T* base_c = chunk_sigs + local_b * static_cast<uint64_t>(num_chunks) * sig_stride;
	T* base_p = BACKWARD ? (out_or_prefix + local_b * static_cast<uint64_t>(num_chunks) * sig_stride) : nullptr;

	for (uint64_t i = tid; i < n_elems; i += nthreads) {
		const T v = base_c[sc + i];
		cur[i] = v;
		if constexpr (BACKWARD) base_p[sc + i] = v;
	}
	if constexpr (BACKWARD) { if (scalar_term && tid == 0) base_p[0] = T(1); }
	__syncthreads();

	for (int c = 1; c < num_chunks; ++c) {
		const T* rc = base_c + static_cast<uint64_t>(c) * sig_stride + sc;
		T* pc = BACKWARD ? (base_p + static_cast<uint64_t>(c) * sig_stride) : nullptr;
		for (uint64_t i = tid; i < n_elems; i += nthreads) rhs[i] = rc[i];
		__syncthreads();

		for (int L = degree; L >= 1; --L) {
			const uint64_t szL = sz[L], offL = off[L];
			for (uint64_t idx = tid; idx < szL; idx += nthreads) {
				T sum = cur[offL + idx] + rhs[offL + idx];
				for (int i = 1; i < L; ++i) {
					const int j = L - i;
					const uint64_t szj = sz[j];
					const uint64_t wi = idx / szj;
					const uint64_t wj = idx - wi * szj;
					sum = fma(cur[off[i] + wi], rhs[off[j] + wj], sum);
				}
				cur[offL + idx] = sum;
				if constexpr (BACKWARD) pc[sc + offL + idx] = sum;
			}
			__syncthreads();
		}
		if constexpr (BACKWARD) { if (scalar_term && tid == 0) pc[0] = T(1); }
	}

	if constexpr (!BACKWARD) {
		T* bo = out_or_prefix + b * sig_stride;
		if (scalar_term && tid == 0) bo[0] = T(1);
		for (uint64_t i = tid; i < n_elems; i += nthreads) bo[sc + i] = cur[i];
		return;
	} else {
		// Backward left-adjoint scan across chunks
		T* base_a = chunk_adjoints + local_b * static_cast<uint64_t>(num_chunks) * sig_stride;
		const T* sd = seeds + b * sig_stride + sc;
		T* a_last = base_a + static_cast<uint64_t>(num_chunks - 1) * sig_stride;
		for (uint64_t i = tid; i < n_elems; i += nthreads) {
			const T v = sd[i];
			cur[i] = v;
			a_last[sc + i] = v;
		}
		if (scalar_term && tid == 0) a_last[0] = T(0);
		__syncthreads();

		for (int c = num_chunks - 1; c >= 1; --c) {
			const T* rc = base_c + static_cast<uint64_t>(c) * sig_stride + sc;
			T* a_prev = base_a + static_cast<uint64_t>(c - 1) * sig_stride;
			for (uint64_t i = tid; i < n_elems; i += nthreads) rhs[i] = rc[i];
			__syncthreads();

			for (int L = 1; L < degree; ++L) {
				const uint64_t szL = sz[L], offL = off[L];
				for (uint64_t wi = tid; wi < szL; wi += nthreads) {
					T acc_a = cur[offL + wi];
					for (int j = 1; j <= degree - L; ++j) {
						const uint64_t szj = sz[j];
						const T* a_row = cur + off[L + j] + wi * szj;
						const T* r_j = rhs + off[j];
						for (uint64_t wj = 0; wj < szj; ++wj)
							acc_a = fma(a_row[wj], r_j[wj], acc_a);
					}
					cur[offL + wi] = acc_a;
					a_prev[sc + offL + wi] = acc_a;
				}
				__syncthreads();
			}
			const uint64_t szM = sz[degree], offM = off[degree];
			for (uint64_t idx = tid; idx < szM; idx += nthreads) a_prev[sc + offM + idx] = cur[offM + idx];
			if (scalar_term && tid == 0) a_prev[0] = T(0);
			__syncthreads();
		}
	}
}

template<typename T>
__global__ void fix_chunk_seams_kernel(
	const T* __restrict__ seam_buf,
	T* __restrict__ out,
	uint64_t batch_offset,
	uint64_t count,
	int orig_steps,
	int num_chunks,
	int data_dim
) {
	const uint64_t total = count * static_cast<uint64_t>(num_chunks - 1) * data_dim;
	for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		idx < total; idx += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
		const int c = static_cast<int>(idx % data_dim);
		const uint64_t pair = idx / data_dim;
		const uint64_t local_b = pair / (num_chunks - 1);
		const int k = static_cast<int>(pair % (num_chunks - 1));
		const int v_idx = static_cast<int>((static_cast<uint64_t>(orig_steps) * (k + 1)) / num_chunks);
		const uint64_t task_l = local_b * static_cast<uint64_t>(num_chunks) + k;
		const T last_dx = seam_buf[(task_l * 2 + 1) * data_dim + c];
		const T first_dx = seam_buf[((task_l + 1) * 2 + 0) * data_dim + c];
		out[(batch_offset + local_b) * static_cast<uint64_t>(orig_steps + 1) * data_dim
			+ static_cast<uint64_t>(v_idx) * data_dim + c] = last_dx - first_dx;
	}
}

// =========================================================================
// 4. Shared Horner Prefix Primitives + Task/Increment Helpers
// =========================================================================

// Evaluate Horner prefix chain for degree L (levels 1..K, returning h[K-1] where s[0]=S[1]).
template<typename T, int K, int L, bool NEG = false>
__device__ __forceinline__ T horner_chain_eval_(const T* s, const T* pz) {
	constexpr T sgn = NEG ? T(-1) : T(1);
	T u = fma(sgn * pz[0], T(1) / T(L), s[0]);
	static_for<K - 1>([&]<int I>() {
		u = fma(u * (sgn * (T(1) / T(L - (I + 1)))), pz[I + 1], s[I + 1]);
	});
	return u;
}

template<typename T, int P, bool NEG = false>
__device__ __forceinline__ void horner_prefix_step_(T* s, const T* pz) {
	constexpr T sgn = NEG ? T(-1) : T(1);
	static_for<P - 1>([&]<int Li>() {
		constexpr int L = P - Li;
		const T v = horner_chain_eval_<T, L - 1, L, NEG>(s, pz);
		s[L - 1] = fma(sgn * v, pz[L - 1], s[L - 1]);
	});
	s[0] += sgn * pz[0];
}

template<typename T, int P>
__device__ __forceinline__ void horner_prefix_pullback_(const T* s, const T* pz, T* adj, T* pg) {
	pg[0] = adj[0];
	static_for<P - 1>([&]<int I>() { pg[I + 1] = T(0); });
	static_for<P - 1>([&]<int Li>() {
		constexpr int L = Li + 2;
		T h[L - 1];
		h[0] = fma(pz[0], T(1) / T(L), s[0]);
		static_for<L - 2>([&]<int I>() {
			h[I + 1] = fma(h[I] * (T(1) / T(L - (I + 1))), pz[I + 1], s[I + 1]);
		});
		T d = adj[L - 1];
		pg[L - 1] = fma(d, h[L - 2], pg[L - 1]);
		d *= pz[L - 1];
		static_for<L - 2>([&]<int Ri>() {
			constexpr int i = (L - 2) - Ri;
			adj[i] += d;
			d *= T(1) / T(L - i);
			pg[i] = fma(d, h[i - 1], pg[i]);
			d *= pz[i];
		});
		adj[0] += d;
		pg[0] = fma(d, T(1) / T(L), pg[0]);
	});
}

struct ChunkTask {
	uint64_t local_task;
	uint64_t local_b;
	uint64_t tid_in_sample;
	int grp_in_blk;
	int lid;
	int stride_t;
	int c_idx;
	int s0;
	int steps;
	int max_steps;
	bool valid_t;
};

template<bool PACKED>
__device__ __forceinline__ ChunkTask decode_chunk_task_(
	uint64_t count, int total_steps, int num_chunks, bool lead_lag,
	int group_threads, int groups_per_block
) {
	ChunkTask t;
	if (PACKED && groups_per_block > 1) {
		t.grp_in_blk = threadIdx.x / group_threads;
		t.lid = threadIdx.x - t.grp_in_blk * group_threads;
		t.local_task = static_cast<uint64_t>(blockIdx.x) * groups_per_block + t.grp_in_blk;
		t.tid_in_sample = t.lid;
		t.stride_t = group_threads;
	} else if (PACKED) {
		t.grp_in_blk = 0;
		t.lid = threadIdx.x;
		t.local_task = cuda_batch_index();
		t.tid_in_sample = t.lid;
		t.stride_t = group_threads;
	} else {
		t.grp_in_blk = 0;
		t.lid = threadIdx.x;
		t.local_task = cuda_batch_index();
		t.tid_in_sample = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		t.stride_t = blockDim.x;
	}
	t.valid_t = t.local_task < count * static_cast<uint64_t>(num_chunks);
	t.local_b = t.valid_t ? (t.local_task / static_cast<uint64_t>(num_chunks)) : 0;
	t.c_idx = t.valid_t ? static_cast<int>(t.local_task - t.local_b * static_cast<uint64_t>(num_chunks)) : 0;
	const int unit_total = lead_lag ? (total_steps >> 1) : total_steps;
	const int u0 = static_cast<int>((static_cast<uint64_t>(unit_total) * t.c_idx) / num_chunks);
	const int u1 = static_cast<int>((static_cast<uint64_t>(unit_total) * (t.c_idx + 1)) / num_chunks);
	t.s0 = lead_lag ? (u0 << 1) : u0;
	t.steps = lead_lag ? ((u1 - u0) << 1) : (u1 - u0);
	const int max_unit = (unit_total + num_chunks - 1) / num_chunks;
	t.max_steps = lead_lag ? (max_unit << 1) : max_unit;
	return t;
}

template<typename T>
__device__ __forceinline__ void load_inc_chunk_(
	T* inc_buf, const T* bp, SignaturePath<T> input, int dim,
	int step_base, int cnt, int lid, int stride_t
) {
	const int tot = cnt * dim;
	if (!input.time_aug && !input.lead_lag) {
		const T* base = bp + static_cast<uint64_t>(step_base) * dim;
		for (int i = lid; i < tot; i += stride_t) inc_buf[i] = base[dim + i] - base[i];
	} else {
		for (int i = lid; i < tot; i += stride_t) {
			const int tk = i / dim;
			const int c = i - tk * dim;
			inc_buf[i] = input.template increment<false>(nullptr, bp, step_base + tk, c);
		}
	}
}

template<typename T>
__device__ __forceinline__ void single_block_writeback_(
	const T* dz, T* prev_dZ, T* bo, T* seam_buf,
	uint64_t task, int c_idx, int num_chunks,
	int s0, int steps, int start, int cnt, int t_dim, int data_dim,
	bool lead_lag, int lid, int stride_t
) {
	if (!lead_lag) {
		const int tot = cnt * data_dim;
		for (int i = lid; i < tot; i += stride_t) {
			const int s = i / data_dim, c = i - s * data_dim, t = start + s;
			const T cur = dz[s * t_dim + c];
			if (t == steps - 1) {
				if (c_idx == num_chunks - 1) bo[static_cast<uint64_t>(s0 + steps) * data_dim + c] = cur;
				else seam_buf[(task * 2 + 1) * data_dim + c] = cur;
			} else if (s == cnt - 1) {
				bo[static_cast<uint64_t>(s0 + t + 1) * data_dim + c] = cur - prev_dZ[c];
			} else {
				bo[static_cast<uint64_t>(s0 + t + 1) * data_dim + c] = cur - dz[(s + 1) * t_dim + c];
			}
			if (t == 0) {
				if (c_idx == 0) bo[c] = -cur;
				else seam_buf[(task * 2 + 0) * data_dim + c] = cur;
			}
		}
		__syncthreads();
		for (int c = lid; c < data_dim; c += stride_t) prev_dZ[c] = dz[c];
	} else {
		const int os0 = s0 >> 1, orig_steps_chunk = steps >> 1, pairs = cnt >> 1;
		const int tot = pairs * data_dim;
		for (int i = lid; i < tot; i += stride_t) {
			const int p = i / data_dim, c = i - p * data_dim, ok = (start >> 1) + p;
			const T cur = dz[(2 * p) * t_dim + data_dim + c] + dz[(2 * p + 1) * t_dim + c];
			if (ok == orig_steps_chunk - 1) {
				if (c_idx == num_chunks - 1) bo[static_cast<uint64_t>(os0 + orig_steps_chunk) * data_dim + c] = cur;
				else seam_buf[(task * 2 + 1) * data_dim + c] = cur;
			} else if (p == pairs - 1) {
				bo[static_cast<uint64_t>(os0 + ok + 1) * data_dim + c] = cur - prev_dZ[c];
			} else {
				const T next_dx = dz[(2 * p + 2) * t_dim + data_dim + c] + dz[(2 * p + 3) * t_dim + c];
				bo[static_cast<uint64_t>(os0 + ok + 1) * data_dim + c] = cur - next_dx;
			}
			if (ok == 0) {
				if (c_idx == 0) bo[c] = -cur;
				else seam_buf[(task * 2 + 0) * data_dim + c] = cur;
			}
		}
		__syncthreads();
		for (int c = lid; c < data_dim; c += stride_t)
			prev_dZ[c] = dz[data_dim + c] + dz[t_dim + c];
	}
}

// =========================================================================
// 5. Register-Resident Tree States: FastTree (compile-time D, Tail>=2) & RegTree (runtime dim, Tail=1)
// =========================================================================

template<typename T, int D, int M, int Tail>
struct FastTreeFwd {
	static constexpr int P = M - Tail;
	static constexpr int degree_v = M;
	static constexpr int tail_sz = static_cast<int>((power(D, Tail + 1) - 1) / (D - 1));
	static constexpr int work_sz = static_cast<int>((power(D, Tail) - 1) / (D - 1));
	static constexpr int size = P + tail_sz - 1; // st[0..P-1] = prefix 1..P, st[P..] = tail 1..Tail
	static constexpr uint64_t fixed_threads = power(D, P);
	static constexpr int min_blocks = 1;
	T st[size];
	int let[P];

	__host__ __device__ static constexpr int off(int l) { return static_cast<int>((power(D, l) - 1) / (D - 1)); }
	__host__ static uint64_t prefix_words(int) { return fixed_threads; }
	__host__ static uint64_t total_threads(int) { return fixed_threads; }

	__device__ __forceinline__ void init(uint64_t w, int, uint64_t) {
		static_for<P>([&]<int I>() { let[P - 1 - I] = static_cast<int>(w % D); w /= D; });
		static_for<size>([&]<int I>() { st[I] = T(0); });
	}

	__device__ __forceinline__ void update(const T* z, int) {
		T pz[P], zd[D], work[work_sz];
		static_for<P>([&]<int I>() { pz[I] = z[let[I]]; });
		static_for<D>([&]<int C>() { zd[C] = z[C]; });

		static_for<Tail>([&]<int Ti>() {
			constexpr int t = Tail - Ti;
			work[0] = horner_chain_eval_<T, P, P + t, false>(st, pz);
			static_for<t - 1>([&]<int Li>() {
				constexpr int l = Li + 1;
				constexpr T inv_l = T(1) / T(t - l + 1);
				constexpr int cnt = static_cast<int>(power(D, l)), o_cur = off(l), o_prv = off(l - 1);
				T zs[D];
				static_for<D>([&]<int C>() { zs[C] = zd[C] * inv_l; });
				static_for<cnt>([&]<int W>() {
					work[o_cur + W] = fma(work[o_prv + W / D], zs[W % D], st[P - 1 + o_cur + W]);
				});
			});
			constexpr int cnt_t = static_cast<int>(power(D, t)), o_t = off(t), o_tm1 = off(t - 1);
			static_for<cnt_t>([&]<int W>() {
				st[P - 1 + o_t + W] = fma(work[o_tm1 + W / D], zd[W % D], st[P - 1 + o_t + W]);
			});
		});
		horner_prefix_step_<T, P, false>(st, pz);
	}

	__device__ __forceinline__ void store(T* out, uint64_t pw, int, uint64_t, bool sc) const {
		static_for<Tail>([&]<int Li>() {
			constexpr int l = Li + 1, cnt = static_cast<int>(power(D, l)), o_l = off(l);
			const uint64_t dst = static_cast<uint64_t>(off(P + l) - 1) + (sc ? 1 : 0) + pw * cnt;
			static_for<cnt>([&]<int W>() { out[dst + W] = st[P - 1 + o_l + W]; });
		});
		static_for<P>([&]<int Li>() {
			constexpr int l = Li + 1;
			constexpr uint64_t div = power(D, P - l);
			if (pw % div == 0) out[static_cast<uint64_t>(off(l) - 1) + (sc ? 1 : 0) + pw / div] = st[Li];
		});
		if (sc && pw == 0) out[0] = T(1);
	}
};

template<typename T, int D, int M, int Tail>
struct FastTreeBwd {
	static constexpr int P = M - Tail;
	static constexpr int degree_v = M;
	static constexpr int work_sz = static_cast<int>((power(D, Tail) - 1) / (D - 1));
	static constexpr int st_size = P + work_sz - 1;
	static constexpr int adj_size = P + static_cast<int>((power(D, Tail + 1) - 1) / (D - 1)) - 1;
	static constexpr int reg_dim = D;
	static constexpr int tile_c = 0;
	static constexpr uint64_t fixed_threads = power(D, P);
	static constexpr bool can_single_block = (fixed_threads <= 128);
	static constexpr bool can_multi_block = (fixed_threads > 128);
	static constexpr int min_blocks = (sizeof(T) == 4) ? ((P <= 6) ? 4 : 2) : 1;
	T st[st_size];
	T adj[adj_size];
	int let[P];

	__host__ __device__ static constexpr int off(int l) { return static_cast<int>((power(D, l) - 1) / (D - 1)); }
	__host__ static uint64_t prefix_words(int) { return fixed_threads; }
	__host__ static uint64_t total_threads(int) { return fixed_threads; }

	__device__ __forceinline__ void load(
		const T* sig, const T* seeds, uint64_t pw, int, uint64_t, bool sc, bool active
	) {
		if (!active) return;
		uint64_t tmp = pw;
		static_for<P>([&]<int I>() { let[P - 1 - I] = static_cast<int>(tmp % D); tmp /= D; });
		static_for<P>([&]<int Li>() {
			constexpr int l = Li + 1;
			constexpr uint64_t div = power(D, P - l);
			const uint64_t idx = static_cast<uint64_t>(off(l) - 1) + (sc ? 1 : 0) + pw / div;
			st[Li] = sig[idx];
			adj[Li] = (pw % div == 0) ? seeds[idx] : T(0);
		});
		static_for<Tail - 1>([&]<int Li>() {
			constexpr int l = Li + 1, cnt = static_cast<int>(power(D, l)), o_l = off(l);
			const uint64_t src = static_cast<uint64_t>(off(P + l) - 1) + (sc ? 1 : 0) + pw * cnt;
			static_for<cnt>([&]<int W>() {
				st[P - 1 + o_l + W] = sig[src + W];
				adj[P - 1 + o_l + W] = seeds[src + W];
			});
		});
		{
			constexpr int cnt = static_cast<int>(power(D, Tail)), o_t = off(Tail);
			const uint64_t src = static_cast<uint64_t>(off(P + Tail) - 1) + (sc ? 1 : 0) + pw * cnt;
			static_for<cnt>([&]<int W>() { adj[P - 1 + o_t + W] = seeds[src + W]; });
		}
	}

	__device__ __forceinline__ void step(const T* z, int, T* g, T*, T*, bool) {
		T pz[P], zd[D];
		static_for<P>([&]<int I>() { pz[I] = z[let[I]]; });
		static_for<D>([&]<int C>() { zd[C] = z[C]; });

		if constexpr (Tail >= 2) {
			constexpr int un_work_sz = static_cast<int>((power(D, Tail - 1) - 1) / (D - 1));
			T work[un_work_sz];
			static_for<Tail - 1>([&]<int Ti>() {
				constexpr int t = (Tail - 1) - Ti;
				work[0] = horner_chain_eval_<T, P, P + t, true>(st, pz);
				static_for<t - 1>([&]<int Li>() {
					constexpr int l = Li + 1;
					constexpr T inv_l = -T(1) / T(t - l + 1);
					constexpr int cnt = static_cast<int>(power(D, l)), o_cur = off(l), o_prv = off(l - 1);
					T zs[D];
					static_for<D>([&]<int C>() { zs[C] = zd[C] * inv_l; });
					static_for<cnt>([&]<int W>() {
						work[o_cur + W] = fma(work[o_prv + W / D], zs[W % D], st[P - 1 + o_cur + W]);
					});
				});
				constexpr int cnt_t = static_cast<int>(power(D, t)), o_t = off(t), o_tm1 = off(t - 1);
				static_for<cnt_t>([&]<int W>() {
					st[P - 1 + o_t + W] = fma(-work[o_tm1 + W / D], zd[W % D], st[P - 1 + o_t + W]);
				});
			});
		}
		horner_prefix_step_<T, P, true>(st, pz);

		T pg[P];
		horner_prefix_pullback_<T, P>(st, pz, adj, pg);

		static_for<Tail>([&]<int Ti>() {
			constexpr int t = Ti + 1;
			constexpr int cur_work_sz = static_cast<int>((power(D, t) - 1) / (D - 1));
			T h[P], work[cur_work_sz], wa[cur_work_sz];
			static_for<cur_work_sz>([&]<int I>() { wa[I] = T(0); });
			h[0] = fma(pz[0], T(1) / T(P + t), st[0]);
			static_for<P - 1>([&]<int I>() {
				h[I + 1] = fma(h[I] * (T(1) / T(P + t - (I + 1))), pz[I + 1], st[I + 1]);
			});
			work[0] = h[P - 1];

			static_for<t - 1>([&]<int Li>() {
				constexpr int l = Li + 1;
				constexpr T inv_l = T(1) / T(t - l + 1);
				constexpr int cnt = static_cast<int>(power(D, l)), o_cur = off(l), o_prv = off(l - 1);
				T zs[D];
				static_for<D>([&]<int C>() { zs[C] = zd[C] * inv_l; });
				static_for<cnt>([&]<int W>() {
					work[o_cur + W] = fma(work[o_prv + W / D], zs[W % D], st[P - 1 + o_cur + W]);
				});
			});
			{
				constexpr int cnt_t = static_cast<int>(power(D, t)), o_t = off(t), o_tm1 = off(t - 1);
				static_for<cnt_t>([&]<int W>() {
					const T d = adj[P - 1 + o_t + W];
					constexpr int par = o_tm1 + W / D;
					g[W % D] = fma(d, work[par], g[W % D]);
					wa[par] = fma(d, zd[W % D], wa[par]);
				});
			}
			static_for<t - 1>([&]<int Ri>() {
				constexpr int l = (t - 1) - Ri;
				constexpr T inv_l = T(1) / T(t - l + 1);
				constexpr int cnt = static_cast<int>(power(D, l)), o_cur = off(l), o_prv = off(l - 1);
				static_for<cnt>([&]<int W>() {
					const T aw = wa[o_cur + W];
					adj[P - 1 + o_cur + W] += aw;
					const T d = aw * inv_l;
					constexpr int par = o_prv + W / D;
					g[W % D] = fma(d, work[par], g[W % D]);
					wa[par] = fma(d, zd[W % D], wa[par]);
				});
			});
			T d = wa[0];
			static_for<P - 1>([&]<int Ri>() {
				constexpr int i = (P - 1) - Ri;
				adj[i] += d;
				d *= T(1) / T(P + t - i);
				pg[i] = fma(d, h[i - 1], pg[i]);
				d *= pz[i];
			});
			adj[0] += d;
			pg[0] = fma(d, T(1) / T(P + t), pg[0]);
		});

		static_for<P>([&]<int I>() {
			const int let_i = let[I];
			const T val = pg[I];
			static_for<D>([&]<int C>() { if (C == let_i) g[C] += val; });
		});
	}
};

template<typename T, int Prefix, int TileC>
struct RegTreeFwd {
	static constexpr int degree_v = Prefix + 1;
	static constexpr int min_blocks = 1;
	T s[Prefix];
	T top[TileC];
	int letters[Prefix];
	int tile_id;
	int c0;
	uint64_t w;

	__host__ static uint64_t prefix_words(int dim) { return power(dim, Prefix); }
	__host__ static uint64_t total_threads(int dim) {
		return power(dim, Prefix) * static_cast<uint64_t>((dim + TileC - 1) / TileC);
	}

	__device__ __forceinline__ void init(uint64_t tid, int dim, uint64_t pw) {
		tile_id = static_cast<int>(tid / pw);
		w = tid - static_cast<uint64_t>(tile_id) * pw;
		c0 = tile_id * TileC;
		uint64_t tmp = w;
		static_for<Prefix>([&]<int I>() {
			letters[Prefix - 1 - I] = static_cast<int>(tmp % static_cast<uint64_t>(dim));
			tmp /= static_cast<uint64_t>(dim);
		});
		static_for<Prefix>([&]<int I>() { s[I] = T(0); });
		static_for<TileC>([&]<int K>() { top[K] = T(0); });
	}

	__device__ __forceinline__ void update(const T* z, int dim) {
		T pz[Prefix];
		static_for<Prefix>([&]<int I>() { pz[I] = z[letters[I]]; });
		const T u = horner_chain_eval_<T, Prefix, Prefix + 1, false>(s, pz);
		static_for<TileC>([&]<int K>() {
			if (c0 + K < dim) top[K] = fma(u, z[c0 + K], top[K]);
		});
		horner_prefix_step_<T, Prefix, false>(s, pz);
	}

	__device__ __forceinline__ void store(T* out, uint64_t tid, int dim, uint64_t pw, bool sc) const {
		if (sc && tid == 0) out[0] = T(1);
		uint64_t off = sc ? 1 : 0, pwr = static_cast<uint64_t>(dim), div = pw / static_cast<uint64_t>(dim);
		static_for<Prefix>([&]<int Li>() {
			if (tile_id == 0 && (w % div == 0)) out[off + w / div] = s[Li];
			off += pwr;
			pwr *= static_cast<uint64_t>(dim);
			if constexpr (Li + 1 < Prefix) div /= static_cast<uint64_t>(dim);
		});
		const uint64_t tb = off + w * static_cast<uint64_t>(dim) + c0;
		static_for<TileC>([&]<int K>() { if (c0 + K < dim) out[tb + K] = top[K]; });
	}
};

template<typename T, int Prefix, int TileC, int MaxD, bool CAN_SINGLE = true, bool CAN_MULTI = true>
struct RegTreeBwd {
	static constexpr int degree_v = Prefix + 1;
	static constexpr int reg_dim = MaxD;
	static constexpr int tile_c = TileC;
	static constexpr bool can_single_block = CAN_SINGLE;
	static constexpr bool can_multi_block = CAN_MULTI;
	static constexpr int min_blocks = (sizeof(T) == 4) ? ((Prefix <= 4 && MaxD <= 8) ? 6 : 4) : 1;
	T s[Prefix];
	T adj[Prefix];
	T a_top[TileC];
	int letters[Prefix];
	int tile_id;
	int c0;

	__host__ static uint64_t prefix_words(int dim) { return power(dim, Prefix); }
	__host__ static uint64_t total_threads(int dim) {
		return power(dim, Prefix) * static_cast<uint64_t>((dim + TileC - 1) / TileC);
	}

	__device__ __forceinline__ void load(
		const T* sig, const T* seeds, uint64_t tid, int dim, uint64_t pw, bool sc, bool active
	) {
		tile_id = active ? static_cast<int>(tid / pw) : 0;
		const uint64_t w = active ? (tid - static_cast<uint64_t>(tile_id) * pw) : 0;
		c0 = tile_id * TileC;
		static_for<Prefix>([&]<int I>() { s[I] = T(0); adj[I] = T(0); letters[I] = 0; });
		static_for<TileC>([&]<int K>() { a_top[K] = T(0); });
		if (!active) return;

		uint64_t tmp = w;
		static_for<Prefix>([&]<int I>() {
			letters[Prefix - 1 - I] = static_cast<int>(tmp % static_cast<uint64_t>(dim));
			tmp /= static_cast<uint64_t>(dim);
		});
		const T* bs = sig + (sc ? 1 : 0);
		const T* bd = seeds + (sc ? 1 : 0);
		uint64_t off = 0, pwr = static_cast<uint64_t>(dim), div = pw / static_cast<uint64_t>(dim);
		static_for<Prefix>([&]<int Li>() {
			const uint64_t idx = off + w / div;
			s[Li] = bs[idx];
			adj[Li] = (tile_id == 0 && (w % div == 0)) ? bd[idx] : T(0);
			off += pwr;
			pwr *= static_cast<uint64_t>(dim);
			if constexpr (Li + 1 < Prefix) div /= static_cast<uint64_t>(dim);
		});
		const uint64_t tb = off + w * static_cast<uint64_t>(dim) + c0;
		static_for<TileC>([&]<int K>() { if (c0 + K < dim) a_top[K] = bd[tb + K]; });
	}

	__device__ __forceinline__ void step(
		const T* z, int dim, T* grad, T* top_g, T* dst_smem, bool uniform_warp_tile
	) {
		T pz[Prefix];
		static_for<Prefix>([&]<int I>() { pz[I] = z[letters[I]]; });
		horner_prefix_step_<T, Prefix, true>(s, pz);

		T pg[Prefix];
		horner_prefix_pullback_<T, Prefix>(s, pz, adj, pg);

		T h[Prefix];
		h[0] = fma(pz[0], T(1) / T(Prefix + 1), s[0]);
		static_for<Prefix - 1>([&]<int I>() {
			h[I + 1] = fma(h[I] * (T(1) / T(Prefix + 1 - (I + 1))), pz[I + 1], s[I + 1]);
		});
		const T h_top = h[Prefix - 1];
		T d = T(0);
		static_for<TileC>([&]<int K>() {
			const int ch = c0 + K;
			if (ch < dim) {
				const T at = a_top[K];
				d = fma(at, z[ch], d);
				if constexpr (MaxD > 0) {
					if constexpr (TileC == MaxD) grad[K] = fma(at, h_top, grad[K]);
					else { static_for<MaxD>([&]<int C>() { if (C == ch) grad[C] = fma(at, h_top, grad[C]); }); }
				} else {
					top_g[K] = at * h_top;
				}
			}
		});
		static_for<Prefix - 1>([&]<int Ri>() {
			constexpr int i = (Prefix - 1) - Ri;
			adj[i] += d;
			d *= T(1) / T(Prefix + 1 - i);
			pg[i] = fma(d, h[i - 1], pg[i]);
			d *= pz[i];
		});
		adj[0] += d;
		pg[0] = fma(d, T(1) / T(Prefix + 1), pg[0]);

		if constexpr (MaxD > 0) {
			static_for<Prefix>([&]<int I>() {
				const int let_i = letters[I];
				const T val = pg[I];
				static_for<MaxD>([&]<int C>() { if (C == let_i) grad[C] += val; });
			});
		} else {
			static_for<Prefix>([&]<int I>() { myAtomicAdd(dst_smem + letters[I], pg[I]); });
			if (!uniform_warp_tile) {
				static_for<TileC>([&]<int K>() {
					if (c0 + K < dim) myAtomicAdd(dst_smem + c0 + K, top_g[K]);
				});
			}
		}
	}
};

// =========================================================================
// 6. Unified Tree Forward & Backward Kernels (Shared by FastTree & RegTree!)
// =========================================================================

template<typename T, typename State>
__global__ __launch_bounds__(128, State::min_blocks)
void tree_fwd_kernel(
	const T* __restrict__ path,
	T* __restrict__ out,
	uint64_t batch_offset,
	uint64_t count,
	int dim,
	int total_steps,
	int num_chunks,
	int chunk_size,
	uint64_t sig_stride,
	uint64_t prefix_words,
	uint64_t total_threads,
	SignaturePath<T> input,
	int group_threads,
	int groups_per_block,
	bool scalar_term
) {
	const ChunkTask tk = (total_threads <= 128)
		? decode_chunk_task_<true>(count, total_steps, num_chunks, input.lead_lag, group_threads, groups_per_block)
		: decode_chunk_task_<false>(count, total_steps, num_chunks, input.lead_lag, group_threads, groups_per_block);
	const bool active = tk.valid_t && (tk.tid_in_sample < total_threads);

	State st;
	if (active) st.init(tk.tid_in_sample, dim, prefix_words);

	extern __shared__ char raw_smem[];
	T* inc_buf = reinterpret_cast<T*>(raw_smem) + static_cast<size_t>(tk.grp_in_blk) * chunk_size * dim;
	const T* bp = tk.valid_t ? (path + (batch_offset + tk.local_b) * input.stride) : nullptr;

	for (int start = 0; start < tk.max_steps; start += chunk_size) {
		const int cnt = max(0, min(chunk_size, tk.steps - start));
		__syncthreads();
		if (tk.valid_t && cnt > 0)
			load_inc_chunk_<T>(inc_buf, bp, input, dim, tk.s0 + start, cnt, tk.lid, tk.stride_t);
		__syncthreads();
		if (active && cnt > 0) {
			for (int s = 0; s < cnt; ++s) st.update(inc_buf + s * dim, dim);
		}
	}
	if (active) {
		const uint64_t dst_idx = (num_chunks > 1) ? tk.local_task : (batch_offset + tk.local_b);
		st.store(out + dst_idx * sig_stride, tk.tid_in_sample, dim, prefix_words, scalar_term);
	}
}

template<typename T, typename State, bool SINGLE_BLOCK>
__global__ __launch_bounds__(128, State::min_blocks)
void tree_bwd_kernel(
	const T* __restrict__ path,
	const T* __restrict__ sig,
	const T* __restrict__ seeds,
	T* __restrict__ out_or_inc,
	T* __restrict__ seam_buf,
	uint64_t batch_offset,
	uint64_t count,
	int dim,
	int total_steps,
	int num_chunks,
	int chunk_size,
	uint64_t sig_stride,
	uint64_t prefix_words,
	uint64_t total_threads,
	SignaturePath<T> input,
	int group_threads,
	int groups_per_block,
	bool scalar_term
) {
	constexpr int MaxD = State::reg_dim;
	constexpr int TileC = State::tile_c;
	const ChunkTask tk = decode_chunk_task_<SINGLE_BLOCK>(
		count, total_steps, num_chunks, input.lead_lag, group_threads, groups_per_block);
	const bool active = tk.valid_t && (tk.tid_in_sample < total_threads);

	State st;
	const uint64_t src_idx = (num_chunks > 1) ? tk.local_task : (batch_offset + tk.local_b);
	st.load(sig + src_idx * sig_stride, seeds + src_idx * sig_stride,
		tk.tid_in_sample, dim, prefix_words, scalar_term, active);

	const int warps_per_grp = max(1, tk.stride_t >> 5);
	const int red_width = min(32, tk.stride_t);
	const unsigned shfl_mask = (red_width == 16)
		? (((threadIdx.x & 31) < 16) ? 0x0000ffffu : 0xffff0000u)
		: 0xffffffffu;
	const int red_mult = (MaxD > 0) ? warps_per_grp : 1;
	const int data_dim = static_cast<int>(input.dimension);
	const size_t grp_smem_elems = static_cast<size_t>(chunk_size) * dim * (1 + red_mult)
		+ (SINGLE_BLOCK ? data_dim : 0);
	extern __shared__ char raw_smem[];
	T* grp_smem = reinterpret_cast<T*>(raw_smem) + static_cast<size_t>(tk.grp_in_blk) * grp_smem_elems;
	T* inc_buf = grp_smem;
	T* red_buf = inc_buf + static_cast<size_t>(chunk_size) * dim;
	T* prev_dZ = SINGLE_BLOCK ? (red_buf + static_cast<size_t>(red_mult) * chunk_size * dim) : nullptr;

	const int sub_lane = tk.lid & (red_width - 1);
	const int warp_in_grp = tk.lid >> 5;
	const int lane = tk.lid & 31;

	bool uniform_warp_tile = false;
	if constexpr (MaxD == 0) {
		const int warp_tile0 = __shfl_sync(0xffffffffu, st.tile_id, 0);
		uniform_warp_tile = __all_sync(0xffffffffu, active && (st.tile_id == warp_tile0));
	}

	const T* bp = tk.valid_t ? (path + (batch_offset + tk.local_b) * input.stride) : nullptr;
	T* bo = tk.valid_t ? (SINGLE_BLOCK
		? (out_or_inc + (batch_offset + tk.local_b) * input.stride)
		: (out_or_inc + tk.local_b * static_cast<uint64_t>(total_steps) * dim + static_cast<uint64_t>(tk.s0) * dim))
		: nullptr;

	for (int end_max = tk.max_steps; end_max > 0; end_max -= chunk_size) {
		const int start = max(0, end_max - chunk_size);
		const int end = min(tk.steps, end_max);
		const int cnt = max(0, end - start);
		__syncthreads();
		if (tk.valid_t && cnt > 0) {
			load_inc_chunk_<T>(inc_buf, bp, input, dim, tk.s0 + start, cnt, tk.lid, tk.stride_t);
			if constexpr (MaxD == 0) {
				const int tot = cnt * dim;
				for (int i = tk.lid; i < tot; i += tk.stride_t) red_buf[i] = T(0);
			}
		}
		__syncthreads();

		for (int s = cnt - 1; s >= 0; --s) {
			T g[(MaxD > 0) ? MaxD : 1];
			T top_g[(MaxD == 0) ? TileC : 1];
			if constexpr (MaxD > 0) { static_for<MaxD>([&]<int C>() { g[C] = T(0); }); }
			else { static_for<TileC>([&]<int K>() { top_g[K] = T(0); }); }

			if (active) st.step(inc_buf + s * dim, dim, g, top_g, red_buf + s * dim, uniform_warp_tile);

			if constexpr (MaxD > 0) {
				static_for<MaxD>([&]<int C>() {
					if (C < dim) {
						T v = g[C];
						if (red_width == 16) {
							#pragma unroll
							for (int sh = 8; sh > 0; sh >>= 1) v += __shfl_down_sync(shfl_mask, v, sh, 16);
						} else {
							#pragma unroll
							for (int sh = 16; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffffu, v, sh);
						}
						if (sub_lane == 0 && tk.valid_t)
							red_buf[(s * dim + C) * warps_per_grp + warp_in_grp] = v;
					}
				});
			} else if (uniform_warp_tile) {
				T* dst = red_buf + s * dim;
				static_for<TileC>([&]<int K>() {
					if (st.c0 + K < dim) {
						T v = top_g[K];
						#pragma unroll
						for (int sh = 16; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffffu, v, sh);
						if (lane == 0) myAtomicAdd(dst + st.c0 + K, v);
					}
				});
			}
		}

		__syncthreads();
		if (tk.valid_t && cnt > 0) {
			if constexpr (SINGLE_BLOCK) {
				if constexpr (MaxD > 0) {
					if (warps_per_grp > 1) {
						const int tot = cnt * dim;
						for (int i = tk.lid; i < tot; i += tk.stride_t) {
							T v = T(0);
							for (int wi = 0; wi < warps_per_grp; ++wi) v += red_buf[i * warps_per_grp + wi];
							inc_buf[i] = v;
						}
						__syncthreads();
					}
				}
				const T* dz = (MaxD > 0 && warps_per_grp > 1) ? inc_buf : red_buf;
				single_block_writeback_<T>(
					dz, prev_dZ, bo, seam_buf, tk.local_task, tk.c_idx, num_chunks,
					tk.s0, tk.steps, start, cnt, dim, data_dim, input.lead_lag, tk.lid, tk.stride_t);
			} else {
				const int tot = cnt * dim;
				for (int i = tk.lid; i < tot; i += tk.stride_t) {
					T v;
					if constexpr (MaxD > 0) {
						v = T(0);
						for (int wi = 0; wi < warps_per_grp; ++wi) v += red_buf[i * warps_per_grp + wi];
					} else {
						v = red_buf[i];
					}
					myAtomicAdd(bo + static_cast<uint64_t>(start) * dim + i, v);
				}
			}
		} else if constexpr (SINGLE_BLOCK) {
			if constexpr (MaxD > 0) { if (warps_per_grp > 1) __syncthreads(); }
			__syncthreads();
		}
	}
}

// =========================================================================
// 7. Unified Launch Planners & Dispatchers
// =========================================================================

inline void pick_packing_(uint64_t tasks, uint64_t tot_threads, bool allow_subwarp, int& gt, int& gpb) {
	if (allow_subwarp && tot_threads <= 16 && tasks >= 96) gt = 16;
	else if (tot_threads <= 32) gt = 32;
	else if (tot_threads <= 64) gt = 64;
	else gt = 128;
	const int max_gpb = 128 / gt;
	gpb = (gt == 16) ? 2 : 1;
	while (gpb * 2 <= max_gpb && (tasks + gpb * 2 - 1) / (gpb * 2) >= 48) gpb *= 2;
}

template<typename T>
inline int pick_time_chunks_(
	uint64_t batch_size, int unit_steps, int t_steps, int degree,
	uint64_t sig_stride, uint64_t blocks_per_sample, bool backward
) {
	if (unit_steps < 128) return 1;
	int C = 1;
	const uint64_t target = (blocks_per_sample == 1 && unit_steps >= 512)
		? ((batch_size == 1) ? 32ULL : 128ULL)
		: ((batch_size == 1) ? 32ULL : 48ULL);
	if (unit_steps >= 192 && batch_size * blocks_per_sample < target && sig_stride <= 16384) {
		const uint64_t need = (target + batch_size * blocks_per_sample - 1) / (batch_size * blocks_per_sample);
		C = static_cast<int>(std::min<uint64_t>(32ULL, need));
		C = std::min(C, unit_steps / 64);
	}
	if constexpr (std::is_same_v<T, float>) {
		if (backward && t_steps >= 512 && degree >= 4 && sig_stride <= 65536) {
			const int acc_c = std::min(32, std::min(unit_steps / 32, (t_steps + 255) / 256));
			C = std::max(C, acc_c);
		}
	}
	if (C <= 1) return 1;
	const size_t per_sample_per_chunk = static_cast<size_t>(sig_stride) * (backward ? 3 : 1) * sizeof(T);
	const size_t cap_per_sample = size_t(32) << 20;
	if (per_sample_per_chunk > 0 && static_cast<size_t>(C) * per_sample_per_chunk > cap_per_sample)
		C = static_cast<int>(cap_per_sample / per_sample_per_chunk);
	return std::max(1, C);
}

template<typename T, typename FwdState>
void emit_tree_fwd_chunks_(
	const T* path, T* dst, uint64_t off, uint64_t sz, int t_dim, int t_steps, int C,
	uint64_t sig_stride, uint64_t pw, uint64_t tot, SignaturePath<T> input, bool scalar_term, cudaStream_t stream
) {
	const uint64_t tasks = sz * static_cast<uint64_t>(C);
	const int unit_total = input.lead_lag ? (t_steps >> 1) : t_steps;
	const int max_steps = input.lead_lag ? (((unit_total + C - 1) / C) << 1) : ((t_steps + C - 1) / C);
	const size_t step_bytes = static_cast<size_t>(t_dim) * sizeof(T);
	if (tot <= 128) {
		int gt, gpb;
		pick_packing_(tasks, tot, true, gt, gpb);
		while (gpb > 1 && static_cast<size_t>(gpb) * step_bytes > CUDA_BASE_DYNAMIC_SMEM) gpb /= 2;
		const int max_ch = static_cast<int>(CUDA_BASE_DYNAMIC_SMEM / (static_cast<size_t>(gpb) * step_bytes));
		const int chunk = std::max(1, std::min(max_steps, std::min(128, max_ch)));
		const size_t sm = static_cast<size_t>(gpb) * chunk * step_bytes;
		if (gpb > 1) {
			tree_fwd_kernel<T, FwdState><<<static_cast<unsigned int>((tasks + gpb - 1) / gpb), gt * gpb, sm, stream>>>(
				path, dst, off, sz, t_dim, t_steps, C, chunk, sig_stride, pw, tot, input, gt, gpb, scalar_term);
		} else {
			for (uint64_t sub = 0; sub < sz;) {
				const uint64_t b_cnt = std::min<uint64_t>(sz - sub, std::max<uint64_t>(1, CUDA_BATCH_GRID_CAPACITY / static_cast<uint64_t>(C)));
				const auto g = make_cuda_batch_grid_chunk(1, b_cnt * static_cast<uint64_t>(C), 0);
				tree_fwd_kernel<T, FwdState><<<g.grid, gt, sm, stream>>>(
					path, dst + (C > 1 ? sub * static_cast<size_t>(C) * sig_stride : 0),
					off + sub, b_cnt, t_dim, t_steps, C, chunk, sig_stride, pw, tot, input, gt, 1, scalar_term);
				sub += b_cnt;
			}
		}
	} else {
		const uint64_t bps = (tot + 127) / 128;
		const int chunk = std::max(1, std::min(max_steps, std::min(128, static_cast<int>(CUDA_BASE_DYNAMIC_SMEM / step_bytes))));
		const size_t sm = static_cast<size_t>(chunk) * step_bytes;
		for (uint64_t sub = 0; sub < sz;) {
			const uint64_t b_cnt = std::min<uint64_t>(sz - sub, std::max<uint64_t>(1, CUDA_BATCH_GRID_CAPACITY / static_cast<uint64_t>(C)));
			const auto g = make_cuda_batch_grid_chunk(bps, b_cnt * static_cast<uint64_t>(C), 0);
			tree_fwd_kernel<T, FwdState><<<g.grid, 128, sm, stream>>>(
				path, dst + (C > 1 ? sub * static_cast<size_t>(C) * sig_stride : 0),
				off + sub, b_cnt, t_dim, t_steps, C, chunk, sig_stride, pw, tot, input, 128, 1, scalar_term);
			sub += b_cnt;
		}
	}
}

template<typename T, typename FwdState>
bool launch_tree_fwd_(
	const T* path, T* out, uint64_t batch_size, int t_dim, int t_steps, uint64_t sig_stride,
	SignaturePath<T> input, bool scalar_term, cudaStream_t stream
) {
	if (static_cast<size_t>(t_dim) * sizeof(T) > CUDA_BASE_DYNAMIC_SMEM) return false;
	const uint64_t tot = FwdState::total_threads(t_dim);
	const uint64_t bps = (tot + 127) / 128;
	if (bps > CUDA_GRID_X_LIMIT) return false;
	const uint64_t pw = FwdState::prefix_words(t_dim);
	const int unit_steps = input.lead_lag ? (t_steps >> 1) : t_steps;
	const int C = pick_time_chunks_<T>(batch_size, unit_steps, t_steps, FwdState::degree_v, sig_stride, bps, false);

	if (C <= 1) {
		emit_tree_fwd_chunks_<T, FwdState>(path, out, 0, batch_size, t_dim, t_steps, 1, sig_stride, pw, tot, input, scalar_term, stream);
		check_cuda_kernel_launch();
		return true;
	}

	const uint64_t n_elems = sig_stride - (scalar_term ? 1 : 0);
	const size_t smem_need = static_cast<size_t>(2) * n_elems * sizeof(T);
	const bool use_smem = (smem_need <= CUDA_BASE_DYNAMIC_SMEM);
	const size_t row_bytes = checked_cuda_size_mul(
		static_cast<size_t>(C) * sig_stride + (use_smem ? 0 : 2 * n_elems), sizeof(T), "CUDA signature chunked forward");
	const uint64_t cap = std::max<uint64_t>(1, std::min<uint64_t>(batch_size, (size_t(64) << 20) / std::max<size_t>(1, row_bytes)));

	auto& workspaces = signature_horner_workspaces();
	std::lock_guard lock(workspaces.mutex);
	int device = 0;
	CUDA_CHECK(cudaGetDevice(&device));
	auto& buffer = workspaces.devices[device];
	T* ws = reinterpret_cast<T*>(acquire_sig_workspace_(buffer, cap * row_bytes, "CUDA signature chunked forward"));
	for (uint64_t off = 0; off < batch_size;) {
		const uint64_t sz = std::min<uint64_t>(cap, batch_size - off);
		T* chunk_sigs = ws;
		T* g_scratch = use_smem ? nullptr : (chunk_sigs + sz * static_cast<size_t>(C) * sig_stride);
		emit_tree_fwd_chunks_<T, FwdState>(path, chunk_sigs, off, sz, t_dim, t_steps, C, sig_stride, pw, tot, input, scalar_term, stream);
		for (uint64_t sub = 0; sub < sz;) {
			const auto cchunk = make_cuda_batch_grid_chunk(1, off + sz, off + sub);
			if (use_smem) {
				chen_chunk_scan_kernel<T, true, false><<<cchunk.grid, 256, smem_need, stream>>>(
					chunk_sigs + sub * static_cast<size_t>(C) * sig_stride, nullptr, out, nullptr, nullptr,
					C, t_dim, FwdState::degree_v, sig_stride, scalar_term, cchunk.offset, cchunk.size);
			} else {
				chen_chunk_scan_kernel<T, false, false><<<cchunk.grid, 256, 0, stream>>>(
					chunk_sigs + sub * static_cast<size_t>(C) * sig_stride, nullptr, out, nullptr,
					g_scratch + sub * 2 * n_elems,
					C, t_dim, FwdState::degree_v, sig_stride, scalar_term, cchunk.offset, cchunk.size);
			}
			sub += cchunk.size;
		}
		off += sz;
	}
	check_cuda_kernel_launch();
	return true;
}

template<typename T, typename FwdState, typename BwdState>
bool launch_tree_bwd_(
	const T* path, const T* sig, const T* seeds, T* out, uint64_t batch_size,
	int t_dim, int t_steps, uint64_t sig_stride, SignaturePath<T> input, bool scalar_term, cudaStream_t stream
) {
	const uint64_t tot_b = BwdState::total_threads(t_dim);
	const bool single_blk = (tot_b <= 128);
	const uint64_t bps = (tot_b + 127) / 128;
	if (bps > CUDA_GRID_X_LIMIT) return false;

	const int min_ch = input.lead_lag ? 2 : 1;
	const int worst_red = (BwdState::reg_dim > 0) ? 4 : 1;
	const size_t min_smem = (static_cast<size_t>(min_ch) * t_dim * (1 + worst_red)
		+ (single_blk ? input.dimension : 0)) * sizeof(T);
	if (min_smem > CUDA_BASE_DYNAMIC_SMEM) return false;

	const uint64_t pw_b = BwdState::prefix_words(t_dim);
	const uint64_t tot_f = FwdState::total_threads(t_dim);
	const uint64_t pw_f = FwdState::prefix_words(t_dim);
	const int orig_steps = input.lead_lag ? (t_steps >> 1) : t_steps;
	const int orig_length = orig_steps + 1;
	const int data_dim = static_cast<int>(input.dimension);
	const int C = pick_time_chunks_<T>(batch_size, orig_steps, t_steps, BwdState::degree_v, sig_stride, bps, true);

	auto emit_bwd = [&](const T* sig_in, const T* adj_in, T* dst, T* seam_buf, uint64_t off, uint64_t sz, int nc) {
		const uint64_t tasks = sz * static_cast<uint64_t>(nc);
		const int max_steps = input.lead_lag ? (((orig_steps + nc - 1) / nc) << 1) : ((t_steps + nc - 1) / nc);
		if (single_blk) {
			if constexpr (BwdState::can_single_block) {
				int gt, gpb;
				pick_packing_(tasks, tot_b, true, gt, gpb);
				const int wpg = std::max(1, gt >> 5);
				const int red_m = (BwdState::reg_dim > 0) ? wpg : 1;
				const size_t per_step = static_cast<size_t>(t_dim) * (1 + red_m) * sizeof(T);
				const size_t extra = static_cast<size_t>(data_dim) * sizeof(T);
				while (gpb > 1 && static_cast<size_t>(gpb) * (min_ch * per_step + extra) > CUDA_BASE_DYNAMIC_SMEM)
					gpb /= 2;
				int chunk = std::min(max_steps, std::min(32, static_cast<int>((CUDA_BASE_DYNAMIC_SMEM / gpb - extra) / per_step)));
				if (input.lead_lag && (chunk & 1)) chunk = std::max(2, chunk - 1);
				chunk = std::max(min_ch, chunk);
				const size_t sm = static_cast<size_t>(gpb) * (static_cast<size_t>(chunk) * per_step + extra);
				if (gpb > 1) {
					tree_bwd_kernel<T, BwdState, true><<<static_cast<unsigned int>((tasks + gpb - 1) / gpb), gt * gpb, sm, stream>>>(
						path, sig_in, adj_in, dst, seam_buf, off, sz, t_dim, t_steps, nc, chunk,
						sig_stride, pw_b, tot_b, input, gt, gpb, scalar_term);
				} else {
					const auto g = make_cuda_batch_grid_chunk(1, tasks, 0);
					tree_bwd_kernel<T, BwdState, true><<<g.grid, gt, sm, stream>>>(
						path, sig_in, adj_in, dst, seam_buf, off, sz, t_dim, t_steps, nc, chunk,
						sig_stride, pw_b, tot_b, input, gt, 1, scalar_term);
				}
			}
		} else {
			if constexpr (BwdState::can_multi_block) {
				const int red_m = (BwdState::reg_dim > 0) ? 4 : 1;
				const size_t per_step = static_cast<size_t>(t_dim) * (1 + red_m) * sizeof(T);
				int chunk = std::min(max_steps, std::min(32, static_cast<int>(CUDA_BASE_DYNAMIC_SMEM / per_step)));
				if (input.lead_lag && (chunk & 1)) chunk = std::max(2, chunk - 1);
				chunk = std::max(min_ch, chunk);
				const size_t sm = static_cast<size_t>(chunk) * per_step;
				const auto g = make_cuda_batch_grid_chunk(bps, tasks, 0);
				tree_bwd_kernel<T, BwdState, false><<<g.grid, 128, sm, stream>>>(
					path, sig_in, adj_in, dst, nullptr, off, sz, t_dim, t_steps, nc, chunk,
					sig_stride, pw_b, tot_b, input, 128, 1, scalar_term);
			}
		}
	};

	if (C <= 1 && single_blk) {
		emit_bwd(sig, seeds, out, nullptr, 0, batch_size, 1);
		check_cuda_kernel_launch();
		return true;
	}

	const uint64_t n_elems = sig_stride - (scalar_term ? 1 : 0);
	const size_t smem_need = static_cast<size_t>(2) * n_elems * sizeof(T);
	const bool use_smem = (smem_need <= CUDA_BASE_DYNAMIC_SMEM);
	size_t row_elems = 0;
	if (C > 1) {
		row_elems = checked_cuda_size_add(row_elems,
			checked_cuda_size_mul(static_cast<size_t>(3) * C, sig_stride, "CUDA signature backprop"),
			"CUDA signature backprop");
		if (single_blk)
			row_elems = checked_cuda_size_add(row_elems, static_cast<size_t>(2) * C * data_dim, "CUDA signature backprop");
		if (!use_smem)
			row_elems = checked_cuda_size_add(row_elems, 2 * n_elems, "CUDA signature backprop");
	}
	if (!single_blk) {
		row_elems = checked_cuda_size_add(row_elems,
			checked_cuda_size_mul(static_cast<size_t>(t_steps), t_dim, "CUDA signature backprop"),
			"CUDA signature backprop");
	}
	const size_t row_bytes = checked_cuda_size_mul(row_elems, sizeof(T), "CUDA signature backprop");
	const uint64_t cap = std::max<uint64_t>(1, std::min<uint64_t>(batch_size, (size_t(128) << 20) / std::max<size_t>(1, row_bytes)));

	auto& workspaces = signature_horner_workspaces();
	std::lock_guard lock(workspaces.mutex);
	int device = 0;
	CUDA_CHECK(cudaGetDevice(&device));
	auto& buffer = workspaces.devices[device];
	T* ws = reinterpret_cast<T*>(acquire_sig_workspace_(buffer, cap * row_bytes, "CUDA signature backprop"));

	const uint64_t conv_gx = (static_cast<uint64_t>(orig_length) * data_dim + 255) / 256;
	for (uint64_t off = 0; off < batch_size;) {
		const uint64_t sz = std::min<uint64_t>(cap, batch_size - off);
		T* ptr = ws;
		T *chunk_sigs = nullptr, *prefix_sigs = nullptr, *chunk_adjs = nullptr, *seam_buf = nullptr, *g_scratch = nullptr, *inc_grad = nullptr;
		if (C > 1) {
			const size_t cs_elems = sz * static_cast<size_t>(C) * sig_stride;
			chunk_sigs = ptr; ptr += cs_elems;
			prefix_sigs = ptr; ptr += cs_elems;
			chunk_adjs = ptr; ptr += cs_elems;
			if (single_blk) { seam_buf = ptr; ptr += sz * static_cast<size_t>(2) * C * data_dim; }
			if (!use_smem) { g_scratch = ptr; ptr += sz * 2 * n_elems; }

			emit_tree_fwd_chunks_<T, FwdState>(path, chunk_sigs, off, sz, t_dim, t_steps, C, sig_stride, pw_f, tot_f, input, scalar_term, stream);
			for (uint64_t sub = 0; sub < sz;) {
				const auto cchunk = make_cuda_batch_grid_chunk(1, off + sz, off + sub);
				if (use_smem) {
					chen_chunk_scan_kernel<T, true, true><<<cchunk.grid, 256, smem_need, stream>>>(
						chunk_sigs + sub * static_cast<size_t>(C) * sig_stride, seeds,
						prefix_sigs + sub * static_cast<size_t>(C) * sig_stride,
						chunk_adjs + sub * static_cast<size_t>(C) * sig_stride,
						nullptr, C, t_dim, BwdState::degree_v, sig_stride, scalar_term, cchunk.offset, cchunk.size);
				} else {
					chen_chunk_scan_kernel<T, false, true><<<cchunk.grid, 256, 0, stream>>>(
						chunk_sigs + sub * static_cast<size_t>(C) * sig_stride, seeds,
						prefix_sigs + sub * static_cast<size_t>(C) * sig_stride,
						chunk_adjs + sub * static_cast<size_t>(C) * sig_stride,
						g_scratch + sub * 2 * n_elems, C, t_dim, BwdState::degree_v, sig_stride, scalar_term,
						cchunk.offset, cchunk.size);
				}
				sub += cchunk.size;
			}
		}
		if (!single_blk) {
			inc_grad = ptr;
			CUDA_CHECK(cudaMemsetAsync(inc_grad, 0, sz * static_cast<size_t>(t_steps) * t_dim * sizeof(T), stream));
		}

		emit_bwd((C > 1) ? prefix_sigs : sig, (C > 1) ? chunk_adjs : seeds,
			single_blk ? out : inc_grad, seam_buf, off, sz, C);

		if (single_blk && C > 1) {
			const uint64_t seam_tot = sz * static_cast<uint64_t>(C - 1) * data_dim;
			fix_chunk_seams_kernel<T><<<make_cuda_1d_grid(seam_tot, 128), 128, 0, stream>>>(
				seam_buf, out, off, sz, orig_steps, C, data_dim);
		} else if (!single_blk) {
			for (uint64_t sub = 0; sub < sz;) {
				const auto cv = make_cuda_batch_grid_chunk(conv_gx, off + sz, off + sub);
				increment_to_path_grad_batch_ker<T><<<cv.grid, 256, 0, stream>>>(
					inc_grad + sub * static_cast<size_t>(t_steps) * t_dim, out,
					orig_length, t_dim, input, cv.offset, cv.size);
				sub += cv.size;
			}
		}
		off += sz;
	}
	check_cuda_kernel_launch();
	return true;
}

template<typename T>
bool try_forward(
	const T* path, T* out, uint64_t batch_size, int t_dim, int degree,
	int t_steps, uint64_t sig_stride, SignaturePath<T> input, bool scalar_term, cudaStream_t stream = nullptr
) {
	if (degree == 2) {
		forward_degree_two<T>(path, out, batch_size, t_dim, t_steps, sig_stride, input, scalar_term, stream);
		return true;
	}
	if (degree < 3 || t_dim < 2) return false;

	#define LAUNCH_FT_F(D, M, R) case M: return launch_tree_fwd_<T, FastTreeFwd<T, D, M, R>>(path, out, batch_size, t_dim, t_steps, sig_stride, input, scalar_term, stream);
	if (t_dim == 2) {
		switch (degree) {
			LAUNCH_FT_F(2, 4, 2)  LAUNCH_FT_F(2, 5, 3)  LAUNCH_FT_F(2, 6, 4)
			LAUNCH_FT_F(2, 7, 4)  LAUNCH_FT_F(2, 8, 4)  LAUNCH_FT_F(2, 9, 4)
			LAUNCH_FT_F(2, 10, 4) LAUNCH_FT_F(2, 11, 4) LAUNCH_FT_F(2, 12, 4)
			LAUNCH_FT_F(2, 13, 4) LAUNCH_FT_F(2, 14, 4) LAUNCH_FT_F(2, 15, 4)
			LAUNCH_FT_F(2, 16, 4)
			default: break;
		}
	} else if (t_dim == 3) {
		switch (degree) {
			LAUNCH_FT_F(3, 4, 2)  LAUNCH_FT_F(3, 5, 3)  LAUNCH_FT_F(3, 6, 3)
			LAUNCH_FT_F(3, 7, 3)  LAUNCH_FT_F(3, 8, 3)  LAUNCH_FT_F(3, 9, 3)
			LAUNCH_FT_F(3, 10, 3) LAUNCH_FT_F(3, 11, 3) LAUNCH_FT_F(3, 12, 3)
			default: break;
		}
	} else if (t_dim == 4) {
		switch (degree) {
			LAUNCH_FT_F(4, 4, 2) LAUNCH_FT_F(4, 5, 2) LAUNCH_FT_F(4, 6, 2)
			LAUNCH_FT_F(4, 7, 2) LAUNCH_FT_F(4, 8, 2)
			default: break;
		}
	}
	#undef LAUNCH_FT_F

	#define LAUNCH_RT_F(P, TC) case (P + 1): return launch_tree_fwd_<T, RegTreeFwd<T, P, TC>>(path, out, batch_size, t_dim, t_steps, sig_stride, input, scalar_term, stream);
	if (t_dim <= 4) {
		switch (degree) { LAUNCH_RT_F(2, 4) default: break; }
	} else if (t_dim <= 8) {
		switch (degree) {
			LAUNCH_RT_F(2, 8) LAUNCH_RT_F(3, 8) LAUNCH_RT_F(4, 8)
			LAUNCH_RT_F(5, 8) LAUNCH_RT_F(6, 8) LAUNCH_RT_F(7, 8) LAUNCH_RT_F(8, 8)
			default: break;
		}
	} else if (t_dim <= 16) {
		switch (degree) {
			LAUNCH_RT_F(2, 16) LAUNCH_RT_F(3, 16) LAUNCH_RT_F(4, 16) LAUNCH_RT_F(5, 8)
			default: break;
		}
	} else {
		switch (degree) {
			LAUNCH_RT_F(2, 8) LAUNCH_RT_F(3, 8) LAUNCH_RT_F(4, 8)
			default: break;
		}
	}
	#undef LAUNCH_RT_F
	return false;
}

template<typename T>
bool try_backward(
	const T* path, T* out, const T* sig, const T* seeds, uint64_t batch_size,
	int t_dim, int degree, int t_steps, uint64_t sig_stride, SignaturePath<T> input,
	bool scalar_term, cudaStream_t stream
) {
	if (degree == 2) {
		backward_degree_two<T>(path, seeds, out, batch_size, t_dim, t_steps + 1, sig_stride, input, scalar_term, stream);
		return true;
	}
	if (degree < 3 || t_dim < 2) return false;

	constexpr uint64_t min_1thread_batch = std::is_same_v<T, double> ? 512ULL : 128ULL;
	if (!input.lead_lag && t_dim == 3 && degree == 3 && batch_size >= min_1thread_batch && t_steps <= 512) {
		const uint64_t gx = (batch_size + 127) / 128;
		if (gx <= CUDA_GRID_X_LIMIT) {
			bwd_1thread_d3_m3_kernel<T><<<static_cast<unsigned int>(gx), 128, 0, stream>>>(
				path, sig, seeds, out, batch_size, t_steps, sig_stride, input, scalar_term);
			check_cuda_kernel_launch();
			return true;
		}
	}

	#define LAUNCH_FT_B(D, M, RF, RB) case M: return launch_tree_bwd_<T, FastTreeFwd<T, D, M, RF>, FastTreeBwd<T, D, M, RB>>(path, sig, seeds, out, batch_size, t_dim, t_steps, sig_stride, input, scalar_term, stream);
	if (t_dim == 2) {
		switch (degree) {
			LAUNCH_FT_B(2, 4, 2, 2)  LAUNCH_FT_B(2, 5, 3, 3)  LAUNCH_FT_B(2, 6, 4, 3)
			LAUNCH_FT_B(2, 7, 4, 3)  LAUNCH_FT_B(2, 8, 4, 3)  LAUNCH_FT_B(2, 9, 4, 4)
			LAUNCH_FT_B(2, 10, 4, 4) LAUNCH_FT_B(2, 11, 4, 4) LAUNCH_FT_B(2, 12, 4, 4)
			LAUNCH_FT_B(2, 13, 4, 4) LAUNCH_FT_B(2, 14, 4, 4) LAUNCH_FT_B(2, 15, 4, 4)
			LAUNCH_FT_B(2, 16, 4, 4)
			default: break;
		}
	} else if (t_dim == 3) {
		if constexpr (std::is_same_v<T, float>) {
			switch (degree) {
				case 4:
					if (batch_size >= 128 || t_steps >= 256)
						return launch_tree_bwd_<T, FastTreeFwd<T, 3, 4, 2>, FastTreeBwd<T, 3, 4, 2>>(path, sig, seeds, out, batch_size, t_dim, t_steps, sig_stride, input, scalar_term, stream);
					break;
				LAUNCH_FT_B(3, 5, 3, 2)  LAUNCH_FT_B(3, 6, 3, 3)  LAUNCH_FT_B(3, 7, 3, 3)
				LAUNCH_FT_B(3, 8, 3, 3)  LAUNCH_FT_B(3, 9, 3, 3)  LAUNCH_FT_B(3, 10, 3, 3)
				LAUNCH_FT_B(3, 11, 3, 3) LAUNCH_FT_B(3, 12, 3, 3)
				default: break;
			}
		} else {
			switch (degree) {
				case 4:
					if (batch_size >= 128 || t_steps >= 256)
						return launch_tree_bwd_<T, FastTreeFwd<T, 3, 4, 2>, FastTreeBwd<T, 3, 4, 2>>(path, sig, seeds, out, batch_size, t_dim, t_steps, sig_stride, input, scalar_term, stream);
					break;
				LAUNCH_FT_B(3, 5, 3, 2)  LAUNCH_FT_B(3, 6, 3, 3)  LAUNCH_FT_B(3, 7, 3, 3)
				LAUNCH_FT_B(3, 8, 3, 3)  LAUNCH_FT_B(3, 9, 3, 3)  LAUNCH_FT_B(3, 10, 3, 3)
				LAUNCH_FT_B(3, 11, 3, 2) LAUNCH_FT_B(3, 12, 3, 2)
				default: break;
			}
		}
	} else if (t_dim == 4) {
		switch (degree) {
			LAUNCH_FT_B(4, 4, 2, 2) LAUNCH_FT_B(4, 5, 2, 2) LAUNCH_FT_B(4, 6, 2, 2)
			LAUNCH_FT_B(4, 7, 2, 2) LAUNCH_FT_B(4, 8, 2, 2)
			default: break;
		}
	}
	#undef LAUNCH_FT_B

	// Only instantiate reachable SINGLE_BLOCK / MULTI_BLOCK variants for each (dim-band, Prefix)
	#define LAUNCH_RT_B(P, TC, MD, CS, CM) case (P + 1): return launch_tree_bwd_<T, RegTreeFwd<T, P, TC>, RegTreeBwd<T, P, TC, MD, CS, CM>>(path, sig, seeds, out, batch_size, t_dim, t_steps, sig_stride, input, scalar_term, stream);
	if (t_dim <= 4) {
		switch (degree) {
			LAUNCH_RT_B(2, 4, 4, true, false)
			LAUNCH_RT_B(3, 4, 4, true, false)
			default: break;
		}
	} else if (t_dim <= 8) {
		switch (degree) {
			LAUNCH_RT_B(2, 8, 8, true, false)
			LAUNCH_RT_B(3, 8, 8, true, true)
			LAUNCH_RT_B(4, 8, 8, false, true)
			LAUNCH_RT_B(5, 8, 8, false, true)
			LAUNCH_RT_B(6, 8, 8, false, true)
			LAUNCH_RT_B(7, 8, 8, false, true)
			LAUNCH_RT_B(8, 8, 8, false, true)
			default: break;
		}
	} else if (t_dim <= 16) {
		switch (degree) {
			LAUNCH_RT_B(2, 16, 16, true, true)
			LAUNCH_RT_B(3, 16, 16, false, true)
			LAUNCH_RT_B(4, 16, 16, false, true)
			LAUNCH_RT_B(5, 8, 0, false, true)
			default: break;
		}
	} else {
		switch (degree) {
			LAUNCH_RT_B(2, 8, 0, false, true)
			LAUNCH_RT_B(3, 8, 0, false, true)
			LAUNCH_RT_B(4, 8, 0, false, true)
			default: break;
		}
	}
	#undef LAUNCH_RT_B
	return false;
}

template<typename T>
__global__ void endpoint_backward_kernel(
	T* output,
	const T* signature,
	const T* adjoint,
	uint64_t data_dim,
	uint64_t orig_length,
	uint64_t degree,
	uint64_t stride,
	uint64_t total,
	bool lead_lag,
	bool scalar
) {
	for (uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		index < total; index += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
		const uint64_t letter = index % data_dim;
		const uint64_t vertex = (index / data_dim) % orig_length;
		const uint64_t sample = index / (data_dim * orig_length);
		T value = T(0);
		if (vertex == 0 || vertex + 1 == orig_length) {
			if (degree == 1) {
				value = adjoint[sample * stride + scalar + letter];
				if (lead_lag) value += adjoint[sample * stride + scalar + data_dim + letter];
			} else {
				for (uint64_t k = 1; k <= degree; ++k) {
					const T lower = k == 1 ? T(1) : signature[sample * stride + scalar + k - 2];
					value += adjoint[sample * stride + scalar + k - 1] * lower;
				}
			}
			if (vertex == 0) value = -value;
		}
		output[index] = value;
	}
}

} // namespace cuda_horner
