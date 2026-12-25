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

DeviceWorkspacePool<std::unique_ptr<CudaBatchWorkspace<std::byte>>>& signature_horner_workspaces();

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
	const char* op_name,
	DeviceWorkspacePool<std::unique_ptr<CudaBatchWorkspace<std::byte>>>::ScopedStreamLease& lease
) {
	const size_t allocated = buffer ? buffer->capacity() * buffer->row_elements() : 0;
	if (needed_bytes > allocated) {
		lease.sync_before_free();
		buffer.reset();
		buffer = std::make_unique<CudaBatchWorkspace<std::byte>>(1, needed_bytes, op_name, 0, true);
	}
	return buffer->get();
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

}  // namespace cuda_horner
