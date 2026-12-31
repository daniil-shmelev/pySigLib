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
#include "signature/cu_ew_signature_spans.cuh"
#include "common/cu_macros.h"

// Exact substep-collapsed CUDA forward & backward kernels for uniform-clock diagonal (B=1, N=2..4)
// and 2x2 block (B=2, N=2) exponentially weighted signatures. All M dyadic substeps collapse into
// precomputed per-step coefficients once per span, removing the inner M-substep loop and global
// increments/increment_grads workspace buffers.
namespace cuda_ew {

namespace {

// Maps a CTA's threads onto `tpb` packed span tasks of `lane_stride` threads each (or 1 task when tpb == 1).
struct TaskSlot {
	uint32_t lt, lane, sub_tid, sub_stride;
	uint64_t task;
	bool task_valid, active;

	__device__ __forceinline__ TaskSlot(uint64_t group_offset, uint64_t total_tasks, uint64_t lanes, uint32_t lane_stride, uint32_t tpb) {
		const uint64_t group = group_offset + cuda_batch_index();
		lt = (tpb > 1u) ? (threadIdx.x / lane_stride) : 0u;
		lane = (tpb > 1u) ? (threadIdx.x - lt * lane_stride) : (blockIdx.x * blockDim.x + threadIdx.x);
		task = group * tpb + lt;
		task_valid = (lt < tpb) && (task < total_tasks);
		active = task_valid && (lane < lanes);
		sub_tid = (tpb > 1u) ? lane : threadIdx.x;
		sub_stride = (tpb > 1u) ? lane_stride : blockDim.x;
	}
};

template<typename T>
__device__ __forceinline__ void load_dx_chunk_(
	T* sm_dx, const EwInputs<T>& in, uint64_t path_idx, uint64_t t0, uint32_t cnt, uint32_t dim, uint32_t tid, uint32_t stride
) {
	const uint32_t total = cnt * dim;
	for (uint32_t idx = tid; idx < total; idx += stride) {
		const uint32_t s = idx / dim, c = idx - s * dim;
		const uint64_t step = t0 + s;
		sm_dx[idx] = (step < in.layout.steps) ? in.increment(path_idx, step, c) : T(0);
	}
}

template<typename T>
__device__ __forceinline__ void flush_path_grads_(
	const T* sm_dxg, T* pout_base, uint64_t t0, uint64_t steps, uint32_t cnt, uint32_t dim, uint64_t in_dim,
	uint32_t chunk, uint32_t num_warps, bool warp_buf, uint32_t tid, uint32_t stride
) {
	const uint32_t total = cnt * dim;
	for (uint32_t idx = tid; idx < total; idx += stride) {
		const uint32_t si = idx / dim, c = idx - si * dim;
		const uint64_t step = t0 + si;
		if (step < steps && c < in_dim) {
			T v = sm_dxg[idx];
			if (warp_buf) for (uint32_t w = 1u; w < num_warps; ++w) v += sm_dxg[static_cast<size_t>(w) * chunk * dim + idx];
			myAtomicAdd(pout_base + (step + 1) * in_dim + c, v);
			myAtomicAdd(pout_base + step * in_dim + c, -v);
		}
	}
}

template<typename T, int N, int TC>
__device__ __forceinline__ void precompute_b1_coeffs_(
	const T* tbase, uint64_t tstride, uint32_t M, const TiledPrefix<N, TC>& tp,
	T pf[N - 1], T pf_top[TC], T c_pre[N - 1][N - 1], T c_top[TC][N]
) {
	T prod = T(1);
	cuda_horner::static_for<N - 1>([&]<int K>() { prod *= tbase[tp.l[K] * tstride]; pf[K] = prod; });
	cuda_horner::static_for<TC>([&]<int I>() { pf_top[I] = (I < tp.valid) ? (prod * tbase[(tp.c0 + I) * tstride]) : T(0); });
	cuda_horner::static_for<N - 1>([&]<int A>() { cuda_horner::static_for<N - 1>([&]<int B>() { c_pre[A][B] = T(0); }); });
	cuda_horner::static_for<TC>([&]<int I>() { cuda_horner::static_for<N>([&]<int A>() { c_top[I][A] = T(0); }); });
	for (uint32_t m = 0; m < M; ++m) {
		T wp[N - 1], wc[TC];
		cuda_horner::static_for<N - 1>([&]<int K>() { wp[K] = tbase[tp.l[K] * tstride + 1 + m]; });
		cuda_horner::static_for<TC>([&]<int I>() { wc[I] = (I < tp.valid) ? tbase[(tp.c0 + I) * tstride + 1 + m] : T(0); });
		cuda_horner::static_for<N - 1>([&]<int A>() {
			constexpr int L = N - A;
			const T v = cuda_horner::horner_chain_eval_<T, L - 1, L, false>(c_pre[A], wp + A);
			cuda_horner::static_for<TC>([&]<int I>() { c_top[I][A] = fma(v, wc[I], c_top[I][A]); });
		});
		cuda_horner::static_for<TC>([&]<int I>() { c_top[I][N - 1] += wc[I]; });
		cuda_horner::static_for<N - 1>([&]<int A>() { cuda_horner::horner_prefix_step_<T, N - 1 - A, false>(c_pre[A], wp + A); });
	}
}

template<typename T>
__device__ __forceinline__ void precompute_b2_coeffs_(
	const T* tb0, const T* tb1, uint32_t M, bool need_c, T F0[4], T F1[4], T Wb0[4], T Wb1[4], T C[16]
) {
	cuda_horner::static_for<4>([&]<int I>() { F0[I] = tb0[I]; F1[I] = tb1[I]; Wb0[I] = T(0); Wb1[I] = T(0); });
	if (need_c) {
		cuda_horner::static_for<16>([&]<int I>() { C[I] = T(0); });
		T P[4] = { T(0), T(0), T(0), T(0) };
		for (uint32_t m = 0; m < M; ++m) {
			const T* w0 = tb0 + (1 + m) * 4, * w1 = tb1 + (1 + m) * 4;
			T h[4];
			cuda_horner::static_for<4>([&]<int I>() { h[I] = fma(T(0.5), w0[I], P[I]); });
			cuda_horner::static_for<4>([&]<int IJ>() {
				cuda_horner::static_for<4>([&]<int PQ>() {
					C[IJ * 4 + PQ] = fma(h[(IJ >> 1) * 2 + (PQ >> 1)], w1[(IJ & 1) * 2 + (PQ & 1)], C[IJ * 4 + PQ]);
				});
			});
			cuda_horner::static_for<4>([&]<int I>() { P[I] += w0[I]; Wb0[I] += w0[I]; Wb1[I] += w1[I]; });
		}
	}
	else {
		for (uint32_t m = 0; m < M; ++m) {
			const T* w1 = tb1 + (1 + m) * 4;
			cuda_horner::static_for<4>([&]<int I>() { Wb1[I] += w1[I]; });
		}
	}
}

template<typename T> __device__ __forceinline__ void mat2_mv_(const T M[4], T x0, T x1, T& y0, T& y1) {
	y0 = fma(M[0], x0, M[1] * x1); y1 = fma(M[2], x0, M[3] * x1);
}
template<typename T> __device__ __forceinline__ void mat2_mtv_(const T M[4], T x0, T x1, T& y0, T& y1) {
	y0 = fma(M[0], x0, M[2] * x1); y1 = fma(M[1], x0, M[3] * x1);
}
template<typename T> __device__ __forceinline__ void mat2_outer_add_(T out[4], T a0, T a1, T b0, T b1) {
	out[0] = fma(a0, b0, out[0]); out[1] = fma(a0, b1, out[1]);
	out[2] = fma(a1, b0, out[2]); out[3] = fma(a1, b1, out[3]);
}
// out = F0 * S * F1^T (Transpose=false) or out = F0^T * S * F1 (Transpose=true)
template<bool Transpose, typename T>
__device__ __forceinline__ void mat2_sand_(const T F0[4], const T F1[4], const T S[4], T out[4]) {
	T t[4];
	if constexpr (!Transpose) {
		mat2_mv_(F0, S[0], S[2], t[0], t[2]); mat2_mv_(F0, S[1], S[3], t[1], t[3]);
		mat2_mv_(F1, t[0], t[1], out[0], out[1]); mat2_mv_(F1, t[2], t[3], out[2], out[3]);
	}
	else {
		mat2_mtv_(F1, S[0], S[1], t[0], t[1]); mat2_mtv_(F1, S[2], S[3], t[2], t[3]);
		mat2_mtv_(F0, t[0], t[2], out[0], out[2]); mat2_mtv_(F0, t[1], t[3], out[1], out[3]);
	}
}

// =========================================================================
// 1. Collapsed B = 1, uniform clock, degrees 2..4 (Forward & Backward)
// =========================================================================

template<typename T, int N, int TC>
__global__ __launch_bounds__(128)
void ew_b1_collapsed_fwd_ker(
	EwInputs<T> in, Spans spans, const T* __restrict__ tables,
	SigRows<const T> starts, SigRows<T> ends, T* __restrict__ out,
	uint64_t offset, uint32_t chunk, uint32_t total_lanes, uint32_t lane_stride, uint32_t tpb,
	uint64_t group_offset, uint64_t total_tasks
) {
	const TaskSlot slot(group_offset, total_tasks, total_lanes, lane_stride, tpb);
	const EwLayout& layout = in.layout;
	const SignatureRows& rows = in.rows;
	const uint32_t dim = static_cast<uint32_t>(layout.dimension), M = static_cast<uint32_t>(layout.substeps), sc = rows.skip == 0 ? 1u : 0u;
	const uint64_t batch = slot.task_valid ? spans.path(slot.task) : 0, begin = slot.task_valid ? spans.begin(slot.task) : 0;
	const TiledPrefix<N, TC> tp(slot.lane, slot.active, dim);

	T pf[N - 1], pf_top[TC], c_pre[N - 1][N - 1], c_top[TC][N], sp[N - 1], st[TC];
	if (slot.active) {
		const uint64_t tstride = 1 + M;
		precompute_b1_coeffs_<T, N, TC>(tables + layout.table(batch, 0) * dim * tstride, tstride, M, tp, pf, pf_top, c_pre, c_top);
	}
	cuda_horner::static_for<N - 1>([&]<int K>() { sp[K] = T(0); });
	cuda_horner::static_for<TC>([&]<int I>() { st[I] = T(0); });
	if (slot.active && starts.data != nullptr) {
		const T* srow = starts.at(slot.task, 0);
		cuda_horner::static_for<N - 1>([&]<int K>() { sp[K] = srow[tp.pre_pos[K]]; });
		load_vec_<TC>(srow + tp.top_pos, st, tp.valid);
	}

	extern __shared__ double raw_smem[];
	T* const sm_dx = reinterpret_cast<T*>(raw_smem) + slot.lt * chunk * dim;
	const bool writes_stream = (out != nullptr) && rows.stream;
	const uint64_t row_w = rows.width();
	T* out_row = (writes_stream && slot.task_valid) ? (out + batch * rows.stride() + begin * row_w) : nullptr;

	for (uint64_t rel_t0 = 0; rel_t0 < spans.steps; rel_t0 += chunk) {
		const uint32_t cnt = static_cast<uint32_t>(min(static_cast<uint64_t>(chunk), spans.steps - rel_t0));
		if (slot.task_valid) load_dx_chunk_(sm_dx, in, offset + batch, begin + rel_t0, cnt, dim, slot.sub_tid, slot.sub_stride);
		__syncthreads();

		for (uint32_t s = 0; s < cnt; ++s) {
			const uint64_t step = begin + rel_t0 + s;
			if (slot.active && step < layout.steps) {
				const T* dx = sm_dx + s * dim;
				T d[N - 1], dxp[N - 1], q[N];
				cuda_horner::static_for<N - 1>([&]<int K>() { d[K] = pf[K] * sp[K]; dxp[K] = dx[tp.l[K]]; });
				q[N - 1] = d[N - 2];
				T suf = T(1);
				cuda_horner::static_for<N - 1>([&]<int R>() {
					constexpr int A = (N - 2) - R;
					suf *= dxp[A];
					q[A] = (A == 0) ? suf : (d[A - 1] * suf);
				});
				cuda_horner::static_for<TC>([&]<int I>() {
					if (I < tp.valid) {
						T acc = c_top[I][0] * q[0];
						cuda_horner::static_for<N - 1>([&]<int Am1>() { acc = fma(c_top[I][Am1 + 1], q[Am1 + 1], acc); });
						st[I] = fma(acc, dx[tp.c0 + I], pf_top[I] * st[I]);
					}
				});
				cuda_horner::static_for<N - 1>([&]<int K>() {
					T sk = T(1), acc = T(0);
					cuda_horner::static_for<K + 1>([&]<int R>() {
						constexpr int A = K - R;
						sk *= dxp[A];
						acc = fma(c_pre[A][K - A], (A == 0) ? sk : (d[A - 1] * sk), acc);
					});
					sp[K] = d[K] + acc;
				});
				if (writes_stream) {
					cuda_horner::static_for<N - 1>([&]<int K>() { if (K >= tp.first_owned) out_row[sc + tp.pre_pos[K]] = sp[K]; });
					store_vec_<TC>(out_row + sc + tp.top_pos, st, tp.valid);
					if (sc && slot.lane == 0u) out_row[0] = T(1);
				}
			}
			if (writes_stream) out_row += row_w;
		}
		__syncthreads();
	}

	if (slot.active && !writes_stream) {
		T* dst = (out != nullptr) ? (out + batch * row_w + sc) : (ends.data != nullptr ? ends.at(slot.task, 0) : nullptr);
		if (dst != nullptr) {
			if (out != nullptr && sc && slot.lane == 0u) *(dst - 1) = T(1);
			cuda_horner::static_for<N - 1>([&]<int K>() { if (K >= tp.first_owned) dst[tp.pre_pos[K]] = sp[K]; });
			store_vec_<TC>(dst + tp.top_pos, st, tp.valid);
		}
	}
}

template<typename T, int N, int TC, bool SPAN_GRADS_ONLY>
__global__ __launch_bounds__(128, std::is_same_v<T, float> ? 4 : 2)
void ew_b1_collapsed_bwd_ker(
	EwInputs<T> in, Spans spans, const T* __restrict__ tables,
	const T* __restrict__ states, const T* __restrict__ derivs,
	SigRows<const T> end_grads, SigRows<T> span_grads,
	T* __restrict__ path_out, T* __restrict__ table_grads,
	uint64_t offset, uint32_t chunk, uint32_t total_lanes, bool use_warp_buf,
	uint64_t task_offset, uint64_t task_count
) {
	const uint64_t local_t = cuda_batch_index();
	if (local_t >= task_count) return;
	const uint64_t task = task_offset + local_t;
	const EwLayout& layout = in.layout;
	const SignatureRows& rows = in.rows;
	const uint64_t batch = spans.path(task), begin = spans.begin(task), end = min(begin + spans.steps, layout.steps);
	const uint32_t dim = static_cast<uint32_t>(layout.dimension), M = static_cast<uint32_t>(layout.substeps), sc = rows.skip == 0 ? 1u : 0u;
	const uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x, lane_w = threadIdx.x & 31u;
	const uint32_t warp_id = threadIdx.x >> 5, num_warps = blockDim.x >> 5;
	const bool active = lane < total_lanes;
	const uint64_t in_dim = in.input.dimension, row_w = rows.width();
	const TiledPrefix<N, TC> tp(lane, active, dim);
	const bool warp_buf = (!SPAN_GRADS_ONLY) && use_warp_buf && tp.pow2_dim && tp.pow2_ct && (tp.c_tiles <= 16u);

	extern __shared__ double raw_smem[];
	T* const sm_dx = reinterpret_cast<T*>(raw_smem);
	T* const sm_dxg = SPAN_GRADS_ONLY ? nullptr : (sm_dx + chunk * dim);
	T* const warp_dxg = warp_buf ? (sm_dxg + static_cast<size_t>(warp_id) * chunk * dim) : nullptr;

	const uint64_t tbl = layout.table(batch, 0), tstride = 1 + M;
	const T* const tbase = tables + tbl * dim * tstride;
	T pf[N - 1], pf_top[TC], c_pre[N - 1][N - 1], c_top[TC][N];
	if (active) precompute_b1_coeffs_<T, N, TC>(tbase, tstride, M, tp, pf, pf_top, c_pre, c_top);

	T adj_pre[N - 1], adj_top[TC], pf_grad[N - 1], pf_top_grad[TC], c_pre_grad[N - 1][N - 1], c_top_grad[TC][N];
	cuda_horner::static_for<N - 1>([&]<int K>() { adj_pre[K] = T(0); pf_grad[K] = T(0); });
	cuda_horner::static_for<TC>([&]<int I>() { adj_top[I] = T(0); pf_top_grad[I] = T(0); });
	if constexpr (!SPAN_GRADS_ONLY) {
		cuda_horner::static_for<N - 1>([&]<int A>() { cuda_horner::static_for<N - 1>([&]<int B>() { c_pre_grad[A][B] = T(0); }); });
		cuda_horner::static_for<TC>([&]<int I>() { cuda_horner::static_for<N>([&]<int A>() { c_top_grad[I][A] = T(0); }); });
		if (active && end_grads.data != nullptr) {
			const T* eg = end_grads.at(task, 0);
			cuda_horner::static_for<N - 1>([&]<int K>() { if (K >= tp.first_owned) adj_pre[K] = eg[tp.pre_pos[K]]; });
			load_vec_<TC>(eg + tp.top_pos, adj_top, tp.valid);
		}
	}

	const T* const deriv_base = derivs + batch * rows.stride();
	const T* const state_base = SPAN_GRADS_ONLY ? nullptr : (states + batch * rows.stride());
	T* const pout_base = SPAN_GRADS_ONLY ? nullptr : (path_out + (offset + batch) * in.input.stride);

	for (uint64_t t_end = end; t_end > begin;) {
		const uint64_t t0 = (t_end - begin > chunk) ? (t_end - chunk) : begin;
		const uint32_t cnt = static_cast<uint32_t>(t_end - t0);
		load_dx_chunk_(sm_dx, in, offset + batch, t0, cnt, dim, threadIdx.x, blockDim.x);
		if constexpr (!SPAN_GRADS_ONLY) {
			const uint32_t zg = (warp_buf ? num_warps * chunk : cnt) * dim;
			for (uint32_t idx = threadIdx.x; idx < zg; idx += blockDim.x) sm_dxg[idx] = T(0);
		}
		__syncthreads();

		for (int s = static_cast<int>(cnt) - 1; s >= 0; --s) {
			const uint64_t step = t0 + static_cast<uint32_t>(s);
			T dxp_bar[N - 1], dxc_bar[TC];
			if constexpr (!SPAN_GRADS_ONLY) {
				cuda_horner::static_for<N - 1>([&]<int K>() { dxp_bar[K] = T(0); });
				cuda_horner::static_for<TC>([&]<int I>() { dxc_bar[I] = T(0); });
			}
			if (active) {
				const T* drv = deriv_base + step * row_w + sc;
				cuda_horner::static_for<N - 1>([&]<int K>() { if (K >= tp.first_owned) adj_pre[K] += drv[tp.pre_pos[K]]; });
				load_add_vec_<TC>(drv + tp.top_pos, adj_top, tp.valid);

				const T* dx = sm_dx + static_cast<uint32_t>(s) * dim;
				T dxp[N - 1], sp[N - 1], d[N - 1], st_top[TC], d_bar[N - 1];
				cuda_horner::static_for<N - 1>([&]<int K>() { dxp[K] = dx[tp.l[K]]; d_bar[K] = adj_pre[K]; });
				if constexpr (!SPAN_GRADS_ONLY) {
					const T* st_prev = step > 0 ? (state_base + (step - 1) * row_w + sc) : nullptr;
					if (st_prev != nullptr) {
						cuda_horner::static_for<N - 1>([&]<int K>() { sp[K] = st_prev[tp.pre_pos[K]]; d[K] = pf[K] * sp[K]; });
						load_vec_<TC>(st_prev + tp.top_pos, st_top, tp.valid);
					}
					else {
						cuda_horner::static_for<N - 1>([&]<int K>() { sp[K] = T(0); d[K] = T(0); });
						cuda_horner::static_for<TC>([&]<int I>() { st_top[I] = T(0); });
					}
				}

				// Pullback through prefix levels K = 0..N-2
				cuda_horner::static_for<N - 1>([&]<int K>() {
					const T g = adj_pre[K];
					T w[K + 1];
					cuda_horner::static_for<K + 1>([&]<int A>() { w[A] = g * c_pre[A][K - A]; });
					T suf = T(1);
					cuda_horner::static_for<K + 1>([&]<int R>() {
						constexpr int A = K - R;
						suf *= dxp[A];
						if constexpr (A > 0) d_bar[A - 1] = fma(w[A], suf, d_bar[A - 1]);
						if constexpr (!SPAN_GRADS_ONLY) c_pre_grad[A][K - A] = fma(g, (A == 0) ? suf : (d[A - 1] * suf), c_pre_grad[A][K - A]);
					});
					if constexpr (!SPAN_GRADS_ONLY) {
						T ls[K + 1];
						ls[0] = w[0];
						cuda_horner::static_for<K>([&]<int J>() { ls[J + 1] = fma(ls[J], dxp[J], w[J + 1] * d[J]); });
						T suf_r = T(1);
						cuda_horner::static_for<K + 1>([&]<int R>() {
							constexpr int J = K - R;
							dxp_bar[J] = fma(ls[J], suf_r, dxp_bar[J]);
							suf_r *= dxp[J];
						});
					}
				});

				// Pullback through top level N
				T q[N], tc[N];
				cuda_horner::static_for<N>([&]<int A>() { tc[A] = T(0); });
				if constexpr (!SPAN_GRADS_ONLY) {
					q[N - 1] = d[N - 2];
					T suf = T(1);
					cuda_horner::static_for<N - 1>([&]<int R>() {
						constexpr int A = (N - 2) - R;
						suf *= dxp[A];
						q[A] = (A == 0) ? suf : (d[A - 1] * suf);
					});
				}
				cuda_horner::static_for<TC>([&]<int I>() {
					if (I < tp.valid) {
						const T gN = adj_top[I], gN_dxc = gN * dx[tp.c0 + I];
						adj_top[I] = pf_top[I] * gN;
						cuda_horner::static_for<N - 1>([&]<int Am1>() { tc[Am1 + 1] = fma(gN_dxc, c_top[I][Am1 + 1], tc[Am1 + 1]); });
						if constexpr (!SPAN_GRADS_ONLY) {
							pf_top_grad[I] = fma(gN, st_top[I], pf_top_grad[I]);
							tc[0] = fma(gN_dxc, c_top[I][0], tc[0]);
							T dot = c_top[I][0] * q[0];
							cuda_horner::static_for<N>([&]<int A>() {
								c_top_grad[I][A] = fma(gN_dxc, q[A], c_top_grad[I][A]);
								if constexpr (A > 0) dot = fma(c_top[I][A], q[A], dot);
							});
							dxc_bar[I] = gN * dot;
						}
					}
				});
				T ls[N - 1];
				if constexpr (!SPAN_GRADS_ONLY) {
					ls[0] = tc[0];
					cuda_horner::static_for<N - 2>([&]<int J>() { ls[J + 1] = fma(ls[J], dxp[J], tc[J + 1] * d[J]); });
				}
				T suf = T(1);
				d_bar[N - 2] += tc[N - 1];
				cuda_horner::static_for<N - 1>([&]<int R>() {
					constexpr int J = (N - 2) - R;
					if constexpr (!SPAN_GRADS_ONLY) dxp_bar[J] = fma(ls[J], suf, dxp_bar[J]);
					suf *= dxp[J];
					if constexpr (J > 0) d_bar[J - 1] = fma(tc[J], suf, d_bar[J - 1]);
				});
				cuda_horner::static_for<N - 1>([&]<int K>() {
					if constexpr (!SPAN_GRADS_ONLY) pf_grad[K] = fma(d_bar[K], sp[K], pf_grad[K]);
					adj_pre[K] = pf[K] * d_bar[K];
				});
			}
			if constexpr (!SPAN_GRADS_ONLY) {
				T* const dst_row = (warp_buf ? warp_dxg : sm_dxg) + static_cast<uint32_t>(s) * dim;
				reduce_tiled_grads_<T, N, TC>(tp, active, warp_buf, lane_w, dst_row, dxp_bar, dxc_bar);
			}
		}

		if constexpr (!SPAN_GRADS_ONLY) {
			__syncthreads();
			flush_path_grads_(sm_dxg, pout_base, t0, layout.steps, cnt, dim, in_dim, chunk, num_warps, warp_buf, threadIdx.x, blockDim.x);
		}
		__syncthreads();
		t_end = t0;
	}

	if constexpr (SPAN_GRADS_ONLY) {
		if (active) {
			T* dst = span_grads.at(task, 0);
			cuda_horner::static_for<N - 1>([&]<int K>() { myAtomicAdd(dst + tp.pre_pos[K], adj_pre[K]); });
			store_vec_<TC>(dst + tp.top_pos, adj_top, tp.valid);
		}
	}
	else if (active && begin < end) {
		T* const tg_base = table_grads + tbl * dim * tstride;
		cuda_horner::static_for<TC>([&]<int I>() {
			if (I < tp.valid) {
				myAtomicAdd(tg_base + (tp.c0 + I) * tstride, pf_top_grad[I] * pf[N - 2]);
				pf_grad[N - 2] = fma(pf_top_grad[I], tbase[(tp.c0 + I) * tstride], pf_grad[N - 2]);
			}
		});
		T f_acc = T(0);
		cuda_horner::static_for<N - 1>([&]<int R>() {
			constexpr int K = (N - 2) - R;
			f_acc += pf_grad[K];
			myAtomicAdd(tg_base + tp.l[K] * tstride, (K == 0) ? f_acc : (f_acc * pf[K - 1]));
			f_acc *= tbase[tp.l[K] * tstride];
		});
		for (uint32_t m = M; m-- > 0;) {
			T wp[N - 1], wc[TC], dw_p[N - 1], dw_c[TC];
			cuda_horner::static_for<N - 1>([&]<int K>() { wp[K] = tbase[tp.l[K] * tstride + 1 + m]; dw_p[K] = T(0); });
			cuda_horner::static_for<TC>([&]<int I>() {
				wc[I] = (I < tp.valid) ? tbase[(tp.c0 + I) * tstride + 1 + m] : T(0);
				dw_c[I] = (I < tp.valid) ? c_top_grad[I][N - 1] : T(0);
			});
			cuda_horner::static_for<N - 1>([&]<int A>() {
				constexpr int Len = N - 1 - A, L = N - A;
				cuda_horner::horner_prefix_step_<T, Len, true>(c_pre[A], wp + A);
				T pg[Len];
				cuda_horner::horner_prefix_pullback_<T, Len>(c_pre[A], wp + A, c_pre_grad[A], pg);
				cuda_horner::static_for<Len>([&]<int K>() { dw_p[A + K] += pg[K]; });
				const T v = cuda_horner::horner_chain_eval_<T, Len, L, false>(c_pre[A], wp + A);
				T g_v = T(0);
				cuda_horner::static_for<TC>([&]<int I>() {
					if (I < tp.valid) { dw_c[I] = fma(c_top_grad[I][A], v, dw_c[I]); g_v = fma(c_top_grad[I][A], wc[I], g_v); }
				});
				horner_chain_pullback_<T, Len, L>(c_pre[A], wp + A, g_v, c_pre_grad[A], dw_p + A);
			});
			cuda_horner::static_for<N - 1>([&]<int K>() { myAtomicAdd(tg_base + tp.l[K] * tstride + 1 + m, dw_p[K]); });
			cuda_horner::static_for<TC>([&]<int I>() { if (I < tp.valid) myAtomicAdd(tg_base + (tp.c0 + I) * tstride + 1 + m, dw_c[I]); });
		}
	}
}

// =========================================================================
// 2. Collapsed B = 2, N = 2, uniform clock (Forward & Backward)
// =========================================================================

template<typename T>
__global__ __launch_bounds__(128)
void ew_b2_deg2_collapsed_fwd_ker(
	EwInputs<T> in, Spans spans, const T* __restrict__ tables,
	SigRows<const T> starts, SigRows<T> ends, T* __restrict__ out,
	uint64_t offset, uint32_t chunk, uint64_t words, uint32_t lane_stride, uint32_t tpb,
	uint64_t group_offset, uint64_t total_tasks
) {
	const TaskSlot slot(group_offset, total_tasks, words, lane_stride, tpb);
	const EwLayout& layout = in.layout;
	const SignatureRows& rows = in.rows;
	const uint32_t dim = static_cast<uint32_t>(layout.dimension), M = static_cast<uint32_t>(layout.substeps);
	const uint32_t nb = static_cast<uint32_t>(layout.blocks()), sc = rows.skip == 0 ? 1u : 0u;
	const uint64_t batch = slot.task_valid ? spans.path(slot.task) : 0, begin = slot.task_valid ? spans.begin(slot.task) : 0;
	const uint32_t b0 = slot.active ? (slot.lane / nb) : 0u, b1 = slot.active ? (slot.lane - b0 * nb) : 0u;
	const uint32_t ch0 = b0 * 2u, ch1 = b1 * 2u;
	const uint64_t pos2_r0 = dim + static_cast<uint64_t>(ch0) * dim + ch1, pos2_r1 = pos2_r0 + dim;

	T F0[4], F1[4], Wb0[4], Wb1[4], C[16], s1[2] = { T(0), T(0) }, s2[4] = { T(0), T(0), T(0), T(0) };
	if (slot.active) {
		const uint64_t tbl = layout.table(batch, 0);
		precompute_b2_coeffs_(table_block(tables, layout, tbl, b0), table_block(tables, layout, tbl, b1), M, true, F0, F1, Wb0, Wb1, C);
		if (starts.data != nullptr) {
			const T* st = starts.at(slot.task, 0);
			load_vec_<2>(st + ch0, s1); load_vec_<2>(st + pos2_r0, s2); load_vec_<2>(st + pos2_r1, s2 + 2);
		}
	}

	extern __shared__ double raw_smem[];
	T* const sm_dx = reinterpret_cast<T*>(raw_smem) + slot.lt * chunk * dim;
	const bool writes = out != nullptr;
	const uint64_t row_w = rows.width();
	T* out_row = (writes && slot.task_valid) ? (out + batch * rows.stride() + begin * row_w) : nullptr;

	for (uint64_t rel_t0 = 0; rel_t0 < spans.steps; rel_t0 += chunk) {
		const uint32_t cnt = static_cast<uint32_t>(min(static_cast<uint64_t>(chunk), spans.steps - rel_t0));
		if (slot.task_valid) load_dx_chunk_(sm_dx, in, offset + batch, begin + rel_t0, cnt, dim, slot.sub_tid, slot.sub_stride);
		__syncthreads();

		for (uint32_t si = 0; si < cnt; ++si) {
			const uint64_t step = begin + rel_t0 + si;
			if (slot.active && step < layout.steps) {
				T d1[2], r[4], u0[2], u1[2];
				mat2_mv_(F0, s1[0], s1[1], d1[0], d1[1]);
				mat2_sand_<false>(F0, F1, s2, r);
				const T* dx = sm_dx + si * dim;
				const T dx0_0 = dx[ch0], dx0_1 = dx[ch0 + 1], dx1_0 = dx[ch1], dx1_1 = dx[ch1 + 1];
				mat2_mv_(Wb0, dx0_0, dx0_1, u0[0], u0[1]);
				mat2_mv_(Wb1, dx1_0, dx1_1, u1[0], u1[1]);
				s1[0] = d1[0] + u0[0]; s1[1] = d1[1] + u0[1];
				const T p[4] = { dx0_0 * dx1_0, dx0_0 * dx1_1, dx0_1 * dx1_0, dx0_1 * dx1_1 };
				cuda_horner::static_for<4>([&]<int IJ>() {
					T acc = fma(d1[IJ >> 1], u1[IJ & 1], r[IJ]);
					cuda_horner::static_for<4>([&]<int PQ>() { acc = fma(C[IJ * 4 + PQ], p[PQ], acc); });
					s2[IJ] = acc;
				});
				if (writes) {
					if (b1 == 0u) store_vec_<2>(out_row + sc + ch0, s1);
					store_vec_<2>(out_row + sc + pos2_r0, s2); store_vec_<2>(out_row + sc + pos2_r1, s2 + 2);
					if (sc && slot.lane == 0u) out_row[0] = T(1);
				}
			}
			if (writes) out_row += row_w;
		}
		__syncthreads();
	}
	if (!writes && slot.active && ends.data != nullptr) {
		T* dst = ends.at(slot.task, 0);
		if (b1 == 0u) store_vec_<2>(dst + ch0, s1);
		store_vec_<2>(dst + pos2_r0, s2); store_vec_<2>(dst + pos2_r1, s2 + 2);
	}
}

template<typename T, bool SPAN_GRADS_ONLY>
__global__ __launch_bounds__(128)
void ew_b2_deg2_collapsed_bwd_ker(
	EwInputs<T> in, Spans spans, const T* __restrict__ tables,
	const T* __restrict__ states, const T* __restrict__ derivs,
	SigRows<const T> end_grads, SigRows<T> span_grads,
	T* __restrict__ path_out, T* __restrict__ table_grads,
	uint64_t offset, uint32_t chunk, uint64_t words, uint32_t lane_stride, uint32_t tpb,
	uint64_t group_offset, uint64_t total_tasks
) {
	const TaskSlot slot(group_offset, total_tasks, words, lane_stride, tpb);
	const EwLayout& layout = in.layout;
	const SignatureRows& rows = in.rows;
	const uint32_t dim = static_cast<uint32_t>(layout.dimension), M = static_cast<uint32_t>(layout.substeps);
	const uint32_t nb = static_cast<uint32_t>(layout.blocks()), sc = rows.skip == 0 ? 1u : 0u;
	const bool pow2_nb = (nb >= 2u) && ((nb & (nb - 1u)) == 0u);
	const uint32_t warp_lim = (tpb > 1u) ? static_cast<uint32_t>(words) : 32u;
	const uint32_t lw = (tpb > 1u) ? slot.lane : (threadIdx.x & 31u), r0 = min(nb, warp_lim);
	const uint64_t in_dim = in.input.dimension, row_w = rows.width();
	const uint64_t batch = slot.task_valid ? spans.path(slot.task) : 0, begin = slot.task_valid ? spans.begin(slot.task) : 0;
	const uint32_t b0 = slot.active ? (slot.lane / nb) : 0u, b1 = slot.active ? (slot.lane - b0 * nb) : 0u;
	const uint32_t ch0 = b0 * 2u, ch1 = b1 * 2u;
	const uint64_t pos2_r0 = dim + static_cast<uint64_t>(ch0) * dim + ch1, pos2_r1 = pos2_r0 + dim;

	extern __shared__ double raw_smem[];
	T* const sm_dx_t = reinterpret_cast<T*>(raw_smem) + slot.lt * chunk * dim;
	T* const sm_dxg_t = SPAN_GRADS_ONLY ? nullptr : (reinterpret_cast<T*>(raw_smem) + (tpb + slot.lt) * chunk * dim);

	const uint64_t tbl = slot.task_valid ? layout.table(batch, 0) : 0;
	T F0[4], F1[4], Wb0[4], Wb1[4], C[16], adj1[2] = { T(0), T(0) }, adj2[4] = { T(0), T(0), T(0), T(0) };
	T F0g[4], F1g[4], Wb0g[4], Wb1g[4], Cg[16];
	if (slot.active) precompute_b2_coeffs_(table_block(tables, layout, tbl, b0), table_block(tables, layout, tbl, b1), M, !SPAN_GRADS_ONLY, F0, F1, Wb0, Wb1, C);
	if constexpr (!SPAN_GRADS_ONLY) {
		cuda_horner::static_for<4>([&]<int I>() { F0g[I] = T(0); F1g[I] = T(0); Wb0g[I] = T(0); Wb1g[I] = T(0); });
		cuda_horner::static_for<16>([&]<int I>() { Cg[I] = T(0); });
		if (slot.active && end_grads.data != nullptr) {
			const T* eg = end_grads.at(slot.task, 0);
			if (b1 == 0u) load_vec_<2>(eg + ch0, adj1);
			load_vec_<2>(eg + pos2_r0, adj2); load_vec_<2>(eg + pos2_r1, adj2 + 2);
		}
	}

	const T* const deriv_base = slot.task_valid ? (derivs + batch * rows.stride()) : nullptr;
	const T* const state_base = (!SPAN_GRADS_ONLY && slot.task_valid) ? (states + batch * rows.stride()) : nullptr;
	T* const pout_base = (!SPAN_GRADS_ONLY && slot.task_valid) ? (path_out + (offset + batch) * in.input.stride) : nullptr;

	for (uint64_t rel_end = spans.steps; rel_end > 0;) {
		const uint64_t rel_t0 = (rel_end > chunk) ? (rel_end - chunk) : 0;
		const uint32_t cnt = static_cast<uint32_t>(rel_end - rel_t0);
		if (slot.task_valid) {
			load_dx_chunk_(sm_dx_t, in, offset + batch, begin + rel_t0, cnt, dim, slot.sub_tid, slot.sub_stride);
			if constexpr (!SPAN_GRADS_ONLY) for (uint32_t idx = slot.sub_tid; idx < cnt * dim; idx += slot.sub_stride) sm_dxg_t[idx] = T(0);
		}
		__syncthreads();

		for (int si = static_cast<int>(cnt) - 1; si >= 0; --si) {
			const uint64_t step = begin + rel_t0 + static_cast<uint32_t>(si);
			const bool step_valid = slot.active && (step < layout.steps);
			T dx0_b[2] = { T(0), T(0) }, dx1_b[2] = { T(0), T(0) };

			if (step_valid) {
				const T* drv = deriv_base + step * row_w + sc;
				if (b1 == 0u) load_add_vec_<2>(drv + ch0, adj1);
				load_add_vec_<2>(drv + pos2_r0, adj2); load_add_vec_<2>(drv + pos2_r1, adj2 + 2);

				const T* dx = sm_dx_t + static_cast<uint32_t>(si) * dim;
				const T dx0_0 = dx[ch0], dx0_1 = dx[ch0 + 1], dx1_0 = dx[ch1], dx1_1 = dx[ch1 + 1];
				T u1[2];
				mat2_mv_(Wb1, dx1_0, dx1_1, u1[0], u1[1]);
				const T d1_bar0 = fma(adj2[0], u1[0], fma(adj2[1], u1[1], adj1[0]));
				const T d1_bar1 = fma(adj2[2], u1[0], fma(adj2[3], u1[1], adj1[1]));

				T sp1[2] = { T(0), T(0) }, sp2[4] = { T(0), T(0), T(0), T(0) };
				if constexpr (!SPAN_GRADS_ONLY) {
					if (step > 0) {
						const T* st_prev = state_base + (step - 1) * row_w + sc;
						load_vec_<2>(st_prev + ch0, sp1);
						load_vec_<2>(st_prev + pos2_r0, sp2); load_vec_<2>(st_prev + pos2_r1, sp2 + 2);
					}
					T d1[2];
					mat2_mv_(F0, sp1[0], sp1[1], d1[0], d1[1]);
					mat2_outer_add_(Wb0g, adj1[0], adj1[1], dx0_0, dx0_1);
					mat2_mtv_(Wb0, adj1[0], adj1[1], dx0_b[0], dx0_b[1]);

					const T u1_bar0 = fma(adj2[0], d1[0], adj2[2] * d1[1]), u1_bar1 = fma(adj2[1], d1[0], adj2[3] * d1[1]);
					mat2_outer_add_(Wb1g, u1_bar0, u1_bar1, dx1_0, dx1_1);
					mat2_mtv_(Wb1, u1_bar0, u1_bar1, dx1_b[0], dx1_b[1]);

					const T p[4] = { dx0_0 * dx1_0, dx0_0 * dx1_1, dx0_1 * dx1_0, dx0_1 * dx1_1 };
					cuda_horner::static_for<4>([&]<int IJ>() {
						cuda_horner::static_for<4>([&]<int PQ>() { Cg[IJ * 4 + PQ] = fma(adj2[IJ], p[PQ], Cg[IJ * 4 + PQ]); });
					});
					T apq[4];
					cuda_horner::static_for<4>([&]<int PQ>() {
						apq[PQ] = fma(adj2[0], C[PQ], fma(adj2[1], C[4 + PQ], fma(adj2[2], C[8 + PQ], adj2[3] * C[12 + PQ])));
					});
					dx0_b[0] = fma(apq[0], dx1_0, fma(apq[1], dx1_1, dx0_b[0]));
					dx0_b[1] = fma(apq[2], dx1_0, fma(apq[3], dx1_1, dx0_b[1]));
					dx1_b[0] = fma(apq[0], dx0_0, fma(apq[2], dx0_1, dx1_b[0]));
					dx1_b[1] = fma(apq[1], dx0_0, fma(apq[3], dx0_1, dx1_b[1]));
				}
				if (SPAN_GRADS_ONLY || step > 0) {
					T g[4];
					mat2_mtv_(F1, adj2[0], adj2[1], g[0], g[1]); mat2_mtv_(F1, adj2[2], adj2[3], g[2], g[3]);
					if constexpr (!SPAN_GRADS_ONLY) {
						mat2_outer_add_(F0g, d1_bar0, d1_bar1, sp1[0], sp1[1]);
						T m[4];
						mat2_mv_(F0, sp2[0], sp2[2], m[0], m[2]); mat2_mv_(F0, sp2[1], sp2[3], m[1], m[3]);
						mat2_outer_add_(F1g, adj2[0], adj2[1], m[0], m[1]); mat2_outer_add_(F1g, adj2[2], adj2[3], m[2], m[3]);
						mat2_outer_add_(F0g, g[0], g[2], sp2[0], sp2[2]); mat2_outer_add_(F0g, g[1], g[3], sp2[1], sp2[3]);
					}
					mat2_mtv_(F0, g[0], g[2], adj2[0], adj2[2]); mat2_mtv_(F0, g[1], g[3], adj2[1], adj2[3]);
					mat2_mtv_(F0, d1_bar0, d1_bar1, adj1[0], adj1[1]);
				}
			}

			if constexpr (!SPAN_GRADS_ONLY) {
				T* const dxg_row = sm_dxg_t + static_cast<uint32_t>(si) * dim;
				if (pow2_nb) {
					for (uint32_t st = 1u; st < r0; st <<= 1) { dx0_b[0] += __shfl_down_sync(0xffffffff, dx0_b[0], st); dx0_b[1] += __shfl_down_sync(0xffffffff, dx0_b[1], st); }
					if (step_valid && (lw & (r0 - 1u)) == 0u) { myAtomicAdd(dxg_row + ch0, dx0_b[0]); myAtomicAdd(dxg_row + ch0 + 1, dx0_b[1]); }
					for (uint32_t st = nb; st < warp_lim; st <<= 1) { dx1_b[0] += __shfl_down_sync(0xffffffff, dx1_b[0], st); dx1_b[1] += __shfl_down_sync(0xffffffff, dx1_b[1], st); }
					if (step_valid && lw < nb) { myAtomicAdd(dxg_row + ch1, dx1_b[0]); myAtomicAdd(dxg_row + ch1 + 1, dx1_b[1]); }
				}
				else if (step_valid) {
					myAtomicAdd(dxg_row + ch0, dx0_b[0]); myAtomicAdd(dxg_row + ch0 + 1, dx0_b[1]);
					myAtomicAdd(dxg_row + ch1, dx1_b[0]); myAtomicAdd(dxg_row + ch1 + 1, dx1_b[1]);
				}
			}
		}

		if constexpr (!SPAN_GRADS_ONLY) {
			__syncthreads();
			if (slot.task_valid) flush_path_grads_(sm_dxg_t, pout_base, begin + rel_t0, layout.steps, cnt, dim, in_dim, chunk, 1u, false, slot.sub_tid, slot.sub_stride);
		}
		__syncthreads();
		rel_end = rel_t0;
	}

	if constexpr (SPAN_GRADS_ONLY) {
		if (slot.active) {
			T* dst = span_grads.at(slot.task, 0);
			myAtomicAdd(dst + ch0, adj1[0]); myAtomicAdd(dst + ch0 + 1, adj1[1]);
			store_vec_<2>(dst + pos2_r0, adj2); store_vec_<2>(dst + pos2_r1, adj2 + 2);
		}
	}
	else if (slot.active && begin < layout.steps) {
		const T* tb0 = table_block(tables, layout, tbl, b0), * tb1 = table_block(tables, layout, tbl, b1);
		T* tg0 = table_block(table_grads, layout, tbl, b0), * tg1 = table_block(table_grads, layout, tbl, b1);
		auto flush_pair = [&](uint32_t off4, const T g0[4], const T g1[4]) {
			if (b0 == b1) cuda_horner::static_for<4>([&]<int I>() { myAtomicAdd(tg0 + off4 + I, g0[I] + g1[I]); });
			else cuda_horner::static_for<4>([&]<int I>() { myAtomicAdd(tg0 + off4 + I, g0[I]); myAtomicAdd(tg1 + off4 + I, g1[I]); });
		};
		flush_pair(0u, F0g, F1g);
		T P[4], Pg[4];
		cuda_horner::static_for<4>([&]<int I>() { P[I] = Wb0[I]; Pg[I] = T(0); });
		for (uint32_t m = M; m-- > 0;) {
			const T* w0 = tb0 + (1 + m) * 4, * w1 = tb1 + (1 + m) * 4;
			T h[4], w0g[4], w1g[4];
			cuda_horner::static_for<4>([&]<int I>() { P[I] -= w0[I]; h[I] = fma(T(0.5), w0[I], P[I]); });
			cuda_horner::static_for<4>([&]<int JQ>() {
				T s = Wb1g[JQ];
				cuda_horner::static_for<4>([&]<int IP>() {
					s = fma(Cg[((IP >> 1) * 2 + (JQ >> 1)) * 4 + (IP & 1) * 2 + (JQ & 1)], h[IP], s);
				});
				w1g[JQ] = s;
			});
			cuda_horner::static_for<4>([&]<int IP>() {
				T tmp = T(0);
				cuda_horner::static_for<4>([&]<int JQ>() {
					tmp = fma(Cg[((IP >> 1) * 2 + (JQ >> 1)) * 4 + (IP & 1) * 2 + (JQ & 1)], w1[JQ], tmp);
				});
				w0g[IP] = fma(T(0.5), tmp, Wb0g[IP] + Pg[IP]);
				Pg[IP] += tmp;
			});
			flush_pair((1 + m) * 4, w0g, w1g);
		}
	}
}

// =========================================================================
// Launchers (Forward & Backward)
// =========================================================================

struct PackedGrid {
	uint32_t lane_stride, tpb;
	unsigned int threads;
	uint64_t gx, groups;
};

inline PackedGrid pack_small_tasks_(uint64_t lanes, uint64_t tasks, bool allow_pack, uint32_t pack_limit, unsigned int max_threads = 128u) {
	if (allow_pack && lanes < 32 && tasks >= 2) {
		uint32_t ls = 1;
		while (ls < lanes) ls <<= 1;
		const uint32_t tpb = static_cast<uint32_t>(std::min<uint64_t>(tasks, pack_limit / ls));
		const unsigned int threads = static_cast<unsigned int>(std::max<uint32_t>(32u, ((tpb * ls + 31u) / 32u) * 32u));
		return { ls, tpb, threads, 1, (tasks + tpb - 1) / tpb };
	}
	const unsigned int threads = static_cast<unsigned int>(std::clamp<uint64_t>((lanes + 31) / 32 * 32, 32, max_threads));
	return { static_cast<uint32_t>(lanes), 1u, threads, (lanes + threads - 1) / threads, tasks };
}

template<typename Fn>
void dispatch_b1_tile_(uint64_t dim, int degree, const Fn& fn) {
	const uint64_t P = host_power(dim, degree - 1);
	auto pick = [&]<int N>() {
		if (dim >= 4 && P * ((dim + 3) / 4) >= 32) fn.template operator()<N, 4>(P);
		else if (dim >= 2 && P * ((dim + 1) / 2) >= 32) fn.template operator()<N, 2>(P);
		else fn.template operator()<N, 1>(P);
	};
	if (degree == 2) pick.template operator()<2>();
	else if (degree == 3) pick.template operator()<3>();
	else pick.template operator()<4>();
}

template<typename T>
void launch_fast_fwd_spans_(
	const EwInputs<T>& in, const Spans& spans, const T* tables,
	const T* starts, T* ends, T* out, uint64_t offset, cudaStream_t stream
) {
	const EwLayout& l = in.layout;
	const uint64_t tasks = spans.tasks(), width = in.rows.size - 1;
	const auto st_rows = one_row(starts, width, tasks);
	const auto en_rows = one_row(ends, width, tasks);

	if (l.block == 1) {
		dispatch_b1_tile_(l.dimension, in.degree, [&]<int N, int TC>(uint64_t P) {
			const uint32_t lanes = static_cast<uint32_t>(P * ((l.dimension + TC - 1) / TC));
			const unsigned int max_t = (TC >= 2 && lanes >= 128 && tasks <= 64) ? 64u : 128u;
			const PackedGrid g = pack_small_tasks_(lanes, tasks, true, 128u, max_t);
			const uint32_t chunk = static_cast<uint32_t>(std::clamp<size_t>((24576 / sizeof(T)) / (g.tpb * l.dimension), 1, 32));
			const size_t smem = g.tpb * chunk * l.dimension * sizeof(T);
			for (uint64_t off = 0; off < g.groups;) {
				const auto batch = make_cuda_batch_grid_chunk(g.gx, g.groups, off);
				ew_b1_collapsed_fwd_ker<T, N, TC><<<batch.grid, g.threads, smem, stream>>>(
					in, spans, tables, st_rows, en_rows, out, offset, chunk, lanes, g.lane_stride, g.tpb, batch.offset, tasks);
				off += batch.size;
			}
		});
		return;
	}
	const uint64_t words = l.blocks() * l.blocks();
	const PackedGrid g = pack_small_tasks_(words, tasks, true, 128u);
	const uint32_t chunk = static_cast<uint32_t>(std::clamp<size_t>((24576 / sizeof(T)) / (g.tpb * l.dimension), 1, 32));
	const size_t smem = g.tpb * chunk * l.dimension * sizeof(T);
	for (uint64_t off = 0; off < g.groups;) {
		const auto batch = make_cuda_batch_grid_chunk(g.gx, g.groups, off);
		ew_b2_deg2_collapsed_fwd_ker<T><<<batch.grid, g.threads, smem, stream>>>(
			in, spans, tables, st_rows, en_rows, out, offset, chunk, words, g.lane_stride, g.tpb, batch.offset, tasks);
		off += batch.size;
	}
}

template<typename T, bool SPAN_GRADS_ONLY>
void launch_fast_bwd_spans_(
	const EwInputs<T>& in, const Spans& spans, const T* tables,
	const T* states, const T* derivs, const T* end_grads, T* span_grads,
	T* path_out, T* table_grads, uint64_t offset, cudaStream_t stream
) {
	const EwLayout& l = in.layout;
	const uint64_t tasks = spans.tasks(), width = in.rows.size - 1;
	const auto eg_rows = one_row(end_grads, width, tasks);
	const auto sg_rows = one_row(span_grads, width, tasks);

	if (l.block == 1) {
		const bool pow2_dim = (l.dimension & (l.dimension - 1)) == 0;
		dispatch_b1_tile_(l.dimension, in.degree, [&]<int N, int TC>(uint64_t P) {
			const uint32_t c_tiles = static_cast<uint32_t>((l.dimension + TC - 1) / TC);
			const uint32_t lanes = static_cast<uint32_t>(P * c_tiles);
			const PackedGrid g = pack_small_tasks_(lanes, tasks, false, 32u);
			const unsigned int num_warps = g.threads >> 5;
			const bool use_warp_buf = (!SPAN_GRADS_ONLY) && pow2_dim && ((c_tiles & (c_tiles - 1)) == 0) && c_tiles <= 16 &&
				((1 + num_warps) * l.dimension * sizeof(T) * 4 <= 24576);
			const size_t per_step = (SPAN_GRADS_ONLY ? 1 : (use_warp_buf ? (1 + num_warps) : 2)) * l.dimension;
			const uint32_t chunk = static_cast<uint32_t>(std::clamp<size_t>((24576 / sizeof(T)) / per_step, 1, 32));
			for (uint64_t off = 0; off < tasks;) {
				const auto batch = make_cuda_batch_grid_chunk(g.gx, tasks, off);
				ew_b1_collapsed_bwd_ker<T, N, TC, SPAN_GRADS_ONLY><<<batch.grid, g.threads, chunk * per_step * sizeof(T), stream>>>(
					in, spans, tables, states, derivs, eg_rows, sg_rows, path_out, table_grads,
					offset, chunk, lanes, use_warp_buf, batch.offset, batch.size);
				off += batch.size;
			}
		});
		return;
	}
	const uint64_t nb = l.blocks(), words = nb * nb;
	const bool pow2_nb = (nb >= 2) && ((nb & (nb - 1)) == 0);
	const PackedGrid g = pack_small_tasks_(words, tasks, pow2_nb, 32u);
	const size_t per_step = (SPAN_GRADS_ONLY ? 1 : 2) * g.tpb * l.dimension;
	const uint32_t chunk = static_cast<uint32_t>(std::clamp<size_t>((24576 / sizeof(T)) / per_step, 1, 32));
	for (uint64_t off = 0; off < g.groups;) {
		const auto batch = make_cuda_batch_grid_chunk(g.gx, g.groups, off);
		ew_b2_deg2_collapsed_bwd_ker<T, SPAN_GRADS_ONLY><<<batch.grid, g.threads, chunk * per_step * sizeof(T), stream>>>(
			in, spans, tables, states, derivs, eg_rows, sg_rows, path_out, table_grads,
			offset, chunk, words, g.lane_stride, g.tpb, batch.offset, tasks);
		off += batch.size;
	}
}

}  // namespace

namespace fast_fwd {

template<typename T>
void compute_fast_states(
	const EwInputs<T>& in, const T* tables, T* out, uint64_t offset, uint64_t count, T* scratch, cudaStream_t stream
) {
	const Spans spans = in.spans(count);
	Arena<T> arena{ scratch };
	const SpanScan<T> scan(in, offset, spans, false, arena, stream);
	if (spans.bits != 0) {
		launch_fast_fwd_spans_<T>(in, spans, tables, nullptr, scan.span_signatures(), nullptr, offset, stream);
		scan.join();
		if (!in.rows.stream) {
			scan.starts(out);
			return;
		}
		scan.starts();
	}
	launch_fast_fwd_spans_<T>(in, spans, tables, scan.edges, nullptr, out, offset, stream);
}

template void compute_fast_states<float>(const EwInputs<float>&, const float*, float*, uint64_t, uint64_t, float*, cudaStream_t);
template void compute_fast_states<double>(const EwInputs<double>&, const double*, double*, uint64_t, uint64_t, double*, cudaStream_t);

}  // namespace fast_fwd

namespace fast_bwd {

template<typename T>
void pull_fast_states(
	const EwInputs<T>& in, const T* tables, const T* states, const T* derivs,
	T* path_out, T* table_grads, uint64_t offset, uint64_t count, T* scratch, cudaStream_t stream
) {
	const Spans spans = in.spans(count);
	const uint64_t width = in.rows.size - 1;
	Arena<T> arena{ scratch };
	const SpanScan<T> scan(in, offset, spans, true, arena, stream);
	if (spans.bits != 0) {
		launch_fast_fwd_spans_<T>(in, spans, tables, nullptr, scan.span_signatures(), nullptr, offset, stream);
		scan.join();
		fill_zero(scan.span_grads(), spans.tasks() * width, stream);
		launch_fast_bwd_spans_<T, true>(in, spans, tables, states, derivs, nullptr, scan.span_grads(), nullptr, nullptr, offset, stream);
		scan.ends(scan.edges);
	}
	launch_fast_bwd_spans_<T, false>(in, spans, tables, states, derivs, scan.edges, nullptr, path_out, table_grads, offset, stream);
}

template void pull_fast_states<float>(const EwInputs<float>&, const float*, const float*, const float*, float*, float*, uint64_t, uint64_t, float*, cudaStream_t);
template void pull_fast_states<double>(const EwInputs<double>&, const double*, const double*, const double*, double*, double*, uint64_t, uint64_t, double*, cudaStream_t);

}  // namespace fast_bwd

}  // namespace cuda_ew
