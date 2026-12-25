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

#include "signature/cu_signature_horner_common.cuh"

namespace cuda_horner {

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
	DeviceWorkspacePool<std::unique_ptr<CudaBatchWorkspace<std::byte>>>::ScopedStreamLease lease(workspaces, device, stream);
	auto& buffer = workspaces.devices[device];
	T* ws = reinterpret_cast<T*>(acquire_sig_workspace_(buffer, cap * row_bytes, "CUDA signature chunked forward", lease));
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

}  // namespace cuda_horner
