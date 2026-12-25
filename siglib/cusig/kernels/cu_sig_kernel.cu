/* Copyright 2025 Daniil Shmelev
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
#include "cache_lifecycle/cu_workspace_pool.h"
#include "common/cu_runtime_utils.h"
#include "common/cu_atomic.h"
#include "common/cu_macros.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>

/* Signature kernel PDE solver and fused path kernels (CUDA).
 *
 * Uses a register-shuffle wavefront along the shorter grid axis with cooperative
 * warp blocks matched to the column count, keeping PDE state in registers and
 * avoiding per-call device allocations for single-strip problems.
 *
 * Fused path entry points evaluate Linear / ScaledLinear and RBF static kernels
 * on the fly for both paired and Gram-matrix modes, with two-pass coalesced
 * strip-wavefront workspace backpropagation and a general chunked fallback for
 * arbitrary dyadic orders or very large path dimensions. */

namespace {

constexpr size_t k_max_smem_bytes = 44 * 1024;
constexpr size_t k_opt_smem_bytes = 24 * 1024;
constexpr size_t k_ws_cap_bytes = 128ULL << 20;

template<typename T, int NW>
constexpr int k_min_blocks_per_sm_ = std::min(16, (std::is_same_v<T, float> ? 768 : 512) / (NW * 32));

__host__ __device__ __forceinline__ int padded_dim_(int D) { return (D & 1) ? D : (D + 1); }

template<typename T> __device__ __forceinline__ constexpr T k_twelfth() { return static_cast<T>(1.0 / 12.0); }
template<typename T> __device__ __forceinline__ constexpr T k_sixth()   { return static_cast<T>(1.0 /  6.0); }

template<int NW>
__device__ __forceinline__ void block_sync_() {
	if constexpr (NW > 1) __syncthreads();
	else __syncwarp();
}

void validate_sig_kernel_dims_(uint64_t length1, uint64_t length2, uint64_t do1, uint64_t do2) {
	if (length1 == 0 || length2 == 0)
		throw std::invalid_argument("sig_kernel_cuda: paths must have length >= 1");
	if (do1 >= 63 || do2 >= 63 || do1 + do2 >= 63)
		throw std::invalid_argument("sig_kernel_cuda: dyadic_order too large");
	if ((length1 - 1) > (UINT64_MAX >> do1) || (length2 - 1) > (UINT64_MAX >> do2))
		throw std::invalid_argument("sig_kernel_cuda: path length * dyadic refinement would overflow");
}

template<typename T>
void validate_path_kernel_args_(
	uint64_t dimension, uint64_t length1, uint64_t length2,
	uint64_t do1, uint64_t do2, int kernel_type, T kernel_param
) {
	if (dimension == 0)
		throw std::invalid_argument("signature kernel received path of dimension 0");
	if (kernel_type != 0 && kernel_type != 1)
		throw std::invalid_argument("sig_kernel_paths_cuda: unsupported kernel_type");
	if (kernel_type == 1 && kernel_param <= static_cast<T>(0))
		throw std::invalid_argument("sig_kernel_paths_cuda: RBF parameter must be positive");
	validate_sig_kernel_dims_(length1, length2, do1, do2);
}

inline int select_sk_nw_(uint64_t cols) {
	if (cols <= 32) return 1;
	if (cols <= 64) return 2;
	if (cols <= 128) return 4;
	return 8;
}

inline uint64_t choose_ws_cap_hint_(uint64_t total_tasks, size_t row_bytes) {
	if (row_bytes == 0) return total_tasks;
	return std::min<uint64_t>(total_tasks, std::max<uint64_t>(1, k_ws_cap_bytes / row_bytes));
}

DeviceWorkspacePool<CudaBatchWorkspaceSlot>& sig_kernel_workspaces_() {
	static DeviceWorkspacePool<CudaBatchWorkspaceSlot> workspaces;
	return workspaces;
}

template<typename T, typename Fn>
void with_sk_workspace_(
	uint64_t total_tasks, size_t row_elems, uint64_t max_cap_hint, const char* op_name, Fn&& fn
) {
	const size_t row_bytes = checked_cuda_size_mul(row_elems, sizeof(T), op_name);
	const uint64_t want_cap = std::max<uint64_t>(
		1, std::min<uint64_t>({ total_tasks, max_cap_hint, CUDA_BATCH_GRID_CAPACITY }));
	const size_t requested_bytes = checked_cuda_size_mul(static_cast<size_t>(want_cap), row_bytes, op_name);

	auto& workspaces = sig_kernel_workspaces_();
	std::lock_guard lock(workspaces.mutex);
	int device = 0;
	CUDA_CHECK(cudaGetDevice(&device));
	const cudaStream_t stream = cusig_active_stream();
	DeviceWorkspacePool<CudaBatchWorkspaceSlot>::ScopedStreamLease lease(workspaces, device, stream);
	auto& entry = workspaces.devices[device];
	if (!entry.buffer || requested_bytes > entry.requested_bytes || row_bytes > entry.allocated_bytes()) {
		lease.sync_before_free();
		entry.buffer.reset();
		entry.buffer = std::make_unique<CudaBatchWorkspace<std::byte>>(want_cap, row_bytes, op_name, 0, true);
		entry.requested_bytes = requested_bytes;
	}
	const uint64_t cap = std::min<uint64_t>(want_cap, std::max<uint64_t>(1, entry.allocated_bytes() / row_bytes));
	fn(reinterpret_cast<T*>(entry.buffer->get()), cap);
	check_cuda_kernel_launch();
}

template<typename T>
struct GramPdeArgs {
	uint64_t task_offset, task_count;
	uint64_t n1, n2, dl1, dl2;
	int odo1, odo2;
	T df;
	bool return_grid, transposed, use_sm_ic, use_atomic;
};

template<typename T>
struct PathsFusedArgs {
	uint64_t task_offset, task_count, B1, B2;
	size_t k_task_stride, p_task_stride, ic_task_stride;
	int L1, L2, D;
	T param, df;
	bool is_gram, symmetric, transposed_out, use_sm_ic, use_sm_y, use_sm_x;
};

template<typename T>
__global__ void fill_kernel(T* ptr, T val, uint64_t n) {
	for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		idx < n; idx += static_cast<uint64_t>(blockDim.x) * gridDim.x)
		ptr[idx] = val;
}

__device__ __forceinline__ void decode_pair_(
	uint64_t task, uint64_t B1, uint64_t B2, bool is_gram, bool symmetric, uint64_t& a, uint64_t& b
) {
	if (!is_gram) { a = task; b = task; }
	else if (!symmetric) { a = task / B2; b = task - a * B2; }
	else {
		const double two_b1_p1 = 2.0 * static_cast<double>(B1) + 1.0;
		const double disc = fmax(0.0, two_b1_p1 * two_b1_p1 - 8.0 * static_cast<double>(task));
		uint64_t row = static_cast<uint64_t>(floor(0.5 * (two_b1_p1 - sqrt(disc))));
		auto tri_start = [B1](uint64_t r) { return r * (2 * B1 - r + 1) / 2; };
		while (row > 0 && tri_start(row) > task) --row;
		while (row + 1 < B1 && tri_start(row + 1) <= task) ++row;
		a = row;
		b = row + (task - tri_start(row));
	}
}

template<typename T>
__device__ __forceinline__ T rbf_exp_val_(T dist_sq, T param) {
	if constexpr (std::is_same_v<T, float>) return expf(-param * dist_sq);
	else return exp(-param * dist_sq);
}

template<typename T>
__device__ __forceinline__ T rbf_dist_sq_ptr_(const T* a, const T* b, int D) {
	T acc = static_cast<T>(0);
	for (int k = 0; k < D; ++k) { const T d = a[k] - b[k]; acc = fma(d, d, acc); }
	return acc;
}

template<typename T, int W>
__device__ __forceinline__ T rbf_dist_sq_smy_(const T* a, const T* sm_y, int tid, int D) {
	T acc = static_cast<T>(0);
	for (int k = 0; k < D; ++k) { const T d = a[k] - sm_y[k * W + tid]; acc = fma(d, d, acc); }
	return acc;
}

template<typename T, int W>
__device__ __forceinline__ T linear_cell_dot_(
	const T* X, const T* Y, const T* sm_x, const T* sm_y,
	int ii, int jj, int tid, int D, int D_str, T scale_df, bool use_sm_x, bool use_sm_y
) {
	T dot = static_cast<T>(0);
	const T* x0 = use_sm_x ? (sm_x + static_cast<size_t>(ii) * D_str) : (X + static_cast<size_t>(ii) * D);
	const T* y0 = Y + static_cast<size_t>(jj) * D;
	for (int k = 0; k < D; ++k) {
		const T dx = use_sm_x ? x0[k] : (x0[k + D] - x0[k]);
		const T dy = use_sm_y ? sm_y[k * W + tid] : (y0[k + D] - y0[k]);
		dot = fma(dx, dy, dot);
	}
	return use_sm_y ? dot : (dot * scale_df);
}

template<typename T, int R, int NW>
__device__ __forceinline__ void shfl_wave_in_(
	T (&west)[R], const T (&prev_east)[R], const T* bridge, int warp_id, int lane, int br_stride
) {
	#pragma unroll
	for (int u = 0; u < R; ++u) west[u] = __shfl_up_sync(0xffffffffu, prev_east[u], 1);
	if constexpr (NW > 1) {
		if (lane == 0 && warp_id > 0) {
			const T* br = bridge + (warp_id - 1) * br_stride;
			#pragma unroll
			for (int u = 0; u < R; ++u) west[u] = br[u];
		}
	}
}

template<typename T, int R, int NW>
__device__ __forceinline__ void bridge_wave_out_(
	T* bridge, const T (&prev_east)[R], int warp_id, int lane, int br_stride
) {
	if constexpr (NW > 1) {
		if (lane == 31 && warp_id + 1 < NW) {
			T* br = bridge + warp_id * br_stride;
			#pragma unroll
			for (int u = 0; u < R; ++u) br[u] = prev_east[u];
		}
	}
}

template<typename T, int R, int NW, bool HAS_G>
__device__ __forceinline__ void shfl_wave_in_bwd_(
	T (&west_g)[R], const T (&prev_east_g)[R], T& alpha_left, T& beta_left, T& g_right,
	T prev_alpha_col, T prev_beta_col, T prev_g_col, const T* bridge, int warp_id, int lane, int br_stride
) {
	shfl_wave_in_<T, R, NW>(west_g, prev_east_g, bridge, warp_id, lane, br_stride);
	alpha_left = __shfl_up_sync(0xffffffffu, prev_alpha_col, 1);
	beta_left  = __shfl_up_sync(0xffffffffu, prev_beta_col, 1);
	if constexpr (HAS_G) g_right = __shfl_up_sync(0xffffffffu, prev_g_col, 1);
	if constexpr (NW > 1) {
		if (lane == 0 && warp_id > 0) {
			const T* br = bridge + (warp_id - 1) * br_stride;
			alpha_left = br[R]; beta_left = br[R + 1];
			if constexpr (HAS_G) g_right = br[R + 2];
		}
	}
}

template<typename T, int R, int NW, bool HAS_G>
__device__ __forceinline__ void bridge_wave_out_bwd_(
	T* bridge, const T (&prev_east_g)[R], T prev_alpha_col, T prev_beta_col, T prev_g_col,
	int warp_id, int lane, int br_stride
) {
	bridge_wave_out_<T, R, NW>(bridge, prev_east_g, warp_id, lane, br_stride);
	if constexpr (NW > 1) {
		if (lane == 31 && warp_id + 1 < NW) {
			T* br = bridge + warp_id * br_stride;
			br[R] = prev_alpha_col; br[R + 1] = prev_beta_col;
			if constexpr (HAS_G) br[R + 2] = prev_g_col;
		}
		__syncthreads();
	}
}

template<typename T, int W, bool IS_RBF>
__device__ __forceinline__ void preload_sm_x_(T* sm_x, const T* X, int x_rows, int D, int D_str, int tid) {
	const int tot = x_rows * D;
	for (int idx = tid; idx < tot; idx += W) {
		const int r_i = idx / D, k = idx - r_i * D;
		if constexpr (IS_RBF) sm_x[r_i * D_str + k] = X[idx];
		else sm_x[r_i * D_str + k] = X[idx + D] - X[idx];
	}
}

template<typename T, int W, bool IS_RBF>
__device__ __forceinline__ void preload_sm_y_(T* sm_y, const T* Y, int jj, int D, T scale_df, int tid) {
	const T* y0 = Y + static_cast<size_t>(jj) * D;
	for (int k = 0; k < D; ++k) {
		if constexpr (IS_RBF) sm_y[k * W + tid] = y0[k + D];
		else sm_y[k * W + tid] = (y0[k + D] - y0[k]) * scale_df;
	}
}

template<typename T, int R, typename OnCell>
__device__ __forceinline__ void pde_fwd_tile_step_(
	T dot, const T (&west)[R], T& nw_corner, T (&north)[R], T (&h)[R], T (&prev_east)[R], OnCell&& on_cell
) {
	const T beta = dot * dot * k_twelfth<T>();
	const T alpha = fma(static_cast<T>(0.5), dot, beta);
	#pragma unroll
	for (int u = 0; u < R; ++u) {
		T w = west[u], nw = (u == 0) ? nw_corner : west[u - 1];
		#pragma unroll
		for (int k = 0; k < R; ++k) {
			const T n = north[k];
			h[k] = fma(n + w, alpha, fma(nw, beta, h[k]));
			const T cur = w + h[k];
			north[k] = cur;
			on_cell(u, k, cur);
			nw = n; w = cur;
		}
		prev_east[u] = w;
	}
	nw_corner = west[R - 1];
}

template<typename T, int R, typename LoadK, typename LoadSrc>
__device__ __forceinline__ T pde_bwd_tile_step_(
	T dot, const T (&west_g)[R], T& nw_g_corner, T (&north_g)[R], T (&h)[R], T (&prev_east_g)[R],
	T alpha_left, T beta_left, T& prev_alpha_row, T& prev_beta_row, T& prev_beta_nw_corner,
	T& prev_alpha_col, T& prev_beta_col, LoadK&& load_k, LoadSrc&& load_src
) {
	const T beta_cur  = dot * dot * k_twelfth<T>();
	const T alpha_cur = fma(static_cast<T>(0.5), dot, beta_cur);
	const T db_s = dot * k_sixth<T>();
	const T da_s = static_cast<T>(0.5) + db_s;

	T k_bot[R];
	#pragma unroll
	for (int kc = 0; kc < R; ++kc) k_bot[kc] = load_k(R, kc);

	T g_acc = static_cast<T>(0);
	#pragma unroll
	for (int u = 0; u < R; ++u) {
		const int ur = R - u;
		T k_top[R + 1];
		#pragma unroll
		for (int kc = 0; kc <= R; ++kc) k_top[kc] = load_k(ur - 1, kc);
		T w = west_g[u], nw = (u == 0) ? nw_g_corner : west_g[u - 1];
		#pragma unroll
		for (int k = 0; k < R; ++k) {
			const int kc = R - k;
			const T n = north_g[k];
			const T a_w = (k == 0) ? alpha_left : alpha_cur;
			const T a_n = (u == 0) ? prev_alpha_row : alpha_cur;
			const T b_nw = (u == 0)
				? ((k == 0) ? prev_beta_nw_corner : prev_beta_row)
				: ((k == 0) ? beta_left : beta_cur);
			const T src = load_src(u, k);
			h[k] = fma(w, a_w, fma(n, a_n, fma(nw, b_nw, h[k] + src)));
			const T gcur = w + h[k];
			north_g[k] = gcur;
			nw = n; w = gcur;
			g_acc = fma(gcur, fma(k_bot[kc - 1] + k_top[kc], da_s, k_top[kc - 1] * db_s), g_acc);
		}
		prev_east_g[u] = w;
		if (u + 1 < R) {
			#pragma unroll
			for (int kc = 0; kc < R; ++kc) k_bot[kc] = k_top[kc];
		}
	}

	nw_g_corner = west_g[R - 1];
	prev_beta_nw_corner = beta_left;
	prev_alpha_row = alpha_cur; prev_beta_row = beta_cur;
	prev_alpha_col = alpha_cur; prev_beta_col = beta_cur;
	return g_acc;
}

template<typename T>
__device__ __forceinline__ void write_path_grad_(
	T* primary, T* mirror, size_t p_idx, size_t m_idx, T val, T w_ab, T w_ba,
	bool is_gram, bool do_mirror, bool direct_add
) {
	if (!is_gram) {
		if (primary) {
			if (direct_add) primary[p_idx] += val;
			else primary[p_idx] = val;
		}
	} else {
		if (primary) myAtomicAdd(primary + p_idx, val * w_ab);
		if (do_mirror && mirror) myAtomicAdd(mirror + m_idx, val * w_ba);
	}
}

//////////////////////////////////////////////////////////////////////////////////////////////
// 1. Gram-based forward PDE kernel (coarse-tile R in {1,2,4} + general runtime do1/do2)
//////////////////////////////////////////////////////////////////////////////////////////////

template<typename T, int R, int NW>
__global__ __launch_bounds__(NW * 32, k_min_blocks_per_sm_<T, NW>)
void sig_kernel_gram_fwd_kernel(
	const T* __restrict__ gram, T* __restrict__ out, T* __restrict__ ws_ic, GramPdeArgs<T> a
) {
	constexpr int W = NW * 32;
	const uint64_t local_task = cuda_batch_index();
	if (local_task >= a.task_count) return;
	const uint64_t task = a.task_offset + local_task;
	const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;

	const T* gram_ = gram + task * (a.n1 * a.n2);
	T* grid_out = a.return_grid ? (out + task * (a.dl1 * a.dl2)) : nullptr;
	const uint64_t odl1 = a.transposed ? a.dl2 : a.dl1;
	const uint64_t odl2 = a.transposed ? a.dl1 : a.dl2;
	const uint64_t steps_rows = (R > 1) ? (a.transposed ? a.n2 : a.n1) : (odl1 - 1);
	const uint64_t steps_cols = (R > 1) ? (a.transposed ? a.n1 : a.n2) : (odl2 - 1);
	const uint64_t num_strips = (steps_cols + W - 1) / W;

	extern __shared__ char raw_smem[];
	T* smem = reinterpret_cast<T*>(raw_smem);
	T* bridge = (NW > 1) ? smem : nullptr;
	T* ic_buf = (!a.return_grid && num_strips > 1)
		? (a.use_sm_ic ? (smem + ((NW > 1) ? NW * R : 0)) : (ws_ic + local_task * odl1))
		: nullptr;

	if (a.return_grid) {
		for (uint64_t j = tid; j < a.dl2; j += W) grid_out[j] = static_cast<T>(1);
		for (uint64_t i = tid + 1; i < a.dl1; i += W) grid_out[i * a.dl2] = static_cast<T>(1);
		block_sync_<NW>();
	}

	for (uint64_t s = 0; s < num_strips; ++s) {
		const uint64_t j0 = s * W;
		const uint64_t active = (steps_cols - j0 < W) ? (steps_cols - j0) : W;
		const bool valid = (static_cast<uint64_t>(tid) < active);
		const uint64_t j_step = j0 + static_cast<uint64_t>(tid);

		T north[R], h[R], prev_east[R];
		#pragma unroll
		for (int c = 0; c < R; ++c) { north[c] = static_cast<T>(1); h[c] = static_cast<T>(0); prev_east[c] = static_cast<T>(1); }
		T nw_corner = static_cast<T>(1);

		const uint64_t total_steps = steps_rows + active - 1;
		for (uint64_t q = 0; q < total_steps; ++q) {
			T west[R];
			shfl_wave_in_<T, R, NW>(west, prev_east, bridge, warp_id, lane, R);

			if (valid && q >= static_cast<uint64_t>(tid)) {
				const uint64_t i_step = q - static_cast<uint64_t>(tid);
				if (i_step < steps_rows) {
					if (tid == 0) {
						if (s == 0) {
							#pragma unroll
							for (int u = 0; u < R; ++u) west[u] = static_cast<T>(1);
						} else if (a.return_grid) {
							const uint64_t j_left = j0 * R;
							#pragma unroll
							for (int u = 0; u < R; ++u) {
								const uint64_t i_f = i_step * R + u + 1;
								west[u] = a.transposed ? grid_out[j_left * a.dl2 + i_f] : grid_out[i_f * a.dl2 + j_left];
							}
						} else {
							#pragma unroll
							for (int u = 0; u < R; ++u) west[u] = ic_buf[i_step * R + u + 1];
						}
					}

					const uint64_t ii = (R > 1) ? i_step : (i_step >> a.odo1);
					const uint64_t jj = (R > 1) ? j_step : (j_step >> a.odo2);
					const T dot = gram_[a.transposed ? (jj * a.n2 + ii) : (ii * a.n2 + jj)] * a.df;

					pde_fwd_tile_step_<T, R>(dot, west, nw_corner, north, h, prev_east, [&](int u, int k, T cur) {
						if (a.return_grid) {
							const uint64_t i_f = i_step * R + u + 1, j_f = j_step * R + k + 1;
							grid_out[a.transposed ? (j_f * a.dl2 + i_f) : (i_f * a.dl2 + j_f)] = cur;
						}
					});

					if (!a.return_grid && static_cast<uint64_t>(tid) == active - 1) {
						if (s + 1 < num_strips) {
							#pragma unroll
							for (int u = 0; u < R; ++u) ic_buf[i_step * R + u + 1] = prev_east[u];
						} else if (i_step == steps_rows - 1) {
							out[task] = prev_east[R - 1];
						}
					}
				}
			}

			bridge_wave_out_<T, R, NW>(bridge, prev_east, warp_id, lane, R);
			if constexpr (NW > 1) __syncthreads();
		}
		if (s + 1 < num_strips) block_sync_<NW>();
	}
}

//////////////////////////////////////////////////////////////////////////////////////////////
// 2. Gram-based backward PDE kernel (two-row rolling K patch, zero-atomic for coarse tiles)
//////////////////////////////////////////////////////////////////////////////////////////////

template<typename T, int R, int NW>
__global__ __launch_bounds__(NW * 32, k_min_blocks_per_sm_<T, NW>)
void sig_kernel_gram_bwd_kernel(
	const T* __restrict__ gram, const T* __restrict__ derivs, const T* __restrict__ k_grid,
	T* __restrict__ out, T* __restrict__ ws_ic, GramPdeArgs<T> a
) {
	constexpr int W = NW * 32;
	constexpr int BR_W = R + 2;
	const uint64_t local_task = cuda_batch_index();
	if (local_task >= a.task_count) return;
	const uint64_t task = a.task_offset + local_task;
	const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;

	const uint64_t gram_len = a.n1 * a.n2, grid_len = a.dl1 * a.dl2;
	const T* gram_ = gram + task * gram_len;
	const T* k_grid_ = k_grid + task * grid_len;
	const T* derivs_ = derivs + task * (a.return_grid ? grid_len : 1);
	T* out_ = out + task * gram_len;

	const uint64_t odl1 = a.transposed ? a.dl2 : a.dl1;
	const uint64_t odl2 = a.transposed ? a.dl1 : a.dl2;
	const uint64_t steps_rows = (R > 1) ? (a.transposed ? a.n2 : a.n1) : (odl1 - 1);
	const uint64_t steps_cols = (R > 1) ? (a.transposed ? a.n1 : a.n2) : (odl2 - 1);
	const uint64_t num_strips = (steps_cols + W - 1) / W;

	extern __shared__ char raw_smem[];
	T* smem = reinterpret_cast<T*>(raw_smem);
	T* bridge = (NW > 1) ? smem : nullptr;
	T* ic_base = (num_strips > 1)
		? (a.use_sm_ic ? (smem + ((NW > 1) ? NW * BR_W : 0)) : (ws_ic + local_task * (odl1 + 2 * steps_rows)))
		: nullptr;
	T* ic_g = ic_base;
	T* ic_a = ic_base ? (ic_g + odl1) : nullptr;
	T* ic_b = ic_base ? (ic_a + steps_rows) : nullptr;

	auto load_k = [&](uint64_t ir, uint64_t jc) -> T {
		return k_grid_[a.transposed ? (jc * a.dl2 + ir) : (ir * a.dl2 + jc)];
	};

	for (int64_t s = static_cast<int64_t>(num_strips) - 1; s >= 0; --s) {
		const uint64_t j0 = static_cast<uint64_t>(s) * W;
		const uint64_t active = (steps_cols - j0 < W) ? (steps_cols - j0) : W;
		const bool valid = (static_cast<uint64_t>(tid) < active);
		const uint64_t j_step = j0 + (valid ? (active - 1 - static_cast<uint64_t>(tid)) : 0);

		T north_g[R], h[R], prev_east_g[R];
		#pragma unroll
		for (int c = 0; c < R; ++c) { north_g[c] = static_cast<T>(0); h[c] = static_cast<T>(0); prev_east_g[c] = static_cast<T>(0); }
		T nw_g_corner = static_cast<T>(0);
		T prev_alpha_row = static_cast<T>(0), prev_beta_row = static_cast<T>(0), prev_beta_nw_corner = static_cast<T>(0);
		T prev_alpha_col = static_cast<T>(0), prev_beta_col = static_cast<T>(0);

		const uint64_t total_steps = steps_rows + active - 1;
		for (uint64_t q = 0; q < total_steps; ++q) {
			T west_g[R], alpha_left, beta_left, unused_g = static_cast<T>(0);
			shfl_wave_in_bwd_<T, R, NW, false>(
				west_g, prev_east_g, alpha_left, beta_left, unused_g,
				prev_alpha_col, prev_beta_col, static_cast<T>(0), bridge, warp_id, lane, BR_W);

			if (valid && q >= static_cast<uint64_t>(tid)) {
				const uint64_t ti = q - static_cast<uint64_t>(tid);
				if (ti < steps_rows) {
					if (tid == 0) {
						if (s == static_cast<int64_t>(num_strips) - 1) {
							#pragma unroll
							for (int u = 0; u < R; ++u) west_g[u] = static_cast<T>(0);
							alpha_left = static_cast<T>(0); beta_left = static_cast<T>(0);
						} else {
							#pragma unroll
							for (int u = 0; u < R; ++u) west_g[u] = ic_g[ti * R + u + 1];
							alpha_left = ic_a[ti]; beta_left = ic_b[ti];
						}
					}

					const uint64_t i_step = steps_rows - 1 - ti;
					const uint64_t ii = (R > 1) ? i_step : (i_step >> a.odo1);
					const uint64_t jj = (R > 1) ? j_step : (j_step >> a.odo2);
					const uint64_t g_idx = a.transposed ? (jj * a.n2 + ii) : (ii * a.n2 + jj);
					const T dot = gram_[g_idx] * a.df;
					const uint64_t i_base = i_step * R, j_base = j_step * R;

					const T g_acc = pde_bwd_tile_step_<T, R>(
						dot, west_g, nw_g_corner, north_g, h, prev_east_g,
						alpha_left, beta_left, prev_alpha_row, prev_beta_row, prev_beta_nw_corner,
						prev_alpha_col, prev_beta_col,
						[&](int ur, int kc) -> T { return load_k(i_base + ur, j_base + kc); },
						[&](int u, int k) -> T {
							const uint64_t i_f = i_base + (R - u), j_f = j_base + (R - k);
							if (a.return_grid) return derivs_[a.transposed ? (j_f * a.dl2 + i_f) : (i_f * a.dl2 + j_f)];
							return (i_f == odl1 - 1 && j_f == odl2 - 1) ? derivs_[0] : static_cast<T>(0);
						});

					if (a.use_atomic) myAtomicAdd(&out_[g_idx], g_acc * a.df);
					else out_[g_idx] = g_acc * a.df;

					if (static_cast<uint64_t>(tid) == active - 1 && s > 0) {
						#pragma unroll
						for (int u = 0; u < R; ++u) ic_g[ti * R + u + 1] = prev_east_g[u];
						ic_a[ti] = prev_alpha_col; ic_b[ti] = prev_beta_col;
					}
				}
			}

			bridge_wave_out_bwd_<T, R, NW, false>(
				bridge, prev_east_g, prev_alpha_col, prev_beta_col, static_cast<T>(0), warp_id, lane, BR_W);
		}
		if (s > 0) block_sync_<NW>();
	}
}

//////////////////////////////////////////////////////////////////////////////////////////////
// 3. Fused Path Forward & Pass-1 Wavefront Workspace Kernel
//////////////////////////////////////////////////////////////////////////////////////////////

template<typename T, int R, int NW, bool IS_RBF, bool WRITE_WS>
__global__ __launch_bounds__(NW * 32, k_min_blocks_per_sm_<T, NW>)
void paths_fwd_kernel(
	const T* __restrict__ path1, const T* __restrict__ path2,
	T* __restrict__ out, T* __restrict__ K_ws, T* __restrict__ P_ws, T* __restrict__ ws_ic,
	PathsFusedArgs<T> p
) {
	constexpr int W = NW * 32;
	constexpr int BR_W = R + (IS_RBF ? 1 : 0);
	const uint64_t local_task = cuda_batch_index();
	if (local_task >= p.task_count) return;
	const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;

	uint64_t a = 0, b = 0;
	decode_pair_(p.task_offset + local_task, p.B1, p.B2, p.is_gram, p.symmetric, a, b);

	const int L1 = p.L1, L2 = p.L2, D = p.D, D_str = padded_dim_(D), n1 = L1 - 1, n2 = L2 - 1;
	const int dl1 = n1 * R + 1, x_rows = IS_RBF ? L1 : n1;
	const T* X = path1 + a * static_cast<size_t>(L1) * D;
	const T* Y = path2 + b * static_cast<size_t>(L2) * D;
	const T scale_df = p.param * p.df;

	const int num_strips = (n2 + W - 1) / W;
	const int max_active = (n2 < W) ? n2 : W;
	const size_t strip_k_stride = static_cast<size_t>(n1 + max_active - 1) * R * R * W;
	const size_t strip_p_stride = static_cast<size_t>(n1 + max_active - 1) * W;

	T* my_k_ws = WRITE_WS ? (K_ws + local_task * p.k_task_stride) : nullptr;
	T* my_p_ws = (WRITE_WS && IS_RBF) ? (P_ws + local_task * p.p_task_stride) : nullptr;

	extern __shared__ char raw_smem[];
	T* smem = reinterpret_cast<T*>(raw_smem);
	size_t off = 0;
	T* bridge = nullptr;
	if constexpr (NW > 1) { bridge = smem + off; off += static_cast<size_t>(NW * BR_W); }
	T* ic_buf = nullptr;
	if (!WRITE_WS && num_strips > 1) {
		if (p.use_sm_ic) { ic_buf = smem + off; off += static_cast<size_t>(dl1); }
		else ic_buf = ws_ic + local_task * dl1;
	}
	T* my_ic = (WRITE_WS && num_strips > 1) ? (ws_ic + local_task * p.ic_task_stride) : nullptr;
	T* sm_y = p.use_sm_y ? (smem + off) : nullptr;
	if (p.use_sm_y) off += static_cast<size_t>(D) * W;
	T* sm_x = p.use_sm_x ? (smem + off) : nullptr;

	if (p.use_sm_x) {
		preload_sm_x_<T, W, IS_RBF>(sm_x, X, x_rows, D, D_str, tid);
		block_sync_<NW>();
	}

	const T* x0_row_ptr = p.use_sm_x ? sm_x : X;

	for (int s = 0; s < num_strips; ++s) {
		const int j0 = s * W;
		const int active = (n2 - j0 < W) ? (n2 - j0) : W;
		const bool valid = (tid < active);
		const int jj = j0 + tid;

		T* s_k_ws = WRITE_WS ? (my_k_ws + static_cast<size_t>(s) * strip_k_stride) : nullptr;
		T* s_p_ws = (WRITE_WS && IS_RBF) ? (my_p_ws + static_cast<size_t>(s) * strip_p_stride) : nullptr;
		const T* prev_ic = (num_strips > 1 && s > 0) ? (WRITE_WS ? (my_ic + static_cast<size_t>(s - 1) * dl1) : ic_buf) : nullptr;
		T* next_ic = (num_strips > 1 && s + 1 < num_strips) ? (WRITE_WS ? (my_ic + static_cast<size_t>(s) * dl1) : ic_buf) : nullptr;

		if (valid && p.use_sm_y) preload_sm_y_<T, W, IS_RBF>(sm_y, Y, jj, D, scale_df, tid);

		T p01 = static_cast<T>(0), p00 = static_cast<T>(0), prev_p_east = static_cast<T>(0);
		if constexpr (IS_RBF) {
			if (valid) {
				const T d01 = p.use_sm_y
					? rbf_dist_sq_smy_<T, W>(x0_row_ptr, sm_y, tid, D)
					: rbf_dist_sq_ptr_(x0_row_ptr, Y + static_cast<size_t>(jj + 1) * D, D);
				p01 = rbf_exp_val_(d01, p.param);
				p00 = rbf_exp_val_(rbf_dist_sq_ptr_(x0_row_ptr, Y + static_cast<size_t>(jj) * D, D), p.param);
			}
		}

		T north[R], h[R], prev_east[R];
		#pragma unroll
		for (int c = 0; c < R; ++c) { north[c] = static_cast<T>(1); h[c] = static_cast<T>(0); prev_east[c] = static_cast<T>(1); }
		T nw_corner = static_cast<T>(1);

		const int total_steps = n1 + active - 1;
		for (int q = 0; q < total_steps; ++q) {
			T west[R];
			shfl_wave_in_<T, R, NW>(west, prev_east, bridge, warp_id, lane, BR_W);
			T p_left = static_cast<T>(0);
			if constexpr (IS_RBF) {
				p_left = __shfl_up_sync(0xffffffffu, prev_p_east, 1);
				if constexpr (NW > 1) {
					if (lane == 0 && warp_id > 0) p_left = bridge[(warp_id - 1) * BR_W + R];
				}
			}

			const int ii = q - tid;
			if (valid && ii >= 0 && ii < n1) {
				if (tid == 0) {
					if (s == 0) {
						#pragma unroll
						for (int u = 0; u < R; ++u) west[u] = static_cast<T>(1);
					} else {
						#pragma unroll
						for (int u = 0; u < R; ++u) west[u] = prev_ic[ii * R + u + 1];
					}
				}

				T dot;
				if constexpr (IS_RBF) {
					const T* x1 = p.use_sm_x ? (sm_x + static_cast<size_t>(ii + 1) * D_str) : (X + static_cast<size_t>(ii + 1) * D);
					const T d11 = p.use_sm_y
						? rbf_dist_sq_smy_<T, W>(x1, sm_y, tid, D)
						: rbf_dist_sq_ptr_(x1, Y + static_cast<size_t>(jj + 1) * D, D);
					const T p11 = rbf_exp_val_(d11, p.param);
					const T p10 = (tid == 0) ? rbf_exp_val_(rbf_dist_sq_ptr_(x1, Y + static_cast<size_t>(j0) * D, D), p.param) : p_left;
					dot = ((p11 - p10) - (p01 - p00)) * p.df;
					p01 = p11; p00 = p10; prev_p_east = p11;
					if constexpr (WRITE_WS) s_p_ws[static_cast<size_t>(q) * W + tid] = p11;
				} else {
					dot = linear_cell_dot_<T, W>(X, Y, sm_x, sm_y, ii, jj, tid, D, D_str, scale_df, p.use_sm_x, p.use_sm_y);
				}

				T* q_dst = WRITE_WS ? (s_k_ws + static_cast<size_t>(q) * (R * R * W) + tid) : nullptr;
				pde_fwd_tile_step_<T, R>(dot, west, nw_corner, north, h, prev_east, [&](int u, int k, T cur) {
					if constexpr (WRITE_WS) q_dst[static_cast<size_t>(u * R + k) * W] = cur;
				});

				if (tid == active - 1) {
					if (next_ic) {
						if constexpr (WRITE_WS) { if (ii == 0) next_ic[0] = static_cast<T>(1); }
						#pragma unroll
						for (int u = 0; u < R; ++u) next_ic[ii * R + u + 1] = prev_east[u];
					}
					if constexpr (!WRITE_WS) {
						if (s == num_strips - 1 && ii == n1 - 1) {
							const T final_val = prev_east[R - 1];
							if (!p.is_gram) out[a] = final_val;
							else if (p.transposed_out) out[b * p.B1 + a] = final_val;
							else {
								out[a * p.B2 + b] = final_val;
								if (p.symmetric && a != b) out[b * p.B2 + a] = final_val;
							}
						}
					}
				}
			}

			bridge_wave_out_<T, R, NW>(bridge, prev_east, warp_id, lane, BR_W);
			if constexpr (NW > 1) {
				if constexpr (IS_RBF) {
					if (lane == 31 && warp_id + 1 < NW) bridge[warp_id * BR_W + R] = prev_p_east;
				}
				__syncthreads();
			}
		}
		if (s + 1 < num_strips) block_sync_<NW>();
	}
}

//////////////////////////////////////////////////////////////////////////////////////////////
// 4. Fused Path Backward Pass-2 Coalesced Wavefront Workspace Kernel (two-row rolling K_ws)
//////////////////////////////////////////////////////////////////////////////////////////////

template<typename T, int R, int NW, bool IS_RBF>
__global__ __launch_bounds__(NW * 32, k_min_blocks_per_sm_<T, NW>)
void paths_bwd_wave_ws_kernel(
	const T* __restrict__ path1, const T* __restrict__ path2, const T* __restrict__ derivs,
	const T* __restrict__ K_ws, const T* __restrict__ P_ws, const T* __restrict__ strip_ic,
	T* __restrict__ grad1, T* __restrict__ grad2, PathsFusedArgs<T> p
) {
	constexpr int W = NW * 32;
	constexpr int BR_W = R + 2 + (IS_RBF ? 1 : 0);
	const uint64_t local_task = cuda_batch_index();
	if (local_task >= p.task_count) return;
	const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;

	uint64_t a = 0, b = 0;
	decode_pair_(p.task_offset + local_task, p.B1, p.B2, p.is_gram, p.symmetric, a, b);

	const int L1 = p.L1, L2 = p.L2, D = p.D, D_str = padded_dim_(D), n1 = L1 - 1, n2 = L2 - 1;
	const int dl1 = n1 * R + 1, x_rows = IS_RBF ? L1 : n1;
	const T* X = path1 + a * static_cast<size_t>(L1) * D;
	const T* Y = path2 + b * static_cast<size_t>(L2) * D;
	const T scale_df = p.param * p.df;
	const T two_param = static_cast<T>(2.0) * p.param;

	const bool calc_x = (grad1 != nullptr) || (p.symmetric && grad2 != nullptr);
	const bool calc_y = (grad2 != nullptr) || (p.symmetric && grad1 != nullptr);
	const bool do_mirror = (p.symmetric && a != b);
	const uint64_t d_idx_ab = p.transposed_out ? (b * p.B1 + a) : (a * p.B2 + b);
	const T seed = p.symmetric ? static_cast<T>(1) : (p.is_gram ? derivs[d_idx_ab] : derivs[a]);
	const T w_ab = p.symmetric ? derivs[a * p.B2 + b] : static_cast<T>(1);
	const T w_ba = do_mirror ? derivs[b * p.B2 + a] : static_cast<T>(0);

	const int num_strips = (n2 + W - 1) / W;
	const bool multi_strip = (num_strips > 1);
	const int max_active = (n2 < W) ? n2 : W;
	const size_t strip_k_stride = static_cast<size_t>(n1 + max_active - 1) * R * R * W;
	const size_t strip_p_stride = static_cast<size_t>(n1 + max_active - 1) * W;

	const T* my_k_ws = K_ws + local_task * p.k_task_stride;
	const T* my_p_ws = IS_RBF ? (P_ws + local_task * p.p_task_stride) : nullptr;
	const T* my_ic = multi_strip ? (strip_ic + local_task * p.ic_task_stride) : nullptr;

	extern __shared__ char raw_smem[];
	T* smem = reinterpret_cast<T*>(raw_smem);
	size_t off = 0;
	T* bridge = nullptr;
	if constexpr (NW > 1) { bridge = smem + off; off += static_cast<size_t>(NW * BR_W); }
	T* sm_dx = calc_x ? (smem + off) : nullptr;
	if (calc_x) off += static_cast<size_t>(x_rows) * D_str;
	T* sm_dy = calc_y ? (smem + off) : nullptr;
	if (calc_y) off += static_cast<size_t>(D) * W;
	T* sm_dy0 = nullptr;
	if constexpr (IS_RBF) { if (calc_y) { sm_dy0 = smem + off; off += static_cast<size_t>(D); } }
	T* ic_g = nullptr, *ic_a = nullptr, *ic_b = nullptr, *ic_dg = nullptr;
	if (multi_strip) {
		ic_g = smem + off; off += static_cast<size_t>(dl1);
		ic_a = smem + off; off += static_cast<size_t>(n1);
		ic_b = smem + off; off += static_cast<size_t>(n1);
		if constexpr (IS_RBF) { ic_dg = smem + off; off += static_cast<size_t>(n1); }
	}
	T* sm_y = p.use_sm_y ? (smem + off) : nullptr;
	if (p.use_sm_y) off += static_cast<size_t>(D) * W;
	T* sm_x = p.use_sm_x ? (smem + off) : nullptr;

	if (calc_x) {
		const int tot = x_rows * D_str;
		for (int idx = tid; idx < tot; idx += W) sm_dx[idx] = static_cast<T>(0);
	}
	if constexpr (IS_RBF) {
		if (calc_y) { for (int k = tid; k < D; k += W) sm_dy0[k] = static_cast<T>(0); }
	}
	if (p.use_sm_x) preload_sm_x_<T, W, IS_RBF>(sm_x, X, x_rows, D, D_str, tid);
	block_sync_<NW>();

	for (int s = num_strips - 1; s >= 0; --s) {
		const int j0 = s * W;
		const int active = (n2 - j0 < W) ? (n2 - j0) : W;
		const bool valid = (tid < active);
		const int l_f = valid ? (active - 1 - tid) : 0;
		const int jj = j0 + l_f;
		const T* s_k_ws = my_k_ws + static_cast<size_t>(s) * strip_k_stride;
		const T* s_p_ws = IS_RBF ? (my_p_ws + static_cast<size_t>(s) * strip_p_stride) : nullptr;
		const T* s_left_ic = (s > 0) ? (my_ic + static_cast<size_t>(s - 1) * dl1) : nullptr;

		if (valid) {
			if (p.use_sm_y) preload_sm_y_<T, W, IS_RBF>(sm_y, Y, jj, D, scale_df, tid);
			if (calc_y) { for (int k = 0; k < D; ++k) sm_dy[k * W + tid] = static_cast<T>(0); }
		}

		T north_g[R], h[R], prev_east_g[R];
		#pragma unroll
		for (int c = 0; c < R; ++c) { north_g[c] = static_cast<T>(0); h[c] = static_cast<T>(0); prev_east_g[c] = static_cast<T>(0); }
		T nw_g_corner = static_cast<T>(0);
		T prev_alpha_row = static_cast<T>(0), prev_beta_row = static_cast<T>(0), prev_beta_nw_corner = static_cast<T>(0);
		T prev_alpha_col = static_cast<T>(0), prev_beta_col = static_cast<T>(0);
		T g_below = static_cast<T>(0), g_br = static_cast<T>(0), prev_g_col = static_cast<T>(0);

		const int total_steps = n1 + active - 1;
		for (int q = 0; q < total_steps; ++q) {
			T west_g[R], alpha_left, beta_left, g_right = static_cast<T>(0);
			shfl_wave_in_bwd_<T, R, NW, IS_RBF>(
				west_g, prev_east_g, alpha_left, beta_left, g_right,
				prev_alpha_col, prev_beta_col, prev_g_col, bridge, warp_id, lane, BR_W);

			const int ti = q - tid;
			if (valid && ti >= 0 && ti < n1) {
				if (tid == 0) {
					if (s == num_strips - 1) {
						#pragma unroll
						for (int u = 0; u < R; ++u) west_g[u] = static_cast<T>(0);
						alpha_left = static_cast<T>(0); beta_left = static_cast<T>(0);
						if constexpr (IS_RBF) g_right = static_cast<T>(0);
					} else {
						#pragma unroll
						for (int u = 0; u < R; ++u) west_g[u] = ic_g[ti * R + u + 1];
						alpha_left = ic_a[ti]; beta_left = ic_b[ti];
						if constexpr (IS_RBF) g_right = ic_dg[ti];
					}
				}

				const int ii = n1 - 1 - ti;
				const int q_f = ii + l_f;
				T dot, p11 = static_cast<T>(0), p01 = static_cast<T>(0), p10 = static_cast<T>(0), p00 = static_cast<T>(0);
				if constexpr (IS_RBF) {
					const T* x0_p = p.use_sm_x ? (sm_x + static_cast<size_t>(ii) * D_str) : (X + static_cast<size_t>(ii) * D);
					const T* x1_p = p.use_sm_x ? (x0_p + D_str) : (x0_p + D);
					p11 = s_p_ws[static_cast<size_t>(q_f) * W + l_f];
					p01 = (ii == 0)
						? rbf_exp_val_(p.use_sm_y ? rbf_dist_sq_smy_<T, W>(x0_p, sm_y, tid, D) : rbf_dist_sq_ptr_(x0_p, Y + static_cast<size_t>(jj + 1) * D, D), p.param)
						: s_p_ws[static_cast<size_t>(q_f - 1) * W + l_f];
					p10 = (l_f == 0)
						? rbf_exp_val_(rbf_dist_sq_ptr_(x1_p, Y + static_cast<size_t>(j0) * D, D), p.param)
						: s_p_ws[static_cast<size_t>(q_f - 1) * W + (l_f - 1)];
					if (ii == 0) p00 = rbf_exp_val_(rbf_dist_sq_ptr_(x0_p, Y + static_cast<size_t>(jj) * D, D), p.param);
					else if (l_f == 0) p00 = rbf_exp_val_(rbf_dist_sq_ptr_(x0_p, Y + static_cast<size_t>(j0) * D, D), p.param);
					else p00 = s_p_ws[static_cast<size_t>(q_f - 2) * W + (l_f - 1)];
					dot = ((p11 - p10) - (p01 - p00)) * p.df;
				} else {
					dot = linear_cell_dot_<T, W>(X, Y, sm_x, sm_y, ii, jj, tid, D, D_str, scale_df, p.use_sm_x, p.use_sm_y);
				}

				const T* qf_ptr   = s_k_ws + static_cast<size_t>(q_f) * (R * R * W);
				const T* qfm1_ptr = (q_f > 0) ? (qf_ptr - (R * R * W)) : nullptr;
				const T* qfm2_ptr = (q_f > 1) ? (qfm1_ptr - (R * R * W)) : nullptr;

				const T g_acc = pde_bwd_tile_step_<T, R>(
					dot, west_g, nw_g_corner, north_g, h, prev_east_g,
					alpha_left, beta_left, prev_alpha_row, prev_beta_row, prev_beta_nw_corner,
					prev_alpha_col, prev_beta_col,
					[&](int ur, int kc) -> T {
						if (ur == 0) {
							if (ii == 0) return static_cast<T>(1);
							if (kc == 0) return (l_f == 0) ? (s_left_ic ? s_left_ic[ii * R] : static_cast<T>(1))
								: qfm2_ptr[static_cast<size_t>((R - 1) * R + (R - 1)) * W + (l_f - 1)];
							return qfm1_ptr[static_cast<size_t>((R - 1) * R + (kc - 1)) * W + l_f];
						}
						if (kc == 0)
							return (l_f == 0) ? (s_left_ic ? s_left_ic[ii * R + ur] : static_cast<T>(1))
								: qfm1_ptr[static_cast<size_t>((ur - 1) * R + (R - 1)) * W + (l_f - 1)];
						return qf_ptr[static_cast<size_t>((ur - 1) * R + (kc - 1)) * W + l_f];
					},
					[&](int u, int k) -> T {
						return (s == num_strips - 1 && tid == 0 && ti == 0 && u == 0 && k == 0) ? seed : static_cast<T>(0);
					});

				if constexpr (IS_RBF) {
					const T g_cur = g_acc * p.df;
					const T* x0_p = p.use_sm_x ? (sm_x + static_cast<size_t>(ii) * D_str) : (X + static_cast<size_t>(ii) * D);
					const T* x1_p = p.use_sm_x ? (x0_p + D_str) : (x0_p + D);
					const T* y1_p = Y + static_cast<size_t>(jj + 1) * D;
					T* dx1_dst = calc_x ? (sm_dx + static_cast<size_t>(ii + 1) * D_str) : nullptr;
					const T w11 = (g_cur - g_below - g_right + g_br) * p11 * two_param;
					for (int k = 0; k < D; ++k) {
						const T diff = (p.use_sm_y ? sm_y[k * W + tid] : y1_p[k]) - x1_p[k];
						if (calc_x) dx1_dst[k] = fma(w11, diff, dx1_dst[k]);
						if (calc_y) sm_dy[k * W + tid] = fma(-w11, diff, sm_dy[k * W + tid]);
					}
					if (ii == 0) {
						const T w01 = (-g_cur + g_right) * p01 * two_param;
						for (int k = 0; k < D; ++k) {
							const T diff = (p.use_sm_y ? sm_y[k * W + tid] : y1_p[k]) - x0_p[k];
							if (calc_x) sm_dx[k] = fma(w01, diff, sm_dx[k]);
							if (calc_y) sm_dy[k * W + tid] = fma(-w01, diff, sm_dy[k * W + tid]);
						}
					}
					if (s == 0 && l_f == 0) {
						const T w10 = (-g_cur + g_below) * p10 * two_param;
						for (int k = 0; k < D; ++k) {
							const T diff = Y[k] - x1_p[k];
							if (calc_x) dx1_dst[k] = fma(w10, diff, dx1_dst[k]);
							if (calc_y) sm_dy0[k] = fma(-w10, diff, sm_dy0[k]);
						}
						if (ii == 0) {
							const T w00 = g_cur * p00 * two_param;
							for (int k = 0; k < D; ++k) {
								const T diff = Y[k] - x0_p[k];
								if (calc_x) sm_dx[k] = fma(w00, diff, sm_dx[k]);
								if (calc_y) sm_dy0[k] = fma(-w00, diff, sm_dy0[k]);
							}
						}
					}
					g_below = g_cur; g_br = g_right; prev_g_col = g_cur;
				} else {
					const T w_lin = g_acc * scale_df;
					if (calc_x) {
						T* dx_dst = sm_dx + static_cast<size_t>(ii) * D_str;
						const T* y0 = Y + static_cast<size_t>(jj) * D;
						for (int k = 0; k < D; ++k) {
							if (p.use_sm_y) dx_dst[k] = fma(g_acc, sm_y[k * W + tid], dx_dst[k]);
							else dx_dst[k] = fma(w_lin, y0[k + D] - y0[k], dx_dst[k]);
						}
					}
					if (calc_y) {
						const T* x0 = p.use_sm_x ? (sm_x + static_cast<size_t>(ii) * D_str) : (X + static_cast<size_t>(ii) * D);
						for (int k = 0; k < D; ++k) {
							const T dx = p.use_sm_x ? x0[k] : (x0[k + D] - x0[k]);
							sm_dy[k * W + tid] = fma(w_lin, dx, sm_dy[k * W + tid]);
						}
					}
				}

				if (tid == active - 1 && s > 0) {
					#pragma unroll
					for (int u = 0; u < R; ++u) ic_g[ti * R + u + 1] = prev_east_g[u];
					ic_a[ti] = prev_alpha_col; ic_b[ti] = prev_beta_col;
					if constexpr (IS_RBF) ic_dg[ti] = prev_g_col;
				}
			}

			bridge_wave_out_bwd_<T, R, NW, IS_RBF>(
				bridge, prev_east_g, prev_alpha_col, prev_beta_col, prev_g_col, warp_id, lane, BR_W);
		}

		block_sync_<NW>();

		if (calc_y) {
			if constexpr (IS_RBF) {
				if (valid) {
					for (int k = 0; k < D; ++k) {
						const size_t idx2 = (b * static_cast<size_t>(L2) + jj + 1) * D + k;
						const size_t idx1 = (b * static_cast<size_t>(L1) + jj + 1) * D + k;
						write_path_grad_(grad2, grad1, idx2, idx1, sm_dy[k * W + tid], w_ab, w_ba, p.is_gram, do_mirror, false);
					}
				}
				if (s == 0) {
					for (int k = tid; k < D; k += W) {
						write_path_grad_(grad2, grad1, b * static_cast<size_t>(L2) * D + k, b * static_cast<size_t>(L1) * D + k,
							sm_dy0[k], w_ab, w_ba, p.is_gram, do_mirror, false);
					}
				}
			} else {
				const int tot = (active + 1) * D;
				for (int idx = tid; idx < tot; idx += W) {
					const int lv = idx / D, k = idx - lv * D, j = j0 + lv;
					const T v = (lv > 0 ? sm_dy[k * W + (active - lv)] : static_cast<T>(0))
						- (lv < active ? sm_dy[k * W + (active - 1 - lv)] : static_cast<T>(0));
					const size_t idx2 = (b * static_cast<size_t>(L2) + j) * D + k;
					const size_t idx1 = (b * static_cast<size_t>(L1) + j) * D + k;
					write_path_grad_(grad2, grad1, idx2, idx1, v, w_ab, w_ba, p.is_gram, do_mirror, true);
				}
			}
		}

		if (s > 0) block_sync_<NW>();
	}

	if (calc_x) {
		const int tot = L1 * D;
		for (int idx = tid; idx < tot; idx += W) {
			const int i = idx / D, k = idx - i * D;
			const T v = IS_RBF ? sm_dx[i * D_str + k]
				: ((i > 0 ? sm_dx[(i - 1) * D_str + k] : static_cast<T>(0)) - (i < n1 ? sm_dx[i * D_str + k] : static_cast<T>(0)));
			const size_t idx1 = a * static_cast<size_t>(L1) * D + idx;
			const size_t idx2 = a * static_cast<size_t>(L2) * D + idx;
			write_path_grad_(grad1, grad2, idx1, idx2, v, w_ab, w_ba, p.is_gram, do_mirror, false);
		}
	}
}

//////////////////////////////////////////////////////////////////////////////////////////////
// 5. General Chunked Gram Fallback Kernels (arbitrary do1/do2, huge D or L)
//////////////////////////////////////////////////////////////////////////////////////////////

template<typename T>
__global__ void compute_gram_batch_kernel(
	const T* __restrict__ path1, const T* __restrict__ path2, T* __restrict__ gram_out,
	uint64_t task_offset, uint64_t task_count, uint64_t B1, uint64_t B2,
	bool is_gram, bool symmetric, uint64_t L1, uint64_t L2, int D, int kernel_type, T param
) {
	const uint64_t local_task = cuda_batch_index();
	if (local_task >= task_count) return;
	uint64_t a = 0, b = 0;
	decode_pair_(task_offset + local_task, B1, B2, is_gram, symmetric, a, b);

	const uint64_t n1 = L1 - 1, n2 = L2 - 1, gram_len = n1 * n2;
	const T* X = path1 + a * L1 * D;
	const T* Y = path2 + b * L2 * D;
	T* dst = gram_out + local_task * gram_len;

	for (uint64_t idx = threadIdx.x; idx < gram_len; idx += blockDim.x) {
		const uint64_t i = idx / n2, j = idx - i * n2;
		const T* x0 = X + i * D, *x1 = x0 + D, *y0 = Y + j * D, *y1 = y0 + D;
		if (kernel_type == 0) {
			T acc = static_cast<T>(0);
			for (int k = 0; k < D; ++k) acc = fma(x1[k] - x0[k], y1[k] - y0[k], acc);
			dst[idx] = acc * param;
		} else {
			const T p11 = rbf_exp_val_(rbf_dist_sq_ptr_(x1, y1, D), param);
			const T p10 = rbf_exp_val_(rbf_dist_sq_ptr_(x1, y0, D), param);
			const T p01 = rbf_exp_val_(rbf_dist_sq_ptr_(x0, y1, D), param);
			const T p00 = rbf_exp_val_(rbf_dist_sq_ptr_(x0, y0, D), param);
			dst[idx] = (p11 - p10) - (p01 - p00);
		}
	}
}

template<typename T>
__global__ void scatter_or_gather_paths_scalar_kernel(
	const T* __restrict__ src, T* __restrict__ dst,
	uint64_t task_offset, uint64_t task_count, uint64_t B1, uint64_t B2,
	bool is_gram, bool symmetric, bool transposed_out, bool is_gather
) {
	for (uint64_t local = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		local < task_count; local += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
		uint64_t a = 0, b = 0;
		decode_pair_(task_offset + local, B1, B2, is_gram, symmetric, a, b);
		if (is_gather) {
			if (symmetric) dst[local] = static_cast<T>(1);
			else if (!is_gram) dst[local] = src[a];
			else dst[local] = src[transposed_out ? (b * B1 + a) : (a * B2 + b)];
		} else {
			const T val = src[local];
			if (!is_gram) dst[a] = val;
			else if (transposed_out) dst[b * B1 + a] = val;
			else {
				dst[a * B2 + b] = val;
				if (symmetric && a != b) dst[b * B2 + a] = val;
			}
		}
	}
}

template<typename T>
__device__ __forceinline__ void scatter_one_side_grad_(
	const T* A, const T* B, const T* dg, T* primary, T* mirror,
	uint64_t a_idx, uint64_t LA, uint64_t LB, int D, uint64_t n1, uint64_t n2,
	bool dg_transposed, int kernel_type, T param, T w_ab, T w_ba, bool is_gram, bool do_mirror
) {
	const T two_param = static_cast<T>(2.0) * param;
	const uint64_t tot = LA * D;
	const auto dg_at = [&](uint64_t r, uint64_t c) -> T {
		return dg[dg_transposed ? (c * n2 + r) : (r * n2 + c)];
	};
	for (uint64_t idx = threadIdx.x; idx < tot; idx += blockDim.x) {
		const uint64_t i = idx / D;
		const int k = static_cast<int>(idx - i * D);
		T acc = static_cast<T>(0);
		if (kernel_type == 0) {
			for (uint64_t j = 0; j + 1 < LB; ++j) {
				const T w = (i > 0 ? dg_at(i - 1, j) : static_cast<T>(0))
					- (i + 1 < LA ? dg_at(i, j) : static_cast<T>(0));
				acc = fma(w, B[(j + 1) * D + k] - B[j * D + k], acc);
			}
			acc *= param;
		} else {
			const T* ai = A + i * D;
			for (uint64_t j = 0; j < LB; ++j) {
				const T dp =
					  ((i > 0 && j > 0) ? dg_at(i - 1, j - 1) : static_cast<T>(0))
					- ((i + 1 < LA && j > 0) ? dg_at(i, j - 1) : static_cast<T>(0))
					- ((i > 0 && j + 1 < LB) ? dg_at(i - 1, j) : static_cast<T>(0))
					+ ((i + 1 < LA && j + 1 < LB) ? dg_at(i, j) : static_cast<T>(0));
				const T p = rbf_exp_val_(rbf_dist_sq_ptr_(ai, B + j * D, D), param);
				acc = fma(dp * p * two_param, B[j * D + k] - ai[k], acc);
			}
		}
		const size_t p_off = a_idx * LA * D + idx;
		const size_t m_off = a_idx * LB * D + idx;
		write_path_grad_(primary, mirror, p_off, m_off, acc, w_ab, w_ba, is_gram, do_mirror, false);
	}
}

template<typename T>
__global__ void scatter_gram_grad_to_paths_kernel(
	const T* __restrict__ path1, const T* __restrict__ path2,
	const T* __restrict__ derivs, const T* __restrict__ d_gram,
	T* __restrict__ grad1, T* __restrict__ grad2,
	uint64_t task_offset, uint64_t task_count, uint64_t B1, uint64_t B2,
	bool is_gram, bool symmetric, uint64_t L1, uint64_t L2, int D, int kernel_type, T param
) {
	const uint64_t local_task = cuda_batch_index();
	if (local_task >= task_count) return;
	uint64_t a = 0, b = 0;
	decode_pair_(task_offset + local_task, B1, B2, is_gram, symmetric, a, b);

	const uint64_t n1 = L1 - 1, n2 = L2 - 1;
	const T* X = path1 + a * L1 * D;
	const T* Y = path2 + b * L2 * D;
	const T* dg = d_gram + local_task * (n1 * n2);
	const bool calc_x = (grad1 != nullptr) || (symmetric && grad2 != nullptr);
	const bool calc_y = (grad2 != nullptr) || (symmetric && grad1 != nullptr);
	const bool do_mirror = (symmetric && a != b);
	const T w_ab = symmetric ? derivs[a * B2 + b] : static_cast<T>(1);
	const T w_ba = do_mirror ? derivs[b * B2 + a] : static_cast<T>(0);

	if (calc_x)
		scatter_one_side_grad_(X, Y, dg, grad1, grad2, a, L1, L2, D, n1, n2, false, kernel_type, param, w_ab, w_ba, is_gram, do_mirror);
	if (calc_y)
		scatter_one_side_grad_(Y, X, dg, grad2, grad1, b, L2, L1, D, n1, n2, true, kernel_type, param, w_ab, w_ba, is_gram, do_mirror);
}

//////////////////////////////////////////////////////////////////////////////////////////////
// 6. Clean Non-Lambda Dispatchers & Host Drivers
//////////////////////////////////////////////////////////////////////////////////////////////

struct GramPdeLayout {
	uint64_t n1, n2, dl1, dl2, odl1, odl2, steps_rows, steps_cols;
	bool transposed, coarse;
	int r, nw;
};

inline GramPdeLayout make_gram_pde_layout_(uint64_t length1, uint64_t length2, uint64_t do1, uint64_t do2) {
	const uint64_t n1 = length1 - 1, n2 = length2 - 1;
	const uint64_t dl1 = (n1 << do1) + 1, dl2 = (n2 << do2) + 1;
	const bool transposed = (dl2 > dl1);
	const uint64_t odl1 = transposed ? dl2 : dl1, odl2 = transposed ? dl1 : dl2;
	const bool coarse = (do1 == do2 && do1 <= 2);
	const uint64_t steps_rows = coarse ? (transposed ? n2 : n1) : (odl1 - 1);
	const uint64_t steps_cols = coarse ? (transposed ? n1 : n2) : (odl2 - 1);
	return { n1, n2, dl1, dl2, odl1, odl2, steps_rows, steps_cols,
		transposed, coarse, coarse ? (1 << static_cast<int>(do1)) : 1, select_sk_nw_(steps_cols) };
}

template<typename T, int R, int NW>
void launch_gram_kernel_(
	bool is_bwd, const T* gram, const T* derivs, const T* k_grid, T* out, T* ws_ic,
	GramPdeArgs<T> args, const GramPdeLayout& lay
) {
	constexpr int W = NW * 32;
	const bool multi_strip = is_bwd ? (lay.steps_cols > W) : (!args.return_grid && lay.steps_cols > W);
	const size_t bridge_bytes = (NW > 1) ? static_cast<size_t>(NW * (is_bwd ? (R + 2) : R)) * sizeof(T) : 0;
	const size_t ic_bytes = static_cast<size_t>(is_bwd ? (lay.odl1 + 2 * lay.steps_rows) : lay.odl1) * sizeof(T);
	args.use_sm_ic = multi_strip && (bridge_bytes + ic_bytes <= k_max_smem_bytes);
	const size_t smem = bridge_bytes + (args.use_sm_ic ? ic_bytes : 0);
	const cudaStream_t stream = cusig_active_stream();
	const dim3 grid = make_cuda_batch_grid_chunk(1, args.task_count, 0).grid;
	if (!is_bwd)
		sig_kernel_gram_fwd_kernel<T, R, NW><<<grid, W, smem, stream>>>(gram, out, ws_ic, args);
	else
		sig_kernel_gram_bwd_kernel<T, R, NW><<<grid, W, smem, stream>>>(gram, derivs, k_grid, out, ws_ic, args);
}

template<typename T, int R>
void dispatch_gram_nw_(
	int nw, bool is_bwd, const T* gram, const T* derivs, const T* k_grid, T* out, T* ws_ic,
	GramPdeArgs<T> args, const GramPdeLayout& lay
) {
	switch (nw) {
	case 1: launch_gram_kernel_<T, R, 1>(is_bwd, gram, derivs, k_grid, out, ws_ic, args, lay); break;
	case 2: launch_gram_kernel_<T, R, 2>(is_bwd, gram, derivs, k_grid, out, ws_ic, args, lay); break;
	case 4: launch_gram_kernel_<T, R, 4>(is_bwd, gram, derivs, k_grid, out, ws_ic, args, lay); break;
	default: launch_gram_kernel_<T, R, 8>(is_bwd, gram, derivs, k_grid, out, ws_ic, args, lay); break;
	}
}

template<typename T>
size_t gram_global_ic_elems_(
	bool is_bwd, uint64_t length1, uint64_t length2, uint64_t do1, uint64_t do2, bool return_grid
) {
	if ((!is_bwd && return_grid) || length1 <= 1 || length2 <= 1) return 0;
	const auto lay = make_gram_pde_layout_(length1, length2, do1, do2);
	if (lay.steps_cols <= static_cast<uint64_t>(lay.nw) * 32) return 0;
	const size_t ic_elems = static_cast<size_t>(is_bwd ? (lay.odl1 + 2 * lay.steps_rows) : lay.odl1);
	const size_t br_elems = (lay.nw > 1) ? static_cast<size_t>(lay.nw * (is_bwd ? (lay.r + 2) : lay.r)) : 0;
	return ((br_elems + ic_elems) * sizeof(T) <= k_max_smem_bytes) ? 0 : ic_elems;
}

template<typename T>
void sig_kernel_gram_launch_(
	bool is_bwd, const T* gram, const T* derivs, const T* k_grid, T* out, T* ws_ic,
	uint64_t task_offset, uint64_t task_count,
	uint64_t length1, uint64_t length2, uint64_t do1, uint64_t do2, bool return_grid
) {
	const auto lay = make_gram_pde_layout_(length1, length2, do1, do2);
	GramPdeArgs<T> args{
		task_offset, task_count, lay.n1, lay.n2, lay.dl1, lay.dl2,
		static_cast<int>(lay.transposed ? do2 : do1), static_cast<int>(lay.transposed ? do1 : do2),
		static_cast<T>(1.0) / static_cast<T>(1ULL << (do1 + do2)),
		return_grid, lay.transposed, false, (is_bwd && !lay.coarse)
	};
	if (args.use_atomic) {
		const size_t gram_elems = static_cast<size_t>(lay.n1 * lay.n2);
		CUDA_CHECK(cudaMemsetAsync(out + task_offset * gram_elems, 0, task_count * gram_elems * sizeof(T), cusig_active_stream()));
	}
	if (lay.coarse && do1 == 1) dispatch_gram_nw_<T, 2>(lay.nw, is_bwd, gram, derivs, k_grid, out, ws_ic, args, lay);
	else if (lay.coarse && do1 == 2) dispatch_gram_nw_<T, 4>(lay.nw, is_bwd, gram, derivs, k_grid, out, ws_ic, args, lay);
	else dispatch_gram_nw_<T, 1>(lay.nw, is_bwd, gram, derivs, k_grid, out, ws_ic, args, lay);
}

template<typename T>
void run_gram_pde_batched_(
	bool is_bwd, const T* gram, const T* derivs, const T* k_grid, T* out, uint64_t batch_size,
	uint64_t length1, uint64_t length2, uint64_t do1, uint64_t do2, bool return_grid, const char* op_name
) {
	const size_t ic_elems = gram_global_ic_elems_<T>(is_bwd, length1, length2, do1, do2, return_grid);
	if (ic_elems == 0) {
		for (uint64_t off = 0; off < batch_size;) {
			const auto chunk = make_cuda_batch_grid_chunk(1, batch_size, off);
			sig_kernel_gram_launch_<T>(is_bwd, gram, derivs, k_grid, out, nullptr, chunk.offset, chunk.size,
				length1, length2, do1, do2, return_grid);
			off += chunk.size;
		}
		check_cuda_kernel_launch();
	} else {
		const uint64_t cap_hint = choose_ws_cap_hint_(batch_size, ic_elems * sizeof(T));
		with_sk_workspace_<T>(batch_size, ic_elems, cap_hint, op_name,
			[&](T* ws_ic, uint64_t cap) {
				for (uint64_t off = 0; off < batch_size; off += cap) {
					const uint64_t sz = std::min<uint64_t>(cap, batch_size - off);
					sig_kernel_gram_launch_<T>(is_bwd, gram, derivs, k_grid, out, ws_ic, off, sz,
						length1, length2, do1, do2, return_grid);
				}
			});
	}
}

template<typename T>
void configure_sm_xy_(PathsFusedArgs<T>& p, size_t& smem, size_t sm_y_bytes, size_t sm_x_bytes) {
	p.use_sm_y = (smem + sm_y_bytes <= k_opt_smem_bytes);
	if (p.use_sm_y) smem += sm_y_bytes;
	p.use_sm_x = (smem + sm_x_bytes <= k_opt_smem_bytes);
	if (p.use_sm_x) smem += sm_x_bytes;
}

template<typename T, int R, int NW, bool IS_RBF>
void launch_paths_fused_(
	bool is_bwd, const T* path1, const T* path2, const T* derivs,
	T* out, T* grad1, T* grad2, uint64_t total_tasks, PathsFusedArgs<T> p, size_t req_bwd_bytes
) {
	constexpr int W = NW * 32;
	constexpr int BR_W = R + (IS_RBF ? 1 : 0);
	const int n1 = p.L1 - 1, n2 = p.L2 - 1, dl1 = n1 * R + 1, x_rows = IS_RBF ? p.L1 : n1;
	const size_t sm_y_bytes = static_cast<size_t>(p.D) * W * sizeof(T);
	const size_t sm_x_bytes = static_cast<size_t>(x_rows) * padded_dim_(p.D) * sizeof(T);
	const size_t br_bytes = (NW > 1) ? static_cast<size_t>(NW * BR_W) * sizeof(T) : 0;

	const cudaStream_t stream = cusig_active_stream();
	if (!is_bwd) {
		const bool multi_strip = (n2 > W);
		size_t smem = br_bytes;
		const size_t ic_bytes = static_cast<size_t>(dl1) * sizeof(T);
		p.use_sm_ic = multi_strip && (smem + ic_bytes <= k_max_smem_bytes);
		if (p.use_sm_ic) smem += ic_bytes;
		configure_sm_xy_(p, smem, sm_y_bytes, sm_x_bytes);

		if (!(multi_strip && !p.use_sm_ic)) {
			for (uint64_t off = 0; off < total_tasks;) {
				const auto chunk = make_cuda_batch_grid_chunk(1, total_tasks, off);
				p.task_offset = chunk.offset; p.task_count = chunk.size;
				paths_fwd_kernel<T, R, NW, IS_RBF, false><<<chunk.grid, W, smem, stream>>>(path1, path2, out, nullptr, nullptr, nullptr, p);
				off += chunk.size;
			}
			check_cuda_kernel_launch();
		} else {
			const uint64_t cap_hint = choose_ws_cap_hint_(total_tasks, ic_bytes);
			with_sk_workspace_<T>(total_tasks, static_cast<size_t>(dl1), cap_hint, "sig_kernel_paths_cuda",
				[&](T* ws_ic, uint64_t cap) {
					for (uint64_t off = 0; off < total_tasks; off += cap) {
						const uint64_t sz = std::min<uint64_t>(cap, total_tasks - off);
						p.task_offset = off; p.task_count = sz;
						paths_fwd_kernel<T, R, NW, IS_RBF, false><<<make_cuda_batch_grid_chunk(1, sz, 0).grid, W, smem, stream>>>(
							path1, path2, out, nullptr, nullptr, ws_ic, p);
					}
				});
		}
		return;
	}

	const char* op = "sig_kernel_paths_backprop_cuda";
	const int num_strips = (n2 + W - 1) / W, max_active = (n2 < W) ? n2 : W;
	const size_t strip_steps = static_cast<size_t>(n1 + max_active - 1);
	const size_t strip_w = checked_cuda_size_mul(strip_steps, static_cast<size_t>(W), op);
	p.k_task_stride = checked_cuda_size_mul(static_cast<size_t>(num_strips), checked_cuda_size_mul(strip_w, static_cast<size_t>(R * R), op), op);
	p.p_task_stride = IS_RBF ? checked_cuda_size_mul(static_cast<size_t>(num_strips), strip_w, op) : 0;
	p.ic_task_stride = (num_strips > 1) ? checked_cuda_size_mul(static_cast<size_t>(num_strips - 1), static_cast<size_t>(dl1), op) : 0;
	const size_t row_elems = checked_cuda_size_add(checked_cuda_size_add(p.k_task_stride, p.p_task_stride, op), p.ic_task_stride, op);

	PathsFusedArgs<T> pf = p, pb = p;
	size_t smem_f = br_bytes, smem_b = req_bwd_bytes;
	configure_sm_xy_(pf, smem_f, sm_y_bytes, sm_x_bytes);
	configure_sm_xy_(pb, smem_b, sm_y_bytes, sm_x_bytes);

	const uint64_t cap_hint = choose_ws_cap_hint_(total_tasks, row_elems * sizeof(T));
	with_sk_workspace_<T>(total_tasks, row_elems, cap_hint, op,
		[&](T* ws, uint64_t cap) {
			for (uint64_t off = 0; off < total_tasks; off += cap) {
				const uint64_t sz = std::min<uint64_t>(cap, total_tasks - off);
				T* ws_k = ws;
				T* ws_p = IS_RBF ? (ws_k + sz * p.k_task_stride) : nullptr;
				T* ws_ic = p.ic_task_stride ? (ws_k + sz * (p.k_task_stride + p.p_task_stride)) : nullptr;
				pf.task_offset = off; pf.task_count = sz;
				pb.task_offset = off; pb.task_count = sz;
				const dim3 grid = make_cuda_batch_grid_chunk(1, sz, 0).grid;
				paths_fwd_kernel<T, R, NW, IS_RBF, true><<<grid, W, smem_f, stream>>>(path1, path2, nullptr, ws_k, ws_p, ws_ic, pf);
				paths_bwd_wave_ws_kernel<T, R, NW, IS_RBF><<<grid, W, smem_b, stream>>>(path1, path2, derivs, ws_k, ws_p, ws_ic, grad1, grad2, pb);
			}
		});
}

template<typename T, int R, bool IS_RBF>
void dispatch_paths_nw_(
	bool is_bwd, int nw, const T* path1, const T* path2, const T* derivs,
	T* out, T* grad1, T* grad2, uint64_t total_tasks, const PathsFusedArgs<T>& p, size_t req_bwd_bytes
) {
	switch (nw) {
	case 1: launch_paths_fused_<T, R, 1, IS_RBF>(is_bwd, path1, path2, derivs, out, grad1, grad2, total_tasks, p, req_bwd_bytes); break;
	case 2: launch_paths_fused_<T, R, 2, IS_RBF>(is_bwd, path1, path2, derivs, out, grad1, grad2, total_tasks, p, req_bwd_bytes); break;
	case 4: launch_paths_fused_<T, R, 4, IS_RBF>(is_bwd, path1, path2, derivs, out, grad1, grad2, total_tasks, p, req_bwd_bytes); break;
	default: launch_paths_fused_<T, R, 8, IS_RBF>(is_bwd, path1, path2, derivs, out, grad1, grad2, total_tasks, p, req_bwd_bytes); break;
	}
}

template<typename T, bool IS_RBF>
void dispatch_paths_r_nw_(
	bool is_bwd, uint64_t do1, int nw, const T* path1, const T* path2, const T* derivs,
	T* out, T* grad1, T* grad2, uint64_t total_tasks, const PathsFusedArgs<T>& p, size_t req_bwd_bytes
) {
	if (do1 == 0) dispatch_paths_nw_<T, 1, IS_RBF>(is_bwd, nw, path1, path2, derivs, out, grad1, grad2, total_tasks, p, req_bwd_bytes);
	else if (do1 == 1) dispatch_paths_nw_<T, 2, IS_RBF>(is_bwd, nw, path1, path2, derivs, out, grad1, grad2, total_tasks, p, req_bwd_bytes);
	else dispatch_paths_nw_<T, 4, IS_RBF>(is_bwd, nw, path1, path2, derivs, out, grad1, grad2, total_tasks, p, req_bwd_bytes);
}

template<typename T>
void normalize_paths_axes_(
	const T*& path1, const T*& path2, T*& grad1, T*& grad2,
	uint64_t& batch1, uint64_t& batch2, uint64_t& length1, uint64_t& length2,
	uint64_t& do1, uint64_t& do2, bool is_gram, bool& symmetric, bool& transposed_out
) {
	if (symmetric && (!is_gram || batch1 != batch2 || length1 != length2 || do1 != do2))
		symmetric = false;
	transposed_out = false;
	if (!symmetric && length2 > length1) {
		std::swap(path1, path2); std::swap(grad1, grad2);
		std::swap(length1, length2); std::swap(do1, do2);
		if (is_gram) { std::swap(batch1, batch2); transposed_out = true; }
	}
}

template<typename T>
void sig_kernel_cuda_(
	const T* const gram, T* const out, const uint64_t batch_size, const uint64_t dimension,
	const uint64_t length1, const uint64_t length2, const uint64_t do1, const uint64_t do2, const bool return_grid
) {
	if (dimension == 0) throw std::invalid_argument("signature kernel received path of dimension 0");
	validate_sig_kernel_dims_(length1, length2, do1, do2);
	if (batch_size == 0) return;

	const uint64_t dl1 = ((length1 - 1) << do1) + 1, dl2 = ((length2 - 1) << do2) + 1;
	if (!gram || length1 == 1 || length2 == 1) {
		const uint64_t fill_n = batch_size * (return_grid ? (dl1 * dl2) : 1);
		fill_kernel<<<make_cuda_1d_grid(fill_n, 256), 256U, 0, cusig_active_stream()>>>(out, static_cast<T>(1), fill_n);
		check_cuda_kernel_launch();
		return;
	}

	run_gram_pde_batched_<T>(false, gram, nullptr, nullptr, out, batch_size,
		length1, length2, do1, do2, return_grid, "sig_kernel_cuda");
}

template<typename T>
void sig_kernel_backprop_cuda_(
	const T* gram, T* const out, const T* derivs, const T* k_grid,
	const uint64_t batch_size, const uint64_t dimension,
	const uint64_t length1, const uint64_t length2, const uint64_t do1, const uint64_t do2, const bool return_grid
) {
	if (dimension == 0) throw std::invalid_argument("signature kernel received path of dimension 0");
	validate_sig_kernel_dims_(length1, length2, do1, do2);
	if (batch_size == 0 || length1 == 1 || length2 == 1) return;

	run_gram_pde_batched_<T>(true, gram, derivs, k_grid, out, batch_size,
		length1, length2, do1, do2, return_grid, "sig_kernel_backprop_cuda");
}

template<typename T>
void sig_kernel_paths_cuda_(
	const T* path1, const T* path2, T* out,
	uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric,
	uint64_t dimension, uint64_t length1, uint64_t length2,
	uint64_t do1, uint64_t do2, int kernel_type, T kernel_param
) {
	validate_path_kernel_args_(dimension, length1, length2, do1, do2, kernel_type, kernel_param);
	if (batch1 == 0 || batch2 == 0) return;
	const cudaStream_t stream = cusig_active_stream();
	if (length1 == 1 || length2 == 1) {
		const uint64_t fill_n = is_gram ? (batch1 * batch2) : batch1;
		fill_kernel<<<make_cuda_1d_grid(fill_n, 256), 256U, 0, stream>>>(out, static_cast<T>(1), fill_n);
		check_cuda_kernel_launch();
		return;
	}

	T* dummy1 = nullptr, *dummy2 = nullptr;
	bool transposed_out = false;
	normalize_paths_axes_(path1, path2, dummy1, dummy2, batch1, batch2,
		length1, length2, do1, do2, is_gram, symmetric, transposed_out);

	const uint64_t total_tasks = is_gram ? (symmetric ? (batch1 * (batch1 + 1) / 2) : (batch1 * batch2)) : batch1;
	const uint64_t n1 = length1 - 1, n2 = length2 - 1;
	const uint64_t dl1 = (n1 << do1) + 1;
	const T df = static_cast<T>(1.0) / static_cast<T>(1ULL << (do1 + do2));
	const bool fits_int32 = (length1 <= INT32_MAX && length2 <= INT32_MAX && dimension <= INT32_MAX && dl1 <= INT32_MAX);

	if (do1 == do2 && do1 <= 2 && fits_int32) {
		const int nw = select_sk_nw_(n2);
		PathsFusedArgs<T> p{
			0, 0, batch1, batch2, 0, 0, 0,
			static_cast<int>(length1), static_cast<int>(length2), static_cast<int>(dimension),
			kernel_param, df, is_gram, symmetric, transposed_out, false, false, false
		};
		if (kernel_type == 0) dispatch_paths_r_nw_<T, false>(false, do1, nw, path1, path2, nullptr, out, nullptr, nullptr, total_tasks, p, 0);
		else dispatch_paths_r_nw_<T, true>(false, do1, nw, path1, path2, nullptr, out, nullptr, nullptr, total_tasks, p, 0);
		return;
	}

	const size_t gram_elems = checked_cuda_size_mul(static_cast<size_t>(n1), static_cast<size_t>(n2), "sig_kernel_paths_cuda");
	const size_t ic_elems = gram_global_ic_elems_<T>(false, length1, length2, do1, do2, false);
	const size_t row_elems = checked_cuda_size_add(checked_cuda_size_add(gram_elems, 1, "sig_kernel_paths_cuda"), ic_elems, "sig_kernel_paths_cuda");
	const uint64_t cap_hint = choose_ws_cap_hint_(total_tasks, row_elems * sizeof(T));
	with_sk_workspace_<T>(total_tasks, row_elems, cap_hint, "sig_kernel_paths_cuda",
		[&](T* ws, uint64_t cap) {
			for (uint64_t off = 0; off < total_tasks; off += cap) {
				const uint64_t sz = std::min<uint64_t>(cap, total_tasks - off);
				T* d_gram = ws, *d_tmp_out = d_gram + sz * gram_elems, *d_ic = ic_elems ? (d_tmp_out + sz) : nullptr;
				const dim3 grid = make_cuda_batch_grid_chunk(1, sz, 0).grid;
				compute_gram_batch_kernel<T><<<grid, 256U, 0, stream>>>(
					path1, path2, d_gram, off, sz, batch1, batch2, is_gram, symmetric,
					length1, length2, static_cast<int>(dimension), kernel_type, kernel_param);
				sig_kernel_gram_launch_<T>(false, d_gram, nullptr, nullptr, d_tmp_out, d_ic, 0, sz,
					length1, length2, do1, do2, false);
				scatter_or_gather_paths_scalar_kernel<T><<<make_cuda_1d_grid(sz, 256), 256U, 0, stream>>>(
					d_tmp_out, out, off, sz, batch1, batch2, is_gram, symmetric, transposed_out, false);
			}
		});
}

template<typename T>
void sig_kernel_paths_backprop_cuda_(
	const T* path1, const T* path2, const T* derivs, T* grad1, T* grad2,
	uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric,
	uint64_t dimension, uint64_t length1, uint64_t length2,
	uint64_t do1, uint64_t do2, int kernel_type, T kernel_param
) {
	validate_path_kernel_args_(dimension, length1, length2, do1, do2, kernel_type, kernel_param);
	if (batch1 == 0 || batch2 == 0 || (!grad1 && !grad2)) return;

	const cudaStream_t stream = cusig_active_stream();
	if (grad1) CUDA_CHECK(cudaMemsetAsync(grad1, 0, batch1 * length1 * dimension * sizeof(T), stream));
	if (grad2) CUDA_CHECK(cudaMemsetAsync(grad2, 0, batch2 * length2 * dimension * sizeof(T), stream));
	if (length1 == 1 || length2 == 1) { check_cuda_kernel_launch(); return; }

	bool transposed_out = false;
	normalize_paths_axes_(path1, path2, grad1, grad2, batch1, batch2,
		length1, length2, do1, do2, is_gram, symmetric, transposed_out);

	const uint64_t total_tasks = is_gram ? (symmetric ? (batch1 * (batch1 + 1) / 2) : (batch1 * batch2)) : batch1;
	const uint64_t n1 = length1 - 1, n2 = length2 - 1;
	const uint64_t dl1 = (n1 << do1) + 1, dl2 = (n2 << do2) + 1;
	const T df = static_cast<T>(1.0) / static_cast<T>(1ULL << (do1 + do2));
	const bool calc_x = (grad1 != nullptr) || (symmetric && grad2 != nullptr);
	const bool calc_y = (grad2 != nullptr) || (symmetric && grad1 != nullptr);
	const bool fits_int32 = (length1 <= INT32_MAX && length2 <= INT32_MAX && dimension <= INT32_MAX && dl1 <= INT32_MAX);

	if (do1 == do2 && do1 <= 2 && fits_int32) {
		const int r = 1 << static_cast<int>(do1);
		const bool is_rbf = (kernel_type == 1);
		const uint64_t x_rows = is_rbf ? length1 : n1;
		const uint64_t d_str = static_cast<uint64_t>(padded_dim_(static_cast<int>(dimension)));
		int nw = select_sk_nw_(n2);
		auto req_bwd_smem = [&](int cand_nw) -> size_t {
			const uint64_t w = static_cast<uint64_t>(cand_nw) * 32;
			size_t elems = (cand_nw > 1) ? static_cast<size_t>(cand_nw * (r + 2 + (is_rbf ? 1 : 0))) : 0;
			if (calc_x) elems += static_cast<size_t>(x_rows * d_str);
			if (calc_y) elems += static_cast<size_t>(dimension * w + (is_rbf ? dimension : 0));
			if (n2 > w) elems += static_cast<size_t>(dl1 + (2 + (is_rbf ? 1 : 0)) * n1);
			return elems * sizeof(T);
		};
		while (nw > 1 && req_bwd_smem(nw) > k_max_smem_bytes) nw /= 2;
		const size_t req_bytes = req_bwd_smem(nw);

		if (req_bytes <= k_max_smem_bytes) {
			PathsFusedArgs<T> p{
				0, 0, batch1, batch2, 0, 0, 0,
				static_cast<int>(length1), static_cast<int>(length2), static_cast<int>(dimension),
				kernel_param, df, is_gram, symmetric, transposed_out, false, false, false
			};
			if (kernel_type == 0) dispatch_paths_r_nw_<T, false>(true, do1, nw, path1, path2, derivs, nullptr, grad1, grad2, total_tasks, p, req_bytes);
			else dispatch_paths_r_nw_<T, true>(true, do1, nw, path1, path2, derivs, nullptr, grad1, grad2, total_tasks, p, req_bytes);
			return;
		}
	}

	const size_t gram_elems = checked_cuda_size_mul(static_cast<size_t>(n1), static_cast<size_t>(n2), "sig_kernel_paths_backprop_cuda");
	const size_t grid_elems = checked_cuda_size_mul(static_cast<size_t>(dl1), static_cast<size_t>(dl2), "sig_kernel_paths_backprop_cuda");
	const size_t ic_bwd_elems = gram_global_ic_elems_<T>(true, length1, length2, do1, do2, false);
	const size_t row_elems = checked_cuda_size_add(
		checked_cuda_size_add(checked_cuda_size_mul(2, gram_elems, "sig_kernel_paths_backprop_cuda"), grid_elems, "sig_kernel_paths_backprop_cuda"),
		checked_cuda_size_add(1, ic_bwd_elems, "sig_kernel_paths_backprop_cuda"), "sig_kernel_paths_backprop_cuda");
	const uint64_t cap_hint = choose_ws_cap_hint_(total_tasks, row_elems * sizeof(T));
	with_sk_workspace_<T>(total_tasks, row_elems, cap_hint, "sig_kernel_paths_backprop_cuda",
		[&](T* ws, uint64_t cap) {
			for (uint64_t off = 0; off < total_tasks; off += cap) {
				const uint64_t sz = std::min<uint64_t>(cap, total_tasks - off);
				T* d_gram = ws, *d_dg = d_gram + sz * gram_elems, *d_kgrid = d_dg + sz * gram_elems;
				T* d_tmp_derivs = d_kgrid + sz * grid_elems;
				T* d_ic = ic_bwd_elems ? (d_tmp_derivs + sz) : nullptr;
				const dim3 grid = make_cuda_batch_grid_chunk(1, sz, 0).grid;
				compute_gram_batch_kernel<T><<<grid, 256U, 0, stream>>>(
					path1, path2, d_gram, off, sz, batch1, batch2, is_gram, symmetric,
					length1, length2, static_cast<int>(dimension), kernel_type, kernel_param);
				sig_kernel_gram_launch_<T>(false, d_gram, nullptr, nullptr, d_kgrid, nullptr, 0, sz,
					length1, length2, do1, do2, true);
				scatter_or_gather_paths_scalar_kernel<T><<<make_cuda_1d_grid(sz, 256), 256U, 0, stream>>>(
					derivs, d_tmp_derivs, off, sz, batch1, batch2, is_gram, symmetric, transposed_out, true);
				sig_kernel_gram_launch_<T>(true, d_gram, d_tmp_derivs, d_kgrid, d_dg, d_ic, 0, sz,
					length1, length2, do1, do2, false);
				scatter_gram_grad_to_paths_kernel<T><<<grid, 256U, 0, stream>>>(
					path1, path2, derivs, d_dg, grad1, grad2, off, sz, batch1, batch2,
					is_gram, symmetric, length1, length2, static_cast<int>(dimension), kernel_type, kernel_param);
			}
		});
}

}  // namespace

void release_sig_kernel_state() {
	sig_kernel_workspaces_().release();
}

extern "C" {

	CUSIG_API int sig_kernel_cuda_f(const float* const gram, float* const out, const uint64_t batch_size, const uint64_t dimension, const uint64_t length1, const uint64_t length2, const uint64_t dyadic_order_1, const uint64_t dyadic_order_2, const bool return_grid) noexcept {
		CUDA_SAFE_CALL(sig_kernel_cuda_<float>(gram, out, batch_size, dimension, length1, length2, dyadic_order_1, dyadic_order_2, return_grid));
	}

	CUSIG_API int sig_kernel_cuda_d(const double* const gram, double* const out, const uint64_t batch_size, const uint64_t dimension, const uint64_t length1, const uint64_t length2, const uint64_t dyadic_order_1, const uint64_t dyadic_order_2, const bool return_grid) noexcept {
		CUDA_SAFE_CALL(sig_kernel_cuda_<double>(gram, out, batch_size, dimension, length1, length2, dyadic_order_1, dyadic_order_2, return_grid));
	}

	CUSIG_API int sig_kernel_paths_cuda_f(const float* const path1, const float* const path2, float* const out, const uint64_t batch1, const uint64_t batch2, const bool is_gram, const bool symmetric, const uint64_t dimension, const uint64_t length1, const uint64_t length2, const uint64_t dyadic_order_1, const uint64_t dyadic_order_2, const int kernel_type, const float kernel_param) noexcept {
		CUDA_SAFE_CALL(sig_kernel_paths_cuda_<float>(path1, path2, out, batch1, batch2, is_gram, symmetric, dimension, length1, length2, dyadic_order_1, dyadic_order_2, kernel_type, kernel_param));
	}

	CUSIG_API int sig_kernel_paths_cuda_d(const double* const path1, const double* const path2, double* const out, const uint64_t batch1, const uint64_t batch2, const bool is_gram, const bool symmetric, const uint64_t dimension, const uint64_t length1, const uint64_t length2, const uint64_t dyadic_order_1, const uint64_t dyadic_order_2, const int kernel_type, const double kernel_param) noexcept {
		CUDA_SAFE_CALL(sig_kernel_paths_cuda_<double>(path1, path2, out, batch1, batch2, is_gram, symmetric, dimension, length1, length2, dyadic_order_1, dyadic_order_2, kernel_type, kernel_param));
	}

	CUSIG_API int sig_kernel_backprop_cuda_f(const float* const gram, float* const out, const float* const derivs, const float* const k_grid, const uint64_t batch_size, const uint64_t dimension, const uint64_t length1, const uint64_t length2, const uint64_t dyadic_order_1, const uint64_t dyadic_order_2, const bool return_grid) noexcept {
		CUDA_SAFE_CALL(sig_kernel_backprop_cuda_<float>(gram, out, derivs, k_grid, batch_size, dimension, length1, length2, dyadic_order_1, dyadic_order_2, return_grid));
	}

	CUSIG_API int sig_kernel_backprop_cuda_d(const double* const gram, double* const out, const double* const derivs, const double* const k_grid, const uint64_t batch_size, const uint64_t dimension, const uint64_t length1, const uint64_t length2, const uint64_t dyadic_order_1, const uint64_t dyadic_order_2, const bool return_grid) noexcept {
		CUDA_SAFE_CALL(sig_kernel_backprop_cuda_<double>(gram, out, derivs, k_grid, batch_size, dimension, length1, length2, dyadic_order_1, dyadic_order_2, return_grid));
	}

	CUSIG_API int sig_kernel_paths_backprop_cuda_f(const float* const path1, const float* const path2, const float* const derivs, float* const grad1, float* const grad2, const uint64_t batch1, const uint64_t batch2, const bool is_gram, const bool symmetric, const uint64_t dimension, const uint64_t length1, const uint64_t length2, const uint64_t dyadic_order_1, const uint64_t dyadic_order_2, const int kernel_type, const float kernel_param) noexcept {
		CUDA_SAFE_CALL(sig_kernel_paths_backprop_cuda_<float>(path1, path2, derivs, grad1, grad2, batch1, batch2, is_gram, symmetric, dimension, length1, length2, dyadic_order_1, dyadic_order_2, kernel_type, kernel_param));
	}

	CUSIG_API int sig_kernel_paths_backprop_cuda_d(const double* const path1, const double* const path2, const double* const derivs, double* const grad1, double* const grad2, const uint64_t batch1, const uint64_t batch2, const bool is_gram, const bool symmetric, const uint64_t dimension, const uint64_t length1, const uint64_t length2, const uint64_t dyadic_order_1, const uint64_t dyadic_order_2, const int kernel_type, const double kernel_param) noexcept {
		CUDA_SAFE_CALL(sig_kernel_paths_backprop_cuda_<double>(path1, path2, derivs, grad1, grad2, batch1, batch2, is_gram, symmetric, dimension, length1, length2, dyadic_order_1, dyadic_order_2, kernel_type, kernel_param));
	}

}
