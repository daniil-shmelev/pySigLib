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
#include "common/cu_macros.h"
#include "common/cu_atomic.h"
#include "common/cu_utils.h"
#include "common/cu_path_transforms.h"
#include "common/cu_scalar_staging.cuh"
#include "branched/cu_branched_signature_common.cuh"
#include "cache_lifecycle/cu_branched_sig_cache.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>

// =========================================================================
// Backprop kernel
// =========================================================================

// Shared memory layout:
// | s_bsig[total_len] | s_derivs[total_len] | temp_Y[total_len] | local_derivs[total_len] |
// | inc[dim] | inc_derivs[dim] | increment reduction | coprod tables (same as forward) |

template<typename T>
__device__ void branched_infinitesimal_convolution_deriv_block_(
	const T* X,
	const T* Y,
	const T* d_out,
	T* d_X,
	T* d_Y,
	uint32_t total_len,
	const uint32_t* s_coprod_data,
	const uint32_t* s_coprod_off,
	uint32_t tid
) {
	const uint32_t num_trees = total_len - 1;
	if (tid == 0) {
		myAtomicAdd(&d_X[0], d_out[0] * Y[0]);
		myAtomicAdd(&d_Y[0], d_out[0] * X[0]);
	}
	for (uint32_t tree = tid; tree < num_trees; tree += blockDim.x) {
		const uint32_t fi = tree + 1;
		const T d = d_out[fi];
		if (d != T(0)) {
			myAtomicAdd(&d_X[fi], d * Y[0]);
			myAtomicAdd(&d_Y[0], d * X[fi]);
			myAtomicAdd(&d_X[0], d * Y[fi]);
			myAtomicAdd(&d_Y[fi], d * X[0]);

			uint32_t pos = s_coprod_off[tree];
			const uint32_t pend = s_coprod_off[tree + 1];
			while (pos < pend) {
				const uint32_t nf = s_coprod_data[pos++];
				const uint32_t trunk_flat = s_coprod_data[pos++];
				if (nf == 1) {
					const uint32_t forest = s_coprod_data[pos];
					myAtomicAdd(&d_X[trunk_flat], d * Y[forest]);
					myAtomicAdd(&d_Y[forest], d * X[trunk_flat]);
				}
				pos += nf;
			}
		}
	}
	__syncthreads();
}

template<typename T>
__device__ void linear_bsig_deriv_to_inc_block_(
	const T* local_derivs,
	const T* inc,
	T* inc_derivs,
	T* reduction,
	bool use_reduction,
	int dim,
	uint32_t total_len,
	const uint8_t* labels_data,
	const uint32_t* labels_offsets,
	const T* inv_factorial,
	uint32_t tid
) {
	const uint32_t num_trees = total_len - 1;
	if (!use_reduction) {
		for (uint32_t d = tid; d < static_cast<uint32_t>(dim); d += blockDim.x)
			inc_derivs[d] = T(0);
		__syncthreads();

		for (uint32_t tree = tid; tree < num_trees; tree += blockDim.x) {
			const T dF_dYi = local_derivs[tree + 1];
			if (dF_dYi != T(0)) {
				const uint32_t lstart = labels_offsets[tree];
				const uint32_t lend = labels_offsets[tree + 1];
				const T base = inv_factorial[tree] * dF_dYi;
				T prefix = T(1);
				for (uint32_t j = lstart; j < lend; ++j) {
					T suffix = T(1);
					for (uint32_t k = j + 1; k < lend; ++k)
						suffix *= inc[labels_data[k]];
					myAtomicAdd(&inc_derivs[labels_data[j]], base * prefix * suffix);
					prefix *= inc[labels_data[j]];
				}
			}
		}
		__syncthreads();
		return;
	}

	const uint32_t num_warps = blockDim.x >> 5;
	const uint32_t warp = tid >> 5;
	const uint32_t lane = tid & 31u;
	for (uint32_t d = 0; d < static_cast<uint32_t>(dim); ++d) {
		T value = T(0);
		for (uint32_t tree = tid; tree < num_trees; tree += blockDim.x) {
			const T dF_dYi = local_derivs[tree + 1];
			if (dF_dYi != T(0)) {
				const uint32_t lstart = labels_offsets[tree];
				const uint32_t lend = labels_offsets[tree + 1];
				const T base = inv_factorial[tree] * dF_dYi;
				T prefix = T(1);
				for (uint32_t j = lstart; j < lend; ++j) {
					T suffix = T(1);
					for (uint32_t k = j + 1; k < lend; ++k)
						suffix *= inc[labels_data[k]];
					if (labels_data[j] == d)
						value += base * prefix * suffix;
					prefix *= inc[labels_data[j]];
				}
			}
		}
		value += __shfl_down_sync(0xffffffff, value, 16);
		value += __shfl_down_sync(0xffffffff, value, 8);
		value += __shfl_down_sync(0xffffffff, value, 4);
		value += __shfl_down_sync(0xffffffff, value, 2);
		value += __shfl_down_sync(0xffffffff, value, 1);
		if (lane == 0)
			reduction[d * num_warps + warp] = value;
	}
	__syncthreads();
	for (uint32_t d = tid; d < static_cast<uint32_t>(dim); d += blockDim.x) {
		T value = T(0);
		for (uint32_t warp_idx = 0; warp_idx < num_warps; ++warp_idx)
			value += reduction[d * num_warps + warp_idx];
		inc_derivs[d] = value;
	}
	__syncthreads();
}

template<typename T>
__device__ void local_log_bsig_deriv_to_inc_rolling_block_(
	const T* local_derivs,
	const T* inc,
	T* inc_derivs,
	T* inc_reduction,
	bool use_inc_reduction,
	T* local_log,
	T* powers,
	T* power_derivs,
	T* d_correction,
	int dim,
	int data_dim,
	const T* correction,
	uint64_t correction_len,
	uint32_t total_len,
	const uint8_t* labels_data,
	const uint32_t* labels_offsets,
	const T* inv_factorial,
	const uint32_t* s_coprod_data,
	const uint32_t* s_coprod_off,
	const uint32_t* s_order_idx,
	const uint32_t* chain_index_offsets,
	const uint32_t* chain_indices,
	int max_nodes,
	uint32_t tid
) {
	if (max_nodes <= 2) {
		linear_bsig_deriv_to_inc_block_(local_derivs, inc, inc_derivs,
			inc_reduction, use_inc_reduction, dim,
			total_len, labels_data, labels_offsets, inv_factorial, tid);
		return;
	}

	for (uint32_t i = tid; i < total_len; i += blockDim.x) {
		local_log[i] = T(0);
		d_correction[i] = T(0);
	}
	__syncthreads();

	for (uint32_t d = tid; d < static_cast<uint32_t>(dim); d += blockDim.x)
		local_log[s_order_idx[1] + d + 1] = inc[d];
	__syncthreads();
	add_correction_block_(local_log, dim, data_dim, correction, correction_len,
		chain_index_offsets, chain_indices, max_nodes, tid);

	T* power_current = powers;
	T* power_next = powers + total_len;
	T* adjoint_current = power_derivs;
	T* adjoint_next = power_derivs + total_len;
	T inv_k_factorial = T(1);
	for (int k = 2; k <= max_nodes; ++k)
		inv_k_factorial /= static_cast<T>(k);
	for (uint32_t i = tid; i < total_len; i += blockDim.x)
		adjoint_current[i] = i == 0
			? T(0) : inv_k_factorial * local_derivs[i];
	__syncthreads();

	for (int k = max_nodes; k > 1; --k) {
		for (uint32_t i = tid; i < total_len; i += blockDim.x)
			power_current[i] = local_log[i];
		__syncthreads();
		T* current = power_current;
		T* next = power_next;
		for (int power_level = 2; power_level < k; ++power_level) {
			branched_infinitesimal_convolution_block_(
				current, local_log, next, total_len,
				s_coprod_data, s_coprod_off, tid);
			T* swap = current;
			current = next;
			next = swap;
		}

		for (uint32_t i = tid; i < total_len; i += blockDim.x)
			adjoint_next[i] = T(0);
		__syncthreads();
		branched_infinitesimal_convolution_deriv_block_(
			current, local_log, adjoint_current, adjoint_next,
			d_correction, total_len, s_coprod_data, s_coprod_off, tid);
		inv_k_factorial *= static_cast<T>(k);
		for (uint32_t i = tid + 1; i < total_len; i += blockDim.x)
			adjoint_next[i] += inv_k_factorial * local_derivs[i];
		__syncthreads();
		T* adjoint_swap = adjoint_current;
		adjoint_current = adjoint_next;
		adjoint_next = adjoint_swap;
	}

	for (uint32_t i = tid; i < total_len; i += blockDim.x)
		d_correction[i] += adjoint_current[i];
	__syncthreads();

	for (uint32_t d = tid; d < static_cast<uint32_t>(dim); d += blockDim.x)
		inc_derivs[d] = d_correction[s_order_idx[1] + d + 1];
	__syncthreads();
}

template<typename T>
__device__ void local_log_bsig_deriv_to_inc_saved_block_(
	const T* local_derivs,
	const T* inc,
	T* inc_derivs,
	T* inc_reduction,
	bool use_inc_reduction,
	T* local_log,
	T* powers,
	T* power_derivs,
	T* d_correction,
	int dim,
	int data_dim,
	const T* correction,
	uint64_t correction_len,
	uint32_t total_len,
	const uint8_t* labels_data,
	const uint32_t* labels_offsets,
	const T* inv_factorial,
	const uint32_t* s_coprod_data,
	const uint32_t* s_coprod_off,
	const uint32_t* s_order_idx,
	const uint32_t* chain_index_offsets,
	const uint32_t* chain_indices,
	int max_nodes,
	uint32_t tid
) {
	if (max_nodes <= 2) {
		linear_bsig_deriv_to_inc_block_(local_derivs, inc, inc_derivs,
			inc_reduction, use_inc_reduction, dim,
			total_len, labels_data, labels_offsets, inv_factorial, tid);
		return;
	}

	for (uint32_t i = tid; i < total_len; i += blockDim.x) {
		local_log[i] = T(0);
		d_correction[i] = T(0);
	}
	for (uint32_t i = tid;
		i < static_cast<uint32_t>(max_nodes) * total_len;
		i += blockDim.x)
		power_derivs[i] = T(0);
	__syncthreads();

	for (uint32_t d = tid; d < static_cast<uint32_t>(dim); d += blockDim.x)
		local_log[s_order_idx[1] + d + 1] = inc[d];
	__syncthreads();
	add_correction_block_(local_log, dim, data_dim, correction, correction_len,
		chain_index_offsets, chain_indices, max_nodes, tid);

	for (uint32_t i = tid; i < total_len; i += blockDim.x)
		powers[i] = local_log[i];
	__syncthreads();
	for (int k = 2; k <= max_nodes; ++k) {
		branched_infinitesimal_convolution_block_(
			powers + static_cast<uint32_t>(k - 2) * total_len,
			local_log,
			powers + static_cast<uint32_t>(k - 1) * total_len,
			total_len, s_coprod_data, s_coprod_off, tid);
	}

	T inv_k_factorial = T(1);
	for (int k = 1; k <= max_nodes; ++k) {
		inv_k_factorial /= static_cast<T>(k);
		T* d_power = power_derivs
			+ static_cast<uint32_t>(k - 1) * total_len;
		for (uint32_t i = tid + 1; i < total_len; i += blockDim.x)
			d_power[i] += inv_k_factorial * local_derivs[i];
		__syncthreads();
	}

	for (int k = max_nodes; k > 1; --k) {
		branched_infinitesimal_convolution_deriv_block_(
			powers + static_cast<uint32_t>(k - 2) * total_len,
			local_log,
			power_derivs + static_cast<uint32_t>(k - 1) * total_len,
			power_derivs + static_cast<uint32_t>(k - 2) * total_len,
			d_correction, total_len, s_coprod_data, s_coprod_off, tid);
	}

	for (uint32_t i = tid; i < total_len; i += blockDim.x)
		d_correction[i] += power_derivs[i];
	__syncthreads();

	for (uint32_t d = tid; d < static_cast<uint32_t>(dim); d += blockDim.x)
		inc_derivs[d] = d_correction[s_order_idx[1] + d + 1];
	__syncthreads();
}

template<typename T, bool use_shared_storage>
__global__ __launch_bounds__(use_shared_storage ? 1024 : 256)
void branched_sig_backprop_ker(
	const T* __restrict__ path,
	T* __restrict__ path_derivs,
	const T* __restrict__ bsig_in,
	const T* __restrict__ bsig_derivs_in,
	int dim,
	int data_dim,
	int steps,
	uint32_t total_len,
	uint64_t path_stride,
	const uint8_t* __restrict__ labels_data,
	const uint32_t* __restrict__ labels_offsets,
	const T* __restrict__ inv_factorial,
	const uint32_t* __restrict__ g_coprod_data,
	const uint32_t* __restrict__ g_coprod_offsets,
	const uint32_t* __restrict__ g_order_index,
	const uint32_t* __restrict__ chain_index_offsets,
	const uint32_t* __restrict__ chain_indices,
	int max_nodes,
	uint32_t coprod_data_len,
	uint32_t deriv_target_count,
	bool use_inc_reduction,
	bool use_product_reduction,
	const T* __restrict__ correction,
	uint64_t correction_len,
	uint64_t correction_batch_stride,
	uint64_t correction_segment_stride,
	T* __restrict__ workspace,
	uint64_t workspace_stride,
	uint64_t batch_offset,
	uint64_t batch_chunk_size
) {
	const uint64_t local_batch_idx = cuda_batch_index();
	if (local_batch_idx >= batch_chunk_size) return;
	const uint64_t batch_idx = batch_offset + local_batch_idx;
	const uint32_t tid = threadIdx.x;
	const uint32_t num_trees = total_len - 1;

	extern __shared__ char smem[];
	T* s_bsig = use_shared_storage
		? reinterpret_cast<T*>(smem)
		: workspace + local_batch_idx * workspace_stride;
	T* s_derivs = s_bsig + total_len;
	T* temp_Y = s_derivs + total_len;
	T* local_derivs = temp_Y + total_len;
	T* inc = local_derivs + total_len;
	T* inc_derivs = inc + dim;
	const uint32_t num_warps = blockDim.x >> 5;
	T* inc_reduction = inc_derivs + dim;
	const bool has_correction = correction_len != 0;
	T* product_x_reduction = inc_reduction
		+ (use_inc_reduction ? static_cast<uint32_t>(dim) * num_warps : 0);
	T* product_y_reduction = product_x_reduction + num_warps * deriv_target_count;
	T* local_log = use_product_reduction
		? product_y_reduction + num_warps * deriv_target_count
		: product_x_reduction;
	T* powers = has_correction ? local_log + total_len : local_log;
	const uint32_t power_count = use_shared_storage
		? static_cast<uint32_t>(max_nodes) : 2u;
	T* power_derivs = has_correction ? powers + power_count * total_len : powers;
	T* d_correction = has_correction
		? power_derivs + power_count * total_len : power_derivs;
	T* local_log_end = has_correction ? d_correction + total_len : local_log;
	uint32_t* shared_coprod_data = reinterpret_cast<uint32_t*>(local_log_end);
	uint32_t* shared_coprod_off = shared_coprod_data + coprod_data_len;
	uint32_t* shared_order_idx = shared_coprod_off + num_trees + 1;
	const uint32_t* s_coprod_data = g_coprod_data;
	const uint32_t* s_coprod_off = g_coprod_offsets;
	const uint32_t* s_order_idx = g_order_index;

	// --- One-time loads ---
	const uint64_t batch_off = static_cast<uint64_t>(batch_idx) * total_len;
	for (uint32_t i = tid; i < total_len; i += blockDim.x) {
		s_bsig[i] = bsig_in[batch_off + i];
		s_derivs[i] = bsig_derivs_in[batch_off + i];
	}
	if constexpr (use_shared_storage) {
		for (uint32_t i = tid; i < coprod_data_len; i += blockDim.x)
			shared_coprod_data[i] = g_coprod_data[i];
		for (uint32_t i = tid; i < num_trees + 1; i += blockDim.x)
			shared_coprod_off[i] = g_coprod_offsets[i];
		for (uint32_t i = tid; i < static_cast<uint32_t>(max_nodes + 2);
			i += blockDim.x)
			shared_order_idx[i] = g_order_index[i];
		s_coprod_data = shared_coprod_data;
		s_coprod_off = shared_coprod_off;
		s_order_idx = shared_order_idx;
	}

	// Initialize path_derivs to zero
	const T* bp = path + static_cast<uint64_t>(batch_idx) * path_stride;
	T* pd = path_derivs + static_cast<uint64_t>(batch_idx) * path_stride;
	const T* batch_correction = has_correction
		? correction + static_cast<uint64_t>(batch_idx) * correction_batch_stride
		: nullptr;
	for (uint32_t i = tid; i < static_cast<uint32_t>(path_stride); i += blockDim.x)
		pd[i] = T(0);
	__syncthreads();

	for (int seg = steps - 1; seg >= 0; --seg) {
		// --- 1. Load increment ---
		for (uint32_t d = tid; d < static_cast<uint32_t>(dim); d += blockDim.x)
			inc[d] = bp[(seg + 1) * dim + d] - bp[seg * dim + d];
		__syncthreads();

		const T* seg_correction = has_correction
			? batch_correction + static_cast<uint64_t>(seg) * correction_segment_stride
			: nullptr;
		local_branched_sig_block_(inc, temp_Y, local_log, powers,
			powers + total_len,
			dim, data_dim, seg_correction, correction_len, total_len,
			labels_data, labels_offsets, inv_factorial,
			s_coprod_data, s_coprod_off, s_order_idx,
			chain_index_offsets, chain_indices, max_nodes, tid);

		// --- 3. Butcher uncombine (order 1 to max_nodes) ---
		if (seg > 0) {
			for (int order = 1; order <= max_nodes; ++order) {
				const uint32_t ostart = s_order_idx[order];
				const uint32_t oend = s_order_idx[order + 1];
				for (uint32_t tree = ostart + tid; tree < oend;
					tree += blockDim.x) {
					uint32_t fi = tree + 1;
					T val = s_bsig[fi] - temp_Y[fi];
					uint32_t pos = s_coprod_off[tree];
					uint32_t pend = s_coprod_off[tree + 1];
					while (pos < pend) {
						uint32_t nf = s_coprod_data[pos++];
						T term = temp_Y[s_coprod_data[pos++]];
						#pragma unroll 4
						for (uint32_t j = 0; j < nf; ++j)
							term *= s_bsig[s_coprod_data[pos++]];
						val -= term;
					}
					s_bsig[fi] = val;
				}
				__syncthreads();
			}
		}

		// --- 4. Butcher product derivative ---
		if (seg > 0) {
			// Initialize local_derivs = s_derivs (dF/dY = dF/dX_combined)
			if (tid == 0) local_derivs[0] = T(0);
			for (uint32_t i = tid; i < num_trees; i += blockDim.x)
				local_derivs[i + 1] = s_derivs[i + 1];
			if (use_product_reduction) {
				const uint32_t reduction_len = 2 * num_warps * deriv_target_count;
				for (uint32_t i = tid; i < reduction_len; i += blockDim.x)
					product_x_reduction[i] = T(0);
			}
			__syncthreads();

			for (uint32_t tree = tid; tree < num_trees;
				tree += blockDim.x) {
				const T dF_tau = s_derivs[tree + 1];
				if (dF_tau == T(0))
					continue;
				uint32_t pos = s_coprod_off[tree];
				uint32_t pend = s_coprod_off[tree + 1];
				while (pos < pend) {
					uint32_t nf = s_coprod_data[pos++];
					uint32_t trunk_flat = s_coprod_data[pos++];
					uint32_t forest_start = pos;

					T forest_product = T(1);
					#pragma unroll 4
					for (uint32_t j = 0; j < nf; ++j)
						forest_product *= s_bsig[s_coprod_data[pos++]];

					T* d_Y = use_product_reduction
						? product_y_reduction + (threadIdx.x >> 5) * deriv_target_count
						: local_derivs;
					myAtomicAdd(&d_Y[trunk_flat], dF_tau * forest_product);

					if (nf > 0) {
						T base = dF_tau * temp_Y[trunk_flat];
						T* d_X = use_product_reduction
							? product_x_reduction + (threadIdx.x >> 5) * deriv_target_count
							: s_derivs;
						for (uint32_t k = 0; k < nf; ++k) {
							uint32_t fk = s_coprod_data[forest_start + k];
							T partial = base;
							for (uint32_t j = 0; j < nf; ++j) {
								if (j != k)
									partial *= s_bsig[s_coprod_data[forest_start + j]];
							}
							myAtomicAdd(&d_X[fk], partial);
						}
					}
				}
			}
			__syncthreads();
			if (use_product_reduction) {
				for (uint32_t target = tid; target < deriv_target_count; target += blockDim.x) {
					T d_X = T(0);
					T d_Y = T(0);
					for (uint32_t warp = 0; warp < num_warps; ++warp) {
						d_X += product_x_reduction[warp * deriv_target_count + target];
						d_Y += product_y_reduction[warp * deriv_target_count + target];
					}
					s_derivs[target] += d_X;
					local_derivs[target] += d_Y;
				}
				__syncthreads();
			}
		}
		else {
			// seg == 0: local_derivs = s_derivs
			for (uint32_t i = tid; i < total_len; i += blockDim.x)
				local_derivs[i] = s_derivs[i];
			__syncthreads();
		}

		if (!has_correction) {
			linear_bsig_deriv_to_inc_block_(local_derivs, inc, inc_derivs,
				inc_reduction, use_inc_reduction, dim,
				total_len, labels_data, labels_offsets, inv_factorial, tid);
		} else {
			if constexpr (use_shared_storage) {
				local_log_bsig_deriv_to_inc_saved_block_(
					local_derivs, inc, inc_derivs, inc_reduction,
					use_inc_reduction, local_log, powers, power_derivs,
					d_correction, dim, data_dim, seg_correction, correction_len,
					total_len, labels_data, labels_offsets, inv_factorial,
					s_coprod_data, s_coprod_off, s_order_idx,
					chain_index_offsets, chain_indices, max_nodes, tid);
			} else {
				local_log_bsig_deriv_to_inc_rolling_block_(
					local_derivs, inc, inc_derivs, inc_reduction,
					use_inc_reduction, local_log, powers, power_derivs,
					d_correction, dim, data_dim, seg_correction, correction_len,
					total_len, labels_data, labels_offsets, inv_factorial,
					s_coprod_data, s_coprod_off, s_order_idx,
					chain_index_offsets, chain_indices, max_nodes, tid);
			}
		}

		// --- 6. Accumulate into path derivs ---
		for (uint32_t d = tid; d < static_cast<uint32_t>(dim); d += blockDim.x) {
			pd[(seg + 1) * dim + d] += inc_derivs[d];
			pd[seg * dim + d] -= inc_derivs[d];
		}
		__syncthreads();
	}
}

// =========================================================================
// Backprop host launcher
// =========================================================================

template<typename T>
void branched_sig_backprop_cuda_core_(
	const T* path,
	T* out,
	const T* bsig_derivs,
	const T* bsig,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t length,
	uint64_t max_nodes,
	bool planar = false,
	uint64_t data_dimension = 0,
	const T* correction = nullptr,
	uint64_t correction_len = 0,
	uint64_t correction_batch_stride = 0,
	uint64_t correction_segment_stride = 0
) {
	if (data_dimension == 0) data_dimension = dimension;
	validate_correction_len_(data_dimension, max_nodes, correction_len);
	if (correction == nullptr && correction_len != 0)
		throw std::invalid_argument("correction pointer is null but correction_len is nonzero");
	const bool has_correction = correction_len != 0;
	const auto& gc = get_gpu_cache(dimension, max_nodes, planar);
	const cudaStream_t stream = cusig_active_stream();

	// Single-point paths have no increments => zero path gradients
	if (length <= 1) {
		CUDA_CHECK(cudaMemsetAsync(out, 0, batch_size * length * dimension * sizeof(T), stream));
		return;
	}

	const int steps = static_cast<int>(length - 1);
	const size_t path_stride = checked_cuda_size_mul(
		static_cast<size_t>(length), static_cast<size_t>(dimension),
		"CUDA branched sig backprop");

	unsigned int block = static_cast<unsigned int>((gc.num_trees + 31u) & ~31u);
	if (block < 32) block = 32;
	if (block > 1024) block = 1024;

	const bool use_inc_reduction = dimension <= 4;
	const size_t reduction_length = use_inc_reduction
		? checked_cuda_size_mul(
			static_cast<size_t>(dimension), block >> 5,
			"CUDA branched sig backprop")
		: 0;
	const bool use_product_reduction = !has_correction && max_nodes >= 4
		&& (planar || std::is_same_v<T, double>);
	const size_t product_reduction_length = use_product_reduction
		? checked_cuda_size_mul(
			2 * static_cast<size_t>(block >> 5),
			static_cast<size_t>(gc.deriv_target_count),
			"CUDA branched sig backprop")
		: 0;
	const size_t global_basis_arrays = has_correction ? 10 : 4;
	const size_t shared_basis_arrays = has_correction
		? checked_cuda_size_add(
			6, checked_cuda_size_mul(
				2, static_cast<size_t>(max_nodes),
				"CUDA branched sig backprop"),
			"CUDA branched sig backprop")
		: 4;
	const size_t global_t_arrays = checked_cuda_size_add(
		checked_cuda_size_mul(
			global_basis_arrays, static_cast<size_t>(gc.total_length),
			"CUDA branched sig backprop"),
		checked_cuda_size_mul(
			2, static_cast<size_t>(dimension),
			"CUDA branched sig backprop"),
		"CUDA branched sig backprop");
	const size_t shared_t_arrays = checked_cuda_size_add(
		checked_cuda_size_add(
			checked_cuda_size_mul(
				shared_basis_arrays, static_cast<size_t>(gc.total_length),
				"CUDA branched sig backprop"),
			checked_cuda_size_mul(
				2, static_cast<size_t>(dimension),
				"CUDA branched sig backprop"),
			"CUDA branched sig backprop"),
		checked_cuda_size_add(
			reduction_length, product_reduction_length,
			"CUDA branched sig backprop"),
		"CUDA branched sig backprop");
	const size_t table_entries = checked_cuda_size_add(
		static_cast<size_t>(gc.coprod_data_len),
		checked_cuda_size_add(
			static_cast<size_t>(gc.num_trees) + 1,
			static_cast<size_t>(gc.max_nodes) + 2,
			"CUDA branched sig backprop"),
		"CUDA branched sig backprop");
	const size_t smem = checked_cuda_size_add(
		checked_cuda_size_mul(
			shared_t_arrays, sizeof(T), "CUDA branched sig backprop"),
		checked_cuda_size_mul(
			table_entries, sizeof(uint32_t),
			"CUDA branched sig backprop"),
		"CUDA branched sig backprop");

	const T* d_inv_fact;
	if constexpr (std::is_same_v<T, float>)
		d_inv_fact = gc.d_inv_factorial_f32.get();
	else
		d_inv_fact = gc.d_inv_factorial_f64.get();

	const bool use_shared_storage = try_configure_dynamic_smem(
		branched_sig_backprop_ker<T, true>, smem);
	std::unique_ptr<CudaBatchWorkspace<T>> workspace;
	if (!use_shared_storage) {
		workspace = std::make_unique<CudaBatchWorkspace<T>>(
			batch_size, global_t_arrays,
			"CUDA branched sig backprop global workspace");
	}
	const uint64_t max_chunk_size = use_shared_storage
		? CUDA_BATCH_GRID_CAPACITY : workspace->capacity();
	for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
		const auto batch_chunk = make_cuda_batch_grid_chunk(
			1, batch_size, batch_offset, max_chunk_size);
		if (use_shared_storage) {
			branched_sig_backprop_ker<T, true><<<
				batch_chunk.grid, block, smem, stream>>>(
				path, out, bsig, bsig_derivs,
				static_cast<int>(dimension), static_cast<int>(data_dimension),
				steps, gc.total_length, path_stride,
				gc.d_labels_data, gc.d_labels_offsets32, d_inv_fact,
				gc.d_coprod_data32, gc.d_coprod_offsets32,
				gc.d_order_index32, gc.d_chain_index_offsets32,
				gc.d_chain_indices32, gc.max_nodes, gc.coprod_data_len,
				gc.deriv_target_count, use_inc_reduction,
				use_product_reduction, correction, correction_len,
				correction_batch_stride, correction_segment_stride,
				nullptr, 0, batch_chunk.offset, batch_chunk.size);
		} else {
			branched_sig_backprop_ker<T, false><<<
				batch_chunk.grid, std::min(block, 256u), 0, stream>>>(
				path, out, bsig, bsig_derivs,
				static_cast<int>(dimension), static_cast<int>(data_dimension),
				steps, gc.total_length, path_stride,
				gc.d_labels_data, gc.d_labels_offsets32, d_inv_fact,
				gc.d_coprod_data32, gc.d_coprod_offsets32,
				gc.d_order_index32, gc.d_chain_index_offsets32,
				gc.d_chain_indices32, gc.max_nodes, gc.coprod_data_len,
				gc.deriv_target_count, false, false, correction, correction_len,
				correction_batch_stride, correction_segment_stride,
				workspace->get(), global_t_arrays,
				batch_chunk.offset, batch_chunk.size);
		}
		batch_offset += batch_chunk.size;
	}
	check_cuda_kernel_launch();
}

template<typename T>
void branched_sig_backprop_cuda_(
	const T* path,
	T* out,
	const T* bsig_derivs,
	const T* bsig,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t length,
	uint64_t max_nodes,
	bool time_aug,
	bool lead_lag,
	T end_time,
	bool planar = false,
	bool scalar_term = true,
	const T* correction = nullptr,
	uint64_t correction_len = 0,
	uint64_t correction_batch_stride = 0,
	uint64_t correction_segment_stride = 0
) {
	validate_correction_len_(dimension, max_nodes, correction_len);
	if (correction == nullptr && correction_len != 0)
		throw std::invalid_argument("correction pointer is null but correction_len is nonzero");
	if (lead_lag && correction_len != 0)
		throw std::invalid_argument("correction cannot be used with lead_lag=true");
	if (batch_size == 0)
		return;
	const uint64_t t_dimension = (lead_lag ? 2 * dimension : dimension) + (time_aug ? 1 : 0);
	const uint64_t t_length = lead_lag ? 2 * length - 1 : length;
	if (scalar_term && !time_aug && !lead_lag) {
		branched_sig_backprop_cuda_core_<T>(
			path, out, bsig_derivs, bsig, batch_size, dimension, length,
			max_nodes, planar, dimension, correction, correction_len,
			correction_batch_stride, correction_segment_stride);
		return;
	}

	const auto& gc = get_gpu_cache(t_dimension, max_nodes, planar);
	const uint64_t full_len = gc.total_length;
	const uint64_t sig_stride = scalar_term ? full_len : full_len - 1;
	const size_t path_stride = checked_cuda_size_mul(
		static_cast<size_t>(length), static_cast<size_t>(dimension),
		"CUDA branched sig backprop staging");
	const size_t transformed_stride = time_aug || lead_lag
		? checked_cuda_size_mul(
			static_cast<size_t>(t_length), static_cast<size_t>(t_dimension),
			"CUDA branched sig backprop staging")
		: 0;
	const size_t transformed_arrays = checked_cuda_size_mul(
		2, transformed_stride, "CUDA branched sig backprop staging");
	const size_t scalar_arrays = scalar_term ? 0 : checked_cuda_size_mul(
		2, static_cast<size_t>(full_len),
		"CUDA branched sig backprop staging");
	const size_t workspace_row = checked_cuda_size_add(
		transformed_arrays, scalar_arrays,
		"CUDA branched sig backprop staging");
	CudaBatchWorkspace<T> workspace(
		batch_size, workspace_row, "CUDA branched sig backprop staging");
	T* transformed = workspace.get();
	T* transformed_derivs = transformed
		+ workspace.capacity() * transformed_stride;
	T* staged_bsig = transformed_derivs
		+ workspace.capacity() * transformed_stride;
	T* staged_derivs = staged_bsig
		+ workspace.capacity() * (scalar_term ? 0 : full_len);

	for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
		const auto chunk = make_cuda_batch_grid_chunk(
			1, batch_size, batch_offset, workspace.capacity());
		const T* core_path = path + chunk.offset * path_stride;
		T* core_out = out + chunk.offset * path_stride;
		if (time_aug || lead_lag) {
			cu_transform_path_<T>(
				core_path, transformed, chunk.size, dimension, length,
				time_aug, lead_lag, end_time);
			core_path = transformed;
			core_out = transformed_derivs;
		}
		const T* core_bsig = bsig + chunk.offset * sig_stride;
		const T* core_derivs = bsig_derivs + chunk.offset * sig_stride;
		if (!scalar_term) {
			cuda_stage_prepend_scalar<T>(
				core_bsig, staged_bsig, chunk.size, full_len, static_cast<T>(1));
			cuda_stage_prepend_scalar<T>(
				core_derivs, staged_derivs, chunk.size, full_len, static_cast<T>(0));
			core_bsig = staged_bsig;
			core_derivs = staged_derivs;
		}
		const T* chunk_correction = correction_len == 0 ? nullptr
			: correction + chunk.offset * correction_batch_stride;
		branched_sig_backprop_cuda_core_<T>(
			core_path, core_out, core_derivs, core_bsig, chunk.size,
			t_dimension, t_length, max_nodes, planar, dimension,
			chunk_correction, correction_len, correction_batch_stride,
			correction_segment_stride);
		if (time_aug || lead_lag) {
			cu_transform_path_backprop_<T>(
				transformed_derivs, out + chunk.offset * path_stride,
				chunk.size, dimension, length, time_aug, lead_lag, end_time);
		}
		batch_offset += chunk.size;
	}
}

extern "C" {

	CUSIG_API int branched_sig_backprop_cuda_f(const float* path, float* out, const float* bsig_derivs, const float* bsig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, bool time_aug, bool lead_lag, float end_time, bool planar, bool scalar_term, const float* correction, uint64_t correction_len, uint64_t correction_batch_stride, uint64_t correction_segment_stride) noexcept {
		CUDA_SAFE_CALL(branched_sig_backprop_cuda_<float>(path, out, bsig_derivs, bsig, batch_size, dimension, length, max_nodes, time_aug, lead_lag, end_time, planar, scalar_term, correction, correction_len, correction_batch_stride, correction_segment_stride));
	}

	CUSIG_API int branched_sig_backprop_cuda_d(const double* path, double* out, const double* bsig_derivs, const double* bsig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, bool time_aug, bool lead_lag, double end_time, bool planar, bool scalar_term, const double* correction, uint64_t correction_len, uint64_t correction_batch_stride, uint64_t correction_segment_stride) noexcept {
		CUDA_SAFE_CALL(branched_sig_backprop_cuda_<double>(path, out, bsig_derivs, bsig, batch_size, dimension, length, max_nodes, time_aug, lead_lag, end_time, planar, scalar_term, correction, correction_len, correction_batch_stride, correction_segment_stride));
	}

}
