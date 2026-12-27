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
#include "common/cu_scalar_staging.cuh"
#include "cache_lifecycle/cu_branched_sig_cache.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>

// =========================================================================
// Combine kernel: out = butcher_product(bsig1, bsig2)
// =========================================================================

template<typename T, bool use_shared_tables>
__global__ __launch_bounds__(use_shared_tables ? 1024 : 256)
void branched_sig_combine_ker(
	const T* __restrict__ bsig1,
	const T* __restrict__ bsig2,
	T* __restrict__ out,
	uint32_t total_len,
	const uint32_t* __restrict__ g_coprod_data,
	const uint32_t* __restrict__ g_coprod_offsets,
	const uint32_t* __restrict__ g_order_index,
	int max_nodes,
	uint32_t coprod_data_len,
	uint64_t batch_offset,
	uint64_t batch_chunk_size
) {
	const uint64_t local_batch_idx = cuda_batch_index();
	if (local_batch_idx >= batch_chunk_size) return;
	const uint64_t batch_idx = batch_offset + local_batch_idx;
	const uint32_t tid = threadIdx.x;
	const uint32_t num_trees = total_len - 1;

	extern __shared__ char smem[];
	uint32_t* shared_coprod_data = reinterpret_cast<uint32_t*>(smem);
	uint32_t* shared_coprod_off = shared_coprod_data + coprod_data_len;
	uint32_t* shared_order_idx = shared_coprod_off + num_trees + 1;
	const uint32_t* coprod_data = g_coprod_data;
	const uint32_t* coprod_off = g_coprod_offsets;
	const uint32_t* order_idx = g_order_index;
	if constexpr (use_shared_tables) {
		for (uint32_t i = tid; i < coprod_data_len; i += blockDim.x)
			shared_coprod_data[i] = g_coprod_data[i];
		for (uint32_t i = tid; i < num_trees + 1; i += blockDim.x)
			shared_coprod_off[i] = g_coprod_offsets[i];
		for (uint32_t i = tid; i < static_cast<uint32_t>(max_nodes + 2);
			i += blockDim.x)
			shared_order_idx[i] = g_order_index[i];
		coprod_data = shared_coprod_data;
		coprod_off = shared_coprod_off;
		order_idx = shared_order_idx;
	}
	__syncthreads();

	const uint64_t off = static_cast<uint64_t>(batch_idx) * total_len;
	const T* X = bsig1 + off;
	const T* Y = bsig2 + off;
	T* O = out + off;

	// Copy X to out
	for (uint32_t i = tid; i < total_len; i += blockDim.x)
		O[i] = X[i];
	__syncthreads();

	// Butcher product: out = butcher_product(X, Y) - process high to low order
	for (int order = max_nodes; order >= 1; --order) {
		const uint32_t ostart = order_idx[order];
		const uint32_t oend = order_idx[order + 1];
		for (uint32_t tree = ostart + tid; tree < oend;
			tree += blockDim.x) {
			uint32_t fi = tree + 1;
			T val = O[fi] + Y[fi];
			uint32_t pos = coprod_off[tree];
			uint32_t pend = coprod_off[tree + 1];
			while (pos < pend) {
				uint32_t nf = coprod_data[pos++];
				T term = Y[coprod_data[pos++]];
				#pragma unroll 4
				for (uint32_t j = 0; j < nf; ++j)
					term *= O[coprod_data[pos++]];
				val += term;
			}
			O[fi] = val;
		}
		__syncthreads();
	}
}

// Combine backprop kernel: given dF/d(out), compute dF/d(bsig1) and dF/d(bsig2)
template<typename T, bool use_shared_tables>
__global__ __launch_bounds__(use_shared_tables ? 1024 : 256)
void branched_sig_combine_backprop_ker(
	const T* __restrict__ bsig1,
	const T* __restrict__ bsig2,
	const T* __restrict__ derivs,
	T* __restrict__ out1,
	T* __restrict__ out2,
	uint32_t total_len,
	const uint32_t* __restrict__ g_coprod_data,
	const uint32_t* __restrict__ g_coprod_offsets,
	const uint32_t* __restrict__ g_order_index,
	int max_nodes,
	uint32_t coprod_data_len,
	uint64_t batch_offset,
	uint64_t batch_chunk_size
) {
	const uint64_t local_batch_idx = cuda_batch_index();
	if (local_batch_idx >= batch_chunk_size) return;
	const uint64_t batch_idx = batch_offset + local_batch_idx;
	const uint32_t tid = threadIdx.x;
	const uint32_t num_trees = total_len - 1;

	extern __shared__ char smem[];
	uint32_t* shared_coprod_data = reinterpret_cast<uint32_t*>(smem);
	uint32_t* shared_coprod_off = shared_coprod_data + coprod_data_len;
	uint32_t* shared_order_idx = shared_coprod_off + num_trees + 1;
	const uint32_t* coprod_data = g_coprod_data;
	const uint32_t* coprod_off = g_coprod_offsets;
	if constexpr (use_shared_tables) {
		for (uint32_t i = tid; i < coprod_data_len; i += blockDim.x)
			shared_coprod_data[i] = g_coprod_data[i];
		for (uint32_t i = tid; i < num_trees + 1; i += blockDim.x)
			shared_coprod_off[i] = g_coprod_offsets[i];
		for (uint32_t i = tid; i < static_cast<uint32_t>(max_nodes + 2);
			i += blockDim.x)
			shared_order_idx[i] = g_order_index[i];
		coprod_data = shared_coprod_data;
		coprod_off = shared_coprod_off;
	}
	__syncthreads();

	const uint64_t off = static_cast<uint64_t>(batch_idx) * total_len;
	const T* X = bsig1 + off;
	const T* Y = bsig2 + off;
	T* dX = out1 + off;
	T* dY = out2 + off;

	// Initialize dX = derivs, dY = derivs (direct pass-through terms)
	for (uint32_t i = tid; i < total_len; i += blockDim.x) {
		dX[i] = derivs[off + i];
		dY[i] = derivs[off + i];
	}
	if (tid == 0) dY[0] = T(0);
	__syncthreads();

	// Differentiate coproduct terms
	for (uint32_t tree = tid; tree < num_trees; tree += blockDim.x) {
		uint32_t fi = tree + 1;
		T dF_tau = derivs[off + fi];
		if (dF_tau != T(0)) {
			uint32_t pos = coprod_off[tree];
			uint32_t pend = coprod_off[tree + 1];
			while (pos < pend) {
				uint32_t nf = coprod_data[pos++];
				uint32_t trunk_flat = coprod_data[pos++];
				uint32_t forest_start = pos;

				T forest_product = T(1);
				#pragma unroll 4
				for (uint32_t j = 0; j < nf; ++j)
					forest_product *= X[coprod_data[pos++]];

				myAtomicAdd(&dY[trunk_flat], dF_tau * forest_product);

				if (nf > 0) {
					T base = dF_tau * Y[trunk_flat];
					for (uint32_t k = 0; k < nf; ++k) {
						uint32_t fk = coprod_data[forest_start + k];
						T partial = base;
						for (uint32_t j = 0; j < nf; ++j) {
							if (j != k)
								partial *= X[coprod_data[forest_start + j]];
						}
						myAtomicAdd(&dX[fk], partial);
					}
				}
			}
		}
	}
}

// Forward declarations for the _core_ functions defined below (scalar_term=true bodies).
template<typename T>
void branched_sig_combine_cuda_core_(
	const T* bsig1, const T* bsig2, T* out,
	uint64_t batch_size, uint64_t dimension, uint64_t max_nodes,
	bool planar
);
template<typename T>
void branched_sig_combine_backprop_cuda_core_(
	const T* bsig1, const T* bsig2, const T* derivs, T* out1, T* out2,
	uint64_t batch_size, uint64_t dimension, uint64_t max_nodes,
	bool planar
);

template<typename T>
void branched_sig_combine_cuda_(
	const T* bsig1, const T* bsig2, T* out,
	uint64_t batch_size, uint64_t dimension, uint64_t max_nodes,
	bool planar = false,
	bool scalar_term = true
) {
	if (batch_size == 0)
		return;
	if (scalar_term) {
		branched_sig_combine_cuda_core_<T>(bsig1, bsig2, out, batch_size, dimension, max_nodes, planar);
		return;
	}
	const auto& gc = get_gpu_cache(dimension, max_nodes, planar);
	const uint64_t full_len = gc.total_length;
	const size_t workspace_row = checked_cuda_size_mul(
		3, static_cast<size_t>(full_len),
		"CUDA branched sig combine scalar staging");
	CudaBatchWorkspace<T> workspace(
		batch_size, workspace_row,
		"CUDA branched sig combine scalar staging");
	T* d_b1 = workspace.get();
	T* d_b2 = d_b1 + workspace.capacity() * full_len;
	T* d_out = d_b2 + workspace.capacity() * full_len;
	const uint64_t stripped_len = full_len - 1;
	for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
		const auto chunk = make_cuda_batch_grid_chunk(
			1, batch_size, batch_offset, workspace.capacity());
		cuda_stage_prepend_scalar<T>(
			bsig1 + chunk.offset * stripped_len, d_b1, chunk.size, full_len, static_cast<T>(1));
		cuda_stage_prepend_scalar<T>(
			bsig2 + chunk.offset * stripped_len, d_b2, chunk.size, full_len, static_cast<T>(1));
		branched_sig_combine_cuda_core_<T>(
			d_b1, d_b2, d_out, chunk.size, dimension, max_nodes, planar);
		cuda_stage_strip_scalar<T>(
			d_out, out + chunk.offset * stripped_len, chunk.size, full_len);
		batch_offset += chunk.size;
	}
}

template<typename T>
void branched_sig_combine_backprop_cuda_(
	const T* bsig1, const T* bsig2, const T* derivs, T* out1, T* out2,
	uint64_t batch_size, uint64_t dimension, uint64_t max_nodes,
	bool planar = false,
	bool scalar_term = true
) {
	if (batch_size == 0)
		return;
	if (scalar_term) {
		branched_sig_combine_backprop_cuda_core_<T>(bsig1, bsig2, derivs, out1, out2, batch_size, dimension, max_nodes, planar);
		return;
	}
	const auto& gc = get_gpu_cache(dimension, max_nodes, planar);
	const uint64_t full_len = gc.total_length;
	const size_t workspace_row = checked_cuda_size_mul(
		5, static_cast<size_t>(full_len),
		"CUDA branched sig combine backprop scalar staging");
	CudaBatchWorkspace<T> workspace(
		batch_size, workspace_row,
		"CUDA branched sig combine backprop scalar staging");
	T* d_b1 = workspace.get();
	T* d_b2 = d_b1 + workspace.capacity() * full_len;
	T* d_der = d_b2 + workspace.capacity() * full_len;
	T* d_o1 = d_der + workspace.capacity() * full_len;
	T* d_o2 = d_o1 + workspace.capacity() * full_len;
	const uint64_t stripped_len = full_len - 1;
	for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
		const auto chunk = make_cuda_batch_grid_chunk(
			1, batch_size, batch_offset, workspace.capacity());
		cuda_stage_prepend_scalar<T>(
			bsig1 + chunk.offset * stripped_len, d_b1, chunk.size, full_len, static_cast<T>(1));
		cuda_stage_prepend_scalar<T>(
			bsig2 + chunk.offset * stripped_len, d_b2, chunk.size, full_len, static_cast<T>(1));
		cuda_stage_prepend_scalar<T>(
			derivs + chunk.offset * stripped_len, d_der, chunk.size, full_len, static_cast<T>(0));
		branched_sig_combine_backprop_cuda_core_<T>(
			d_b1, d_b2, d_der, d_o1, d_o2, chunk.size,
			dimension, max_nodes, planar);
		cuda_stage_strip_scalar<T>(
			d_o1, out1 + chunk.offset * stripped_len, chunk.size, full_len);
		cuda_stage_strip_scalar<T>(
			d_o2, out2 + chunk.offset * stripped_len, chunk.size, full_len);
		batch_offset += chunk.size;
	}
}

template<typename T>
void branched_sig_combine_cuda_core_(
	const T* bsig1, const T* bsig2, T* out,
	uint64_t batch_size, uint64_t dimension, uint64_t max_nodes,
	bool planar
) {
	const auto& gc = get_gpu_cache(dimension, max_nodes, planar);
	unsigned int block = static_cast<unsigned int>((gc.num_trees + 31u) & ~31u);
	if (block < 32) block = 32;
	if (block > 1024) block = 1024;
	const size_t table_entries = checked_cuda_size_add(
		static_cast<size_t>(gc.coprod_data_len),
		checked_cuda_size_add(
			static_cast<size_t>(gc.num_trees) + 1,
			static_cast<size_t>(gc.max_nodes) + 2,
			"CUDA branched sig combine"),
		"CUDA branched sig combine");
	const size_t smem = checked_cuda_size_mul(
		table_entries, sizeof(uint32_t), "CUDA branched sig combine");
	const bool use_shared_tables = try_configure_dynamic_smem(
		branched_sig_combine_ker<T, true>, smem);
	const cudaStream_t stream = cusig_active_stream();
	for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
		const auto batch_chunk = make_cuda_batch_grid_chunk(
			1, batch_size, batch_offset);
		if (use_shared_tables) {
			branched_sig_combine_ker<T, true><<<batch_chunk.grid, block, smem, stream>>>(
				bsig1, bsig2, out, gc.total_length,
				gc.d_coprod_data32, gc.d_coprod_offsets32, gc.d_order_index32,
				gc.max_nodes, gc.coprod_data_len,
				batch_chunk.offset, batch_chunk.size);
		} else {
			branched_sig_combine_ker<T, false><<<
				batch_chunk.grid, std::min(block, 256u), 0, stream>>>(
				bsig1, bsig2, out, gc.total_length,
				gc.d_coprod_data32, gc.d_coprod_offsets32, gc.d_order_index32,
				gc.max_nodes, gc.coprod_data_len,
				batch_chunk.offset, batch_chunk.size);
		}
		batch_offset += batch_chunk.size;
	}
	check_cuda_kernel_launch();
}

template<typename T>
void branched_sig_combine_backprop_cuda_core_(
	const T* bsig1, const T* bsig2, const T* derivs, T* out1, T* out2,
	uint64_t batch_size, uint64_t dimension, uint64_t max_nodes,
	bool planar
) {
	const auto& gc = get_gpu_cache(dimension, max_nodes, planar);
	unsigned int block = static_cast<unsigned int>((gc.num_trees + 31u) & ~31u);
	if (block < 32) block = 32;
	if (block > 1024) block = 1024;
	const size_t table_entries = checked_cuda_size_add(
		static_cast<size_t>(gc.coprod_data_len),
		checked_cuda_size_add(
			static_cast<size_t>(gc.num_trees) + 1,
			static_cast<size_t>(gc.max_nodes) + 2,
			"CUDA branched sig combine backprop"),
		"CUDA branched sig combine backprop");
	const size_t smem = checked_cuda_size_mul(
		table_entries, sizeof(uint32_t),
		"CUDA branched sig combine backprop");
	const bool use_shared_tables = try_configure_dynamic_smem(
		branched_sig_combine_backprop_ker<T, true>, smem);
	const cudaStream_t stream = cusig_active_stream();
	for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
		const auto batch_chunk = make_cuda_batch_grid_chunk(
			1, batch_size, batch_offset);
		if (use_shared_tables) {
			branched_sig_combine_backprop_ker<T, true><<<
				batch_chunk.grid, block, smem, stream>>>(
				bsig1, bsig2, derivs, out1, out2, gc.total_length,
				gc.d_coprod_data32, gc.d_coprod_offsets32, gc.d_order_index32,
				gc.max_nodes, gc.coprod_data_len,
				batch_chunk.offset, batch_chunk.size);
		} else {
			branched_sig_combine_backprop_ker<T, false><<<
				batch_chunk.grid, std::min(block, 256u), 0, stream>>>(
				bsig1, bsig2, derivs, out1, out2, gc.total_length,
				gc.d_coprod_data32, gc.d_coprod_offsets32, gc.d_order_index32,
				gc.max_nodes, gc.coprod_data_len,
				batch_chunk.offset, batch_chunk.size);
		}
		batch_offset += batch_chunk.size;
	}
	check_cuda_kernel_launch();
}

extern "C" {

	CUSIG_API int branched_sig_combine_cuda_f(const float* bsig1, const float* bsig2, float* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool planar, bool scalar_term) noexcept {
		CUDA_SAFE_CALL(branched_sig_combine_cuda_<float>(bsig1, bsig2, out, batch_size, dimension, max_nodes, planar, scalar_term));
	}

	CUSIG_API int branched_sig_combine_cuda_d(const double* bsig1, const double* bsig2, double* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool planar, bool scalar_term) noexcept {
		CUDA_SAFE_CALL(branched_sig_combine_cuda_<double>(bsig1, bsig2, out, batch_size, dimension, max_nodes, planar, scalar_term));
	}

	CUSIG_API int branched_sig_combine_backprop_cuda_f(const float* bsig1, const float* bsig2, const float* derivs, float* out1, float* out2, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool planar, bool scalar_term) noexcept {
		CUDA_SAFE_CALL(branched_sig_combine_backprop_cuda_<float>(bsig1, bsig2, derivs, out1, out2, batch_size, dimension, max_nodes, planar, scalar_term));
	}

	CUSIG_API int branched_sig_combine_backprop_cuda_d(const double* bsig1, const double* bsig2, const double* derivs, double* out1, double* out2, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool planar, bool scalar_term) noexcept {
		CUDA_SAFE_CALL(branched_sig_combine_backprop_cuda_<double>(bsig1, bsig2, derivs, out1, out2, batch_size, dimension, max_nodes, planar, scalar_term));
	}

}
