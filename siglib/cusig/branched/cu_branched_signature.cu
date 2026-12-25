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
#include "common/cu_utils.h"
#include "common/cu_path_transforms.h"
#include "common/cu_scalar_staging.cuh"
#include "branched/cu_branched_signature_common.cuh"
#include "cache_lifecycle/cu_branched_sig_cache.h"
#include "cache_lifecycle/cu_branched_log_sig_cache.h"
#include "cache_lifecycle/cu_disk_cache.h"
#include "../../shared/preparation/branched_sig/branched_sig_cache.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <type_traits>

template<typename T, bool use_shared_storage>
__global__ __launch_bounds__(use_shared_storage ? 1024 : 256)
void branched_sig_ker(
	const T* __restrict__ path,
	T* __restrict__ out,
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
	const T* __restrict__ correction,
	uint64_t correction_len,
	uint64_t correction_batch_stride,
	uint64_t correction_segment_stride,
	bool planar_fast_path,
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
	T* temp = use_shared_storage
		? reinterpret_cast<T*>(smem)
		: workspace + local_batch_idx * workspace_stride;
	const bool has_correction = correction_len != 0;
	const bool use_shared_state = planar_fast_path && !has_correction;
	T* local_log = has_correction ? temp + total_len : temp;
	T* power = has_correction ? local_log + total_len : temp;
	T* next_power = has_correction ? power + total_len : temp;
	T* state = use_shared_state ? temp + total_len : nullptr;
	T* next_state = use_shared_state ? state + total_len : nullptr;
	T* inc = has_correction ? next_power + total_len : (use_shared_state ? next_state + total_len : temp + total_len);
	uint32_t* shared_coprod_data = reinterpret_cast<uint32_t*>(inc + dim);
	uint32_t* shared_coprod_off = shared_coprod_data + coprod_data_len;
	uint32_t* shared_order_idx = shared_coprod_off + num_trees + 1;
	const uint32_t* s_coprod_data = g_coprod_data;
	const uint32_t* s_coprod_off = g_coprod_offsets;
	const uint32_t* s_order_idx = g_order_index;

	// --- One-time cooperative load of coproduct table into shared memory ---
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
	__syncthreads();

	const T* bp = path + static_cast<uint64_t>(batch_idx) * path_stride;
	T* X = out + static_cast<uint64_t>(batch_idx) * total_len;
	const T* batch_correction = has_correction
		? correction + static_cast<uint64_t>(batch_idx) * correction_batch_stride
		: nullptr;

	for (int seg = 0; seg < steps; ++seg) {
		// --- Cooperative increment load ---
		for (uint32_t d = tid; d < static_cast<uint32_t>(dim); d += blockDim.x)
			inc[d] = bp[(seg + 1) * dim + d] - bp[seg * dim + d];
		__syncthreads();

		const T* seg_correction = has_correction
			? batch_correction + static_cast<uint64_t>(seg) * correction_segment_stride
			: nullptr;
		T* tgt = use_shared_state && seg == 0 ? state : ((seg == 0) ? X : temp);
		local_branched_sig_block_(inc, tgt, local_log, power, next_power,
			dim, data_dim, seg_correction, correction_len, total_len,
			labels_data, labels_offsets, inv_factorial,
			s_coprod_data, s_coprod_off, s_order_idx,
			chain_index_offsets, chain_indices, max_nodes, tid);

		if (use_shared_state) {
			if (seg > 0) {
				branched_hopf_convolution_block_(state, temp, next_state,
					total_len, s_coprod_data, s_coprod_off, tid);
				T* tmp = state;
				state = next_state;
				next_state = tmp;
			}
		}
		else if (seg > 0) {
			for (int order = max_nodes; order >= 1; --order) {
				const uint32_t ostart = s_order_idx[order];
				const uint32_t oend = s_order_idx[order + 1];
				for (uint32_t tree = ostart + tid; tree < oend;
					tree += blockDim.x) {
					uint32_t fi = tree + 1;
					T val = X[fi] + temp[fi];

					uint32_t pos = s_coprod_off[tree];
					uint32_t pend = s_coprod_off[tree + 1];
					while (pos < pend) {
						uint32_t nf = s_coprod_data[pos++];
						T term = temp[s_coprod_data[pos++]];
						#pragma unroll 4
						for (uint32_t j = 0; j < nf; ++j)
							term *= X[s_coprod_data[pos++]];
						val += term;
					}
					X[fi] = val;
				}
				__syncthreads();
			}
		}
	}

	if (use_shared_state) {
		for (uint32_t i = tid; i < total_len; i += blockDim.x)
			X[i] = state[i];
	}
}

template<typename T>
__global__ void branched_sig_identity_ker(T* out, uint64_t batch_size, uint32_t total_len) {
	const uint64_t count = batch_size * static_cast<uint64_t>(total_len);
	for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		idx < count; idx += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
		out[idx] = (idx % total_len == 0) ? T(1) : T(0);
	}
}

// =========================================================================
// Host-side launcher (forward)
// =========================================================================

template<typename T>
void branched_sig_cuda_core_(
	const T* path,
	T* out,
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

	// Single-point paths have no increments => identity branched sig
	if (length <= 1) {
		const uint64_t count = batch_size * static_cast<uint64_t>(gc.total_length);
		if (count > 0) {
			branched_sig_identity_ker<T><<<make_cuda_1d_grid(count, 256), 256U, 0, stream>>>(
				out, batch_size, gc.total_length);
			check_cuda_kernel_launch();
		}
		return;
	}

	const int steps = static_cast<int>(length - 1);
	const size_t path_stride = checked_cuda_size_mul(
		static_cast<size_t>(length), static_cast<size_t>(dimension),
		"CUDA branched sig");

	const bool use_shared_state = !has_correction && planar;
	unsigned int block = static_cast<unsigned int>((gc.num_trees + 31u) & ~31u);
	if (block < 32) block = 32;
	if (block > 1024) block = 1024;

	const size_t state_arrays = has_correction ? 4 : (use_shared_state ? 3 : 1);
	const size_t t_arrays = checked_cuda_size_add(
		checked_cuda_size_mul(
			state_arrays, static_cast<size_t>(gc.total_length),
			"CUDA branched sig"),
		static_cast<size_t>(dimension), "CUDA branched sig");
	const size_t table_entries = checked_cuda_size_add(
		static_cast<size_t>(gc.coprod_data_len),
		checked_cuda_size_add(
			static_cast<size_t>(gc.num_trees) + 1,
			static_cast<size_t>(gc.max_nodes) + 2,
			"CUDA branched sig"),
		"CUDA branched sig");
	const size_t smem = checked_cuda_size_add(
		checked_cuda_size_mul(t_arrays, sizeof(T), "CUDA branched sig"),
		checked_cuda_size_mul(
			table_entries, sizeof(uint32_t), "CUDA branched sig"),
		"CUDA branched sig");

	// Select float or double inv_factorial
	const T* d_inv_fact;
	if constexpr (std::is_same_v<T, float>)
		d_inv_fact = gc.d_inv_factorial_f32.get();
	else
		d_inv_fact = gc.d_inv_factorial_f64.get();

	const bool use_shared_storage = try_configure_dynamic_smem(
		branched_sig_ker<T, true>, smem);
	std::unique_ptr<CudaBatchWorkspace<T>> workspace;
	if (!use_shared_storage) {
		workspace = std::make_unique<CudaBatchWorkspace<T>>(
			batch_size, t_arrays, "CUDA branched sig global workspace");
	}
	const uint64_t max_chunk_size = use_shared_storage
		? CUDA_BATCH_GRID_CAPACITY : workspace->capacity();
	for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
		const auto batch_chunk = make_cuda_batch_grid_chunk(
			1, batch_size, batch_offset, max_chunk_size);
		if (use_shared_storage) {
			branched_sig_ker<T, true><<<batch_chunk.grid, block, smem, stream>>>(
				path, out, static_cast<int>(dimension),
				static_cast<int>(data_dimension), steps,
				gc.total_length, path_stride,
				gc.d_labels_data, gc.d_labels_offsets32, d_inv_fact,
				gc.d_coprod_data32, gc.d_coprod_offsets32,
				gc.d_order_index32, gc.d_chain_index_offsets32,
				gc.d_chain_indices32, gc.max_nodes, gc.coprod_data_len,
				correction, correction_len, correction_batch_stride,
				correction_segment_stride, use_shared_state, nullptr, 0,
				batch_chunk.offset, batch_chunk.size);
		} else {
			branched_sig_ker<T, false><<<
				batch_chunk.grid, std::min(block, 256u), 0, stream>>>(
				path, out, static_cast<int>(dimension),
				static_cast<int>(data_dimension), steps,
				gc.total_length, path_stride,
				gc.d_labels_data, gc.d_labels_offsets32, d_inv_fact,
				gc.d_coprod_data32, gc.d_coprod_offsets32,
				gc.d_order_index32, gc.d_chain_index_offsets32,
				gc.d_chain_indices32, gc.max_nodes, gc.coprod_data_len,
				correction, correction_len, correction_batch_stride,
				correction_segment_stride, use_shared_state, workspace->get(),
				t_arrays, batch_chunk.offset, batch_chunk.size);
		}
		batch_offset += batch_chunk.size;
	}
	check_cuda_kernel_launch();
}

// =========================================================================
// time_aug / lead_lag wrapper
// =========================================================================

template<typename T>
void branched_sig_cuda_(
	const T* path,
	T* out,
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
	const auto& gc = get_gpu_cache(t_dimension, max_nodes, planar);
	const uint64_t full_len = gc.total_length;
	if (scalar_term && !time_aug && !lead_lag) {
		branched_sig_cuda_core_<T>(path, out, batch_size, dimension, length,
			max_nodes, planar, dimension, correction, correction_len,
			correction_batch_stride, correction_segment_stride);
		return;
	}

	const size_t path_stride = checked_cuda_size_mul(
		static_cast<size_t>(length), static_cast<size_t>(dimension),
		"CUDA branched sig path staging");
	const size_t transformed_stride = time_aug || lead_lag
		? checked_cuda_size_mul(
			static_cast<size_t>(t_length), static_cast<size_t>(t_dimension),
			"CUDA branched sig path staging")
		: 0;
	const size_t output_staging = scalar_term ? 0 : static_cast<size_t>(full_len);
	const size_t workspace_row = checked_cuda_size_add(
		transformed_stride, output_staging,
		"CUDA branched sig path staging");
	CudaBatchWorkspace<T> workspace(
		batch_size, workspace_row, "CUDA branched sig path staging");
	T* transformed = workspace.get();
	T* staged_out = transformed
		+ workspace.capacity() * transformed_stride;
	const uint64_t output_stride = scalar_term ? full_len : full_len - 1;
	for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
		const auto chunk = make_cuda_batch_grid_chunk(
			1, batch_size, batch_offset, workspace.capacity());
		const T* core_path = path + chunk.offset * path_stride;
		if (time_aug || lead_lag) {
			cu_transform_path_<T>(
				core_path, transformed, chunk.size, dimension, length,
				time_aug, lead_lag, end_time);
			core_path = transformed;
		}
		T* core_out = scalar_term
			? out + chunk.offset * output_stride : staged_out;
		const T* chunk_correction = correction_len == 0 ? nullptr
			: correction + chunk.offset * correction_batch_stride;
		branched_sig_cuda_core_<T>(
			core_path, core_out, chunk.size, t_dimension, t_length,
			max_nodes, planar, dimension, chunk_correction, correction_len,
			correction_batch_stride, correction_segment_stride);
		if (!scalar_term) {
			cuda_stage_strip_scalar<T>(
				staged_out, out + chunk.offset * output_stride,
				chunk.size, full_len);
		}
		batch_offset += chunk.size;
	}
}

static void prepare_branched_log_sig_cuda_(
	uint64_t dimension,
	uint64_t max_nodes,
	BranchedLogSigMethod method,
	bool planar,
	bool use_disk
) {
	if (method == BranchedLogSigMethod::DirectBCH && max_nodes > 20)
		throw std::runtime_error(
			"CUDA MKW BCH method supports degree at most 20");
	if (method != BranchedLogSigMethod::Expanded && !planar)
		throw std::invalid_argument(
			"compressed branched log signatures require planar=True");
	BranchedSigCache host_cache;
	prepare_branched_sig_gpu_cache_(
		dimension, max_nodes, planar, use_disk, &host_cache);
	const std::filesystem::path cache_directory = use_disk
		? get_cuda_cache_dir_() / cu_cache_folder_name
		: std::filesystem::path{};
	BranchedLogSigCache host_log_cache(
		host_cache, method, cache_directory, use_disk);
	prepare_cuda_branched_log_horner_plan_(
		host_cache, host_log_cache.horner_plan());
	if (method >= BranchedLogSigMethod::MkwWords) {
		prepare_cuda_mkw_basis_cache_(
			host_cache,
			host_log_cache.basis_cache(method));
		if (method == BranchedLogSigMethod::DirectBCH)
			prepare_cuda_branched_bch_cache_(
				host_cache, host_log_cache.bch_cache());
	}
}

extern "C" {

	CUSIG_API int prepare_branched_sig_cuda(uint64_t dimension, uint64_t max_nodes, bool planar, bool use_disk) noexcept {
		CUDA_SAFE_CALL(prepare_branched_sig_gpu_cache_(dimension, max_nodes, planar, use_disk));
	}

	CUSIG_API int prepare_branched_log_sig_cuda(uint64_t dimension, uint64_t max_nodes, int method, bool planar, bool use_disk) noexcept {
		CUDA_SAFE_CALL(prepare_branched_log_sig_cuda_(dimension, max_nodes, parse_branched_log_sig_method(method), planar, use_disk));
	}

	CUSIG_API int branched_sig_cuda_f(const float* path, float* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, bool time_aug, bool lead_lag, float end_time, bool planar, bool scalar_term, const float* correction, uint64_t correction_len, uint64_t correction_batch_stride, uint64_t correction_segment_stride) noexcept {
		CUDA_SAFE_CALL(branched_sig_cuda_<float>(path, out, batch_size, dimension, length, max_nodes, time_aug, lead_lag, end_time, planar, scalar_term, correction, correction_len, correction_batch_stride, correction_segment_stride));
	}

	CUSIG_API int branched_sig_cuda_d(const double* path, double* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, bool time_aug, bool lead_lag, double end_time, bool planar, bool scalar_term, const double* correction, uint64_t correction_len, uint64_t correction_batch_stride, uint64_t correction_segment_stride) noexcept {
		CUDA_SAFE_CALL(branched_sig_cuda_<double>(path, out, batch_size, dimension, length, max_nodes, time_aug, lead_lag, end_time, planar, scalar_term, correction, correction_len, correction_batch_stride, correction_segment_stride));
	}

}
