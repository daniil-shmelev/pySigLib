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
#include "cache_lifecycle/cu_branched_sig_cache.h"
#include "branched/cu_branched_sig_coef.cuh"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>

template<typename T>
void launch_branched_sig_coef_forward_(
	const T* path,
	T* state,
	T* out,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t length,
	const BranchedSigCoefCacheGPU& cache,
	const T* correction,
	uint64_t correction_len,
	uint64_t correction_batch_stride,
	uint64_t correction_segment_stride,
	uint64_t batch_offset_start = 0,
	uint64_t batch_count = 0,
	uint64_t state_stride = 0,
	T* external_workspace = nullptr,
	uint64_t external_workspace_stride = 0
) {
	if (length > static_cast<uint64_t>(UINT32_MAX) + 1)
		throw std::invalid_argument("CUDA branched sig coef path length exceeds kernel range");
	if (batch_count == 0)
		batch_count = batch_size - batch_offset_start;
	if (state_stride == 0)
		state_stride = cache.cache_size;

	const uint32_t num_non_scalar = cache.cache_size - 1;
	unsigned int block = (num_non_scalar + 31u) & ~31u;
	if (block < 32)
		block = 32;
	if (block > 1024)
		block = 1024;

	const uint32_t num_corrections = branched_sig_coef_num_corrections_(cache, correction_len);
	const bool has_correction = num_corrections != 0;
	const size_t t_arrays = checked_cuda_size_add(
		checked_cuda_size_mul(
			has_correction ? 4 : 1,
			static_cast<size_t>(cache.cache_size),
			"CUDA branched sig coef"),
		static_cast<size_t>(dimension), "CUDA branched sig coef");
	const size_t state_arrays = state == nullptr ? cache.cache_size : 0;
	const size_t numeric_arrays = checked_cuda_size_add(
		t_arrays, state_arrays, "CUDA branched sig coef");
	const size_t table_entries = checked_cuda_size_add(
		static_cast<size_t>(cache.coprod_data_len),
		checked_cuda_size_add(
			static_cast<size_t>(cache.cache_size) + 1,
			static_cast<size_t>(cache.max_nodes) + 2,
			"CUDA branched sig coef"),
		"CUDA branched sig coef");
	const size_t smem = checked_cuda_size_add(
		checked_cuda_size_mul(
			numeric_arrays, sizeof(T), "CUDA branched sig coef"),
		checked_cuda_size_mul(
			table_entries, sizeof(uint32_t), "CUDA branched sig coef"),
		"CUDA branched sig coef");
	const T* d_inv_factorial;
	if constexpr (std::is_same_v<T, float>)
		d_inv_factorial = cache.d_inv_factorial_f32.get();
	else
		d_inv_factorial = cache.d_inv_factorial_f64.get();

	const bool use_shared_storage = try_configure_dynamic_smem(
		branched_sig_coef_forward_kernel_<T, true>, smem);
	std::unique_ptr<CudaBatchWorkspace<T>> owned_workspace;
	if (!use_shared_storage && external_workspace == nullptr) {
		owned_workspace = std::make_unique<CudaBatchWorkspace<T>>(
			batch_count, numeric_arrays,
			"CUDA branched sig coef global workspace");
		external_workspace = owned_workspace->get();
		external_workspace_stride = numeric_arrays;
	}
	const uint64_t max_chunk_size = use_shared_storage
		? CUDA_BATCH_GRID_CAPACITY
		: (owned_workspace == nullptr
			? batch_count : owned_workspace->capacity());
	const cudaStream_t stream = cusig_active_stream();
	uint64_t local_offset = 0;
	for (uint64_t batch_offset = batch_offset_start;
		batch_offset < batch_offset_start + batch_count;) {
		const auto batch_chunk = make_cuda_batch_grid_chunk(
			1, batch_size, batch_offset,
			std::min<uint64_t>(max_chunk_size,
				batch_offset_start + batch_count - batch_offset));
		T* chunk_state = state == nullptr
			? nullptr : state + local_offset * state_stride;
		T* chunk_workspace = external_workspace == nullptr
			? nullptr
			: external_workspace + (owned_workspace == nullptr
				? local_offset * external_workspace_stride : 0);
		if (use_shared_storage) {
			branched_sig_coef_forward_kernel_<T, true><<<
				batch_chunk.grid, block, smem, stream>>>(
				path, chunk_state, out, static_cast<uint32_t>(dimension),
				length == 0 ? 0 : static_cast<uint32_t>(length - 1),
				length * dimension, cache.cache_size, cache.d_target_indices,
				cache.num_targets, cache.d_labels_data, cache.d_labels_offsets,
				d_inv_factorial, cache.d_coprod_data, cache.d_coprod_offsets,
				cache.d_order_index, cache.d_leaf_indices,
				cache.d_correction_offsets, cache.d_correction_locals,
				num_corrections, cache.max_nodes, cache.coprod_data_len,
				correction, correction_batch_stride, correction_segment_stride,
				state_stride, nullptr, 0, batch_chunk.offset, batch_chunk.size);
		} else {
			branched_sig_coef_forward_kernel_<T, false><<<
				batch_chunk.grid, std::min(block, 256u), 0, stream>>>(
				path, chunk_state, out, static_cast<uint32_t>(dimension),
				length == 0 ? 0 : static_cast<uint32_t>(length - 1),
				length * dimension, cache.cache_size, cache.d_target_indices,
				cache.num_targets, cache.d_labels_data, cache.d_labels_offsets,
				d_inv_factorial, cache.d_coprod_data, cache.d_coprod_offsets,
				cache.d_order_index, cache.d_leaf_indices,
				cache.d_correction_offsets, cache.d_correction_locals,
				num_corrections, cache.max_nodes, cache.coprod_data_len,
				correction, correction_batch_stride, correction_segment_stride,
				state_stride, chunk_workspace, external_workspace_stride,
				batch_chunk.offset, batch_chunk.size);
		}
		batch_offset += batch_chunk.size;
		local_offset += batch_chunk.size;
	}
}

template<typename T>
void branched_sig_coef_cuda_core_(
	const T* path,
	T* out,
	const uint64_t* tree_data,
	uint64_t tree_data_len,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t length,
	uint64_t max_nodes,
	uint64_t data_dimension,
	bool planar,
	const T* correction,
	uint64_t correction_len,
	uint64_t correction_batch_stride,
	uint64_t correction_segment_stride
) {
	validate_correction_len_(data_dimension, max_nodes, correction_len);
	if (correction == nullptr && correction_len != 0)
		throw std::invalid_argument("correction pointer is null but correction_len is nonzero");
	const auto& cache = get_branched_sig_coef_cache_cuda_(
		tree_data, tree_data_len, data_dimension, dimension, max_nodes, planar);
	if (batch_size == 0)
		return;

	launch_branched_sig_coef_forward_(path, static_cast<T*>(nullptr), out, batch_size,
		dimension, length, cache, correction, correction_len, correction_batch_stride,
		correction_segment_stride);
	check_cuda_kernel_launch();
}

template<typename T>
void branched_sig_coef_cuda_(
	const T* path,
	T* out,
	const uint64_t* tree_data,
	uint64_t tree_data_len,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t length,
	uint64_t max_nodes,
	bool time_aug,
	bool lead_lag,
	T end_time,
	bool planar,
	const T* correction,
	uint64_t correction_len,
	uint64_t correction_batch_stride,
	uint64_t correction_segment_stride
) {
	if (dimension == 0)
		throw std::invalid_argument("branched_sig_coef_cuda received path of dimension 0");
	if (lead_lag && length == 0)
		throw std::invalid_argument("lead_lag requires a path with at least one point");
	validate_correction_len_(dimension, max_nodes, correction_len);
	if (correction == nullptr && correction_len != 0)
		throw std::invalid_argument("correction pointer is null but correction_len is nonzero");
	if (lead_lag && correction_len != 0)
		throw std::invalid_argument("correction cannot be used with lead_lag=true");

	const uint64_t transformed_dimension
		= (lead_lag ? 2 * dimension : dimension) + (time_aug ? 1 : 0);
	const uint64_t transformed_length = lead_lag ? 2 * length - 1 : length;
	if (batch_size == 0) {
		branched_sig_coef_cuda_core_(path, out, tree_data, tree_data_len, batch_size,
			transformed_dimension, transformed_length, max_nodes, dimension, planar,
			correction, correction_len, correction_batch_stride,
			correction_segment_stride);
		return;
	}

	if (time_aug || lead_lag) {
		const size_t path_stride = checked_cuda_size_mul(
			static_cast<size_t>(length), static_cast<size_t>(dimension),
			"CUDA branched sig coef transformed path");
		const size_t transformed_stride = checked_cuda_size_mul(
			static_cast<size_t>(transformed_length),
			static_cast<size_t>(transformed_dimension),
			"CUDA branched sig coef transformed path");
		const auto& cache = get_branched_sig_coef_cache_cuda_(
			tree_data, tree_data_len, dimension, transformed_dimension,
			max_nodes, planar);
		const uint64_t output_stride = cache.num_targets;
		CudaBatchWorkspace<T> transformed(
			batch_size, transformed_stride,
			"CUDA branched sig coef transformed path");
		for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
			const auto chunk = make_cuda_batch_grid_chunk(
				1, batch_size, batch_offset, transformed.capacity());
			cu_transform_path_<T>(
				path + chunk.offset * path_stride, transformed.get(), chunk.size,
				dimension, length, time_aug, lead_lag, end_time);
			const T* chunk_correction = correction_len == 0 ? nullptr
				: correction + chunk.offset * correction_batch_stride;
			branched_sig_coef_cuda_core_(
				transformed.get(), out + chunk.offset * output_stride,
				tree_data, tree_data_len, chunk.size, transformed_dimension,
				transformed_length, max_nodes, dimension, planar,
				chunk_correction, correction_len, correction_batch_stride,
				correction_segment_stride);
			batch_offset += chunk.size;
		}
	}
	else {
		branched_sig_coef_cuda_core_(path, out, tree_data, tree_data_len, batch_size,
			dimension, length, max_nodes, dimension, planar, correction, correction_len,
			correction_batch_stride, correction_segment_stride);
	}
}

template<typename T>
void branched_sig_coef_backprop_cuda_core_(
	const T* path,
	T* out,
	const T* coefs,
	const T* derivs,
	const uint64_t* tree_data,
	uint64_t tree_data_len,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t length,
	uint64_t max_nodes,
	uint64_t data_dimension,
	bool planar,
	const T* correction,
	uint64_t correction_len,
	uint64_t correction_batch_stride,
	uint64_t correction_segment_stride
) {
	validate_correction_len_(data_dimension, max_nodes, correction_len);
	if (correction == nullptr && correction_len != 0)
		throw std::invalid_argument("correction pointer is null but correction_len is nonzero");
	const auto& cache = get_branched_sig_coef_cache_cuda_(
		tree_data, tree_data_len, data_dimension, dimension, max_nodes, planar);
	if (batch_size == 0)
		return;
	const cudaStream_t stream = cusig_active_stream();
	if (length <= 1) {
		CUDA_CHECK(cudaMemsetAsync(out, 0, batch_size * length * dimension * sizeof(T), stream));
		return;
	}

	const uint32_t num_non_scalar = cache.cache_size - 1;
	unsigned int block = (num_non_scalar + 31u) & ~31u;
	if (block < 32)
		block = 32;
	if (block > 1024)
		block = 1024;
	const uint32_t num_corrections = branched_sig_coef_num_corrections_(cache, correction_len);
	const bool has_correction = num_corrections != 0;
	const size_t global_basis_arrays = has_correction ? 10 : 4;
	const size_t shared_basis_arrays = has_correction
		? checked_cuda_size_add(
			6, checked_cuda_size_mul(
				2, static_cast<size_t>(max_nodes),
				"CUDA branched sig coef backprop"),
			"CUDA branched sig coef backprop")
		: 4;
	const size_t global_backprop_arrays = checked_cuda_size_add(
		checked_cuda_size_mul(
			global_basis_arrays, static_cast<size_t>(cache.cache_size),
			"CUDA branched sig coef backprop"),
		checked_cuda_size_mul(
			2, static_cast<size_t>(dimension),
			"CUDA branched sig coef backprop"),
		"CUDA branched sig coef backprop");
	const size_t shared_backprop_arrays = checked_cuda_size_add(
		checked_cuda_size_mul(
			shared_basis_arrays, static_cast<size_t>(cache.cache_size),
			"CUDA branched sig coef backprop"),
		checked_cuda_size_mul(
			2, static_cast<size_t>(dimension),
			"CUDA branched sig coef backprop"),
		"CUDA branched sig coef backprop");
	const size_t forward_arrays = checked_cuda_size_add(
		checked_cuda_size_mul(
			has_correction ? 4 : 1,
			static_cast<size_t>(cache.cache_size),
			"CUDA branched sig coef backprop"),
		static_cast<size_t>(dimension),
		"CUDA branched sig coef backprop");
	const size_t table_entries = checked_cuda_size_add(
		static_cast<size_t>(cache.coprod_data_len),
		checked_cuda_size_add(
			static_cast<size_t>(cache.cache_size) + 1,
			static_cast<size_t>(cache.max_nodes) + 2,
			"CUDA branched sig coef backprop"),
		"CUDA branched sig coef backprop");
	const size_t table_bytes = checked_cuda_size_mul(
		table_entries, sizeof(uint32_t),
		"CUDA branched sig coef backprop");
	const size_t smem = checked_cuda_size_add(
		checked_cuda_size_mul(
			shared_backprop_arrays, sizeof(T),
			"CUDA branched sig coef backprop"),
		table_bytes, "CUDA branched sig coef backprop");
	const size_t forward_smem = checked_cuda_size_add(
		checked_cuda_size_mul(
			forward_arrays, sizeof(T),
			"CUDA branched sig coef backprop"),
		table_bytes, "CUDA branched sig coef backprop");
	const T* d_inv_factorial;
	if constexpr (std::is_same_v<T, float>)
		d_inv_factorial = cache.d_inv_factorial_f32.get();
	else
		d_inv_factorial = cache.d_inv_factorial_f64.get();

	const bool use_shared_forward = try_configure_dynamic_smem(
		branched_sig_coef_forward_kernel_<T, true>, forward_smem);
	const bool use_shared_backprop = try_configure_dynamic_smem(
		branched_sig_coef_backprop_kernel_<T, true>, smem);
	const size_t scratch_arrays = std::max(
		use_shared_forward ? size_t(0) : forward_arrays,
		use_shared_backprop ? size_t(0) : global_backprop_arrays);
	const size_t workspace_stride = checked_cuda_size_add(
		static_cast<size_t>(cache.cache_size), scratch_arrays,
		"CUDA branched sig coef backprop");
	CudaBatchWorkspace<T> workspace(
		batch_size, workspace_stride,
		"CUDA branched sig coef backprop workspace");
	T* state = workspace.get();
	T* scratch = state + cache.cache_size;
	const size_t path_stride = checked_cuda_size_mul(
		static_cast<size_t>(length), static_cast<size_t>(dimension),
		"CUDA branched sig coef backprop");

	for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
		const auto batch_chunk = make_cuda_batch_grid_chunk(
			1, batch_size, batch_offset, workspace.capacity());
		launch_branched_sig_coef_forward_(
			path, state, static_cast<T*>(nullptr), batch_size, dimension, length,
			cache, correction, correction_len, correction_batch_stride,
			correction_segment_stride, batch_chunk.offset, batch_chunk.size,
			workspace_stride, use_shared_forward ? nullptr : scratch,
			workspace_stride);
		if (use_shared_backprop) {
			branched_sig_coef_backprop_kernel_<T, true><<<
				batch_chunk.grid, block, smem, stream>>>(
				path, out, state, coefs, derivs,
				static_cast<uint32_t>(dimension),
				static_cast<uint32_t>(length - 1), path_stride,
				cache.cache_size, cache.d_target_indices, cache.num_targets,
				cache.d_labels_data, cache.d_labels_offsets, d_inv_factorial,
				cache.d_coprod_data, cache.d_coprod_offsets, cache.d_order_index,
				cache.d_leaf_indices, cache.d_correction_offsets,
				cache.d_correction_locals, num_corrections, cache.max_nodes,
				cache.coprod_data_len, correction, correction_batch_stride,
				correction_segment_stride, workspace_stride, nullptr, 0,
				batch_chunk.offset, batch_chunk.size);
		} else {
			branched_sig_coef_backprop_kernel_<T, false><<<
				batch_chunk.grid, std::min(block, 256u), 0, stream>>>(
				path, out, state, coefs, derivs,
				static_cast<uint32_t>(dimension),
				static_cast<uint32_t>(length - 1), path_stride,
				cache.cache_size, cache.d_target_indices, cache.num_targets,
				cache.d_labels_data, cache.d_labels_offsets, d_inv_factorial,
				cache.d_coprod_data, cache.d_coprod_offsets, cache.d_order_index,
				cache.d_leaf_indices, cache.d_correction_offsets,
				cache.d_correction_locals, num_corrections, cache.max_nodes,
				cache.coprod_data_len, correction, correction_batch_stride,
				correction_segment_stride, workspace_stride, scratch,
				workspace_stride, batch_chunk.offset, batch_chunk.size);
		}
		batch_offset += batch_chunk.size;
	}
	check_cuda_kernel_launch();
}

template<typename T>
void branched_sig_coef_backprop_cuda_(
	const T* path,
	T* out,
	const T* coefs,
	const T* derivs,
	const uint64_t* tree_data,
	uint64_t tree_data_len,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t length,
	uint64_t max_nodes,
	bool time_aug,
	bool lead_lag,
	T end_time,
	bool planar,
	const T* correction,
	uint64_t correction_len,
	uint64_t correction_batch_stride,
	uint64_t correction_segment_stride
) {
	if (dimension == 0)
		throw std::invalid_argument("branched_sig_coef_backprop_cuda received path of dimension 0");
	if (lead_lag && length == 0)
		throw std::invalid_argument("lead_lag requires a path with at least one point");
	validate_correction_len_(dimension, max_nodes, correction_len);
	if (correction == nullptr && correction_len != 0)
		throw std::invalid_argument("correction pointer is null but correction_len is nonzero");
	if (lead_lag && correction_len != 0)
		throw std::invalid_argument("correction cannot be used with lead_lag=true");

	const uint64_t transformed_dimension
		= (lead_lag ? 2 * dimension : dimension) + (time_aug ? 1 : 0);
	const uint64_t transformed_length = lead_lag ? 2 * length - 1 : length;
	if (batch_size == 0) {
		branched_sig_coef_backprop_cuda_core_(path, out, coefs, derivs, tree_data,
			tree_data_len, batch_size, transformed_dimension, transformed_length,
			max_nodes, dimension, planar, correction, correction_len,
			correction_batch_stride, correction_segment_stride);
		return;
	}

	if (time_aug || lead_lag) {
		const size_t path_stride = checked_cuda_size_mul(
			static_cast<size_t>(length), static_cast<size_t>(dimension),
			"CUDA branched sig coef backprop transformed path");
		const size_t transformed_stride = checked_cuda_size_mul(
			static_cast<size_t>(transformed_length),
			static_cast<size_t>(transformed_dimension),
			"CUDA branched sig coef backprop transformed path");
		const size_t workspace_row = checked_cuda_size_mul(
			2, transformed_stride,
			"CUDA branched sig coef backprop transformed path");
		const auto& cache = get_branched_sig_coef_cache_cuda_(
			tree_data, tree_data_len, dimension, transformed_dimension,
			max_nodes, planar);
		const uint64_t coef_stride = cache.num_targets;
		CudaBatchWorkspace<T> transformed(
			batch_size, workspace_row,
			"CUDA branched sig coef backprop transformed path");
		T* transformed_derivs = transformed.get()
			+ transformed.capacity() * transformed_stride;
		for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
			const auto chunk = make_cuda_batch_grid_chunk(
				1, batch_size, batch_offset, transformed.capacity());
			cu_transform_path_<T>(
				path + chunk.offset * path_stride, transformed.get(), chunk.size,
				dimension, length, time_aug, lead_lag, end_time);
			const T* chunk_correction = correction_len == 0 ? nullptr
				: correction + chunk.offset * correction_batch_stride;
			branched_sig_coef_backprop_cuda_core_(
				transformed.get(), transformed_derivs,
				coefs + chunk.offset * coef_stride,
				derivs + chunk.offset * coef_stride,
				tree_data, tree_data_len, chunk.size, transformed_dimension,
				transformed_length, max_nodes, dimension, planar,
				chunk_correction, correction_len, correction_batch_stride,
				correction_segment_stride);
			cu_transform_path_backprop_<T>(
				transformed_derivs, out + chunk.offset * path_stride, chunk.size,
				dimension, length, time_aug, lead_lag, end_time);
			batch_offset += chunk.size;
		}
		check_cuda_kernel_launch();
	}
	else {
		branched_sig_coef_backprop_cuda_core_(path, out, coefs, derivs, tree_data,
			tree_data_len, batch_size, dimension, length, max_nodes, dimension, planar,
			correction, correction_len, correction_batch_stride,
			correction_segment_stride);
	}
}

extern "C" {

	CUSIG_API int prepare_branched_sig_coef_cuda(const uint64_t* tree_data, uint64_t tree_data_len, uint64_t data_dimension, uint64_t dimension, uint64_t max_nodes, bool planar, bool use_disk) noexcept {
		CUDA_SAFE_CALL(prepare_branched_sig_coef_cache_cuda_(tree_data, tree_data_len, data_dimension, dimension, max_nodes, planar, use_disk));
	}

	CUSIG_API int branched_sig_coef_cuda_f(const float* path, float* out, const uint64_t* tree_data, uint64_t tree_data_len, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, bool time_aug, bool lead_lag, float end_time, bool planar, const float* correction, uint64_t correction_len, uint64_t correction_batch_stride, uint64_t correction_segment_stride) noexcept {
		CUDA_SAFE_CALL(branched_sig_coef_cuda_<float>(path, out, tree_data, tree_data_len, batch_size, dimension, length, max_nodes, time_aug, lead_lag, end_time, planar, correction, correction_len, correction_batch_stride, correction_segment_stride));
	}

	CUSIG_API int branched_sig_coef_cuda_d(const double* path, double* out, const uint64_t* tree_data, uint64_t tree_data_len, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, bool time_aug, bool lead_lag, double end_time, bool planar, const double* correction, uint64_t correction_len, uint64_t correction_batch_stride, uint64_t correction_segment_stride) noexcept {
		CUDA_SAFE_CALL(branched_sig_coef_cuda_<double>(path, out, tree_data, tree_data_len, batch_size, dimension, length, max_nodes, time_aug, lead_lag, end_time, planar, correction, correction_len, correction_batch_stride, correction_segment_stride));
	}

	CUSIG_API int branched_sig_coef_backprop_cuda_f(const float* path, float* out, const float* coefs, const float* derivs, const uint64_t* tree_data, uint64_t tree_data_len, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, bool time_aug, bool lead_lag, float end_time, bool planar, const float* correction, uint64_t correction_len, uint64_t correction_batch_stride, uint64_t correction_segment_stride) noexcept {
		CUDA_SAFE_CALL(branched_sig_coef_backprop_cuda_<float>(path, out, coefs, derivs, tree_data, tree_data_len, batch_size, dimension, length, max_nodes, time_aug, lead_lag, end_time, planar, correction, correction_len, correction_batch_stride, correction_segment_stride));
	}

	CUSIG_API int branched_sig_coef_backprop_cuda_d(const double* path, double* out, const double* coefs, const double* derivs, const uint64_t* tree_data, uint64_t tree_data_len, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, bool time_aug, bool lead_lag, double end_time, bool planar, const double* correction, uint64_t correction_len, uint64_t correction_batch_stride, uint64_t correction_segment_stride) noexcept {
		CUDA_SAFE_CALL(branched_sig_coef_backprop_cuda_<double>(path, out, coefs, derivs, tree_data, tree_data_len, batch_size, dimension, length, max_nodes, time_aug, lead_lag, end_time, planar, correction, correction_len, correction_batch_stride, correction_segment_stride));
	}

}
