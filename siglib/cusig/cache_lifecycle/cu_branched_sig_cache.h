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

#include "common/cu_runtime_utils.h"
#include "../../shared/preparation/branched_sig/branched_sig_cache.h"

#include <algorithm>
#include <cstdint>
#include <vector>

struct BranchedSigCacheGPU {
	CudaBuf<uint32_t> d_coprod_data32;
	CudaBuf<uint32_t> d_coprod_offsets32;
	CudaBuf<uint32_t> d_labels_offsets32;
	CudaBuf<uint32_t> d_order_index32;
	CudaBuf<uint32_t> d_chain_index_offsets32;
	CudaBuf<uint32_t> d_chain_indices32;

	CudaBuf<double> d_inv_factorial_f64;
	CudaBuf<float> d_inv_factorial_f32;
	CudaBuf<uint8_t> d_labels_data;

	uint32_t total_length = 0;
	uint32_t num_trees = 0;
	uint32_t coprod_data_len = 0;
	uint32_t deriv_target_count = 0;
	int max_nodes = 0;

	BranchedSigCacheGPU() = default;
	BranchedSigCacheGPU(const BranchedSigCacheGPU&) = delete;
	BranchedSigCacheGPU& operator=(const BranchedSigCacheGPU&) = delete;
};

struct BranchedSigCoefCacheGPU {
	CudaBuf<uint32_t> d_target_indices;
	CudaBuf<uint32_t> d_coprod_data;
	CudaBuf<uint32_t> d_coprod_offsets;
	CudaBuf<uint32_t> d_labels_offsets;
	CudaBuf<uint32_t> d_order_index;
	CudaBuf<uint32_t> d_leaf_indices;
	CudaBuf<uint32_t> d_correction_offsets;
	CudaBuf<uint32_t> d_correction_locals;
	std::vector<uint32_t> correction_offsets;
	CudaBuf<double> d_inv_factorial_f64;
	CudaBuf<float> d_inv_factorial_f32;
	CudaBuf<uint8_t> d_labels_data;

	uint32_t cache_size = 0;
	uint32_t num_targets = 0;
	uint32_t coprod_data_len = 0;
	uint32_t dimension = 0;
	uint32_t max_nodes = 0;

	BranchedSigCoefCacheGPU() = default;
	BranchedSigCoefCacheGPU(const BranchedSigCoefCacheGPU&) = delete;
	BranchedSigCoefCacheGPU& operator=(const BranchedSigCoefCacheGPU&) = delete;
};

void prepare_branched_sig_gpu_cache_(
	uint64_t dimension,
	uint64_t max_nodes,
	bool planar = false,
	bool use_disk = false,
	BranchedSigCache* host_cache = nullptr
);

const BranchedSigCacheGPU& get_gpu_cache(
	uint64_t dimension,
	uint64_t max_nodes,
	bool planar = false
);

void prepare_branched_sig_coef_cache_cuda_(
	const uint64_t* tree_data,
	uint64_t tree_data_len,
	uint64_t data_dimension,
	uint64_t dimension,
	uint64_t max_nodes,
	bool planar,
	bool use_disk
);

const BranchedSigCoefCacheGPU& get_branched_sig_coef_cache_cuda_(
	const uint64_t* tree_data,
	uint64_t tree_data_len,
	uint64_t data_dimension,
	uint64_t dimension,
	uint64_t max_nodes,
	bool planar
);

inline uint32_t branched_sig_coef_num_corrections_(
	const BranchedSigCoefCacheGPU& cache,
	uint64_t correction_len
) {
	return static_cast<uint32_t>(std::lower_bound(
		cache.correction_offsets.begin(), cache.correction_offsets.end(), correction_len)
		- cache.correction_offsets.begin());
}

void release_branched_sig_gpu_state();
void clear_cuda_branched_sig_gpu_cache_();
