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

#include <algorithm>
#include <cstdint>

template<typename T>
__global__ void cuda_prepend_scalar_kernel(
	const T* __restrict__ in_stripped,
	T* __restrict__ out_full,
	uint64_t full_len,
	uint64_t total,
	T leading_value
) {
	for (uint64_t flat = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		flat < total; flat += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
		const uint64_t b = flat / full_len;
		const uint64_t i = flat - b * full_len;
		if (i == 0) out_full[flat] = leading_value;
		else out_full[flat] = in_stripped[b * (full_len - 1) + (i - 1)];
	}
}

template<typename T>
__global__ void cuda_strip_scalar_kernel(
	const T* __restrict__ in_full,
	T* __restrict__ out_stripped,
	uint64_t full_len,
	uint64_t total
) {
	const uint64_t stripped_len = full_len - 1;
	for (uint64_t flat = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		flat < total; flat += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
		const uint64_t b = flat / stripped_len;
		const uint64_t i = flat - b * stripped_len;
		out_stripped[flat] = in_full[b * full_len + i + 1];
	}
}

template<typename T>
inline void cuda_stage_prepend_scalar(
	const T* in_stripped,
	T* out_full,
	uint64_t batch_size,
	uint64_t full_len,
	T leading_value
) {
	const unsigned int block = 256;
	const uint64_t total = batch_size * full_len;
	const unsigned int grid = static_cast<unsigned int>(std::min<uint64_t>(
		(total + block - 1) / block, CUDA_BATCH_GRID_LIMIT));
	cuda_prepend_scalar_kernel<T><<<grid, block, 0, cusig_active_stream()>>>(
		in_stripped, out_full, full_len, total, leading_value);
	check_cuda_error();
}

template<typename T>
inline void cuda_stage_strip_scalar(
	const T* in_full,
	T* out_stripped,
	uint64_t batch_size,
	uint64_t full_len
) {
	if (full_len == 1) return;
	const unsigned int block = 256;
	const uint64_t total = batch_size * (full_len - 1);
	const unsigned int grid = static_cast<unsigned int>(std::min<uint64_t>(
		(total + block - 1) / block, CUDA_BATCH_GRID_LIMIT));
	cuda_strip_scalar_kernel<T><<<grid, block, 0, cusig_active_stream()>>>(
		in_full, out_stripped, full_len, total);
	check_cuda_error();
}
