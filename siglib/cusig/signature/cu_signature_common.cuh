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
#include "common/cu_utils.h"
#include "signature/cu_signature.h"
#include "signature_method.h"
#include "signature/cu_sig_combine.h"
#include "common/cu_atomic.h"
#include "common/cu_path_transforms.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>

static __constant__ float c_recip_f32[17] = {
	0.f, 1.f, 0.5f, 1.f / 3.f, 0.25f, 0.2f, 1.f / 6.f, 1.f / 7.f,
	0.125f, 1.f / 9.f, 0.1f, 1.f / 11.f, 1.f / 12.f,
	1.f / 13.f, 1.f / 14.f, 1.f / 15.f, 1.f / 16.f
};
static __constant__ double c_recip_f64[17] = {
	0.0, 1.0, 0.5, 1.0 / 3.0, 0.25, 0.2, 1.0 / 6.0, 1.0 / 7.0,
	0.125, 1.0 / 9.0, 0.1, 1.0 / 11.0, 1.0 / 12.0,
	1.0 / 13.0, 1.0 / 14.0, 1.0 / 15.0, 1.0 / 16.0
};

template<typename T> __device__ __forceinline__ T d_recip(int n);
template<> __device__ __forceinline__ float d_recip<float>(int n) { return c_recip_f32[n]; }
template<> __device__ __forceinline__ double d_recip<double>(int n) { return c_recip_f64[n]; }

template<typename T> __device__ __forceinline__ T d_recip_rt(int n) {
	return (n <= 16) ? d_recip<T>(n) : static_cast<T>(1) / static_cast<T>(n);
}

constexpr int SIG_CHUNK = 128;
constexpr int BWD_CHUNK = 32;
constexpr int MAX_GENERIC_DEGREE = 64;

// Offsets of levels 0 to degree + 1. Call from one thread. Built on the device because a captured
// CUDA graph would read an uploaded host copy again on replay.
__device__ __forceinline__ void populate_level_index_(uint64_t* level_index, uint64_t dimension, uint64_t degree) {
	level_index[0] = 0;
	for (uint64_t k = 0; k <= degree; ++k) level_index[k + 1] = level_index[k] * dimension + 1;
}

template<typename T>
struct SignaturePath {
	uint64_t dimension;
	uint64_t stride;
	bool time_aug;
	bool lead_lag;
	T time_scale;

	__device__ __forceinline__ T at(const T* path, int step, int letter) const {
		if (time_aug && letter == static_cast<int>(lead_lag ? 2 * dimension : dimension)) {
			if constexpr (sizeof(T) == sizeof(float))
				return __fmul_rn(static_cast<T>(step), time_scale);
			else
				return __dmul_rn(static_cast<T>(step), time_scale);
		}
		if (lead_lag) {
			if (letter < static_cast<int>(dimension)) {
				return path[static_cast<uint64_t>(step >> 1) * dimension + letter];
			}
			return path[static_cast<uint64_t>((step + 1) >> 1) * dimension + (letter - static_cast<int>(dimension))];
		}
		return path[static_cast<uint64_t>(step) * dimension + letter];
	}

	template<bool cached>
	__device__ __forceinline__ T increment(const T* cache, const T* path, int step, int letter) const {
		if constexpr (cached) return cache[letter];
		if (time_aug && letter == static_cast<int>(lead_lag ? 2 * dimension : dimension)) {
			if constexpr (sizeof(T) == sizeof(float))
				return __fmul_rn(T(step + 1), time_scale) - __fmul_rn(T(step), time_scale);
			else
				return __dmul_rn(T(step + 1), time_scale) - __dmul_rn(T(step), time_scale);
		}
		if (lead_lag) {
			if (letter < static_cast<int>(dimension)) {
				if (step % 2 == 0) return T(0);
			} else {
				if (step % 2 != 0) return T(0);
				letter -= static_cast<int>(dimension);
			}
			step /= 2;
		}
		const uint64_t position = static_cast<uint64_t>(step) * dimension + letter;
		return path[position + dimension] - path[position];
	}
};

// ---------------------------------------------------------------------------
// Signature correction helpers & kernels
// ---------------------------------------------------------------------------

inline void validate_signature_correction_args_cuda_(
	const void* correction,
	uint64_t correction_len,
	uint64_t dimension,
	uint64_t degree,
	bool lead_lag
) {
	if (correction == nullptr && correction_len != 0)
		throw std::invalid_argument("correction pointer is null but correction_len is nonzero");
	if (lead_lag && correction_len != 0)
		throw std::invalid_argument("correction cannot be used with lead_lag=true");
	if (correction_len == 0)
		return;
	if (degree < 2)
		throw std::invalid_argument("correction must be empty when degree < 2");

	uint64_t offset = 0;
	uint64_t level_size = dimension;
	for (uint64_t level = 2; level <= degree; ++level) {
		level_size *= dimension;
		offset += level_size;
		if (offset == correction_len)
			return;
		if (offset > correction_len)
			break;
	}
	throw std::invalid_argument("correction length must be a prefix of tensor levels 2..degree");
}

template<typename T>
__device__ void build_correction_block_(
	const T* path,
	uint64_t step,
	T* local_log,
	const T* correction_segment,
	uint64_t correction_len,
	uint64_t data_dimension,
	uint64_t dimension,
	uint64_t degree,
	const uint64_t* level_index
) {
	const int tid = threadIdx.x;
	const int nthreads = blockDim.x;
	const uint64_t sig_len = level_index[degree + 1];

	for (uint64_t i = tid; i < sig_len; i += nthreads) local_log[i] = T(0);
	__syncthreads();

	const T* prev = path + step * dimension;
	const T* next = prev + dimension;
	for (uint64_t d = tid; d < dimension; d += nthreads)
		local_log[level_index[1] + d] = next[d] - prev[d];

	if (correction_segment == nullptr || correction_len == 0) {
		__syncthreads();
		return;
	}

	uint64_t offset = 0;
	uint64_t level_size = data_dimension;
	for (uint64_t level = 2; level <= degree; ++level) {
		level_size *= data_dimension;
		if (offset + level_size > correction_len) break;
		for (uint64_t word_idx = tid; word_idx < level_size; word_idx += nthreads) {
			const T value = correction_segment[offset + word_idx];
			if (value == T(0)) continue;
			uint64_t tmp = word_idx, aug_word_idx = 0, pow = level_size / data_dimension;
			for (uint64_t pos = 0; pos < level; ++pos) {
				const uint64_t label = tmp / pow;
				tmp -= label * pow;
				if (pos + 1 < level) pow /= data_dimension;
				aug_word_idx = aug_word_idx * dimension + label;
			}
			local_log[level_index[level] + aug_word_idx] = value;
		}
		offset += level_size;
	}
	__syncthreads();
}

template<typename T>
__device__ void tensor_exp_block_(
	const T* local_log,
	T* out,
	T* power_prev,
	T* power_curr,
	uint64_t dimension,
	uint64_t degree,
	const uint64_t* level_index
) {
	const int tid = threadIdx.x;
	const int nthreads = blockDim.x;
	const uint64_t sig_len = level_index[degree + 1];

	for (uint64_t i = tid; i < sig_len; i += nthreads) {
		out[i] = T(0);
		power_prev[i] = local_log[i];
	}
	if (tid == 0) out[0] = T(1);
	__syncthreads();

	for (uint64_t i = level_index[1] + tid; i < sig_len; i += nthreads)
		out[i] += local_log[i];
	__syncthreads();

	for (uint64_t n = 2; n <= degree; ++n) {
		const T inv_n = T(1) / static_cast<T>(n);
		for (uint64_t target_level = n; target_level <= degree; ++target_level) {
			const uint64_t target_size = level_index[target_level + 1] - level_index[target_level];
			const uint64_t max_left = target_level - (n - 1);
			for (uint64_t idx = tid; idx < target_size; idx += nthreads) {
				T sum = T(0);
				for (uint64_t left_level = 1; left_level <= max_left; ++left_level) {
					const uint64_t right_level = target_level - left_level;
					const uint64_t right_size = level_index[right_level + 1] - level_index[right_level];
					const uint64_t left_idx = idx / right_size;
					const uint64_t right_idx = idx - left_idx * right_size;
					sum += local_log[level_index[left_level] + left_idx]
						* power_prev[level_index[right_level] + right_idx] * inv_n;
				}
				const uint64_t out_idx = level_index[target_level] + idx;
				power_curr[out_idx] = sum;
				out[out_idx] += sum;
			}
		}
		__syncthreads();
		T* tmp = power_prev; power_prev = power_curr; power_curr = tmp;
		__syncthreads();
	}
}

template<typename T>
__device__ void sig_combine_block_(T* sig1, const T* sig2, uint64_t degree, const uint64_t* level_index) {
	const int tid = threadIdx.x;
	const int nthreads = blockDim.x;
	if (tid == 0) sig1[0] = T(1);
	__syncthreads();

	for (int64_t target_level = static_cast<int64_t>(degree); target_level > 0; --target_level) {
		const uint64_t level = static_cast<uint64_t>(target_level);
		const uint64_t level_start = level_index[level];
		const uint64_t level_size = level_index[level + 1] - level_start;
		for (uint64_t idx = tid; idx < level_size; idx += nthreads) {
			T value = sig1[level_start + idx] + sig2[level_start + idx];
			for (uint64_t left_level = level - 1, right_level = 1;
				left_level > 0; --left_level, ++right_level) {
				const uint64_t right_size = level_index[right_level + 1] - level_index[right_level];
				const uint64_t left_idx = idx / right_size;
				const uint64_t right_idx = idx - left_idx * right_size;
				value += sig1[level_index[left_level] + left_idx]
					* sig2[level_index[right_level] + right_idx];
			}
			sig1[level_start + idx] = value;
		}
		__syncthreads();
	}
}
