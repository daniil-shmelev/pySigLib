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

#include <cstdint>

template<typename T>
__device__ void branched_hopf_convolution_block_(
	const T* X,
	const T* Y,
	T* out,
	uint32_t total_len,
	const uint32_t* s_coprod_data,
	const uint32_t* s_coprod_off,
	uint32_t tid
) {
	const uint32_t num_trees = total_len - 1;
	if (tid == 0) out[0] = X[0] * Y[0];
	for (uint32_t tree = tid; tree < num_trees; tree += blockDim.x) {
		const uint32_t fi = tree + 1;
		T val = X[fi] * Y[0] + X[0] * Y[fi];
		uint32_t pos = s_coprod_off[tree];
		const uint32_t pend = s_coprod_off[tree + 1];
		while (pos < pend) {
			const uint32_t nf = s_coprod_data[pos++];
			T term = Y[s_coprod_data[pos++]];
			#pragma unroll 4
			for (uint32_t j = 0; j < nf; ++j)
				term *= X[s_coprod_data[pos++]];
			val += term;
		}
		out[fi] = val;
	}
	__syncthreads();
}

template<typename T>
__device__ void branched_infinitesimal_convolution_block_(
	const T* X,
	const T* Y,
	T* out,
	uint32_t total_len,
	const uint32_t* s_coprod_data,
	const uint32_t* s_coprod_off,
	uint32_t tid
) {
	const uint32_t num_trees = total_len - 1;
	if (tid == 0) out[0] = X[0] * Y[0];
	for (uint32_t tree = tid; tree < num_trees; tree += blockDim.x) {
		const uint32_t fi = tree + 1;
		T val = X[fi] * Y[0] + X[0] * Y[fi];
		uint32_t pos = s_coprod_off[tree];
		const uint32_t pend = s_coprod_off[tree + 1];
		while (pos < pend) {
			const uint32_t nf = s_coprod_data[pos++];
			const uint32_t trunk = s_coprod_data[pos++];
			// Y is the infinitesimal character; evaluate Y * X.
			if (nf == 1)
				val += Y[s_coprod_data[pos]] * X[trunk];
			pos += nf;
		}
		out[fi] = val;
	}
	__syncthreads();
}

template<typename T>
__device__ void add_correction_block_(
	T* out,
	int dim,
	int data_dim,
	const T* correction,
	uint64_t correction_len,
	const uint32_t* chain_index_offsets,
	const uint32_t* chain_indices,
	int max_nodes,
	uint32_t tid
) {
	if (correction == nullptr || correction_len == 0)
		return;

	uint64_t offset = 0;
	uint64_t level_size = static_cast<uint64_t>(data_dim);
	for (int level = 2; level <= max_nodes; ++level) {
		level_size *= static_cast<uint64_t>(data_dim);
		if (offset + level_size > correction_len)
			break;

		for (uint64_t word = tid; word < level_size; word += blockDim.x) {
			const T value = correction[offset + word];
			if (value == T(0))
				continue;

			uint64_t tmp = word;
			uint64_t aug_word = 0;
			uint64_t pow = level_size / static_cast<uint64_t>(data_dim);
			for (int pos = 0; pos < level; ++pos) {
				const uint64_t label = tmp / pow;
				tmp -= label * pow;
				if (pos + 1 < level)
					pow /= static_cast<uint64_t>(data_dim);

				aug_word = aug_word * static_cast<uint64_t>(dim) + label;
			}

			const uint32_t flat = chain_indices[chain_index_offsets[level] + aug_word];
			if (flat != 0)
				out[flat] += value;
		}
		offset += level_size;
	}
	__syncthreads();
}

template<typename T>
__device__ void linear_branched_sig_block_(
	const T* inc,
	T* out,
	int dim,
	uint32_t total_len,
	const uint8_t* labels_data,
	const uint32_t* labels_offsets,
	const T* inv_factorial,
	uint32_t tid
) {
	const uint32_t num_trees = total_len - 1;
	if (tid == 0) out[0] = T(1);
	for (uint32_t tree = tid; tree < num_trees; tree += blockDim.x) {
		T prod = T(1);
		const uint32_t lstart = labels_offsets[tree];
		const uint32_t lend = labels_offsets[tree + 1];
		#pragma unroll 8
		for (uint32_t j = lstart; j < lend; ++j)
			prod *= inc[labels_data[j]];
		out[tree + 1] = prod * inv_factorial[tree];
	}
	__syncthreads();
}

template<typename T>
__device__ void local_branched_sig_block_(
	const T* inc,
	T* out,
	T* local_log,
	T* power,
	T* next_power,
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
	if (correction_len == 0) {
		linear_branched_sig_block_(inc, out, dim, total_len, labels_data, labels_offsets, inv_factorial, tid);
		return;
	}

	if (max_nodes <= 2) {
		linear_branched_sig_block_(inc, out, dim, total_len, labels_data, labels_offsets, inv_factorial, tid);
		add_correction_block_(out, dim, data_dim, correction, correction_len,
			chain_index_offsets, chain_indices, max_nodes, tid);
		return;
	}

	for (uint32_t i = tid; i < total_len; i += blockDim.x)
		local_log[i] = T(0);
	__syncthreads();
	for (uint32_t d = tid; d < static_cast<uint32_t>(dim); d += blockDim.x)
		local_log[s_order_idx[1] + d + 1] = inc[d];
	__syncthreads();
	add_correction_block_(local_log, dim, data_dim, correction, correction_len,
		chain_index_offsets, chain_indices, max_nodes, tid);

	for (uint32_t i = tid; i < total_len; i += blockDim.x) {
		out[i] = T(0);
		power[i] = local_log[i];
	}
	if (tid == 0) out[0] = T(1);
	__syncthreads();

	T inv_k_factorial = T(1);
	T* cur_power = power;
	T* cur_next = next_power;
	for (int k = 1; k <= max_nodes; ++k) {
		inv_k_factorial /= static_cast<T>(k);
		for (uint32_t i = tid; i < total_len; i += blockDim.x)
			out[i] += inv_k_factorial * cur_power[i];
		__syncthreads();

		if (k < max_nodes) {
			branched_infinitesimal_convolution_block_(cur_power, local_log, cur_next,
				total_len, s_coprod_data, s_coprod_off, tid);
			T* tmp = cur_power;
			cur_power = cur_next;
			cur_next = tmp;
		}
	}
}
