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
#include "common/cu_atomic.h"
#include "cache_lifecycle/cu_branched_log_sig_cache.h"
#include "cache_lifecycle/cu_log_sig_cache.h"
#include "common/cu_macros.h"
#include "common/cu_utils.h"
#include "../../shared/preparation/branched_sig/branched_sig_cache.h"
#include "../../shared/preparation/branched_sig/branched_log_plan.h"
#include "../../shared/trees/basis_counts.h"

#include <cstdint>
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

template<typename T, BranchedLogSigMethod Method, bool Planar, bool use_shared_scratch>
__global__ __launch_bounds__(use_shared_scratch ? 1024 : 256)
void branched_sig_to_log_sig_horner_ker(
	const T* __restrict__ bsig,
	T* __restrict__ out,
	uint32_t total_len,
	uint32_t product_count,
	const uint32_t* __restrict__ g_product_offsets,
	const uint32_t* __restrict__ g_product_factors,
	const uint32_t* __restrict__ g_coproduct_offsets,
	const uint32_t* __restrict__ g_coproduct_pairs,
	const uint32_t* __restrict__ g_flat_to_product,
	int max_nodes,
	bool scalar_term,
	const uint32_t* __restrict__ g_lyndon_idx,
	uint32_t compact_len,
	const int* __restrict__ g_sparse_vals,
	const uint32_t* __restrict__ g_sparse_cols,
	const uint32_t* __restrict__ g_sparse_row_ptr,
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
	const uint64_t input_stride = scalar_term ? total_len : total_len - 1;
	const uint64_t output_stride = Method == BranchedLogSigMethod::Expanded ? input_stride : compact_len;

	extern __shared__ char smem[];
	T* h = use_shared_scratch
		? reinterpret_cast<T*>(smem)
		: workspace + local_batch_idx * workspace_stride;
	T* h_products = h + total_len;
	T* horner_current = h_products + product_count;
	T* horner_next = horner_current + product_count;
	for (uint32_t i = tid; i < total_len; i += blockDim.x) {
		h[i] = T(0);
	}
	for (uint32_t i = tid; i < product_count; i += blockDim.x) {
		h_products[i] = T(0);
		horner_current[i] = T(0);
		horner_next[i] = T(0);
	}
	__syncthreads();

	const T* src = bsig + static_cast<uint64_t>(batch_idx) * input_stride;
	T* dst = out + static_cast<uint64_t>(batch_idx) * output_stride;
	for (uint32_t i = tid; i < num_trees; i += blockDim.x) {
		const T v = scalar_term ? src[i + 1] : src[i];
		h[i + 1] = v;
	}
	__syncthreads();

	for (uint32_t product = tid + 1; product < product_count; product += blockDim.x) {
		T val;
		if constexpr (Planar) {
			val = h[product];
		} else {
			val = T(1);
			const uint32_t start = g_product_offsets[product];
			const uint32_t end = g_product_offsets[product + 1];
			for (uint32_t pos = start; pos < end; ++pos)
				val *= h[g_product_factors[pos]];
		}
		h_products[product] = val;
		if (max_nodes > 1)
			horner_current[product] = val / T(max_nodes);
	}
	__syncthreads();

	T* cur = horner_current;
	T* next = horner_next;
	for (int k = max_nodes - 1; k > 1; --k) {
		for (uint32_t product = tid; product < product_count; product += blockDim.x) {
			T val = T(0);
			const uint32_t start = g_coproduct_offsets[product];
			const uint32_t end = g_coproduct_offsets[product + 1];
			for (uint32_t pos = start; pos < end; pos += 2) {
				const uint32_t left = g_coproduct_pairs[pos];
				const uint32_t right = g_coproduct_pairs[pos + 1];
				val += cur[left] * h_products[right];
			}
			next[product] = h_products[product] / T(k) - val;
		}
		__syncthreads();

		T* tmp = cur;
		cur = next;
		next = tmp;
	}
	if (max_nodes > 1) {
		for (uint32_t i = tid + 1; i < total_len; i += blockDim.x) {
			const uint32_t product = Planar ? i : g_flat_to_product[i];
			T val = T(0);
			const uint32_t start = g_coproduct_offsets[product];
			const uint32_t end = g_coproduct_offsets[product + 1];
			for (uint32_t pos = start; pos < end; pos += 2) {
				const uint32_t left = g_coproduct_pairs[pos];
				const uint32_t right = g_coproduct_pairs[pos + 1];
				val += cur[left] * h_products[right];
			}
			h[i] -= val;
		}
		__syncthreads();
	}

	if constexpr (Method == BranchedLogSigMethod::Expanded) {
		if (scalar_term) {
			for (uint32_t i = tid; i < total_len; i += blockDim.x)
				dst[i] = h[i];
		} else {
			for (uint32_t i = tid; i < num_trees; i += blockDim.x)
				dst[i] = h[i + 1];
		}
	} else if constexpr (Method == BranchedLogSigMethod::MkwWords) {
		for (uint32_t i = tid; i < compact_len; i += blockDim.x)
			dst[i] = h[g_lyndon_idx[i]];
	} else {
		for (uint32_t i = tid; i < compact_len; i += blockDim.x)
			horner_current[i] = h[g_lyndon_idx[i]];
		__syncthreads();
		for (uint32_t i = tid; i < compact_len; i += blockDim.x) {
			T value = horner_current[i];
			const uint32_t start = g_sparse_row_ptr[i];
			const uint32_t end = g_sparse_row_ptr[i + 1];
			for (uint32_t pos = start; pos < end; ++pos)
				value += static_cast<T>(g_sparse_vals[pos])
					* horner_current[g_sparse_cols[pos]];
			dst[i] = value;
		}
	}
}

template<typename T, BranchedLogSigMethod Method, bool Planar, bool use_shared_scratch>
__global__ __launch_bounds__(use_shared_scratch ? 1024 : 256)
void branched_sig_to_log_sig_backprop_horner_ker(
	const T* __restrict__ bsig,
	const T* __restrict__ derivs,
	T* __restrict__ out,
	uint32_t total_len,
	uint32_t product_count,
	const uint32_t* __restrict__ g_product_offsets,
	const uint32_t* __restrict__ g_product_factors,
	const uint32_t* __restrict__ g_coproduct_offsets,
	const uint32_t* __restrict__ g_coproduct_pairs,
	const uint32_t* __restrict__ g_flat_to_product,
	T* __restrict__ workspace,
	uint64_t workspace_stride,
	int max_nodes,
	bool scalar_term,
	const uint32_t* __restrict__ g_lyndon_idx,
	uint32_t compact_len,
	const int* __restrict__ g_sparse_vals_t,
	const uint32_t* __restrict__ g_sparse_cols_t,
	const uint32_t* __restrict__ g_sparse_row_ptr_t,
	uint64_t batch_offset,
	uint64_t batch_chunk_size
) {
	const uint64_t local_batch_idx = cuda_batch_index();
	if (local_batch_idx >= batch_chunk_size) return;
	const uint64_t batch_idx = batch_offset + local_batch_idx;
	const uint32_t tid = threadIdx.x;
	const uint32_t num_trees = total_len - 1;
	const uint64_t input_stride = scalar_term ? total_len : total_len - 1;
	const uint64_t deriv_stride = Method == BranchedLogSigMethod::Expanded ? input_stride : compact_len;

	extern __shared__ char smem[];
	const uint64_t state_levels = max_nodes > 1
		? static_cast<uint64_t>(max_nodes - 1) : 0;
	const uint64_t states_size = state_levels * product_count;
	const uint64_t workspace_size = states_size + 2 * product_count;
	T* states = workspace + local_batch_idx * workspace_stride;
	T* d_current = states + states_size;
	T* d_next = d_current + product_count;
	T* h = use_shared_scratch
		? reinterpret_cast<T*>(smem)
		: states + workspace_size;
	T* h_products = h + total_len;
	T* d_h_products = h_products + product_count;
	T* d_h_tree = d_h_products + product_count;
	T* full_derivs = d_h_tree + total_len;

	for (uint64_t i = tid; i < workspace_size; i += blockDim.x)
		states[i] = T(0);
	for (uint32_t i = tid; i < total_len; i += blockDim.x) {
		h[i] = T(0);
		d_h_tree[i] = T(0);
		full_derivs[i] = T(0);
	}
	for (uint32_t i = tid; i < product_count; i += blockDim.x) {
		h_products[i] = T(0);
		d_h_products[i] = T(0);
	}
	__syncthreads();

	const T* src = bsig + static_cast<uint64_t>(batch_idx) * input_stride;
	const T* dsrc = derivs + static_cast<uint64_t>(batch_idx) * deriv_stride;
	T* dst = out + static_cast<uint64_t>(batch_idx) * input_stride;

	for (uint32_t i = tid; i < num_trees; i += blockDim.x) {
		const T v = scalar_term ? src[i + 1] : src[i];
		h[i + 1] = v;
	}
	if constexpr (Method == BranchedLogSigMethod::Expanded) {
		for (uint32_t i = tid; i < num_trees; i += blockDim.x)
			full_derivs[i + 1] = scalar_term ? dsrc[i + 1] : dsrc[i];
	} else if constexpr (Method == BranchedLogSigMethod::MkwWords) {
		for (uint32_t i = tid; i < compact_len; i += blockDim.x)
			full_derivs[g_lyndon_idx[i]] = dsrc[i];
	} else {
		for (uint32_t i = tid; i < compact_len; i += blockDim.x) {
			T value = dsrc[i];
			const uint32_t start = g_sparse_row_ptr_t[i];
			const uint32_t end = g_sparse_row_ptr_t[i + 1];
			for (uint32_t pos = start; pos < end; ++pos)
				value += static_cast<T>(g_sparse_vals_t[pos])
					* dsrc[g_sparse_cols_t[pos]];
			full_derivs[g_lyndon_idx[i]] = value;
		}
	}
	__syncthreads();

	for (uint32_t product = tid + 1; product < product_count; product += blockDim.x) {
		T val;
		if constexpr (Planar) {
			val = h[product];
		} else {
			val = T(1);
			const uint32_t start = g_product_offsets[product];
			const uint32_t end = g_product_offsets[product + 1];
			for (uint32_t pos = start; pos < end; ++pos)
				val *= h[g_product_factors[pos]];
		}
		h_products[product] = val;
	}
	for (uint32_t i = tid + 1; i < total_len; i += blockDim.x)
		d_h_tree[i] = full_derivs[i];
	__syncthreads();

	if (max_nodes <= 1) {
		if (scalar_term) {
			for (uint32_t i = tid; i < total_len; i += blockDim.x)
				dst[i] = d_h_tree[i];
		} else {
			for (uint32_t i = tid; i < num_trees; i += blockDim.x)
				dst[i] = d_h_tree[i + 1];
		}
		return;
	}

	T* last = states + static_cast<uint64_t>(max_nodes - 2) * product_count;
	for (uint32_t product = tid; product < product_count; product += blockDim.x)
		last[product] = h_products[product] / T(max_nodes);
	__syncthreads();

	for (int k = max_nodes - 1; k > 1; --k) {
		T* current = states + static_cast<uint64_t>(k - 2) * product_count;
		const T* next = current + product_count;
		for (uint32_t product = tid; product < product_count; product += blockDim.x) {
			T val = T(0);
			const uint32_t start = g_coproduct_offsets[product];
			const uint32_t end = g_coproduct_offsets[product + 1];
			for (uint32_t pos = start; pos < end; pos += 2) {
				const uint32_t left = g_coproduct_pairs[pos];
				const uint32_t right = g_coproduct_pairs[pos + 1];
				val += next[left] * h_products[right];
			}
			current[product] = h_products[product] / T(k) - val;
		}
		__syncthreads();
	}

	const T* b2 = states;
	for (uint32_t i = tid + 1; i < total_len; i += blockDim.x) {
		const T d = full_derivs[i];
		const uint32_t product = Planar ? i : g_flat_to_product[i];
		const uint32_t start = g_coproduct_offsets[product];
		const uint32_t end = g_coproduct_offsets[product + 1];
		for (uint32_t pos = start; pos < end; pos += 2) {
			const uint32_t left = g_coproduct_pairs[pos];
			const uint32_t right = g_coproduct_pairs[pos + 1];
			myAtomicAdd(&d_current[left], -d * h_products[right]);
			myAtomicAdd(&d_h_products[right], -d * b2[left]);
		}
	}
	__syncthreads();

	for (int k = 2; k < max_nodes; ++k) {
		const T* next_state = states + static_cast<uint64_t>(k - 1) * product_count;
		for (uint32_t product = tid; product < product_count; product += blockDim.x) {
			const T d = d_current[product];
			myAtomicAdd(&d_h_products[product], d / T(k));
			const uint32_t start = g_coproduct_offsets[product];
			const uint32_t end = g_coproduct_offsets[product + 1];
			for (uint32_t pos = start; pos < end; pos += 2) {
				const uint32_t left = g_coproduct_pairs[pos];
				const uint32_t right = g_coproduct_pairs[pos + 1];
				myAtomicAdd(&d_next[left], -d * h_products[right]);
				myAtomicAdd(&d_h_products[right], -d * next_state[left]);
			}
		}
		__syncthreads();
		T* tmp = d_current;
		d_current = d_next;
		d_next = tmp;
		for (uint32_t product = tid; product < product_count; product += blockDim.x)
			d_next[product] = T(0);
		__syncthreads();
	}

	for (uint32_t product = tid + 1; product < product_count; product += blockDim.x)
		d_h_products[product] += d_current[product] / T(max_nodes);
	__syncthreads();

	if constexpr (Planar) {
		for (uint32_t product = tid + 1; product < product_count; product += blockDim.x)
			d_h_tree[product] += d_h_products[product];
	} else {
		for (uint32_t product = tid + 1; product < product_count; product += blockDim.x) {
			const T d = d_h_products[product];
			if (d == T(0))
				continue;
			const uint32_t start = g_product_offsets[product];
			const uint32_t end = g_product_offsets[product + 1];
			for (uint32_t pos = start; pos < end; ++pos) {
				T partial = d;
				for (uint32_t other = start; other < end; ++other) {
					if (other != pos)
						partial *= h[g_product_factors[other]];
				}
				myAtomicAdd(&d_h_tree[g_product_factors[pos]], partial);
			}
		}
	}
	__syncthreads();
	if (tid == 0) d_h_tree[0] = T(0);
	__syncthreads();

	if (scalar_term) {
		for (uint32_t i = tid; i < total_len; i += blockDim.x)
			dst[i] = d_h_tree[i];
	} else {
		for (uint32_t i = tid; i < num_trees; i += blockDim.x)
			dst[i] = d_h_tree[i + 1];
	}
}

template<typename T, BranchedLogSigMethod Method, bool Planar>
static void branched_sig_to_log_sig_cuda_method_(
	const T* bsig,
	T* out,
	uint64_t batch_size,
	const BranchedLogHornerPlanGPU& plan,
	const CuMkwBasisGpuCache* basis,
	bool scalar_term
) {
	const uint32_t compact_len = basis == nullptr ? 0 : basis->compact_length;
	if (batch_size == 0 || (Method != BranchedLogSigMethod::Expanded && compact_len == 0))
		return;
	const uint32_t work_items = std::max(
		std::max(plan.num_trees, plan.product_count), compact_len);
	unsigned int block = static_cast<unsigned int>((work_items + 31u) & ~31u);
	if (block < 32) block = 32;
	if (block > 1024) block = 1024;

	const size_t scratch_elements = checked_cuda_size_add(
		static_cast<size_t>(plan.total_length),
		checked_cuda_size_mul(
			3, static_cast<size_t>(plan.product_count),
			"CUDA branched log sig"),
		"CUDA branched log sig");
	const size_t smem = checked_cuda_size_mul(
		scratch_elements, sizeof(T), "CUDA branched log sig");
	const bool use_shared_scratch = try_configure_dynamic_smem(
		branched_sig_to_log_sig_horner_ker<T, Method, Planar, true>, smem);
	std::unique_ptr<CudaBatchWorkspace<T>> workspace;
	if (!use_shared_scratch) {
		workspace = std::make_unique<CudaBatchWorkspace<T>>(
			batch_size, scratch_elements,
			"CUDA branched log sig global workspace");
	}
	const uint64_t max_chunk_size = use_shared_scratch
		? CUDA_BATCH_GRID_CAPACITY : workspace->capacity();
	const cudaStream_t stream = cusig_active_stream();
	for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
		const auto batch_chunk = make_cuda_batch_grid_chunk(
			1, batch_size, batch_offset, max_chunk_size);
		if (use_shared_scratch) {
			branched_sig_to_log_sig_horner_ker<T, Method, Planar, true>
				<<<batch_chunk.grid, block, smem, stream>>>(
				bsig, out, plan.total_length, plan.product_count,
				plan.d_product_offsets, plan.d_product_factors,
				plan.d_coproduct_offsets, plan.d_coproduct_pairs,
				plan.d_flat_to_product, plan.max_nodes, scalar_term,
				basis == nullptr ? nullptr : basis->d_lyndon_idx.get(), compact_len,
				basis == nullptr ? nullptr : basis->d_sparse_vals.get(),
				basis == nullptr ? nullptr : basis->d_sparse_cols.get(),
				basis == nullptr ? nullptr : basis->d_sparse_row_ptr.get(),
				nullptr, 0, batch_chunk.offset, batch_chunk.size);
		} else {
			branched_sig_to_log_sig_horner_ker<T, Method, Planar, false>
				<<<batch_chunk.grid, std::min(block, 256u), 0, stream>>>(
				bsig, out, plan.total_length, plan.product_count,
				plan.d_product_offsets, plan.d_product_factors,
				plan.d_coproduct_offsets, plan.d_coproduct_pairs,
				plan.d_flat_to_product, plan.max_nodes, scalar_term,
				basis == nullptr ? nullptr : basis->d_lyndon_idx.get(), compact_len,
				basis == nullptr ? nullptr : basis->d_sparse_vals.get(),
				basis == nullptr ? nullptr : basis->d_sparse_cols.get(),
				basis == nullptr ? nullptr : basis->d_sparse_row_ptr.get(),
				workspace->get(), scratch_elements,
				batch_chunk.offset, batch_chunk.size);
		}
		batch_offset += batch_chunk.size;
	}
	check_cuda_kernel_launch();
}

template<typename T>
void branched_sig_to_log_sig_cuda_(
	const T* bsig,
	T* out,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t max_nodes,
	BranchedLogSigMethod method,
	bool planar,
	bool scalar_term
) {
	if (method == BranchedLogSigMethod::DirectBCH)
		throw std::invalid_argument(
			"method=3 is not supported in branched_sig_to_log_sig; use branched_log_sig instead");
	if (method != BranchedLogSigMethod::Expanded && !planar)
		throw std::invalid_argument(
			"compressed branched log signatures require planar=True");
	const auto& plan = get_branched_log_horner_plan_gpu_(
		dimension, max_nodes, planar);
	if (method == BranchedLogSigMethod::Expanded) {
		if (planar)
			branched_sig_to_log_sig_cuda_method_<T, BranchedLogSigMethod::Expanded, true>(
				bsig, out, batch_size, plan, nullptr, scalar_term);
		else
			branched_sig_to_log_sig_cuda_method_<T, BranchedLogSigMethod::Expanded, false>(
				bsig, out, batch_size, plan, nullptr, scalar_term);
		return;
	}
	const auto& basis = get_cuda_mkw_basis_gpu_cache_(
		dimension, max_nodes, method);
	if (method == BranchedLogSigMethod::MkwWords)
		branched_sig_to_log_sig_cuda_method_<T, BranchedLogSigMethod::MkwWords, true>(
			bsig, out, batch_size, plan, &basis, scalar_term);
	else
		branched_sig_to_log_sig_cuda_method_<T, BranchedLogSigMethod::MkwBasis, true>(
			bsig, out, batch_size, plan, &basis, scalar_term);
}

template<typename T, BranchedLogSigMethod Method, bool Planar>
static void branched_sig_to_log_sig_backprop_cuda_method_(
	const T* bsig,
	const T* derivs,
	T* out,
	uint64_t batch_size,
	const BranchedLogHornerPlanGPU& plan,
	const CuMkwBasisGpuCache* basis,
	bool scalar_term
) {
	const uint32_t compact_len = basis == nullptr ? 0 : basis->compact_length;
	if (batch_size == 0)
		return;
	const cudaStream_t stream = cusig_active_stream();
	if (Method != BranchedLogSigMethod::Expanded && compact_len == 0) {
		const uint64_t input_stride = scalar_term
			? plan.total_length : plan.total_length - 1;
		if (input_stride != 0) {
			CUDA_CHECK(cudaMemsetAsync(
				out, 0, batch_size * input_stride * sizeof(T), stream));
			check_cuda_kernel_launch();
		}
		return;
	}
	const uint32_t work_items = std::max(
		std::max(plan.num_trees, plan.product_count), compact_len);
	unsigned int block = static_cast<unsigned int>((work_items + 31u) & ~31u);
	if (block < 32) block = 32;
	if (block > 1024) block = 1024;

	const uint64_t state_levels = plan.max_nodes > 1
		? static_cast<uint64_t>(plan.max_nodes - 1) : 0;
	const uint64_t workspace_levels = state_levels + 2;
	const uint64_t persistent_elements = checked_branched_mul_(
		workspace_levels,
		plan.product_count,
		"CUDA branched log sig backprop workspace size overflow");
	const size_t scratch_elements = checked_cuda_size_add(
		checked_cuda_size_mul(
			2, static_cast<size_t>(plan.product_count),
			"CUDA branched log sig backprop"),
		checked_cuda_size_mul(
			3, static_cast<size_t>(plan.total_length),
			"CUDA branched log sig backprop"),
		"CUDA branched log sig backprop");
	const size_t smem = checked_cuda_size_mul(
		scratch_elements, sizeof(T), "CUDA branched log sig backprop");
	const bool use_shared_scratch = try_configure_dynamic_smem(
		branched_sig_to_log_sig_backprop_horner_ker<
			T, Method, Planar, true>, smem);
	const size_t workspace_stride = checked_cuda_size_add(
		static_cast<size_t>(persistent_elements),
		use_shared_scratch ? size_t(0) : scratch_elements,
		"CUDA branched log sig backprop");
	CudaBatchWorkspace<T> workspace(
		batch_size, workspace_stride,
		"CUDA branched log sig backprop workspace");
	for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
		const auto batch_chunk = make_cuda_batch_grid_chunk(
			1, batch_size, batch_offset, workspace.capacity());
		if (use_shared_scratch) {
			branched_sig_to_log_sig_backprop_horner_ker<
				T, Method, Planar, true><<<batch_chunk.grid, block, smem, stream>>>(
				bsig, derivs, out, plan.total_length, plan.product_count,
				plan.d_product_offsets, plan.d_product_factors,
				plan.d_coproduct_offsets, plan.d_coproduct_pairs,
				plan.d_flat_to_product, workspace.get(), workspace_stride,
				plan.max_nodes, scalar_term,
				basis == nullptr ? nullptr : basis->d_lyndon_idx.get(), compact_len,
				basis == nullptr ? nullptr : basis->d_sparse_vals_t.get(),
				basis == nullptr ? nullptr : basis->d_sparse_cols_t.get(),
				basis == nullptr ? nullptr : basis->d_sparse_row_ptr_t.get(),
				batch_chunk.offset, batch_chunk.size);
		} else {
			branched_sig_to_log_sig_backprop_horner_ker<
				T, Method, Planar, false><<<
					batch_chunk.grid, std::min(block, 256u), 0, stream>>>(
				bsig, derivs, out, plan.total_length, plan.product_count,
				plan.d_product_offsets, plan.d_product_factors,
				plan.d_coproduct_offsets, plan.d_coproduct_pairs,
				plan.d_flat_to_product, workspace.get(), workspace_stride,
				plan.max_nodes, scalar_term,
				basis == nullptr ? nullptr : basis->d_lyndon_idx.get(), compact_len,
				basis == nullptr ? nullptr : basis->d_sparse_vals_t.get(),
				basis == nullptr ? nullptr : basis->d_sparse_cols_t.get(),
				basis == nullptr ? nullptr : basis->d_sparse_row_ptr_t.get(),
				batch_chunk.offset, batch_chunk.size);
		}
		batch_offset += batch_chunk.size;
	}
	check_cuda_kernel_launch();
}

template<typename T>
void branched_sig_to_log_sig_backprop_cuda_(
	const T* bsig,
	const T* derivs,
	T* out,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t max_nodes,
	BranchedLogSigMethod method,
	bool planar,
	bool scalar_term
) {
	if (method == BranchedLogSigMethod::DirectBCH)
		throw std::invalid_argument(
			"method=3 is not supported in branched_sig_to_log_sig_backprop");
	if (method != BranchedLogSigMethod::Expanded && !planar)
		throw std::invalid_argument(
			"compressed branched log signatures require planar=True");
	const auto& plan = get_branched_log_horner_plan_gpu_(
		dimension, max_nodes, planar);
	if (method == BranchedLogSigMethod::Expanded) {
		if (planar)
			branched_sig_to_log_sig_backprop_cuda_method_<T, BranchedLogSigMethod::Expanded, true>(
				bsig, derivs, out, batch_size, plan, nullptr, scalar_term);
		else
			branched_sig_to_log_sig_backprop_cuda_method_<T, BranchedLogSigMethod::Expanded, false>(
				bsig, derivs, out, batch_size, plan, nullptr, scalar_term);
		return;
	}
	const auto& basis = get_cuda_mkw_basis_gpu_cache_(
		dimension, max_nodes, method);
	if (method == BranchedLogSigMethod::MkwWords)
		branched_sig_to_log_sig_backprop_cuda_method_<T, BranchedLogSigMethod::MkwWords, true>(
			bsig, derivs, out, batch_size, plan, &basis, scalar_term);
	else
		branched_sig_to_log_sig_backprop_cuda_method_<T, BranchedLogSigMethod::MkwBasis, true>(
			bsig, derivs, out, batch_size, plan, &basis, scalar_term);
}

extern "C" {

	CUSIG_API int branched_sig_to_log_sig_cuda_f(const float* bsig, float* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, int method, bool planar, bool scalar_term) noexcept {
		CUDA_SAFE_CALL(branched_sig_to_log_sig_cuda_<float>(bsig, out, batch_size, dimension, max_nodes, parse_branched_log_sig_method(method), planar, scalar_term));
	}

	CUSIG_API int branched_sig_to_log_sig_cuda_d(const double* bsig, double* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, int method, bool planar, bool scalar_term) noexcept {
		CUDA_SAFE_CALL(branched_sig_to_log_sig_cuda_<double>(bsig, out, batch_size, dimension, max_nodes, parse_branched_log_sig_method(method), planar, scalar_term));
	}

	CUSIG_API int branched_sig_to_log_sig_backprop_cuda_f(const float* bsig, const float* derivs, float* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, int method, bool planar, bool scalar_term) noexcept {
		CUDA_SAFE_CALL(branched_sig_to_log_sig_backprop_cuda_<float>(bsig, derivs, out, batch_size, dimension, max_nodes, parse_branched_log_sig_method(method), planar, scalar_term));
	}

	CUSIG_API int branched_sig_to_log_sig_backprop_cuda_d(const double* bsig, const double* derivs, double* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, int method, bool planar, bool scalar_term) noexcept {
		CUDA_SAFE_CALL(branched_sig_to_log_sig_backprop_cuda_<double>(bsig, derivs, out, batch_size, dimension, max_nodes, parse_branched_log_sig_method(method), planar, scalar_term));
	}

}
