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
#include "log_sig/cu_log_sig_combine.h"
#include "common/cu_macros.h"
#include "common/cu_path_reduction.h"
#include "common/cu_utils.h"
#include "cache_lifecycle/cu_workspace_pool.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <type_traits>

// Per-device type-erased workspace shared across float/double calls.
static DeviceWorkspacePool<GrowableCudaBuf> s_bp_workspaces;

template<typename Function>
void dispatch_commutator_view_(
	const CUDACommutatorView& view, Function&& function
) {
	if (view.balanced())
		function.template operator()<true>();
	else
		function.template operator()<false>();
}

template<typename T>
__device__ __forceinline__ T evaluate_commutator_row_(
	CUDACommutatorView commutator,
	const T* v1,
	const T* v2,
	uint32_t row
) {
	T sum = T(0);
	for (uint32_t index = commutator.ptr[row];
		index < commutator.ptr[row + 1]; ++index) {
		const uint32_t i = commutator.i[index];
		const uint32_t j = commutator.j[index];
		sum += T(commutator.value[index])
			* (v1[i] * v2[j] - v1[j] * v2[i]);
	}
	return sum;
}

template<typename T>
__device__ __forceinline__ T evaluate_linear_commutator_row_(
	CUDACommutatorView linear_forward,
	CUDACommutatorView commutator,
	const T* v1, const T* v2,
	uint64_t node, uint64_t k, uint64_t row, uint64_t m
) {
	if (!linear_forward.ptr)
		return evaluate_commutator_row_(commutator, v1, v2, row);
	const uint64_t offset = node * m + k;
	T sum = T(0);
	for (uint32_t q = linear_forward.ptr[offset];
		q < linear_forward.ptr[offset + 1]; ++q)
		sum += T(linear_forward.value[q])
			* v1[linear_forward.i[q]] * v2[linear_forward.j[q]];
	return sum;
}

template<
	typename T,
	bool use_balanced_rows,
	bool use_shared_operands,
	bool use_linear_forward = false
>
__device__ __forceinline__ void evaluate_bch_nodes_(
	T* memo,
	T* out,
	char* shared,
	const BchOperation* operations,
	const BchRange* ranges,
	uint32_t operation_count,
	CUDACommutatorView commutator,
	uint64_t m,
	CUDACommutatorView linear_forward = {}
) {
	T* shared_left = reinterpret_cast<T*>(shared);
	T* shared_right = shared_left + m;
	for (uint32_t operation_index = 0;
		operation_index < operation_count; ++operation_index) {
		const uint32_t node = operation_index + 2;
		const BchOperation operation = operations[operation_index];
		const BchRange range = ranges[operation_index];
		T* result = memo + node * m;
		const T* left = memo + operation.left * m;
		const T* right = memo + operation.right * m;
		if constexpr (use_shared_operands) {
			for (uint32_t k = threadIdx.x; k < m; k += blockDim.x) {
				shared_left[k] = left[k];
				shared_right[k] = right[k];
			}
			__syncthreads();
			left = shared_left;
			right = shared_right;
		}

		const T coefficient = T(operation.coefficient);
		for (uint32_t row = threadIdx.x;
			row < range.begin; row += blockDim.x)
			result[commutator.output<use_balanced_rows>(row)] = T(0);
		for (uint32_t row = range.begin + threadIdx.x;
			row < range.end; row += blockDim.x) {
			const uint32_t k = commutator.output<use_balanced_rows>(row);
			T value;
			if constexpr (use_linear_forward)
				value = evaluate_linear_commutator_row_(
					linear_forward, commutator, left, right, node, k, row, m);
			else
				value = evaluate_commutator_row_(commutator, left, right, row);
			result[k] = value;
			if (coefficient != T(0))
				out[k] += coefficient * value;
		}
		for (uint32_t row = range.end + threadIdx.x;
			row < m; row += blockDim.x)
			result[commutator.output<use_balanced_rows>(row)] = T(0);
		__syncthreads();
	}
}

template<typename T>
struct PathIncrement_ {
	uint32_t dimension;
	uint32_t size;

	__device__ void operator()(
		const T* left, const T* right, T* out
	) const {
		for (uint32_t k = threadIdx.x; k < size; k += blockDim.x)
			out[k] = k < dimension ? right[k] - left[k] : T(0);
	}
};

template<typename T, bool use_balanced_rows, bool use_shared_operands,
	bool use_linear_forward = false>
struct BchCombine_ {
	const BchOperation* operations;
	const BchRange* ranges;
	uint32_t operation_count;
	CUDACommutatorView commutator;
	uint32_t m;
	CUDACommutatorView linear_forward = {};

	__device__ void operator()(
		const T* left, const T* right, T* out, T* memo, char* shared
	) const {
		for (uint32_t k = threadIdx.x; k < m; k += blockDim.x) {
			const T left_value = left[k];
			const T right_value = right[k];
			memo[k] = left_value;
			memo[m + k] = right_value;
			out[k] = left_value + right_value;
		}
		__syncthreads();
		evaluate_bch_nodes_<T, use_balanced_rows, use_shared_operands, use_linear_forward>(
			memo, out, shared, operations, ranges, operation_count,
			commutator, m, linear_forward);
	}
};
void release_log_sig_combine_state() {
	s_bp_workspaces.release();
}

// =========================================================================
// CUDA kernel: one block per batch element, threads cooperate on lie_bracket
// =========================================================================

template<typename T, bool use_balanced_rows, bool use_shared_operands>
__global__ void batch_log_sig_combine_kernel_(
	const T* __restrict__ log_sig1,
	const T* __restrict__ log_sig2,
	T* __restrict__ out,
	T* __restrict__ memo,
	const BchOperation* __restrict__ operations,
	const BchRange* __restrict__ ranges,
	uint32_t operation_count,
	CUDACommutatorView commutator,
	uint32_t m, uint32_t m2
) {
	const uint64_t batch_idx = blockIdx.x;
	extern __shared__ char smem[];
	const T* ls1 = log_sig1 + batch_idx * m;
	const T* ls2 = log_sig2 + batch_idx * m;
	T* o = out + batch_idx * m;
	T* my_memo = memo + batch_idx * m2 * m;
	BchCombine_<T, use_balanced_rows, use_shared_operands>{
		operations, ranges, operation_count, commutator, m
	}(ls1, ls2, o, my_memo, smem);
}

// Degree < 2 special case: output = ls1 + ls2
template<typename T>
__global__ void batch_log_sig_add_kernel_(
	const T* __restrict__ log_sig1,
	const T* __restrict__ log_sig2,
	T* __restrict__ out,
	uint64_t m
) {
	for (uint64_t idx = blockIdx.x * static_cast<uint64_t>(blockDim.x)
		+ threadIdx.x; idx < m;
		idx += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
		out[idx] = log_sig1[idx] + log_sig2[idx];
	}
}

// =========================================================================
// Host-side launcher
// =========================================================================

template<typename T>
void log_sig_combine_cuda_(
	const T* log_sig1, const T* log_sig2, T* out,
	uint64_t batch_size, uint64_t dimension, uint64_t degree
) {
	if (dimension == 0) throw std::invalid_argument("log_sig_combine_cuda received dimension 0");
	if (degree == 0) throw std::invalid_argument("log_sig_combine_cuda received degree 0");

	const CUDABchCache& cache = get_cuda_bch_cache_(dimension, degree);
	if (batch_size == 0)
		return;
	uint64_t m = cache.m;
	uint64_t m2 = cache.m2;

	const cudaStream_t stream = cusig_active_stream();
	if (degree < 2) {
		uint64_t total = batch_size * m;
		unsigned int threads = 256;
		unsigned int blocks = make_cuda_1d_grid(total, threads);
		batch_log_sig_add_kernel_<T><<<blocks, threads, 0, stream>>>(log_sig1, log_sig2, out, total);
		check_cuda_kernel_launch();
		return;
	}

	// Determine chunk size based on available GPU memory
	uint64_t memo_per_batch = m2 * m;
	const size_t memo_row_bytes = checked_cuda_size_mul(
		memo_per_batch, sizeof(T), "log_sig_combine_cuda");
	size_t free_mem = 0, total_mem = 0;
	CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));

	// Use at most half of free memory for memo
	uint64_t max_batch = (free_mem / 2) / memo_row_bytes;
	if (max_batch < 1) max_batch = 1;
	uint64_t chunk_size = std::min(
		std::min(batch_size, max_batch), CUDA_GRID_X_LIMIT);

	StreamCudaBuf<T> d_memo(checked_cuda_size_mul(
		chunk_size, memo_row_bytes, "log_sig_combine_cuda"), stream);

	unsigned int threads = static_cast<unsigned int>(std::min(static_cast<uint64_t>(256), m));
	threads = ((threads + 31) / 32) * 32;
	if (threads < 32) threads = 32;

	// Decide whether shared memory kernel fits (2 vectors of size m)
	size_t shared_size = 2 * m * sizeof(T);
	bool use_shmem = (shared_size <= CUDA_BASE_DYNAMIC_SMEM);
	const CUDACommutatorView commutator = cache.dense_commutator_view();
	dispatch_commutator_view_(commutator, [&]<bool use_balanced_rows>() {
		for (uint64_t offset = 0; offset < batch_size; offset += chunk_size) {
			const uint64_t current_batch = std::min(
				chunk_size, batch_size - offset);
			const auto launch = [&]<bool use_shared_operands>() {
				batch_log_sig_combine_kernel_<
					T, use_balanced_rows, use_shared_operands><<<
					static_cast<unsigned int>(current_batch), threads,
					use_shared_operands ? shared_size : 0, stream>>>(
					log_sig1 + offset * m, log_sig2 + offset * m,
					out + offset * m, d_memo.get(),
					cache.d_bch_operations,
					cache.d_bch_ranges,
					static_cast<uint32_t>(cache.m2 - 2),
					commutator, m, m2);
			};
			if (use_shmem)
				launch.template operator()<true>();
			else
				launch.template operator()<false>();
			check_cuda_kernel_launch();
		}
	});
}

// =========================================================================
// CUDA backward kernels for log_sig_combine
// =========================================================================

template<typename T, bool use_shared_operands>
__global__ void batch_log_sig_combine_backprop_kernel_(
	const T* __restrict__ d_out,
	T* __restrict__ d_ls1,
	T* __restrict__ d_ls2,
	const T* __restrict__ ls1,
	const T* __restrict__ ls2,
	T* __restrict__ workspace,
	const BchOperation* __restrict__ operations,
	CUDACommutatorView commutator,
	const uint32_t* __restrict__ comm_a_ptr,
	const uint32_t* __restrict__ comm_a_k,
	const uint32_t* __restrict__ comm_a_partner,
	const int* __restrict__ comm_a_signed_c,
	uint64_t m, uint64_t m2
) {
	const uint64_t batch_idx = blockIdx.x;
	const uint64_t tid = threadIdx.x;
	const uint64_t stride = blockDim.x;

	extern __shared__ char smem[];
	T* s_v1 = reinterpret_cast<T*>(smem);
	T* s_v2 = s_v1 + m;

	const T* my_dout = d_out + batch_idx * m;
	T* my_dls1 = d_ls1 + batch_idx * m;
	T* my_dls2 = d_ls2 + batch_idx * m;
	const T* my_ls1 = ls1 + batch_idx * m;
	const T* my_ls2 = ls2 + batch_idx * m;
	// workspace: memo[m2*m] then d_memo[m2*m]
	T* memo = workspace + batch_idx * 2 * m2 * m;
	T* d_memo = memo + m2 * m;

	// Phase 1: d_ls1 = d_out, d_ls2 = d_out
	for (uint64_t k = tid; k < m; k += stride) {
		my_dls1[k] = my_dout[k];
		my_dls2[k] = my_dout[k];
	}

	if (m2 <= 2) return;

	// Phase 2: Recompute forward memo
	for (uint64_t k = tid; k < m; k += stride) {
		memo[k] = my_ls1[k];
		memo[m + k] = my_ls2[k];
	}
	__syncthreads();

	for (uint32_t operation_index = 0;
		operation_index + 2 < m2; ++operation_index) {
		const uint32_t w = operation_index + 2;
		const BchOperation operation = operations[operation_index];
		const uint32_t lf = operation.left;
		const uint32_t rf = operation.right;
		T* result = memo + w * m;

		const T* v1 = memo + lf * m;
		const T* v2 = memo + rf * m;
		if constexpr (use_shared_operands) {
			for (uint64_t k = tid; k < m; k += stride) {
				s_v1[k] = v1[k];
				s_v2[k] = v2[k];
			}
			__syncthreads();
			v1 = s_v1;
			v2 = s_v2;
		}

		for (uint64_t k = tid; k < m; k += stride) {
			result[k] = evaluate_commutator_row_(
				commutator, v1, v2, k);
		}
		__syncthreads();
	}

	// Phase 3: Initialize d_memo
	for (uint64_t k = tid; k < m; k += stride) {
		d_memo[k] = T(0);
		d_memo[m + k] = T(0);
	}
	for (uint32_t operation_index = 0;
		operation_index + 2 < m2; ++operation_index) {
		const uint32_t w = operation_index + 2;
		for (uint64_t k = tid; k < m; k += stride) {
			d_memo[w * m + k]
				= T(operations[operation_index].coefficient) * my_dout[k];
		}
	}
	__syncthreads();

	// Phase 4: Reverse BCH loop using input-grouped table
	for (uint32_t operation_index = static_cast<uint32_t>(m2 - 2);
		operation_index-- > 0;) {
		const uint32_t w = operation_index + 2;
		const BchOperation operation = operations[operation_index];
		const uint32_t lf = operation.left;
		const uint32_t rf = operation.right;
		const T* dm_w = d_memo + w * m;
		T* dm_lf = d_memo + lf * m;
		T* dm_rf = d_memo + rf * m;

		const T* v1 = memo + lf * m;
		const T* v2 = memo + rf * m;
		if constexpr (use_shared_operands) {
			for (uint64_t k = tid; k < m; k += stride) {
				s_v1[k] = v1[k];
				s_v2[k] = v2[k];
			}
			__syncthreads();
			v1 = s_v1;
			v2 = s_v2;
		}

		// Gather per input index a (no race conditions)
		for (uint64_t a = tid; a < m; a += stride) {
			T acc_dv1 = T(0);
			T acc_dv2 = T(0);
			const uint32_t start = comm_a_ptr[a];
			const uint32_t end = comm_a_ptr[a + 1];
			for (uint32_t idx = start; idx < end; ++idx) {
				const uint32_t k = comm_a_k[idx];
				const uint32_t partner = comm_a_partner[idx];
				const int sc = comm_a_signed_c[idx];
				const T dk = dm_w[k];
				acc_dv1 += T(sc) * v2[partner] * dk;
				acc_dv2 -= T(sc) * v1[partner] * dk;
			}
			dm_lf[a] += acc_dv1;
			dm_rf[a] += acc_dv2;
		}
		__syncthreads();
	}

	// Phase 5: Accumulate leaf gradients
	for (uint64_t k = tid; k < m; k += stride) {
		my_dls1[k] += d_memo[k];
		my_dls2[k] += d_memo[m + k];
	}
}

// =========================================================================
// Host-side backward launcher
// =========================================================================

template<typename T>
void log_sig_combine_backprop_cuda_(
	const T* d_out, T* d_ls1, T* d_ls2,
	const T* ls1, const T* ls2,
	uint64_t batch_size, uint64_t dimension, uint64_t degree
) {
	if (dimension == 0) throw std::invalid_argument("log_sig_combine_backprop_cuda received dimension 0");
	if (degree == 0) throw std::invalid_argument("log_sig_combine_backprop_cuda received degree 0");

	const CUDABchCache& cache = get_cuda_bch_cache_(dimension, degree);
	uint64_t m = cache.m;
	uint64_t m2 = cache.m2;

	if (batch_size == 0)
		return;

	const cudaStream_t stream = cusig_active_stream();
	if (degree < 2) {
		// d_ls1 = d_out, d_ls2 = d_out
		const size_t copy_bytes = checked_cuda_size_mul(
			checked_cuda_size_mul(batch_size, m, "log_sig_combine_backprop_cuda"),
			sizeof(T),
			"log_sig_combine_backprop_cuda");
		CUDA_CHECK(cudaMemcpyAsync(d_ls1, d_out, copy_bytes, cudaMemcpyDeviceToDevice, stream));
		CUDA_CHECK(cudaMemcpyAsync(d_ls2, d_out, copy_bytes, cudaMemcpyDeviceToDevice, stream));
		return;
	}

	// Workspace: 2 * m2 * m per batch element (memo + d_memo)
	const uint64_t ws_per_batch = 2 * m2 * m;
	const size_t row_bytes = checked_cuda_size_mul(
		ws_per_batch, sizeof(T), "log_sig_combine_backprop_cuda");
	const size_t needed_bytes = checked_cuda_size_mul(
		batch_size, row_bytes, "log_sig_combine_backprop_cuda");

	int device = 0;
	CUDA_CHECK(cudaGetDevice(&device));
	std::lock_guard<std::mutex> lock(s_bp_workspaces.mutex);
	DeviceWorkspacePool<GrowableCudaBuf>::ScopedStreamLease lease(s_bp_workspaces, device, stream);
	auto& ws = s_bp_workspaces.devices[device];

	if (needed_bytes > ws.bytes) {
		size_t free_mem = 0, total_mem = 0;
		CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
		const size_t avail_mem = free_mem + ws.bytes;
		uint64_t max_batch = (avail_mem / 2) / row_bytes;
		if (max_batch < 1) max_batch = 1;
		const uint64_t alloc_batch = std::min(batch_size, max_batch);
		const size_t alloc_bytes = checked_cuda_size_mul(
			alloc_batch, row_bytes, "log_sig_combine_backprop_cuda");
		if (alloc_bytes > ws.bytes) lease.sync_before_free();
		ws.ensure(alloc_bytes);
	}

	T* s_workspace = ws.as<T>();
	size_t s_workspace_elems = ws.bytes / sizeof(T);

	uint64_t chunk_size = s_workspace_elems / ws_per_batch;
	if (chunk_size > batch_size) chunk_size = batch_size;
	if (chunk_size > CUDA_GRID_X_LIMIT) chunk_size = CUDA_GRID_X_LIMIT;

	unsigned int threads = static_cast<unsigned int>(std::min(static_cast<uint64_t>(64), m));
	threads = ((threads + 31) / 32) * 32;
	if (threads < 32) threads = 32;

	size_t shared_size = 2 * m * sizeof(T);
	bool use_shmem = (shared_size <= CUDA_BASE_DYNAMIC_SMEM);
	const CUDACommutatorView commutator = cache.commutator_view();

	for (uint64_t offset = 0; offset < batch_size; offset += chunk_size) {
		uint64_t current_batch = std::min(chunk_size, batch_size - offset);

		if (use_shmem) {
			batch_log_sig_combine_backprop_kernel_<T, true><<<static_cast<unsigned int>(current_batch), threads, shared_size, stream>>>(
				d_out + offset * m,
				d_ls1 + offset * m,
				d_ls2 + offset * m,
				ls1 + offset * m,
				ls2 + offset * m,
				s_workspace,
				cache.d_bch_operations, commutator,
				cache.d_comm_a_ptr, cache.d_comm_a_k, cache.d_comm_a_partner, cache.d_comm_a_signed_c,
				m, m2
			);
		} else {
			batch_log_sig_combine_backprop_kernel_<T, false><<<static_cast<unsigned int>(current_batch), threads, 0, stream>>>(
				d_out + offset * m,
				d_ls1 + offset * m,
				d_ls2 + offset * m,
				ls1 + offset * m,
				ls2 + offset * m,
				s_workspace,
				cache.d_bch_operations, commutator,
				cache.d_comm_a_ptr, cache.d_comm_a_k, cache.d_comm_a_partner, cache.d_comm_a_signed_c,
				m, m2
			);
		}

		check_cuda_kernel_launch();
	}
}

template<typename T>
__global__ void batch_log_sig_from_path_grouped_kernel_(
	const T* path, T* out, T* workspace,
	const BchOperation* operations, const uint64_t* linear_range,
	CUDACommutatorView commutator, CUDACommutatorView linear_forward,
	uint64_t m, uint64_t m2, uint64_t length, uint64_t dimension, uint64_t batch_size,
	SignatureRows rows
) {
	const uint64_t group = threadIdx.x / 4;
	const uint64_t batch_idx = cuda_batch_index() * 8ull + group;
	if (batch_idx >= batch_size)
		return;
	const uint64_t tid = threadIdx.x % 4;
	const unsigned int mask = 0xfu << (4 * group);
	extern __shared__ char smem[];
	T* s_v1 = reinterpret_cast<T*>(smem) + 2 * m * group;
	T* s_v2 = s_v1 + m;
	const T* my_path = path + batch_idx * length * dimension;
	T* my_out = out + batch_idx * rows.stride();
	T* memo = workspace + batch_idx * m2 * m;
	for (uint64_t k = tid; k < m; k += 4)
		my_out[k] = k < dimension ? my_path[dimension + k] - my_path[k] : T(0);
	if (linear_range) {
		for (uint64_t w = 2; w < m2; ++w) {
			for (uint64_t k = tid; k < linear_range[2 * w]; k += 4)
				memo[w * m + k] = T(0);
			for (uint64_t k = linear_range[2 * w + 1] + tid; k < m; k += 4)
				memo[w * m + k] = T(0);
		}
	}
	__syncwarp(mask);
	for (uint64_t seg = 1; seg < length - 1; ++seg) {
		const T* previous = my_out;
		if (rows.stream) my_out += m;
		for (uint64_t k = tid; k < m; k += 4) {
			memo[k] = previous[k];
			const T step = k < dimension
				? my_path[(seg + 1) * dimension + k] - my_path[seg * dimension + k] : T(0);
			memo[m + k] = step;
			my_out[k] = memo[k] + step;
		}
		__syncwarp(mask);
		for (uint64_t w = 2; w < m2; ++w) {
			const BchOperation operation = operations[w - 2];
			const uint64_t left = operation.left, right = operation.right;
			for (uint64_t k = tid; k < m; k += 4) {
				s_v1[k] = memo[left * m + k];
				s_v2[k] = memo[right * m + k];
			}
			__syncwarp(mask);
			const uint64_t begin = linear_range ? linear_range[2 * w] : 0;
			const uint64_t end = linear_range ? linear_range[2 * w + 1] : m;
			const T coefficient = T(operation.coefficient);
			for (uint64_t k = begin + tid; k < end; k += 4) {
				const T sum = evaluate_linear_commutator_row_(
					linear_forward, commutator, s_v1, s_v2, w, k, k, m);
				memo[w * m + k] = sum;
				if (coefficient != T(0)) my_out[k] += coefficient * sum;
			}
			__syncwarp(mask);
		}
	}
}
// Degree < 2: each row is just its last point minus the first
template<typename T>
__global__ void batch_log_sig_from_path_deg1_kernel_(
	const T* __restrict__ path,
	T* __restrict__ out,
	SignatureRows rows, uint64_t length, uint64_t dimension
) {
	const uint64_t batch_idx = blockIdx.x;
	const uint64_t tid = threadIdx.x;
	const uint64_t stride = blockDim.x;
	const T* first = path + batch_idx * length * dimension;
	T* my_out = out + batch_idx * rows.stride();
	for (uint64_t i = rows.first() * dimension + tid; i < rows.steps * dimension; i += stride)
		my_out[i - rows.first() * dimension] = first[dimension + i] - first[i % dimension];
}

// Degree < 2 backprop: each row adds +d_out to its last point and -d_out to the first
template<typename T>
__global__ void batch_log_sig_from_path_deg1_backprop_kernel_(
	const T* __restrict__ d_out,
	T* __restrict__ d_path,
	SignatureRows rows, uint64_t length, uint64_t dimension
) {
	const uint64_t batch_idx = blockIdx.x;
	const uint64_t tid = threadIdx.x;
	const uint64_t stride = blockDim.x;
	T* dp = d_path + batch_idx * length * dimension;
	const T* dout = d_out + batch_idx * rows.stride();
	for (uint64_t k = tid; k < dimension; k += stride) {
		T total = T(0);
		for (uint64_t step = rows.first(); step < rows.steps; ++step) {
			const T value = dout[rows.offset(step) + k];
			dp[(step + 1) * dimension + k] = value;
			total += value;
		}
		dp[k] = -total;
	}
}

template<typename T>
void log_sig_from_path_cuda_(
	const T* path, T* out,
	uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t degree, bool keep_rows
) {
	if (dimension == 0) throw std::invalid_argument("log_sig_from_path_cuda received dimension 0");
	if (degree == 0) throw std::invalid_argument("log_sig_from_path_cuda received degree 0");
	if (length < 2 && keep_rows) return;
	if (length < 2) throw std::invalid_argument("log_sig_from_path_cuda received length < 2");

	const CUDABchCache& cache = get_cuda_bch_cache_(dimension, degree);
	if (batch_size == 0)
		return;
	uint64_t m = cache.m;
	uint64_t m2 = cache.m2;
	const auto rows = SignatureRows::make(length, false, m, true, keep_rows);

	const cudaStream_t stream = cusig_active_stream();
	if (degree < 2) {
		unsigned int threads = static_cast<unsigned int>(std::min(static_cast<uint64_t>(256), m));
		threads = ((threads + 31) / 32) * 32;
		if (threads < 32) threads = 32;
		for (uint64_t offset = 0; offset < batch_size; offset += CUDA_GRID_X_LIMIT) {
			const uint64_t current_batch = std::min(
				CUDA_GRID_X_LIMIT, batch_size - offset);
			batch_log_sig_from_path_deg1_kernel_<T><<<
				static_cast<unsigned int>(current_batch), threads, 0, stream>>>(
					path + offset * length * dimension,
					out + offset * rows.stride(), rows, length, dimension
				);
		}
		check_cuda_kernel_launch();
		return;
	}

	const PathIncrement_<T> segment{
		static_cast<uint32_t>(dimension), static_cast<uint32_t>(m) };
	const size_t shared_size = checked_cuda_size_mul(
		checked_cuda_size_mul(2, static_cast<size_t>(m),
			"CUDA log-signature shared workspace"),
		sizeof(T), "CUDA log-signature shared workspace");

	// Small path groups need enough blocks to fill the device.
	if (dimension <= 3 && m <= 23 && batch_size >= 4096) {
		cuda_path_reduce_launch<T>(
			path, out, batch_size, length, dimension, rows, m2,
			[&](const T* chunk_path, T* chunk_out, T* workspace,
				uint64_t count, uint64_t) {
				const dim3 grid = make_cuda_batch_grid_chunk(1, (count + 7) / 8, 0).grid;
				batch_log_sig_from_path_grouped_kernel_<T><<<grid, 32, 8 * shared_size, stream>>>(
					chunk_path, chunk_out, workspace, cache.d_bch_operations,
					cache.d_linear_range, cache.commutator_view(), cache.linear_forward,
					m, m2, length, dimension, count, rows);
			}, "CUDA grouped log-signature path reduction");
		return;
	}

	const bool use_forward_plan = cache.linear_forward.ptr
		&& (!std::is_same_v<T, float> || m < 64 || batch_size >= 256);
	unsigned int threads = static_cast<unsigned int>(
		std::min<uint64_t>(256, m));
	threads = std::max(32U, ((threads + 31) / 32) * 32);
	const bool use_shared = shared_size <= CUDA_BASE_DYNAMIC_SMEM;
	const CUDACommutatorView dense_commutator = cache.dense_commutator_view();
	dispatch_commutator_view_(
		dense_commutator, [&]<bool use_balanced_rows>() {
			const auto launch = [&]<bool use_shared_operands, bool use_forward>() {
				cuda_path_reduce<T>(
					path, out, batch_size, length, dimension, rows, m2,
					threads,
					use_shared_operands ? shared_size : 0,
					segment,
					BchCombine_<T, use_balanced_rows, use_shared_operands, use_forward>{
						cache.d_bch_operations,
						cache.d_bch_ranges,
						static_cast<uint32_t>(cache.m2 - 2),
						dense_commutator, static_cast<uint32_t>(m), cache.linear_forward },
					"CUDA log-signature path reduction");
			};
			if (use_forward_plan) {
				if (use_shared)
					launch.template operator()<true, true>();
				else
					launch.template operator()<false, true>();
			} else if (use_shared) {
				launch.template operator()<true, false>();
			} else {
				launch.template operator()<false, false>();
			}
		});
}

// =========================================================================
// CUDA backward kernel for log_sig_from_path
// =========================================================================

// Backward using BCH uncombination: recovers each intermediate via BCH(curr, -seg).
// No O(N*m) intermediate storage - uses O(m) memory per batch element.
template<
	typename T,
	bool use_linear_range,
	bool save_states,
	bool use_linear_reverse,
	bool use_shared_operands
>
__global__ void batch_log_sig_from_path_backprop_kernel_(
	const T* __restrict__ d_out,
	T* __restrict__ d_path,
	const T* __restrict__ path,
	T* __restrict__ workspace,
	const BchOperation* __restrict__ operations,
	const uint64_t* __restrict__ linear_range,
	CUDACommutatorView commutator,
	CUDACommutatorView linear_forward,
	const uint32_t* __restrict__ comm_a_ptr,
	const uint32_t* __restrict__ comm_a_k,
	const uint32_t* __restrict__ comm_a_partner,
	const int* __restrict__ comm_a_signed_c,
	const uint32_t* __restrict__ linear_a_ptr,
	const uint32_t* __restrict__ linear_a_idx,
	uint64_t m, uint64_t m2, uint64_t length, uint64_t dimension, SignatureRows rows
) {
	const uint64_t batch_idx = blockIdx.x;
	const uint64_t tid = threadIdx.x;
	const uint64_t stride = blockDim.x;
	const uint64_t n_segs = length - 1;

	extern __shared__ char smem[];
	T* s_v1 = reinterpret_cast<T*>(smem);
	T* s_v2 = s_v1 + m;

	const T* my_path = path + batch_idx * length * dimension;
	const T* my_dout = d_out + batch_idx * rows.stride();
	T* my_dpath = d_path + batch_idx * length * dimension;

	const uint64_t state_count = save_states ? n_segs : 2;
	const uint64_t ws_per_batch = (state_count + 1) * m + 2 * m2 * m;
	T* states = workspace + batch_idx * ws_per_batch;
	T* curr = states;
	T* prev = curr + m;
	T* memo = states + state_count * m;
	T* d_memo = memo + m2 * m;
	T* d_acc = d_memo + m2 * m;

	// Zero d_path
	for (uint64_t k = tid; k < length * dimension; k += stride)
		my_dpath[k] = T(0);
	if constexpr (use_linear_range) {
		for (uint32_t operation_index = 0;
			operation_index + 2 < m2; ++operation_index) {
			const uint32_t w = operation_index + 2;
			T* result = memo + w * m;
			const uint64_t begin = linear_range[2 * w];
			const uint64_t end = linear_range[2 * w + 1];
			for (uint64_t k = tid; k < begin; k += stride)
				result[k] = T(0);
			for (uint64_t k = end + tid; k < m; k += stride)
				result[k] = T(0);
		}
	}
	__syncthreads();

	// === Forward recomputation into curr (no intermediate storage) ===
	for (uint64_t k = tid; k < m; k += stride)
		curr[k] = (k < dimension) ? (my_path[dimension + k] - my_path[k]) : T(0);

	for (uint64_t s = 1; s < n_segs; ++s) {
		const T* pa = my_path + s * dimension;
		const T* pb = my_path + (s + 1) * dimension;
		const T* accum = curr;
		T* next = prev;
		if constexpr (save_states) {
			accum = states + (s - 1) * m;
			next = states + s * m;
		}

		for (uint64_t k = tid; k < m; k += stride) {
			T seg_k = (k < dimension) ? (pb[k] - pa[k]) : T(0);
			memo[k] = accum[k];
			memo[m + k] = seg_k;
			next[k] = accum[k] + seg_k;
		}
		__syncthreads();

		for (uint32_t operation_index = 0;
			operation_index + 2 < m2; ++operation_index) {
			const uint32_t w = operation_index + 2;
			const BchOperation operation = operations[operation_index];
			const uint32_t lf = operation.left;
			const uint32_t rf = operation.right;
			uint64_t begin = 0;
			uint64_t end = m;
			if constexpr (use_linear_range) {
				begin = linear_range[2 * w];
				end = linear_range[2 * w + 1];
			}
			T* result = memo + w * m;
			const T* v1 = memo + lf * m;
			const T* v2 = memo + rf * m;
			if constexpr (use_shared_operands) {
				for (uint64_t k = tid; k < m; k += stride) {
					s_v1[k] = v1[k];
					s_v2[k] = v2[k];
				}
				__syncthreads();
				v1 = s_v1;
				v2 = s_v2;
			}
			const T c_w = T(operation.coefficient);
			for (uint64_t k = begin + tid; k < end; k += stride) {
				const T sum = evaluate_linear_commutator_row_(
					linear_forward, commutator, v1, v2, w, k, k, m);
				result[k] = sum;
				if (c_w != T(0)) next[k] += c_w * sum;
			}
			__syncthreads();
		}
		if constexpr (!save_states) {
			T* tmp = curr; curr = prev; prev = tmp;
		}
	}

	// === Backward: uncombine to recover prev, backprop, repeat ===
	for (uint64_t k = tid; k < m; k += stride)
		d_acc[k] = T(0);
	__syncthreads();

	for (uint64_t s = n_segs - 1; s >= 1; --s) {
		rows.add(my_dout, d_acc, s, tid, stride);
		const T* pa = my_path + s * dimension;
		const T* pb = my_path + (s + 1) * dimension;

		if constexpr (save_states) {
			prev = states + (s - 1) * m;
		}
		else {
			// Uncombine: prev = BCH(curr, -seg)
			for (uint64_t k = tid; k < m; k += stride) {
				T neg_seg_k = (k < dimension) ? -(pb[k] - pa[k]) : T(0);
				memo[k] = curr[k];
				memo[m + k] = neg_seg_k;
				prev[k] = curr[k] + neg_seg_k;
			}
			__syncthreads();

			for (uint32_t operation_index = 0;
				operation_index + 2 < m2; ++operation_index) {
				const uint32_t w = operation_index + 2;
				const BchOperation operation = operations[operation_index];
				const uint32_t lf = operation.left;
				const uint32_t rf = operation.right;
				T* result = memo + w * m;
				const T* v1 = memo + lf * m;
				const T* v2 = memo + rf * m;
				if constexpr (use_shared_operands) {
					for (uint64_t k = tid; k < m; k += stride) {
						s_v1[k] = v1[k];
						s_v2[k] = v2[k];
					}
					__syncthreads();
					v1 = s_v1;
					v2 = s_v2;
				}
				const T c_w = T(operation.coefficient);
				for (uint64_t k = tid; k < m; k += stride) {
					const T sum = evaluate_linear_commutator_row_(
						linear_forward, commutator, v1, v2, w, k, k, m);
					result[k] = sum;
					if (c_w != T(0)) prev[k] += c_w * sum;
				}
				__syncthreads();
			}
		}

		// Recompute BCH memo for backprop: BCH(prev, seg) -> curr
		for (uint64_t k = tid; k < m; k += stride) {
			T seg_k = (k < dimension) ? (pb[k] - pa[k]) : T(0);
			memo[k] = prev[k];
			memo[m + k] = seg_k;
		}
		__syncthreads();

		for (uint32_t operation_index = 0;
			operation_index + 2 < m2; ++operation_index) {
			const uint32_t w = operation_index + 2;
			const BchOperation operation = operations[operation_index];
			const uint32_t lf = operation.left;
			const uint32_t rf = operation.right;
			uint64_t begin = 0;
			uint64_t end = m;
			if constexpr (use_linear_range) {
				begin = linear_range[2 * w];
				end = linear_range[2 * w + 1];
			}
			T* result = memo + w * m;
			const T* v1 = memo + lf * m;
			const T* v2 = memo + rf * m;
			if constexpr (use_shared_operands) {
				for (uint64_t k = tid; k < m; k += stride) {
					s_v1[k] = v1[k];
					s_v2[k] = v2[k];
				}
				__syncthreads();
				v1 = s_v1;
				v2 = s_v2;
			}
			for (uint64_t k = begin + tid; k < end; k += stride) {
				result[k] = evaluate_linear_commutator_row_(
					linear_forward, commutator, v1, v2, w, k, k, m);
			}
			__syncthreads();
		}

		// d_memo init + reverse BCH backprop
		for (uint64_t k = tid; k < m; k += stride) { d_memo[k] = T(0); d_memo[m + k] = T(0); }
		for (uint32_t operation_index = 0;
			operation_index + 2 < m2; ++operation_index) {
			const uint32_t w = operation_index + 2;
			uint64_t begin = 0;
			uint64_t end = m;
			if constexpr (use_linear_range) {
				begin = linear_range[2 * w];
				end = linear_range[2 * w + 1];
			}
			for (uint64_t k = begin + tid; k < end; k += stride)
				d_memo[w * m + k]
					= T(operations[operation_index].coefficient) * d_acc[k];
		}
		__syncthreads();

		for (uint32_t operation_index = static_cast<uint32_t>(m2 - 2);
			operation_index-- > 0;) {
			const uint32_t w = operation_index + 2;
			const BchOperation operation = operations[operation_index];
			const uint32_t lf = operation.left;
			const uint32_t rf = operation.right;
			const T* dm_w = d_memo + w * m; T* dm_lf = d_memo + lf * m; T* dm_rf = d_memo + rf * m;
			const T* v1 = memo + lf * m;
			const T* v2 = memo + rf * m;
			if constexpr (use_shared_operands) {
				for (uint64_t k = tid; k < m; k += stride) {
					s_v1[k] = v1[k];
					s_v2[k] = v2[k];
				}
				__syncthreads();
				v1 = s_v1;
				v2 = s_v2;
			}
			for (uint64_t a = tid; a < m; a += stride) {
				T acc_dv1 = T(0), acc_dv2 = T(0);
				if constexpr (use_linear_reverse) {
					const uint64_t row = w * m + a;
					for (uint32_t q = linear_a_ptr[row]; q < linear_a_ptr[row + 1]; ++q) {
						const uint32_t packed = linear_a_idx[q];
						const uint32_t idx = packed >> 1;
						const uint32_t k = comm_a_k[idx];
						const uint32_t partner = comm_a_partner[idx];
						const int sc = comm_a_signed_c[idx];
						const T dk = dm_w[k];
						if (packed & 1)
							acc_dv2 -= T(sc) * v1[partner] * dk;
						else
							acc_dv1 += T(sc) * v2[partner] * dk;
					}
					dm_lf[a] += acc_dv1; dm_rf[a] += acc_dv2;
				}
				else {
					const uint32_t start = comm_a_ptr[a], end = comm_a_ptr[a + 1];
					for (uint32_t idx = start; idx < end; ++idx) {
						const uint32_t k = comm_a_k[idx]; const uint32_t partner = comm_a_partner[idx];
						const int sc = comm_a_signed_c[idx]; const T dk = dm_w[k];
						acc_dv1 += T(sc) * v2[partner] * dk;
						acc_dv2 -= T(sc) * v1[partner] * dk;
					}
					dm_lf[a] += acc_dv1; dm_rf[a] += acc_dv2;
				}
			}
			__syncthreads();
		}

		// Propagate gradients
		for (uint64_t k = tid; k < m; k += stride) {
			T d_ls2_k = d_acc[k] + d_memo[m + k];
			d_acc[k] = d_acc[k] + d_memo[k];
			if (k < dimension) {
				my_dpath[(s + 1) * dimension + k] += d_ls2_k;
				my_dpath[s * dimension + k] -= d_ls2_k;
			}
		}
		__syncthreads();

		if constexpr (!save_states) {
			T* tmp = curr; curr = prev; prev = tmp;
		}
	}

	rows.add(my_dout, d_acc, 0, tid, stride);
	for (uint64_t k = tid; k < dimension; k += stride) {
		my_dpath[dimension + k] += d_acc[k];
		my_dpath[k] -= d_acc[k];
	}
}

template<typename T>
void log_sig_from_path_backprop_cuda_(
	const T* d_out, T* d_path, const T* path,
	uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t degree, bool keep_rows
) {
	if (dimension == 0) throw std::invalid_argument("log_sig_from_path_backprop_cuda received dimension 0");
	if (degree == 0) throw std::invalid_argument("log_sig_from_path_backprop_cuda received degree 0");
	if (length < 2 && keep_rows) {
		CUDA_CHECK(cudaMemsetAsync(d_path, 0, batch_size * length * dimension * sizeof(T), cusig_active_stream()));
		return;
	}
	if (length < 2) throw std::invalid_argument("log_sig_from_path_backprop_cuda received length < 2");

	const CUDABchCache& cache = get_cuda_bch_cache_(dimension, degree);
	if (batch_size == 0)
		return;
	uint64_t m = cache.m;
	uint64_t m2 = cache.m2;
	const auto rows = SignatureRows::make(length, false, m, true, keep_rows);

	const cudaStream_t stream = cusig_active_stream();
	if (degree < 2) {
		// Forward: out[k] = path[last][k] - path[first][k]
		// Backward: d_path[last][k] = +d_out[k], d_path[first][k] = -d_out[k], rest = 0
		CUDA_CHECK(cudaMemsetAsync(d_path, 0, batch_size * length * dimension * sizeof(T), stream));
		unsigned int deg1_threads = static_cast<unsigned int>(std::min(static_cast<uint64_t>(256), m));
		deg1_threads = ((deg1_threads + 31) / 32) * 32;
		if (deg1_threads < 32) deg1_threads = 32;
		for (uint64_t offset = 0; offset < batch_size; offset += CUDA_GRID_X_LIMIT) {
			const uint64_t current_batch = std::min(
				CUDA_GRID_X_LIMIT, batch_size - offset);
			batch_log_sig_from_path_deg1_backprop_kernel_<T><<<
				static_cast<unsigned int>(current_batch), deg1_threads, 0, stream>>>(
					d_out + offset * rows.stride(),
					d_path + offset * length * dimension,
					rows, length, dimension
				);
		}
		check_cuda_kernel_launch();
		return;
	}

	const size_t shared_size = 2 * m * sizeof(T);
	unsigned int threads = static_cast<unsigned int>(std::min(static_cast<uint64_t>(64), m));
	threads = ((threads + 31) / 32) * 32;
	if (threads < 32) threads = 32;
	const bool prefer_saved_states = length > 2 && length - 1 <= 2 * m2;
	const size_t memo_rows = checked_cuda_size_mul(
		size_t(2), static_cast<size_t>(m2),
		"CUDA log sig from path backprop");
	const size_t memo_elements = checked_cuda_size_mul(
		memo_rows, static_cast<size_t>(m),
		"CUDA log sig from path backprop");
	const size_t saved_state_elements = checked_cuda_size_mul(
		checked_cuda_size_add(
			static_cast<size_t>(length - 1), size_t(1),
			"CUDA log sig from path backprop"),
		static_cast<size_t>(m), "CUDA log sig from path backprop");
	const size_t saved_workspace_elements = checked_cuda_size_add(
		saved_state_elements, memo_elements,
		"CUDA log sig from path backprop");
	const size_t saved_workspace_bytes = checked_cuda_size_mul(
		saved_workspace_elements, sizeof(T),
		"CUDA log sig from path backprop");
	size_t free_memory = 0;
	size_t total_memory = 0;
	CUDA_CHECK(cudaMemGetInfo(&free_memory, &total_memory));
	const bool save_states = prefer_saved_states
		&& saved_workspace_bytes <= free_memory / 2;
	const bool use_linear_reverse = cache.linear_forward.ptr || (save_states
		&& (4 * (m2 - 2) >= m || m >= 512));
	const uint64_t node_count = m2 - 2;
	const uint64_t bch_passes = 2 * (length - 2);
	const long double dense_forward_work = bch_passes
		* static_cast<long double>(cache.linear_dense_forward_work);
	const long double pruned_forward_work = bch_passes
		* static_cast<long double>(cache.linear_active_forward_work + 2 * node_count)
		+ cache.linear_zero_work;
	const uint64_t* linear_range = save_states && use_linear_reverse
		&& pruned_forward_work < dense_forward_work
			? cache.d_linear_range.get() : nullptr;
	bool use_shared_operands = false;
	if (linear_range)
		use_shared_operands = try_configure_dynamic_smem(
			batch_log_sig_from_path_backprop_kernel_<T, true, true, true, true>,
			shared_size);
	else if (save_states && use_linear_reverse)
		use_shared_operands = try_configure_dynamic_smem(
			batch_log_sig_from_path_backprop_kernel_<T, false, true, true, true>,
			shared_size);
	else if (save_states)
		use_shared_operands = try_configure_dynamic_smem(
			batch_log_sig_from_path_backprop_kernel_<T, false, true, false, true>,
			shared_size);
	else if (use_linear_reverse)
		use_shared_operands = try_configure_dynamic_smem(
			batch_log_sig_from_path_backprop_kernel_<T, false, false, true, true>,
			shared_size);
	else
		use_shared_operands = try_configure_dynamic_smem(
			batch_log_sig_from_path_backprop_kernel_<T, false, false, false, true>,
			shared_size);

	const uint64_t state_count = save_states ? length - 1 : 2;
	const size_t state_elements = save_states
		? saved_state_elements
		: checked_cuda_size_mul(
			checked_cuda_size_add(
				static_cast<size_t>(state_count), size_t(1),
				"CUDA log sig from path backprop"),
			static_cast<size_t>(m), "CUDA log sig from path backprop");
	const size_t ws_per_batch = checked_cuda_size_add(
		state_elements, memo_elements,
		"CUDA log sig from path backprop");
	CudaBatchWorkspace<T> workspace(
		batch_size, ws_per_batch, "CUDA log sig from path backprop");
	const uint64_t chunk_size = std::min<uint64_t>(
		workspace.capacity(), CUDA_GRID_X_LIMIT);
	const size_t path_stride = checked_cuda_size_mul(
		static_cast<size_t>(length), static_cast<size_t>(dimension),
		"CUDA log sig from path backprop");
	const CUDACommutatorView commutator = cache.commutator_view();

#define LAUNCH_LOG_SIG_PATH_BACKPROP(USE_RANGE, SAVE_STATES, USE_REVERSE, RANGE_PTR, A_PTR, A_IDX) do { \
	if (use_shared_operands) { \
		batch_log_sig_from_path_backprop_kernel_<T, USE_RANGE, SAVE_STATES, USE_REVERSE, true><<<static_cast<unsigned int>(current_batch), threads, shared_size, stream>>>( \
			d_out + offset * rows.stride(), d_path + offset * path_stride, path + offset * path_stride, workspace.get(), \
			cache.d_bch_operations, RANGE_PTR, commutator, cache.linear_forward, \
			cache.d_comm_a_ptr, cache.d_comm_a_k, cache.d_comm_a_partner, cache.d_comm_a_signed_c, \
			A_PTR, A_IDX, m, m2, length, dimension, rows); \
	} else { \
		batch_log_sig_from_path_backprop_kernel_<T, USE_RANGE, SAVE_STATES, USE_REVERSE, false><<<static_cast<unsigned int>(current_batch), threads, 0, stream>>>( \
			d_out + offset * rows.stride(), d_path + offset * path_stride, path + offset * path_stride, workspace.get(), \
			cache.d_bch_operations, RANGE_PTR, commutator, cache.linear_forward, \
			cache.d_comm_a_ptr, cache.d_comm_a_k, cache.d_comm_a_partner, cache.d_comm_a_signed_c, \
			A_PTR, A_IDX, m, m2, length, dimension, rows); \
	} \
} while (0)

	for (uint64_t offset = 0; offset < batch_size; offset += chunk_size) {
		uint64_t current_batch = std::min(chunk_size, batch_size - offset);

		if (linear_range) {
			LAUNCH_LOG_SIG_PATH_BACKPROP(
				true, true, true, linear_range,
				cache.d_linear_a_ptr32, cache.d_linear_a_idx);
		}
		else if (save_states && use_linear_reverse) {
			LAUNCH_LOG_SIG_PATH_BACKPROP(
				false, true, true, nullptr,
				cache.d_linear_a_ptr32, cache.d_linear_a_idx);
		}
		else if (save_states) {
			LAUNCH_LOG_SIG_PATH_BACKPROP(
				false, true, false, nullptr, nullptr, nullptr);
		}
		else if (use_linear_reverse) {
			LAUNCH_LOG_SIG_PATH_BACKPROP(
				false, false, true, nullptr,
				cache.d_linear_a_ptr32, cache.d_linear_a_idx);
		}
		else {
			LAUNCH_LOG_SIG_PATH_BACKPROP(
				false, false, false, nullptr, nullptr, nullptr);
		}
		check_cuda_kernel_launch();
	}

#undef LAUNCH_LOG_SIG_PATH_BACKPROP
}

// =========================================================================
// log_sig_join CUDA: construct linear log-sig on GPU, call log_sig_combine
// =========================================================================

template<typename T>
void log_sig_join_cuda_(
	const T* log_sig,
	const T* displacement,
	T* out,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t degree
) {
	if (dimension == 0)
		throw std::invalid_argument("log_sig_join_cuda received dimension 0");
	if (degree == 0)
		throw std::invalid_argument("log_sig_join_cuda received degree 0");

	const CUDABchCache& cache = get_cuda_bch_cache_(dimension, degree);
	if (batch_size == 0)
		return;

	const uint64_t m = cache.m;
	if (dimension > m)
		throw std::runtime_error("log_sig_join_cuda: dimension exceeds log-signature length");

	const size_t row_bytes = checked_cuda_size_mul(m, sizeof(T), "log_sig_join_cuda");
	const size_t disp_row_bytes = checked_cuda_size_mul(dimension, sizeof(T), "log_sig_join_cuda");
	const size_t linear_bytes = checked_cuda_size_mul(batch_size, row_bytes, "log_sig_join_cuda");

	const cudaStream_t stream = cusig_active_stream();
	StreamCudaBuf<T> d_linear(linear_bytes, stream);
	CUDA_CHECK(cudaMemsetAsync(d_linear.get(), 0, linear_bytes, stream));
	CUDA_CHECK(cudaMemcpy2DAsync(
		d_linear.get(), row_bytes,
		displacement, disp_row_bytes,
		disp_row_bytes, batch_size,
		cudaMemcpyDeviceToDevice, stream));
	log_sig_combine_cuda_<T>(log_sig, d_linear.get(), out, batch_size, dimension, degree);
}

template<typename T>
void log_sig_join_backprop_cuda_(
	const T* d_out,
	T* d_logsig,
	T* d_displacement,
	const T* log_sig,
	const T* displacement,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t degree
) {
	if (dimension == 0)
		throw std::invalid_argument("log_sig_join_backprop_cuda received dimension 0");
	if (degree == 0)
		throw std::invalid_argument("log_sig_join_backprop_cuda received degree 0");

	const CUDABchCache& cache = get_cuda_bch_cache_(dimension, degree);
	if (batch_size == 0)
		return;

	const uint64_t m = cache.m;
	if (dimension > m)
		throw std::runtime_error("log_sig_join_backprop_cuda: dimension exceeds log-signature length");

	const size_t row_bytes = checked_cuda_size_mul(m, sizeof(T), "log_sig_join_backprop_cuda");
	const size_t disp_row_bytes = checked_cuda_size_mul(dimension, sizeof(T), "log_sig_join_backprop_cuda");
	const size_t linear_bytes = checked_cuda_size_mul(batch_size, row_bytes, "log_sig_join_backprop_cuda");

	const cudaStream_t stream = cusig_active_stream();
	StreamCudaBuf<T> d_linear(linear_bytes, stream);
	CUDA_CHECK(cudaMemsetAsync(d_linear.get(), 0, linear_bytes, stream));
	CUDA_CHECK(cudaMemcpy2DAsync(
		d_linear.get(), row_bytes,
		displacement, disp_row_bytes,
		disp_row_bytes, batch_size,
		cudaMemcpyDeviceToDevice, stream));

	StreamCudaBuf<T> d_ls2(linear_bytes, stream);
	log_sig_combine_backprop_cuda_<T>(
		d_out, d_logsig, d_ls2.get(), log_sig, d_linear.get(),
		batch_size, dimension, degree);

	CUDA_CHECK(cudaMemcpy2DAsync(
		d_displacement, disp_row_bytes,
		d_ls2.get(), row_bytes,
		disp_row_bytes, batch_size,
		cudaMemcpyDeviceToDevice, stream));
}

// =========================================================================
// Exported C functions
// =========================================================================

extern "C" {

CUSIG_API int log_sig_from_path_backprop_cuda_f(
	const float* d_out, float* d_path, const float* path,
	uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t degree
, bool stream) noexcept {
	CUDA_SAFE_CALL(log_sig_from_path_backprop_cuda_<float>(d_out, d_path, path, batch_size, length, dimension, degree, stream));
}

CUSIG_API int log_sig_from_path_backprop_cuda_d(
	const double* d_out, double* d_path, const double* path,
	uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t degree
, bool stream) noexcept {
	CUDA_SAFE_CALL(log_sig_from_path_backprop_cuda_<double>(d_out, d_path, path, batch_size, length, dimension, degree, stream));
}

CUSIG_API int log_sig_from_path_cuda_f(
	const float* path, float* out,
	uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t degree
, bool stream) noexcept {
	CUDA_SAFE_CALL(log_sig_from_path_cuda_<float>(path, out, batch_size, length, dimension, degree, stream));
}

CUSIG_API int log_sig_from_path_cuda_d(
	const double* path, double* out,
	uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t degree
, bool stream) noexcept {
	CUDA_SAFE_CALL(log_sig_from_path_cuda_<double>(path, out, batch_size, length, dimension, degree, stream));
}


CUSIG_API int log_sig_combine_cuda_f(
	const float* log_sig1, const float* log_sig2, float* out,
	uint64_t batch_size, uint64_t dimension, uint64_t degree
) noexcept {
	CUDA_SAFE_CALL(log_sig_combine_cuda_<float>(log_sig1, log_sig2, out, batch_size, dimension, degree));
}

CUSIG_API int log_sig_combine_cuda_d(
	const double* log_sig1, const double* log_sig2, double* out,
	uint64_t batch_size, uint64_t dimension, uint64_t degree
) noexcept {
	CUDA_SAFE_CALL(log_sig_combine_cuda_<double>(log_sig1, log_sig2, out, batch_size, dimension, degree));
}


CUSIG_API int log_sig_combine_backprop_cuda_f(
	const float* d_out, float* d_ls1, float* d_ls2,
	const float* ls1, const float* ls2,
	uint64_t batch_size, uint64_t dimension, uint64_t degree
) noexcept {
	CUDA_SAFE_CALL(log_sig_combine_backprop_cuda_<float>(d_out, d_ls1, d_ls2, ls1, ls2, batch_size, dimension, degree));
}

CUSIG_API int log_sig_combine_backprop_cuda_d(
	const double* d_out, double* d_ls1, double* d_ls2,
	const double* ls1, const double* ls2,
	uint64_t batch_size, uint64_t dimension, uint64_t degree
) noexcept {
	CUDA_SAFE_CALL(log_sig_combine_backprop_cuda_<double>(d_out, d_ls1, d_ls2, ls1, ls2, batch_size, dimension, degree));
}

CUSIG_API int log_sig_join_cuda_f(
	const float* log_sig, const float* displacement, float* out,
	uint64_t batch_size, uint64_t dimension, uint64_t degree
) noexcept {
	CUDA_SAFE_CALL(log_sig_join_cuda_<float>(
		log_sig, displacement, out, batch_size, dimension, degree));
}

CUSIG_API int log_sig_join_cuda_d(
	const double* log_sig, const double* displacement, double* out,
	uint64_t batch_size, uint64_t dimension, uint64_t degree
) noexcept {
	CUDA_SAFE_CALL(log_sig_join_cuda_<double>(
		log_sig, displacement, out, batch_size, dimension, degree));
}

CUSIG_API int log_sig_join_backprop_cuda_f(
	const float* d_out, float* d_logsig, float* d_displacement,
	const float* log_sig, const float* displacement,
	uint64_t batch_size, uint64_t dimension, uint64_t degree
) noexcept {
	CUDA_SAFE_CALL(log_sig_join_backprop_cuda_<float>(
		d_out, d_logsig, d_displacement, log_sig, displacement,
		batch_size, dimension, degree));
}

CUSIG_API int log_sig_join_backprop_cuda_d(
	const double* d_out, double* d_logsig, double* d_displacement,
	const double* log_sig, const double* displacement,
	uint64_t batch_size, uint64_t dimension, uint64_t degree
) noexcept {
	CUDA_SAFE_CALL(log_sig_join_backprop_cuda_<double>(
		d_out, d_logsig, d_displacement, log_sig, displacement,
		batch_size, dimension, degree));
}


} // extern "C"
