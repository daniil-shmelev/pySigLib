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
#include "signature/cu_signature_common.cuh"
#include "signature/cu_signature_horner_forward.cuh"
#include "common/cu_macros.h"

namespace cuda_horner {

DeviceWorkspacePool<std::unique_ptr<CudaBatchWorkspace<std::byte>>>& signature_horner_workspaces() {
	static DeviceWorkspacePool<std::unique_ptr<CudaBatchWorkspace<std::byte>>> workspaces;
	return workspaces;
}

}  // namespace cuda_horner

void release_signature_horner_workspaces() {
	cuda_horner::signature_horner_workspaces().release();
}

// ---------------------------------------------------------------------------
// Generic (runtime-degree) per-word forward & backward fallback kernels
// Used for degree > 16 (or degree > 12 / huge dim exceeding shared memory).
// ---------------------------------------------------------------------------

template<typename T, bool use_shared_cache>
__global__ void signature_per_word_generic_ker(
	const T* __restrict__ path,
	T* __restrict__ out,
	const int dim,
	const int steps,
	const int chunk_size,
	const int degree,
	const uint64_t sig_size,
	const uint64_t level_offset,
	const uint64_t level_size,
	SignaturePath<T> input,
	const bool scalar_term,
	const uint64_t batch_offset,
	const uint64_t batch_chunk_size
) {
	const uint64_t word_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t local_batch_idx = cuda_batch_index();
	if (local_batch_idx >= batch_chunk_size) return;
	const uint64_t batch_idx = batch_offset + local_batch_idx;
	const bool active = word_idx < level_size;

	extern __shared__ char smem[];
	T* shared_inc = reinterpret_cast<T*>(smem);

	int letters[MAX_GENERIC_DEGREE];
	if (active) {
		uint64_t w = word_idx;
		for (int i = degree - 1; i >= 0; --i) {
			letters[i] = static_cast<int>(w % dim);
			w /= dim;
		}
	}

	T pref[MAX_GENERIC_DEGREE + 1];
	for (int i = 0; i <= degree; ++i) pref[i] = T(0);
	pref[0] = T(1);

	const T* batch_path = path + batch_idx * input.stride;

	for (int chunk_start = 0; chunk_start < steps; chunk_start += chunk_size) {
		const int chunk_end = (chunk_start + chunk_size < steps) ? chunk_start + chunk_size : steps;
		const int chunk_len = chunk_end - chunk_start;

		__syncthreads();
		if constexpr (use_shared_cache) {
			const int total_elems = chunk_len * dim;
			for (int i = threadIdx.x; i < total_elems; i += blockDim.x) {
				const int t_local = i / dim;
				const int d_idx = i - t_local * dim;
				shared_inc[i] = input.template increment<false>(
					nullptr, batch_path, chunk_start + t_local, d_idx);
			}
		}
		__syncthreads();

		if (!active) continue;

		for (int t_local = 0; t_local < chunk_len; ++t_local) {
			const T* increment = shared_inc + t_local * dim;
			for (int sd = degree; sd > 0; --sd) {
				T h = T(0);
				for (int k = 0; k < sd; ++k) {
					const T scale = input.template increment<use_shared_cache>(
						increment, batch_path, chunk_start + t_local, letters[k])
						* d_recip_rt<T>(sd - k);
					h = scale * (pref[k] + h);
				}
				pref[sd] += h;
			}
		}
	}

	if (active) {
		uint64_t word = word_idx;
		uint64_t offset = level_offset;
		uint64_t size = level_size;
		for (int k = degree; k > 0; --k) {
			out[batch_idx * sig_size + offset + word] = pref[k];
			if (word % dim != 0) break;
			word /= dim;
			size /= dim;
			offset -= size;
		}
		if (word_idx == 0 && scalar_term)
			out[batch_idx * sig_size] = T(1);
	}
}

template<typename T>
__global__ void signature_correction_ker(
	const T* __restrict__ path,
	T* __restrict__ out,
	const T* __restrict__ correction,
	uint64_t correction_len,
	uint64_t correction_batch_stride,
	uint64_t correction_segment_stride,
	const uint64_t* __restrict__ level_index,
	uint64_t data_dimension,
	uint64_t dimension,
	uint64_t length,
	uint64_t degree,
	uint64_t full_sig_len,
	uint64_t sig_stride,
	uint64_t path_flat_len,
	T* __restrict__ workspace,
	bool scalar_term,
	uint64_t batch_offset,
	uint64_t batch_chunk_size
) {
	const uint64_t local_batch_idx = cuda_batch_index();
	if (local_batch_idx >= batch_chunk_size) return;
	const uint64_t batch_idx = batch_offset + local_batch_idx;
	const int tid = threadIdx.x;
	const int nthreads = blockDim.x;

	const T* my_path = path + batch_idx * path_flat_len;
	const T* my_correction = correction == nullptr ? nullptr
		: correction + batch_idx * correction_batch_stride;
	T* my_out = out + batch_idx * sig_stride;
	T* acc = workspace + local_batch_idx * 5 * full_sig_len;
	T* local = acc + full_sig_len;
	T* local_log = local + full_sig_len;
	T* power_prev = local_log + full_sig_len;
	T* power_curr = power_prev + full_sig_len;

	build_correction_block_(my_path, 0, local_log, my_correction, correction_len,
		data_dimension, dimension, degree, level_index);
	tensor_exp_block_(local_log, acc, power_prev, power_curr, dimension, degree, level_index);

	for (uint64_t step = 1; step + 1 < length; ++step) {
		const T* seg_corr = my_correction + step * correction_segment_stride;
		build_correction_block_(my_path, step, local_log, seg_corr, correction_len,
			data_dimension, dimension, degree, level_index);
		tensor_exp_block_(local_log, local, power_prev, power_curr, dimension, degree, level_index);
		sig_combine_block_(acc, local, degree, level_index);
	}

	if (scalar_term) {
		for (uint64_t i = tid; i < full_sig_len; i += nthreads) my_out[i] = acc[i];
	} else {
		for (uint64_t i = 1 + tid; i < full_sig_len; i += nthreads) my_out[i - 1] = acc[i];
	}
}

template<typename T>
__global__ void signature_endpoint_ker(
	const T* path,
	T* out,
	uint64_t t_dimension,
	uint64_t t_length,
	uint64_t sig_stride,
	uint64_t output_size,
	SignaturePath<T> input,
	bool scalar_term
) {
	for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		i < output_size; i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
		const uint64_t word = i % sig_stride;
		if (scalar_term && word == 0) { out[i] = T(1); continue; }
		if (t_length <= 1) { out[i] = T(0); continue; }
		const uint64_t batch = i / sig_stride;
		const T* batch_path = path + batch * input.stride;
		if (t_dimension == 1) {
			const T displacement = batch_path[t_length - 1] - batch_path[0];
			T value = T(1);
			const uint64_t level = word + (scalar_term ? 0 : 1);
			for (uint64_t k = 1; k <= level; ++k)
				value *= displacement * d_recip_rt<T>(static_cast<int>(k));
			out[i] = value;
		} else {
			const int letter = static_cast<int>(word - (scalar_term ? 1 : 0));
			out[i] = input.at(batch_path, static_cast<int>(t_length - 1), letter)
				- input.at(batch_path, 0, letter);
		}
	}
}

template<typename T>
void signature_cuda_core_(
	const T* path,
	T* out,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t length,
	uint64_t degree,
	bool scalar_term,
	uint64_t data_dimension,
	const T* correction,
	uint64_t correction_len,
	uint64_t correction_batch_stride,
	uint64_t correction_segment_stride,
	bool time_aug = false,
	bool lead_lag = false,
	T end_time = T(1)
) {
	const uint64_t t_dimension = (correction_len == 0)
		? ((lead_lag ? 2 * dimension : dimension) + (time_aug ? 1 : 0))
		: dimension;
	const uint64_t t_length = (correction_len == 0 && lead_lag) ? (2 * length - 1) : length;
	const uint64_t full_sig_len = host_sig_length(t_dimension, degree);
	const uint64_t sig_stride = scalar_term ? full_sig_len : full_sig_len - 1;
	const uint64_t path_flat_len = dimension * length;

	const cudaStream_t stream = cusig_active_stream();

	if (t_length <= 1 || degree <= 1 || (t_dimension == 1 && correction_len == 0)) {
		const size_t output_size = checked_cuda_size_mul(
			static_cast<size_t>(batch_size), static_cast<size_t>(sig_stride),
			"CUDA signature endpoint output");
		if (output_size == 0) return;
		if (t_length <= 1 && !scalar_term) {
			CUDA_CHECK(cudaMemsetAsync(out, 0, checked_cuda_size_mul(
				output_size, sizeof(T), "CUDA signature trivial output"), stream));
			return;
		}
		const SignaturePath<T> input = {
			dimension, path_flat_len,
			correction_len == 0 ? time_aug : false,
			correction_len == 0 ? lead_lag : false,
			t_length > 1 ? end_time / T(t_length - 1) : T(0)
		};
		signature_endpoint_ker<T><<<make_cuda_1d_grid(output_size, 128), 128, 0, stream>>>(
			path, out, t_dimension, t_length, sig_stride, output_size, input, scalar_term);
		check_cuda_kernel_launch();
		return;
	}

	if (correction_len != 0) {
		auto level_index_host = std::make_unique<uint64_t[]>(degree + 2);
		host_populate_level_index(level_index_host.get(), dimension, degree + 2);
		const size_t level_index_bytes = (degree + 2) * sizeof(uint64_t);
		StreamCudaBuf<uint64_t> d_level_index(level_index_bytes, stream);
		CUDA_CHECK(cudaMemcpyAsync(d_level_index.get(), level_index_host.get(), level_index_bytes, cudaMemcpyHostToDevice, stream));
		const size_t workspace_row = checked_cuda_size_mul(
			5, static_cast<size_t>(full_sig_len), "CUDA signature correction workspace");
		CudaBatchWorkspace<T> workspace(batch_size, workspace_row, "CUDA signature correction workspace");
		const unsigned int threads_per_block = std::min(host_choose_threads_per_block(full_sig_len), 128u);
		for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
			const auto batch_chunk = make_cuda_batch_grid_chunk(1, batch_size, batch_offset, workspace.capacity());
			signature_correction_ker<T><<<batch_chunk.grid, threads_per_block, 0, stream>>>(
				path, out, correction, correction_len,
				correction_batch_stride, correction_segment_stride,
				d_level_index.get(), data_dimension, dimension, length, degree,
				full_sig_len, sig_stride, path_flat_len, workspace.get(),
				scalar_term, batch_chunk.offset, batch_chunk.size);
			batch_offset += batch_chunk.size;
		}
		check_cuda_kernel_launch();
		return;
	}

	const SignaturePath<T> input = {
		dimension, path_flat_len, time_aug, lead_lag,
		t_length > 1 ? end_time / T(t_length - 1) : T(0)
	};
	const int steps = static_cast<int>(t_length - 1);
	const int dim = static_cast<int>(t_dimension);

	if (cuda_horner::try_forward(path, out, batch_size, dim, static_cast<int>(degree),
		steps, sig_stride, input, scalar_term, stream)) return;

	if (degree > MAX_GENERIC_DEGREE)
		throw std::invalid_argument(
			"signature on CUDA requires degree <= 64. "
			"Use CPU or reduce the truncation level.");

	auto li = std::make_unique<uint64_t[]>(degree + 2);
	host_populate_level_index(li.get(), t_dimension, degree + 2);

	const int requested_chunk = (steps < SIG_CHUNK) ? steps : SIG_CHUNK;
	const size_t bytes_per_step = checked_cuda_size_mul(
		static_cast<size_t>(t_dimension), sizeof(T), "CUDA signature");
	const size_t requested_smem = checked_cuda_size_mul(
		static_cast<size_t>(requested_chunk), bytes_per_step, "CUDA signature");
	CudaSharedMemoryLimits smem_limits = { CUDA_BASE_DYNAMIC_SMEM, CUDA_BASE_DYNAMIC_SMEM };
	if (requested_smem > CUDA_BASE_DYNAMIC_SMEM)
		smem_limits = cuda_shared_memory_limits();
	const size_t max_chunk = smem_limits.optin_bytes / bytes_per_step;
	const bool shared_cache_candidate = max_chunk != 0;
	const int chunk_size = shared_cache_candidate
		? static_cast<int>(std::min<size_t>(static_cast<size_t>(requested_chunk), max_chunk))
		: 1;
	const size_t smem = shared_cache_candidate
		? checked_cuda_size_mul(static_cast<size_t>(chunk_size), bytes_per_step, "CUDA signature")
		: 0;

	const uint64_t level_size = host_power(t_dimension, degree);
	const uint64_t level_offset = scalar_term ? li[degree] : li[degree] - 1;
	const unsigned int block = level_size < 128 ? 32 : 128;
	const uint64_t grid_x = (level_size + block - 1) / block;
	const bool use_shared_cache = shared_cache_candidate
		&& (smem <= CUDA_BASE_DYNAMIC_SMEM
			|| try_configure_dynamic_smem(signature_per_word_generic_ker<T, true>, smem, smem_limits));

	for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
		const auto batch_chunk = make_cuda_batch_grid_chunk(grid_x, batch_size, batch_offset);
		if (use_shared_cache) {
			signature_per_word_generic_ker<T, true><<<batch_chunk.grid, block, smem, stream>>>(
				path, out, dim, steps, chunk_size, static_cast<int>(degree),
				sig_stride, level_offset, level_size, input, scalar_term,
				batch_chunk.offset, batch_chunk.size);
		} else {
			signature_per_word_generic_ker<T, false><<<batch_chunk.grid, block, 0, stream>>>(
				path, out, dim, steps, 1, static_cast<int>(degree),
				sig_stride, level_offset, level_size, input, scalar_term,
				batch_chunk.offset, batch_chunk.size);
		}
		batch_offset += batch_chunk.size;
	}
	check_cuda_kernel_launch();
}

template<typename T>
void signature_cuda_(
	const T* path,
	T* out,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t length,
	uint64_t degree,
	bool time_aug,
	bool lead_lag,
	T end_time,
	bool scalar_term,
	const T* correction,
	uint64_t correction_len,
	uint64_t correction_batch_stride,
	uint64_t correction_segment_stride,
	int method,
	uint64_t ps_split
) {
	if (signature_method::use_prefix_suffix<T>(method, ps_split, batch_size, dimension, length, degree,
		time_aug, lead_lag, correction_len, true, false)) {
		if (correction_len) {
			if (!dimension) throw std::invalid_argument("signature_cuda received path of dimension 0");
			validate_signature_correction_args_cuda_(correction, correction_len, dimension, degree, lead_lag);
			signature_prefix_suffix_correction_cuda<false, T>(path, out, nullptr, batch_size, dimension, length, degree,
				time_aug, end_time, scalar_term, cusig_active_stream(), ps_split, correction, correction_len, correction_batch_stride, correction_segment_stride);
			return;
		}
		signature_prefix_suffix_cuda(path, out, batch_size, dimension, length, degree,
			time_aug, lead_lag, end_time, scalar_term, cusig_active_stream(), ps_split);
		return;
	}
	if (dimension == 0) throw std::invalid_argument("signature_cuda received path of dimension 0");
	validate_signature_correction_args_cuda_(correction, correction_len, dimension, degree, lead_lag);
	if (batch_size == 0) return;

	if (correction_len != 0 && (time_aug || lead_lag)) {
		const uint64_t t_dimension = (lead_lag ? 2 * dimension : dimension) + (time_aug ? 1 : 0);
		const uint64_t t_length = lead_lag ? 2 * length - 1 : length;
		const size_t path_stride = checked_cuda_size_mul(
			static_cast<size_t>(length), static_cast<size_t>(dimension), "CUDA signature transformed path");
		const size_t transformed_stride = checked_cuda_size_mul(
			static_cast<size_t>(t_length), static_cast<size_t>(t_dimension), "CUDA signature transformed path");
		const uint64_t full_sig_len = host_sig_length(t_dimension, degree);
		const uint64_t sig_stride = scalar_term ? full_sig_len : full_sig_len - 1;
		CudaBatchWorkspace<T> transformed(batch_size, transformed_stride, "CUDA signature transformed path");
		for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
			const auto chunk = make_cuda_batch_grid_chunk(1, batch_size, batch_offset, transformed.capacity());
			cu_transform_path_<T>(path + chunk.offset * path_stride, transformed.get(), chunk.size,
				dimension, length, time_aug, lead_lag, end_time);
			signature_cuda_core_<T>(transformed.get(), out + chunk.offset * sig_stride, chunk.size,
				t_dimension, t_length, degree, scalar_term, dimension,
				correction + chunk.offset * correction_batch_stride, correction_len,
				correction_batch_stride, correction_segment_stride);
			batch_offset += chunk.size;
		}
	} else {
		signature_cuda_core_<T>(path, out, batch_size, dimension, length, degree,
			scalar_term, dimension, correction, correction_len,
			correction_batch_stride, correction_segment_stride, time_aug, lead_lag, end_time);
	}
}

extern "C" {

	CUSIG_API int signature_cuda_f(
		const float* path, float* out,
		uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree,
		bool time_aug, bool lead_lag, float end_time,
		bool scalar_term,
		const float* correction, uint64_t correction_len,
		uint64_t correction_batch_stride, uint64_t correction_segment_stride,
		int method, uint64_t ps_split
	) noexcept {
		CUDA_SAFE_CALL(signature_cuda_<float>(path, out, batch_size, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term, correction, correction_len, correction_batch_stride, correction_segment_stride, method, ps_split));
	}

	CUSIG_API int signature_cuda_d(
		const double* path, double* out,
		uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree,
		bool time_aug, bool lead_lag, double end_time,
		bool scalar_term,
		const double* correction, uint64_t correction_len,
		uint64_t correction_batch_stride, uint64_t correction_segment_stride,
		int method, uint64_t ps_split
	) noexcept {
		CUDA_SAFE_CALL(signature_cuda_<double>(path, out, batch_size, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term, correction, correction_len, correction_batch_stride, correction_segment_stride, method, ps_split));
	}

}
