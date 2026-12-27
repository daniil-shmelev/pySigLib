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
#include "signature/cu_signature_stream_forward.cuh"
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
	uint64_t data_dimension,
	uint64_t dimension,
	uint64_t degree,
	SignatureRows rows,
	uint64_t path_flat_len,
	T* __restrict__ workspace,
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
	T* my_out = out + batch_idx * rows.stride();
	T* acc = workspace + local_batch_idx * 5 * rows.size;
	T* local = acc + rows.size;
	T* local_log = local + rows.size;
	T* power_prev = local_log + rows.size;
	T* power_curr = power_prev + rows.size;
	extern __shared__ uint64_t level_index[];
	if (tid == 0) populate_level_index_(level_index, dimension, degree);
	__syncthreads();

	for (uint64_t step = 0; step < rows.steps; ++step) {
		const T* seg_corr = my_correction == nullptr ? nullptr
			: my_correction + step * correction_segment_stride;
		build_correction_block_(my_path, step, local_log, seg_corr, correction_len,
			data_dimension, dimension, degree, level_index);
		tensor_exp_block_(local_log, step == 0 ? acc : local, power_prev, power_curr, dimension, degree, level_index);
		if (step > 0) sig_combine_block_(acc, local, degree, level_index);
		rows.store(acc, my_out, step, tid, nthreads);
	}
}

// Rows that depend only on the endpoints of their prefix.
template<typename T>
__global__ void signature_endpoint_ker(
	const T* path,
	T* out,
	uint64_t t_dimension,
	uint64_t output_size,
	SignaturePath<T> input,
	SignatureRows rows
) {
	for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		i < output_size; i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
		const uint64_t word = i % rows.width() + rows.skip;
		if (word == 0) { out[i] = T(1); continue; }
		if (rows.steps == 0) { out[i] = T(0); continue; }
		const uint64_t batch = i / rows.stride();
		const int last = static_cast<int>(rows.first() + i % rows.stride() / rows.width() + 1);
		const T* batch_path = path + batch * input.stride;
		if (t_dimension == 1) {
			const T displacement = batch_path[last] - batch_path[0];
			T value = T(1);
			for (uint64_t k = 1; k <= word; ++k)
				value *= displacement * d_recip_rt<T>(static_cast<int>(k));
			out[i] = value;
		} else {
			const int letter = static_cast<int>(word - 1);
			out[i] = input.at(batch_path, last, letter) - input.at(batch_path, 0, letter);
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
	const SignatureRows& rows,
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
	const uint64_t t_length = rows.steps + 1;
	const uint64_t full_sig_len = rows.size;
	const uint64_t sig_stride = rows.stride();
	const bool scalar_term = rows.skip == 0;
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
			path, out, t_dimension, output_size, input, rows);
		check_cuda_kernel_launch();
		return;
	}

	if (use_segment_kernel_(degree, correction_len, rows.stream)) {
		const size_t workspace_row = checked_cuda_size_mul(
			5, static_cast<size_t>(full_sig_len), "CUDA signature correction workspace");
		CudaBatchWorkspace<T> workspace(batch_size, workspace_row, "CUDA signature correction workspace");
		const unsigned int threads_per_block = std::min(host_choose_threads_per_block(full_sig_len), 128u);
		for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
			const auto batch_chunk = make_cuda_batch_grid_chunk(1, batch_size, batch_offset, workspace.capacity());
			signature_correction_ker<T><<<batch_chunk.grid, threads_per_block, (degree + 2) * sizeof(uint64_t), stream>>>(
				path, out, correction, correction_len,
				correction_batch_stride, correction_segment_stride,
				data_dimension, dimension, degree,
				rows, path_flat_len, workspace.get(),
				batch_chunk.offset, batch_chunk.size);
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

	if (rows.stream) {
		cuda_sig_stream::forward(path, out, batch_size, dim, static_cast<int>(degree), rows, input, stream);
		return;
	}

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
	uint64_t ps_split,
	bool stream
) {
	method = signature_method::select_stream(method, stream);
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
	const uint64_t t_dimension = (lead_lag ? 2 * dimension : dimension) + (time_aug ? 1 : 0);
	const auto rows = SignatureRows::make(length, lead_lag, host_sig_length(t_dimension, degree), scalar_term, stream);
	if (batch_size == 0 || rows.stride() == 0) return;

	if (use_segment_kernel_(degree, correction_len, stream) && (time_aug || lead_lag)) {
		const uint64_t t_length = lead_lag ? 2 * length - 1 : length;
		const size_t path_stride = checked_cuda_size_mul(
			static_cast<size_t>(length), static_cast<size_t>(dimension), "CUDA signature transformed path");
		const size_t transformed_stride = checked_cuda_size_mul(
			static_cast<size_t>(t_length), static_cast<size_t>(t_dimension), "CUDA signature transformed path");
		CudaBatchWorkspace<T> transformed(batch_size, transformed_stride, "CUDA signature transformed path");
		for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
			const auto chunk = make_cuda_batch_grid_chunk(1, batch_size, batch_offset, transformed.capacity());
			cu_transform_path_<T>(path + chunk.offset * path_stride, transformed.get(), chunk.size,
				dimension, length, time_aug, lead_lag, end_time);
			signature_cuda_core_<T>(transformed.get(), out + chunk.offset * rows.stride(), chunk.size,
				t_dimension, t_length, degree, rows, dimension,
				correction_len == 0 ? nullptr : correction + chunk.offset * correction_batch_stride, correction_len,
				correction_batch_stride, correction_segment_stride);
			batch_offset += chunk.size;
		}
	} else {
		signature_cuda_core_<T>(path, out, batch_size, dimension, length, degree,
			rows, dimension, correction, correction_len,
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
		int method, uint64_t ps_split, bool stream
	) noexcept {
		CUDA_SAFE_CALL(signature_cuda_<float>(path, out, batch_size, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term, correction, correction_len, correction_batch_stride, correction_segment_stride, method, ps_split, stream));
	}

	CUSIG_API int signature_cuda_d(
		const double* path, double* out,
		uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree,
		bool time_aug, bool lead_lag, double end_time,
		bool scalar_term,
		const double* correction, uint64_t correction_len,
		uint64_t correction_batch_stride, uint64_t correction_segment_stride,
		int method, uint64_t ps_split, bool stream
	) noexcept {
		CUDA_SAFE_CALL(signature_cuda_<double>(path, out, batch_size, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term, correction, correction_len, correction_batch_stride, correction_segment_stride, method, ps_split, stream));
	}

}
