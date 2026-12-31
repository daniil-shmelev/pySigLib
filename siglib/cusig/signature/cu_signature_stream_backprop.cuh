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

#include "signature/cu_signature_stream_common.cuh"

namespace cuda_sig_stream {

// Writes each word's share of the increment gradients. A word adds sig_derivs for the
// prefixes it owns only, so the shares sum to the full gradient.
template<typename T, int N>
__global__ __launch_bounds__(128)
void sig_stream_backward_ker(
	const T* __restrict__ path,
	const T* __restrict__ sig,
	const T* __restrict__ sig_derivs,
	T* __restrict__ inc_grads,
	int t_dim,
	int t_steps,
	int chunk,
	uint64_t words,
	SignatureRows rows,
	SignaturePath<T> input,
	uint64_t batch_offset,
	uint64_t count
) {
	const uint64_t local_b = cuda_batch_index();
	if (local_b >= count) return;
	const uint64_t b = batch_offset + local_b;
	const uint64_t word = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const bool active = word < words;
	const T* bp = path + b * input.stride;
	const T* my_sig = sig + b * rows.stride();
	const T* my_derivs = sig_derivs + b * rows.stride();
	T* out = inc_grads + local_b * static_cast<uint64_t>(t_steps) * t_dim;

	extern __shared__ char smem[];
	T* inc = reinterpret_cast<T*>(smem);
	const int num_warps = blockDim.x >> 5, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
	T* warp_grads = inc + chunk * t_dim;  // [num_warps, chunk, t_dim]
	const int block_steps = chunk ? chunk : t_steps;

	WordPrefixes<N> w;
	if (active) w.init(word, t_dim, 1 - rows.skip);
	T adj[N];
	cuda_horner::static_for<N>([&]<int K>() { adj[K] = T(0); });

	for (int end = t_steps; end > 0; end -= block_steps) {
		const int t0 = max(end - block_steps, 0), cnt = end - t0;
		if (chunk) {
			__syncthreads();
			cuda_horner::load_inc_chunk_(inc, bp, input, t_dim, t0, cnt, threadIdx.x, blockDim.x);
			__syncthreads();
		}
		for (int i = cnt - 1; i >= 0; --i) {
			const int t = t0 + i;
			T pg[N];
			if (active) {
				const T* deriv_row = my_derivs + rows.offset(t);
				const T* prev_row = t > 0 ? my_sig + rows.offset(t - 1) : nullptr;
				T z[N], s[N];
				load_increments<T, N>(z, w.letters, chunk ? inc + i * t_dim : nullptr, bp, t, input);
				cuda_horner::static_for<N>([&]<int K>() {
					if (K >= w.first_owned) adj[K] += deriv_row[w.index[K]];
					// The pullback reads the previous signature through degree N - 1.
					s[K] = (t > 0 && K < N - 1) ? prev_row[w.index[K]] : T(0);
				});
				cuda_horner::horner_prefix_pullback_<T, N>(s, z, adj, pg);
			}
			if (!chunk) {
				if (active) {
					cuda_horner::static_for<N>([&]<int K>() {
						myAtomicAdd(&out[static_cast<uint64_t>(t) * t_dim + w.letters[K]], pg[K]);
					});
				}
				continue;
			}
			for (int letter = 0; letter < t_dim; ++letter) {
				T value = T(0);
				if (active) {
					cuda_horner::static_for<N>([&]<int K>() {
						if (w.letters[K] == letter) value += pg[K];
					});
				}
				for (int shift = 16; shift > 0; shift >>= 1)
					value += __shfl_down_sync(0xffffffff, value, shift);
				if (lane == 0) warp_grads[(warp * chunk + i) * t_dim + letter] = value;
			}
		}
		if (chunk) {
			__syncthreads();
			for (int j = threadIdx.x; j < cnt * t_dim; j += blockDim.x) {
				T value = T(0);
				for (int k = 0; k < num_warps; ++k) value += warp_grads[k * chunk * t_dim + j];
				myAtomicAdd(&out[static_cast<uint64_t>(t0) * t_dim + j], value);
			}
		}
	}
}

template<typename T>
void backward(
	const T* path,
	T* out,
	const T* sig_derivs,
	const T* sig,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t length,
	int t_dim,
	int degree,
	const SignatureRows& rows,
	bool time_aug,
	bool lead_lag,
	T end_time,
	cudaStream_t stream
) {
	if (length == 0) return;
	const size_t path_stride = checked_cuda_size_mul(length, dimension, "CUDA signature stream backprop");
	if (length == 1 || degree == 0) {
		CUDA_CHECK(cudaMemsetAsync(out, 0, batch_size * path_stride * sizeof(T), stream));
		check_cuda_kernel_launch();
		return;
	}

	const SignaturePath<T> input = { dimension, path_stride, time_aug, lead_lag, end_time / T(rows.steps) };
	const int steps = static_cast<int>(rows.steps);

	dispatch_degree(degree, [&]<int N>() {
		const uint64_t words = host_power(t_dim, N);
		const unsigned int block = sig_stream_block(words);
		const size_t row_bytes = (1 + block / 32) * t_dim * sizeof(T);
		const int chunk = sig_stream_chunk(steps, row_bytes);
		const size_t grads_row = checked_cuda_size_mul(rows.steps, t_dim, "CUDA signature stream backprop");
		CudaBatchWorkspace<T> inc_grads(batch_size, grads_row, "CUDA signature stream backprop");
		for (uint64_t offset = 0; offset < batch_size;) {
			const auto batch = make_cuda_batch_grid_chunk((words + block - 1) / block, batch_size, offset, inc_grads.capacity());
			CUDA_CHECK(cudaMemsetAsync(inc_grads.get(), 0, batch.size * grads_row * sizeof(T), stream));
			sig_stream_backward_ker<T, N><<<batch.grid, block, chunk * row_bytes, stream>>>(
				path, sig, sig_derivs, inc_grads.get(), t_dim, steps, chunk, words, rows,
				input, batch.offset, batch.size);
			const auto convert = make_cuda_batch_grid_chunk((path_stride + 255) / 256, batch_size, offset, batch.size);
			increment_to_path_grad_batch_ker<T><<<convert.grid, 256, 0, stream>>>(
				inc_grads.get(), out, static_cast<int>(length), t_dim, input, convert.offset, convert.size);
			offset += batch.size;
		}
	});
	check_cuda_kernel_launch();
}

}  // namespace cuda_sig_stream
