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

template<typename T, int N>
__global__ __launch_bounds__(128)
void sig_stream_forward_ker(
	const T* __restrict__ path,
	T* __restrict__ out,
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
	T* row = out + b * rows.stride();

	extern __shared__ char smem[];
	T* inc = reinterpret_cast<T*>(smem);
	const int block_steps = chunk ? chunk : t_steps;

	WordPrefixes<N> w;
	if (active) w.init(word, t_dim, 1 - rows.skip);
	T s[N];
	cuda_horner::static_for<N>([&]<int K>() { s[K] = T(0); });

	for (int t0 = 0; t0 < t_steps; t0 += block_steps) {
		const int cnt = min(block_steps, t_steps - t0);
		if (chunk) {
			__syncthreads();
			cuda_horner::load_inc_chunk_(inc, bp, input, t_dim, t0, cnt, threadIdx.x, blockDim.x);
			__syncthreads();
		}
		if (!active) continue;
		for (int i = 0; i < cnt; ++i, row += rows.width()) {
			T z[N];
			load_increments<T, N>(z, w.letters, chunk ? inc + i * t_dim : nullptr, bp, t0 + i, input);
			cuda_horner::horner_prefix_step_<T, N>(s, z);
			cuda_horner::static_for<N>([&]<int K>() {
				if (K >= w.first_owned) row[w.index[K]] = s[K];
			});
			if (rows.skip == 0 && word == 0) row[0] = T(1);
		}
	}
}

template<typename T>
void forward(
	const T* path,
	T* out,
	uint64_t batch_size,
	int t_dim,
	int degree,
	const SignatureRows& rows,
	const SignaturePath<T>& input,
	cudaStream_t stream
) {
	const int steps = static_cast<int>(rows.steps);
	dispatch_degree(degree, [&]<int N>() {
		const uint64_t words = host_power(t_dim, N);
		const unsigned int block = sig_stream_block(words);
		const size_t row_bytes = t_dim * sizeof(T);
		const int chunk = sig_stream_chunk(steps, row_bytes);
		for (uint64_t offset = 0; offset < batch_size;) {
			const auto batch = make_cuda_batch_grid_chunk((words + block - 1) / block, batch_size, offset);
			sig_stream_forward_ker<T, N><<<batch.grid, block, chunk * row_bytes, stream>>>(
				path, out, t_dim, steps, chunk, words, rows, input, batch.offset, batch.size);
			offset += batch.size;
		}
	});
	check_cuda_kernel_launch();
}

}  // namespace cuda_sig_stream
