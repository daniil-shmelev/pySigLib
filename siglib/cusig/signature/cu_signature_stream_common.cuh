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

#include "signature/cu_signature_horner_common.cuh"
#include "../../shared/signature_rows.h"

// Per-step signatures: one thread per top-level word w, carrying the coefficients
// of the prefixes of w (forward) or their adjoints (backward) through time. Both
// recursions only involve prefixes of w, so words never have to synchronize.
namespace cuda_sig_stream {

constexpr int MAX_DEGREE = 16;
constexpr int MAX_CHUNK = 64;

// The prefixes of a top-level word. Thread w owns prefix k when w is the first
// top-level word that starts with it, so every coefficient has exactly one owner.
template<int N>
struct WordPrefixes {
	int letters[N];
	uint64_t index[N];  // position of each prefix within a signature row
	int first_owned;    // prefixes first_owned..N-1 are owned

	__device__ __forceinline__ void init(uint64_t word, uint64_t dim, uint64_t first_level) {
		uint64_t offset = first_level, size = dim;
		for (int k = 0; k < N - 1; ++k) { offset += size; size *= dim; }
		first_owned = 0;
		bool owned = true;
		for (int k = N - 1; k >= 0; --k) {
			index[k] = offset + word;
			if (!owned && first_owned == 0) first_owned = k + 1;
			const uint64_t parent = word / dim;
			letters[k] = static_cast<int>(word - parent * dim);
			owned = owned && letters[k] == 0;
			word = parent;
			size /= dim;
			offset -= size;
		}
	}
};

template<typename T, int N>
__device__ __forceinline__ void load_increments(
	T* z, const int* letters, const T* cached, const T* path, int step, const SignaturePath<T>& input
) {
	cuda_horner::static_for<N>([&]<int K>() {
		z[K] = cached ? cached[letters[K]] : input.template increment<false>(nullptr, path, step, letters[K]);
	});
}

inline unsigned int sig_stream_block(uint64_t words) {
	return std::min(host_choose_threads_per_block(words), 128u);
}

// Number of steps whose rows of `row_bytes` fit in shared memory, 0 if none do.
inline int sig_stream_chunk(int t_steps, size_t row_bytes) {
	return static_cast<int>(std::min<size_t>(std::min(t_steps, MAX_CHUNK), CUDA_BASE_DYNAMIC_SMEM / row_bytes));
}

// Calls launch<N>() with N = degree <= MAX_DEGREE.
template<int N = 1, typename Launch>
void dispatch_degree(int degree, const Launch& launch) {
	if (degree == N) launch.template operator()<N>();
	else if constexpr (N < MAX_DEGREE) dispatch_degree<N + 1>(degree, launch);
}

}  // namespace cuda_sig_stream

// Whether the signature needs the kernels that combine one general segment exponential at a time.
inline bool use_segment_kernel_(uint64_t degree, uint64_t correction_len, bool stream) {
	return correction_len != 0 || (stream && degree > cuda_sig_stream::MAX_DEGREE);
}
