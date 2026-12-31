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

#ifdef __CUDACC__
#define SIGNATURE_ROWS_FN __host__ __device__ __forceinline__
#else
#define SIGNATURE_ROWS_FN inline
#endif

// Every signature is a running product over the segments of a path. A kernel keeps the state
// after the last segment or, with `stream`, after every segment. This is the layout of the rows
// it keeps, shared by all signature types on CPU and CUDA.
//
// Forward kernels call store() after each segment. Backward kernels start from a zero adjoint and
// call add() and load() before reversing each segment. All three skip steps without a row. On CUDA,
// a block shares the work by passing each thread's index and the number of threads.
struct SignatureRows {
	uint64_t steps;  // segments in the path
	uint64_t size;   // values in the running state
	uint64_t skip;   // leading values of the state left out of a row: 1 without the scalar term
	bool stream;

	// Rows for paths of `length` points before any transform.
	static SignatureRows make(uint64_t length, bool lead_lag, uint64_t size, bool scalar_term, bool stream) {
		return { length > 1 ? (lead_lag ? 2 : 1) * (length - 1) : 0, size, scalar_term ? 0u : 1u, stream };
	}

	SIGNATURE_ROWS_FN uint64_t count() const { return stream ? steps : 1; }
	SIGNATURE_ROWS_FN uint64_t width() const { return size - skip; }
	SIGNATURE_ROWS_FN uint64_t stride() const { return count() * width(); }  // values per path
	SIGNATURE_ROWS_FN uint64_t first() const { return stream ? 0 : steps - 1; }  // first step with a row
	SIGNATURE_ROWS_FN bool keeps(uint64_t step) const { return step >= first(); }
	SIGNATURE_ROWS_FN uint64_t offset(uint64_t step) const { return (step - first()) * width(); }

	// Where to build up the state. With the scalar term the last row has room for it, otherwise use `buffer`.
	template<typename T>
	SIGNATURE_ROWS_FN T* state(T* out, T* buffer) const { return skip == 0 ? out + offset(steps - 1) : buffer; }

	template<typename T>
	SIGNATURE_ROWS_FN void store(const T* state, T* out, uint64_t step, uint64_t thread = 0, uint64_t threads = 1) const {
		if (!keeps(step)) return;
		T* const row = out + offset(step);
		if (row == state) return;
		for (uint64_t i = thread; i < width(); i += threads) row[i] = state[skip + i];
	}

	template<typename T>
	SIGNATURE_ROWS_FN void add(const T* derivs, T* adjoint, uint64_t step, uint64_t thread = 0, uint64_t threads = 1) const {
		if (!keeps(step)) return;
		const T* const row = derivs + offset(step);
		for (uint64_t i = thread; i < width(); i += threads) adjoint[skip + i] += row[i];
	}

	// Reads the state up to `end`, for kernels that do not need its top level.
	template<typename T>
	SIGNATURE_ROWS_FN void load(const T* sig, T* state, uint64_t step, uint64_t thread = 0, uint64_t threads = 1, uint64_t end = UINT64_MAX) const {
		if (!keeps(step)) return;
		const T* const row = sig + offset(step);
		const uint64_t values = end < size ? end - skip : width();
		for (uint64_t i = thread; i < values; i += threads) state[skip + i] = row[i];
	}
};
