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

#include "signature/cu_signature_common.cuh"
#include "../../shared/ew_flow.h"
#include "../../shared/signature_rows.h"

namespace cuda_ew {

template<typename T>
struct EwInputs {
	const T* path;
	const T* decay;
	const T* clock;
	SignaturePath<T> input;
	EwLayout layout;
	SignatureRows rows;
	int degree;

	__device__ __forceinline__ T increment(uint64_t batch, uint64_t step, uint64_t channel) const {
		return input.template increment<false>(nullptr, path + batch * input.stride, static_cast<int>(step), static_cast<int>(channel));
	}
};

template<typename T>
EwInputs<T> make_inputs(
	const T* path, const T* decay, const T* clock, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size,
	bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug, T end_time, bool scalar_term, bool stream
) {
	const auto layout = EwLayout::make(dimension, length, degree, block_size, dyadic_order, time_aug, clock != nullptr, batch_decay, batch_clock);
	const auto rows = SignatureRows::make(length, false, host_sig_length(layout.dimension, degree), scalar_term, stream);
	const size_t stride = checked_cuda_size_mul(length, dimension, "CUDA ew_sig");
	const T time_step = rows.steps ? end_time / static_cast<T>(rows.steps) : T(0);
	return { path, decay, clock, { dimension, stride, time_aug, false, time_step }, layout, rows, static_cast<int>(degree) };
}

// The stages of the forward pass, for the paths offset to offset + count.
//
// Writes a table (F, W_1, ..., W_M) for every distinct change of the clock, see EwLayout.
template<typename T>
void compute_tables(const EwInputs<T>& in, T* tables, uint64_t offset, uint64_t count, T* scratch, cudaStream_t stream);

// Writes the increments W_m dX as [count, steps, substeps, dimension].
template<typename T>
void compute_increments(const EwInputs<T>& in, const T* tables, T* increments, uint64_t offset, uint64_t count, cudaStream_t stream);

// Writes the signatures, [count, rows.stride()], for decay blocks of any size, or the gradients of the
// increments given the signatures `sig`. These do not use F, so the gradients of the decay and the clock
// through it are added to their outputs. `clock_out` can be null.
template<typename T>
void compute_weighted_states(const EwInputs<T>& in, T* increments, T* out, uint64_t offset, uint64_t count, T* scratch, cudaStream_t stream);

template<typename T>
void pull_weighted_states(
	const EwInputs<T>& in, T* increments, const T* derivs, const T* sig, T* increment_grads, T* decay_out, T* clock_out,
	uint64_t offset, uint64_t count, T* scratch, cudaStream_t stream);

// Values of scratch space for these two.
template<typename T>
size_t weighted_scratch(const EwInputs<T>& in, uint64_t count, bool backward);

}  // namespace cuda_ew
