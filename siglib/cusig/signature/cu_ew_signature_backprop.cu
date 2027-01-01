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
#include "signature/cu_ew_signature_spans.cuh"
#include "common/cu_macros.h"

namespace cuda_ew {

// What the kernels read and write. The fast ones need no increments, and both pointers to them are null.
template<typename T>
struct BackwardData {
	const T* tables;
	const T* increments;     // [count, steps, substeps, dimension]
	const T* states;         // the signatures of all segments
	const T* derivs;
	T* increment_grads;      // like increments
	T* decay_grads;          // of F, [count, tables per path, blocks, block, block], or null if it is not used
};

// The gradients of the states before the spans from the derivatives of the states in them.
template<typename T, int N, int B>
__global__ void ew_span_grads_ker(
	EwLayout layout, SignatureRows rows, Spans spans, BackwardData<T> data, SigRows<T> out, uint64_t words, uint64_t first, uint64_t count
) {
	const uint64_t index = thread_index(first);
	if (index >= count) return;
	const BlockWord<N, B> w(index % words, layout);
	const WordOps<T, N, B> ops{ w };
	const uint64_t task = index / words, batch = spans.path(task), begin = spans.begin(task), end = min(begin + spans.steps, layout.steps);
	T grad[level_offset(B, N + 1)] = {}, decay[N * B * B], z[N * B];
	for (uint64_t step = end; step-- > begin;) {
		const T* const row = data.derivs + batch * rows.stride() + rows.offset(step) - rows.skip;
		w.each_owned([&](uint32_t i, uint64_t position) { grad[i] += row[position]; });
		for (uint64_t m = layout.substeps; m-- > 0;) {
			ops.gather(z, data.increments + ((batch * layout.steps + step) * layout.substeps + m) * layout.dimension);
			ops.template pull_exp<false>(nullptr, z, grad, nullptr);
		}
		if (step + 1 == end || layout.step_tables) load_decay(decay, w, data.tables, layout, layout.table(batch, step));
		ops.template apply_decay<true>(grad, decay);
	}
	w.each_value([&](uint32_t i, uint64_t position) { myAtomicAdd(out.at(task, 0) + position - 1, grad[i]); });
}

// `end_grads` holds the gradients of the states after the spans from outside of them, or is null for a single span.
// The sums over a warp need all lanes to take the same steps. So the last spans also go through segments past the end
// of the path, which stand for its last one. The gradients are still zero there, and so is all that they add.
template<typename T, int N, int B>
__global__ void ew_backward_ker(
	EwLayout layout, SignatureRows rows, Spans spans, BackwardData<T> data, SigRows<const T> end_grads,
	uint64_t words, uint64_t first, uint64_t count
) {
	// All lanes take part in the sums over a warp. Those without a word contribute zeros.
	const uint64_t index = thread_index(first), task = index < count ? index / words : 0, batch = spans.path(task), begin = spans.begin(task);
	const BlockWord<N, B> w(index < count ? index % words : 0, layout);
	const WordOps<T, N, B> ops{ w };
	WarpSums<N> sums;
	sums.init([&](int k) { return task * layout.blocks() + w.letters[k]; });
	// Adds the sum over the warp of vectors of size SIZE for the letters of the word to an array of vectors for all letters
	auto add = [&]<int SIZE>(Const<SIZE>, T* out, T* values) {
		sums.template reduce<N * SIZE>(values, [](int i) { return i / SIZE; });
		static_for<N * SIZE>([&]<int I>() { if (sums.sums[I / SIZE].last) myAtomicAdd(out + w.letters[I / SIZE] * SIZE + I % SIZE, values[I]); });
	};
	constexpr int STATE = level_offset(B, N + 1);
	T grad[STATE] = {}, s[STATE], previous[STATE];  // the gradient, and the states after and before the segment
	T decay[N * B * B], decay_grad[N * B * B] = {}, z[N * B];

	const uint64_t substeps = layout.substeps, step_size = substeps * layout.dimension;
	data.increments += batch * layout.steps * step_size;
	data.increment_grads += batch * layout.steps * step_size;
	data.decay_grads += batch * layout.path_tables() * layout.decay_size();
	data.states += batch * rows.stride();
	data.derivs += batch * rows.stride();

	auto load_state_before = [&](T* out, uint64_t segment) {
		const T* const row = segment == 0 ? nullptr : data.states + rows.offset(min(segment, layout.steps) - 1) - rows.skip;
		w.each_value([&](uint32_t i, uint64_t position) { out[i] = segment == 0 ? T(0) : row[position]; });
	};
	load_state_before(s, begin + spans.steps);
	if (index < count && end_grads.data != nullptr)
		w.each_owned([&](uint32_t i, uint64_t position) { grad[i] = end_grads.at(task, 0)[position - 1]; });

	for (uint64_t i = spans.steps; i-- > 0;) {
		const uint64_t segment = begin + i, step = min(segment, layout.steps - 1);
		if (index < count && segment == step) {
			const T* const row = data.derivs + rows.offset(step) - rows.skip;
			w.each_owned([&](uint32_t i, uint64_t position) { grad[i] += row[position]; });
		}
		for (uint64_t m = substeps; m-- > 0;) {
			const uint64_t offset = (step * substeps + m) * layout.dimension;
			T z_grad[N * B] = {};
			ops.gather(z, data.increments + offset);
			ops.template multiply_exp<-1, N - 1>(s, z);
			ops.template pull_exp<true>(s, z, grad, z_grad);
			add(Const<B>{}, data.increment_grads + offset, z_grad);
		}
		if (i + 1 == spans.steps || layout.step_tables) load_decay(decay, w, data.tables, layout, layout.table(batch, step));
		load_state_before(previous, segment);
		ops.pull_decay(previous, decay, grad, decay_grad);
		if (layout.step_tables || i == 0) {
			add(Const<B * B>{}, data.decay_grads + layout.step_tables * step * layout.decay_size(), decay_grad);
			static_for<N * B * B>([&]<int I>() { decay_grad[I] = T(0); });
		}
		unrolled(STATE, [&](uint32_t v) { s[v] = previous[v]; });
	}
}

// Adds the gradients of the path and the tables, or those of the increments and F if those are not null.
template<typename T>
void pull_states(
	const EwInputs<T>& in, const BackwardData<T>& data, T* path_out, T* table_grads, uint64_t offset, uint64_t count, T* scratch, cudaStream_t stream
) {
	const EwLayout& layout = in.layout;
	const Spans spans = in.spans(count);
	const uint64_t words = host_power(layout.blocks(), in.degree), total = checked_cuda_size_mul(spans.tasks(), words, "CUDA ew_sig_backprop"), width = in.rows.size - 1;
	const bool fast = data.increments == nullptr;
	Arena<T> arena{ scratch };
	const SpanScan<T> scan(in, offset, spans, true, arena, stream);
	if (spans.bits != 0) {
		if (fast) run_fast<T>(in, spans, data.tables, nullptr, scan.span_signatures(), nullptr, offset, stream);
		else run_words<T>(in, spans, data.tables, data.increments, nullptr, scan.span_signatures(), nullptr, stream);
		scan.join();
		fill_zero(scan.span_grads(), spans.tasks() * width, stream);
		if (fast) pull_fast<T, false>(in, spans, data.tables, data.states, data.derivs, nullptr, scan.span_grads(), nullptr, nullptr, offset, stream);
		else dispatch_word(layout.block, in.degree, [&]<int N, int B>() {
			launch_threads(total, [&](uint64_t first, unsigned int grid, unsigned int threads) {
				ew_span_grads_ker<T, N, B><<<grid, threads, 0, stream>>>(
					layout, in.rows, spans, data, one_row(scan.span_grads(), width, spans.tasks()), words, first, total);
			});
		});
		scan.ends(scan.edges);
	}
	if (fast) return pull_fast<T, true>(in, spans, data.tables, data.states, data.derivs, scan.edges, nullptr, path_out, table_grads, offset, stream);
	dispatch_word(layout.block, in.degree, [&]<int N, int B>() {
		launch_threads(total, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_backward_ker<T, N, B><<<grid, threads, 0, stream>>>(
				layout, in.rows, spans, data, one_row<const T>(scan.edges, width, spans.tasks()), words, first, total);
		});
	});
}

// Writes the gradients of the paths from those of the increments W_m dX.
template<typename T>
__global__ void ew_path_grad_ker(EwInputs<T> in, BackwardData<T> data, T* __restrict__ out, uint64_t offset, uint64_t first, uint64_t count) {
	const uint64_t index = thread_index(first);
	if (index >= count) return;
	const EwLayout& layout = in.layout;
	const uint64_t channel = index % in.input.dimension, row = index / in.input.dimension;
	const uint64_t batch = row / (layout.steps + 1), point = row % (layout.steps + 1), b = layout.block, block = channel / b;
	T result = T(0);
	for (uint64_t side = 0; side < 2; ++side) {
		const uint64_t step = point - 1 + side;  // the segments before and after the point
		if (step >= layout.steps) continue;
		const T* const w = table_block(data.tables, layout, layout.table(batch, step), block) + layout.matrix() + channel % b;
		const T* const grads = data.increment_grads + (batch * layout.steps + step) * layout.substeps * layout.dimension + block * b;
		T sum = T(0);
		for (uint64_t m = 0; m < layout.substeps; ++m)
			for (uint64_t i = 0; i < b; ++i) sum = fma(w[(m * b + i) * b], grads[m * layout.dimension + i], sum);
		result += side == 0 ? sum : -sum;
	}
	out[offset * in.input.stride + index] = result;
}

// Adds the gradients of the tables, [tables, blocks, 1 + substeps, block, block]. `parts` threads share the segments
// of an element.
template<typename T>
__global__ void ew_table_grad_ker(EwInputs<T> in, BackwardData<T> data, T* __restrict__ out, uint64_t offset, uint64_t parts, uint64_t first, uint64_t count) {
	const uint64_t thread = thread_index(first), index = thread % count, part = thread / count;
	if (part >= parts) return;
	const EwLayout& layout = in.layout;
	const uint64_t rows = layout.path_tables(), segments = layout.step_tables ? 1 : layout.steps;
	const uint64_t element = index % layout.table_size(), row = index / layout.table_size(), batch = row / rows, begin = row % rows;
	const uint64_t b = layout.block, column = element % b, i = element / b % b, m = element / layout.matrix() % (1 + layout.substeps);
	const uint64_t block = element / (layout.matrix() * (1 + layout.substeps));
	T sum = T(0);
	if (m == 0) sum = data.decay_grads == nullptr || part != 0 ? T(0) : data.decay_grads[row * layout.decay_size() + (block * b + i) * b + column];
	else {
		const T* grad = data.increment_grads + ((batch * layout.steps + begin + part) * layout.substeps + m - 1) * layout.dimension + block * b + i;
		const uint64_t stride = parts * layout.substeps * layout.dimension;
		const uint32_t terms = static_cast<uint32_t>((segments - part + parts - 1) / parts);
#pragma unroll 4
		for (uint32_t t = 0; t < terms; ++t, grad += stride)
			sum = fma(*grad, in.increment(offset + batch, begin + part + t * parts, block * b + column), sum);
	}
	myAtomicAdd(out + layout.table(batch, begin) * layout.table_size() + element, sum);
}

template<typename T>
struct TableBackward {
	EwInputs<T> in;
	const T* tables;
	T* table_grads;
	T* decay_out;
	T* clock_out;
	uint64_t offset;

	template<class Ops>
	__device__ void operator()(const Ops& ops, uint64_t table, uint64_t block, T* scratch) const {
		const EwLayout& layout = in.layout;
		const uint64_t path = offset + layout.table_path(table), point = path * layout.clock_stride + layout.table_step(table);
		pull_flow(ops, in, path * layout.decay_stride + block * layout.matrix(), clock_step(in, offset, table), layout.substeps,
			table_block(tables, layout, table, block), table_block(table_grads, layout, table, block), scratch, decay_out, clock_out, point, point + 1);
	}
};

template<typename T>
struct BackwardArrays {
	static constexpr bool BACKWARD = true;
	T *tables, *table_grads, *increments, *increment_grads, *decay_grads, *scratch;
	size_t increment_values, decay_values;  // per path

	BackwardArrays(const EwInputs<T>& in, uint64_t count, Arena<T>& arena) {
		const EwLayout& layout = in.layout;
		const bool fast = uses_fast(in, true), weighted = uses_weighted_path(in, true);
		const uint64_t table_count = layout.tables(count);
		increment_values = fast || fuses_weighting(in) ? 0 : checked_cuda_size_mul(layout.steps * layout.substeps, layout.dimension, "CUDA ew_sig_backprop");
		decay_values = fast || weighted ? 0 : layout.path_tables() * layout.decay_size();
		tables = arena.take(table_count, layout.table_size());
		table_grads = arena.take(table_count, layout.table_size());
		increments = arena.take(count, increment_values);
		increment_grads = arena.take(count, increment_values);
		decay_grads = arena.take(count, decay_values);
		scratch = arena.take(std::max(table_scratch<T>(layout, table_count, true), weighted ? weighted_scratch(in, count, true) : SpanScan<T>::values(in, count, true)));
	}
};

template<typename T>
void ew_sig_backprop_cuda_(
	const T* path, const T* decay, const T* clock, T* path_out, T* decay_out, T* clock_out, const T* sig_derivs, const T* sig,
	uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock,
	uint64_t dyadic_order, bool time_aug, T end_time, bool scalar_term, bool stream
) {
	auto in = make_inputs(path, decay, clock, dimension, length, degree, block_size, batch_decay, batch_clock,
		dyadic_order, time_aug, end_time, scalar_term, stream);
	const char* const name = "CUDA ew_sig_backprop";
	const cudaStream_t cuda_stream = cusig_active_stream();
	const EwLayout& layout = in.layout;
	fill_zero(decay_out, checked_cuda_size_mul(batch_decay ? batch_size : 1, layout.decay_size(), name), cuda_stream);
	if (clock == nullptr) clock_out = nullptr;
	else fill_zero(clock_out, checked_cuda_size_mul(batch_clock ? batch_size : 1, length, name), cuda_stream);
	if (batch_size == 0 || layout.steps == 0 || degree == 0) {
		fill_zero(path_out, checked_cuda_size_mul(batch_size, in.input.stride, name), cuda_stream);
		return;
	}

	const bool own_tables = layout.batch_tables != 0;
	const bool weighted = uses_weighted_path(in, true);
	auto start_tables = [&](const BackwardArrays<T>& arrays, uint64_t offset, uint64_t count) {
		compute_tables(in, arrays.tables, offset, count, arrays.scratch, cuda_stream);
		fill_zero(arrays.table_grads, layout.tables(count) * layout.table_size(), cuda_stream);
	};
	auto pull_tables = [&](const BackwardArrays<T>& arrays, uint64_t offset, uint64_t count) {
		launch_tables<T, ew_flow::BACKWARD_SCRATCH>(layout, layout.tables(count), arrays.scratch,
			TableBackward<T>{ in, arrays.tables, arrays.table_grads, decay_out, clock_out, offset }, cuda_stream);
	};
	for_each_chunk<BackwardArrays<T>>(in, batch_size, cuda_stream, [&](const BackwardArrays<T>& arrays) {
		if (!own_tables) start_tables(arrays, 0, 1);
	}, [&](const BackwardArrays<T>& arrays, uint64_t offset, uint64_t count) {
		const uint64_t row = offset * in.rows.stride(), values = count * in.input.stride;
		const BackwardData<T> data{ arrays.tables, arrays.increments, sig + row, sig_derivs + row, arrays.increment_grads, arrays.decay_grads };
		if (own_tables) start_tables(arrays, offset, count);
		if (arrays.increments == nullptr) fill_zero(path_out + offset * in.input.stride, values, cuda_stream);
		else compute_increments(in, arrays.tables, arrays.increments, offset, count, cuda_stream);
		if (weighted) pull_weighted_states(in, arrays.tables, arrays.increments, data.derivs, data.states, arrays.increment_grads,
			path_out, arrays.table_grads, decay_out, clock_out, offset, count, arrays.scratch, cuda_stream);
		else {
			fill_zero(arrays.increment_grads, count * arrays.increment_values, cuda_stream);
			fill_zero(arrays.decay_grads, count * arrays.decay_values, cuda_stream);
			pull_states(in, data, path_out, arrays.table_grads, offset, count, arrays.scratch, cuda_stream);
		}
		if (arrays.increments != nullptr) {
			launch_threads(values, [&](uint64_t first, unsigned int grid, unsigned int threads) {
				ew_path_grad_ker<T><<<grid, threads, 0, cuda_stream>>>(in, data, path_out, offset, first, values);
			});
			const uint64_t table_values = count * layout.path_tables() * layout.table_size();
			const uint64_t parts = split_parts(table_values, layout.step_tables ? 1 : layout.steps);
			launch_threads(table_values * parts, [&](uint64_t first, unsigned int grid, unsigned int threads) {
				ew_table_grad_ker<T><<<grid, threads, 0, cuda_stream>>>(in, data, arrays.table_grads, offset, parts, first, table_values);
			});
		}
		if (own_tables) pull_tables(arrays, offset, count);
		else if (offset + count == batch_size) pull_tables(arrays, 0, 1);
	});
	check_cuda_kernel_launch();
}

}  // namespace cuda_ew

extern "C" {

	CUSIG_API int ew_sig_backprop_cuda_f(const float* path, const float* decay, const float* clock, float* path_out, float* decay_out, float* clock_out, const float* sig_derivs, const float* sig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug, float end_time, bool scalar_term, bool stream) noexcept {
		CUDA_SAFE_CALL(cuda_ew::ew_sig_backprop_cuda_(path, decay, clock, path_out, decay_out, clock_out, sig_derivs, sig, batch_size, dimension, length, degree, block_size, batch_decay, batch_clock, dyadic_order, time_aug, end_time, scalar_term, stream));
	}

	CUSIG_API int ew_sig_backprop_cuda_d(const double* path, const double* decay, const double* clock, double* path_out, double* decay_out, double* clock_out, const double* sig_derivs, const double* sig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug, double end_time, bool scalar_term, bool stream) noexcept {
		CUDA_SAFE_CALL(cuda_ew::ew_sig_backprop_cuda_(path, decay, clock, path_out, decay_out, clock_out, sig_derivs, sig, batch_size, dimension, length, degree, block_size, batch_decay, batch_clock, dyadic_order, time_aug, end_time, scalar_term, stream));
	}

}
