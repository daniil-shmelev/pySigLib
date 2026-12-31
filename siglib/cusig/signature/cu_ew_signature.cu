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

namespace fast_fwd {
template<typename T>
void compute_fast_states(
	const EwInputs<T>& in, const T* tables, T* out, uint64_t offset, uint64_t count, T* scratch, cudaStream_t stream
);
}  // namespace fast_fwd

DeviceWorkspacePool<std::unique_ptr<CudaBatchWorkspace<std::byte>>>& ew_workspaces() {
	static DeviceWorkspacePool<std::unique_ptr<CudaBatchWorkspace<std::byte>>> workspaces;
	return workspaces;
}

template<typename T>
struct TableForward {
	EwInputs<T> in;
	T* tables;
	uint64_t offset;

	template<class Ops>
	__device__ void operator()(const Ops& ops, uint64_t table, uint64_t block, T* scratch) const {
		const EwLayout& layout = in.layout;
		const T* const decay = in.decay + (offset + layout.table_path(table)) * layout.decay_stride + block * layout.matrix();
		ew_flow::forward(ops, decay, clock_step(in, offset, table), layout.substeps, table_block(tables, layout, table, block), scratch);
	}
};

template<typename T>
void compute_tables(const EwInputs<T>& in, T* tables, uint64_t offset, uint64_t count, T* scratch, cudaStream_t stream) {
	launch_tables<T, ew_flow::FORWARD_SCRATCH>(in.layout, in.layout.tables(count), scratch, TableForward<T>{ in, tables, offset }, stream);
}

// A thread takes a channel of a segment.
template<typename T>
__global__ void ew_increments_ker(EwInputs<T> in, const T* __restrict__ tables, T* __restrict__ out, uint64_t offset, uint64_t first, uint64_t count) {
	const uint64_t index = thread_index(first);
	if (index >= count) return;
	const EwLayout& layout = in.layout;
	const uint64_t channel = index % layout.dimension, segment = index / layout.dimension, batch = segment / layout.steps, step = segment % layout.steps;
	const uint32_t b = static_cast<uint32_t>(layout.block), substeps = static_cast<uint32_t>(layout.substeps);
	const uint64_t block = channel / b;
	const T* row = table_block(tables, layout, layout.table(batch, step), block) + layout.matrix() + channel % b * b;
	out += segment * substeps * layout.dimension + channel;
	for (uint32_t m = 0; m < substeps; ++m, row += layout.matrix(), out += layout.dimension) {
		T sum = T(0);
		for (uint32_t c = 0; c < b; ++c) sum = fma(row[c], in.increment(offset + batch, step, block * b + c), sum);
		*out = sum;
	}
}

template<typename T>
void compute_increments(const EwInputs<T>& in, const T* tables, T* increments, uint64_t offset, uint64_t count, cudaStream_t stream) {
	const uint64_t channels = count * in.layout.steps * in.layout.dimension;
	launch_threads(channels, [&](uint64_t first, unsigned int grid, unsigned int threads) {
		ew_increments_ker<T><<<grid, threads, 0, stream>>>(in, tables, increments, offset, first, channels);
	});
}

// Computes the states of the spans from the `starts` before them, or from empty ones if that is null. Writes the states
// of all segments to `out`, or if that is null only those after the spans to `ends`.
template<typename T, int N, int B>
__global__ void ew_forward_ker(
	EwLayout layout, SignatureRows rows, Spans spans, const T* __restrict__ tables, const T* __restrict__ increments,
	SigRows<const T> starts, SigRows<T> ends, T* __restrict__ out, int degree, uint64_t words, uint64_t first, uint64_t count
) {
	const uint64_t index = thread_index(first);
	if (index >= count) return;
	const BlockWord<N, B> w(index % words, layout, degree);
	const WordOps<T, N, B> ops{ w };
	const uint64_t task = index / words, batch = spans.path(task), begin = spans.begin(task), end = min(begin + spans.steps, layout.steps);
	constexpr int CAPACITY = w.CAPACITY;
	T s[level_offset(B, CAPACITY + 1)], z[CAPACITY * B], decay[CAPACITY * B * B];
	const bool writes = out != nullptr;
	increments += (batch * layout.steps + begin) * layout.substeps * layout.dimension;
	const T* const start = starts.data == nullptr ? nullptr : starts.at(task, 0) - 1;  // positions count the scalar term
	repeat(w.degree(), [&](auto k) { w.each_value(k, [&](uint32_t i, uint64_t position) { s[i] = start == nullptr ? T(0) : start[position]; }); });
	auto store = [&](T* row) { w.each_owned([&](uint32_t i, uint64_t position) { row[position] = s[i]; }); };
	for (uint64_t step = begin; step < end; ++step) {
		if (step == begin || layout.step_tables) load_decay(decay, w, tables, layout, layout.table(batch, step));
		if (step > 0) ops.template apply_decay<false>(s, decay);
		for (uint64_t m = 0; m < layout.substeps; ++m, increments += layout.dimension) {
			ops.gather(z, increments);
			ops.template multiply_exp<1>(s, z, w.degree());
		}
		if (!writes) continue;
		T* const row = out + batch * rows.stride() + rows.offset(step) - rows.skip;
		store(row);
		if (rows.skip == 0 && w.first_owned == 0 && w.letters[0] == 0) row[0] = T(1);
	}
	if (!writes) store(ends.at(task, 0) - 1);
}

template<typename T>
void run_spans(
	const EwInputs<T>& in, const Spans& spans, const T* tables, const T* increments, const T* starts, T* ends, T* out, cudaStream_t stream
) {
	const EwLayout& layout = in.layout;
	const uint64_t words = host_power(layout.blocks(), in.degree), total = checked_cuda_size_mul(spans.tasks(), words, "CUDA ew_sig"), width = in.rows.size - 1;
	dispatch_word(layout.block, in.degree, [&]<int N, int B>() {
		launch_threads(total, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_forward_ker<T, N, B><<<grid, threads, 0, stream>>>(layout, in.rows, spans, tables, increments,
				one_row(starts, width, spans.tasks()), one_row(ends, width, spans.tasks()), out, in.degree, words, first, total);
		});
	});
}

template<typename T>
void compute_span_signatures(const EwInputs<T>& in, const Spans& spans, const T* tables, const T* increments, T* out, cudaStream_t stream) {
	run_spans<T>(in, spans, tables, increments, nullptr, out, nullptr, stream);
}

template<typename T>
void compute_states(const EwInputs<T>& in, const T* tables, const T* increments, T* out, uint64_t offset, uint64_t count, T* scratch, cudaStream_t stream) {
	const Spans spans = in.spans(count);
	Arena<T> arena{ scratch };
	const SpanScan<T> scan(in, offset, spans, false, arena, stream);
	if (spans.bits != 0) {
		compute_span_signatures(in, spans, tables, increments, scan.span_signatures(), stream);
		scan.join();
		scan.starts();
	}
	run_spans<T>(in, spans, tables, increments, scan.edges, nullptr, out, stream);
}

template<typename T>
struct ForwardArrays {
	static constexpr bool BACKWARD = false;
	T *tables, *increments, *scratch;

	ForwardArrays(const EwInputs<T>& in, uint64_t count, Arena<T>& arena) {
		const EwLayout& layout = in.layout;
		const bool fast = uses_fast_forward(in);
		const bool fused_final_weight = !fast && !in.rows.stream && layout.block <= 8;
		const uint64_t table_count = layout.tables(count);
		tables = arena.take(table_count, layout.table_size());
		increments = (fast || fused_final_weight) ? nullptr : arena.take(count * layout.steps * layout.substeps, layout.dimension);
		scratch = arena.take(std::max(table_scratch<T>(layout, table_count, false),
			(!fast && uses_weighted_path(in)) ? weighted_scratch(in, count, false) : SpanScan<T>::values(in, count, false)));
	}
};

template<typename T>
void ew_sig_cuda_(
	const T* path, const T* decay, const T* clock, T* out, uint64_t batch_size, uint64_t dimension, uint64_t length,
	uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug, T end_time,
	bool scalar_term, bool stream
) {
	auto in = make_inputs(path, decay, clock, dimension, length, degree, block_size, batch_decay, batch_clock,
		dyadic_order, time_aug, end_time, scalar_term, stream);
	const cudaStream_t cuda_stream = cusig_active_stream();
	if (degree == 1) in.layout.substeps = 1;  // Level 1 is exact for any dyadic_order: sum W_m = phi_1(-hA)
	const EwLayout& layout = in.layout;
	const uint64_t values = checked_cuda_size_mul(batch_size, in.rows.stride(), "CUDA ew_sig");
	if (values == 0) return;
	if (layout.steps == 0 || degree == 0) {
		fill_zero(out, values, cuda_stream);
		write_scalar_terms(out, in.rows, batch_size, cuda_stream);
		check_cuda_kernel_launch();
		return;
	}

	const bool own_tables = layout.batch_tables != 0;
	const bool fast = uses_fast_forward(in);
	for_each_chunk<ForwardArrays<T>>(in, batch_size, cuda_stream, [&](const ForwardArrays<T>& arrays) {
		if (!own_tables) compute_tables(in, arrays.tables, 0, 1, arrays.scratch, cuda_stream);
	}, [&](const ForwardArrays<T>& arrays, uint64_t offset, uint64_t count) {
		T* const rows = out + offset * in.rows.stride();
		if (own_tables) compute_tables(in, arrays.tables, offset, count, arrays.scratch, cuda_stream);
		if (fast) fast_fwd::compute_fast_states(in, arrays.tables, rows, offset, count, arrays.scratch, cuda_stream);
		else {
			if (arrays.increments != nullptr) compute_increments(in, arrays.tables, arrays.increments, offset, count, cuda_stream);
			if (uses_weighted_path(in)) compute_weighted_states(in, arrays.tables, arrays.increments, rows, offset, count, arrays.scratch, cuda_stream);
			else compute_states(in, arrays.tables, arrays.increments, rows, offset, count, arrays.scratch, cuda_stream);
		}
	});
	check_cuda_kernel_launch();
}

#define INSTANTIATE_EW(T) \
	template void compute_tables(const EwInputs<T>&, T*, uint64_t, uint64_t, T*, cudaStream_t); \
	template void compute_increments(const EwInputs<T>&, const T*, T*, uint64_t, uint64_t, cudaStream_t); \
	template void compute_span_signatures(const EwInputs<T>&, const Spans&, const T*, const T*, T*, cudaStream_t);
INSTANTIATE_EW(float)
INSTANTIATE_EW(double)
#undef INSTANTIATE_EW

}  // namespace cuda_ew

void release_ew_signature_workspaces() {
	cuda_ew::ew_workspaces().release();
}

extern "C" {

	CUSIG_API int ew_sig_cuda_f(const float* path, const float* decay, const float* clock, float* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug, float end_time, bool scalar_term, bool stream) noexcept {
		CUDA_SAFE_CALL(cuda_ew::ew_sig_cuda_(path, decay, clock, out, batch_size, dimension, length, degree, block_size, batch_decay, batch_clock, dyadic_order, time_aug, end_time, scalar_term, stream));
	}

	CUSIG_API int ew_sig_cuda_d(const double* path, const double* decay, const double* clock, double* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug, double end_time, bool scalar_term, bool stream) noexcept {
		CUDA_SAFE_CALL(cuda_ew::ew_sig_cuda_(path, decay, clock, out, batch_size, dimension, length, degree, block_size, batch_decay, batch_clock, dyadic_order, time_aug, end_time, scalar_term, stream));
	}

}
