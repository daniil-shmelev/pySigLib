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
#include "signature/cu_ew_signature_common.cuh"
#include "common/cu_macros.h"

namespace cuda_ew {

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

template<typename T>
__global__ void ew_increments_ker(EwInputs<T> in, const T* __restrict__ tables, T* __restrict__ out, uint64_t offset, uint64_t first, uint64_t count) {
	const uint64_t index = thread_index(first);
	if (index >= count) return;
	const EwLayout& layout = in.layout;
	const uint64_t b = layout.block, channel = index % layout.dimension, m = index / layout.dimension % layout.substeps;
	const uint64_t segment = index / (layout.dimension * layout.substeps), batch = segment / layout.steps, step = segment % layout.steps;
	const uint64_t block = channel / b;
	const T* const row = table_block(tables, layout, layout.table(batch, step), block) + ((m + 1) * b + channel % b) * b;
	T sum = T(0);
	for (uint64_t c = 0; c < b; ++c) sum = fma(row[c], in.increment(offset + batch, step, block * b + c), sum);
	out[index] = sum;
}

template<typename T>
void compute_increments(const EwInputs<T>& in, const T* tables, T* increments, uint64_t offset, uint64_t count, cudaStream_t stream) {
	const uint64_t values = count * in.layout.steps * in.layout.substeps * in.layout.dimension;
	launch_threads(values, [&](uint64_t first, unsigned int grid, unsigned int threads) {
		ew_increments_ker<T><<<grid, threads, 0, stream>>>(in, tables, increments, offset, first, values);
	});
}

template<typename T, int N, int B>
__global__ void ew_forward_ker(
	EwLayout layout, SignatureRows rows, const T* __restrict__ tables, const T* __restrict__ increments, T* __restrict__ out,
	int degree, uint64_t words, uint64_t first, uint64_t count
) {
	const uint64_t index = thread_index(first);
	if (index >= count) return;
	const BlockWord<N, B> w(index % words, layout, degree);
	const WordOps<T, N, B> ops{ w };
	const uint64_t batch = index / words;
	constexpr int CAPACITY = w.CAPACITY;
	T s[level_offset(B, CAPACITY + 1)], buffer[word_count(B, CAPACITY)], z[CAPACITY * B], decay[CAPACITY * B * B];
	out += batch * rows.stride();
	increments += batch * layout.steps * layout.substeps * layout.dimension;
	unrolled(w.offset(w.degree() + one), [&](uint32_t i) { s[i] = T(0); });
	for (uint64_t step = 0; step < layout.steps; ++step) {
		if (step == 1 || (step > 1 && layout.step_tables)) load_decay(decay, w, tables, layout, layout.table(batch, step));
		if (step > 0) ops.apply_decay(s, decay, buffer);
		for (uint64_t m = 0; m < layout.substeps; ++m, increments += layout.dimension) {
			ops.gather(z, increments);
			ops.template multiply_exp<1>(s, z, w.degree());
		}
		T* const row = out + rows.offset(step) - rows.skip;
		repeat(w.degree(), [&](auto k) {
			if (k >= w.first_owned) w.each_value(k, [&](uint32_t i, uint64_t position) { row[position] = s[i]; });
		});
		if (rows.skip == 0 && w.first_owned == 0 && w.letters[0] == 0) row[0] = T(1);
	}
}

template<typename T>
void compute_states(const EwInputs<T>& in, const T* tables, const T* increments, T* out, uint64_t count, cudaStream_t stream) {
	const EwLayout& layout = in.layout;
	const uint64_t words = host_power(layout.blocks(), in.degree), total = checked_cuda_size_mul(count, words, "CUDA ew_sig");
	dispatch_word(layout.block, in.degree, [&]<int N, int B>() {
		launch_threads(total, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_forward_ker<T, N, B><<<grid, threads, 0, stream>>>(layout, in.rows, tables, increments, out, in.degree, words, first, total);
		});
	});
}

// The signature of a path without segments.
template<typename T>
__global__ void ew_identity_ker(T* out, uint64_t width, bool scalar_term, uint64_t first, uint64_t count) {
	const uint64_t index = thread_index(first);
	if (index < count) out[index] = scalar_term && index % width == 0 ? T(1) : T(0);
}

template<typename T>
struct ForwardArrays {
	T *tables, *increments, *scratch;

	ForwardArrays(const EwInputs<T>& in, uint64_t count, Arena<T>& arena) {
		const EwLayout& layout = in.layout;
		const uint64_t table_count = layout.tables(count);
		tables = arena.take(checked_cuda_size_mul(table_count, layout.table_size(), "CUDA ew_sig"));
		increments = arena.take(checked_cuda_size_mul(count * layout.steps * layout.substeps, layout.dimension, "CUDA ew_sig"));
		scratch = arena.take(std::max(table_scratch<T>(layout, table_count, false), uses_weighted_path(in) ? weighted_scratch(in, count, false) : 0));
	}
};

template<typename T>
void ew_sig_cuda_(
	const T* path, const T* decay, const T* clock, T* out, uint64_t batch_size, uint64_t dimension, uint64_t length,
	uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug, T end_time,
	bool scalar_term, bool stream
) {
	const auto in = make_inputs(path, decay, clock, dimension, length, degree, block_size, batch_decay, batch_clock,
		dyadic_order, time_aug, end_time, scalar_term, stream);
	const cudaStream_t cuda_stream = cusig_active_stream();
	const EwLayout& layout = in.layout;
	const uint64_t values = checked_cuda_size_mul(batch_size, in.rows.stride(), "CUDA ew_sig");
	if (values == 0) return;
	if (layout.steps == 0 || degree == 0) {
		launch_threads(values, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_identity_ker<T><<<grid, threads, 0, cuda_stream>>>(out, in.rows.width(), scalar_term, first, values);
		});
		check_cuda_kernel_launch();
		return;
	}

	const bool own_tables = layout.batch_tables != 0;
	for_each_chunk<ForwardArrays<T>>(in, batch_size, cuda_stream, [&](const ForwardArrays<T>& arrays) {
		if (!own_tables) compute_tables(in, arrays.tables, 0, 1, arrays.scratch, cuda_stream);
	}, [&](const ForwardArrays<T>& arrays, uint64_t offset, uint64_t count) {
		T* const rows = out + offset * in.rows.stride();
		if (own_tables) compute_tables(in, arrays.tables, offset, count, arrays.scratch, cuda_stream);
		compute_increments(in, arrays.tables, arrays.increments, offset, count, cuda_stream);
		if (uses_weighted_path(in)) compute_weighted_states(in, arrays.increments, rows, offset, count, arrays.scratch, cuda_stream);
		else compute_states(in, arrays.tables, arrays.increments, rows, count, cuda_stream);
	});
	check_cuda_kernel_launch();
}

#define INSTANTIATE_EW(T) \
	template void compute_tables(const EwInputs<T>&, T*, uint64_t, uint64_t, T*, cudaStream_t); \
	template void compute_increments(const EwInputs<T>&, const T*, T*, uint64_t, uint64_t, cudaStream_t);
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
