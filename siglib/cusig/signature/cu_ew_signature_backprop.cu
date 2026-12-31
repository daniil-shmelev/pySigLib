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

namespace fast_bwd {
template<typename T>
void pull_fast_states(
	const EwInputs<T>& in, const T* tables, const T* states, const T* derivs,
	T* path_out, T* table_grads, uint64_t offset, uint64_t count, T* scratch, cudaStream_t stream
);
}  // namespace fast_bwd

// The gradient of z in s * exp(z) is an integral over t from 0 to 1 of a polynomial of degree N - 1 in t:
//     int <grad pulled back by exp((1 - t) z), s * exp(t z) * dz> dt.
// Gauss-Legendre quadrature with Q = ceil(N / 2) nodes is exact.
struct GaussNode {
	double gap;     // from the node after this one, or from 1
	double weight;
};

// Node i of n in decreasing order, or the gap from the last node to 0 for i = n.
__host__ __device__ constexpr GaussNode gauss_node(int n, int i) {
	double nodes[2] = { 1., 0. }, weight = 0.;
	for (int side = 0; side < 2; ++side) {
		const int index = i - 1 + side;  // roots above this one
		if (index < 0 || index >= n) continue;
		// Bisection on the number of roots above x, the sign changes in P_0(x), ..., P_n(x) with x -> -x
		double low = -1., high = 1., previous = 1.;
		for (int k = 0; k < 64; ++k) {
			const double x = 0.5 * (low + high);
			double p = 1., q = 0.;
			int above = 0;
			for (int m = 0; m < n; ++m) {
				const double next = ((2 * m + 1) * x * p - m * q) / (m + 1);
				if ((next < 0.) != (p < 0.)) ++above;
				q = p;
				p = next;
			}
			previous = q;
			if (above > index) low = x;
			else high = x;
		}
		const double x = 0.5 * (low + high);
		nodes[side] = 0.5 * (1. + x);
		weight = (1. - x * x) / (n * n * previous * previous);
	}
	return { nodes[0] - nodes[1], weight };
}

struct GaussTable {
	GaussNode nodes[MAX_DEGREE / 2 + 1][MAX_DEGREE / 2 + 1];
	constexpr GaussTable() : nodes{} {
		for (int n = 1; n <= MAX_DEGREE / 2; ++n)
			for (int i = 0; i <= n; ++i) nodes[n][i] = gauss_node(n, i);
	}
};
__constant__ constexpr GaussTable gauss_table{};

template<int N, int I>
__device__ __forceinline__ GaussNode quadrature(Const<N>, Const<I>) { constexpr GaussNode node = gauss_node(N, I); return node; }
__device__ __forceinline__ GaussNode quadrature(int n, int i) { return gauss_table.nodes[n][i]; }

template<int N>
__device__ __forceinline__ Const<(N + 1) / 2> quadrature_nodes(Const<N>) { return {}; }
__device__ __forceinline__ int quadrature_nodes(int n) { return (n + 1) / 2; }

// Adds the gradients that the threads of a warp have for the same position of a word.
template<int N, int B>
struct WordSums {
	const BlockWord<N, B>& w;
	WarpSum sums[BlockWord<N, B>::CAPACITY];
	int rounds;

	__device__ __forceinline__ WordSums(const BlockWord<N, B>& w, uint64_t batch, uint64_t blocks) : w(w), rounds(0) {
		repeat(w.degree(), [&](auto j) {
			sums[j].init(batch * blocks + w.letters[j]);
			rounds = max(rounds, sums[j].rounds);
		});
	}

	// Adds `count` values for each position to out[letter, count]. All sums advance together because
	// each round waits for the last one.
	template<typename T>
	__device__ __forceinline__ void add(T* out, T* values, uint32_t count) const {
		for (int r = 0; r < rounds; ++r)
			repeat(w.degree(), [&](auto j) {
				unrolled(count, [&](uint32_t i) { sums[j].step(values[j * count + i], r); });
			});
		repeat(w.degree(), [&](auto j) {
			if (sums[j].last)
				unrolled(count, [&](uint32_t i) { myAtomicAdd(out + w.letters[j] * count + i, values[j * count + i]); });
		});
	}
};

template<typename T>
struct BackwardArrays {
	const T* tables;
	const T* increments;     // [count, steps, substeps, dimension]
	const T* states;         // the signatures of all segments
	const T* derivs;
	T* increment_grads;      // like increments
	T* decay_grads;          // of F, [count, tables per path, blocks, block, block], or null if it is not used
};

// Adds the derivatives of the state after a segment to its gradient. The owners of a value share its gradient out.
template<typename T, int N, int B>
__device__ __forceinline__ void add_owned(T* grad, const T* values, const BlockWord<N, B>& w) {
	w.each_owned([&](uint32_t i, uint64_t position) { grad[i] += values[position]; });
}

// The gradients of the states before the spans from the derivatives of the states in them.
template<typename T, int N, int B>
__global__ void ew_span_grads_ker(
	EwLayout layout, SignatureRows rows, Spans spans, BackwardArrays<T> data, SigRows<T> out, int degree, uint64_t words, uint64_t first, uint64_t count
) {
	const uint64_t index = thread_index(first);
	if (index >= count) return;
	const BlockWord<N, B> w(index % words, layout, degree);
	const WordOps<T, N, B> ops{ w };
	const uint64_t task = index / words, batch = spans.path(task), begin = spans.begin(task), end = min(begin + spans.steps, layout.steps);
	constexpr int CAPACITY = w.CAPACITY, STATE = level_offset(B, CAPACITY + 1);
	constexpr int BUF_SZ = (N > 0) ? 1 : STATE;
	T grad[STATE], buffer[BUF_SZ], decay[CAPACITY * B * B], z[CAPACITY * B];
	unrolled(w.offset(w.degree() + one), [&](uint32_t i) { grad[i] = T(0); });
	for (uint64_t step = end; step-- > begin;) {
		add_owned(grad, data.derivs + batch * rows.stride() + rows.offset(step) - rows.skip, w);
		for (uint64_t m = layout.substeps; m-- > 0;) {
			ops.gather(z, data.increments + ((batch * layout.steps + step) * layout.substeps + m) * layout.dimension);
			ops.pull_exp(grad, z, buffer);
		}
		if (step + 1 == end || layout.step_tables) load_decay(decay, w, data.tables, layout, layout.table(batch, step));
		ops.template apply_decay<true>(grad, decay, buffer);
	}
	T* const row = out.at(task, 0) - 1;  // positions count the scalar term
	repeat(w.degree(), [&](auto k) { w.each_value(k, [&](uint32_t i, uint64_t position) { myAtomicAdd(row + position, grad[i]); }); });
}

// `end_grads` holds the gradients of the states after the spans from outside of them, or is null for a single span.
// The sums over a warp need all lanes to take the same steps. So the last spans also go through segments past the end
// of the path, which stand for its last one. The gradients are still zero there, and so is all that they add.
template<typename T, int N, int B>
__global__ void ew_backward_ker(
	EwLayout layout, SignatureRows rows, Spans spans, BackwardArrays<T> data, SigRows<const T> end_grads, int degree_value,
	uint64_t words, uint64_t first, uint64_t count
) {
	// All lanes take part in the sums over a warp. Those without a word contribute zeros.
	const uint64_t index = thread_index(first), task = index < count ? index / words : 0, batch = spans.path(task);
	const uint64_t begin = spans.begin(task);
	const BlockWord<N, B> w(index < count ? index % words : 0, layout, degree_value);
	const WordOps<T, N, B> ops{ w };
	const WordSums<N, B> sums(w, task, layout.blocks());
	const auto degree = w.degree();
	constexpr int CAPACITY = w.CAPACITY, STATE = level_offset(B, CAPACITY + 1), TOP = word_count(B, CAPACITY);
	constexpr int LOWER_SZ = (N > 0) ? (level_offset(B, N) > 0 ? static_cast<int>(level_offset(B, N)) : 1) : STATE;
	constexpr int BUF_SZ = (N > 0) ? 1 : STATE;
	constexpr int SCALED_SZ = (N > 0) ? 1 : (CAPACITY * B);
	T grad[STATE], s[LOWER_SZ], previous[STATE];  // the gradient, and the state after and before the segment
	T inputs[(CAPACITY - 1) * TOP + 1];        // of each axis when applying the decay to one level
	T buffer[BUF_SZ], decay[CAPACITY * B * B], decay_grad[CAPACITY * B * B], z[CAPACITY * B], scaled[SCALED_SZ], z_grad[CAPACITY * B];

	const uint64_t substeps = layout.substeps, step_size = substeps * layout.dimension;
	data.increments += batch * layout.steps * step_size;
	data.increment_grads += batch * layout.steps * step_size;
	data.decay_grads += batch * layout.path_tables() * layout.decay_size();
	data.states += batch * rows.stride();
	data.derivs += batch * rows.stride();

	auto load_state_before = [&](T* out, uint64_t segment, auto top) {
		if (segment == 0) { unrolled(w.offset(top + one), [&](uint32_t i) { out[i] = T(0); }); return; }
		const T* const row = data.states + rows.offset(min(segment, layout.steps) - 1) - rows.skip;
		repeat(top, [&](auto k) { w.each_value(k, [&](uint32_t i, uint64_t position) { out[i] = row[position]; }); });
	};
	unrolled(w.offset(degree + one), [&](uint32_t i) { grad[i] = T(0); });
	unrolled(CAPACITY * B * B, [&](uint32_t i) { decay_grad[i] = T(0); });
	load_state_before(s, begin + spans.steps, degree - one);
	if (index < count && end_grads.data != nullptr) add_owned(grad, end_grads.at(task, 0) - 1, w);

	for (uint64_t i = spans.steps; i-- > 0;) {
		const uint64_t segment = begin + i, step = min(segment, layout.steps - 1);
		if (index < count && segment == step) add_owned(grad, data.derivs + rows.offset(step) - rows.skip, w);

		for (uint64_t m = substeps; m-- > 0;) {
			const uint64_t offset = (step * substeps + m) * layout.dimension;
			ops.gather(z, data.increments + offset);
			unrolled(CAPACITY * B, [&](uint32_t i) { z_grad[i] = T(0); });
			if constexpr (N > 0) {
				if constexpr (N > 1) ops.template multiply_exp<-1>(s, z, Const<N - 1>{});
				ops.horner_block_pullback(s, z, grad, z_grad);
			}
			else {
				const auto nodes = quadrature_nodes(degree);
				repeat(nodes + one, [&](auto q) {
					const GaussNode node = quadrature(nodes, q);
					repeat(degree, [&](auto j) { unrolled(B, [&](uint32_t i) { scaled[j * B + i] = T(node.gap) * z[j * B + i]; }); });
					ops.pull_exp(grad, scaled, buffer);
					ops.template multiply_exp<-1>(s, scaled, degree - one);
					if (q == nodes) return;
					repeat(degree, [&](auto j) {
						unrolled(B, [&](uint32_t c) {
							T sum = T(0);
							unrolled(w.size(j), [&](uint32_t u) {
								const T value = grad[w.offset(j + one) + u * B + c];
								sum = j == 0 ? sum + value : fma(value, s[w.offset(j) + u], sum);
							});
							z_grad[j * B + c] += T(node.weight) * sum;
						});
					});
				});
			}
			sums.add(data.increment_grads + offset, z_grad, B);
		}
		if (i + 1 == spans.steps || layout.step_tables) load_decay(decay, w, data.tables, layout, layout.table(batch, step));
		load_state_before(previous, segment, degree);
		repeat(degree, [&](auto k) {
			const auto level = k + one;
			T* const from = grad + w.offset(level);
			auto input = [&](auto j) { return j == 0 ? previous + w.offset(level) : inputs + (j - 1) * w.size(degree); };
			repeat(k, [&](auto j) { ops.template apply<false>(decay + j * B * B, input(j), input(j + one), level, j); });
			repeat(level, [&](auto i) {
				const auto j = k - i;
				const T* const values = input(j);
				const uint32_t trail = w.size(i);
				unrolled(B * B, [&](uint32_t v) {
					T sum = T(0);
					unrolled(w.size(k), [&](uint32_t u) {
						const uint32_t lead = u / trail * B, t = u % trail;
						sum = fma(from[(lead + v / B) * trail + t], values[(lead + v % B) * trail + t], sum);
					});
					decay_grad[j * B * B + v] += sum;
				});
				ops.template apply_inplace<true>(decay + j * B * B, from, level, j);
			});
		});
		if (layout.step_tables || i == 0) {
			sums.add(data.decay_grads + layout.step_tables * step * layout.decay_size(), decay_grad, B * B);
			unrolled(CAPACITY * B * B, [&](uint32_t i) { decay_grad[i] = T(0); });
		}
		unrolled(w.offset(degree), [&](uint32_t i) { s[i] = previous[i]; });
	}
}

template<typename T>
void pull_states(const EwInputs<T>& in, const BackwardArrays<T>& data, uint64_t offset, uint64_t count, T* scratch, cudaStream_t stream) {
	const EwLayout& layout = in.layout;
	const Spans spans = in.spans(count);
	const uint64_t words = host_power(layout.blocks(), in.degree), total = checked_cuda_size_mul(spans.tasks(), words, "CUDA ew_sig_backprop"), width = in.rows.size - 1;
	Arena<T> arena{ scratch };
	const SpanScan<T> scan(in, offset, spans, true, arena, stream);
	if (spans.bits != 0) {
		compute_span_signatures(in, spans, data.tables, data.increments, scan.span_signatures(), stream);
		scan.join();
		fill_zero(scan.span_grads(), spans.tasks() * width, stream);
		dispatch_word(layout.block, in.degree, [&]<int N, int B>() {
			launch_threads(total, [&](uint64_t first, unsigned int grid, unsigned int threads) {
				ew_span_grads_ker<T, N, B><<<grid, threads, 0, stream>>>(
					layout, in.rows, spans, data, one_row(scan.span_grads(), width, spans.tasks()), in.degree, words, first, total);
			});
		});
		scan.ends(scan.edges);
	}
	dispatch_word(layout.block, in.degree, [&]<int N, int B>() {
		launch_threads(total, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_backward_ker<T, N, B><<<grid, threads, 0, stream>>>(
				layout, in.rows, spans, data, one_row<const T>(scan.edges, width, spans.tasks()), in.degree, words, first, total);
		});
	});
}

// Writes the gradients of the paths from those of the increments W_m dX.
template<typename T>
__global__ void ew_path_grad_ker(EwInputs<T> in, BackwardArrays<T> data, T* __restrict__ out, uint64_t offset, uint64_t first, uint64_t count) {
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
__global__ void ew_table_grad_ker(EwInputs<T> in, BackwardArrays<T> data, T* __restrict__ out, uint64_t offset, uint64_t parts, uint64_t first, uint64_t count) {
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
		const uint64_t matrix = layout.matrix(), b = layout.block, row = table * layout.blocks() + block;
		const uint64_t path = offset + layout.table_path(table), at = path * layout.decay_stride + block * matrix;
		const T* const decay = in.decay + at;
		T* const out = decay_out + at;
		const T h = clock_step(in, offset, table), scale = T(-1) / T(layout.substeps);
		T h_grad = T(0);
		ew_flow::backward(ops, decay, h, layout.substeps, table_block(tables, layout, table, block),
			table_grads + row * (1 + layout.substeps) * matrix, scratch, [&](uint64_t i, T value) {
				const uint64_t entry = i % b * b + i / b;  // transposed
				myAtomicAdd(out + entry, scale * h * value);
				h_grad = fma(scale * value, decay[entry], h_grad);
			});
		if (clock_out == nullptr) return;
		T* const point = clock_out + path * layout.clock_stride + layout.table_step(table);
		myAtomicAdd(point + 1, h_grad);
		myAtomicAdd(point, -h_grad);
	}
};

template<typename T>
struct GradientArrays {
	static constexpr bool BACKWARD = true;
	T *tables, *table_grads, *increments, *increment_grads, *decay_grads, *scratch;
	size_t increment_values, decay_values;  // per path

	GradientArrays(const EwInputs<T>& in, uint64_t count, Arena<T>& arena) {
		const EwLayout& layout = in.layout;
		const bool fast = uses_fast_backward(in);
		const bool weighted = !fast && uses_weighted_path(in);
		const bool fused_final_bwd = weighted && !in.rows.stream && layout.block <= 8;
		const uint64_t table_count = layout.tables(count);
		increment_values = (fast || fused_final_bwd) ? 0 : checked_cuda_size_mul(layout.steps * layout.substeps, layout.dimension, "CUDA ew_sig_backprop");
		decay_values = (fast || weighted) ? 0 : layout.path_tables() * layout.decay_size();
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
	if (degree == 1) in.layout.substeps = 1;  // Level 1 is exact for any dyadic_order: sum W_m = phi_1(-hA)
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
	const bool fast = uses_fast_backward(in);
	const bool fused_final_bwd = !fast && uses_weighted_path(in) && !in.rows.stream && layout.block <= 8;
	auto start_tables = [&](const GradientArrays<T>& arrays, uint64_t offset, uint64_t count) {
		compute_tables(in, arrays.tables, offset, count, arrays.scratch, cuda_stream);
		fill_zero(arrays.table_grads, layout.tables(count) * layout.table_size(), cuda_stream);
	};
	auto pull_tables = [&](const GradientArrays<T>& arrays, uint64_t offset, uint64_t count) {
		launch_tables<T, ew_flow::BACKWARD_SCRATCH>(layout, layout.tables(count), arrays.scratch,
			TableBackward<T>{ in, arrays.tables, arrays.table_grads, decay_out, clock_out, offset }, cuda_stream);
	};
	for_each_chunk<GradientArrays<T>>(in, batch_size, cuda_stream, [&](const GradientArrays<T>& arrays) {
		if (!own_tables) start_tables(arrays, 0, 1);
	}, [&](const GradientArrays<T>& arrays, uint64_t offset, uint64_t count) {
		const uint64_t row = offset * in.rows.stride();
		if (own_tables) start_tables(arrays, offset, count);
		if (fast) {
			fill_zero(path_out + offset * in.input.stride, count * in.input.stride, cuda_stream);
			fast_bwd::pull_fast_states(in, arrays.tables, sig + row, sig_derivs + row,
				path_out, arrays.table_grads, offset, count, arrays.scratch, cuda_stream);
		}
		else if (fused_final_bwd) {
			fill_zero(path_out + offset * in.input.stride, count * in.input.stride, cuda_stream);
			pull_weighted_states(in, arrays.tables, static_cast<T*>(nullptr), sig_derivs + row, sig + row, static_cast<T*>(nullptr),
				path_out, arrays.table_grads, decay_out, clock_out, offset, count, arrays.scratch, cuda_stream);
		}
		else {
			const BackwardArrays<T> data{ arrays.tables, arrays.increments, sig + row, sig_derivs + row, arrays.increment_grads, arrays.decay_grads };
			compute_increments(in, arrays.tables, arrays.increments, offset, count, cuda_stream);
			if (uses_weighted_path(in)) pull_weighted_states(in, arrays.tables, arrays.increments, data.derivs, data.states, arrays.increment_grads,
				static_cast<T*>(nullptr), static_cast<T*>(nullptr), decay_out, clock_out, offset, count, arrays.scratch, cuda_stream);
			else {
				fill_zero(arrays.increment_grads, count * arrays.increment_values, cuda_stream);
				fill_zero(arrays.decay_grads, count * arrays.decay_values, cuda_stream);
				pull_states(in, data, offset, count, arrays.scratch, cuda_stream);
			}

			const uint64_t values = count * in.input.stride, table_values = count * layout.path_tables() * layout.table_size();
			launch_threads(values, [&](uint64_t first, unsigned int grid, unsigned int threads) {
				ew_path_grad_ker<T><<<grid, threads, 0, cuda_stream>>>(in, data, path_out, offset, first, values);
			});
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
