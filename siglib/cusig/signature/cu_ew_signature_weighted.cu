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
#include "signature_method.h"

#include <numeric>
#include <optional>
#include <vector>

// The EWS as a signature of a weighted path, for the last signature alone and for decay blocks whose state
// does not fit in a thread.
//
// The last signature alone is that of one weighted path, whose increments are discounted to its end:
// y = E_t W_m dX with E_t = exp(-tau_t A) and the time tau_t from the end of segment t to that of the path. The spans
// of this path are ordinary signatures and their product is the result.
//
// For all signatures, every span is split into windows and tau_t ends with the window. In a window, R_t = E_t S_t
// is a plain signature: it follows R <- R * exp(y). So a window takes the steps of the signature kernels, one
// thread per tile of words, and S_t = E_t^-1 R_t afterwards. The next window starts from its own E applied to S_e. The
// windows are short enough for E^-1 not to amplify rounding errors.
//
// A first pass over the spans, each from an empty state, gives their signatures and with them the states that they
// start from. The second pass starts from those and writes the output. The gradients work the same way backwards.
namespace cuda_ew {

namespace {

// Bounds on degree * (difference of the rates of decay within a block) * time and on
// degree * (rate of decay) * time over a window.
constexpr double MAX_SPREAD = 10., MAX_DECAY = 20.;

struct Window {
	uint64_t begin, end;  // segments of every span
};

// ---------------------------------------------------------------------------
// Windows
// ---------------------------------------------------------------------------

// Bounds the eigenvalues l of the symmetric part H of each decay block, which are the rates of decay,
// by |l - m| <= r = |(H - m)^4|^(1/4) with the mean m. Writes the cost of a unit of time, at most one per window.
template<typename T>
struct DecayRates {
	EwInputs<T> in;
	T* rates;
	uint64_t offset;

	template<class Ops>
	__device__ void operator()(const Ops& ops, uint64_t path, uint64_t block, T* scratch) const {
		const EwLayout& layout = in.layout;
		const T* const decay = in.decay + (offset + path) * layout.decay_stride + block * layout.matrix();
		T* const x = scratch;
		T* const square = x + layout.matrix();
		T mean = T(0);
		for (uint64_t i = 0; i < layout.block; ++i) mean += decay[i * (layout.block + 1)];
		mean /= T(layout.block);
		ops.transpose(square, decay);
		ops.each([&](uint64_t i) { x[i] = T(0.5) * (decay[i] + square[i]); });
		ops.diagonal([&](uint64_t i) { x[i] -= mean; });
		const T size = ops.norm(x);
		const T scale = size > T(0) ? T(1) / size : T(0);
		ops.each([&](uint64_t i) { x[i] *= scale; });
		ops.mul(square, x, x);
		ops.mul(x, square, square);
		const T radius = size * static_cast<T>(pow(static_cast<double>(ops.norm(x)), 0.25));
		rates[path * layout.blocks() + block] = T(in.degree) * fmax(T(2 / MAX_SPREAD) * radius, T(1 / MAX_DECAY) * (fabs(mean) + radius));
	}
};

// The largest cost of a segment over the spans of all groups
template<typename T>
__global__ void ew_costs_ker(EwInputs<T> in, Frames<T> frames, const T* rates, T* costs, uint64_t offset, uint64_t first) {
	const uint64_t step = thread_index(first);
	const EwLayout& layout = in.layout;
	if (step >= frames.spans.steps) return;
	T cost = T(0);
	for (uint64_t group = 0; group < frames.groups; ++group) {
		const uint64_t task = group * frames.tasks, path = frames.spans.path(task), point = frames.spans.begin(task) + step;
		const T h = fabs(elapsed(in, offset + path, point, point + 1));
		const T* const row = rates + (layout.decay_stride ? path * layout.blocks() : 0);
		for (uint64_t block = 0; block < layout.blocks(); ++block) {
			const T value = h * row[block];
			if (!(value <= cost) && !isnan(cost)) cost = value;  // keeps a NaN
		}
	}
	costs[step] = cost;
}

// A window ends before the total cost of its segments except the first one exceeds one. Without `costs`
// every segment has its own.
template<typename T>
__global__ void ew_windows_ker(const T* costs, uint32_t* ends, uint64_t steps) {
	T total = T(0);
	for (uint64_t step = 0; step < steps; ++step) {
		ends[step] = 0;
		if (step == 0) continue;
		if (costs != nullptr) total += costs[step];
		if (costs != nullptr && total <= T(1)) continue;
		ends[step - 1] = 1;
		total = T(0);
	}
	uint32_t end = static_cast<uint32_t>(steps - 1);
	for (uint64_t step = steps; step-- > 0;) {
		if (ends[step] != 0) end = static_cast<uint32_t>(step);
		ends[step] = end;
	}
}

// Values of space to choose the windows.
template<typename T>
size_t window_values(const EwLayout& layout, const Spans& spans) {
	return (layout.decay_stride ? spans.paths : 1) * layout.blocks() + spans.steps;
}

// Chooses windows that suit all spans of all paths. Path `offset` is in group 0.
template<typename T>
std::vector<Window> make_windows(const EwInputs<T>& in, const Frames<T>& frames, T* values, T* scratch, uint64_t offset, cudaStream_t stream) {
	const EwLayout& layout = in.layout;
	const uint64_t steps = frames.spans.steps;
	std::vector<uint32_t> ends(steps);
	cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
	CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
	if (capture != cudaStreamCaptureStatusNone) {
		// The windows of a captured graph cannot depend on the decay
		ew_windows_ker<T><<<1, 1, 0, stream>>>(nullptr, frames.ends, steps);
		std::iota(ends.begin(), ends.end(), 0u);
	}
	else {
		const uint64_t decays = layout.decay_stride ? frames.spans.paths : 1;
		T* const costs = values + decays * layout.blocks();
		launch_tables<T, ew_flow::FORWARD_SCRATCH>(layout, decays, scratch, DecayRates<T>{ in, values, offset }, stream);
		launch_threads(steps, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_costs_ker<T><<<grid, threads, 0, stream>>>(in, frames, values, costs, offset, first);
		});
		ew_windows_ker<T><<<1, 1, 0, stream>>>(costs, frames.ends, steps);
		CUDA_CHECK(cudaMemcpyAsync(ends.data(), frames.ends, steps * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
		CUDA_CHECK(cudaStreamSynchronize(stream));
	}
	std::vector<Window> windows;
	for (uint64_t begin = 0; begin < steps; begin = windows.back().end) windows.push_back({ begin, ends[begin] + uint64_t(1) });
	return windows;
}

// ---------------------------------------------------------------------------
// Matrices
// ---------------------------------------------------------------------------

// Block `block` of row `row` of the frames, [groups, steps]. For the last segment of a window, tau is the duration
// of the next one. After the last window of a span that is the first one, because all spans have the same windows.
template<typename T>
struct FrameRow {
	uint64_t step, index;
	bool used;
	uint64_t decay, begin, end;  // positions in the decays, and of the times between which tau_t is in the clocks
	T tau;

	__device__ __forceinline__ FrameRow(const EwInputs<T>& in, const Frames<T>& frames, uint64_t offset, uint64_t row, uint64_t block) {
		const EwLayout& layout = in.layout;
		const Spans& spans = frames.spans;
		const uint64_t group = row / spans.steps, task = group * frames.tasks, path = offset + spans.path(task);
		step = row % spans.steps;
		index = frames.index(group, step, block);
		const uint64_t next = step + 1 < spans.steps ? step + 1 : 0;
		used = next != 0 || spans.bits != 0;
		const uint64_t from = used ? next : spans.steps, to = used ? frames.end(frames.last(step) ? next : step) + 1 : from;
		decay = path * layout.decay_stride + block * layout.matrix();
		begin = path * layout.clock_stride + min(spans.begin(task) + from, layout.steps);
		end = path * layout.clock_stride + min(spans.begin(task) + to, layout.steps);
		tau = elapsed(in, path, spans.begin(task) + from, spans.begin(task) + to);
	}
};

template<typename T>
struct FramesForward {
	EwInputs<T> in;
	Frames<T> frames;
	uint64_t offset;

	template<class Ops>
	__device__ void operator()(const Ops& ops, uint64_t row, uint64_t block, T* scratch) const {
		const FrameRow<T> at(in, frames, offset, row, block);
		// This writes two matrices, the second of which is not needed and makes way for E_t
		if (frames.inverses && !frames.last(at.step)) ew_flow::forward(ops, in.decay + at.decay, -at.tau, 1, frames.inverse(at.index), scratch);
		ew_flow::forward(ops, in.decay + at.decay, at.tau, 1, frames.to_end(at.index), scratch);
	}
};

// Adds the gradients of the decay and the clock, given those of E_t in y = E_t z and the contraction X of S_t
// with its gradient. The output S_t = E_t^-1 R_t contributes -E_t^-T X to the gradient of E_t. For the last
// segment of a window X is the gradient itself.
template<typename T>
struct FramesBackward {
	EwInputs<T> in;
	Frames<T> frames;
	T* decay_out;
	T* clock_out;
	uint64_t offset;

	template<class Ops>
	__device__ void operator()(const Ops& ops, uint64_t row, uint64_t block, T* scratch) const {
		const FrameRow<T> at(in, frames, offset, row, block);
		if (!at.used) return;
		T* const grad = frames.gradient(at.index);
		T* const contraction = frames.contraction(at.index);
		if (frames.last(at.step)) ops.each([&](uint64_t i) { grad[i] = contraction[i]; });
		else if (frames.inverses) {
			T* const inverse = scratch;
			T* const product = scratch + in.layout.matrix();
			ops.transpose(inverse, frames.inverse(at.index));
			ops.mul(product, inverse, contraction);
			ops.each([&](uint64_t i) { grad[i] -= product[i]; });
		}
		ops.each([&](uint64_t i) { contraction[i] = T(0); });  // the place of the gradient of phi

		pull_flow<T>(ops, in, at.decay, at.tau, 1, frames.to_end(at.index), grad, scratch, decay_out, clock_out, at.begin, at.end);
	}
};

// ---------------------------------------------------------------------------
// The weighted path
// ---------------------------------------------------------------------------

// The increments of the weighted paths, [tasks, 1 + pieces, dimension]. Row 0 is only used by their points,
// which start at zero.
template<typename T>
struct WeightedPath {
	T* points;
	uint64_t dimension, pieces;
	Spans spans;
	T* totals;  // to sum over the spans in parts, [parts, tasks, dimension]

	__host__ __device__ uint64_t channels() const { return spans.tasks() * dimension; }
	// Summing in parts takes two passes, which needs idle threads
	uint64_t sum_parts() const { return channels() < FULL_DEVICE / 4 ? split_parts(channels(), spans.steps) : 1; }
	// The size of `totals` for this many paths or fewer, which can have more parts
	uint64_t most_totals() const { return std::min(channels() * spans.steps, std::max(channels(), FULL_DEVICE)); }
	__host__ __device__ uint64_t stride() const { return (1 + pieces) * dimension; }
	__host__ __device__ T* increments(uint64_t task) const { return points + task * stride() + dimension; }
};

// Idle threads split the spans further, into parts of equal length. A thread takes a channel of a part, so that the
// lanes of a warp read neighbouring values.
struct Part {
	uint64_t channel, task, index;
	uint64_t begin, end;  // segments of the span
	bool exists;

	__device__ __forceinline__ Part(uint64_t first, uint64_t channels, uint64_t dimension, uint64_t steps, uint64_t parts) {
		const uint64_t thread = thread_index(first), length = (steps + parts - 1) / parts;
		index = thread / channels;
		exists = index < parts;
		channel = thread % channels % dimension;
		task = thread % channels / dimension;
		begin = min(index * length, steps);
		end = min(begin + length, steps);
	}
};

enum class Weighting { increments, points, gradient };

// Between the increments z = W_m dX, [count, steps, substeps, dimension], and y = E z: writes y, or the points of the
// path with these increments, or the gradient of z from that of y. The spans of the frames can be longer than those
// of the path. The path stays constant after its end. The points take a single part.
//
// If B is not 0, this computes z from the path for blocks of size B instead of reading it, see fuses_weighting().
template<typename T, Weighting MODE, int B>
__global__ void ew_weight_ker(
	EwInputs<T> in, Frames<T> frames, const T* __restrict__ tables, T* __restrict__ z, WeightedPath<T> y, uint64_t offset, uint64_t parts, uint64_t first
) {
	const Part part(first, y.channels(), y.dimension, y.spans.steps, parts);
	if (!part.exists) return;
	constexpr bool GRADIENT = MODE == Weighting::gradient;
	const EwLayout& layout = frames.layout;
	const uint64_t path = y.spans.path(part.task), begin = y.spans.begin(part.task), block = part.channel / layout.block;
	const uint32_t b = B ? B : static_cast<uint32_t>(layout.block), i = static_cast<uint32_t>(part.channel % b), substeps = static_cast<uint32_t>(layout.substeps);
	const uint64_t group = frames.spans.task(path, begin) / frames.tasks, frame = begin % frames.spans.steps;
	T* from = B ? nullptr : z + (path * layout.steps + begin + part.begin) * substeps * layout.dimension + part.channel - i;
	T* to = y.increments(part.task) + part.begin * substeps * layout.dimension + part.channel - i;
	if (part.index == 0 && !GRADIENT) (to - y.dimension)[i] = T(0);
	T total = T(0);
	for (uint64_t step = part.begin; step < part.end; ++step) {
		const bool exists = begin + step < layout.steps, last = frames.last(frame + step);
		if (GRADIENT && !exists) return;
		const T* const matrix = frames.to_end(frames.index(group, frame + step, block)) + (GRADIENT ? i : i * b);
		const T* w = B && exists ? table_block(tables, layout, layout.table(path, begin + step), block) : nullptr;
		T dx[B ? B : 1];
		if (exists) static_for<B>([&]<int C>() { dx[C] = in.increment(offset + path, begin + step, block * B + C); });
		for (uint32_t m = 0; m < substeps; ++m, to += layout.dimension) {
			T values[B ? B : 1] = {};
			if constexpr (B != 0) {
				w += B * B;
				if (exists) add_product<B>(values, w, dx);
			}
			const T* const row = GRADIENT ? to : B ? values : from;
			T value = T(0);
			if (exists && last) value = row[i];
			else if (exists) for (uint32_t c = 0; c < b; ++c) value = fma(matrix[GRADIENT ? c * b : c], row[c], value);
			total = MODE == Weighting::points ? total + value : value;
			(GRADIENT ? from : to)[i] = total;
			if constexpr (B == 0) from += layout.dimension;
		}
	}
}

// Computes z from the path if it is null.
template<Weighting MODE, typename T>
void weight_increments(
	const EwInputs<T>& in, const Frames<T>& frames, const T* tables, T* z, const WeightedPath<T>& y, uint64_t offset, cudaStream_t stream
) {
	const uint64_t channels = y.channels(), parts = MODE == Weighting::points ? 1 : split_parts(channels, y.spans.steps);
	auto launch = [&]<int B>() {
		launch_threads(channels * parts, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_weight_ker<T, MODE, B><<<grid, threads, 0, stream>>>(in, frames, tables, z, y, offset, parts, first);
		});
	};
	if (z != nullptr) return launch.template operator()<0>();
	if constexpr (MODE != Weighting::gradient) dispatch_block<MAX_FUSED_BLOCK>(static_cast<uint32_t>(in.layout.block), launch, [] {});
}

// Replaces the values of all pieces by their sums from the start of the span, or from its end with REVERSE. The sums
// start from the totals of the parts before, which another pass with TOTALS writes first.
template<typename T, bool REVERSE, bool TOTALS>
__global__ void ew_accumulate_ker(WeightedPath<T> path, uint64_t parts, uint64_t first) {
	const Part part(first, path.channels(), path.dimension, path.spans.steps, parts);
	if (!part.exists) return;
	const uint64_t substeps = path.pieces / path.spans.steps;
	T* const values = path.increments(part.task) + part.channel + (REVERSE ? path.pieces - 1 : 0) * path.dimension;
	auto part_total = [&](uint64_t i) -> T& { return path.totals[(i * path.spans.tasks() + part.task) * path.dimension + part.channel]; };
	T total = T(0);
	if (!TOTALS) for (uint64_t i = 0; i < part.index; ++i) total += part_total(i);
	for (uint64_t i = part.begin * substeps; i < part.end * substeps; ++i) {
		T* const value = REVERSE ? values - i * path.dimension : values + i * path.dimension;
		total += *value;
		if (!TOTALS) *value = total;
	}
	if (TOTALS) part_total(part.index) = total;
}

template<bool REVERSE, typename T>
void accumulate(const WeightedPath<T>& path, cudaStream_t stream) {
	const uint64_t parts = path.sum_parts();
	auto pass = [&]<bool TOTALS>() {
		launch_threads(path.channels() * parts, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_accumulate_ker<T, REVERSE, TOTALS><<<grid, threads, 0, stream>>>(path, parts, first);
		});
	};
	if (parts > 1) pass.template operator()<true>();
	pass.template operator()<false>();
}

// Writes the points of the weighted path.
template<typename T>
void weight_points(const EwInputs<T>& in, const Frames<T>& frames, const T* tables, T* z, const WeightedPath<T>& y, uint64_t offset, cudaStream_t stream) {
	if (y.sum_parts() == 1) return weight_increments<Weighting::points>(in, frames, tables, z, y, offset, stream);
	weight_increments<Weighting::increments>(in, frames, tables, z, y, offset, stream);
	accumulate<false>(y, stream);
}

// Takes the gradient of y = E_t W_m dX back to the path, to W_m and to E_t without storing that of W_m dX. A thread has
// a block of a part of a path. The lanes of a warp take different paths, and then parts, so that they add to the same
// matrices, whose gradients they sum first. All lanes take the same steps for that, also past the end of the path.
template<typename T, int B>
__global__ void ew_fused_weight_grad_ker(
	EwInputs<T> in, Frames<T> frames, const T* __restrict__ tables, WeightedPath<T> y_grads, T* __restrict__ path_out, T* __restrict__ table_grads,
	uint64_t offset, uint64_t parts, uint64_t first
) {
	constexpr int MATRIX = B * B;
	const EwLayout& layout = in.layout;
	const uint64_t paths = frames.spans.paths, thread = thread_index(first), path = thread % paths, part = thread / paths % parts, block = thread / paths / parts;
	const bool active = block < layout.blocks();
	const uint64_t length = (layout.steps + parts - 1) / parts, begin = part * length, group = path / frames.tasks, channel = block * B, table = layout.table(path, 0);
	const uint32_t substeps = static_cast<uint32_t>(layout.substeps);
	const T* const w = active ? table_block(tables, layout, table, block) + MATRIX : nullptr;
	WarpSum frame_sum, table_sum;
	frame_sum.init(active ? (group * parts + part) * layout.blocks() + block : ~thread);
	table_sum.init(active ? table * layout.blocks() + block : ~thread);
	auto add = [&](const WarpSum& sum, T* to, T* values, uint32_t count) {
		for (uint32_t i = 0; i < count; ++i) {
			for (int r = 0; r < sum.rounds; ++r) sum.step(values[i], r);
			if (active && sum.last) myAtomicAdd(to + i, values[i]);
		}
	};
	auto add_point = [&](uint64_t point, const T* x) {
		T* const to = path_out + (offset + path) * in.input.stride + point * in.input.dimension + channel;
		static_for<B>([&]<int C>() { if (channel + C < in.input.dimension) myAtomicAdd(to + C, x[C]); });
	};

	T w_grad[MAX_FUSED_TABLE] = {}, point_grad[B] = {};  // the latter is that of the point before the segment
	for (uint64_t step = begin; step < begin + length; ++step) {
		T e_grad[MATRIX] = {};
		const bool exists = active && step < layout.steps, last = step + 1 >= layout.steps;
		const uint64_t frame = frames.index(group, min(step, layout.steps - 1), block);
		if (exists) {
			const T* const e = frames.to_end(frame);
			const T* y = y_grads.increments(y_grads.spans.task(path, step)) + step % y_grads.spans.steps * substeps * layout.dimension + channel;
			T dx[B], dx_grad[B] = {};
			static_for<B>([&]<int C>() { dx[C] = in.increment(offset + path, step, channel + C); });
			for (uint32_t m = 0; m < substeps; ++m, y += layout.dimension) {
				T z[B] = {}, z_grad[B] = {};
				add_product<B>(z, w + m * MATRIX, dx);
				if (last) static_for<B>([&]<int C>() { z_grad[C] = y[C]; });
				else add_product<B, true>(z_grad, e, y);
				add_outer<B>(e_grad, y, z);
				add_outer<B>(w_grad + m * MATRIX, z_grad, dx);
				add_product<B, true>(dx_grad, w + m * MATRIX, z_grad);
			}
			static_for<B>([&]<int C>() { point_grad[C] -= dx_grad[C]; });
			add_point(step, point_grad);
			static_for<B>([&]<int C>() { point_grad[C] = dx_grad[C]; });
			if (last || step + 1 == begin + length) add_point(step + 1, point_grad);
		}
		add(frame_sum, frames.gradient(frame), e_grad, MATRIX);  // that of the last segment is not used
	}
	add(table_sum, active ? table_block(table_grads, layout, table, block) + MATRIX : nullptr, w_grad, substeps * MATRIX);
}

template<typename T>
void pull_fused_weight(
	const EwInputs<T>& in, const Frames<T>& frames, const T* tables, const WeightedPath<T>& y_grads, T* path_out, T* table_grads, uint64_t offset, cudaStream_t stream
) {
	const uint64_t threads_each = frames.spans.paths * in.layout.blocks();
	// More parts would add to the gradients of the tables more often than they save time.
	const uint64_t parts = split_parts(threads_each, in.layout.steps, FULL_DEVICE / 4);
	dispatch_block<MAX_FUSED_BLOCK>(static_cast<uint32_t>(in.layout.block), [&]<int B>() {
		launch_threads(threads_each * parts, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_fused_weight_grad_ker<T, B><<<grid, threads, 0, stream>>>(in, frames, tables, y_grads, path_out, table_grads, offset, parts, first);
		});
	}, [] {});
}

// Adds the gradients of the matrices E_t in y = E_t z. `parts` threads share the paths of a group.
template<typename T>
__global__ void ew_weight_grad_ker(Frames<T> frames, const T* __restrict__ z, WeightedPath<T> y_grads, uint64_t parts, uint64_t first) {
	const EwLayout& layout = frames.layout;
	const uint64_t matrix_size = layout.matrix(), elements = frames.count() * matrix_size;
	const uint64_t thread = thread_index(first), index = thread % elements, part = thread / elements;
	if (part >= parts) return;
	const uint64_t b = layout.block, element = index % matrix_size, matrix = index / matrix_size;
	const uint64_t row = matrix / layout.blocks(), step = row % frames.spans.steps, group = row / frames.spans.steps;
	if (frames.last(step)) return;
	const uint64_t z_channel = matrix % layout.blocks() * b + element % b, y_channel = matrix % layout.blocks() * b + element / b;
	const uint32_t size = static_cast<uint32_t>(layout.substeps * layout.dimension), dimension = static_cast<uint32_t>(layout.dimension);
	T sum = T(0);
	const uint64_t paths = min(frames.tasks, frames.spans.paths), z_stride = parts * layout.steps * size, y_stride = parts * y_grads.stride();
	const uint32_t terms = static_cast<uint32_t>((paths - part + parts - 1) / parts);
	for (uint64_t task = group * frames.tasks; task < (group + 1) * frames.tasks; task += paths) {
		const uint64_t path = frames.spans.path(task) + part, segment = frames.spans.begin(task) + step;
		if (segment >= layout.steps) continue;
		const T* from_z = z + (path * layout.steps + segment) * size + z_channel;
		const T* from_y = y_grads.increments(y_grads.spans.task(path, segment)) + segment % y_grads.spans.steps * size + y_channel;
#pragma unroll 4
		for (uint32_t i = 0; i < terms; ++i, from_z += z_stride, from_y += y_stride)
			for (uint32_t m = 0; m < size; m += dimension) sum = fma(from_y[m], from_z[m], sum);
	}
	myAtomicAdd(frames.gradient(matrix) + element, sum);
}

// The signatures of all spans
template<typename T>
void path_signature(const EwInputs<T>& in, const WeightedPath<T>& path, T* out) {
	check_call(for_type<T>(signature_cuda_f, signature_cuda_d)(path.points, out, path.spans.tasks(), path.dimension, path.pieces + 1, in.degree, false, false, T(1),
		in.rows.skip == 0, nullptr, 0, 0, 0, signature_method::automatic, 0, false));
}

// The prefix-suffix method takes the segments of long paths side by side, so this needs no spans. Above degree 3 it
// waits for the device, which a captured graph cannot do, so there `sig` chooses.
template<typename T>
void path_signature_backprop(const EwInputs<T>& in, const WeightedPath<T>& path, const WeightedPath<T>& grads, const T* derivs, const T* sig) {
	check_call(for_type<T>(sig_backprop_cuda_f, sig_backprop_cuda_d)(path.points, grads.points, derivs, sig, path.spans.tasks(), path.dimension, path.pieces + 1, in.degree, false, false, T(1),
		in.rows.skip == 0, nullptr, 0, 0, 0, in.degree <= 3 ? signature_method::prefix_suffix : signature_method::automatic, 0, false));
}

// ---------------------------------------------------------------------------
// Signatures of the windows
// ---------------------------------------------------------------------------

// A thread takes a tile of words of a task.
struct WordGrid {
	int chunk;       // pieces of the path to keep in shared memory, or 0 to read them in place
	uint64_t words;  // tiles of words
	uint64_t first, count;  // tasks

	__device__ __forceinline__ uint64_t task() const { return first + cuda_batch_index(); }
	__device__ __forceinline__ uint64_t word() const { return thread_index(0); }
};

// The increments of a window of a path.
template<typename T>
struct IncrementChunks {
	const T* increments;
	T* shared;
	int dimension, chunk;

	__device__ __forceinline__ void load(int begin, int count) const {
		if (chunk == 0) return;
		__syncthreads();
		const T* const from = increments + static_cast<uint64_t>(begin) * dimension;
		share(count * dimension, [&](uint32_t i) { shared[i] = from[i]; });
		__syncthreads();
	}

	// Increment i of the chunk from `begin`
	__device__ __forceinline__ const T* row(int begin, int i) const {
		return chunk ? shared + i * dimension : increments + static_cast<uint64_t>(begin + i) * dimension;
	}
};

// Computes the states R_t of a window from the state before it, or from an empty one if `start` is null. Writes the
// last one to `ends`, and all of them to `rows` unless that is null.
template<typename T, int N>
__global__ __launch_bounds__(128)
void ew_window_forward_ker(WordGrid grid, WeightedPath<T> increments, int substeps, SigRows<const T> start, SigRows<T> rows, SigRows<T> ends) {
	if (cuda_batch_index() >= grid.count) return;
	const uint64_t task = grid.task();
	const int dimension = static_cast<int>(increments.dimension), total = static_cast<int>(rows.steps) * substeps;
	extern __shared__ double smem[];
	const IncrementChunks<T> y{ increments.increments(task) + rows.first * substeps * dimension, reinterpret_cast<T*>(smem), dimension, grid.chunk };

	const bool active = grid.word() < grid.words;
	using Word = TileWord<N, MAX_TILE>;
	const Word w(active ? grid.word() : 0, dimension);
	T s[Word::VALUES] = {};
	if (start.data != nullptr) w.each_value([&](int i, uint64_t position) { s[i] = start.at(task, start.first)[position - 1]; });
	auto store = [&](T* row) { w.each_owned([&](int i, uint64_t position) { row[position - 1] = s[i]; }); };
	T* row = rows.data == nullptr ? nullptr : rows.at(task, rows.first);
	uint64_t left = row == nullptr ? 0 : rows.existing(task);
	const int block_steps = grid.chunk ? grid.chunk : total;
	int next = substeps;
	for (int begin = 0; begin < total; begin += block_steps) {
		const int size = min(block_steps, total - begin);
		y.load(begin, size);
		if (!active) continue;
		for (int i = 0; i < size; ++i) {
			const T* const increment = y.row(begin, i);
			T z[Word::VALUES] = {}, h = T(1);
			w.each_letter([&](int i, uint32_t letter) { z[i] = increment[letter]; });
			if constexpr (N > 1) {
				h = cuda_horner::horner_chain_eval_<T, N - 1, N>(s, z);
				cuda_horner::horner_prefix_step_<T, N - 1>(s, z);
			}
			static_for<MAX_TILE>([&]<int I>() { s[N - 1 + I] = fma(h, z[N - 1 + I], s[N - 1 + I]); });
			if (left == 0 || begin + i + 1 != next) continue;
			next += substeps;
			store(row);
			row += rows.step_stride;
			--left;
		}
	}
	if (active) store(ends.at(task, ends.first));
}

// Adds the gradients of the state before the window and, with WRITES, of the increments, given those of the state
// after the window from outside of it. `states` holds the rows R_t without their last level.
template<typename T, int N, bool WRITES>
__global__ __launch_bounds__(128, N > 4 ? 1 : sizeof(T) == 4 ? 4 : 2)
void ew_window_backward_ker(
	WordGrid grid, WeightedPath<T> increments, int substeps, SigRows<const T> states, SigRows<const T> derivs,
	SigRows<const T> end_grads, WeightedPath<T> increment_grads, SigRows<T> start_grads
) {
	if (cuda_batch_index() >= grid.count) return;
	const uint64_t task = grid.task(), first_piece = derivs.first * substeps;
	const int dimension = static_cast<int>(increments.dimension), total = static_cast<int>(derivs.steps) * substeps, chunk = grid.chunk;
	extern __shared__ double smem[];
	const IncrementChunks<T> y{ increments.increments(task) + first_piece * dimension, reinterpret_cast<T*>(smem), dimension, chunk };
	T* const chunk_grads = y.shared + chunk * dimension;
	T* const out = increment_grads.increments(task) + first_piece * dimension;

	// All lanes take part in the sums over a warp. Those without words contribute zeros.
	const bool active = grid.word() < grid.words;
	using Word = TileWord<N, MAX_TILE>;
	const Word w(active ? grid.word() : 0, dimension);
	WarpSums<N> sums;
	if constexpr (WRITES) sums.init([&](int k) { return w.key(k); });
	T s[Word::VALUES] = {}, adj[Word::VALUES] = {};
	auto add_owned = [&](const T* row) { if (active) w.each_owned([&](int i, uint64_t position) { adj[i] += row[position - 1]; }); };
	add_owned(end_grads.at(task, end_grads.first));
	const int block_steps = chunk ? chunk : total;
	const uint64_t end_step = derivs.first + derivs.steps;
	const T *state = states.at(task, end_step), *deriv = derivs.at(task, end_step);  // of the segment after the current one
	for (int end = total; end > 0; end -= block_steps) {
		const int begin = max(end - block_steps, 0), size = end - begin;
		__syncthreads();
		if (WRITES && chunk) share(size * dimension, [&](uint32_t j) { chunk_grads[j] = T(0); });
		y.load(begin, size);
		for (int i = size - 1; i >= 0; --i) {
			if ((begin + i + 1) % substeps == 0) {
				state -= states.step_stride;
				deriv -= derivs.step_stride;
				add_owned(deriv);
				if constexpr (WRITES) static_for<N - 1>([&]<int K>() { s[K] = state[w.prefixes.index[K] - 1]; });
			}
			const T* const increment = y.row(begin, i);
			T z[Word::VALUES] = {}, z_grad[Word::VALUES], h = T(1), h_grad = T(0);
			w.each_letter([&](int i, uint32_t letter) { z[i] = increment[letter]; });
			static_for<MAX_TILE>([&]<int I>() { h_grad = fma(adj[N - 1 + I], z[N - 1 + I], h_grad); });
			if constexpr (N > 1) {
				if constexpr (WRITES) cuda_horner::horner_prefix_step_<T, N - 1, true>(s, z);
				cuda_horner::horner_prefix_pullback_<T, N - 1>(s, z, adj, z_grad);
				h = horner_chain_pullback_<T, N - 1, N>(s, z, h_grad, adj, z_grad);
			}
			if constexpr (WRITES) {
				static_for<MAX_TILE>([&]<int I>() { z_grad[N - 1 + I] = h * adj[N - 1 + I]; });
				sums.template reduce<Word::VALUES>(z_grad, [](int i) { return Word::key_of(i); });
				T* const to = chunk ? chunk_grads + i * dimension : out + static_cast<uint64_t>(begin + i) * dimension;
				w.each_letter([&](int i, uint32_t letter) { if (sums.sums[Word::key_of(i)].last) myAtomicAdd(to + letter, z_grad[i]); });
			}
		}
		if (!chunk || !WRITES) continue;
		__syncthreads();
		share(size * dimension, [&](uint32_t j) { myAtomicAdd(&out[static_cast<uint64_t>(begin) * dimension + j], chunk_grads[j]); });
	}
	if (active) w.each_value([&](int i, uint64_t position) { myAtomicAdd(start_grads.at(task, start_grads.first) + position - 1, adj[i]); });
}

// Calls launch<N>(blocks, threads, bytes of shared memory, grid) for a window, where N is the degree. A chunk
// of the path has `arrays` arrays in shared memory.
template<typename T, typename Launch>
void launch_window(const EwInputs<T>& in, const Window& window, uint64_t tasks, int arrays, const Launch& launch) {
	const EwLayout& layout = in.layout;
	const uint64_t words = tile_count(layout.dimension, in.degree, MAX_TILE);
	const unsigned int threads = cuda_sig_stream::sig_stream_block(words);
	const size_t row_bytes = arrays * layout.dimension * sizeof(T);
	const int chunk = cuda_sig_stream::sig_stream_chunk(static_cast<int>((window.end - window.begin) * layout.substeps), row_bytes);
	cuda_sig_stream::dispatch_degree(in.degree, [&]<int N>() {
		for (uint64_t offset = 0; offset < tasks;) {
			const auto batch = make_cuda_batch_grid_chunk((words + threads - 1) / threads, tasks, offset);
			launch.template operator()<N>(batch.grid, threads, chunk * row_bytes, WordGrid{ chunk, words, batch.offset, batch.size });
			offset += batch.size;
		}
	});
}

// Copies the signatures before every span, with zeros before the first one.
template<typename T>
__global__ void ew_starts_ker(SigRows<const T> rows, SigRows<T> starts, uint64_t width, uint64_t first, uint64_t count) {
	const uint64_t index = thread_index(first);
	if (index >= count) return;
	const uint64_t task = index / width, value = index % width, begin = rows.spans.begin(task);
	const bool exists = begin != 0 && begin <= rows.length;
	starts.at(task, starts.first)[value] = exists ? (rows.at(task, 0) - rows.step_stride)[value] : T(0);
}

// ---------------------------------------------------------------------------
// The two passes
// ---------------------------------------------------------------------------

template<typename T>
struct WeightedArrays {
	Spans spans;
	uint64_t width, lower_width;  // of a signature, and without its last level
	Frames<T> frames;
	T *window_values, *scratch;
	WeightedPath<T> path, path_grads;

	SpanTree<T> tree;  // for the last signature alone, if there are several spans

	// For all signatures
	std::optional<SpanScan<T>> scan;
	T* edges[2]; // the states or gradients on the two sides of a window, [tasks, width]
	T* states;       // R_t without its last level, [tasks, steps, lower_width]
	T* state_grads;  // [tasks, steps, width]
	T* partial;      // the state before a window with 1 to degree - 1 letters transformed, [degree - 1, tasks, width]

	WeightedArrays(const EwInputs<T>& in, uint64_t offset, uint64_t count, bool backward, Arena<T>& arena, cudaStream_t cuda_stream) {
		const EwLayout& layout = in.layout;
		const bool stream = in.rows.stream;
		auto take = [&](bool needed, uint64_t rows, uint64_t columns) {
			return arena.take(needed ? rows : 0, columns);
		};
		spans = in.spans(count);
		width = in.rows.size - 1;
		lower_width = host_sig_length(layout.dimension, in.degree - 1) - 1;
		const uint64_t tasks = spans.tasks(), pieces = spans.steps * layout.substeps;

		const Spans frame_spans = stream ? spans : Spans::make(0, layout.steps, count);
		const uint64_t sharing = layout.batch_tables ? 1 : layout.step_tables ? count : frame_spans.tasks();
		frames = { layout, frame_spans, frame_spans.tasks() / sharing, sharing, stream, nullptr, nullptr, nullptr };
		frames.matrices = take(true, frames.count(), frames.spacing());
		frames.grads = take(backward, frames.count(), 2 * layout.matrix());
		frames.ends = reinterpret_cast<uint32_t*>(take(stream, frame_spans.steps, 1));
		window_values = take(stream, cuda_ew::window_values<T>(layout, spans), 1);
		scratch = arena.take(table_scratch<T>(layout, frames.rows(), backward));
		path = { take(true, tasks, (1 + pieces) * layout.dimension), layout.dimension, pieces, spans, nullptr };
		path_grads = { take(backward, tasks, path.stride()), layout.dimension, pieces, spans, nullptr };
		path.totals = path_grads.totals = take(!stream, path.most_totals(), 1);

		tree = { take(!stream && spans.bits != 0, 2 * tasks, in.rows.width()), count * in.rows.width() };

		if (stream) scan.emplace(in, offset, spans, backward, arena, cuda_stream);
		for (T*& edge : edges) edge = take(stream, tasks, width);
		states = take(stream && backward, tasks * spans.steps, lower_width);
		state_grads = take(stream && backward, tasks * spans.steps, width);
		partial = take(stream && backward, (in.degree - 1) * tasks, width);
	}

	SigRows<T> row(T* data, uint64_t step) const { return one_row(data, width, spans.tasks(), step); }
};

// Computes the matrices of all segments and the weighted path. Returns the windows, if there are any.
template<typename T>
std::vector<Window> weight_path(const EwInputs<T>& in, const WeightedArrays<T>& arrays, const T* tables, T* increments, uint64_t offset, cudaStream_t stream) {
	const Frames<T>& frames = arrays.frames;
	std::vector<Window> windows;
	if (in.rows.stream) windows = make_windows(in, frames, arrays.window_values, arrays.scratch, offset, stream);
	launch_tables<T, ew_flow::FORWARD_SCRATCH>(in.layout, frames.rows(), arrays.scratch, FramesForward<T>{ in, frames, offset }, stream);
	if (in.rows.stream) weight_increments<Weighting::increments>(in, frames, tables, increments, arrays.path, offset, stream);
	else weight_points(in, frames, tables, increments, arrays.path, offset, stream);
	return windows;
}

// The segment before a window, whose matrix leads to the end of the window.
template<typename T>
uint64_t segment_before(const WeightedArrays<T>& arrays, const Window& window) {
	return (window.begin == 0 ? arrays.spans.steps : window.begin) - 1;
}

// Takes all spans from the states `starts`, or from empty ones if that is null, to the states after them, which are
// written to `ends`. Also writes the states R_t to `rows` unless that is null.
template<typename T>
void run_windows(
	const EwInputs<T>& in, const WeightedArrays<T>& arrays, const std::vector<Window>& windows, const T* starts, const SigRows<T>& rows, T* ends,
	cudaStream_t stream
) {
	const uint64_t tasks = arrays.spans.tasks();
	for (const Window& window : windows) {
		const uint64_t before = segment_before(arrays, window);
		const T* const state = window.begin == 0 ? starts : ends;
		const SigRows<T> start = arrays.row(state == nullptr ? nullptr : arrays.edges[0], before);
		if (state != nullptr) transform_rows<false>(Transform<T>::across(arrays.frames), one_row(state, arrays.width, tasks, before), start, in.degree, stream);
		launch_window(in, window, tasks, 1, [&]<int N>(dim3 blocks, unsigned int threads, size_t shared, const WordGrid& grid) {
			ew_window_forward_ker<T, N><<<blocks, threads, shared, stream>>>(
				grid, arrays.path, static_cast<int>(in.layout.substeps), start, rows.part(window.begin, window.end), arrays.row(ends, 0));
		});
	}
}

// Takes the gradients edges[0] of the states after all spans back to the states before them, which end up in edges[0]
// again. With GRADIENTS, also adds those of the weighted path and of the matrices from one window to the next.
template<bool GRADIENTS, typename T>
void pull_windows(const EwInputs<T>& in, WeightedArrays<T>& arrays, const std::vector<Window>& windows, const SigRows<const T>& sig, cudaStream_t stream) {
	const Frames<T>& frames = arrays.frames;
	const uint64_t steps = arrays.spans.steps, tasks = arrays.spans.tasks(), width = arrays.width;
	const int degree = in.degree;
	const auto across = Transform<T>::across(frames);
	const SigRows<T> states = task_rows(arrays.states, arrays.lower_width, steps, tasks), state_grads = task_rows(arrays.state_grads, width, steps, tasks);

	for (auto window = windows.rbegin(); window != windows.rend(); ++window) {
		const uint64_t before = segment_before(arrays, *window);
		const SigRows<T> grads = arrays.row(arrays.edges[1], before);
		fill_zero(grads.data, tasks * width, stream);
		launch_window(in, *window, tasks, GRADIENTS ? 2 : 1, [&]<int N>(dim3 blocks, unsigned int threads, size_t shared, const WordGrid& grid) {
			ew_window_backward_ker<T, N, GRADIENTS><<<blocks, threads, shared, stream>>>(
				grid, arrays.path, static_cast<int>(in.layout.substeps), states.part(window->begin, window->end), state_grads.part(window->begin, window->end),
				arrays.row(arrays.edges[0], 0), arrays.path_grads, grads);
		});
		std::swap(arrays.edges[0], arrays.edges[1]);
		if (window->begin == 0 && arrays.spans.bits == 0) break;

		if (GRADIENTS) {
			// The transform took one letter at a time
			auto partial = [&](int axis) { return arrays.row(arrays.partial + (axis - 1) * tasks * width, before); };
			auto input = [&](int axis) -> SigRows<const T> {
				if (axis != 0) return partial(axis);
				if (window->begin == 0) return arrays.row(arrays.scan->edges, before);
				return sig.part(before, window->begin);
			};
			for (int axis = 1; axis < degree; ++axis) transform_axis<false>(across, input(axis - 1), partial(axis), degree, axis - 1, stream);
			for (int axis = degree; axis-- > 0;) {
				contract_axis(across, grads, input(axis), frames.contraction(0), degree, axis, stream);
				transform_axis<true>(across, grads, grads, degree, axis, stream);
			}
		}
		else transform_rows<true>(across, grads, grads, degree, stream);
	}
}

// Replaces the gradients of the weighted path by those of its increments and adds those of the matrices of
// the segments to `frames`, given the gradients of the signatures of all segments.
template<typename T>
void pull_rows(
	const EwInputs<T>& in, WeightedArrays<T>& arrays, const std::vector<Window>& windows, const SigRows<const T>& sig,
	const SigRows<const T>& derivs, cudaStream_t stream
) {
	const Frames<T>& frames = arrays.frames;
	const uint64_t steps = arrays.spans.steps, tasks = arrays.spans.tasks(), values = tasks * arrays.width;
	const auto weight = Transform<T>::within(frames, false), unweight = Transform<T>::within(frames, true);
	transform_rows<false>(weight, sig, task_rows(arrays.states, arrays.lower_width, steps, tasks), in.degree - 1, stream);
	pull_transform_rows(unweight, derivs, sig, task_rows(arrays.state_grads, arrays.width, steps, tasks), frames.contraction(0), in.degree, stream);

	fill_zero(arrays.edges[0], values, stream);
	if (arrays.spans.bits != 0) {
		const SpanScan<T>& scan = *arrays.scan;
		pull_windows<false>(in, arrays, windows, sig, stream);
		copy_values(arrays.edges[0], scan.span_grads(), values, stream);
		run_windows<T>(in, arrays, windows, nullptr, SigRows<T>{}, scan.span_signatures(), stream);
		scan.join();
		scan.ends(arrays.edges[0]);
		launch_threads(values, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_starts_ker<T><<<grid, threads, 0, stream>>>(sig, arrays.row(scan.edges, 0), arrays.width, first, values);
		});
	}
	fill_zero(arrays.path_grads.points, tasks * arrays.path_grads.stride(), stream);
	pull_windows<true>(in, arrays, windows, sig, stream);
}

}  // namespace

template<typename T>
size_t weighted_scratch(const EwInputs<T>& in, uint64_t count, bool backward) {
	Arena<T> arena;
	WeightedArrays<T>(in, 0, count, backward, arena, nullptr);
	return arena.used;
}

template<typename T>
void compute_weighted_states(const EwInputs<T>& in, const T* tables, T* increments, T* out, uint64_t offset, uint64_t count, T* scratch, cudaStream_t stream) {
	Arena<T> arena{ scratch };
	const WeightedArrays<T> arrays(in, offset, count, false, arena, stream);
	const Spans& spans = arrays.spans;
	const std::vector<Window> windows = weight_path(in, arrays, tables, increments, offset, stream);
	if (!in.rows.stream) {
		path_signature(in, arrays.path, spans.bits == 0 ? out : arrays.tree.at(spans.count()));
		multiply_spans(arrays.tree, spans, out, in.layout.dimension, in.degree, in.rows.skip == 0);
		return;
	}
	if (spans.bits != 0) {
		run_windows<T>(in, arrays, windows, nullptr, SigRows<T>{}, arrays.scan->span_signatures(), stream);
		arrays.scan->join();
		arrays.scan->starts();
	}
	const SigRows<T> rows = output_rows(out, in.rows, spans);
	run_windows(in, arrays, windows, arrays.scan->edges, rows, arrays.edges[1], stream);
	if (windows.size() != spans.steps) transform_rows<false>(Transform<T>::within(arrays.frames, true), rows, rows, in.degree, stream);
	write_scalar_terms(out, in.rows, count, stream);
}

template<typename T>
void pull_weighted_states(
	const EwInputs<T>& in, const T* tables, T* increments, const T* derivs, const T* sig, T* increment_grads,
	T* path_out, T* table_grads, T* decay_out, T* clock_out,
	uint64_t offset, uint64_t count, T* scratch, cudaStream_t stream
) {
	Arena<T> arena{ scratch };
	WeightedArrays<T> arrays(in, offset, count, true, arena, stream);
	const Spans& spans = arrays.spans;
	const Frames<T>& frames = arrays.frames;
	const uint64_t elements = frames.count() * in.layout.matrix();
	const std::vector<Window> windows = weight_path(in, arrays, tables, increments, offset, stream);
	fill_zero(frames.grads, 2 * elements, stream);
	if (in.rows.stream) pull_rows(in, arrays, windows, output_rows(sig, in.rows, spans), output_rows(derivs, in.rows, spans), stream);
	else {
		path_signature_backprop(in, arrays.path, arrays.path_grads, derivs, sig);
		accumulate<true>(arrays.path_grads, stream);
	}
	if (increments == nullptr) pull_fused_weight(in, frames, tables, arrays.path_grads, path_out, table_grads, offset, stream);
	else {
		const uint64_t parts = split_parts(elements, std::min(frames.tasks, arrays.spans.paths));
		launch_threads(elements * parts, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_weight_grad_ker<T><<<grid, threads, 0, stream>>>(frames, increments, arrays.path_grads, parts, first);
		});
		weight_increments<Weighting::gradient>(in, frames, tables, increment_grads, arrays.path_grads, offset, stream);
	}
	launch_tables<T, ew_flow::BACKWARD_SCRATCH>(in.layout, frames.rows(), arrays.scratch,
		FramesBackward<T>{ in, frames, decay_out, clock_out, offset }, stream);
}

#define INSTANTIATE_EW_WEIGHTED(T) \
	template size_t weighted_scratch(const EwInputs<T>&, uint64_t, bool); \
	template void compute_weighted_states(const EwInputs<T>&, const T*, T*, T*, uint64_t, uint64_t, T*, cudaStream_t); \
	template void pull_weighted_states(const EwInputs<T>&, const T*, T*, const T*, const T*, T*, T*, T*, T*, T*, uint64_t, uint64_t, T*, cudaStream_t);
INSTANTIATE_EW_WEIGHTED(float)
INSTANTIATE_EW_WEIGHTED(double)
#undef INSTANTIATE_EW_WEIGHTED

}  // namespace cuda_ew
