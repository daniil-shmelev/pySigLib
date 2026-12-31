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
// thread per word, and S_t = E_t^-1 R_t afterwards. The next window starts from its own E applied to S_e. The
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
			if (!(value <= cost)) cost = value;  // keeps a NaN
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
		const T* const decay = in.decay + at.decay;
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

		T tau_grad = T(0);
		ew_flow::backward(ops, decay, at.tau, 1, frames.to_end(at.index), grad, scratch, [&](uint64_t i, T value) {
			const uint64_t b = in.layout.block, entry = i % b * b + i / b;  // transposed
			myAtomicAdd(decay_out + at.decay + entry, -at.tau * value);
			tau_grad = fma(-value, decay[entry], tau_grad);
		});
		if (clock_out == nullptr) return;
		myAtomicAdd(clock_out + at.end, tau_grad);
		myAtomicAdd(clock_out + at.begin, -tau_grad);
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
template<typename T, Weighting MODE>
__global__ void ew_weight_ker(Frames<T> frames, T* __restrict__ z, WeightedPath<T> y, uint64_t parts, uint64_t first) {
	const Part part(first, y.channels(), y.dimension, y.spans.steps, parts);
	if (!part.exists) return;
	constexpr bool GRADIENT = MODE == Weighting::gradient;
	const EwLayout& layout = frames.layout;
	const uint64_t path = y.spans.path(part.task), begin = y.spans.begin(part.task);
	const uint32_t b = static_cast<uint32_t>(layout.block), i = static_cast<uint32_t>(part.channel % b), substeps = static_cast<uint32_t>(layout.substeps);
	const uint64_t group = frames.spans.task(path, begin) / frames.tasks, offset = begin % frames.spans.steps;
	T* from = z + (path * layout.steps + begin + part.begin) * substeps * layout.dimension + part.channel;
	T* to = y.increments(part.task) + part.begin * substeps * layout.dimension + part.channel;
	if (part.index == 0 && !GRADIENT) *(to - layout.dimension) = T(0);
	T total = T(0);
	for (uint64_t step = part.begin; step < part.end; ++step) {
		const bool exists = begin + step < layout.steps, last = frames.last(offset + step);
		if (GRADIENT && !exists) return;
		const T* const matrix = frames.to_end(frames.index(group, offset + step, part.channel / b)) + (GRADIENT ? i : i * b);
		for (uint32_t m = 0; m < substeps; ++m, from += layout.dimension, to += layout.dimension) {
			const T* const in = (GRADIENT ? to : from) - i;  // the values of the block
			T value = T(0);
			if (exists && last) value = in[i];
			else if (exists) for (uint32_t c = 0; c < b; ++c) value = fma(matrix[GRADIENT ? c * b : c], in[c], value);
			total = MODE == Weighting::points ? total + value : value;
			*(GRADIENT ? from : to) = total;
		}
	}
}

template<Weighting MODE, typename T>
void weight_increments(const Frames<T>& frames, T* z, const WeightedPath<T>& y, cudaStream_t stream) {
	const uint64_t channels = y.channels(), parts = MODE == Weighting::points ? 1 : split_parts(channels, y.spans.steps);
	launch_threads(channels * parts, [&](uint64_t first, unsigned int grid, unsigned int threads) {
		ew_weight_ker<T, MODE><<<grid, threads, 0, stream>>>(frames, z, y, parts, first);
	});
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

// Fused increments + weighting for !stream when block <= 8: computes y = E_t * W_m * dX directly from path + tables!
template<typename T, int B, Weighting MODE>
__global__ void ew_fused_weight_ker(
	EwInputs<T> in, Frames<T> frames, const T* __restrict__ tables, WeightedPath<T> y, uint64_t offset_path, uint64_t parts, uint64_t first
) {
	const Part part(first, y.channels(), y.dimension, y.spans.steps, parts);
	if (!part.exists) return;
	const EwLayout& layout = frames.layout;
	const uint64_t path = y.spans.path(part.task), begin = y.spans.begin(part.task);
	const uint32_t i = static_cast<uint32_t>(part.channel % B), substeps = static_cast<uint32_t>(layout.substeps);
	const uint64_t blk = part.channel / B;
	const uint64_t group = frames.spans.task(path, begin) / frames.tasks, f_off = begin % frames.spans.steps;
	T* to = y.increments(part.task) + part.begin * substeps * layout.dimension + part.channel;
	if (part.index == 0) *(to - layout.dimension) = T(0);
	T total = T(0);
	for (uint64_t step = part.begin; step < part.end; ++step) {
		const uint64_t seg = begin + step;
		const bool exists = seg < layout.steps, last = frames.last(f_off + step);
		T dx[B];
		if (exists) {
			cuda_horner::static_for<B>([&]<int J>() { dx[J] = in.increment(offset_path + path, seg, blk * B + J); });
		}
		const T* const e_row = frames.to_end(frames.index(group, f_off + step, blk)) + i * B;
		const T* w_base = exists ? (table_block(tables, layout, layout.table(path, seg), blk) + B * B) : nullptr;
		for (uint32_t m = 0; m < substeps; ++m, to += layout.dimension) {
			T value = T(0);
			if (exists) {
				const T* wm = w_base + m * B * B;
				if (last) {
					const T* wr = wm + i * B;
					cuda_horner::static_for<B>([&]<int J>() { value = fma(wr[J], dx[J], value); });
				}
				else {
					cuda_horner::static_for<B>([&]<int C>() {
						T zc = T(0);
						const T* wr = wm + C * B;
						cuda_horner::static_for<B>([&]<int J>() { zc = fma(wr[J], dx[J], zc); });
						value = fma(e_row[C], zc, value);
					});
				}
			}
			total = MODE == Weighting::points ? total + value : value;
			*to = total;
		}
	}
}

template<Weighting MODE, typename T>
void fused_weight_increments(const EwInputs<T>& in, const Frames<T>& frames, const T* tables, const WeightedPath<T>& y, uint64_t offset, cudaStream_t stream) {
	const uint64_t channels = y.channels(), parts = MODE == Weighting::points ? 1 : split_parts(channels, y.spans.steps);
	dispatch_block<8>(static_cast<uint32_t>(in.layout.block), [&]<int B>() {
		launch_threads(channels * parts, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_fused_weight_ker<T, B, MODE><<<grid, threads, 0, stream>>>(in, frames, tables, y, offset, parts, first);
		});
	}, [] {});
}

// Writes the points of the weighted path.
template<typename T>
void weight_points(const EwInputs<T>& in, const Frames<T>& frames, const T* tables, T* z, const WeightedPath<T>& y, uint64_t offset, cudaStream_t stream) {
	if (z == nullptr) {
		if (y.sum_parts() == 1) return fused_weight_increments<Weighting::points>(in, frames, tables, y, offset, stream);
		fused_weight_increments<Weighting::increments>(in, frames, tables, y, offset, stream);
		accumulate<false>(y, stream);
		return;
	}
	if (y.sum_parts() == 1) return weight_increments<Weighting::points>(frames, z, y, stream);
	weight_increments<Weighting::increments>(frames, z, y, stream);
	accumulate<false>(y, stream);
}

// Fused backward weight pullback for !stream && block <= 8:
// Replaces ew_weight_grad_ker + ew_weight_ker<gradient> + ew_path_grad_ker + ew_table_grad_ker in ONE pass.
template<typename T, int B>
__global__ void ew_fused_weight_bwd_ker(
	EwInputs<T> in, Frames<T> frames, const T* __restrict__ tables, WeightedPath<T> y_grads,
	T* __restrict__ path_out, T* __restrict__ table_grads, uint64_t offset_path, uint64_t parts, uint64_t first
) {
	const EwLayout& layout = frames.layout;
	const uint64_t nb = layout.blocks(), total_blks = frames.spans.paths * nb;
	const uint64_t thread = thread_index(first), part_idx = thread / total_blks;
	if (part_idx >= parts) return;
	const uint64_t pb = thread - part_idx * total_blks, path = pb / nb;
	const uint32_t blk = static_cast<uint32_t>(pb - path * nb);
	const uint64_t len = (layout.steps + parts - 1) / parts;
	const uint64_t begin = min(part_idx * len, layout.steps), end = min(begin + len, layout.steps);
	if (begin >= end) return;

	const uint32_t M = static_cast<uint32_t>(layout.substeps), dim = static_cast<uint32_t>(layout.dimension), step_size = M * dim;
	const uint64_t in_dim = in.input.dimension, group = path / frames.tasks;
	T* const pout_base = path_out + (offset_path + path) * in.input.stride;
	const uint32_t lane = threadIdx.x & 31u;
	// Warp-reduce E_grad & W_grad across (32 / nb) paths in the same warp to cut global atomics by 4x-8x.
	const bool warp_red = (layout.batch_tables == 0) && (nb >= 1u) && (nb <= 16u) && ((nb & (nb - 1u)) == 0u) && ((total_blks & 31u) == 0u);
	auto flush_mat = [&](T* dst, const T* src) {
		cuda_horner::static_for<B * B>([&]<int I>() {
			T v = src[I];
			if (warp_red) {
				for (uint32_t st = static_cast<uint32_t>(nb); st < 32u; st <<= 1) v += __shfl_down_sync(0xffffffff, v, st);
				if (lane < nb) myAtomicAdd(dst + I, v);
			}
			else myAtomicAdd(dst + I, v);
		});
	};

	const bool reg_wgrad = (layout.step_tables == 0) && (B <= 2) && (M <= 4);
	constexpr int WG_SZ = (B <= 2) ? (4 * B * B) : 1;
	T wg_acc[WG_SZ], prev_dxg[B];
	if (reg_wgrad) cuda_horner::static_for<WG_SZ>([&]<int I>() { wg_acc[I] = T(0); });
	cuda_horner::static_for<B>([&]<int J>() { prev_dxg[J] = T(0); });

	for (uint64_t seg = begin; seg < end; ++seg) {
		T dx[B], e_reg[B * B], eg_reg[B * B], dxg[B];
		cuda_horner::static_for<B>([&]<int J>() { dx[J] = in.increment(offset_path + path, seg, blk * B + J); dxg[J] = T(0); });
		const uint64_t f_idx = frames.index(group, seg, blk), tbl = layout.table(path, seg);
		const bool is_last = frames.last(seg);
		if (!is_last) {
			const T* const e_mat = frames.to_end(f_idx);
			cuda_horner::static_for<B * B>([&]<int I>() { e_reg[I] = e_mat[I]; eg_reg[I] = T(0); });
		}
		const T* const w_base = table_block(tables, layout, tbl, blk) + B * B;
		T* const tg_base = reg_wgrad ? nullptr : (table_block(table_grads, layout, tbl, blk) + B * B);
		const T* yg_ptr = y_grads.increments(y_grads.spans.task(path, seg)) + (seg % y_grads.spans.steps) * step_size + blk * B;

		for (uint32_t m = 0; m < M; ++m, yg_ptr += dim) {
			const T* const wm = w_base + m * B * B;
			T yg[B], zg[B];
			cuda_horner::static_for<B>([&]<int I>() { yg[I] = yg_ptr[I]; });
			if (is_last) cuda_horner::static_for<B>([&]<int I>() { zg[I] = yg[I]; });
			else {
				T z[B];
				cuda_horner::static_for<B>([&]<int I>() {
					T s = T(0);
					cuda_horner::static_for<B>([&]<int J>() { s = fma(wm[I * B + J], dx[J], s); });
					z[I] = s;
				});
				cuda_horner::static_for<B>([&]<int I>() {
					cuda_horner::static_for<B>([&]<int J>() { eg_reg[I * B + J] = fma(yg[I], z[J], eg_reg[I * B + J]); });
				});
				cuda_horner::static_for<B>([&]<int J>() {
					T s = T(0);
					cuda_horner::static_for<B>([&]<int I>() { s = fma(e_reg[I * B + J], yg[I], s); });
					zg[J] = s;
				});
			}
			cuda_horner::static_for<B>([&]<int J>() {
				T s = dxg[J];
				cuda_horner::static_for<B>([&]<int I>() { s = fma(wm[I * B + J], zg[I], s); });
				dxg[J] = s;
			});
			if (reg_wgrad) {
				if constexpr (B <= 2) {
					T* const dst = wg_acc + m * B * B;
					cuda_horner::static_for<B>([&]<int I>() { cuda_horner::static_for<B>([&]<int J>() { dst[I * B + J] = fma(zg[I], dx[J], dst[I * B + J]); }); });
				}
			}
			else {
				T* const dst = tg_base + m * B * B;
				cuda_horner::static_for<B>([&]<int I>() { cuda_horner::static_for<B>([&]<int J>() { myAtomicAdd(dst + I * B + J, zg[I] * dx[J]); }); });
			}
		}
		if (!is_last) flush_mat(frames.gradient(f_idx), eg_reg);

		cuda_horner::static_for<B>([&]<int J>() {
			const uint64_t ch = static_cast<uint64_t>(blk) * B + J;
			if (ch < in_dim) {
				if (seg == begin) myAtomicAdd(pout_base + seg * in_dim + ch, -dxg[J]);
				else pout_base[seg * in_dim + ch] = prev_dxg[J] - dxg[J];
			}
			prev_dxg[J] = dxg[J];
		});
	}
	cuda_horner::static_for<B>([&]<int J>() {
		const uint64_t ch = static_cast<uint64_t>(blk) * B + J;
		if (ch < in_dim) myAtomicAdd(pout_base + end * in_dim + ch, prev_dxg[J]);
	});
	if (reg_wgrad) {
		if constexpr (B <= 2) {
			T* const tg_base = table_block(table_grads, layout, layout.table(path, 0), blk) + B * B;
			for (uint32_t m = 0; m < M; ++m) flush_mat(tg_base + m * B * B, wg_acc + m * B * B);
		}
	}
}

template<typename T>
void fused_weight_bwd(
	const EwInputs<T>& in, const Frames<T>& frames, const T* tables, const WeightedPath<T>& y_grads,
	T* path_out, T* table_grads, uint64_t offset, cudaStream_t stream
) {
	const uint64_t total_blks = frames.spans.paths * in.layout.blocks();
	const uint64_t parts = split_parts(total_blks, in.layout.steps);
	dispatch_block<8>(static_cast<uint32_t>(in.layout.block), [&]<int B>() {
		launch_threads(total_blks * parts, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_fused_weight_bwd_ker<T, B><<<grid, threads, 0, stream>>>(in, frames, tables, y_grads, path_out, table_grads, offset, parts, first);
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

// A thread takes a word of a task.
struct WordGrid {
	int chunk;       // pieces of the path to keep in shared memory, or 0 to read them in place
	uint64_t words;
	uint64_t first, count;  // tasks

	__device__ __forceinline__ uint64_t task() const { return first + cuda_batch_index(); }
	__device__ __forceinline__ uint64_t word() const { return static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; }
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
		for (int i = threadIdx.x; i < count * dimension; i += blockDim.x) shared[i] = from[i];
		__syncthreads();
	}

	template<int N>
	__device__ __forceinline__ void gather(T* z, const cuda_sig_stream::WordPrefixes<N>& w, int begin, int i) const {
		const T* const row = chunk ? shared + i * dimension : increments + static_cast<uint64_t>(begin + i) * dimension;
		cuda_horner::static_for<N>([&]<int K>() { z[K] = row[w.letters[K]]; });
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
	cuda_sig_stream::WordPrefixes<N> w;
	T s[N];
	cuda_horner::static_for<N>([&]<int K>() { s[K] = T(0); });
	if (active) {
		w.init(grid.word(), dimension, 0);
		if (start.data != nullptr) cuda_horner::static_for<N>([&]<int K>() { s[K] = start.at(task, start.first)[w.index[K]]; });
	}
	T* row = rows.data == nullptr ? nullptr : rows.at(task, rows.first);
	uint64_t left = row == nullptr ? 0 : rows.existing(task);
	const int block_steps = grid.chunk ? grid.chunk : total;
	int next = substeps;
	for (int begin = 0; begin < total; begin += block_steps) {
		const int size = min(block_steps, total - begin);
		y.load(begin, size);
		if (!active) continue;
		for (int i = 0; i < size; ++i) {
			T z[N];
			y.template gather<N>(z, w, begin, i);
			cuda_horner::horner_prefix_step_<T, N>(s, z);
			if (left == 0 || begin + i + 1 != next) continue;
			next += substeps;
			cuda_horner::static_for<N>([&]<int K>() {
				if (K >= w.first_owned) row[w.index[K]] = s[K];
			});
			row += rows.step_stride;
			--left;
		}
	}
	if (active) cuda_horner::static_for<N>([&]<int K>() {
		if (K >= w.first_owned) ends.at(task, ends.first)[w.index[K]] = s[K];
	});
}

// Adds the gradients of the state before the window and, unless they are null, of the increments, given those of the
// state after the window from outside of it. `states` holds the rows R_t without their last level.
template<typename T, int N>
__global__ __launch_bounds__(128)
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
	const bool writes = increment_grads.points != nullptr;
	T* const out = increment_grads.increments(task) + first_piece * dimension;

	const bool active = grid.word() < grid.words;
	cuda_sig_stream::WordPrefixes<N> w;
	if (active) w.init(grid.word(), dimension, 0);
	WarpSum sums[N];  // over the words with the same letter
	cuda_horner::static_for<N>([&]<int K>() { sums[K].init(active ? w.letters[K] : dimension + threadIdx.x); });
	T s[N], adj[N];
	cuda_horner::static_for<N>([&]<int K>() {
		s[K] = T(0);
		adj[K] = active && K >= w.first_owned ? end_grads.at(task, end_grads.first)[w.index[K]] : T(0);
	});
	const int block_steps = chunk ? chunk : total;
	const uint64_t end_step = derivs.first + derivs.steps;
	const T *state = states.at(task, end_step), *deriv = derivs.at(task, end_step);  // of the segment after the current one
	for (int end = total; end > 0; end -= block_steps) {
		const int begin = max(end - block_steps, 0), size = end - begin;
		__syncthreads();
		if (chunk) for (int j = threadIdx.x; j < size * dimension; j += blockDim.x) chunk_grads[j] = T(0);
		y.load(begin, size);
		for (int i = size - 1; i >= 0; --i) {
			T pg[N];
			if (active) {
				if ((begin + i + 1) % substeps == 0) {
					state -= states.step_stride;
					deriv -= derivs.step_stride;
					cuda_horner::static_for<N>([&]<int K>() {
						if (K >= w.first_owned) adj[K] += deriv[w.index[K]];
						if (K < N - 1) s[K] = state[w.index[K]];
					});
				}
				T z[N];
				y.template gather<N>(z, w, begin, i);
				if constexpr (N > 1) cuda_horner::horner_prefix_step_<T, N - 1, true>(s, z);
				cuda_horner::horner_prefix_pullback_<T, N>(s, z, adj, pg);
			}
			else cuda_horner::static_for<N>([&]<int K>() { pg[K] = T(0); });
			if (!writes) continue;
			T* const to = chunk ? chunk_grads + i * dimension : out + static_cast<uint64_t>(begin + i) * dimension;
			cuda_horner::static_for<N>([&]<int K>() {
				for (int r = 0; r < sums[K].rounds; ++r) sums[K].step(pg[K], r);
				if (active && sums[K].last) myAtomicAdd(to + w.letters[K], pg[K]);
			});
		}
		if (!chunk || !writes) continue;
		__syncthreads();
		for (int j = threadIdx.x; j < size * dimension; j += blockDim.x) myAtomicAdd(&out[static_cast<uint64_t>(begin) * dimension + j], chunk_grads[j]);
	}
	if (active) cuda_horner::static_for<N>([&]<int K>() {
		myAtomicAdd(start_grads.at(task, start_grads.first) + w.index[K], adj[K]);
	});
}

// Trailing-letter tiled window forward kernel for N in {2, 3, 4}: shares prefix tree across TC trailing letters.
template<typename T, int N, int TC>
__global__ __launch_bounds__(128)
void ew_window_forward_tiled_ker(
	WordGrid grid, WeightedPath<T> increments, int substeps, SigRows<const T> start, SigRows<T> rows, SigRows<T> ends
) {
	if (cuda_batch_index() >= grid.count) return;
	const uint64_t task = grid.task();
	const uint32_t dim = static_cast<uint32_t>(increments.dimension);
	const int total = static_cast<int>(rows.steps) * substeps;
	extern __shared__ double smem[];
	const IncrementChunks<T> y{ increments.increments(task) + rows.first * substeps * dim, reinterpret_cast<T*>(smem), static_cast<int>(dim), grid.chunk };

	const uint64_t lane = grid.word();
	const bool active = lane < grid.words;
	const TiledPrefix<N, TC> tp(lane, active, dim);

	T s_pre[N - 1], s_top[TC];
	cuda_horner::static_for<N - 1>([&]<int K>() { s_pre[K] = T(0); });
	cuda_horner::static_for<TC>([&]<int I>() { s_top[I] = T(0); });
	if (active && start.data != nullptr) {
		const T* const st = start.at(task, start.first);
		cuda_horner::static_for<N - 1>([&]<int K>() { s_pre[K] = st[tp.pre_pos[K]]; });
		load_vec_<TC>(st + tp.top_pos, s_top, tp.valid);
	}

	T* row = rows.data == nullptr ? nullptr : rows.at(task, rows.first);
	uint64_t left = row == nullptr ? 0 : rows.existing(task);
	const int block_steps = grid.chunk ? grid.chunk : total;
	int next = substeps;
	for (int begin = 0; begin < total; begin += block_steps) {
		const int size = min(block_steps, total - begin);
		y.load(begin, size);
		if (!active) continue;
		for (int i = 0; i < size; ++i) {
			const T* const yrow = grid.chunk ? (y.shared + i * dim) : (y.increments + static_cast<uint64_t>(begin + i) * dim);
			T zp[N - 1], zc[TC];
			cuda_horner::static_for<N - 1>([&]<int K>() { zp[K] = yrow[tp.l[K]]; });
			cuda_horner::static_for<TC>([&]<int I>() { zc[I] = (I < tp.valid) ? yrow[tp.c0 + I] : T(0); });
			const T v = cuda_horner::horner_chain_eval_<T, N - 1, N, false>(s_pre, zp);
			cuda_horner::static_for<TC>([&]<int I>() { s_top[I] = fma(v, zc[I], s_top[I]); });
			cuda_horner::horner_prefix_step_<T, N - 1, false>(s_pre, zp);

			if (left == 0 || begin + i + 1 != next) continue;
			next += substeps;
			cuda_horner::static_for<N - 1>([&]<int K>() { if (K >= tp.first_owned) row[tp.pre_pos[K]] = s_pre[K]; });
			store_vec_<TC>(row + tp.top_pos, s_top, tp.valid);
			row += rows.step_stride;
			--left;
		}
	}
	if (active) {
		T* const dst = ends.at(task, ends.first);
		cuda_horner::static_for<N - 1>([&]<int K>() { if (K >= tp.first_owned) dst[tp.pre_pos[K]] = s_pre[K]; });
		store_vec_<TC>(dst + tp.top_pos, s_top, tp.valid);
	}
}

// Trailing-letter tiled window backward kernel for N in {2, 3, 4} with zero-atomic per-warp shared gradient buffers.
template<typename T, int N, int TC, bool WRITES>
__global__ __launch_bounds__(128, std::is_same_v<T, float> ? 4 : 2)
void ew_window_backward_tiled_ker(
	WordGrid grid, WeightedPath<T> increments, int substeps, SigRows<const T> states, SigRows<const T> derivs,
	SigRows<const T> end_grads, WeightedPath<T> increment_grads, SigRows<T> start_grads, bool use_warp_buf
) {
	if (cuda_batch_index() >= grid.count) return;
	const uint64_t task = grid.task(), first_piece = derivs.first * substeps;
	const uint32_t dim = static_cast<uint32_t>(increments.dimension);
	const int total = static_cast<int>(derivs.steps) * substeps, chunk = grid.chunk;
	const uint32_t warp_id = threadIdx.x >> 5, num_warps = blockDim.x >> 5, lane_w = threadIdx.x & 31u;
	extern __shared__ double smem[];
	const IncrementChunks<T> y{ increments.increments(task) + first_piece * dim, reinterpret_cast<T*>(smem), static_cast<int>(dim), chunk };
	T* const chunk_grads = y.shared + chunk * dim;
	T* const out = WRITES ? (increment_grads.increments(task) + first_piece * dim) : nullptr;

	const uint64_t lane = grid.word();
	const bool active = lane < grid.words;
	const TiledPrefix<N, TC> tp(lane, active, dim);
	const bool warp_buf = WRITES && use_warp_buf && (chunk > 0) && tp.pow2_dim && tp.pow2_ct && (tp.c_tiles <= 16u);
	T* const warp_grads = warp_buf ? (chunk_grads + static_cast<size_t>(warp_id) * chunk * dim) : nullptr;

	T s_pre[N - 1], adj_pre[N - 1], adj_top[TC];
	const T* const eg = active ? end_grads.at(task, end_grads.first) : nullptr;
	cuda_horner::static_for<N - 1>([&]<int K>() {
		s_pre[K] = T(0);
		adj_pre[K] = (active && K >= tp.first_owned) ? eg[tp.pre_pos[K]] : T(0);
	});
	load_vec_<TC>(active ? (eg + tp.top_pos) : nullptr, adj_top, tp.valid);

	const int block_steps = chunk ? chunk : total;
	const uint64_t end_step = derivs.first + derivs.steps;
	const T *state = states.at(task, end_step), *deriv = derivs.at(task, end_step);

	for (int end = total; end > 0; end -= block_steps) {
		const int begin = max(end - block_steps, 0), size = end - begin;
		__syncthreads();
		if constexpr (WRITES) {
			if (chunk) {
				const uint32_t zg = (warp_buf ? num_warps * static_cast<uint32_t>(chunk) : static_cast<uint32_t>(size)) * dim;
				for (uint32_t j = threadIdx.x; j < zg; j += blockDim.x) chunk_grads[j] = T(0);
			}
		}
		y.load(begin, size);
		for (int i = size - 1; i >= 0; --i) {
			T pg_pre[N - 1], pg_top[TC];
			if constexpr (WRITES) {
				cuda_horner::static_for<N - 1>([&]<int K>() { pg_pre[K] = T(0); });
				cuda_horner::static_for<TC>([&]<int I>() { pg_top[I] = T(0); });
			}
			if (active) {
				if ((begin + i + 1) % substeps == 0) {
					state -= states.step_stride;
					deriv -= derivs.step_stride;
					cuda_horner::static_for<N - 1>([&]<int K>() {
						if (K >= tp.first_owned) adj_pre[K] += deriv[tp.pre_pos[K]];
						if constexpr (WRITES) s_pre[K] = state[tp.pre_pos[K]];
					});
					load_add_vec_<TC>(deriv + tp.top_pos, adj_top, tp.valid);
				}
				const T* const yrow = chunk ? (y.shared + i * dim) : (y.increments + static_cast<uint64_t>(begin + i) * dim);
				T zp[N - 1], zc[TC];
				cuda_horner::static_for<N - 1>([&]<int K>() { zp[K] = yrow[tp.l[K]]; });
				cuda_horner::static_for<TC>([&]<int I>() { zc[I] = (I < tp.valid) ? yrow[tp.c0 + I] : T(0); });

				if constexpr (WRITES) cuda_horner::horner_prefix_step_<T, N - 1, true>(s_pre, zp);
				else cuda_horner::static_for<N - 1>([&]<int K>() { s_pre[K] = T(0); pg_pre[K] = T(0); });
				cuda_horner::horner_prefix_pullback_<T, N - 1>(s_pre, zp, adj_pre, pg_pre);
				const T v = WRITES ? cuda_horner::horner_chain_eval_<T, N - 1, N, false>(s_pre, zp) : T(0);
				T g_v = T(0);
				cuda_horner::static_for<TC>([&]<int I>() {
					if (I < tp.valid) {
						if constexpr (WRITES) pg_top[I] = adj_top[I] * v;
						g_v = fma(adj_top[I], zc[I], g_v);
					}
				});
				horner_chain_pullback_<T, N - 1, N>(s_pre, zp, g_v, adj_pre, pg_pre);
			}
			if constexpr (WRITES) {
				T* const dst_row = warp_buf ? (warp_grads + static_cast<uint32_t>(i) * dim)
					: (chunk ? (chunk_grads + i * dim) : (out + static_cast<uint64_t>(begin + i) * dim));
				reduce_tiled_grads_<T, N, TC>(tp, active, warp_buf, lane_w, dst_row, pg_pre, pg_top);
			}
		}
		if constexpr (WRITES) {
			if (!chunk) continue;
			__syncthreads();
			const uint32_t n_vals = static_cast<uint32_t>(size) * dim;
			for (uint32_t j = threadIdx.x; j < n_vals; j += blockDim.x) {
				T sum = chunk_grads[j];
				if (warp_buf) for (uint32_t w = 1u; w < num_warps; ++w) sum += chunk_grads[static_cast<size_t>(w) * chunk * dim + j];
				myAtomicAdd(&out[static_cast<uint64_t>(begin) * dim + j], sum);
			}
		}
	}
	if (active) {
		T* const sg = start_grads.at(task, start_grads.first);
		cuda_horner::static_for<N - 1>([&]<int K>() { myAtomicAdd(sg + tp.pre_pos[K], adj_pre[K]); });
		store_vec_<TC>(sg + tp.top_pos, adj_top, tp.valid);
	}
}

// Calls launch<N>(blocks, threads, bytes of shared memory, grid) for a window, where N is the degree. A chunk
// of the path has `arrays` arrays in shared memory.
template<typename T, typename Launch>
void launch_window(const EwInputs<T>& in, const Window& window, uint64_t tasks, int arrays, const Launch& launch) {
	const EwLayout& layout = in.layout;
	cuda_sig_stream::dispatch_degree(in.degree, [&]<int N>() {
		const uint64_t words = host_power(layout.dimension, N);
		const unsigned int threads = cuda_sig_stream::sig_stream_block(words);
		const size_t row_bytes = arrays * layout.dimension * sizeof(T);
		const int chunk = cuda_sig_stream::sig_stream_chunk(static_cast<int>((window.end - window.begin) * layout.substeps), row_bytes);
		for (uint64_t offset = 0; offset < tasks;) {
			const auto batch = make_cuda_batch_grid_chunk((words + threads - 1) / threads, tasks, offset);
			launch.template operator()<N>(batch.grid, threads, chunk * row_bytes, WordGrid{ chunk, words, batch.offset, batch.size });
			offset += batch.size;
		}
	});
}

template<typename T, typename LaunchTiled>
bool launch_window_tiled(const EwInputs<T>& in, const Window& window, uint64_t tasks, bool backward_writes, const LaunchTiled& launch) {
	const EwLayout& layout = in.layout;
	if (in.degree < 2 || in.degree > 4) return false;
	const uint64_t P = host_power(layout.dimension, in.degree - 1);
	const uint64_t dim = layout.dimension;
	const bool pow2_dim = (dim & (dim - 1)) == 0;
	auto run = [&]<int N, int TC>() {
		const uint64_t c_tiles = (dim + TC - 1) / TC;
		const uint64_t lanes = P * c_tiles;
		const unsigned int threads = cuda_sig_stream::sig_stream_block(lanes);
		const unsigned int num_warps = threads >> 5;
		const bool pow2_ct = (c_tiles & (c_tiles - 1)) == 0;
		const bool use_warp_buf = backward_writes && pow2_dim && pow2_ct && c_tiles <= 16 &&
			((1 + num_warps) * dim * sizeof(T) * 4 <= 24576);
		const int arrays = backward_writes ? (use_warp_buf ? static_cast<int>(1 + num_warps) : 2) : 1;
		const size_t row_bytes = static_cast<size_t>(arrays) * dim * sizeof(T);
		const int chunk = cuda_sig_stream::sig_stream_chunk(static_cast<int>((window.end - window.begin) * layout.substeps), row_bytes);
		for (uint64_t offset = 0; offset < tasks;) {
			const auto batch = make_cuda_batch_grid_chunk((lanes + threads - 1) / threads, tasks, offset);
			launch.template operator()<N, TC>(batch.grid, threads, chunk * row_bytes, WordGrid{ chunk, lanes, batch.offset, batch.size }, use_warp_buf);
			offset += batch.size;
		}
	};
	auto pick_tc = [&]<int N>() -> bool {
		if (dim >= 4 && P * ((dim + 3) / 4) >= 32) { run.template operator()<N, 4>(); return true; }
		if (dim >= 2 && P * ((dim + 1) / 2) >= 32) { run.template operator()<N, 2>(); return true; }
		return false;
	};
	if (in.degree == 2) return pick_tc.template operator()<2>();
	if (in.degree == 3) return pick_tc.template operator()<3>();
	return pick_tc.template operator()<4>();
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
	if (in.rows.stream) weight_increments<Weighting::increments>(frames, increments, arrays.path, stream);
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
		if (!launch_window_tiled(in, window, tasks, false, [&]<int N, int TC>(dim3 blocks, unsigned int threads, size_t shared, const WordGrid& grid, bool) {
			ew_window_forward_tiled_ker<T, N, TC><<<blocks, threads, shared, stream>>>(
				grid, arrays.path, static_cast<int>(in.layout.substeps), start, rows.part(window.begin, window.end), arrays.row(ends, 0));
		})) {
			launch_window(in, window, tasks, 1, [&]<int N>(dim3 blocks, unsigned int threads, size_t shared, const WordGrid& grid) {
				ew_window_forward_ker<T, N><<<blocks, threads, shared, stream>>>(
					grid, arrays.path, static_cast<int>(in.layout.substeps), start, rows.part(window.begin, window.end), arrays.row(ends, 0));
			});
		}
	}
}

// Takes the gradients edges[0] of the states after all spans back to the states before them, which end up in edges[0]
// again. With `gradients`, also adds those of the weighted path and of the matrices from one window to the next.
template<typename T>
void pull_windows(
	const EwInputs<T>& in, WeightedArrays<T>& arrays, const std::vector<Window>& windows, const SigRows<const T>& sig, bool gradients, cudaStream_t stream
) {
	const Frames<T>& frames = arrays.frames;
	const uint64_t steps = arrays.spans.steps, tasks = arrays.spans.tasks(), width = arrays.width;
	const int degree = in.degree;
	const auto across = Transform<T>::across(frames);
	const SigRows<T> states = task_rows(arrays.states, arrays.lower_width, steps, tasks), state_grads = task_rows(arrays.state_grads, width, steps, tasks);
	WeightedPath<T> path_grads = arrays.path_grads;
	if (!gradients) path_grads.points = nullptr;

	for (auto window = windows.rbegin(); window != windows.rend(); ++window) {
		const uint64_t before = segment_before(arrays, *window);
		const SigRows<T> grads = arrays.row(arrays.edges[1], before);
		fill_zero(grads.data, tasks * width, stream);
		if (!launch_window_tiled(in, *window, tasks, gradients, [&]<int N, int TC>(dim3 blocks, unsigned int threads, size_t shared, const WordGrid& grid, bool use_warp_buf) {
			if (gradients) {
				ew_window_backward_tiled_ker<T, N, TC, true><<<blocks, threads, shared, stream>>>(
					grid, arrays.path, static_cast<int>(in.layout.substeps), states.part(window->begin, window->end), state_grads.part(window->begin, window->end),
					arrays.row(arrays.edges[0], 0), path_grads, grads, use_warp_buf);
			}
			else {
				ew_window_backward_tiled_ker<T, N, TC, false><<<blocks, threads, shared, stream>>>(
					grid, arrays.path, static_cast<int>(in.layout.substeps), states.part(window->begin, window->end), state_grads.part(window->begin, window->end),
					arrays.row(arrays.edges[0], 0), path_grads, grads, false);
			}
		})) {
			launch_window(in, *window, tasks, 2, [&]<int N>(dim3 blocks, unsigned int threads, size_t shared, const WordGrid& grid) {
				ew_window_backward_ker<T, N><<<blocks, threads, shared, stream>>>(
					grid, arrays.path, static_cast<int>(in.layout.substeps), states.part(window->begin, window->end), state_grads.part(window->begin, window->end),
					arrays.row(arrays.edges[0], 0), path_grads, grads);
			});
		}
		std::swap(arrays.edges[0], arrays.edges[1]);
		if (window->begin == 0 && arrays.spans.bits == 0) break;

		if (gradients) {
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
	const SigRows<T> sg_rows = task_rows(arrays.state_grads, arrays.width, steps, tasks);
	if (in.degree != 2 || !contract_and_transform_deg2(unweight, derivs, sig, sg_rows, frames.contraction(0), stream)) {
		for (int axis = 0; axis < in.degree; ++axis)
			contract_axis(unweight, derivs, sig, frames.contraction(0), in.degree, axis, stream);
		transform_rows<true>(unweight, derivs, sg_rows, in.degree, stream);
	}

	fill_zero(arrays.edges[0], values, stream);
	if (arrays.spans.bits != 0) {
		const SpanScan<T>& scan = *arrays.scan;
		pull_windows(in, arrays, windows, sig, false, stream);
		copy_values(arrays.edges[0], scan.span_grads(), values, stream);
		run_windows<T>(in, arrays, windows, nullptr, SigRows<T>{}, scan.span_signatures(), stream);
		scan.join();
		scan.ends(arrays.edges[0]);
		launch_threads(values, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_starts_ker<T><<<grid, threads, 0, stream>>>(sig, arrays.row(scan.edges, 0), arrays.width, first, values);
		});
	}
	fill_zero(arrays.path_grads.points, tasks * arrays.path_grads.stride(), stream);
	pull_windows(in, arrays, windows, sig, true, stream);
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
	if (increments == nullptr) {
		fused_weight_bwd(in, frames, tables, arrays.path_grads, path_out, table_grads, offset, stream);
		launch_tables<T, ew_flow::BACKWARD_SCRATCH>(in.layout, frames.rows(), arrays.scratch,
			FramesBackward<T>{ in, frames, decay_out, clock_out, offset }, stream);
		return;
	}
	const uint64_t parts = split_parts(elements, std::min(frames.tasks, arrays.spans.paths));
	launch_threads(elements * parts, [&](uint64_t first, unsigned int grid, unsigned int threads) {
		ew_weight_grad_ker<T><<<grid, threads, 0, stream>>>(frames, increments, arrays.path_grads, parts, first);
	});
	launch_tables<T, ew_flow::BACKWARD_SCRATCH>(in.layout, frames.rows(), arrays.scratch,
		FramesBackward<T>{ in, frames, decay_out, clock_out, offset }, stream);
	weight_increments<Weighting::gradient>(frames, increment_grads, arrays.path_grads, stream);
}

#define INSTANTIATE_EW_WEIGHTED(T) \
	template size_t weighted_scratch(const EwInputs<T>&, uint64_t, bool); \
	template void compute_weighted_states(const EwInputs<T>&, const T*, T*, T*, uint64_t, uint64_t, T*, cudaStream_t); \
	template void pull_weighted_states(const EwInputs<T>&, const T*, T*, const T*, const T*, T*, T*, T*, T*, T*, uint64_t, uint64_t, T*, cudaStream_t);
INSTANTIATE_EW_WEIGHTED(float)
INSTANTIATE_EW_WEIGHTED(double)
#undef INSTANTIATE_EW_WEIGHTED

}  // namespace cuda_ew
