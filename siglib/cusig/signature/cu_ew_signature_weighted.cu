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
#include "signature/cu_ew_signature_transform.cuh"
#include "common/cu_macros.h"
#include "signature_method.h"

#include <numeric>
#include <vector>

// The EWS as a signature of a weighted path, for the last signature alone and for decay blocks whose state
// does not fit in a thread.
//
// The segments are split into windows. Let E_t = exp(-tau_t A) with the time tau_t from the end of segment
// t to that of its window. In a window, R_t = E_t S_t is a plain signature: it follows R <- R * exp(y) with
// the weighted increments y = E_t W_m dX. So a window takes the steps of the signature kernels, one
// thread per word, and S_t = E_t^-1 R_t afterwards. The next window starts from its own E applied to S_e.
//
// The windows are short enough for E^-1 not to amplify rounding errors. The last signature alone needs
// no E^-1, and is the signature of one weighted path.
namespace cuda_ew {

namespace {

// Bounds on degree * (difference of the rates of decay within a block) * time and on
// degree * (rate of decay) * time over a window.
constexpr double MAX_SPREAD = 10., MAX_DECAY = 20.;

struct Window {
	uint64_t begin, end;  // segments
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

template<typename T>
__global__ void ew_costs_ker(EwInputs<T> in, const T* rates, T* costs, uint64_t offset, uint64_t groups, uint64_t first) {
	const uint64_t step = thread_index(first);
	const EwLayout& layout = in.layout;
	if (step >= layout.steps) return;
	T cost = T(0);
	for (uint64_t group = 0; group < groups; ++group) {
		const T h = fabs(clock_step(in, offset, layout.table(group, step)));
		const T* const row = rates + (layout.decay_stride ? group * layout.blocks() : 0);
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
size_t window_values(const EwLayout& layout, uint64_t groups) {
	return (layout.decay_stride ? groups : 1) * layout.blocks() + layout.steps;
}

// Chooses windows that suit the paths of all groups. Path `offset` is in group 0.
template<typename T>
std::vector<Window> make_windows(const EwInputs<T>& in, const Frames<T>& frames, T* values, T* scratch, uint64_t offset, cudaStream_t stream) {
	const EwLayout& layout = in.layout;
	std::vector<uint32_t> ends(layout.steps);
	cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
	CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
	if (capture != cudaStreamCaptureStatusNone) {
		// The windows of a captured graph cannot depend on the decay
		ew_windows_ker<T><<<1, 1, 0, stream>>>(nullptr, frames.ends, layout.steps);
		std::iota(ends.begin(), ends.end(), 0u);
	}
	else {
		const uint64_t decays = layout.decay_stride ? frames.groups : 1;
		T* const costs = values + decays * layout.blocks();
		launch_tables<T, ew_flow::FORWARD_SCRATCH>(layout, decays, scratch, DecayRates<T>{ in, values, offset }, stream);
		launch_threads(layout.steps, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_costs_ker<T><<<grid, threads, 0, stream>>>(in, values, costs, offset, frames.groups, first);
		});
		ew_windows_ker<T><<<1, 1, 0, stream>>>(costs, frames.ends, layout.steps);
		CUDA_CHECK(cudaMemcpyAsync(ends.data(), frames.ends, layout.steps * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
		CUDA_CHECK(cudaStreamSynchronize(stream));
	}
	std::vector<Window> windows;
	for (uint64_t begin = 0; begin < layout.steps; begin = windows.back().end) windows.push_back({ begin, ends[begin] + uint64_t(1) });
	return windows;
}

// ---------------------------------------------------------------------------
// Matrices
// ---------------------------------------------------------------------------

// Block `block` of row `row` of the frames, [groups, steps].
template<typename T>
struct FrameRow {
	uint64_t step, index;
	uint64_t decay, begin, end;  // positions in the decays, and of the times between which tau_t is in the clocks
	T tau;

	__device__ __forceinline__ FrameRow(const EwInputs<T>& in, const Frames<T>& frames, uint64_t offset, uint64_t row, uint64_t block) {
		const EwLayout& layout = in.layout;
		const uint64_t group = row / layout.steps, path = offset + group;
		step = row % layout.steps;
		index = frames.index(group, step, block);
		decay = path * layout.decay_stride + block * layout.matrix();
		begin = path * layout.clock_stride + step + 1;
		end = path * layout.clock_stride + frames.target(step) + 1;
		tau = in.clock == nullptr ? in.input.time_scale * T(end - begin) : in.clock[end] - in.clock[begin];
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
		if (at.step + 1 == in.layout.steps) return;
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

// The increments of the weighted paths, [count, 1 + pieces, dimension]. Row 0 is only used by their points,
// which start at zero.
template<typename T>
struct WeightedPath {
	T* points;
	uint64_t dimension, pieces;

	__host__ __device__ uint64_t stride() const { return (1 + pieces) * dimension; }
	__host__ __device__ T* increments(uint64_t path) const { return points + path * stride() + dimension; }
};

// Between the increments z = W_m dX, [count, steps, substeps, dimension], and y = E z: writes y, or with
// Transpose the gradient of z from that of y.
template<typename T, bool Transpose>
__global__ void ew_weight_ker(Frames<T> frames, T* __restrict__ z, WeightedPath<T> path, uint64_t first, uint64_t count) {
	const uint64_t index = thread_index(first);
	if (index >= count) return;
	const EwLayout& layout = frames.layout;
	const uint64_t b = layout.block, channel = index % layout.dimension, i = channel % b;
	const uint64_t segment = index / (layout.dimension * layout.substeps), step = segment % layout.steps, batch = segment / layout.steps;
	T* const y = path.increments(batch) + index % (path.pieces * path.dimension);
	T& out = Transpose ? z[index] : *y;
	const T* const in = (Transpose ? y : z + index) - i;  // the values of the block
	if (frames.last(step)) { out = in[i]; return; }
	const T* const matrix = frames.to_end(frames.index(frames.group(batch), step, channel / b));
	T sum = T(0);
	for (uint64_t c = 0; c < b; ++c) sum = fma(matrix[Transpose ? c * b + i : i * b + c], in[c], sum);
	out = sum;
}

template<bool Transpose, typename T>
void weight_increments(const Frames<T>& frames, T* z, const WeightedPath<T>& path, uint64_t count, cudaStream_t stream) {
	const uint64_t values = count * path.pieces * path.dimension;
	launch_threads(values, [&](uint64_t first, unsigned int grid, unsigned int threads) {
		ew_weight_ker<T, Transpose><<<grid, threads, 0, stream>>>(frames, z, path, first, values);
	});
}

// Writes the gradients of the matrices E_t in y = E_t z.
template<typename T>
__global__ void ew_weight_grad_ker(Frames<T> frames, const T* __restrict__ z, WeightedPath<T> path_grads, uint64_t first, uint64_t count) {
	const uint64_t index = thread_index(first);
	if (index >= count) return;
	const EwLayout& layout = frames.layout;
	const uint64_t b = layout.block, element = index % layout.matrix(), i = element / b, c = element % b, matrix = index / layout.matrix();
	const uint64_t block = matrix % layout.blocks(), row = matrix / layout.blocks(), step = row % layout.steps, group = row / layout.steps;
	const uint64_t begin = step * layout.substeps, end = begin + layout.substeps;
	T sum = T(0);
	if (!frames.last(step)) for (uint64_t path = group; path < group + frames.paths; ++path) {
		const T* const from_y = path_grads.increments(path) + block * b + i;
		const T* const from_z = z + path * path_grads.pieces * layout.dimension + block * b + c;
		for (uint64_t m = begin; m < end; ++m) sum = fma(from_y[m * layout.dimension], from_z[m * layout.dimension], sum);
	}
	frames.gradient(matrix)[element] = sum;
}

// Turns the increments into the points of the path, or with Transpose the gradient of the points into that
// of the increments. A warp sums up a channel.
template<typename T, bool Transpose>
__global__ void ew_accumulate_ker(WeightedPath<T> path, uint64_t first, uint64_t count) {
	const uint64_t index = first / 32 + static_cast<uint64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
	if (index >= count) return;
	const int lane = threadIdx.x & 31;
	T* const values = path.increments(index / path.dimension) + index % path.dimension;
	if (!Transpose && lane == 0) *(values - path.dimension) = T(0);
	T total = T(0);
	for (uint64_t begin = 0; begin < path.pieces; begin += 32) {
		const uint64_t i = begin + lane;
		T* const at = i < path.pieces ? values + (Transpose ? path.pieces - 1 - i : i) * path.dimension : nullptr;
		T value = at ? *at : T(0);
		for (int shift = 1; shift < 32; shift <<= 1) {
			const T other = __shfl_up_sync(0xffffffff, value, shift);
			if (lane >= shift) value += other;
		}
		value += total;
		if (at) *at = value;
		total = __shfl_sync(0xffffffff, value, 31);
	}
}

template<bool Transpose, typename T>
void accumulate(const WeightedPath<T>& path, uint64_t count, cudaStream_t stream) {
	const uint64_t channels = count * path.dimension;
	launch_threads(channels * 32, [&](uint64_t first, unsigned int grid, unsigned int threads) {
		ew_accumulate_ker<T, Transpose><<<grid, threads, 0, stream>>>(path, first, channels);
	});
}

void check_call(int code) {
	if (code != 0) throw coded_runtime_error(code, cusig_last_error_message());
}

// The method for `sig`. Its automatic choice is made for shorter paths than the weighted ones, which have
// several pieces per segment. For long paths, prefix-suffix is up to 17 times as fast in the forward pass of
// degree 2, and more in the backward pass of degree 3, unless the batch keeps the device busy.
template<typename T>
int path_method(const WeightedPath<T>& path, int degree, uint64_t count, bool backward) {
	const bool prefix_suffix = degree == (backward ? 3 : 2) && path.pieces >= 512
		&& count * path.dimension <= std::min<uint64_t>(path.pieces, 1024);
	return prefix_suffix ? signature_method::prefix_suffix : signature_method::automatic;
}

template<typename T>
void path_signature(const EwInputs<T>& in, const WeightedPath<T>& path, T* out, uint64_t count) {
	const auto call = [] { if constexpr (std::is_same_v<T, float>) return signature_cuda_f; else return signature_cuda_d; }();
	check_call(call(path.points, out, count, path.dimension, path.pieces + 1, in.degree, false, false, T(1),
		in.rows.skip == 0, nullptr, 0, 0, 0, path_method(path, in.degree, count, false), 0, false));
}

template<typename T>
void path_signature_backprop(const EwInputs<T>& in, const WeightedPath<T>& path, const WeightedPath<T>& grads, const T* derivs, const T* sig, uint64_t count) {
	const auto call = [] { if constexpr (std::is_same_v<T, float>) return sig_backprop_cuda_f; else return sig_backprop_cuda_d; }();
	check_call(call(path.points, grads.points, derivs, sig, count, path.dimension, path.pieces + 1, in.degree, false, false, T(1),
		in.rows.skip == 0, nullptr, 0, 0, 0, path_method(path, in.degree, count, true), 0, false));
}

// ---------------------------------------------------------------------------
// Signatures of the windows
// ---------------------------------------------------------------------------

// A thread takes a word of a path.
struct WordGrid {
	int chunk;       // pieces of the path to keep in shared memory, or 0 to read them in place
	uint64_t words;
	uint64_t first, count;  // paths

	__device__ __forceinline__ uint64_t path() const { return first + cuda_batch_index(); }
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

// Writes the rows R_t of a window from the state before it, which is null for the first one.
template<typename T, int N>
__global__ __launch_bounds__(128)
void ew_window_forward_ker(WordGrid grid, WeightedPath<T> increments, int substeps, SigRows<const T> start, SigRows<T> rows) {
	if (cuda_batch_index() >= grid.count) return;
	const uint64_t path = grid.path();
	const int dimension = static_cast<int>(increments.dimension), total = static_cast<int>(rows.steps) * substeps;
	extern __shared__ double smem[];
	const IncrementChunks<T> y{ increments.increments(path) + rows.first * substeps * dimension, reinterpret_cast<T*>(smem), dimension, grid.chunk };

	const bool active = grid.word() < grid.words;
	cuda_sig_stream::WordPrefixes<N> w;
	T s[N];
	cuda_horner::static_for<N>([&]<int K>() { s[K] = T(0); });
	if (active) {
		w.init(grid.word(), dimension, 0);
		if (start.data != nullptr) cuda_horner::static_for<N>([&]<int K>() { s[K] = start.at(path, start.first)[w.index[K]]; });
	}
	T* row = rows.at(path, rows.first);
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
			if (begin + i + 1 != next) continue;
			next += substeps;
			cuda_horner::static_for<N>([&]<int K>() {
				if (K >= w.first_owned) row[w.index[K]] = s[K];
			});
			row += rows.step_stride;
		}
	}
}

// Adds the gradients of the increments and of the state before the window, if that is not null. `states` holds
// the rows R_t without their last level.
template<typename T, int N>
__global__ __launch_bounds__(128)
void ew_window_backward_ker(
	WordGrid grid, WeightedPath<T> increments, int substeps, SigRows<const T> states, SigRows<const T> derivs,
	WeightedPath<T> increment_grads, SigRows<T> start_grads
) {
	if (cuda_batch_index() >= grid.count) return;
	const uint64_t path = grid.path(), first_piece = derivs.first * substeps;
	const int dimension = static_cast<int>(increments.dimension), total = static_cast<int>(derivs.steps) * substeps, chunk = grid.chunk;
	extern __shared__ double smem[];
	const IncrementChunks<T> y{ increments.increments(path) + first_piece * dimension, reinterpret_cast<T*>(smem), dimension, chunk };
	T* const chunk_grads = y.shared + chunk * dimension;
	T* const out = increment_grads.increments(path) + first_piece * dimension;

	const bool active = grid.word() < grid.words;
	cuda_sig_stream::WordPrefixes<N> w;
	if (active) w.init(grid.word(), dimension, 0);
	WarpSum sums[N];  // over the words with the same letter
	cuda_horner::static_for<N>([&]<int K>() { sums[K].init(active ? w.letters[K] : dimension + threadIdx.x); });
	T s[N], adj[N];
	cuda_horner::static_for<N>([&]<int K>() { s[K] = adj[K] = T(0); });
	const int block_steps = chunk ? chunk : total;
	uint64_t step = derivs.first + derivs.steps;  // the segment after the current one
	for (int end = total; end > 0; end -= block_steps) {
		const int begin = max(end - block_steps, 0), size = end - begin;
		__syncthreads();
		if (chunk) for (int j = threadIdx.x; j < size * dimension; j += blockDim.x) chunk_grads[j] = T(0);
		y.load(begin, size);
		for (int i = size - 1; i >= 0; --i) {
			T pg[N];
			if (active) {
				if ((begin + i + 1) % substeps == 0) {
					--step;
					const T* const state = states.at(path, step);
					const T* const deriv = derivs.at(path, step);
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
			T* const to = chunk ? chunk_grads + i * dimension : out + static_cast<uint64_t>(begin + i) * dimension;
			cuda_horner::static_for<N>([&]<int K>() {
				for (int r = 0; r < sums[K].rounds; ++r) sums[K].step(pg[K], r);
				if (active && sums[K].last) myAtomicAdd(to + w.letters[K], pg[K]);
			});
		}
		if (!chunk) continue;
		__syncthreads();
		for (int j = threadIdx.x; j < size * dimension; j += blockDim.x) myAtomicAdd(&out[static_cast<uint64_t>(begin) * dimension + j], chunk_grads[j]);
	}
	if (start_grads.data != nullptr && active) cuda_horner::static_for<N>([&]<int K>() {
		myAtomicAdd(start_grads.at(path, start_grads.first) + w.index[K], adj[K]);
	});
}

// Calls launch<N>(blocks, threads, bytes of shared memory, grid) for a window, where N is the degree. A chunk
// of the path has `arrays` arrays in shared memory.
template<typename T, typename Launch>
void launch_window(const EwInputs<T>& in, const Window& window, uint64_t count, int arrays, const Launch& launch) {
	const EwLayout& layout = in.layout;
	cuda_sig_stream::dispatch_degree(in.degree, [&]<int N>() {
		const uint64_t words = host_power(layout.dimension, N);
		const unsigned int threads = cuda_sig_stream::sig_stream_block(words);
		const size_t row_bytes = arrays * layout.dimension * sizeof(T);
		const int chunk = cuda_sig_stream::sig_stream_chunk(static_cast<int>((window.end - window.begin) * layout.substeps), row_bytes);
		for (uint64_t offset = 0; offset < count;) {
			const auto batch = make_cuda_batch_grid_chunk((words + threads - 1) / threads, count, offset);
			launch.template operator()<N>(batch.grid, threads, chunk * row_bytes, WordGrid{ chunk, words, batch.offset, batch.size });
			offset += batch.size;
		}
	});
}

template<typename T>
__global__ void ew_scalar_term_ker(T* out, uint64_t stride, uint64_t first, uint64_t count) {
	const uint64_t index = thread_index(first);
	if (index < count) out[index * stride] = T(1);
}

// ---------------------------------------------------------------------------
// The two passes
// ---------------------------------------------------------------------------

template<typename T>
struct WeightedArrays {
	Frames<T> frames;
	T *window_values, *scratch;
	WeightedPath<T> path;
	T* start;  // of a window, [count, width] for the `width` values of a signature

	// For the gradients:
	WeightedPath<T> path_grads;
	T* states;       // R_t without its last level, [count, steps, lower_width]
	T* state_grads;  // [count, steps, width]
	T* partial;      // the start of a window with 1 to degree - 1 letters transformed, [degree - 1, count, width]
	uint64_t width, lower_width;

	WeightedArrays(const EwInputs<T>& in, uint64_t count, bool backward, Arena<T>& arena) {
		const EwLayout& layout = in.layout;
		const bool stream = in.rows.stream;
		const uint64_t pieces = layout.steps * layout.substeps;
		width = in.rows.size - 1;
		lower_width = host_sig_length(layout.dimension, in.degree - 1) - 1;
		auto take = [&](bool needed, uint64_t rows, uint64_t columns) {
			return arena.take(needed ? checked_cuda_size_mul(rows, columns, "CUDA ew_sig") : 0);
		};

		frames = { layout, layout.batch_tables ? count : 1, layout.batch_tables ? 1 : count, stream, nullptr, nullptr, nullptr };
		frames.matrices = take(true, frames.count(), (2 + stream) * layout.matrix());
		frames.grads = take(backward, frames.count(), 2 * layout.matrix());
		frames.ends = reinterpret_cast<uint32_t*>(take(stream, layout.steps, 1));
		window_values = take(stream, cuda_ew::window_values<T>(layout, frames.groups), 1);
		scratch = arena.take(table_scratch<T>(layout, frames.groups * layout.steps, backward));
		path = { take(true, count, (1 + pieces) * layout.dimension), layout.dimension, pieces };
		path_grads = { take(backward, count, path.stride()), layout.dimension, pieces };
		start = take(stream, count, width);
		states = take(stream && backward, count * layout.steps, lower_width);
		state_grads = take(stream && backward, count * layout.steps, width);
		partial = take(stream && backward, (in.degree - 1) * count, width);
	}
};

// Computes the matrices of all segments and the weighted path. Returns the windows, if there are any.
template<typename T>
std::vector<Window> weight_path(const EwInputs<T>& in, const WeightedArrays<T>& arrays, T* increments, uint64_t offset, uint64_t count, cudaStream_t stream) {
	const Frames<T>& frames = arrays.frames;
	std::vector<Window> windows;
	if (in.rows.stream) windows = make_windows(in, frames, arrays.window_values, arrays.scratch, offset, stream);
	launch_tables<T, ew_flow::FORWARD_SCRATCH>(in.layout, frames.groups * in.layout.steps, arrays.scratch, FramesForward<T>{ in, frames, offset }, stream);
	weight_increments<false>(frames, increments, arrays.path, count, stream);
	return windows;
}

// Replaces the gradients of the weighted path by those of its increments and adds those of the matrices of
// the segments to `frames`, given the gradients of the signatures of all segments.
template<typename T>
void pull_windows(
	const EwInputs<T>& in, const WeightedArrays<T>& arrays, const std::vector<Window>& windows, const SigRows<const T>& sig,
	const SigRows<const T>& derivs, uint64_t count, cudaStream_t stream
) {
	const Frames<T>& frames = arrays.frames;
	const uint64_t steps = in.layout.steps, width = arrays.width;
	const int degree = in.degree, substeps = static_cast<int>(in.layout.substeps);
	const Transform<T> weight{ frames, false, false }, unweight{ frames, true, false }, carry{ frames, false, true };
	const SigRows<T> states{ arrays.states, steps * arrays.lower_width, arrays.lower_width, 0, steps };
	const SigRows<T> state_grads{ arrays.state_grads, steps * width, width, 0, steps };

	transform_rows<false>(weight, sig, states, degree - 1, count, stream);
	for (int axis = 0; axis < degree; ++axis) contract_axis(unweight, derivs, sig, degree, axis, stream);
	transform_rows<true>(unweight, derivs, state_grads, degree, count, stream);

	for (auto window = windows.rbegin(); window != windows.rend(); ++window) {
		const uint64_t before = window->begin - 1;  // the segment that the window starts from
		const SigRows<T> start_grads{ window->begin ? arrays.start : nullptr, width, 0, before, 1 };
		if (window->begin != 0) fill_zero(arrays.start, count * width, stream);
		launch_window(in, *window, count, 2, [&]<int N>(dim3 blocks, unsigned int threads, size_t shared, const WordGrid& grid) {
			ew_window_backward_ker<T, N><<<blocks, threads, shared, stream>>>(
				grid, arrays.path, substeps, states.part(window->begin, window->end), state_grads.part(window->begin, window->end),
				arrays.path_grads, start_grads);
		});
		if (window->begin == 0) break;

		// The start came from the last row of the window before, one letter at a time
		auto partial = [&](int axis) { return SigRows<T>{ arrays.partial + (axis - 1) * count * width, width, 0, before, 1 }; };
		auto input = [&](int axis) -> SigRows<const T> { if (axis == 0) return sig.part(before, window->begin); return partial(axis); };
		for (int axis = 1; axis < degree; ++axis) transform_axis<false>(carry, input(axis - 1), partial(axis), degree, axis - 1, count, stream);
		for (int axis = degree; axis-- > 0;) {
			contract_axis(carry, start_grads, input(axis), degree, axis, stream);
			const bool done = axis == 0;
			transform_axis<true>(carry, start_grads, done ? state_grads.part(before, window->begin) : start_grads, degree, axis, count, stream, done);
		}
	}
}

}  // namespace

template<typename T>
size_t weighted_scratch(const EwInputs<T>& in, uint64_t count, bool backward) {
	Arena<T> arena;
	WeightedArrays<T>(in, count, backward, arena);
	return arena.used;
}

template<typename T>
void compute_weighted_states(const EwInputs<T>& in, T* increments, T* out, uint64_t offset, uint64_t count, T* scratch, cudaStream_t stream) {
	Arena<T> arena{ scratch };
	const WeightedArrays<T> arrays(in, count, false, arena);
	const std::vector<Window> windows = weight_path(in, arrays, increments, offset, count, stream);
	if (!in.rows.stream) {
		accumulate<false>(arrays.path, count, stream);
		path_signature(in, arrays.path, out, count);
		return;
	}
	const Transform<T> unweight{ arrays.frames, true, false }, carry{ arrays.frames, false, true };
	const SigRows<T> rows = output_rows(out, in.rows);
	for (const Window& window : windows) {
		const SigRows<T> start{ window.begin ? arrays.start : nullptr, arrays.width, 0, window.begin - 1, 1 };
		if (window.begin != 0) transform_rows<false>(carry, rows.part(window.begin - 1, window.begin), start, in.degree, count, stream);
		launch_window(in, window, count, 1, [&]<int N>(dim3 blocks, unsigned int threads, size_t shared, const WordGrid& grid) {
			ew_window_forward_ker<T, N><<<blocks, threads, shared, stream>>>(
				grid, arrays.path, static_cast<int>(in.layout.substeps), start, rows.part(window.begin, window.end));
		});
	}
	if (windows.size() != in.layout.steps) transform_rows<false>(unweight, rows, rows, in.degree, count, stream);
	if (in.rows.skip != 0) return;
	const uint64_t ones = count * in.rows.count();
	launch_threads(ones, [&](uint64_t first, unsigned int grid, unsigned int threads) {
		ew_scalar_term_ker<T><<<grid, threads, 0, stream>>>(out, in.rows.width(), first, ones);
	});
}

template<typename T>
void pull_weighted_states(
	const EwInputs<T>& in, T* increments, const T* derivs, const T* sig, T* increment_grads, T* decay_out, T* clock_out,
	uint64_t offset, uint64_t count, T* scratch, cudaStream_t stream
) {
	Arena<T> arena{ scratch };
	const WeightedArrays<T> arrays(in, count, true, arena);
	const Frames<T>& frames = arrays.frames;
	const uint64_t elements = frames.count() * in.layout.matrix();
	const std::vector<Window> windows = weight_path(in, arrays, increments, offset, count, stream);
	fill_zero(frames.grads, 2 * elements, stream);
	if (in.rows.stream) {
		fill_zero(arrays.path_grads.points, count * arrays.path_grads.stride(), stream);
		pull_windows(in, arrays, windows, output_rows(sig, in.rows), output_rows(derivs, in.rows), count, stream);
	}
	else {
		accumulate<false>(arrays.path, count, stream);
		path_signature_backprop(in, arrays.path, arrays.path_grads, derivs, sig, count);
		accumulate<true>(arrays.path_grads, count, stream);
	}
	launch_threads(elements, [&](uint64_t first, unsigned int grid, unsigned int threads) {
		ew_weight_grad_ker<T><<<grid, threads, 0, stream>>>(frames, increments, arrays.path_grads, first, elements);
	});
	launch_tables<T, ew_flow::BACKWARD_SCRATCH>(in.layout, frames.groups * in.layout.steps, arrays.scratch,
		FramesBackward<T>{ in, frames, decay_out, clock_out, offset }, stream);
	weight_increments<true>(frames, increment_grads, arrays.path_grads, count, stream);
}

#define INSTANTIATE_EW_WEIGHTED(T) \
	template size_t weighted_scratch(const EwInputs<T>&, uint64_t, bool); \
	template void compute_weighted_states(const EwInputs<T>&, T*, T*, uint64_t, uint64_t, T*, cudaStream_t); \
	template void pull_weighted_states(const EwInputs<T>&, T*, const T*, const T*, T*, T*, T*, uint64_t, uint64_t, T*, cudaStream_t);
INSTANTIATE_EW_WEIGHTED(float)
INSTANTIATE_EW_WEIGHTED(double)
#undef INSTANTIATE_EW_WEIGHTED

}  // namespace cuda_ew
