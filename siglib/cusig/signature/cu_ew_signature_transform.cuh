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

#include "signature/cu_ew_signature_common.cuh"

// Applies matrices to every index of signatures, one letter at a time, and contracts signatures with their
// gradients to get the gradients of the matrices.
namespace cuda_ew {

// Matrices of every segment t of a span, for every group. A group has the tasks that share them: all of them, those
// of all paths if the clock is not uniform, or a single one if each path has its own decay or clock.
template<typename T>
struct Frames {
	EwLayout layout;
	Spans spans;
	uint64_t groups, tasks;  // tasks per group
	bool inverses;
	T* matrices;     // E_t^-1 with `inverses`, E_t and phi(-tau_t A) from ew_flow.h, [groups, steps, blocks, 2 or 3, block, block]
	T* grads;        // the gradient of E_t, and space for that of S_t contracted with S_t, [groups, steps, blocks, 2, block, block]
	uint32_t* ends;  // the last segment of the window of a segment, or null for one window

	__host__ __device__ uint64_t rows() const { return groups * spans.steps; }
	__host__ __device__ uint64_t count() const { return rows() * layout.blocks(); }

	__device__ __forceinline__ uint64_t index(uint64_t group, uint64_t step, uint64_t block) const {
		return (group * spans.steps + step) * layout.blocks() + block;
	}
	__host__ __device__ uint64_t spacing() const { return (2 + inverses) * layout.matrix(); }
	__host__ __device__ T* inverse(uint64_t index) const { return matrices + index * spacing(); }
	__host__ __device__ T* to_end(uint64_t index) const { return inverse(index) + inverses * layout.matrix(); }
	__host__ __device__ T* gradient(uint64_t index) const { return grads + 2 * index * layout.matrix(); }
	__host__ __device__ T* contraction(uint64_t index) const { return gradient(index) + layout.matrix(); }

	__device__ __forceinline__ uint64_t end(uint64_t step) const { return ends == nullptr ? spans.steps - 1 : ends[step]; }
	__device__ __forceinline__ bool last(uint64_t step) const { return end(step) == step; }
};

// Signatures of the segments first to first + steps of every task. `data` points to the first level.
template<typename T>
struct SigRows {
	T* data;
	uint64_t path_stride, step_stride, first, steps;
	Spans spans;      // the tasks, or a single span if the rows are stored by task
	uint64_t length;  // segments per path

	__device__ __forceinline__ T* at(uint64_t task, uint64_t step) const {
		return data + spans.path(task) * path_stride + (spans.begin(task) + step - first) * step_stride;
	}
	// The last spans can have rows past the end of the path, which count as zeros.
	__device__ __forceinline__ bool exists(uint64_t task, uint64_t step) const { return spans.begin(task) + step < length; }
	// How many of the rows exist
	__device__ __forceinline__ uint64_t existing(uint64_t task) const {
		const uint64_t begin = spans.begin(task) + first;
		return begin < length ? min(steps, length - begin) : 0;
	}
	SigRows part(uint64_t begin, uint64_t end) const {
		return { data + (begin - first) * step_stride, path_stride, step_stride, begin, end - begin, spans, length };
	}

	template<typename C> requires (std::is_same_v<C, const T> && !std::is_const_v<T>)
	operator SigRows<C>() const { return { data, path_stride, step_stride, first, steps, spans, length }; }
};

// The rows of the output for the segments of a span.
template<typename T>
SigRows<T> output_rows(T* data, const SignatureRows& rows, const Spans& spans) {
	return { data + (1 - rows.skip), rows.stride(), rows.width(), 0, spans.steps, spans, rows.steps };
}

// [tasks, steps, width]
template<typename T>
SigRows<T> task_rows(T* data, uint64_t width, uint64_t steps, uint64_t tasks) {
	return { data, steps * width, width, 0, steps, { 0, steps, tasks }, steps };
}

// One row per task, which belongs to segment `step`.
template<typename T>
SigRows<T> one_row(T* data, uint64_t width, uint64_t tasks, uint64_t step = 0) { return { data, width, 0, step, 1, { 0, 0, tasks }, step + 1 }; }

template<typename T>
__global__ void ew_add_ker(const T* __restrict__ from, T* __restrict__ to, uint64_t first, uint64_t count) {
	const uint64_t index = thread_index(first);
	if (index < count) to[index] += from[index];
}

template<typename T>
void add_values(const T* from, T* to, uint64_t count, cudaStream_t stream) {
	launch_threads(count, [&](uint64_t first, unsigned int grid, unsigned int threads) {
		ew_add_ker<T><<<grid, threads, 0, stream>>>(from, to, first, count);
	});
}

// A fiber holds the values of a signature that differ in one letter within a block of the decay. The
// letter is followed by `axis` others and the fibers of a block are numbered over all levels above `axis`.
struct FiberIndex {
	uint64_t dimension, trail;  // trail = dimension^axis
	int axis;

	FiberIndex(uint64_t dimension, int axis) : dimension(dimension), trail(host_power(dimension, axis)), axis(axis) {}

	uint64_t count(int degree) const {
		uint64_t result = 0;
		for (int k = axis; k < degree; ++k) result += host_power(dimension, k);
		return result;
	}

	// The position of the first value of fiber i of block 0
	__device__ __forceinline__ uint64_t position(uint64_t i) const {
		uint64_t size = 1, offset = 0;  // letters before the level
		for (int k = 0; k < axis; ++k) { size *= dimension; offset += size; }
		for (; i >= size; size *= dimension) { i -= size; offset += size * dimension; }
		const uint64_t lead = i / trail;
		return offset + lead * trail * dimension + (i - lead * trail);
	}
};

constexpr int MAX_THREAD_FIBER = 8;
constexpr uint32_t TILE_FIBERS = 32;

// Fibers that fit in shared memory. TableSpace has checked that one does.
template<typename T>
uint32_t tile_fibers(uint64_t block) {
	return static_cast<uint32_t>(std::min<uint64_t>(CUDA_BASE_DYNAMIC_SMEM / sizeof(T) / block, TILE_FIBERS));
}

// The matrices for a list of rows, [groups, steps, blocks]
template<typename T>
struct Transform {
	EwLayout layout;
	const T* matrices;
	uint64_t spacing;     // values from one matrix to the next
	uint64_t steps;
	uint64_t tasks;       // per group
	const uint32_t* ends; // with these, the matrices only apply to the segments that are the last of a window, or that are not
	bool last;

	// E_t^-1 or E_t for all segments but the last of each window
	static Transform within(const Frames<T>& frames, bool inverse) {
		return { frames.layout, inverse ? frames.inverse(0) : frames.to_end(0), frames.spacing(), frames.spans.steps, frames.tasks, frames.ends, false };
	}
	// The decay from the last segment of a window to the end of the next one
	static Transform across(const Frames<T>& frames) {
		return { frames.layout, frames.to_end(0), frames.spacing(), frames.spans.steps, frames.tasks, frames.ends, true };
	}

	__device__ __forceinline__ bool applies(uint64_t step) const { return ends == nullptr || (ends[step] == step) == last; }
	__device__ __forceinline__ uint64_t index(uint64_t group, uint64_t step, uint64_t block) const { return (group * steps + step) * layout.blocks() + block; }
	__device__ __forceinline__ const T* matrix(uint64_t task, uint64_t step, uint64_t block) const { return matrices + index(task / tasks, step, block) * spacing; }
};

// Item `item` of a list [tasks or groups, steps, blocks] for the segments of `rows`.
struct RowBlock {
	uint64_t block, step, task;

	template<typename T>
	__device__ __forceinline__ RowBlock(uint64_t item, const EwLayout& layout, const SigRows<T>& rows) {
		block = item % layout.blocks();
		item /= layout.blocks();
		step = rows.first + item % rows.steps;
		task = item / rows.steps;
	}
};

// Applies the matrices, or their transposes, to one letter of the rows `from`. Writes the result to `to`, which
// can be `from`. Copies the other rows. A thread takes a fiber.
template<typename T, int B, bool Transpose>
__global__ void ew_transform_thread_ker(
	Transform<T> transform, SigRows<const T> from, SigRows<T> to, FiberIndex fibers, uint64_t row_fibers, uint64_t first, uint64_t count
) {
	const uint64_t index = thread_index(first);
	if (index >= count) return;
	const RowBlock at(index / row_fibers, transform.layout, to);
	const bool applies = transform.applies(at.step);
	if ((!applies && from.data == to.data) || !to.exists(at.task, at.step)) return;
	const uint64_t position = fibers.position(index % row_fibers) + at.block * B * fibers.trail;
	const T* const matrix = transform.matrix(at.task, at.step, at.block);
	const T* const in = from.at(at.task, at.step) + position;
	T* const out = to.at(at.task, at.step) + position;
	if (!from.exists(at.task, at.step)) {
		cuda_horner::static_for<B>([&]<int I>() { out[I * fibers.trail] = T(0); });
		return;
	}
	T x[B];
	cuda_horner::static_for<B>([&]<int I>() { x[I] = in[I * fibers.trail]; });
	cuda_horner::static_for<B>([&]<int I>() {
		T sum = T(0);
		if (applies) cuda_horner::static_for<B>([&]<int C>() { sum = fma(matrix[Transpose ? C * B + I : I * B + C], x[C], sum); });
		else sum = x[I];
		out[I * fibers.trail] = sum;
	});
}

// The same with a CUDA block for `width` fibers.
template<typename T, bool Transpose>
__global__ void ew_transform_team_ker(
	Transform<T> transform, SigRows<const T> from, SigRows<T> to, FiberIndex fibers, uint64_t row_fibers, uint32_t width, uint64_t first
) {
	extern __shared__ double shared[];
	T* const tile = reinterpret_cast<T*>(shared);  // [block, width]
	const uint64_t index = first + blockIdx.x, tiles = (row_fibers + width - 1) / width;
	const RowBlock at(index / tiles, transform.layout, to);
	const bool applies = transform.applies(at.step);
	if ((!applies && from.data == to.data) || !to.exists(at.task, at.step)) return;
	const uint32_t b = static_cast<uint32_t>(transform.layout.block), lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
	const uint64_t fiber = index % tiles * width + lane;
	const T* const matrix = transform.matrix(at.task, at.step, at.block);
	const bool active = lane < width && fiber < row_fibers;
	const uint64_t position = active ? fibers.position(fiber) + at.block * b * fibers.trail : 0;
	const T* const in = from.at(at.task, at.step) + position;
	T* const out = to.at(at.task, at.step) + position;
	if (!from.exists(at.task, at.step)) {
		if (active) for (uint32_t i = warp; i < b; i += warps) out[i * fibers.trail] = T(0);
		return;
	}
	if (active) for (uint32_t i = warp; i < b; i += warps) tile[i * width + lane] = in[i * fibers.trail];
	__syncthreads();
	if (active) for (uint32_t i = warp; i < b; i += warps) {
		T sum = T(0);
		if (applies) {
#pragma unroll 4
			for (uint32_t c = 0; c < b; ++c) sum = fma(matrix[Transpose ? c * b + i : i * b + c], tile[c * width + lane], sum);
		}
		else sum = tile[i * width + lane];
		out[i * fibers.trail] = sum;
	}
}

// Transforms the letter that is followed by `axis` others, in all levels up to `degree` that have one.
template<bool Transpose, typename T>
void transform_axis(
	const Transform<T>& transform, const std::type_identity_t<SigRows<const T>>& from, const SigRows<T>& to, int degree, int axis, cudaStream_t stream
) {
	const EwLayout& layout = transform.layout;
	const FiberIndex fibers(layout.dimension, axis);
	const uint64_t row_fibers = fibers.count(degree), blocks = to.spans.tasks() * to.steps * layout.blocks();
	dispatch_block<MAX_THREAD_FIBER>(static_cast<uint32_t>(layout.block), [&]<int B>() {
		const uint64_t total = checked_cuda_size_mul(blocks, row_fibers, "CUDA ew_sig");
		launch_threads(total, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_transform_thread_ker<T, B, Transpose><<<grid, threads, 0, stream>>>(transform, from, to, fibers, row_fibers, first, total);
		});
	}, [&]() {
		const uint32_t width = tile_fibers<T>(layout.block);
		launch_blocks(checked_cuda_size_mul(blocks, (row_fibers + width - 1) / width, "CUDA ew_sig"), [&](uint64_t first, unsigned int grid) {
			ew_transform_team_ker<T, Transpose><<<grid, team_threads(layout.block * 32), layout.block * width * sizeof(T), stream>>>(
				transform, from, to, fibers, row_fibers, width, first);
		});
	});
}

// For degree 2, a CUDA block can transform both letters at once if it has a thread for every pair of letters in two blocks.
constexpr uint64_t MAX_PAIR_BLOCK = 16;
constexpr uint64_t PAIR_TASKS = 8;

inline bool fits_pairs(const EwLayout& layout, int degree) { return degree == 2 && layout.block > MAX_THREAD_FIBER && layout.block <= MAX_PAIR_BLOCK; }

// A CUDA block takes two blocks of the decay for up to PAIR_TASKS tasks of a group, which share the matrices.
// With CONTRACT, also does contract_axis() for both letters, where `from` has the gradients.
template<typename T, bool Transpose, bool CONTRACT>
__global__ void ew_transform_pairs_ker(
	Transform<T> transform, SigRows<const T> from, SigRows<const T> rows, SigRows<T> to, T* __restrict__ out, uint64_t chunks, uint64_t first
) {
	extern __shared__ double shared[];
	const EwLayout& layout = transform.layout;
	const uint64_t blocks = layout.blocks(), index = first + blockIdx.x, row = index / (blocks * blocks), part = row / to.steps;
	const uint64_t left = index / blocks % blocks, right = index % blocks, step = to.first + row % to.steps, group = part / chunks;
	const uint64_t begin = group * transform.tasks + part % chunks * PAIR_TASKS, end = min(begin + PAIR_TASKS, (group + 1) * transform.tasks);
	const bool applies = transform.applies(step);
	if (!applies && from.data == to.data) return;

	const uint32_t b = static_cast<uint32_t>(layout.block), pad = b + 1, i = threadIdx.x / b, j = threadIdx.x % b, at = i * pad + j, flipped = j * pad + i;
	const bool active = threadIdx.x < b * b, single = right == 0 && threadIdx.x < b;  // whether the thread has a value of level 2, and of level 1
	const uint64_t pair = layout.dimension + (left * b + i) * layout.dimension + right * b + j, letter = left * b + j;
	// Level 2 becomes L x R for the matrices L = F and R = F^T of the two blocks, or the other way round with Transpose
	T* const l = reinterpret_cast<T*>(shared);  // [block, pad], and so are the next ones
	T* const r = l + b * pad;
	T* const x = r + b * pad;
	T* const x1 = x + b * pad;  // [block], the values of level 1
	T* const s = x1 + b;
	T* const s1 = s + b * pad;
	if (applies && active) {
		l[Transpose ? flipped : at] = transform.matrix(begin, step, left)[threadIdx.x];
		r[Transpose ? at : flipped] = transform.matrix(begin, step, right)[threadIdx.x];
	}
	T left_grad = T(0), right_grad = T(0);
	for (uint64_t task = begin; task < end; ++task) {
		if (!to.exists(task, step)) continue;
		const bool exists = from.exists(task, step);
		const T* const in = from.at(task, step);
		T value = exists && active ? in[pair] : T(0), value1 = exists && single ? in[letter] : T(0);
		if (exists && applies) {
			__syncthreads();
			if (active) x[at] = value;
			if (single) x1[j] = value1;
			if (CONTRACT && active) s[at] = rows.at(task, step)[pair];
			if (CONTRACT && single) s1[j] = rows.at(task, step)[letter];
			__syncthreads();
			value = value1 = T(0);
			if (active) {
				if (CONTRACT && right == 0) left_grad = fma(x1[i], s1[j], left_grad);
#pragma unroll 4
				for (uint32_t k = 0; k < b; ++k) {
					value = fma(x[i * pad + k], r[k * pad + j], value);
					if (single) value1 = fma(l[j * pad + k], x1[k], value1);
					if constexpr (!CONTRACT) continue;
					left_grad = fma(x[i * pad + k], s[j * pad + k], left_grad);
					right_grad = fma(x[k * pad + i], s[k * pad + j], right_grad);
				}
			}
			__syncthreads();
			if (active) x[at] = value;
			__syncthreads();
			value = T(0);
#pragma unroll 4
			for (uint32_t k = 0; k < b; ++k) if (active) value = fma(l[i * pad + k], x[k * pad + j], value);
		}
		if (active) to.at(task, step)[pair] = value;
		if (single) to.at(task, step)[letter] = value1;
	}
	if (!CONTRACT || !applies || !active) return;
	// See Frames::contraction()
	myAtomicAdd(out + transform.index(group, step, left) * 2 * layout.matrix() + threadIdx.x, left_grad);
	myAtomicAdd(out + transform.index(group, step, right) * 2 * layout.matrix() + threadIdx.x, right_grad);
}

template<bool Transpose, bool CONTRACT, typename T>
void transform_pairs(
	const Transform<T>& transform, const std::type_identity_t<SigRows<const T>>& from, const std::type_identity_t<SigRows<const T>>& rows, const SigRows<T>& to,
	T* out, cudaStream_t stream
) {
	const EwLayout& layout = transform.layout;
	const uint64_t chunks = (transform.tasks + PAIR_TASKS - 1) / PAIR_TASKS, blocks = layout.blocks() * layout.blocks();
	const size_t values = (CONTRACT ? 4 : 3) * layout.block * (layout.block + 1) + (CONTRACT ? 2 : 1) * layout.block;
	launch_blocks(checked_cuda_size_mul(to.spans.tasks() / transform.tasks * chunks * to.steps, blocks, "CUDA ew_sig"), [&](uint64_t first, unsigned int grid) {
		ew_transform_pairs_ker<T, Transpose, CONTRACT><<<grid, team_threads(layout.matrix()), values * sizeof(T), stream>>>(transform, from, rows, to, out, chunks, first);
	});
}

// Transforms every letter. `from` can be `to`.
template<bool Transpose, typename T>
void transform_rows(
	const Transform<T>& transform, const std::type_identity_t<SigRows<const T>>& from, const SigRows<T>& to, int degree, cudaStream_t stream
) {
	if (fits_pairs(transform.layout, degree)) return transform_pairs<Transpose, false>(transform, from, from, to, static_cast<T*>(nullptr), stream);
	for (int axis = 0; axis < degree; ++axis) transform_axis<Transpose>(transform, axis == 0 ? from : to, to, degree, axis, stream);
}

// Adds the products of the values p of each fiber of `grads` with the values q of the same fiber of `rows`
// to `out` for the segments that `transform` applies to, summed over the tasks of a group. Every
// matrix has `parts` threads that split the fibers.
template<typename T, int B>
__global__ void ew_contract_thread_ker(
	Transform<T> transform, SigRows<const T> grads, SigRows<const T> rows, T* out, FiberIndex fibers, uint64_t row_fibers,
	uint32_t parts, uint64_t first, uint64_t matrices
) {
	const uint64_t index = thread_index(first);
	const RowBlock at(index / parts, transform.layout, rows);  // of a group
	const bool active = index / parts < matrices && transform.applies(at.step);
	T sums[B * B] = {};
	if (active) for (uint64_t i = index % parts; i < transform.tasks * row_fibers; i += parts) {
		const uint64_t task = at.task * transform.tasks + i / row_fibers, position = fibers.position(i % row_fibers) + at.block * B * fibers.trail;
		if (!rows.exists(task, at.step)) continue;
		const T* const g = grads.at(task, at.step) + position;
		const T* const x = rows.at(task, at.step) + position;
		T values[B];
		cuda_horner::static_for<B>([&]<int C>() { values[C] = x[C * fibers.trail]; });
		cuda_horner::static_for<B>([&]<int I>() {
			const T value = g[I * fibers.trail];
			cuda_horner::static_for<B>([&]<int C>() { sums[I * B + C] = fma(value, values[C], sums[I * B + C]); });
		});
	}
	out += transform.index(at.task, at.step, at.block) * 2 * transform.layout.matrix();  // see Frames::contraction()
	cuda_horner::static_for<B * B>([&]<int I>() {
		T value = sums[I];
		for (int shift = 16; shift > 0; shift >>= 1) value += __shfl_down_sync(0xffffffff, value, shift);
		if ((threadIdx.x & 31) == 0 && active) myAtomicAdd(out + I, value);
	});
}

constexpr int MAX_CONTRACT_THREAD_FIBER = 4;

// Fibers per CUDA block and whether the sums over its fibers fit in shared memory besides them.
template<typename T>
struct ContractTile {
	uint32_t width, pad;  // a stride of 32 would put the values that a warp reads on the same memory bank
	bool sums;
	size_t values;

	explicit ContractTile(uint64_t block) {
		const uint64_t limit = CUDA_BASE_DYNAMIC_SMEM / sizeof(T), least = 2 * block * 8;
		sums = block * block + least <= limit;
		const uint64_t fibers = (limit - (sums ? block * block : 0)) / (2 * block);
		if (fibers == 0) throw std::invalid_argument("CUDA ew_sig: the decay blocks are too large");
		pad = static_cast<uint32_t>(std::min<uint64_t>(fibers, TILE_FIBERS + 1));
		width = std::min(pad, TILE_FIBERS);
		values = (sums ? block * block : 0) + 2 * block * pad;
	}
};

// The same with `parts` CUDA blocks per matrix, which take `width` fibers at a time.
template<typename T>
__global__ void ew_contract_team_ker(
	Transform<T> transform, SigRows<const T> grads, SigRows<const T> rows, T* out, FiberIndex fibers, uint64_t row_fibers,
	uint32_t parts, ContractTile<T> tile, uint64_t first
) {
	extern __shared__ double shared[];
	const uint32_t b = static_cast<uint32_t>(transform.layout.block), width = tile.width, pad = tile.pad;
	T* const g = reinterpret_cast<T*>(shared);  // [block, pad]
	T* const x = g + b * pad;
	T* const sums = x + b * pad;
	const uint64_t index = first + blockIdx.x, total = transform.tasks * row_fibers;
	const RowBlock at(index / parts, transform.layout, rows);  // of a group
	if (!transform.applies(at.step)) return;
	const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
	out += transform.index(at.task, at.step, at.block) * 2 * transform.layout.matrix();  // see Frames::contraction()
	if (tile.sums) share(b * b, [&](uint32_t v) { sums[v] = T(0); });
	for (uint64_t begin = index % parts * width; begin < total; begin += static_cast<uint64_t>(parts) * width) {
		if (lane < width) {
			const uint64_t i = begin + lane;
			const uint64_t task = at.task * transform.tasks + i / row_fibers;
			const bool active = i < total && rows.exists(task, at.step);
			const uint64_t position = active ? fibers.position(i % row_fibers) + at.block * b * fibers.trail : 0;
			const T* const gp = active ? (grads.at(task, at.step) + position) : nullptr;
			const T* const xp = active ? (rows.at(task, at.step) + position) : nullptr;
			for (uint32_t c = warp; c < b; c += warps) {
				g[c * pad + lane] = active ? gp[c * fibers.trail] : T(0);
				x[c * pad + lane] = active ? xp[c * fibers.trail] : T(0);
			}
		}
		__syncthreads();
		share(b * b, [&](uint32_t v) {
			const uint32_t i = v / b;
			const T* const left = g + i * pad;
			const T* const right = x + (v - i * b) * pad;
			T sum = T(0);
#pragma unroll 4
			for (uint32_t f = 0; f < width; ++f) sum = fma(left[f], right[f], sum);
			if (tile.sums) sums[v] += sum;
			else myAtomicAdd(out + v, sum);
		});
		__syncthreads();
	}
	if (tile.sums) share(b * b, [&](uint32_t v) { myAtomicAdd(out + v, sums[v]); });
}

template<typename T>
void contract_axis(
	const Transform<T>& transform, const std::type_identity_t<SigRows<const T>>& grads, const std::type_identity_t<SigRows<const T>>& rows,
	T* out, int degree, int axis, cudaStream_t stream
) {
	const EwLayout& layout = transform.layout;
	const FiberIndex fibers(layout.dimension, axis);
	const uint64_t row_fibers = fibers.count(degree), matrices = rows.spans.tasks() / transform.tasks * rows.steps * layout.blocks();
	const uint64_t total = checked_cuda_size_mul(transform.tasks, row_fibers, "CUDA ew_sig_backprop");
	// Enough threads to fill the device, as long as each has several fibers
	auto split = [&](uint64_t least, uint64_t threads, uint64_t fibers_each) {
		uint64_t parts = least;
		while (parts < 4096 && matrices * parts * threads < FULL_DEVICE && 2 * parts * fibers_each <= total) parts *= 2;
		return static_cast<uint32_t>(parts);
	};
	dispatch_block<MAX_CONTRACT_THREAD_FIBER>(static_cast<uint32_t>(layout.block), [&]<int B>() {
		const uint32_t parts = split(32, 1, 4);
		launch_threads(matrices * parts, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_contract_thread_ker<T, B><<<grid, threads, 0, stream>>>(transform, grads, rows, out, fibers, row_fibers, parts, first, matrices);
		});
	}, [&]() {
		const ContractTile<T> tile(layout.block);
		const unsigned int threads = team_threads(layout.matrix());
		const uint32_t parts = split(1, threads, 4 * tile.width);
		launch_blocks(matrices * parts, [&](uint64_t first, unsigned int grid) {
			ew_contract_team_ker<T><<<grid, threads, tile.values * sizeof(T), stream>>>(
				transform, grads, rows, out, fibers, row_fibers, parts, tile, first);
		});
	});
}

// Transforms the gradients of the rows with the transposed matrices, and adds the contractions of all axes to `out`.
template<typename T>
void pull_transform_rows(
	const Transform<T>& transform, const std::type_identity_t<SigRows<const T>>& grads, const std::type_identity_t<SigRows<const T>>& rows, const SigRows<T>& to,
	T* out, int degree, cudaStream_t stream
) {
	if (fits_pairs(transform.layout, degree)) return transform_pairs<true, true>(transform, grads, rows, to, out, stream);
	for (int axis = 0; axis < degree; ++axis) contract_axis(transform, grads, rows, out, degree, axis, stream);
	transform_rows<true>(transform, grads, to, degree, stream);
}

}  // namespace cuda_ew
