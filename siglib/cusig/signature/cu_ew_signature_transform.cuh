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

// Applies the matrices of cu_ew_signature_weighted.cu to signatures, one letter at a time, and contracts
// signatures with their gradients to get the gradients of the matrices.
namespace cuda_ew {

// Matrices of every segment t, for every group. A group is a path, or all paths if they share a decay and a clock.
template<typename T>
struct Frames {
	EwLayout layout;
	uint64_t groups, paths;  // paths per group
	bool inverses;
	T* matrices;     // E_t^-1 with `inverses`, E_t and phi(-tau_t A) from ew_flow.h, [groups, steps, blocks, 2 or 3, block, block]
	T* grads;        // the gradient of E_t, and space for that of S_t contracted with S_t, [groups, steps, blocks, 2, block, block]
	uint32_t* ends;  // the last segment of the window of a segment, or null for one window

	uint64_t count() const { return groups * layout.steps * layout.blocks(); }

	__device__ __forceinline__ uint64_t group(uint64_t path) const { return groups == 1 ? 0 : path; }
	__device__ __forceinline__ uint64_t index(uint64_t group, uint64_t step, uint64_t block) const {
		return (group * layout.steps + step) * layout.blocks() + block;
	}
	__device__ __forceinline__ T* inverse(uint64_t index) const { return matrices + index * (2 + inverses) * layout.matrix(); }
	__device__ __forceinline__ T* to_end(uint64_t index) const { return inverse(index) + inverses * layout.matrix(); }
	__device__ __forceinline__ T* gradient(uint64_t index) const { return grads + 2 * index * layout.matrix(); }
	__device__ __forceinline__ T* contraction(uint64_t index) const { return gradient(index) + layout.matrix(); }

	__device__ __forceinline__ uint64_t end(uint64_t step) const { return ends == nullptr ? layout.steps - 1 : ends[step]; }
	__device__ __forceinline__ bool last(uint64_t step) const { return end(step) == step; }
	// Where E_t goes. For the last segment of a window that is the end of the next one.
	__device__ __forceinline__ uint64_t target(uint64_t step) const { return end(step + 1 < layout.steps ? step + 1 : step); }
};

// Signatures of the segments first to first + steps of every path. `data` points to the first level.
template<typename T>
struct SigRows {
	T* data;
	uint64_t path_stride, step_stride, first, steps;

	__device__ __forceinline__ T* at(uint64_t path, uint64_t step) const { return data + path * path_stride + (step - first) * step_stride; }
	SigRows part(uint64_t begin, uint64_t end) const { return { data + (begin - first) * step_stride, path_stride, step_stride, begin, end - begin }; }

	template<typename C> requires (std::is_same_v<C, const T> && !std::is_const_v<T>)
	operator SigRows<C>() const { return { data, path_stride, step_stride, first, steps }; }
};

template<typename T>
SigRows<T> output_rows(T* data, const SignatureRows& rows) { return { data + (1 - rows.skip), rows.stride(), rows.width(), 0, rows.steps }; }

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

// Fibers that fit in shared memory.
template<typename T>
uint32_t tile_fibers(uint64_t block) {
	const uint64_t fibers = CUDA_BASE_DYNAMIC_SMEM / sizeof(T) / block;
	if (fibers == 0) throw std::invalid_argument("CUDA ew_sig: the decay blocks are too large");
	return static_cast<uint32_t>(std::min<uint64_t>(fibers, TILE_FIBERS));
}

// Which matrices apply to which rows: E_t or its inverse, to the last segments of the windows or to all others.
template<typename T>
struct Transform {
	Frames<T> frames;
	bool inverse, last;

	__device__ __forceinline__ bool applies(uint64_t step) const { return frames.last(step) == last; }
	__device__ __forceinline__ const T* matrix(uint64_t index) const { return inverse ? frames.inverse(index) : frames.to_end(index); }
};

// Item `item` of a list [paths or groups, steps, blocks] for the segments of `rows`.
struct RowBlock {
	uint64_t block, step, path;

	template<typename T>
	__device__ __forceinline__ RowBlock(uint64_t item, const EwLayout& layout, const SigRows<T>& rows) {
		block = item % layout.blocks();
		item /= layout.blocks();
		step = rows.first + item % rows.steps;
		path = item / rows.steps;
	}
};

// Applies the matrices, or their transposes, to one letter of the rows `from`. Writes the result to `to`, which
// can be `from`, or adds it. Copies the other rows. A thread takes a fiber.
template<typename T, int B, bool Transpose>
__global__ void ew_transform_thread_ker(
	Transform<T> transform, SigRows<const T> from, SigRows<T> to, bool add, FiberIndex fibers, uint64_t row_fibers, uint64_t first, uint64_t count
) {
	const uint64_t index = thread_index(first);
	if (index >= count) return;
	const RowBlock at(index / row_fibers, transform.frames.layout, to);
	const bool applies = transform.applies(at.step);
	if (!applies && from.data == to.data) return;
	const uint64_t position = fibers.position(index % row_fibers) + at.block * B * fibers.trail;
	const T* const matrix = transform.matrix(transform.frames.index(transform.frames.group(at.path), at.step, at.block));
	const T* const in = from.at(at.path, at.step) + position;
	T* const out = to.at(at.path, at.step) + position;
	T x[B];
	cuda_horner::static_for<B>([&]<int I>() { x[I] = in[I * fibers.trail]; });
	cuda_horner::static_for<B>([&]<int I>() {
		T sum = T(0);
		if (applies) cuda_horner::static_for<B>([&]<int C>() { sum = fma(matrix[Transpose ? C * B + I : I * B + C], x[C], sum); });
		else sum = x[I];
		out[I * fibers.trail] = add ? out[I * fibers.trail] + sum : sum;
	});
}

// The same with a CUDA block for `width` fibers.
template<typename T, bool Transpose>
__global__ void ew_transform_team_ker(
	Transform<T> transform, SigRows<const T> from, SigRows<T> to, bool add, FiberIndex fibers, uint64_t row_fibers, uint32_t width, uint64_t first
) {
	extern __shared__ double shared[];
	T* const tile = reinterpret_cast<T*>(shared);  // [block, width]
	const uint64_t index = first + blockIdx.x, tiles = (row_fibers + width - 1) / width;
	const RowBlock at(index / tiles, transform.frames.layout, to);
	const bool applies = transform.applies(at.step);
	if (!applies && from.data == to.data) return;
	const uint32_t b = static_cast<uint32_t>(transform.frames.layout.block), lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
	const uint64_t fiber = index % tiles * width + lane;
	const T* const matrix = transform.matrix(transform.frames.index(transform.frames.group(at.path), at.step, at.block));
	const bool active = lane < width && fiber < row_fibers;
	const uint64_t position = active ? fibers.position(fiber) + at.block * b * fibers.trail : 0;
	const T* const in = from.at(at.path, at.step) + position;
	T* const out = to.at(at.path, at.step) + position;
	if (active) for (uint32_t i = warp; i < b; i += warps) tile[i * width + lane] = in[i * fibers.trail];
	__syncthreads();
	if (active) for (uint32_t i = warp; i < b; i += warps) {
		T sum = T(0);
		if (applies) {
#pragma unroll 4
			for (uint32_t c = 0; c < b; ++c) sum = fma(matrix[Transpose ? c * b + i : i * b + c], tile[c * width + lane], sum);
		}
		else sum = tile[i * width + lane];
		out[i * fibers.trail] = add ? out[i * fibers.trail] + sum : sum;
	}
}

// Transforms the letter that is followed by `axis` others, in all levels up to `degree` that have one.
template<bool Transpose, typename T>
void transform_axis(
	const Transform<T>& transform, const std::type_identity_t<SigRows<const T>>& from, const SigRows<T>& to, int degree, int axis,
	uint64_t count, cudaStream_t stream, bool add = false
) {
	const EwLayout& layout = transform.frames.layout;
	const FiberIndex fibers(layout.dimension, axis);
	const uint64_t row_fibers = fibers.count(degree), blocks = count * to.steps * layout.blocks();
	dispatch_block<MAX_THREAD_FIBER>(static_cast<uint32_t>(layout.block), [&]<int B>() {
		const uint64_t total = checked_cuda_size_mul(blocks, row_fibers, "CUDA ew_sig");
		launch_threads(total, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_transform_thread_ker<T, B, Transpose><<<grid, threads, 0, stream>>>(transform, from, to, add, fibers, row_fibers, first, total);
		});
	}, [&]() {
		const uint32_t width = tile_fibers<T>(layout.block);
		launch_blocks(checked_cuda_size_mul(blocks, (row_fibers + width - 1) / width, "CUDA ew_sig"), [&](uint64_t first, unsigned int grid) {
			ew_transform_team_ker<T, Transpose><<<grid, team_threads(layout.block * 32), layout.block * width * sizeof(T), stream>>>(
				transform, from, to, add, fibers, row_fibers, width, first);
		});
	});
}

// Transforms every letter. `from` can be `to`.
template<bool Transpose, typename T>
void transform_rows(
	const Transform<T>& transform, const std::type_identity_t<SigRows<const T>>& from, const SigRows<T>& to, int degree, uint64_t count, cudaStream_t stream
) {
	for (int axis = 0; axis < degree; ++axis) transform_axis<Transpose>(transform, axis == 0 ? from : to, to, degree, axis, count, stream);
}

// Adds the products of the values p of each fiber of `grads` with the values q of the same fiber of `rows`
// to the contractions of the segments that `transform` applies to, summed over the paths of a group. Every
// matrix has `parts` threads that split the fibers.
template<typename T, int B>
__global__ void ew_contract_thread_ker(
	Transform<T> transform, SigRows<const T> grads, SigRows<const T> rows, FiberIndex fibers, uint64_t row_fibers,
	uint32_t parts, uint64_t first, uint64_t matrices
) {
	const Frames<T>& frames = transform.frames;
	const uint64_t index = thread_index(first);
	const RowBlock at(index / parts, frames.layout, rows);
	const bool active = index / parts < matrices && transform.applies(at.step);
	T sums[B * B] = {};
	if (active) for (uint64_t i = index % parts; i < frames.paths * row_fibers; i += parts) {
		const uint64_t path = at.path + i / row_fibers, position = fibers.position(i % row_fibers) + at.block * B * fibers.trail;
		const T* const g = grads.at(path, at.step) + position;
		const T* const x = rows.at(path, at.step) + position;
		T values[B];
		cuda_horner::static_for<B>([&]<int C>() { values[C] = x[C * fibers.trail]; });
		cuda_horner::static_for<B>([&]<int I>() {
			const T value = g[I * fibers.trail];
			cuda_horner::static_for<B>([&]<int C>() { sums[I * B + C] = fma(value, values[C], sums[I * B + C]); });
		});
	}
	T* const out = frames.contraction(frames.index(at.path, at.step, at.block));
	cuda_horner::static_for<B * B>([&]<int I>() {
		T value = sums[I];
		for (int shift = 16; shift > 0; shift >>= 1) value += __shfl_down_sync(0xffffffff, value, shift);
		if ((threadIdx.x & 31) == 0 && active) myAtomicAdd(out + I, value);
	});
}

// Fibers per CUDA block and whether the sums over its fibers fit in shared memory besides them.
template<typename T>
struct ContractTile {
	uint32_t width;
	bool sums;
	size_t values;

	explicit ContractTile(uint64_t block) {
		const uint64_t limit = CUDA_BASE_DYNAMIC_SMEM / sizeof(T), least = 2 * block * 8;
		sums = block * block + least <= limit;
		const uint64_t left = limit - (sums ? block * block : 0);
		if (left < 2 * block) throw std::invalid_argument("CUDA ew_sig: the decay blocks are too large");
		width = static_cast<uint32_t>(std::min<uint64_t>(left / (2 * block), TILE_FIBERS));
		values = (sums ? block * block : 0) + 2 * block * width;
	}
};

// The same with `parts` CUDA blocks per matrix, which take `width` fibers at a time.
template<typename T>
__global__ void ew_contract_team_ker(
	Transform<T> transform, SigRows<const T> grads, SigRows<const T> rows, FiberIndex fibers, uint64_t row_fibers,
	uint32_t parts, ContractTile<T> tile, uint64_t first
) {
	extern __shared__ double shared[];
	const Frames<T>& frames = transform.frames;
	const uint32_t b = static_cast<uint32_t>(frames.layout.block), width = tile.width;
	T* const g = reinterpret_cast<T*>(shared);  // [block, width]
	T* const x = g + b * width;
	T* const sums = x + b * width;
	const uint64_t index = first + blockIdx.x, total = frames.paths * row_fibers;
	const RowBlock at(index / parts, frames.layout, rows);
	if (!transform.applies(at.step)) return;
	const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
	T* const out = frames.contraction(frames.index(at.path, at.step, at.block));
	if (tile.sums) for (uint32_t v = threadIdx.x; v < b * b; v += blockDim.x) sums[v] = T(0);
	for (uint64_t begin = index % parts * width; begin < total; begin += static_cast<uint64_t>(parts) * width) {
		if (lane < width) {
			const uint64_t i = begin + lane;
			const bool active = i < total;
			const uint64_t path = at.path + i / row_fibers, position = active ? fibers.position(i % row_fibers) + at.block * b * fibers.trail : 0;
			for (uint32_t c = warp; c < b; c += warps) {
				g[c * width + lane] = active ? grads.at(path, at.step)[position + c * fibers.trail] : T(0);
				x[c * width + lane] = active ? rows.at(path, at.step)[position + c * fibers.trail] : T(0);
			}
		}
		__syncthreads();
		for (uint32_t v = threadIdx.x; v < b * b; v += blockDim.x) {
			const uint32_t i = v / b;
			const T* const left = g + i * width;
			const T* const right = x + (v - i * b) * width;
			T sum = T(0);
#pragma unroll 4
			for (uint32_t f = 0; f < width; ++f) sum = fma(left[f], right[f], sum);
			if (tile.sums) sums[v] += sum;
			else myAtomicAdd(out + v, sum);
		}
		__syncthreads();
	}
	if (tile.sums) for (uint32_t v = threadIdx.x; v < b * b; v += blockDim.x) myAtomicAdd(out + v, sums[v]);
}

template<typename T>
void contract_axis(
	const Transform<T>& transform, const std::type_identity_t<SigRows<const T>>& grads, const std::type_identity_t<SigRows<const T>>& rows,
	int degree, int axis, cudaStream_t stream
) {
	const EwLayout& layout = transform.frames.layout;
	const FiberIndex fibers(layout.dimension, axis);
	const uint64_t row_fibers = fibers.count(degree), matrices = transform.frames.groups * rows.steps * layout.blocks();
	const uint64_t total = checked_cuda_size_mul(transform.frames.paths, row_fibers, "CUDA ew_sig_backprop");
	// Enough threads to fill the device, as long as each has several fibers
	auto split = [&](uint64_t least, uint64_t threads, uint64_t fibers_each) {
		uint64_t parts = least;
		while (parts < 4096 && matrices * parts * threads < (1u << 17) && 2 * parts * fibers_each <= total) parts *= 2;
		return static_cast<uint32_t>(parts);
	};
	dispatch_block<MAX_THREAD_FIBER>(static_cast<uint32_t>(layout.block), [&]<int B>() {
		const uint32_t parts = split(32, 1, 4);
		launch_threads(matrices * parts, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_contract_thread_ker<T, B><<<grid, threads, 0, stream>>>(transform, grads, rows, fibers, row_fibers, parts, first, matrices);
		});
	}, [&]() {
		const ContractTile<T> tile(layout.block);
		const uint32_t parts = split(1, 256, 4 * tile.width);
		launch_blocks(matrices * parts, [&](uint64_t first, unsigned int grid) {
			ew_contract_team_ker<T><<<grid, team_threads(layout.matrix()), tile.values * sizeof(T), stream>>>(
				transform, grads, rows, fibers, row_fibers, parts, tile, first);
		});
	});
}

}  // namespace cuda_ew
