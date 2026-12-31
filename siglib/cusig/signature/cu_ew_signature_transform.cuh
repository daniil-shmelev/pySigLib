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

// Fibers that fit in shared memory, reserving space for the B*B matrix when possible.
template<typename T>
uint32_t tile_fibers(uint64_t block, bool& cache_mat) {
	const uint64_t limit = CUDA_BASE_DYNAMIC_SMEM / sizeof(T);
	cache_mat = (block * block + block * 8 <= limit);
	const uint64_t avail = limit - (cache_mat ? block * block : 0);
	const uint64_t fibers = avail / block;
	if (fibers == 0) throw std::invalid_argument("CUDA ew_sig: the decay blocks are too large");
	return static_cast<uint32_t>(std::min<uint64_t>(fibers, TILE_FIBERS));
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

// The same with a CUDA block for `width` fibers. Caches the B*B matrix in shared memory when `cache_mat`.
template<typename T, bool Transpose>
__global__ void ew_transform_team_ker(
	Transform<T> transform, SigRows<const T> from, SigRows<T> to, FiberIndex fibers, uint64_t row_fibers, uint32_t width, bool cache_mat, uint64_t first
) {
	extern __shared__ double shared[];
	const uint32_t b = static_cast<uint32_t>(transform.layout.block);
	T* const tile = reinterpret_cast<T*>(shared);  // [block, width]
	T* const sm_mat = cache_mat ? (tile + static_cast<size_t>(b) * width) : nullptr;
	const uint64_t index = first + blockIdx.x, tiles = (row_fibers + width - 1) / width;
	const RowBlock at(index / tiles, transform.layout, to);
	const bool applies = transform.applies(at.step);
	if ((!applies && from.data == to.data) || !to.exists(at.task, at.step)) return;
	const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
	const uint64_t fiber = index % tiles * width + lane;
	const T* const g_matrix = transform.matrix(at.task, at.step, at.block);
	if (cache_mat && applies) {
		for (uint32_t idx = threadIdx.x; idx < b * b; idx += blockDim.x) sm_mat[idx] = g_matrix[idx];
	}
	const T* const matrix = (cache_mat && applies) ? sm_mat : g_matrix;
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
		bool cache_mat = false;
		const uint32_t width = tile_fibers<T>(layout.block, cache_mat);
		const size_t smem = (layout.block * width + (cache_mat ? layout.block * layout.block : 0)) * sizeof(T);
		launch_blocks(checked_cuda_size_mul(blocks, (row_fibers + width - 1) / width, "CUDA ew_sig"), [&](uint64_t first, unsigned int grid) {
			ew_transform_team_ker<T, Transpose><<<grid, team_threads(layout.block * 32), smem, stream>>>(
				transform, from, to, fibers, row_fibers, width, cache_mat, first);
		});
	});
}

// Fast element-parallel transform for degree == 1 when B > MAX_THREAD_FIBER (avoids launching 256-thread teams for 1 fiber!).
template<typename T, bool Transpose>
__global__ void ew_transform_deg1_ker(
	Transform<T> transform, SigRows<const T> from, SigRows<T> to, uint64_t first, uint64_t total_elems
) {
	const uint64_t idx = thread_index(first);
	if (idx >= total_elems) return;
	const uint32_t dim = static_cast<uint32_t>(transform.layout.dimension);
	const uint32_t B = static_cast<uint32_t>(transform.layout.block);
	const uint64_t row_idx = idx / dim;
	const uint32_t ch = static_cast<uint32_t>(idx - row_idx * dim);
	const uint64_t step = to.first + row_idx % to.steps;
	const uint64_t task = row_idx / to.steps;
	const bool applies = transform.applies(step);
	if ((!applies && from.data == to.data) || !to.exists(task, step)) return;
	T* const dst = to.at(task, step);
	if (!from.exists(task, step)) { dst[ch] = T(0); return; }
	const T* const src = from.at(task, step);
	if (!applies) { dst[ch] = src[ch]; return; }
	const uint32_t blk = ch / B;
	const uint32_t i = ch - blk * B;
	const T* const mat = transform.matrix(task, step, blk);
	const T* const x = src + blk * B;
	T sum = T(0);
#pragma unroll 4
	for (uint32_t c = 0; c < B; ++c) sum = fma(mat[Transpose ? c * B + i : i * B + c], x[c], sum);
	dst[ch] = sum;
}

constexpr uint64_t DEG2_P_BATCH = 8;

template<int B_STATIC, typename F>
__device__ __forceinline__ void for_b_(uint32_t B, const F& f) {
	if constexpr (B_STATIC > 0) cuda_horner::static_for<B_STATIC>([&]<int K>() { f(static_cast<uint32_t>(K)); });
	else {
#pragma unroll 4
		for (uint32_t k = 0; k < B; ++k) f(k);
	}
}

// Unified fused 2-axis transform (CONTRACT=false) and contraction+transpose-transform (CONTRACT=true)
// for degree == 2 and 5 <= B <= 16 (1 thread per matrix entry, batching up to 8 paths sharing (group, step, b0, b1)).
template<typename T, int B_STATIC, bool Transpose, bool CONTRACT>
__global__ void ew_deg2_block_op_ker(
	Transform<T> transform, SigRows<const T> from, SigRows<const T> sig, SigRows<T> to,
	T* __restrict__ out_contraction, uint64_t p_chunks, uint64_t first, uint64_t total_blocks
) {
	const uint64_t blk_idx = first + blockIdx.x;
	if (blk_idx >= total_blocks) return;
	const uint32_t B = B_STATIC > 0 ? static_cast<uint32_t>(B_STATIC) : static_cast<uint32_t>(transform.layout.block);
	const uint32_t nb = static_cast<uint32_t>(transform.layout.blocks()), dim = static_cast<uint32_t>(transform.layout.dimension);
	const uint64_t tiles_per_row = static_cast<uint64_t>(nb) * nb;
	uint64_t rem = blk_idx;
	const uint64_t bp = rem % tiles_per_row; rem /= tiles_per_row;
	const uint32_t b0 = static_cast<uint32_t>(bp / nb), b1 = static_cast<uint32_t>(bp - static_cast<uint64_t>(b0) * nb);
	const uint64_t step = to.first + rem % to.steps; rem /= to.steps;
	const uint64_t pc = rem % p_chunks, group = rem / p_chunks;

	const bool applies = transform.applies(step);
	if constexpr (!CONTRACT) {
		if (!applies && from.data == to.data) return;
	}

	const uint64_t task_begin = group * transform.tasks + pc * DEG2_P_BATCH;
	const uint64_t task_end = min(task_begin + DEG2_P_BATCH, (group + 1) * transform.tasks);
	const uint32_t mat = B * B, pad = B + 1, e = threadIdx.x;
	const bool active_e = e < mat;
	const uint32_t r = (B_STATIC == 16) ? (e >> 4) : (B_STATIC == 8 ? (e >> 3) : (active_e ? (e / B) : 0u));
	const uint32_t c = (B_STATIC == 16) ? (e & 15u) : (B_STATIC == 8 ? (e & 7u) : (active_e ? (e - r * B) : 0u));
	const uint64_t p2 = dim + static_cast<uint64_t>(b0 * B + r) * dim + b1 * B + c;

	extern __shared__ double shared[];
	T* const sm_E0 = reinterpret_cast<T*>(shared);     // M0 = Transpose ? E0^T : E0
	T* const sm_E1 = sm_E0 + B * pad;                  // M1 = Transpose ? E1 : E1^T
	T* const sm_D = sm_E1 + B * pad;                   // input matrix (from)
	T* const sm_S = CONTRACT ? (sm_D + B * pad) : sm_D; // sig_2 (when CONTRACT), else reused for intermediate
	T* const sm_d1 = (CONTRACT ? sm_S : sm_D) + B * pad;
	T* const sm_s1 = CONTRACT ? (sm_d1 + B) : nullptr;

	if (applies && active_e) {
		const T v0 = transform.matrix(task_begin, step, b0)[e];
		const T v1 = (b0 == b1) ? v0 : transform.matrix(task_begin, step, b1)[e];
		if constexpr (Transpose) { sm_E0[c * pad + r] = v0; sm_E1[r * pad + c] = v1; }
		else { sm_E0[r * pad + c] = v0; sm_E1[c * pad + r] = v1; }
	}
	if (applies) __syncthreads();

	T c0_acc = T(0), c1_acc = T(0);
	bool any_contracted = false;
	for (uint64_t task = task_begin; task < task_end; ++task) {
		if (!to.exists(task, step)) continue;
		T* const dst = to.at(task, step);
		if (!from.exists(task, step)) {
			if (active_e) dst[p2] = T(0);
			if (b1 == 0 && e < B) dst[b0 * B + e] = T(0);
			continue;
		}
		const T* const d_src = from.at(task, step);
		if (!applies) {
			if (active_e) dst[p2] = d_src[p2];
			if (b1 == 0 && e < B) dst[b0 * B + e] = d_src[b0 * B + e];
			continue;
		}
		if constexpr (CONTRACT) any_contracted = true;
		const T* const s_src = CONTRACT ? sig.at(task, step) : nullptr;
		if (active_e) {
			sm_D[r * pad + c] = d_src[p2];
			if constexpr (CONTRACT) sm_S[r * pad + c] = s_src[p2];
		}
		if (b1 == 0 && e < B) {
			sm_d1[e] = d_src[b0 * B + e];
			if constexpr (CONTRACT) sm_s1[e] = s_src[b0 * B + e];
		}
		__syncthreads();

		if (b1 == 0 && e < B) {
			const T* const e0r = sm_E0 + e * pad;
			T s1_out = T(0);
			for_b_<B_STATIC>(B, [&](uint32_t k) { s1_out = fma(e0r[k], sm_d1[k], s1_out); });
			dst[b0 * B + e] = s1_out;
		}

		T g_mid = T(0);
		if (active_e) {
			const T* const dr = sm_D + r * pad;
			const T* const sr = CONTRACT ? (sm_S + c * pad) : nullptr;
			T c0 = (CONTRACT && b1 == 0) ? (sm_d1[r] * sm_s1[c]) : T(0), c1 = T(0);
			for_b_<B_STATIC>(B, [&](uint32_t k) {
				if constexpr (CONTRACT) {
					c0 = fma(dr[k], sr[k], c0);
					c1 = fma(sm_D[k * pad + r], sm_S[k * pad + c], c1);
				}
				g_mid = fma(dr[k], sm_E1[k * pad + c], g_mid);
			});
			if constexpr (CONTRACT) { c0_acc += c0; c1_acc += c1; }
		}
		__syncthreads();
		if (active_e) sm_S[r * pad + c] = g_mid;
		__syncthreads();
		if (active_e) {
			const T* const e0r = sm_E0 + r * pad;
			T out_v = T(0);
			for_b_<B_STATIC>(B, [&](uint32_t k) { out_v = fma(e0r[k], sm_S[k * pad + c], out_v); });
			dst[p2] = out_v;
		}
		if (task + 1 < task_end) __syncthreads();
	}

	if constexpr (CONTRACT) {
		if (any_contracted && active_e) {
			T* const out_b0 = out_contraction + transform.index(group, step, b0) * 2 * mat;
			T* const out_b1 = out_contraction + transform.index(group, step, b1) * 2 * mat;
			if (b0 == b1) myAtomicAdd(out_b0 + e, c0_acc + c1_acc);
			else { myAtomicAdd(out_b0 + e, c0_acc); myAtomicAdd(out_b1 + e, c1_acc); }
		}
	}
}

template<bool Transpose, bool CONTRACT, typename T>
bool launch_deg2_block_op_(
	const Transform<T>& transform, const std::type_identity_t<SigRows<const T>>& from,
	const std::type_identity_t<SigRows<const T>>& sig, const SigRows<T>& to,
	T* out_contraction, cudaStream_t stream
) {
	const EwLayout& layout = transform.layout;
	if (layout.block < 5 || layout.block > 16) return false;
	const uint64_t B = layout.block, nb = layout.blocks();
	const size_t sm_vals = (CONTRACT ? 4 : 3) * B * (B + 1) + (CONTRACT ? 2 : 1) * B;
	if (sm_vals * sizeof(T) > CUDA_BASE_DYNAMIC_SMEM) return false;
	const uint64_t groups = to.spans.tasks() / transform.tasks;
	const uint64_t p_chunks = (transform.tasks + DEG2_P_BATCH - 1) / DEG2_P_BATCH;
	const uint64_t total_blocks = checked_cuda_size_mul(groups * p_chunks * to.steps, nb * nb, "CUDA ew_sig");
	launch_blocks(total_blocks, [&](uint64_t first, unsigned int grid) {
		if (B == 16) ew_deg2_block_op_ker<T, 16, Transpose, CONTRACT><<<grid, 256u, sm_vals * sizeof(T), stream>>>(transform, from, sig, to, out_contraction, p_chunks, first, total_blocks);
		else if (B == 8) ew_deg2_block_op_ker<T, 8, Transpose, CONTRACT><<<grid, 64u, sm_vals * sizeof(T), stream>>>(transform, from, sig, to, out_contraction, p_chunks, first, total_blocks);
		else ew_deg2_block_op_ker<T, 0, Transpose, CONTRACT><<<grid, team_threads(B * B), sm_vals * sizeof(T), stream>>>(transform, from, sig, to, out_contraction, p_chunks, first, total_blocks);
	});
	return true;
}

// Transforms every letter. `from` can be `to`.
template<bool Transpose, typename T>
void transform_rows(
	const Transform<T>& transform, const std::type_identity_t<SigRows<const T>>& from, const SigRows<T>& to, int degree, cudaStream_t stream
) {
	const EwLayout& layout = transform.layout;
	if (degree == 1 && layout.block > MAX_THREAD_FIBER) {
		const uint64_t total_elems = checked_cuda_size_mul(to.spans.tasks() * to.steps, layout.dimension, "CUDA ew_sig");
		launch_threads(total_elems, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_transform_deg1_ker<T, Transpose><<<grid, threads, 0, stream>>>(transform, from, to, first, total_elems);
		});
		return;
	}
	if (degree == 2 && launch_deg2_block_op_<Transpose, false>(transform, from, from, to, static_cast<T*>(nullptr), stream)) return;
	for (int axis = 0; axis < degree; ++axis) transform_axis<Transpose>(transform, axis == 0 ? from : to, to, degree, axis, stream);
}

template<typename T>
bool contract_and_transform_deg2(
	const Transform<T>& transform, const std::type_identity_t<SigRows<const T>>& derivs,
	const std::type_identity_t<SigRows<const T>>& sig, const SigRows<T>& state_grads,
	T* out_contraction, cudaStream_t stream
) {
	return launch_deg2_block_op_<true, true>(transform, derivs, sig, state_grads, out_contraction, stream);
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
// For B <= 16 (B*B <= 256), each thread owns one matrix entry in a register (no shared sums array needed).
template<typename T>
struct ContractTile {
	uint32_t width, pad;
	bool sums, reg_acc;
	size_t values;

	explicit ContractTile(uint64_t block) {
		const uint64_t limit = CUDA_BASE_DYNAMIC_SMEM / sizeof(T), least = 2 * block * 9;
		reg_acc = block <= 16;
		sums = !reg_acc && (block * block + least <= limit);
		const uint64_t left = limit - (sums ? block * block : 0);
		if (left < 2 * block) throw std::invalid_argument("CUDA ew_sig: the decay blocks are too large");
		width = static_cast<uint32_t>(std::min<uint64_t>(left / (2 * block) > 1 ? left / (2 * block) - 1 : 1, TILE_FIBERS));
		pad = width + 1;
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
	if (tile.sums) for (uint32_t v = threadIdx.x; v < b * b; v += blockDim.x) sums[v] = T(0);
	T reg = T(0);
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
		for (uint32_t v = threadIdx.x; v < b * b; v += blockDim.x) {
			const uint32_t i = v / b;
			const T* const left = g + i * pad;
			const T* const right = x + (v - i * b) * pad;
			T sum = T(0);
#pragma unroll 4
			for (uint32_t f = 0; f < width; ++f) sum = fma(left[f], right[f], sum);
			if (tile.reg_acc) reg += sum;
			else if (tile.sums) sums[v] += sum;
			else myAtomicAdd(out + v, sum);
		}
		__syncthreads();
	}
	if (tile.reg_acc) { if (threadIdx.x < b * b) myAtomicAdd(out + threadIdx.x, reg); }
	else if (tile.sums) for (uint32_t v = threadIdx.x; v < b * b; v += blockDim.x) myAtomicAdd(out + v, sums[v]);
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

}  // namespace cuda_ew
