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

#include "signature/cu_ew_signature.h"
#include "signature/cu_signature_stream_common.cuh"

#include <algorithm>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>

// Split a word into the decay blocks of its letters, its block word, and the positions within the
// blocks, its inner word. The decay only mixes inner words and the exponentials only involve prefixes,
// so each block word evolves on its own. If its state is small, one thread takes a block word of degree N
// and carries the coefficients of all inner words of all its prefixes in registers: b + b^2 + ... + b^N
// values. See cu_ew_signature_weighted.cu for larger decay blocks and for the last signature alone.
namespace cuda_ew {

// Levels and positions are Const<V> where they are known at compile time and int otherwise.
template<int V>
struct Const {
	__host__ __device__ constexpr operator int() const { return V; }
};
template<int A, int C> __host__ __device__ constexpr Const<A + C> operator+(Const<A>, Const<C>) { return {}; }
template<int A, int C> __host__ __device__ constexpr Const<A - C> operator-(Const<A>, Const<C>) { return {}; }

constexpr Const<1> one{};

// Calls f(0), ..., f(count - 1).
template<int V, typename F>
__device__ __forceinline__ void repeat(Const<V>, const F& f) { cuda_horner::static_for<V>([&]<int I>() { f(Const<I>{}); }); }
template<typename F>
__device__ __forceinline__ void repeat(int count, const F& f) { for (int i = 0; i < count; ++i) f(i); }

template<typename T, int V>
__device__ __forceinline__ T reciprocal(Const<V>) { constexpr T value = T(1) / T(V); return value; }
template<typename T>
__device__ __forceinline__ T reciprocal(int n) { return d_recip<T>(n); }

constexpr int MAX_DEGREE = cuda_sig_stream::MAX_DEGREE;
constexpr int MAX_THREAD_BLOCK = 8;
constexpr int MAX_THREAD_TABLE_BLOCK = 4;
constexpr uint64_t MAX_THREAD_STATE = 128;

// The largest degrees with their own kernels. The others share one that takes the degree at runtime.
constexpr int MAX_THREAD_DEGREE = 8;

__host__ __device__ constexpr uint64_t word_count(uint64_t block, int level) {
	uint64_t result = 1;
	for (int k = 0; k < level; ++k) result *= block;
	return result;
}

// Values in levels 1 to level - 1.
__host__ __device__ constexpr uint64_t level_offset(uint64_t block, int level) {
	uint64_t result = 0;
	for (int k = 1; k < level; ++k) result += word_count(block, k);
	return result;
}

// Calls f(0), ..., f(count - 1) for a small number that is known at compile time.
template<typename F>
__device__ __forceinline__ void unrolled(uint32_t count, const F& f) {
#pragma unroll
	for (uint32_t i = 0; i < count; ++i) f(i);
}

// The threads of a CUDA block
struct ThreadTeam {
	uint32_t id, size;

	__device__ __forceinline__ void sync() const { __syncthreads(); }
	// Splits the calls f(0), ..., f(count - 1) between the threads.
	template<typename F>
	__device__ __forceinline__ void each(uint32_t count, const F& f) const {
		for (uint32_t i = id; i < count; i += size) f(i);
	}
};

// The prefixes of a block word. Prefix k has level k + 1 and is owned by the first block word that
// starts with it. The degree N is 0 if it is only known at runtime.
template<int N, int B>
struct BlockWord {
	static constexpr int CAPACITY = N ? N : MAX_DEGREE;
	static constexpr int MATRIX = B * B;
	int n;
	uint32_t sizes[CAPACITY + 1], offsets[CAPACITY + 2];
	uint32_t letters[CAPACITY];
	uint64_t base[CAPACITY];     // position in a signature of the inner word 0 of each prefix
	uint64_t strides[CAPACITY];  // powers of the dimension
	int first_owned;

	__device__ __forceinline__ BlockWord(uint64_t word, const EwLayout& layout, int degree) :
		n(degree), first_owned(0)
	{
		const uint64_t blocks = layout.blocks();
		sizes[0] = 1;
		offsets[0] = offsets[1] = 0;
		repeat(this->degree(), [&](auto k) {
			strides[k] = k == 0 ? 1 : strides[k == 0 ? 0 : k - 1] * layout.dimension;
			sizes[k + 1] = sizes[k] * B;
			offsets[k + 2] = offsets[k + 1] + sizes[k + 1];
		});
		repeat(this->degree(), [&](auto i) {
			const int k = n - 1 - i;
			letters[k] = static_cast<uint32_t>(word % blocks);
			word /= blocks;
			if (letters[k] != 0 && first_owned == 0) first_owned = k;
		});
		uint64_t position = 0, start = 1;
		repeat(this->degree(), [&](auto k) {
			position = position * layout.dimension + letters[k] * B;
			base[k] = start + position;
			start += strides[k] * layout.dimension;
		});
	}

	__device__ __forceinline__ auto degree() const {
		if constexpr (N) return Const<N>{};
		else return n;
	}

	// Inner words of a level, and the values before it in the state.
	template<class Level>
	__device__ __forceinline__ uint32_t size(Level level) const {
		if constexpr (!std::is_same_v<Level, int>) { constexpr uint32_t value = word_count(B, Level{}); return value; }
		else return sizes[level];
	}
	template<class Level>
	__device__ __forceinline__ uint32_t offset(Level level) const {
		if constexpr (!std::is_same_v<Level, int>) { constexpr uint32_t value = level_offset(B, Level{}); return value; }
		else return offsets[level];
	}

	// Calls f(value, position in a signature) for the values of a prefix.
	template<class K, typename F>
	__device__ __forceinline__ void each_value(K k, const F& f) const {
		unrolled(size(k + one), [&](uint32_t i) {
			uint32_t inner = i;
			uint64_t position = base[k];
			repeat(k + one, [&](auto j) {
				position += inner % B * strides[j];
				inner /= B;
			});
			f(offset(k + one) + i, position);
		});
	}

	// The same for all prefixes that the word owns.
	template<typename F>
	__device__ __forceinline__ void each_owned(const F& f) const {
		repeat(degree(), [&](auto k) { if (k >= first_owned) each_value(k, f); });
	}
};

// The operations on the state of a block word. Arrays with one entry per position of the word hold
// consecutive vectors.
template<typename T, int N, int B>
struct WordOps {
	using Word = BlockWord<N, B>;
	const Word& w;

	// Loads the part of a vector that belongs to each position.
	__device__ __forceinline__ void gather(T* out, const T* in) const {
		repeat(w.degree(), [&](auto j) {
			const T* const row = in + w.letters[j] * B;
			unrolled(B, [&](uint32_t i) { out[j * B + i] = row[i]; });
		});
	}

	// s <- s * exp(Sign z) for levels 1 to top
	template<int Sign, class Level>
	__device__ __forceinline__ void multiply_exp(T* s, const T* z, Level top) const {
		repeat(top, [&](auto i) {
			const auto level = top - i;
			unrolled(w.size(level), [&](uint32_t inner) {
				uint32_t prefix[Word::CAPACITY];
				repeat(level, [&](auto j) { prefix[level - 1 - j] = j == 0 ? inner : prefix[j == 0 ? 0 : level - j] / B; });
				T value = T(0);
				repeat(level, [&](auto j) {
					const uint32_t letter = j == 0 ? prefix[0] : prefix[j] - prefix[j == 0 ? 0 : j - 1] * B;
					const T increment = T(Sign) * reciprocal<T>(level - j) * z[j * B + letter];
					const T previous = s[w.offset(j + one) + prefix[j]];
					value = j == 0 ? increment + previous : fma(value, increment, previous);
				});
				s[w.offset(level) + inner] = value;
			});
		});
	}

	// Replaces the gradient of s * exp(z) by that of s, as the sum of its contractions with z^k / k!.
	__device__ __forceinline__ void pull_exp(T* grad, const T* z, T* buffer) const {
		repeat(w.degree() - one, [&](auto i) {
			const auto k = i + one;
			const T* const source = k == 1 ? grad : buffer;
			repeat(w.degree() - k, [&](auto j) {
				const auto level = j + one;
				unrolled(w.size(level), [&](uint32_t inner) {
					const T* const row = source + w.offset(level + one) + inner * B;
					T sum = T(0);
					unrolled(B, [&](uint32_t c) { sum = fma(row[c], z[level * B + c], sum); });
					buffer[w.offset(level) + inner] = reciprocal<T>(k) * sum;
				});
			});
			unrolled(w.offset(w.degree() - k + one), [&](uint32_t v) { grad[v] += buffer[v]; });
		});
	}

	// out = F, or its transpose, applied to tensor index j of x
	template<bool Transpose, class Level, class Position>
	__device__ __forceinline__ void apply(const T* f, const T* x, T* out, Level level, Position j) const {
		const uint32_t trail = w.size(level - j - one);
		unrolled(w.size(level), [&](uint32_t inner) {
			const uint32_t head = inner / trail, lead = head / B, i = head % B;
			const T* const fiber = x + lead * B * trail + inner % trail;
			T sum = T(0);
			unrolled(B, [&](uint32_t c) { sum = fma(f[Transpose ? c * B + i : i * B + c], fiber[c * trail], sum); });
			out[inner] = sum;
		});
	}

	// s = F s, or with the transpose of F
	template<bool Transpose>
	__device__ __forceinline__ void apply_decay(T* s, const T* f, T* buffer) const {
		repeat(w.degree(), [&](auto k) {
			const auto level = k + one;
			T* const x = s + w.offset(level);
			repeat(level, [&](auto j) { apply<Transpose>(f + j * Word::MATRIX, j % 2 ? buffer : x, j % 2 ? x : buffer, level, j); });
			if (level % 2) unrolled(w.size(level), [&](uint32_t i) { x[i] = buffer[i]; });
		});
	}
};

template<typename T>
__device__ __forceinline__ T* table_block(T* tables, const EwLayout& layout, uint64_t table, uint64_t block) {
	return tables + (table * layout.blocks() + block) * (1 + layout.substeps) * layout.matrix();
}

// Loads the matrices F of the positions of a block word.
template<typename T, int N, int B>
__device__ __forceinline__ void load_decay(T* out, const BlockWord<N, B>& w, const T* tables, const EwLayout& layout, uint64_t table) {
	repeat(w.degree(), [&](auto j) {
		const T* const f = table_block(tables, layout, table, w.letters[j]);
		unrolled(B * B, [&](uint32_t i) { out[j * B * B + i] = f[i]; });
	});
}

// The change of the clock over the segments begin to end, as far as the path has them.
template<typename T>
__device__ __forceinline__ T elapsed(const EwInputs<T>& in, uint64_t path, uint64_t begin, uint64_t end) {
	if (in.clock == nullptr) return in.input.time_scale * T(end - begin);
	const T* const clock = in.clock + path * in.layout.clock_stride;
	return clock[min(end, in.layout.steps)] - clock[min(begin, in.layout.steps)];
}

// The change of the clock for a table.
template<typename T>
__device__ __forceinline__ T clock_step(const EwInputs<T>& in, uint64_t offset, uint64_t table) {
	const uint64_t step = in.layout.table_step(table);
	return elapsed(in, offset + in.layout.table_path(table), step, step + 1);
}

// Calls single<b>() for a thread if b <= Max, or else team() for a CUDA block.
template<int Max, int B = 1, typename Single, typename Team>
void dispatch_block(uint32_t b, const Single& single, const Team& team) {
	if constexpr (B > Max) team();
	else if (b == B) single.template operator()<B>();
	else dispatch_block<Max, B + 1>(b, single, team);
}

inline unsigned int team_threads(uint64_t words) {
	return static_cast<unsigned int>(std::clamp<uint64_t>((words + 31) / 32 * 32, 32, 256));
}

// Whether one thread can carry the state of a block word.
constexpr bool fits_thread(uint64_t block, int degree) {
	return block <= MAX_THREAD_BLOCK && (block == 1 || level_offset(block, degree + 1) <= MAX_THREAD_STATE);
}

// Whether to compute signatures from a weighted path instead of block word by block word.
template<typename T>
bool uses_weighted_path(const EwInputs<T>& in) { return !in.rows.stream || !fits_thread(in.layout.block, in.degree); }

constexpr uint64_t FULL_DEVICE = uint64_t(1) << 17;  // threads that keep a device busy

// Into how many parts idle threads can split the work of `threads` threads, a power of two up to `limit`.
inline uint64_t split_parts(uint64_t threads, uint64_t limit) {
	uint64_t parts = 1;
	while (2 * parts * threads <= FULL_DEVICE && 2 * parts <= limit) parts *= 2;
	return parts;
}

// The logarithm of the number of spans to split `paths` paths into that are processed together.
template<typename T>
uint32_t choose_span_bits(const EwInputs<T>& in, uint64_t paths, bool backward) {
	const EwLayout& layout = in.layout;
	uint32_t bits = 0;
	if (in.rows.stream) {
		// The spans are taken twice, which needs idle threads and more than two spans
		if (layout.steps < 256) return 0;
		const uint64_t words = host_power(uses_weighted_path(in) ? layout.dimension : layout.blocks(), in.degree);
		if (checked_cuda_size_mul(paths, words, "CUDA ew_sig") >= FULL_DEVICE / 4) return 0;
		while ((uint64_t(128) << bits) <= layout.steps) ++bits;
	}
	else if (!backward) {
		while ((uint64_t(1) << 2 * bits) <= layout.steps && (uint64_t(2) << bits) <= layout.steps) ++bits;  // about 2 sqrt(steps) spans
		// The signatures of the spans should not be larger than the path
		while (bits > 0 && (in.rows.size << bits) > layout.steps * layout.substeps * layout.dimension) --bits;
	}
	return bits;
}

// Calls run<N, B>() for the size B of the blocks, where N is the degree or 0 for the shared kernel.
template<typename Run>
void dispatch_word(uint64_t block, int degree, const Run& run) {
	cuda_sig_stream::dispatch_degree(degree, [&]<int N>() {
		dispatch_block<MAX_THREAD_BLOCK>(static_cast<uint32_t>(block), [&]<int B>() {
			if constexpr (fits_thread(B, N)) run.template operator()<(N <= MAX_THREAD_DEGREE ? N : 0), B>();
		}, [] {});
	});
}

DeviceWorkspacePool<std::unique_ptr<CudaBatchWorkspace<std::byte>>>& ew_workspaces();

// Memory for one call, kept for the next one.
template<typename T>
class Workspace {
	using Pool = DeviceWorkspacePool<std::unique_ptr<CudaBatchWorkspace<std::byte>>>;
	Pool& pool_;
	std::lock_guard<decltype(Pool::mutex)> lock_;
	int device_;
	Pool::ScopedStreamLease lease_;
	T* data_;

	static int current_device() {
		int device = 0;
		CUDA_CHECK(cudaGetDevice(&device));
		return device;
	}

public:
	Workspace(size_t values, cudaStream_t stream) :
		pool_(ew_workspaces()), lock_(pool_.mutex), device_(current_device()), lease_(pool_, device_, stream),
		data_(reinterpret_cast<T*>(cuda_horner::acquire_sig_workspace_(
			pool_.devices[device_], checked_cuda_size_mul(values, sizeof(T), "CUDA ew_sig"), "CUDA ew_sig", lease_))) {}

	T* data() const { return data_; }
};

// Hands out parts of a workspace, or only adds up their sizes if there is none. Empty parts are null.
template<typename T>
struct Arena {
	T* next = nullptr;
	size_t used = 0;

	T* take(size_t rows, size_t columns = 1) {
		const size_t values = checked_cuda_size_mul(rows, columns, "CUDA ew_sig");
		used = checked_cuda_size_add(used, values, "CUDA ew_sig");
		return next == nullptr || values == 0 ? nullptr : std::exchange(next, next + values);
	}
};

constexpr size_t WORKSPACE_TARGET = size_t(1) << 28;

// How many items of `values` each to process at a time.
template<typename T>
uint64_t chunk_size(uint64_t items, size_t values, uint64_t least = 1) {
	const size_t bytes = std::max<size_t>(1, checked_cuda_size_mul(values, sizeof(T), "CUDA ew_sig"));
	return std::min({ items, std::max<uint64_t>(least, WORKSPACE_TARGET / bytes), CUDA_GRID_X_LIMIT });
}

// Splits `paths` into chunks for which Arrays(in, chunk, arena) fits the workspace, and calls
// run(arrays, offset, count) for each of them after setup(arrays). Also chooses the spans of `in`.
template<class Arrays, typename T, typename Setup, typename Run>
void for_each_chunk(EwInputs<T>& in, uint64_t paths, cudaStream_t stream, const Setup& setup, const Run& run) {
	auto size = [&](uint64_t count) {
		Arena<T> arena;
		Arrays(in, count, arena);
		return arena.used;
	};
	auto largest = [&] { return chunk_size<T>(paths, size(2) - size(1)); };  // without what all paths share
	in.span_bits = 0;
	in.span_bits = choose_span_bits(in, largest(), Arrays::BACKWARD);
	const uint64_t chunk = largest();
	const Workspace<T> workspace(size(chunk), stream);
	Arena<T> arena{ workspace.data() };
	const Arrays arrays(in, chunk, arena);
	setup(arrays);
	for (uint64_t offset = 0; offset < paths; offset += chunk) run(arrays, offset, std::min(paths - offset, chunk));
}

template<typename T>
void fill_zero(T* values, size_t count, cudaStream_t stream) {
	if (count != 0) CUDA_CHECK(cudaMemsetAsync(values, 0, count * sizeof(T), stream));
}

template<typename T>
void copy_values(const T* from, T* to, size_t count, cudaStream_t stream) {
	CUDA_CHECK(cudaMemcpyAsync(to, from, count * sizeof(T), cudaMemcpyDeviceToDevice, stream));
}

// Calls launch(first, blocks) until all CUDA blocks have run.
template<typename Launch>
void launch_blocks(uint64_t blocks, const Launch& launch, uint64_t chunk = CUDA_GRID_X_LIMIT) {
	for (uint64_t first = 0; first < blocks; first += chunk) launch(first, static_cast<unsigned int>(std::min(blocks - first, chunk)));
}

// Calls launch(first thread, blocks, threads per block) until all threads have run.
template<typename Launch>
void launch_threads(uint64_t threads, const Launch& launch) {
	const unsigned int block = threads <= 4096 ? 32 : 128;  // spread a few threads over the device
	launch_blocks((threads + block - 1) / block, [&](uint64_t first, unsigned int blocks) { launch(first * block, blocks, block); });
}

__device__ __forceinline__ uint64_t thread_index(uint64_t first) {
	return first + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

template<typename T>
__global__ void ew_scalar_term_ker(T* out, uint64_t stride, uint64_t first, uint64_t count) {
	const uint64_t index = thread_index(first);
	if (index < count) out[index * stride] = T(1);
}

// Writes the scalar terms of the signatures of `paths` paths, if they have one.
template<typename T>
void write_scalar_terms(T* out, const SignatureRows& rows, uint64_t paths, cudaStream_t stream) {
	if (rows.skip != 0) return;
	const uint64_t count = paths * rows.count();
	launch_threads(count, [&](uint64_t first, unsigned int grid, unsigned int threads) {
		ew_scalar_term_ker<T><<<grid, threads, 0, stream>>>(out, rows.width(), first, count);
	});
}

// Sums values over the lanes of a warp that have the same key.
struct WarpSum {
	uint32_t hops;  // 6 bits per round: the lane to add from, or 32 for none
	int rounds;
	bool last;      // whether this lane ends up with the sum

	__device__ __forceinline__ void init(uint64_t key) {
		const int lane = threadIdx.x & 31;
		int previous = 32;
		last = true;
		for (int shift = 31; shift > 0; --shift) {
			const int other = (lane - shift) & 31;
			if (__shfl_sync(0xffffffff, key, other) != key) continue;
			if (other < lane) previous = other;
			else last = false;
		}
		hops = 0;
		for (rounds = 0; __any_sync(0xffffffff, previous < 32); ++rounds) {
			hops |= static_cast<uint32_t>(previous) << (6 * rounds);
			const int next = __shfl_sync(0xffffffff, previous, previous & 31);
			previous = previous < 32 ? next : 32;
		}
		for (int r = rounds; r < 5; ++r) hops |= 32u << (6 * r);
	}

	template<typename T>
	__device__ __forceinline__ void step(T& value, int round) const {
		const uint32_t from = (hops >> (6 * round)) & 63;
		const T other = __shfl_sync(0xffffffff, value, from & 31);
		if (from < 32) value += other;
	}
};

// The matrix operations of ew_flow.h
template<typename T, int B>
struct ThreadFlowOps {
	__device__ __forceinline__ uint64_t size() const { return B * B; }

	template<typename F>
	__device__ __forceinline__ void each(const F& f) const { cuda_horner::static_for<B * B>([&]<int I>() { f(I); }); }

	template<typename F>
	__device__ __forceinline__ void diagonal(const F& f) const { cuda_horner::static_for<B>([&]<int I>() { f(I * (B + 1)); }); }

	__device__ __forceinline__ void mul(T* out, const T* x, const T* y) const {
		each([&](int i) {
			T sum = T(0);
			cuda_horner::static_for<B>([&]<int K>() { sum = fma(x[i / B * B + K], y[K * B + i % B], sum); });
			out[i] = sum;
		});
	}

	__device__ __forceinline__ void transpose(T* out, const T* x) const { each([&](int i) { out[i] = x[i % B * B + i / B]; }); }

	__device__ __forceinline__ T norm(const T* x) const {
		T result = T(0);
		cuda_horner::static_for<B>([&]<int I>() {
			T sum = T(0);
			cuda_horner::static_for<B>([&]<int K>() { sum += fabs(x[I * B + K]); });
			result = fmax(result, sum);
		});
		return result;
	}
};

template<typename T>
struct TeamFlowOps {
	ThreadTeam team;
	uint32_t b, width;
	T* tile;  // shared memory for `width` columns of a matrix
	T* rows;  // space for b values

	__device__ __forceinline__ uint64_t size() const { return static_cast<uint64_t>(b) * b; }

	template<typename F>
	__device__ __forceinline__ void each(const F& f) const { team.each(b * b, f); team.sync(); }

	template<typename F>
	__device__ __forceinline__ void diagonal(const F& f) const {
		team.each(b, [&](uint32_t i) { f(i * (b + 1)); });
		team.sync();
	}

	__device__ __forceinline__ void mul(T* out, const T* x, const T* y) const {
		for (uint32_t first = 0; first < b; first += width) {
			const uint32_t columns = min(width, b - first);
			team.each(b * columns, [&](uint32_t i) { tile[i] = y[i / columns * b + first + i % columns]; });
			team.sync();
			team.each(b * columns, [&](uint32_t i) {
				const uint32_t line = i / columns;
				const T* const row = x + line * b;
				const T* const column = tile + (i - line * columns);
				T sum = T(0);
#pragma unroll 4
				for (uint32_t k = 0; k < b; ++k) sum = fma(row[k], column[k * columns], sum);
				out[line * b + first + (i - line * columns)] = sum;
			});
			team.sync();
		}
	}

	__device__ __forceinline__ void transpose(T* out, const T* x) const { each([&](uint32_t i) { out[i] = x[i % b * b + i / b]; }); }

	__device__ __forceinline__ T norm(const T* x) const {
		team.each(b, [&](uint32_t i) {
			T sum = T(0);
			for (uint32_t k = 0; k < b; ++k) sum += fabs(x[i * b + k]);
			rows[i] = sum;
		});
		team.sync();
		T result = T(0);
		for (uint32_t i = 0; i < b; ++i) result = fmax(result, rows[i]);
		team.sync();
		return result;
	}
};

// Calls run(ops, table, block, scratch) for every block of every table. A thread or a CUDA block takes one.
template<typename T, int B, int Scratch, typename Run>
__global__ void ew_tables_thread_ker(uint64_t first, uint64_t count, uint32_t blocks, Run run) {
	const uint64_t index = thread_index(first);
	if (index >= count) return;
	T scratch[Scratch * B * B];
	run(ThreadFlowOps<T, B>{}, index / blocks, index % blocks, scratch);
}

// `scratch` is null if there is space for it in shared memory, besides `width` columns of a matrix.
template<typename T, int Scratch, typename Run>
__global__ void ew_tables_team_ker(uint64_t first, uint32_t blocks, uint32_t b, uint32_t width, size_t values, T* scratch, Run run) {
	extern __shared__ double shared[];
	T* const tile = reinterpret_cast<T*>(shared);
	T* const own = scratch == nullptr ? tile + static_cast<size_t>(b) * width : scratch + blockIdx.x * values;
	const uint64_t index = first + blockIdx.x;
	run(TeamFlowOps<T>{ { threadIdx.x, blockDim.x }, b, width, tile, own + Scratch * static_cast<size_t>(b) * b }, index / blocks, index % blocks, own);
}

// The memory of ew_tables_team_ker. If shared memory is too small, a limited number of blocks runs at a time.
template<typename T, int Scratch>
struct TableSpace {
	uint64_t teams;
	uint32_t width;
	size_t values;  // of scratch space per team
	size_t tile;

	TableSpace(const EwLayout& layout, uint64_t tables) : teams(tables * layout.blocks()), values(Scratch * layout.matrix() + layout.block) {
		const uint64_t columns = CUDA_BASE_DYNAMIC_SMEM / sizeof(T) / layout.block;
		if (columns == 0) throw std::invalid_argument("CUDA ew_sig: the decay blocks are too large");
		width = static_cast<uint32_t>(std::min(layout.block, columns < 32 ? columns : columns / 32 * 32));
		tile = width * layout.block;
	}

	bool shared() const { return (values + tile) * sizeof(T) <= CUDA_BASE_DYNAMIC_SMEM; }
	uint64_t chunk() const { return shared() ? CUDA_GRID_X_LIMIT : chunk_size<T>(teams, values, 64); }
	size_t workspace() const { return shared() ? 0 : chunk() * values; }
	size_t shared_bytes() const { return (tile + (shared() ? values : 0)) * sizeof(T); }
};

// Values of scratch space for launch_tables, in the forward pass or in both passes.
template<typename T>
size_t table_scratch(const EwLayout& layout, uint64_t tables, bool backward) {
	if (layout.block <= MAX_THREAD_TABLE_BLOCK) return 0;
	const size_t forward = TableSpace<T, ew_flow::FORWARD_SCRATCH>(layout, tables).workspace();
	return backward ? std::max(forward, TableSpace<T, ew_flow::BACKWARD_SCRATCH>(layout, tables).workspace()) : forward;
}

template<typename T, int Scratch, typename Run>
void launch_tables(const EwLayout& layout, uint64_t tables, T* scratch, const Run& run, cudaStream_t stream) {
	const uint32_t b = static_cast<uint32_t>(layout.block), blocks = static_cast<uint32_t>(layout.blocks());
	dispatch_block<MAX_THREAD_TABLE_BLOCK>(b, [&]<int B>() {
		const uint64_t count = tables * blocks;
		launch_threads(count, [&](uint64_t first, unsigned int grid, unsigned int threads) {
			ew_tables_thread_ker<T, B, Scratch><<<grid, threads, 0, stream>>>(first, count, blocks, run);
		});
	}, [&]() {
		const TableSpace<T, Scratch> space(layout, tables);
		launch_blocks(space.teams, [&](uint64_t first, unsigned int grid) {
			ew_tables_team_ker<T, Scratch><<<grid, team_threads(layout.matrix()), space.shared_bytes(), stream>>>(
				first, blocks, b, space.width, space.values, space.shared() ? nullptr : scratch, run);
		}, space.chunk());
	});
}

}  // namespace cuda_ew
