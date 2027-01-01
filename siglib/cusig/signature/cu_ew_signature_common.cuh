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
#include <utility>

// Split a word into the decay blocks of its letters, its block word, and the positions within the
// blocks, its inner word. The decay only mixes inner words and the exponentials only involve prefixes,
// so each block word evolves on its own. If its state is small, one thread takes a block word of degree N
// and carries the coefficients of all inner words of all its prefixes in registers: b + b^2 + ... + b^N
// values. See cu_ew_signature_fast.cu for the smallest blocks with a uniform clock, and
// cu_ew_signature_weighted.cu for larger blocks and otherwise for the last signature alone.
namespace cuda_ew {

using cuda_horner::power;
using cuda_horner::static_for;

// A level or a position that is known at compile time.
template<int V>
struct Const {
	__host__ __device__ constexpr operator int() const { return V; }
};
template<int A, int C> __host__ __device__ constexpr Const<A + C> operator+(Const<A>, Const<C>) { return {}; }
template<int A, int C> __host__ __device__ constexpr Const<A - C> operator-(Const<A>, Const<C>) { return {}; }

constexpr Const<1> one{};

// Calls f(0), ..., f(V - 1).
template<int V, typename F>
__device__ __forceinline__ void repeat(Const<V>, const F& f) { static_for<V>([&]<int I>() { f(Const<I>{}); }); }

constexpr int MAX_THREAD_BLOCK = 8;
constexpr int MAX_THREAD_TABLE_BLOCK = 4;
constexpr uint64_t MAX_THREAD_STATE = 128;
constexpr int MAX_FUSED_BLOCK = 4;
constexpr uint64_t MAX_FUSED_TABLE = MAX_FUSED_BLOCK * MAX_FUSED_BLOCK;
constexpr uint64_t MAX_SCAN_BLOCK = 32;
constexpr size_t FAST_CHUNK_BYTES = 24576;  // shared memory for the segments that are loaded together

// Values in levels 1 to level - 1.
__host__ __device__ constexpr uint64_t level_offset(uint64_t block, int level) {
	uint64_t result = 0;
	for (int k = 1; k < level; ++k) result += power(static_cast<int>(block), k);
	return result;
}

// Calls f(0), ..., f(count - 1) for a small number that is known at compile time.
template<typename F>
__device__ __forceinline__ void unrolled(uint32_t count, const F& f) {
#pragma unroll
	for (uint32_t i = 0; i < count; ++i) f(i);
}

// Splits the calls f(0), ..., f(count - 1) between the threads of a CUDA block.
template<typename F>
__device__ __forceinline__ void share(uint32_t count, const F& f) {
	for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) f(i);
}

// out += m x, or m^T x, for matrices of size B
template<int B, bool Transpose = false, typename T>
__device__ __forceinline__ void add_product(T* out, const T* m, const T* x) {
	static_for<B>([&]<int I>() {
		static_for<B>([&]<int J>() { out[I] = fma(m[Transpose ? J * B + I : I * B + J], x[J], out[I]); });
	});
}

// out += x y^T
template<int B, typename T>
__device__ __forceinline__ void add_outer(T* out, const T* x, const T* y) {
	static_for<B * B>([&]<int I>() { out[I] = fma(x[I / B], y[I % B], out[I]); });
}

// Returns cuda_horner::horner_chain_eval_<T, K, L>(s, pz), and adds its gradients to those of s and pz. `d` is the gradient of the result.
template<typename T, int K, int L>
__device__ __forceinline__ T horner_chain_pullback_(const T* s, const T* pz, T d, T* adj, T* pg) {
	T h[K];
	h[0] = fma(pz[0], T(1) / T(L), s[0]);
	static_for<K - 1>([&]<int I>() {
		h[I + 1] = fma(h[I] * (T(1) / T(L - (I + 1))), pz[I + 1], s[I + 1]);
	});
	static_for<K - 1>([&]<int Ri>() {
		constexpr int i = (K - 1) - Ri;
		adj[i] += d;
		d *= T(1) / T(L - i);
		pg[i] = fma(d, h[i - 1], pg[i]);
		d *= pz[i];
	});
	adj[0] += d;
	pg[0] = fma(d, T(1) / T(L), pg[0]);
	return h[K - 1];
}

// The prefixes of a block word. Prefix k has level k + 1 and is owned by the first block word that starts with it.
template<int N, int B>
struct BlockWord {
	static constexpr int MATRIX = B * B;
	uint32_t letters[N];
	uint64_t base[N];     // position in a signature of the inner word 0 of each prefix
	uint64_t strides[N];  // powers of the dimension
	int first_owned;

	__device__ __forceinline__ BlockWord(uint64_t word, const EwLayout& layout) : first_owned(0) {
		const uint64_t blocks = layout.blocks(), dim = layout.dimension;
		static_for<N>([&]<int I>() {
			constexpr int k = N - 1 - I;
			const uint64_t q = word / blocks;
			letters[k] = static_cast<uint32_t>(word - q * blocks);
			word = q;
			if (letters[k] != 0 && first_owned == 0) first_owned = k;
		});
		uint64_t position = 0, start = 1, stride = 1;
		static_for<N>([&]<int K>() {
			strides[K] = stride;
			position = position * dim + static_cast<uint64_t>(letters[K]) * B;
			base[K] = start + position;
			stride *= dim;
			start += stride;
		});
	}

	// Inner words of a level, and the values before it in the state.
	template<int V>
	__device__ __forceinline__ static constexpr uint32_t size(Const<V>) { constexpr uint32_t value = power(B, V); return value; }
	template<int V>
	__device__ __forceinline__ static constexpr uint32_t offset(Const<V>) { constexpr uint32_t value = level_offset(B, V); return value; }

	// Calls f(value, position in a signature) for the values of a prefix.
	template<int K, typename F>
	__device__ __forceinline__ void each_value(Const<K> k, const F& f) const {
		unrolled(size(k + one), [&](uint32_t i) {
			uint32_t inner = i;
			uint64_t position = base[k];
			static_for<K + 1>([&]<int J>() {
				position += (inner % B) * strides[J];
				inner /= B;
			});
			f(offset(k + one) + i, position);
		});
	}

	template<typename F>
	__device__ __forceinline__ void each_value(const F& f) const { repeat(Const<N>{}, [&](auto k) { each_value(k, f); }); }

	// The same for all prefixes that the word owns.
	template<typename F>
	__device__ __forceinline__ void each_owned(const F& f) const { repeat(Const<N>{}, [&](auto k) { if (k >= first_owned) each_value(k, f); }); }
};

// The operations on the state of a block word. Arrays with one entry per position of the word hold
// consecutive vectors.
template<typename T, int N, int B>
struct WordOps {
	using Word = BlockWord<N, B>;
	const Word& w;

	// Loads the part of a vector that belongs to each position.
	__device__ __forceinline__ void gather(T* out, const T* in) const {
		static_for<N * B>([&]<int I>() { out[I] = in[w.letters[I / B] * B + I % B]; });
	}

	// The value of a word of level L in s exp(z) is h_L, where h_0 = 1, s_k is the value of its first k letters and
	//     h_k = s_k + h_{k-1} z_k / (L - k + 1).
	// Words share the h_k of their common prefixes, so this goes through the tree of words: `h` is h_K of the prefix `word`.
	template<int Sign, int L, int K = 0>
	__device__ __forceinline__ void multiply_level(T* s, const T* z, T h = T(1), uint32_t word = 0) const {
		constexpr uint32_t offset = level_offset(B, K + 1);
		constexpr T scale = T(Sign) / T(L - K);
		const T scaled = scale * h;
		unrolled(B, [&](uint32_t c) {
			T& value = s[offset + word * B + c];
			const T next = fma(scaled, z[K * B + c], value);
			if constexpr (K + 1 == L) value = next;
			else multiply_level<Sign, L, K + 1>(s, z, next, word * B + c);
		});
	}

	// s = s exp(Sign z) for the levels 1 to Top. The higher levels come first because they use the old values of the lower ones.
	template<int Sign, int Top>
	__device__ __forceinline__ void multiply_exp(T* s, const T* z) const {
		static_for<Top>([&]<int I>() { multiply_level<Sign, Top - I>(s, z); });
	}

	// Returns the gradient of h_K, after adding those of s and z from the deeper recursion for level L.
	template<bool Increments, int L, int K = 0>
	__device__ __forceinline__ T pull_level(const T* s, const T* z, T* grad, T* z_grad, T h = T(1), uint32_t word = 0) const {
		constexpr uint32_t offset = level_offset(B, K + 1);
		constexpr T scale = T(1) / T(L - K);
		const T scaled = scale * h;
		T h_grad = T(0);
		unrolled(B, [&](uint32_t c) {
			const uint32_t i = offset + word * B + c;
			T g;  // of h_{K+1}
			if constexpr (K + 1 == L) g = grad[i];
			else {
				const T next = Increments ? fma(scaled, z[K * B + c], s[i]) : T(0);
				g = pull_level<Increments, L, K + 1>(s, z, grad, z_grad, next, word * B + c);
				grad[i] += g;
			}
			if constexpr (Increments) z_grad[K * B + c] = fma(g, scaled, z_grad[K * B + c]);
			h_grad = fma(g, z[K * B + c], h_grad);
		});
		return scale * h_grad;
	}

	// Replaces the gradient of s exp(z) by that of s. Also adds that of z if Increments, which needs the levels below N of s.
	template<bool Increments>
	__device__ __forceinline__ void pull_exp(const T* s, const T* z, T* grad, T* z_grad) const {
		static_for<N>([&]<int I>() { pull_level<Increments, I + 1>(s, z, grad, z_grad); });
	}

	// out = F, or its transpose, applied to tensor index j of x, which can be the same array
	template<bool Transpose, int Level, int J>
	__device__ __forceinline__ void apply(const T* f, const T* x, T* out, Const<Level> level, Const<J> j) const {
		const uint32_t trail = w.size(level - j - one);
		unrolled(w.size(j), [&](uint32_t lead) {
			unrolled(trail, [&](uint32_t t) {
				const uint32_t fiber = lead * B * trail + t;
				T values[B], sums[B] = {};
				static_for<B>([&]<int C>() { values[C] = x[fiber + C * trail]; });
				add_product<B, Transpose>(sums, f, values);
				static_for<B>([&]<int I>() { out[fiber + I * trail] = sums[I]; });
			});
		});
	}

	// s = F s, or with the transpose of F
	template<bool Transpose>
	__device__ __forceinline__ void apply_decay(T* s, const T* f) const {
		repeat(Const<N>{}, [&](auto k) {
			T* const x = s + w.offset(k + one);
			repeat(k + one, [&](auto j) { apply<Transpose>(f + j * Word::MATRIX, x, x, k + one, j); });
		});
	}

	// Replaces the gradient of F s by that of s. Adds the gradients of the matrices to `f_grad`.
	__device__ __forceinline__ void pull_decay(const T* s, const T* f, T* grad, T* f_grad) const {
		constexpr uint32_t TOP = power(B, N);
		T inputs[(N - 1) * TOP + 1];  // of each axis, except for the first one
		repeat(Const<N>{}, [&](auto k) {
			const auto level = k + one;
			T* const x = grad + w.offset(level);
			auto input = [&](int j) { return j == 0 ? s + w.offset(level) : inputs + (j - 1) * TOP; };
			repeat(k, [&](auto j) { apply<false>(f + j * Word::MATRIX, input(j), inputs + j * TOP, level, j); });
			repeat(level, [&](auto i) {
				const auto j = k - i;
				const T* const from = input(j);
				const uint32_t trail = w.size(i);
				unrolled(Word::MATRIX, [&](uint32_t v) {
					T& sum = f_grad[j * Word::MATRIX + v];
					unrolled(w.size(k), [&](uint32_t u) {
						const uint32_t lead = u / trail * B, t = u % trail;
						sum = fma(x[(lead + v / B) * trail + t], from[(lead + v % B) * trail + t], sum);
					});
				});
				apply<true>(f + j * Word::MATRIX, x, x, level, j);
			});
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
	static_for<N>([&]<int J>() {
		const T* const f = table_block(tables, layout, table, w.letters[J]);
		static_for<B * B>([&]<int I>() { out[J * B * B + I] = f[I]; });
	});
}

// The change of the clock over the segments begin to end, as far as the path has them.
template<typename T>
__device__ __forceinline__ T elapsed(const EwInputs<T>& in, uint64_t path, uint64_t begin, uint64_t end) {
	const uint64_t b = min(begin, in.layout.steps), e = min(end, in.layout.steps);
	if (in.clock == nullptr) return in.input.time_scale * T(e - b);
	const T* const clock = in.clock + path * in.layout.clock_stride;
	return clock[e] - clock[b];
}

// The change of the clock for a table.
template<typename T>
__device__ __forceinline__ T clock_step(const EwInputs<T>& in, uint64_t offset, uint64_t table) {
	const uint64_t step = in.layout.table_step(table);
	return elapsed(in, offset + in.layout.table_path(table), step, step + 1);
}

// Adds the gradients of the decay block at `position` and of the clock, whose entries `begin` and `end` are h apart, given
// those of the table from ew_flow::forward(). `clock_out` can be null.
template<typename T, class Ops>
__device__ __forceinline__ void pull_flow(
	const Ops& ops, const EwInputs<T>& in, uint64_t position, T h, uint64_t substeps, const T* table, T* table_grad, T* scratch,
	T* decay_out, T* clock_out, uint64_t begin, uint64_t end
) {
	const T* const decay = in.decay + position;
	const T scale = T(-1) / T(substeps);
	T h_grad = T(0);
	ew_flow::backward(ops, decay, h, substeps, table, table_grad, scratch, [&](uint64_t i, T value) {
		const uint64_t b = in.layout.block, entry = i % b * b + i / b;  // transposed
		myAtomicAdd(decay_out + position + entry, scale * h * value);
		h_grad = fma(scale * value, decay[entry], h_grad);
	});
	if (clock_out == nullptr) return;
	myAtomicAdd(clock_out + end, h_grad);
	myAtomicAdd(clock_out + begin, -h_grad);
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
	return block <= MAX_THREAD_BLOCK && level_offset(block, degree + 1) <= MAX_THREAD_STATE;
}

// Calls run<N, B>() for the degree N and the size B of the blocks.
template<typename Run>
void dispatch_word(uint64_t block, int degree, const Run& run) {
	cuda_sig_stream::dispatch_degree(degree, [&]<int N>() {
		dispatch_block<MAX_THREAD_BLOCK>(static_cast<uint32_t>(block), [&]<int B>() {
			if constexpr (fits_thread(B, N)) run.template operator()<N, B>();
		}, [] {});
	});
}

// Threads that differ only in the last letter of their word share most of their work. So a thread takes a tile of
// TC last letters together, as long as the words of a path still fill a warp.
constexpr int MAX_TILE = 4;

inline int tile_width(uint64_t dim, int degree) {
	const uint64_t prefixes = host_power(dim, degree - 1);
	for (int tile = MAX_TILE; tile > 1; tile /= 2)
		if (dim >= static_cast<uint64_t>(tile) && prefixes * ((dim + tile - 1) / tile) >= 32) return tile;
	return 1;
}

// The tiles of words of a degree.
inline uint64_t tile_count(uint64_t dim, int degree, int tile) {
	return checked_cuda_size_mul(host_power(dim, degree - 1), (dim + tile - 1) / tile, "CUDA ew_sig");
}

// The words of degree N with the same first N - 1 letters and a last letter in the same tile. Its state has the N - 1
// prefixes first, followed by TC words. Positions in a signature count the scalar term.
template<int N, int TC>
struct TileWord {
	static constexpr int VALUES = N - 1 + TC;
	cuda_sig_stream::WordPrefixes<(N > 1 ? N - 1 : 1)> prefixes;
	uint32_t first;   // letter of the tile
	uint32_t width;   // letters of the tile that exist
	uint64_t top;     // position of the first word

	__device__ __forceinline__ TileWord(uint64_t index, uint64_t dim) {
		const uint64_t tiles = (dim + TC - 1) / TC, prefix = index / tiles, tile = index - prefix * tiles;
		prefixes.init(prefix, dim, 1);
		if (tile != 0) prefixes.first_owned = N - 1;
		first = static_cast<uint32_t>(tile * TC);
		width = min(static_cast<uint32_t>(TC), static_cast<uint32_t>(dim) - first);
		top = 1 + first + (N > 1 ? prefixes.index[N > 1 ? N - 2 : 0] * dim : 0);
	}

	// For the sums over a warp: value i belongs to sum key_of(i), and two threads have the same last letters for the values
	// of sum k if their key(k) is the same. The words of a tile share a sum.
	__device__ __forceinline__ static constexpr int key_of(int value) { return value < N - 1 ? value : N - 1; }
	__device__ __forceinline__ uint32_t key(int k) const { return k < N - 1 ? static_cast<uint32_t>(prefixes.letters[k]) : first; }

	// Calls f(value, letter) for the last letter of every value.
	template<typename F>
	__device__ __forceinline__ void each_letter(const F& f) const {
		static_for<N - 1>([&]<int K>() { f(K, static_cast<uint32_t>(prefixes.letters[K])); });
		static_for<TC>([&]<int I>() { if (I < width) f(N - 1 + I, first + I); });
	}

	// Calls f(value, position in a signature) for all values, or those that the tile owns.
	template<typename F>
	__device__ __forceinline__ void each_value(const F& f, int first_prefix = 0) const {
		static_for<N - 1>([&]<int K>() { if (K >= first_prefix) f(K, prefixes.index[K]); });
		static_for<TC>([&]<int I>() { if (I < width) f(N - 1 + I, top + I); });
	}
	template<typename F>
	__device__ __forceinline__ void each_owned(const F& f) const { each_value(f, prefixes.first_owned); }
};

// Shared memory to go through the spans of a path, see cu_ew_signature_spans.cuh.
template<typename T>
size_t span_scan_bytes(const EwInputs<T>& in) {
	return (in.degree + 2) * sizeof(uint64_t) + (2 * in.rows.size + in.layout.decay_size()) * sizeof(T);
}

// The measured cost of a span on that way, in the units of choose_span_bits().
template<typename T>
uint64_t span_scan_cost(const EwInputs<T>& in) { return 300 + in.rows.size * (8 + in.layout.block) / 16; }

// Whether to go that way, which is best for small signatures. A tree joins the spans of others.
template<typename T>
bool scans_spans(const EwInputs<T>& in) {
	return in.layout.block <= MAX_SCAN_BLOCK && span_scan_cost(in) <= 1500 && span_scan_bytes(in) <= CUDA_BASE_DYNAMIC_SMEM;
}

// Whether the kernels of cu_ew_signature_fast.cu apply.
template<typename T>
bool uses_fast(const EwInputs<T>& in, bool backward) {
	const EwLayout& layout = in.layout;
	const bool diagonal = layout.block == 1 && in.degree >= 2 && in.degree <= 4, pairs = layout.block == 2 && in.degree == 2;
	if (layout.step_tables != 0 || !(diagonal || pairs) || 2 * layout.dimension * sizeof(T) > FAST_CHUNK_BYTES) return false;
	return in.rows.stream || (diagonal && !backward);
}

// Whether to compute signatures from a weighted path, see cu_ew_signature_weighted.cu. If neither this nor uses_fast()
// holds, a thread takes a block word.
template<typename T>
bool uses_weighted_path(const EwInputs<T>& in, bool backward) {
	return !uses_fast(in, backward) && (!in.rows.stream || !fits_thread(in.layout.block, in.degree));
}

// Whether the weighting reads the path instead of the increments W_m dX. Then every thread computes the whole vector
// W_m dX of a block, which only pays off for a few values.
template<typename T>
bool fuses_weighting(const EwInputs<T>& in) {
	return !in.rows.stream && in.layout.step_tables == 0 && in.layout.matrix() * in.layout.substeps <= MAX_FUSED_TABLE;
}

// Threads that keep a device busy
constexpr uint64_t FULL_DEVICE = uint64_t(1) << 17;

// Into how many parts idle threads can split the work of `threads` threads, a power of two up to `limit`.
inline uint64_t split_parts(uint64_t threads, uint64_t limit, uint64_t most = FULL_DEVICE) {
	uint64_t parts = 1;
	while (2 * parts * threads <= most && 2 * parts <= limit) parts *= 2;
	return parts;
}

inline int current_device() {
	int device = 0;
	CUDA_CHECK(cudaGetDevice(&device));
	return device;
}

// The logarithm of the number of spans to split `paths` paths into that are processed together.
template<typename T>
uint32_t choose_span_bits(const EwInputs<T>& in, uint64_t paths, bool backward) {
	const EwLayout& layout = in.layout;
	const uint64_t steps = layout.steps;
	const bool fast = uses_fast(in, backward), weighted = uses_weighted_path(in, backward);
	uint32_t bits = 0;
	if (weighted && !in.rows.stream) {
		if (backward) return 0;
		while ((uint64_t(1) << 2 * bits) <= steps && (uint64_t(2) << bits) <= steps) ++bits;  // about 2 sqrt(steps) spans
		// The signatures of the spans should not be larger than the path
		while (bits > 0 && (in.rows.size << bits) > steps * layout.substeps * layout.dimension) --bits;
		return bits;
	}
	const bool tiled = weighted || (fast && layout.block == 1);
	const int tile = weighted ? MAX_TILE : tile_width(layout.dimension, in.degree);
	const uint64_t threads = tiled ? tile_count(layout.dimension, in.degree, tile) : host_power(layout.blocks(), in.degree);
	const uint64_t values = tiled ? in.degree - 1 + tile : level_offset(layout.block, in.degree + 1);  // per thread
	int processors = 0;
	CUDA_CHECK(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, current_device()));
	// More threads only help while there are idle processors. The fast kernels keep them busy with fewer warps.
	const uint64_t warps = (checked_cuda_size_mul(paths, threads, "CUDA ew_sig") + 31) / 32;
	if (in.rows.stream && warps > 8 * static_cast<uint64_t>(processors)) return 0;
	const uint64_t busy = !in.rows.stream ? 32 : backward ? 16 : 8;  // warps per processor
	const uint64_t most = fast ? busy * static_cast<uint64_t>(processors) / warps : 64;
	// Measured costs of all segments, which a stream goes through twice, and of a span. The time is work / spans + join * spans / 2.
	const uint64_t work = steps * (fast ? 1 : layout.substeps) * (25 + values) * (backward ? 5 : 1) * (in.rows.stream ? 2 : 1);
	const uint64_t join = scans_spans(in) ? span_scan_cost(in) : 200 + in.rows.size * paths / 8;
	while (bits < 6 && (uint64_t(2) << bits) <= most && (uint64_t(16) << bits) <= steps && (join << 2 * (bits + 1)) <= work) ++bits;
	return in.rows.stream && bits < 2 ? 0 : bits;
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

// Several such sums that advance together, because each round waits for the last one.
template<int COUNT>
struct WarpSums {
	WarpSum sums[COUNT];
	int rounds = 0;

	// `key(i)` is the key of sum i.
	template<typename F>
	__device__ __forceinline__ void init(const F& key) {
		static_for<COUNT>([&]<int I>() {
			sums[I].init(key(I));
			rounds = max(rounds, sums[I].rounds);
		});
	}

	// Adds up `values`, where value i belongs to sum of(i). Then the lanes with sums[of(i)].last have the result.
	template<int VALUES, typename T, typename F>
	__device__ __forceinline__ void reduce(T* values, const F& of) const {
		for (int r = 0; r < rounds; ++r) static_for<VALUES>([&]<int I>() { sums[of(I)].step(values[I], r); });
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
	uint32_t b, width;
	T* tile;  // shared memory for `width` columns of a matrix
	T* rows;  // space for b values

	__device__ __forceinline__ uint64_t size() const { return static_cast<uint64_t>(b) * b; }

	template<typename F>
	__device__ __forceinline__ void each(const F& f) const { share(b * b, f); __syncthreads(); }

	template<typename F>
	__device__ __forceinline__ void diagonal(const F& f) const {
		share(b, [&](uint32_t i) { f(i * (b + 1)); });
		__syncthreads();
	}

	__device__ __forceinline__ void mul(T* out, const T* x, const T* y) const {
		for (uint32_t first = 0; first < b; first += width) {
			const uint32_t columns = min(width, b - first);
			share(b * columns, [&](uint32_t i) { tile[i] = y[i / columns * b + first + i % columns]; });
			__syncthreads();
			share(b * columns, [&](uint32_t i) {
				const uint32_t line = i / columns;
				const T* const row = x + line * b;
				const T* const column = tile + (i - line * columns);
				T sum = T(0);
#pragma unroll 4
				for (uint32_t k = 0; k < b; ++k) sum = fma(row[k], column[k * columns], sum);
				out[line * b + first + (i - line * columns)] = sum;
			});
			__syncthreads();
		}
	}

	__device__ __forceinline__ void transpose(T* out, const T* x) const { each([&](uint32_t i) { out[i] = x[i % b * b + i / b]; }); }

	__device__ __forceinline__ T norm(const T* x) const {
		share(b, [&](uint32_t i) {
			T sum = T(0);
			for (uint32_t k = 0; k < b; ++k) sum += fabs(x[i * b + k]);
			rows[i] = sum;
		});
		__syncthreads();
		T result = T(0);
		for (uint32_t i = 0; i < b; ++i) result = fmax(result, rows[i]);
		__syncthreads();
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
	run(TeamFlowOps<T>{ b, width, tile, own + Scratch * static_cast<size_t>(b) * b }, index / blocks, index % blocks, own);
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
