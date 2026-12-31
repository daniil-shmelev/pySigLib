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
#include <unordered_map>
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
	uint32_t letters[CAPACITY];
	uint64_t base[CAPACITY];     // position in a signature of the inner word 0 of each prefix
	uint64_t strides[CAPACITY];  // powers of the dimension
	int first_owned;

	__device__ __forceinline__ BlockWord(uint64_t word, const EwLayout& layout, int degree) :
		n(degree), first_owned(0)
	{
		const uint64_t blocks = layout.blocks();
		const uint64_t dim = layout.dimension;
		repeat(this->degree(), [&](auto i) {
			const int k = n - 1 - i;
			const uint64_t q = word / blocks;
			letters[k] = static_cast<uint32_t>(word - q * blocks);
			word = q;
			if (letters[k] != 0 && first_owned == 0) first_owned = k;
		});
		uint64_t position = 0, start = 1, stride = 1;
		repeat(this->degree(), [&](auto k) {
			strides[k] = stride;
			position = position * dim + static_cast<uint64_t>(letters[k]) * B;
			base[k] = start + position;
			stride *= dim;
			start += stride;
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
		else return static_cast<uint32_t>(word_count(B, level));
	}
	template<class Level>
	__device__ __forceinline__ uint32_t offset(Level level) const {
		if constexpr (!std::is_same_v<Level, int>) { constexpr uint32_t value = level_offset(B, Level{}); return value; }
		else return static_cast<uint32_t>(level_offset(B, level));
	}

	// Calls f(value, position in a signature) for the values of a prefix.
	template<class K, typename F>
	__device__ __forceinline__ void each_value(K k, const F& f) const {
		unrolled(size(k + one), [&](uint32_t i) {
			uint32_t inner = i;
			uint64_t position = base[k];
			repeat(k + one, [&](auto j) {
				position += (inner % B) * strides[j];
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

	// Factored depth-first Horner tree update for a fixed compile-time level L (L >= 1).
	// Computes s[L] <- s[L] + sum_{r=0}^{L-1} (s[r] * (Sign z_r)...(Sign z_{L-1}) / (L-r)!)
	// without allocating any temporary array and with O(B^L) FMAs instead of O(L * B^L).
	template<int Sign, int L, int Depth>
	__device__ __forceinline__ void multiply_exp_dfs(T* s, const T* z, T h_prev, uint32_t prefix_idx) const {
		if constexpr (Depth == 0) {
			constexpr T coeff = T(Sign) * (T(1) / T(L));
			if constexpr (L == 1) {
				unrolled(B, [&](uint32_t a) { s[a] = fma(coeff, z[a], s[a]); });
			}
			else {
				unrolled(B, [&](uint32_t a) {
					const T h = fma(coeff, z[a], s[a]);
					multiply_exp_dfs<Sign, L, 1>(s, z, h, a);
				});
			}
		}
		else if constexpr (Depth == L - 1) {
			constexpr uint32_t off = level_offset(B, L);
			const T h_scaled = T(Sign) * h_prev;
			const uint32_t base = off + prefix_idx * B;
			unrolled(B, [&](uint32_t a) {
				s[base + a] = fma(h_scaled, z[Depth * B + a], s[base + a]);
			});
		}
		else {
			constexpr uint32_t off = level_offset(B, Depth + 1);
			constexpr T scale = T(Sign) * (T(1) / T(L - Depth));
			const T h_scaled = h_prev * scale;
			const uint32_t base = off + prefix_idx * B;
			unrolled(B, [&](uint32_t a) {
				const T h = fma(h_scaled, z[Depth * B + a], s[base + a]);
				multiply_exp_dfs<Sign, L, Depth + 1>(s, z, h, prefix_idx * B + a);
			});
		}
	}

	// s <- s * exp(Sign z) for levels 1 to top
	template<int Sign, class Level>
	__device__ __forceinline__ void multiply_exp(T* s, const T* z, Level top) const {
		if constexpr (!std::is_same_v<Level, int>) {
			cuda_horner::static_for<Level{}>([&]<int I>() {
				constexpr int L = Level{} - I;
				multiply_exp_dfs<Sign, L, 0>(s, z, T(0), 0u);
			});
		}
		else {
			for (int i = 0; i < top; ++i) {
				const int level = top - i;
				const uint32_t lvl_sz = w.size(level);
				const uint32_t lvl_off = w.offset(level);
				for (uint32_t inner = 0; inner < lvl_sz; ++inner) {
					uint32_t prefix[Word::CAPACITY];
					uint32_t cur = inner;
					for (int j = level - 1; j >= 0; --j) { prefix[j] = cur; cur /= B; }
					T value = T(0);
					for (int j = 0; j < level; ++j) {
						const uint32_t letter = j == 0 ? prefix[0] : prefix[j] - prefix[j - 1] * B;
						const T increment = T(Sign) * reciprocal<T>(level - j) * z[j * B + letter];
						const T previous = s[w.offset(j + 1) + prefix[j]];
						value = j == 0 ? increment + previous : fma(value, increment, previous);
					}
					s[lvl_off + inner] = value;
				}
			}
		}
	}

	// Zero-buffer depth-first pull_exp for fixed compile-time level L >= 2 (replaces grad of s * exp(z) by that of s).
	template<int L, int Depth>
	__device__ __forceinline__ T pull_exp_dfs_level(T* grad, const T* z, uint32_t prefix_idx) const {
		if constexpr (Depth == 0) {
			unrolled(B, [&](uint32_t a) {
				const T dh = pull_exp_dfs_level<L, 1>(grad, z, a);
				grad[a] += dh;
			});
			return T(0);
		}
		else if constexpr (Depth == L - 1) {
			constexpr uint32_t off = level_offset(B, L);
			const uint32_t base = off + prefix_idx * B;
			T acc = T(0);
			unrolled(B, [&](uint32_t a) { acc = fma(grad[base + a], z[(L - 1) * B + a], acc); });
			return acc;
		}
		else {
			constexpr uint32_t off = level_offset(B, Depth + 1);
			constexpr T invR = T(1) / T(L - Depth);
			const uint32_t base = off + prefix_idx * B;
			T acc = T(0);
			unrolled(B, [&](uint32_t a) {
				const T dh = pull_exp_dfs_level<L, Depth + 1>(grad, z, prefix_idx * B + a);
				grad[base + a] += dh;
				acc = fma(dh * invR, z[Depth * B + a], acc);
			});
			return acc;
		}
	}

	// Zero-buffer exact analytic DFS Horner pullback for a fixed compile-time level L (L >= 1).
	// Given s_in (levels 1..L-1 before exp(z)) and adj (containing adj_out[L]), adds contributions to
	// adj[1..L-1] and z_grad[0..L-1]. Must be called in ASCENDING order L = 1, 2, ..., N.
	template<int L, int Depth>
	__device__ __forceinline__ T pull_horner_dfs_level(
		const T* s_in, const T* z, T* adj, T* z_grad, T h_prev, uint32_t prefix_idx
	) const {
		if constexpr (L == 1) {
			unrolled(B, [&](uint32_t a) { z_grad[a] += adj[a]; });
			return T(0);
		}
		else if constexpr (Depth == 0) {
			constexpr T invL = T(1) / T(L);
			unrolled(B, [&](uint32_t a) {
				const T h = fma(invL, z[a], s_in[a]);
				const T dh = pull_horner_dfs_level<L, 1>(s_in, z, adj, z_grad, h, a);
				adj[a] += dh;
				z_grad[a] = fma(invL, dh, z_grad[a]);
			});
			return T(0);
		}
		else if constexpr (Depth == L - 1) {
			constexpr uint32_t off = level_offset(B, L);
			const uint32_t base = off + prefix_idx * B;
			T dh_acc = T(0);
			unrolled(B, [&](uint32_t a) {
				const T g = adj[base + a];
				z_grad[(L - 1) * B + a] = fma(g, h_prev, z_grad[(L - 1) * B + a]);
				dh_acc = fma(g, z[(L - 1) * B + a], dh_acc);
			});
			return dh_acc;
		}
		else {
			constexpr uint32_t off = level_offset(B, Depth + 1);
			constexpr T invR = T(1) / T(L - Depth);
			const T h_scaled = h_prev * invR;
			const uint32_t base = off + prefix_idx * B;
			T dh_acc = T(0);
			unrolled(B, [&](uint32_t a) {
				const T zv = z[Depth * B + a];
				const T h = fma(h_scaled, zv, s_in[base + a]);
				const T dh = pull_horner_dfs_level<L, Depth + 1>(s_in, z, adj, z_grad, h, prefix_idx * B + a);
				adj[base + a] += dh;
				const T dh_scaled = dh * invR;
				z_grad[Depth * B + a] = fma(dh_scaled, h_prev, z_grad[Depth * B + a]);
				dh_acc = fma(dh_scaled, zv, dh_acc);
			});
			return dh_acc;
		}
	}

	// Exact analytic Horner pullback for s_out = s_in * exp(z) (compile-time N > 0, zero temporary buffer!).
	__device__ __forceinline__ void horner_block_pullback(const T* s_in, const T* z, T* adj, T* z_grad) const {
		static_assert(N > 0);
		cuda_horner::static_for<N>([&]<int I>() {
			pull_horner_dfs_level<I + 1, 0>(s_in, z, adj, z_grad, T(0), 0u);
		});
	}

	// Replaces the gradient of s * exp(z) by that of s. Zero temporary buffer for compile-time N > 0.
	__device__ __forceinline__ void pull_exp(T* grad, const T* z, T* buffer) const {
		if constexpr (N > 0) {
			if constexpr (N > 1) {
				cuda_horner::static_for<N - 1>([&]<int I>() {
					pull_exp_dfs_level<I + 2, 0>(grad, z, 0u);
				});
			}
		}
		else {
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

	// In-place F (or F^T) applied to tensor index j of x: uses only B registers instead of B^N.
	template<bool Transpose, class Level, class Position>
	__device__ __forceinline__ void apply_inplace(const T* f, T* x, Level level, Position j) const {
		if constexpr (B == 1) {
			const T fv = f[0];
			unrolled(w.size(level), [&](uint32_t idx) { x[idx] *= fv; });
		}
		else {
			const uint32_t trail = w.size(level - j - one);
			const uint32_t lead_cnt = w.size(j);
			unrolled(lead_cnt, [&](uint32_t lead) {
				unrolled(trail, [&](uint32_t t) {
					T* const fiber = x + lead * B * trail + t;
					T vals[B];
					unrolled(B, [&](uint32_t c) { vals[c] = fiber[c * trail]; });
					unrolled(B, [&](uint32_t i) {
						T sum = f[Transpose ? i : i * B] * vals[0];
						cuda_horner::static_for<B - 1>([&]<int Cm1>() {
							constexpr int c = Cm1 + 1;
							sum = fma(f[Transpose ? c * B + i : i * B + c], vals[c], sum);
						});
						fiber[i * trail] = sum;
					});
				});
			});
		}
	}

	// s = F s, or with the transpose of F (in-place; buffer argument kept for signature compatibility).
	template<bool Transpose>
	__device__ __forceinline__ void apply_decay(T* s, const T* f, T* = nullptr) const {
		repeat(w.degree(), [&](auto k) {
			const auto level = k + one;
			T* const x = s + w.offset(level);
			repeat(level, [&](auto j) { apply_inplace<Transpose>(f + j * Word::MATRIX, x, level, j); });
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

inline uint64_t device_sm_count() {
	static std::mutex mu;
	static std::unordered_map<int, uint64_t> cache;
	int dev = 0;
	CUDA_CHECK(cudaGetDevice(&dev));
	std::lock_guard lock(mu);
	const auto it = cache.find(dev);
	if (it != cache.end()) return it->second;
	int sms = 0;
	CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
	const uint64_t count = static_cast<uint64_t>(std::max(sms, 1));
	cache.emplace(dev, count);
	return count;
}

// Shared alignment-checked vectorized load/store helpers (safe for scalar_term=True).
template<int TC, typename T>
__device__ __forceinline__ void load_vec_(const T* src, T* dst, uint32_t valid = TC) {
	if constexpr (TC == 4 && std::is_same_v<T, float>) {
		if (valid >= 4u && (reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
			const float4 v = *reinterpret_cast<const float4*>(src);
			dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
			return;
		}
	}
	else if constexpr (TC == 2 && (std::is_same_v<T, float> || std::is_same_v<T, double>)) {
		constexpr uintptr_t align = std::is_same_v<T, float> ? 7u : 15u;
		if (valid >= 2u && (reinterpret_cast<uintptr_t>(src) & align) == 0) {
			using Vec2 = std::conditional_t<std::is_same_v<T, float>, float2, double2>;
			const Vec2 v = *reinterpret_cast<const Vec2*>(src);
			dst[0] = v.x; dst[1] = v.y;
			return;
		}
	}
	cuda_horner::static_for<TC>([&]<int I>() { dst[I] = (I < valid) ? src[I] : T(0); });
}

template<int TC, typename T>
__device__ __forceinline__ void load_add_vec_(const T* src, T* dst, uint32_t valid = TC) {
	T tmp[TC];
	load_vec_<TC>(src, tmp, valid);
	cuda_horner::static_for<TC>([&]<int I>() { dst[I] += tmp[I]; });
}

template<int TC, typename T>
__device__ __forceinline__ void store_vec_(T* dst, const T* src, uint32_t valid = TC) {
	if constexpr (TC == 4 && std::is_same_v<T, float>) {
		if (valid >= 4u && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0) {
			*reinterpret_cast<float4*>(dst) = make_float4(src[0], src[1], src[2], src[3]);
			return;
		}
	}
	else if constexpr (TC == 2 && (std::is_same_v<T, float> || std::is_same_v<T, double>)) {
		constexpr uintptr_t align = std::is_same_v<T, float> ? 7u : 15u;
		if (valid >= 2u && (reinterpret_cast<uintptr_t>(dst) & align) == 0) {
			using Vec2 = std::conditional_t<std::is_same_v<T, float>, float2, double2>;
			*reinterpret_cast<Vec2*>(dst) = Vec2{ src[0], src[1] };
			return;
		}
	}
	cuda_horner::static_for<TC>([&]<int I>() { if (I < valid) dst[I] = src[I]; });
}

// Prefix-tree trailing-letter tile decoder shared by collapsed B=1 and tiled window kernels.
template<int N, int TC>
struct TiledPrefix {
	uint32_t c_tiles, c0, valid;
	uint32_t l[N - 1], run_k[N - 1], per_k[N - 1];
	uint64_t pre_pos[N - 1], top_pos;
	int first_owned;
	bool pow2_dim, pow2_ct;

	__device__ __forceinline__ TiledPrefix(uint64_t lane, bool active, uint32_t dim) {
		c_tiles = (dim + TC - 1u) / TC;
		pow2_dim = (dim & (dim - 1u)) == 0u;
		pow2_ct = (c_tiles & (c_tiles - 1u)) == 0u;
		const uint32_t p = active ? static_cast<uint32_t>(lane / c_tiles) : 0u;
		const uint32_t ct = active ? static_cast<uint32_t>(lane - static_cast<uint64_t>(p) * c_tiles) : 0u;
		c0 = ct * TC;
		valid = (active && c0 < dim) ? min(static_cast<uint32_t>(TC), dim - c0) : 0u;
		uint32_t tmp = p;
		cuda_horner::static_for<N - 1>([&]<int I>() {
			constexpr int k = (N - 2) - I;
			const uint32_t q = tmp / dim;
			l[k] = tmp - q * dim;
			tmp = q;
		});
		first_owned = N - 1;
		if (ct == 0u) {
			first_owned = N - 2;
			for (int k = N - 2; k >= 1; --k) {
				if (l[k] == 0u) first_owned = k - 1;
				else break;
			}
		}
		uint64_t lvl_off = 0, stride = dim, idx = 0;
		cuda_horner::static_for<N - 1>([&]<int K>() {
			idx = idx * dim + l[K];
			pre_pos[K] = lvl_off + idx;
			lvl_off += stride;
			stride *= dim;
		});
		top_pos = lvl_off + idx * dim + c0;
		if (pow2_dim && pow2_ct) {
			uint32_t r = c_tiles;
			cuda_horner::static_for<N - 1>([&]<int I>() {
				constexpr int k = (N - 2) - I;
				run_k[k] = min(r, 32u);
				per_k[k] = r * dim;
				r *= dim;
			});
		}
	}
};

// Zero-atomic per-warp butterfly reduction (when warp_buf) or warp-reduced atomicAdd into dst_row[0..dim-1].
template<typename T, int N, int TC>
__device__ __forceinline__ void reduce_tiled_grads_(
	const TiledPrefix<N, TC>& tp, bool active, bool warp_buf, uint32_t lane_w,
	T* dst_row, const T* pre_g, const T* top_g
) {
	if (warp_buf || (tp.pow2_ct && tp.c_tiles <= 16u)) {
		cuda_horner::static_for<TC>([&]<int TIdx>() {
			T v = top_g[TIdx];
			for (uint32_t st = tp.c_tiles; st < 32u; st <<= 1) v += __shfl_down_sync(0xffffffff, v, st);
			if (active && lane_w < tp.c_tiles && TIdx < tp.valid) {
				if (warp_buf) dst_row[tp.c0 + TIdx] = v;
				else myAtomicAdd(dst_row + tp.c0 + TIdx, v);
			}
		});
		if (warp_buf) __syncwarp();
	}
	else if (active) {
		cuda_horner::static_for<TC>([&]<int TIdx>() { if (TIdx < tp.valid) myAtomicAdd(dst_row + tp.c0 + TIdx, top_g[TIdx]); });
	}
	if (warp_buf || (tp.pow2_dim && tp.pow2_ct)) {
		cuda_horner::static_for<N - 1>([&]<int K>() {
			T v = pre_g[K];
			const uint32_t rw = tp.run_k[K];
			for (uint32_t st = 1u; st < rw; st <<= 1) v += __shfl_down_sync(0xffffffff, v, st);
			for (uint32_t st = tp.per_k[K]; st < 32u; st <<= 1) v += __shfl_down_sync(0xffffffff, v, st);
			if (active && (lane_w & (rw - 1u)) == 0u && lane_w < tp.per_k[K]) {
				if (warp_buf) dst_row[tp.l[K]] += v;
				else myAtomicAdd(dst_row + tp.l[K], v);
			}
			if (warp_buf) __syncwarp();
		});
	}
	else if (active) {
		cuda_horner::static_for<N - 1>([&]<int K>() { myAtomicAdd(dst_row + tp.l[K], pre_g[K]); });
	}
}

// Pullback of horner_chain_eval_<T, K, L, false>(s, w):
// Forward: h[0] = s[0] + w[0]/L, h[i] = s[i] + h[i-1] * w[i] / (L - i), out = h[K-1].
template<typename T, int K, int L>
__device__ __forceinline__ void horner_chain_pullback_(
	const T* s, const T* w, T g_out, T* adj_s, T* dw
) {
	T h[K];
	h[0] = fma(w[0], T(1) / T(L), s[0]);
	cuda_horner::static_for<K - 1>([&]<int I>() {
		h[I + 1] = fma(h[I] * (T(1) / T(L - (I + 1))), w[I + 1], s[I + 1]);
	});
	T d = g_out;
	cuda_horner::static_for<K - 1>([&]<int RI>() {
		constexpr int i = (K - 1) - RI;
		adj_s[i] += d;
		const T ds = d * (T(1) / T(L - i));
		dw[i] = fma(ds, h[i - 1], dw[i]);
		d = ds * w[i];
	});
	adj_s[0] += d;
	dw[0] = fma(d, T(1) / T(L), dw[0]);
}

// Exact substep-collapsed direct kernels (B=1 uniform N=2..4; B=2 N=2 uniform streaming).
template<typename T>
bool uses_fast_forward(const EwInputs<T>& in) {
	const EwLayout& l = in.layout;
	if (l.step_tables != 0) return false;
	if (l.block == 1 && in.degree >= 2 && in.degree <= 4 && l.dimension <= 64 &&
		host_power(l.dimension, in.degree) <= (uint64_t(1) << 22)) {
		return in.rows.stream || ((2 * (in.rows.size - 1) + l.decay_size()) * sizeof(T) <= CUDA_BASE_DYNAMIC_SMEM);
	}
	if (in.rows.stream && l.block == 2 && in.degree == 2 && l.substeps <= 32 && l.dimension * sizeof(T) <= 16384) return true;
	return false;
}

template<typename T>
bool uses_fast_backward(const EwInputs<T>& in) {
	if (!in.rows.stream) return false;
	const EwLayout& l = in.layout;
	if (l.step_tables != 0) return false;
	if (l.block == 1 && in.degree >= 2 && in.degree <= 4 && l.dimension <= 64 &&
		host_power(l.dimension, in.degree) <= (uint64_t(1) << 22)) return true;
	if (l.block == 2 && in.degree == 2 && l.substeps <= 32 && 2 * l.dimension * sizeof(T) <= 16384) return true;
	return false;
}

// Into how many parts idle threads can split the work of `threads` threads, a power of two up to `limit`.
inline uint64_t split_parts(uint64_t threads, uint64_t limit) {
	uint64_t parts = 1;
	while (2 * parts * threads <= FULL_DEVICE && 2 * parts <= limit) parts *= 2;
	return parts;
}

// Estimate total warps launched per span for `paths` paths so span splitting targets real GPU occupancy.
template<typename T>
uint64_t estimate_base_warps(const EwInputs<T>& in, uint64_t paths, bool backward) {
	const EwLayout& l = in.layout;
	const bool fast = backward ? uses_fast_backward(in) : uses_fast_forward(in);
	const bool tiled_words = (fast && l.block == 1) || (!fast && uses_weighted_path(in) && in.degree >= 2 && in.degree <= 4);
	if (tiled_words) {
		const uint64_t P = host_power(l.dimension, in.degree - 1);
		const uint64_t tc = (l.dimension >= 4 && P * ((l.dimension + 3) / 4) >= 32) ? 4
			: ((l.dimension >= 2 && P * ((l.dimension + 1) / 2) >= 32) ? 2 : 1);
		const uint64_t lanes = P * ((l.dimension + tc - 1) / tc);
		return (checked_cuda_size_mul(paths, lanes, "CUDA ew_sig") + 31) / 32;
	}
	const uint64_t words = host_power((!fast && uses_weighted_path(in)) ? l.dimension : l.blocks(), in.degree);
	return (checked_cuda_size_mul(paths, words, "CUDA ew_sig") + 31) / 32;
}

// The logarithm of the number of spans to split `paths` paths into that are processed together.
template<typename T>
uint32_t choose_span_bits(const EwInputs<T>& in, uint64_t paths, bool backward) {
	const EwLayout& layout = in.layout;
	uint32_t bits = 0;
	const uint64_t sms = device_sm_count();
	if (in.rows.stream) {
		if (layout.steps < 128) return 0;
		const uint64_t base_warps = std::max<uint64_t>(1, estimate_base_warps(in, paths, backward));
		const bool b1_collapsed = layout.block == 1 && layout.step_tables == 0 && in.degree >= 2 && in.degree <= 4;
		// Splitting doubles compute (Pass 1 + Pass 2 + SpanScan), so only split when occupancy is genuinely low!
		const uint64_t min_warps = (backward ? 8 : (b1_collapsed ? 4 : 6)) * sms;
		const uint64_t target_warps = (backward ? (b1_collapsed ? 16 : 20) : (b1_collapsed ? 8 : 12)) * sms;
		const uint64_t min_span_steps = backward ? 32 : 64;
		if (base_warps < min_warps) {
			while ((base_warps << bits) < target_warps && (min_span_steps << bits) <= layout.steps && bits < 6) ++bits;
		}
		while (bits > 0 && (in.rows.size << bits) > layout.steps * std::max<uint64_t>(layout.substeps, 1) * layout.dimension * 4) --bits;
	}
	else if (!backward) {
		if (uses_fast_forward(in)) {
			if (layout.steps < 256) return 0;
			const uint64_t base_warps = std::max<uint64_t>(1, estimate_base_warps(in, paths, false));
			const uint64_t target_warps = 8 * sms;
			while ((base_warps << bits) < target_warps && (uint64_t(128) << bits) <= layout.steps && bits < 6) ++bits;
			return bits;
		}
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
