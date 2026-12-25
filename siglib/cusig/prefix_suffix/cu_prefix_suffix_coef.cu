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

#include "signature/cu_sig_coef.h"
#include "common/cu_runtime_utils.h"
#include "common/cu_utils.h"
#include "common/cu_atomic.h"
#include "common/cu_macros.h"
#include "word_coefficient.h"
#include <memory>

namespace {
namespace pc = word_coefficient;
using WordPacket = SigCoefWordPacket;
constexpr unsigned scan_threads = 128;

struct ScanShape {
	uint64_t words, dimension, aug_dim, length, width, segments;
	bool prefixes, time_aug, lead_lag, terminal_seeds;
};

struct FreeScratch {
	cudaStream_t stream;
	bool ordered = true;
	void operator()(void* ptr) const {
		if (ordered) (void)cudaFreeAsync(ptr, stream);
		else (void)cudaFree(ptr);
	}
};

template<class T>
__device__ __forceinline__ T sample_point(const T* x, uint64_t idx, unsigned c, const ScanShape& s, T dt) {
	if (!s.time_aug && !s.lead_lag) return x[idx * s.dimension + c];
	if (s.time_aug && c == s.aug_dim - 1) return T(idx) * dt;
	const uint64_t row = s.lead_lag ? (idx >> 1) + ((idx & 1u) && c >= s.dimension) : idx;
	return x[row * s.dimension + (s.lead_lag && c >= s.dimension ? c - s.dimension : c)];
}

template<bool Reverse, unsigned FixedWarps = 0, class T>
__device__ __forceinline__ T block_midpoint(T z, T& carry, T* totals) {
	const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
	T sum = z;
	#pragma unroll
	for (unsigned s = 1; s < 32; s *= 2) {
		const T v = Reverse ? __shfl_down_sync(0xffffffff, sum, s) : __shfl_up_sync(0xffffffff, sum, s);
		if (Reverse ? lane + s < 32 : lane >= s) sum += v;
	}
	if (lane == (Reverse ? 0 : 31)) totals[warp] = sum;
	__syncthreads();
	if constexpr (FixedWarps == 0) {
		const unsigned nwarps = blockDim.x >> 5;
		if (nwarps <= 4) {
			T before = carry;
			for (unsigned w = Reverse ? warp + 1 : 0; w < (Reverse ? nwarps : warp); ++w) before += totals[w];
			return before + (sum - T(.5) * z);
		}
		T blk = lane < nwarps ? totals[lane] : T(0);
		#pragma unroll
		for (unsigned s = 1; s < 16; s *= 2) {
			const T v = Reverse ? __shfl_down_sync(0xffffffff, blk, s) : __shfl_up_sync(0xffffffff, blk, s);
			if (Reverse ? lane + s < 16 : lane >= s) blk += v;
		}
		const unsigned src_lane = Reverse ? (warp + 1 < nwarps ? warp + 1 : 0) : (warp > 0 ? warp - 1 : 0);
		const T sh_blk = __shfl_sync(0xffffffff, blk, src_lane);
		return carry + ((Reverse ? warp + 1 < nwarps : warp > 0) ? sh_blk : T(0)) + (sum - T(.5) * z);
	} else {
		const T previous = Reverse ? __shfl_down_sync(0xffffffff, sum, 1) : __shfl_up_sync(0xffffffff, sum, 1);
		T block = lane < FixedWarps ? totals[lane] : T(0);
		#pragma unroll
		for (unsigned s = 1; s < FixedWarps; s *= 2) {
			const T v = Reverse ? __shfl_down_sync(0xffffffff, block, s) : __shfl_up_sync(0xffffffff, block, s);
			if (Reverse ? lane + s < FixedWarps : lane >= s) block += v;
		}
		const T w = __shfl_sync(0xffffffff, block, (warp + (Reverse ? 1 : FixedWarps - 1)) & (FixedWarps - 1));
		const T before = carry + (warp == (Reverse ? FixedWarps - 1 : 0) ? T(0) : w)
			+ (lane == (Reverse ? 31 : 0) ? T(0) : previous);
		carry += __shfl_sync(0xffffffff, block, Reverse ? 0 : FixedWarps - 1);
		__syncthreads();
		return before + T(.5) * z;
	}
}

template<class T>
__device__ __forceinline__ T block_reduce_sum(T value, T* totals) {
	const unsigned lane = threadIdx.x & 31u, nwarps = blockDim.x >> 5;
	#pragma unroll
	for (unsigned k = 16; k; k >>= 1) value += __shfl_down_sync(0xffffffff, value, k);
	if (!lane) totals[threadIdx.x >> 5] = value;
	__syncthreads();
	value = lane < nwarps ? totals[lane] : T(0);
	#pragma unroll
	for (unsigned k = 16; k; k >>= 1) value += __shfl_down_sync(0xffffffff, value, k);
	__syncthreads();
	return value;
}

template<int Degree>
constexpr __host__ __device__ int modes(int level) {
	return 1 + (level < Degree - 1 - level ? level : Degree - 1 - level);
}

template<int Count, int Previous, bool Dual, class T>
__device__ __forceinline__ void update_moments(T* moment, T mid, T v) {
	T lo = moment[0];
	if constexpr (Previous > 1) moment[0] = mid - (T(Dual ? 1 : 1. / 12.) * moment[1]) * v;
	else moment[0] = mid;
	#pragma unroll
	for (int r = 1; r < Count; ++r) {
		const T old = moment[r], hi = r + 1 < Previous ? moment[r + 1] : T(0);
		if constexpr (Dual) moment[r] = (lo * (T(1) / T((4 * r - 2) * (4 * r + 2))) - hi) * v;
		else moment[r] = (lo - hi * (T(1) / T((4 * r + 2) * (4 * r + 6)))) * v;
		lo = old;
	}
}

template<int Count, int Previous, bool Dual, unsigned FixedWarps = scan_threads / 32, class T>
__device__ __forceinline__ void integrate(T* moment, T v, T& carry, T* totals) {
	update_moments<Count, Previous, Dual>(moment, block_midpoint<Dual, FixedWarps>(v * moment[0], carry, totals), v);
}

template<int D, int J, int Offset, int Stop, bool Save, bool Last, class T>
__device__ __forceinline__ void prefix_rows(T* moment, const T* dx, T* carry, T* tape, T* totals) {
	constexpr int count = modes<D>(J);
	if constexpr (Save) {
		#pragma unroll
		for (int r = 0; r < count; ++r) tape[Offset + r] = r % 2 ? -moment[r] : moment[r];
	}
	if constexpr (J < Stop) {
		integrate<modes<D>(J + 1), count, false>(moment, dx[J], carry[J + 1], totals);
		prefix_rows<D, J + 1, Offset + count, Stop, Save, Last>(moment, dx, carry, tape, totals);
	} else if constexpr (Last) integrate<1, count, false>(moment, dx[J], carry[D], totals);
}

template<int D, int J, int End, int Stop, bool Backward, class T>
__device__ __forceinline__ void suffix_rows(T* moment, const T* dx, T* carry, const T* tape, T* grad, T* totals) {
	constexpr int count = modes<D>(J - 1);
	if constexpr (Backward) {
		T value = tape[End - count] * moment[0];
		#pragma unroll
		for (int r = 1; r < count; ++r) value += tape[End - count + r] * moment[r];
		grad[J - 1] = value;
	}
	if constexpr (J - 1 > Stop) {
		integrate<modes<D>(J - 2), count, true>(moment, dx[J - 1], carry[J - 1], totals);
		suffix_rows<D, J - 1, End - count, Stop, Backward>(moment, dx, carry, tape, grad, totals);
	}
}

template<class T, int D>
__device__ __forceinline__ void load_tile_increments(const T* x, uint64_t i, const unsigned (&channels)[D], T (&dx)[D],
	const ScanShape& s, T dt, bool& valid) {
	#pragma unroll
	for (int j = 0; j < D; ++j) {
		const T v = i < s.segments ? sample_point(x, i + 1, channels[j], s, dt) - sample_point(x, i, channels[j], s, dt) : T(0);
		dx[j] = v;
		const T mag = abs(v);
		valid = valid && mag <= T(65536) && (v == 0 || mag >= T(1e-20));
	}
}

// 1. Tiled long-path kernel (D >= 2; closed-form J=0 & J=D-1 skips 2 scans/tile + 1 checkpoint col).
template<class T, int D, bool Backward, bool Paired>
__global__ void tile_word(const T* path, T* out, const T* coefs, const T* seeds, const WordPacket packet,
	ScanShape s, T dt, uint64_t offset, T* external, int* retry) {
	constexpr int centre = (D - 1) / 2, size = ((D + 1) / 2) * ((D + 2) / 2);
	constexpr int check_hi = Backward ? D - 1 : Paired ? centre : 0;
	constexpr int check_cols = check_hi > 1 ? check_hi - 1 : 0;
	__shared__ T totals[scan_threads / 32], edges[Backward ? scan_threads / 32 : 1][Backward ? D : 1];
	extern __shared__ double tile_storage[];
	const uint64_t tiles = (s.segments - 1) / scan_threads + 1;
	const uint64_t job = offset + blockIdx.x, sample = job / s.words, w = job % s.words;
	const uint64_t pos = sample * s.width + packet.output(w);
	T* checkpoints = external ? external + uint64_t(blockIdx.x) * (tiles - 1) * check_cols : reinterpret_cast<T*>(tile_storage);
	const T* x = path + sample * s.length * s.dimension;
	unsigned channel[D];
	bool valid = true;
	T primal[D + 1] = {}, dual[D + 1] = {}, next[Backward ? D : 1] = {}, invfact = 1, sum = 0;
	#pragma unroll
	for (int j = 0; j < D; ++j) {
		channel[j] = unsigned(packet.channel(w, D, j));
		if constexpr (Backward) {
			const T seed = s.terminal_seeds ? (j + 1 == D ? seeds[pos] : T(0)) : seeds[pos + j];
			dual[j + 1] = seed;
			invfact /= T(j + 1);
			valid = valid && (!coefs || isfinite(coefs[pos + j])) && isfinite(seed) &&
				!pc::ScalarOps<T>::tiny(seed, seed * invfact);
		}
	}
	const T start0 = sample_point(x, 0, channel[0], s, dt);
	const T end_last = sample_point(x, s.segments, channel[D - 1], s, dt);
	valid = valid && isfinite(start0) && isfinite(end_last);
	if constexpr (!Backward && !Paired) primal[1] = sample_point(x, s.segments, channel[0], s, dt) - start0;

	if constexpr (check_cols > 0) {
		for (uint64_t block = 0; block + 1 < tiles; ++block) {
			const uint64_t i = block * scan_threads + threadIdx.x;
			T dx[D], moment[(D + 1) / 2 + 1] = {};
			load_tile_increments(x, i, channel, dx, s, dt, valid);
			moment[0] = (sample_point(x, i < s.segments ? i : s.segments, channel[0], s, dt) - start0) + T(.5) * dx[0];
			if constexpr (modes<D>(1) > 1) moment[1] = dx[0];
			prefix_rows<D, 1, 1, check_hi, false, false>(moment, dx, primal, static_cast<T*>(nullptr), totals);
			if (!threadIdx.x) {
				#pragma unroll
				for (int j = 2; j <= check_hi; ++j) checkpoints[block * check_cols + j - 2] = primal[j];
			}
		}
		__syncthreads();
	}

	if constexpr (Paired) dual[D] = T(1);
	for (uint64_t t = 0; t < tiles; ++t) {
		const uint64_t block = (Backward || Paired) ? tiles - 1 - t : t, i = block * scan_threads + threadIdx.x;
		T dx[D], moment[(D + 1) / 2 + 1] = {}, tape[Backward ? size : 1];
		load_tile_increments(x, i, channel, dx, s, dt, valid);
		if constexpr (check_cols > 0) {
			#pragma unroll
			for (int j = 2; j <= check_hi; ++j) primal[j] = block ? checkpoints[(block - 1) * check_cols + j - 2] : T(0);
		}
		if constexpr (Paired && D == 2) {
			sum += dx[0] * ((end_last - sample_point(x, i < s.segments ? i + 1 : s.segments, channel[1], s, dt)) + T(.5) * dx[1]);
		} else {
			if constexpr (Backward) tape[0] = T(1);
			moment[0] = (sample_point(x, i < s.segments ? i : s.segments, channel[0], s, dt) - start0) + T(.5) * dx[0];
			if constexpr (modes<D>(1) > 1) moment[1] = dx[0];
			prefix_rows<D, 1, 1, Paired ? centre : D - 1, Backward, !Backward && !Paired>(moment, dx, primal, tape, totals);
			if constexpr (Paired) {
				T q[(D + 1) / 2 + 1] = {};
				q[0] = (end_last - sample_point(x, i < s.segments ? i + 1 : s.segments, channel[D - 1], s, dt)) + T(.5) * dx[D - 1];
				if constexpr (modes<D>(D - 2) > 1) q[1] = T(1. / 12.) * dx[D - 1];
				if constexpr (D > 3)
					suffix_rows<D, D - 1, 0, centre, false>(q, dx, dual, static_cast<const T*>(nullptr), static_cast<T*>(nullptr), totals);
				T dot = moment[0] * q[0];
				#pragma unroll
				for (int r = 1; r <= centre; ++r) dot += (r % 2 ? -moment[r] : moment[r]) * q[r];
				sum += dx[centre] * dot;
			} else if constexpr (Backward) {
				const T terminal = dual[D];
				T grad[D];
				grad[D - 1] = tape[size - 1] * terminal;
				const T rm = (end_last - sample_point(x, i < s.segments ? i + 1 : s.segments, channel[D - 1], s, dt)) + T(.5) * dx[D - 1];
				moment[0] = dual[D - 1] + terminal * rm;
				if constexpr (modes<D>(D - 2) > 1) moment[1] = T(1. / 12.) * terminal * dx[D - 1];
				suffix_rows<D, D - 1, size - 1, 0, true>(moment, dx, dual, tape, grad, totals);
				const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
				if (!lane) {
					#pragma unroll
					for (int j = 0; j < D; ++j) edges[warp][j] = grad[j];
				}
				__syncthreads();
				T* out_sample = out + sample * s.length * s.dimension;
				if (!i) {
					#pragma unroll
					for (int j = 0; j < D; ++j) {
						const unsigned c = channel[j];
						if (s.time_aug && c == s.aug_dim - 1) continue;
						myAtomicAdd(out_sample + (s.lead_lag && c >= s.dimension ? c - s.dimension : c), -grad[j]);
					}
				}
				#pragma unroll
				for (int j = 0; j < D; ++j) {
					const T neighbour = __shfl_down_sync(0xffffffff, grad[j], 1);
					const T after = lane < 31 ? neighbour : (warp + 1 < scan_threads / 32 ? edges[warp + 1][j] : next[j]);
					grad[j] -= (i + 1 == s.segments ? T(0) : after);
					next[j] = edges[0][j];
					valid = valid && isfinite(grad[j]);
				}
				if (i < s.segments) {
					if (!s.time_aug && !s.lead_lag && s.dimension <= 4) {
						T g0 = 0, g1 = 0, g2 = 0, g3 = 0;
						#pragma unroll
						for (int j = 0; j < D; ++j) {
							const unsigned c = channel[j];
							if (c == 0) g0 += grad[j]; else if (c == 1) g1 += grad[j];
							else if (c == 2) g2 += grad[j]; else g3 += grad[j];
						}
						T* row_dst = out_sample + (i + 1) * s.dimension;
						if (g0 != T(0)) myAtomicAdd(row_dst, g0);
						if (s.dimension > 1 && g1 != T(0)) myAtomicAdd(row_dst + 1, g1);
						if (s.dimension > 2 && g2 != T(0)) myAtomicAdd(row_dst + 2, g2);
						if (s.dimension > 3 && g3 != T(0)) myAtomicAdd(row_dst + 3, g3);
					} else {
						#pragma unroll
						for (int j = 0; j < D; ++j) {
							const unsigned c = channel[j];
							if (s.time_aug && c == s.aug_dim - 1) continue;
							const bool lead = s.lead_lag && c >= s.dimension;
							const uint64_t row = s.lead_lag ? (i + 1) / 2 + (((i + 1) % 2) && lead) : i + 1;
							myAtomicAdd(out_sample + row * s.dimension + (lead ? c - s.dimension : c), grad[j]);
						}
					}
				}
				__syncthreads();
			}
		}
	}
	if constexpr (Paired) {
		sum = block_reduce_sum(sum, totals);
		if (!threadIdx.x) { out[pos] = sum; valid = valid && isfinite(sum); }
	} else if constexpr (!Backward) if (!threadIdx.x) {
		#pragma unroll
		for (int j = 1; j <= D; ++j) {
			valid = valid && isfinite(primal[j]);
			if (s.prefixes || j == D) out[pos + (s.prefixes ? j - 1 : 0)] = primal[j];
		}
	}
	if (__syncthreads_or(!valid) && !threadIdx.x) atomicExch(retry, 1);
}

// 2. Block-grouped backward kernel (1 thread per segment; supports time_aug, lead_lag, arbitrary W).
template<int D, int J, int Offset, bool Dual, class T>
__device__ __forceinline__ void path_rows(T* moments, const T* dx, const unsigned* channels, const T* seeds,
	T* tape, T* grad, unsigned pitch, T* totals) {
	constexpr int count = modes<D>(J);
	if constexpr (Dual) {
		T value = tape[Offset] * moments[0];
		#pragma unroll
		for (int r = 1; r < count; ++r) value += tape[Offset + r] * moments[r];
		grad[channels[J] * pitch + threadIdx.x] += value;
	} else {
		#pragma unroll
		for (int r = 0; r < count; ++r) tape[Offset + r] = r % 2 ? -moments[r] : moments[r];
	}
	if constexpr (Dual ? J > 0 : J < D - 1) {
		constexpr int next = Dual ? J - 1 : J + 1;
		constexpr int offset = Dual ? Offset - modes<D>(next) : Offset + count;
		T carry = Dual && seeds ? seeds[next] : T(0);
		integrate<modes<D>(next), count, Dual, 0>(moments, dx[J], carry, totals + 32 * (J % 2));
		path_rows<D, next, offset, Dual>(moments, dx, channels, seeds, tape, grad, pitch, totals);
	}
}

template<class T, int D>
__global__ __launch_bounds__(D <= 10 ? 512 : 256, (sizeof(T) == 4 && D > 10 && D <= 16 ? 2 : 1))
void path_words_backward(const T* path, T* out, const T* coefs, const T* seeds, WordPacket packet,
	ScanShape s, T dt, uint64_t first, unsigned group_words, bool all_words, bool direct, int* retry) {
	constexpr int modes_max = (D + 1) / 2, tape_size = modes_max * ((D + 2) / 2);
	const unsigned t = threadIdx.x, n = unsigned(s.segments), dim = unsigned(s.dimension), aug_d = unsigned(s.aug_dim);
	const unsigned pitch = blockDim.x + 1, groups = (unsigned(s.words) + group_words - 1) / group_words;
	const uint64_t job = first + blockIdx.x, sample = job / groups, stride = s.length * dim;
	const unsigned begin = unsigned(job % groups) * group_words;
	const T* x = path + sample * stride;
	extern __shared__ double storage[];
	T* increments = reinterpret_cast<T*>(storage);
	T* grads = increments + (direct ? 0 : aug_d * pitch);
	__shared__ T totals[2 * 32];
	bool valid = true;
	for (unsigned k = t; k < n * aug_d; k += blockDim.x) {
		const unsigned i = k / aug_d, c = k % aug_d;
		const T v = sample_point(x, i + 1, c, s, dt) - sample_point(x, i, c, s, dt);
		if (!direct) increments[c * pitch + i] = v;
		const T mag = abs(v);
		valid = valid && mag <= T(65536) && (v == 0 || mag >= T(1e-20));
	}
	__syncthreads();
	for (unsigned c = 0; c < aug_d; ++c) grads[c * pitch + t] = T(0);
	for (unsigned w = begin; w < s.words && w < begin + group_words; ++w) {
		const uint64_t pos = sample * s.width + packet.output(w);
		unsigned channels[D];
		const T* adjoint = !s.terminal_seeds ? seeds + pos : nullptr;
		const T terminal = seeds[pos + (s.terminal_seeds ? 0 : D - 1)];
		T dx[D];
		#pragma unroll
		for (int j = 0; j < D; ++j) {
			channels[j] = unsigned(packet.channel(w, D, j));
			dx[j] = t >= n ? T(0) : direct
				? sample_point(x, t + 1, channels[j], s, dt) - sample_point(x, t, channels[j], s, dt)
				: increments[channels[j] * pitch + t];
		}
		if (!t) {
			T invfact = T(1);
			#pragma unroll
			for (int j = 0; j < D; ++j) {
				invfact /= T(j + 1);
				if (adjoint) valid = valid && isfinite(coefs[pos + j]) && isfinite(adjoint[j]) &&
					!pc::ScalarOps<T>::tiny(adjoint[j], adjoint[j] * invfact);
			}
			valid = valid && isfinite(terminal) && !pc::ScalarOps<T>::tiny(terminal, terminal * invfact);
		}
		const unsigned c0 = channels[0], last = channels[D - 1];
		const T lm0 = (sample_point(x, t < n ? t : n, c0, s, dt) - sample_point(x, 0, c0, s, dt)) + T(.5) * dx[0];
		const T rm_last = (sample_point(x, n, last, s, dt) - sample_point(x, t < n ? t + 1 : n, last, s, dt)) + T(.5) * dx[D - 1];
		if constexpr (D == 2) {
			if (t < n) {
				grads[last * pitch + t] += terminal * lm0;
				grads[c0 * pitch + t] += (adjoint ? adjoint[0] : T(0)) + terminal * rm_last;
			}
			continue;
		}
		T mom[modes_max] = {}, tape[tape_size];
		mom[0] = lm0;
		if constexpr (modes<D>(1) > 1) mom[1] = dx[0];
		tape[0] = T(1);
		path_rows<D, 1, 1, false>(mom, dx, channels, adjoint, tape, grads, pitch, totals);
		__syncthreads();
		mom[0] = (adjoint ? adjoint[D - 2] : T(0)) + terminal * rm_last;
		if constexpr (modes<D>(D - 2) > 1) mom[1] = T(1. / 12.) * terminal * dx[D - 1];
		grads[last * pitch + t] += tape[tape_size - 1] * terminal;
		path_rows<D, D - 2, tape_size - 1 - modes<D>(D - 2), true>(mom, dx, channels, adjoint, tape, grads, pitch, totals);
		__syncthreads();
	}
	__syncthreads();
	for (unsigned k = t; k < s.length * dim; k += blockDim.x) {
		const unsigned i = k / dim, c = k % dim;
		T value;
		if (!s.lead_lag) {
			const T* g = grads + c * pitch;
			value = (i ? g[i - 1] : T(0)) - (i < n ? g[i] : T(0));
		} else {
			const T* g_lag = grads + c * pitch, *g_lead = grads + (dim + c) * pitch;
			const T prev_g = i ? (g_lead[2 * (i - 1)] + g_lag[2 * (i - 1) + 1]) : T(0);
			const T next_g = (i + 1 < s.length) ? (g_lead[2 * i] + g_lag[2 * i + 1]) : T(0);
			value = prev_g - next_g;
		}
		valid = valid && isfinite(value);
		if (all_words) out[sample * stride + k] = value;
		else myAtomicAdd(out + sample * stride + k, value);
	}
	if (__syncthreads_or(!valid) && !t) atomicExch(retry, 1);
}

// 3. Warp-grouped forward kernels (D<=4 uses zero-array y-smem fast paths; D>=5 uses dx-smem).
template<int D, int J, int K, bool Right, class T>
__device__ __forceinline__ void warp_factor_dx(T (&moments)[K][(D + 1) / 2], const T* increments,
	const WordPacket& packet, unsigned w, T bias) {
	constexpr int centre = (D - 1) / 2, pitch = 32 * K + 1;
	if constexpr (J == centre) {
		#pragma unroll
		for (int t = 0; t < K; ++t) moments[t][0] += bias;
	} else {
		constexpr int next = Right ? J - 1 : J + 1, count = modes<D>(next);
		const int lane = threadIdx.x & 31;
		const T* a = increments + packet.channel(w, D, J) * pitch + lane;
		T total = 0;
		#pragma unroll
		for (int i = 0; i < K; ++i) {
			const int t = Right ? K - 1 - i : i;
			const T v = a[t * 32];
			moments[t][0] += bias;
			const T z = v * moments[t][0], mid = total + T(.5) * z;
			total += z;
			update_moments<count, modes<D>(J), Right>(moments[t], mid, v);
		}
		#pragma unroll
		for (int k = 1; k < 32; k *= 2) {
			const T v = Right ? __shfl_down_sync(0xffffffff, total, k) : __shfl_up_sync(0xffffffff, total, k);
			if (Right ? lane + k < 32 : lane >= k) total += v;
		}
		T carry = Right ? __shfl_down_sync(0xffffffff, total, 1) : __shfl_up_sync(0xffffffff, total, 1);
		if (lane == (Right ? 31 : 0)) carry = 0;
		warp_factor_dx<D, next, K, Right>(moments, increments, packet, w, carry);
	}
}

template<class T, int D, int K>
__global__ void warp_words(const T* path, T* out, WordPacket packet, ScanShape s, T dt, uint64_t first, int* retry) {
	constexpr int centre = (D - 1) / 2;
	const unsigned aug_d = unsigned(s.aug_dim), n = unsigned(s.segments);
	const unsigned lane = threadIdx.x & 31u, warps = blockDim.x >> 5;
	const uint64_t job = first + blockIdx.x, groups = (s.words + warps - 1) / warps;
	const uint64_t sample = job / groups, w = (job % groups) * warps + (threadIdx.x >> 5);
	const T* x = path + sample * s.length * s.dimension;
	extern __shared__ double storage[];
	bool valid = true;
	T sum = 0;

	if constexpr (D <= 4) {
		constexpr int pitch = 32 * (K + 1);
		T* ys = reinterpret_cast<T*>(storage), *y0_arr = ys + aug_d * pitch, *yn_arr = y0_arr + aug_d;
		for (unsigned k = threadIdx.x; k < 32u * K * aug_d; k += blockDim.x) {
			const unsigned i = k / aug_d, c = k % aug_d, l = i / K, r = i % K;
			T a, b;
			if (i < n) {
				a = sample_point(x, i, c, s, dt);
				b = sample_point(x, i + 1, c, s, dt);
				if (i == 0) y0_arr[c] = a;
				if (i + 1 == n) yn_arr[c] = b;
			} else {
				a = b = sample_point(x, n, c, s, dt);
			}
			ys[c * pitch + r * 32 + l] = a;
			if (r + 1 == K) ys[c * pitch + K * 32 + l] = b;
			const T v = b - a, mag = abs(v);
			valid = valid && mag <= T(65536) && (v == 0 || mag >= T(1e-20));
		}
		__syncthreads();
		if (w < s.words) {
			const unsigned c0 = unsigned(packet.channel(w, D, 0)), c1 = unsigned(packet.channel(w, D, 1));
			const T* ya = ys + c0 * pitch + lane, *yb = ys + c1 * pitch + lane;
			if constexpr (D == 2) {
				const T ynb = yn_arr[c1];
				#pragma unroll
				for (int t = 0; t < K; ++t) {
					const T b0 = yb[t * 32], b1 = yb[(t + 1) * 32];
					sum += (ya[(t + 1) * 32] - ya[t * 32]) * ((ynb - b1) + T(.5) * (b1 - b0));
				}
			} else if constexpr (D == 3) {
				const unsigned c2 = unsigned(packet.channel(w, 3, 2));
				const T* yc = ys + c2 * pitch + lane;
				const T y0a = y0_arr[c0], ync = yn_arr[c2];
				#pragma unroll
				for (int t = 0; t < K; ++t) {
					const T a0 = ya[t * 32], dxa = ya[(t + 1) * 32] - a0;
					const T dxb = yb[(t + 1) * 32] - yb[t * 32];
					const T z1 = yc[(t + 1) * 32], dxc = z1 - yc[t * 32];
					sum += dxb * (((a0 - y0a) + T(.5) * dxa) * ((ync - z1) + T(.5) * dxc) - T(1. / 12.) * dxa * dxc);
				}
			} else { // D == 4: single-pass fused scan + contraction.
				const unsigned c2 = unsigned(packet.channel(w, 4, 2)), c3 = unsigned(packet.channel(w, 4, 3));
				const T* yc = ys + c2 * pitch + lane, *yd = ys + c3 * pitch + lane;
				const T y0a = y0_arr[c0], ynd = yn_arr[c3];
				T total = 0, acc_main = 0, acc_bias = 0;
				#pragma unroll
				for (int t = K - 1; t >= 0; --t) {
					const T d1 = yd[(t + 1) * 32], dxd = d1 - yd[t * 32];
					const T rd = (ynd - d1) + T(.5) * dxd, dxc = yc[(t + 1) * 32] - yc[t * 32];
					const T z = rd * dxc, q0_loc = (total + T(.5) * z) - (T(1. / 12.) * dxd) * dxc;
					total += z;
					const T a0 = ya[t * 32], dxa = ya[(t + 1) * 32] - a0;
					const T dxb = yb[(t + 1) * 32] - yb[t * 32], vb_la = dxb * ((a0 - y0a) + T(.5) * dxa);
					acc_bias += vb_la;
					acc_main += vb_la * q0_loc - (dxb * dxa) * ((T(1. / 12.) * rd) * dxc);
				}
				#pragma unroll
				for (int k = 1; k < 32; k *= 2) {
					const T v = __shfl_down_sync(0xffffffff, total, k);
					if (lane + k < 32) total += v;
				}
				const T sh_tot = __shfl_down_sync(0xffffffff, total, 1);
				sum = acc_bias * ((lane == 31) ? T(0) : sh_tot) + acc_main;
			}
		}
	} else {
		constexpr int pitch = 32 * K + 1;
		T* dx = reinterpret_cast<T*>(storage);
		for (unsigned k = threadIdx.x; k < 32u * K * aug_d; k += blockDim.x) {
			const unsigned i = k / aug_d, c = k % aug_d;
			const T v = i < n ? sample_point(x, i + 1, c, s, dt) - sample_point(x, i, c, s, dt) : T(0);
			dx[c * pitch + (i % K) * 32 + (i / K)] = v;
			const T mag = abs(v);
			valid = valid && mag <= T(65536) && (v == 0 || mag >= T(1e-20));
		}
		__syncthreads();
		if (w < s.words) {
			T p[K][(D + 1) / 2] = {}, q[K][(D + 1) / 2] = {};
			#pragma unroll
			for (int t = 0; t < K; ++t) p[t][0] = q[t][0] = T(1);
			warp_factor_dx<D, 0, K, false>(p, dx, packet, unsigned(w), T(0));
			warp_factor_dx<D, D - 1, K, true>(q, dx, packet, unsigned(w), T(0));
			const T* v = dx + packet.channel(w, D, centre) * pitch + lane;
			#pragma unroll
			for (int t = 0; t < K; ++t) {
				T dot = p[t][0] * q[t][0];
				#pragma unroll
				for (int r = 1; r <= centre; ++r) dot += (r % 2 ? -p[t][r] : p[t][r]) * q[t][r];
				sum += v[t * 32] * dot;
			}
		}
	}

	if (w < s.words) {
		#pragma unroll
		for (int k = 16; k; k >>= 1) sum += __shfl_down_sync(0xffffffff, sum, k);
		if (!lane) { valid = valid && isfinite(sum); out[sample * s.width + packet.output(w)] = sum; }
	}
	if (__syncthreads_or(!valid) && !threadIdx.x) atomicExch(retry, 1);
}

template<class T, bool Backward>
__global__ void axis_words(const T* path, T* out, const T* seeds, const WordPacket packet, ScanShape s,
	unsigned degree, T dt, uint64_t offset, uint64_t work, int* retry) {
	const uint64_t local = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
	if (local >= work) return;
	const uint64_t job = local + offset, sample = job / s.words, w = job % s.words;
	const uint64_t pos = sample * s.width + packet.output(w);
	const unsigned c = degree ? unsigned(packet.channel(w, degree, 0)) : 0, lane = threadIdx.x & 31u;
	const bool clock = s.time_aug && c == s.aug_dim - 1;
	const uint64_t col = s.lead_lag && c >= s.dimension ? c - s.dimension : c;
	const T* x = path + sample * s.length * s.dimension;
	bool valid = true;
	if (!clock && degree)
		for (uint64_t i = lane; i < s.length; i += 32) valid = valid && isfinite(x[i * s.dimension + col]);
	if (__any_sync(0xffffffff, !valid)) { if (!lane) atomicExch(retry, 1); return; }
	if (lane) return;
	if (!degree) { if constexpr (!Backward) out[pos] = 1; return; }
	const T dx = sample_point(x, s.segments, c, s, dt) - sample_point(x, 0, c, s, dt);
	if (!isfinite(dx)) { atomicExch(retry, 1); return; }
	if constexpr (Backward) {
		if (!clock) {
			const T value = pc::axis_backward(dx, seeds + pos, degree, s.terminal_seeds);
			if (!isfinite(value)) { atomicExch(retry, 1); return; }
			T* dst = out + sample * s.length * s.dimension + col;
			myAtomicAdd(dst, -value);
			myAtomicAdd(dst + (s.length - 1) * s.dimension, value);
		}
	} else pc::axis_forward(dx, degree, out + pos, s.prefixes);
}

template<class T, int D, int K>
bool launch_warp_words(const T* path, T* out, const WordPacket& packet, const ScanShape& s, T dt,
	uint64_t work, uint64_t offset, unsigned group_words, uint64_t warp_bytes, int* retry, cudaStream_t stream) {
	if (warp_bytes > (48u << 10) && !try_configure_dynamic_smem(warp_words<T, D, K>, warp_bytes, cuda_shared_memory_limits()))
		return false;
	warp_words<T, D, K><<<unsigned(work), 32 * group_words, warp_bytes, stream>>>(path, out, packet, s, dt, offset, retry);
	return true;
}

template<class T, bool Backward, int D>
bool launch_word_degree(const T* path, T* out, const T* coefs, const T* seeds, const WordPacket& packet,
	const ScanShape& s, T dt, uint64_t work, uint64_t offset, uint64_t count,
	bool warp_forward, unsigned warp_items, uint64_t warp_bytes, unsigned group_words,
	bool path_bwd, unsigned path_threads, uint64_t path_bytes, bool direct,
	bool paired, bool external, uint64_t shared, T* scratch, int* retry, cudaStream_t stream) {
	if constexpr (!Backward) {
		if (warp_forward) {
			if (warp_items == 1) return launch_warp_words<T, D, 1>(path, out, packet, s, dt, work, offset, group_words, warp_bytes, retry, stream);
			if (warp_items == 2) return launch_warp_words<T, D, 2>(path, out, packet, s, dt, work, offset, group_words, warp_bytes, retry, stream);
			if (warp_items == 4) return launch_warp_words<T, D, 4>(path, out, packet, s, dt, work, offset, group_words, warp_bytes, retry, stream);
			if constexpr (D <= 16) if (warp_items == 8) return launch_warp_words<T, D, 8>(path, out, packet, s, dt, work, offset, group_words, warp_bytes, retry, stream);
			if constexpr (D <= 8) if (warp_items == 16) return launch_warp_words<T, D, 16>(path, out, packet, s, dt, work, offset, group_words, warp_bytes, retry, stream);
			if constexpr (D <= 4) if (warp_items == 32) return launch_warp_words<T, D, 32>(path, out, packet, s, dt, work, offset, group_words, warp_bytes, retry, stream);
		}
		if (paired) {
			tile_word<T, D, false, true><<<unsigned(work), scan_threads, external ? 0 : shared, stream>>>(
				path, out, coefs, seeds, packet, s, dt, offset, external ? scratch : nullptr, retry);
			return true;
		}
	} else if (path_bwd) {
		if (path_bytes + 64 * sizeof(T) > (48u << 10) &&
			!try_configure_dynamic_smem(path_words_backward<T, D>, path_bytes, cuda_shared_memory_limits()))
			return false;
		path_words_backward<T, D><<<unsigned(work), path_threads, path_bytes, stream>>>(path,
			out, coefs, seeds, packet, s, dt, offset, group_words, group_words == count, direct, retry);
		return true;
	}
	tile_word<T, D, Backward, false><<<unsigned(work), scan_threads, external ? 0 : shared, stream>>>(
		path, out, coefs, seeds, packet, s, dt, offset, external ? scratch : nullptr, retry);
	return true;
}
} // namespace

template<class T, bool Backward>
bool prefix_suffix_coef_cuda(const T* path, T* out, const T* coefs, const T* seeds, const uint64_t* indices,
	const uint64_t* degrees, const uint64_t* metadata, uint64_t count, uint64_t batch, uint64_t dimension,
	uint64_t length, uint64_t width, bool prefixes, bool time_aug, bool lead_lag, T end_time,
	SigCoefCudaWorkspace& ws, CudaStreamFence& fence, cudaStream_t stream) {
	const uint64_t aug_dim = pc::add(pc::mul(dimension, lead_lag ? 2 : 1), time_aug);
	if (aug_dim > UINT32_MAX) return false;
	const uint64_t segments = pc::mul(length - 1, lead_lag ? 2 : 1);
	const uint64_t max_degree = degrees[metadata[3 * count - 1]];
	if (segments == 1 || (max_degree >= 8 && segments < (max_degree + 3) / 4)) return false;
	if (!ws.acquire_retry()) return false;
	int* retry = ws.retry_device;

	const bool use_table = count > WordPacket::capacity;
	const uint64_t metadata_size = pc::add(pc::mul(3, count), pc::add(metadata[count - 1], degrees[count - 1]));
	const uint64_t metadata_bytes = pc::mul(metadata_size, sizeof(uint64_t));
	const uint64_t budget = pc::workspace_limit() - metadata_bytes - (Backward ? sizeof(int) : 0);
	if (ws.scratch_bytes > budget) { fence.sync_before_free(); ws.release_scratch(); }

	StreamCudaBuf<uint64_t> temp_meta;
	const uint64_t* device_table = nullptr;
	if (use_table) {
		uint64_t* dst = ws.acquire_meta(metadata_size, fence);
		if (!dst) { temp_meta = StreamCudaBuf<uint64_t>(metadata_bytes, stream); dst = temp_meta.get(); }
		CUDA_CHECK(cudaMemcpyAsync(dst, metadata, metadata_bytes, cudaMemcpyHostToDevice, stream));
		device_table = dst;
	}

	std::unique_ptr<T, FreeScratch> checkpoint_storage(nullptr, FreeScratch{stream});
	T* scratch = nullptr;
	uint64_t capacity = 0;
	auto reserve = [&](uint64_t bytes) {
		if (bytes <= capacity) return true;
		if (capacity) CUDA_CHECK(cudaStreamSynchronize(stream));
		checkpoint_storage.reset();
		capacity = 0;
		if ((scratch = static_cast<T*>(ws.small_scratch(bytes, fence)))) { capacity = bytes; return true; }
		void* ptr = nullptr;
		auto& ordered = checkpoint_storage.get_deleter().ordered;
		auto status = ordered ? cudaMallocAsync(&ptr, bytes, stream) : cudaMalloc(&ptr, bytes);
		if (status == cudaErrorNotSupported) { (void)cudaGetLastError(); ordered = false; status = cudaMalloc(&ptr, bytes); }
		if (status == cudaErrorMemoryAllocation) { (void)cudaGetLastError(); return false; }
		CUDA_CHECK(status);
		checkpoint_storage.reset(static_cast<T*>(ptr));
		scratch = checkpoint_storage.get();
		capacity = bytes;
		return true;
	};
	auto clear_gradient = [&] { CUDA_CHECK(cudaMemsetAsync(out, 0, pc::mul(pc::mul(batch, pc::mul(length, dimension)), sizeof(T)), stream)); };
	bool initialized = false;
	const T dt = time_aug ? end_time / T(segments) : T(0);
	try {
		for (uint64_t begin = 0; begin < count;) {
			const unsigned degree = unsigned(degrees[metadata[2 * count + begin]]);
			WordPacket packet{};
			packet.table = device_table;
			packet.count = count;
			packet.first = begin;
			bool axis = true;
			uint64_t words = 0;
			while (begin < count && (use_table || words < packet.capacity) && degrees[metadata[2 * count + begin]] == degree) {
				const uint64_t w = metadata[2 * count + begin++];
				if (degree && (axis || !use_table)) {
					for (unsigned j = 0; j < degree; ++j) {
						const unsigned c = unsigned(indices[metadata[w] + j]);
						if (!use_table) packet.channels[words * degree + j] = c;
						axis = axis && c == indices[metadata[w]];
					}
				}
				if (!use_table) packet.outputs[words] = metadata[count + w];
				++words;
			}
			if constexpr (Backward) if (!degree) continue;
			const uint64_t jobs = pc::mul(batch, words);
			const bool paired = !Backward && !prefixes && degree >= 2 && !axis;

			const unsigned warp_items = segments <= 32 ? 1 : segments <= 64 ? 2 : segments <= 128 ? 4
				: segments <= 256 ? 8 : segments <= 512 ? 16 : 32;
			const uint64_t warp_max_seg = degree <= 4 ? 1024 : degree <= 8 ? 512 : degree <= 16 ? 256 : 128;
			const uint64_t warp_bytes = (degree <= 4 ? 32 * (warp_items + 1) + 2 : 32 * warp_items + 1) * aug_dim * sizeof(T);
			const bool warp_forward = paired && segments <= warp_max_seg && warp_bytes <= budget &&
				(warp_bytes <= (48u << 10) || cuda_shared_memory_fits(0, warp_bytes, cuda_shared_memory_limits()));

			const unsigned path_threads = (Backward && !axis && segments <= (degree <= 10 ? 512 : 256))
				? unsigned((segments + 31) / 32) * 32 : 0;
			const uint64_t increments_bytes = (path_threads + 1) * aug_dim * sizeof(T);
			const bool direct = Backward && aug_dim >= 16 && 2 * increments_bytes + 64 * sizeof(T) > (48u << 10);
			const uint64_t path_bytes = increments_bytes * (direct ? 1 : 2);
			const bool path_bwd = path_threads && path_bytes <= budget &&
				(path_bytes + 64 * sizeof(T) <= (48u << 10) ||
					cuda_shared_memory_fits(64 * sizeof(T), path_bytes, cuda_shared_memory_limits()));

			const bool grouped = warp_forward || path_bwd;
			unsigned group_words = 1;
			if (warp_forward) group_words = unsigned(std::min<uint64_t>(words, 8));
			else if (path_bwd) {
				const uint64_t bps = batch >= 64 ? 1 : std::min<uint64_t>(words, (128 + batch - 1) / batch);
				group_words = unsigned((words + bps - 1) / bps);
			}
			if constexpr (Backward) if (!initialized) {
				if (!path_bwd || group_words != count) clear_gradient();
				initialized = true;
			}
			const uint64_t tiles = (segments - 1) / scan_threads + 1;
			const uint64_t check_hi = Backward && !axis ? degree - 1 : paired ? (degree - 1) / 2 : 0;
			const uint64_t shared = pc::mul(pc::mul(tiles - 1, check_hi > 1 ? check_hi - 1 : 0), sizeof(T));
			const bool external = !grouped && shared > (32u << 10);
			uint64_t limit = axis ? CUDA_GRID_X_LIMIT * 4 : CUDA_GRID_X_LIMIT;
			if (external) {
				if (shared > budget) { CUDA_CHECK(cudaStreamSynchronize(stream)); return false; }
				limit = std::min(limit, budget / shared);
				if (!reserve(shared * std::min(limit, jobs))) { CUDA_CHECK(cudaStreamSynchronize(stream)); return false; }
			}
			const ScanShape s{words, dimension, aug_dim, length, width, segments, prefixes, time_aug, lead_lag, Backward && !coefs};
			const uint64_t tasks = grouped ? pc::mul(batch, (words - 1) / group_words + 1) : jobs;
			for (uint64_t offset = 0; offset < tasks;) {
				const uint64_t work = std::min(tasks - offset, limit);
				if (axis) {
					axis_words<T, Backward><<<unsigned((work + 3) / 4), 128, 0, stream>>>(path, out, seeds, packet, s, degree, dt, offset, work, retry);
				} else {
					bool supported = true;
#define WORD_PACKET_CASE(M) case M: supported = launch_word_degree<T, Backward, M>(path, out, coefs, seeds, packet, s, dt, work, offset, count, warp_forward, warp_items, warp_bytes, group_words, path_bwd, path_threads, path_bytes, direct, paired, external, shared, scratch, retry, stream); break
					switch (degree) {
						WORD_PACKET_CASE(2); WORD_PACKET_CASE(3); WORD_PACKET_CASE(4);
						WORD_PACKET_CASE(5); WORD_PACKET_CASE(6); WORD_PACKET_CASE(7); WORD_PACKET_CASE(8);
						WORD_PACKET_CASE(9); WORD_PACKET_CASE(10); WORD_PACKET_CASE(11); WORD_PACKET_CASE(12);
						WORD_PACKET_CASE(13); WORD_PACKET_CASE(14); WORD_PACKET_CASE(15); WORD_PACKET_CASE(16);
						WORD_PACKET_CASE(17); WORD_PACKET_CASE(18); WORD_PACKET_CASE(19); WORD_PACKET_CASE(20);
					}
#undef WORD_PACKET_CASE
					if (!supported) { CUDA_CHECK(cudaStreamSynchronize(stream)); return false; }
				}
				CUDA_CHECK(cudaGetLastError());
				offset += work;
			}
		}
		if constexpr (Backward) if (!initialized) clear_gradient();
		CUDA_CHECK(cudaStreamSynchronize(stream));
	} catch (...) {
		(void)cudaStreamSynchronize(stream);
		throw;
	}
	return *ws.retry_host == 0;
}

#define INSTANTIATE_PACKET(T, B) template bool prefix_suffix_coef_cuda<T, B>(const T*, T*, const T*, const T*, const uint64_t*, const uint64_t*, const uint64_t*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, bool, T, SigCoefCudaWorkspace&, CudaStreamFence&, cudaStream_t)
INSTANTIATE_PACKET(float, false);
INSTANTIATE_PACKET(float, true);
INSTANTIATE_PACKET(double, false);
INSTANTIATE_PACKET(double, true);
#undef INSTANTIATE_PACKET
