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
#include "cu_runtime_utils.h"
#include "cu_signature.h"
#include "signature_method.h"
#include "cu_sig_combine.h"
#include "cu_atomic.h"
#include "cu_path_transforms.h"
#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>

__constant__ float c_recip_f32[17] = {
	0.f, 1.f, 0.5f, 1.f / 3.f, 0.25f, 0.2f, 1.f / 6.f, 1.f / 7.f,
	0.125f, 1.f / 9.f, 0.1f, 1.f / 11.f, 1.f / 12.f,
	1.f / 13.f, 1.f / 14.f, 1.f / 15.f, 1.f / 16.f
};
__constant__ double c_recip_f64[17] = {
	0.0, 1.0, 0.5, 1.0 / 3.0, 0.25, 0.2, 1.0 / 6.0, 1.0 / 7.0,
	0.125, 1.0 / 9.0, 0.1, 1.0 / 11.0, 1.0 / 12.0,
	1.0 / 13.0, 1.0 / 14.0, 1.0 / 15.0, 1.0 / 16.0
};

template<typename T> __device__ __forceinline__ T d_recip(int n);
template<> __device__ __forceinline__ float d_recip<float>(int n) { return c_recip_f32[n]; }
template<> __device__ __forceinline__ double d_recip<double>(int n) { return c_recip_f64[n]; }

template<typename T> __device__ __forceinline__ T d_recip_rt(int n) {
	return (n <= 16) ? d_recip<T>(n) : static_cast<T>(1) / static_cast<T>(n);
}

constexpr int SIG_CHUNK = 128;
constexpr int BWD_CHUNK = 32;
constexpr int MAX_GENERIC_DEGREE = 64;

template<typename T>
struct SignaturePath {
	uint64_t dimension;
	uint64_t stride;
	bool time_aug;
	bool lead_lag;
	T time_scale;

	__device__ __forceinline__ T at(const T* path, int step, int letter) const {
		if (time_aug && letter == static_cast<int>(lead_lag ? 2 * dimension : dimension)) {
			if constexpr (sizeof(T) == sizeof(float))
				return __fmul_rn(static_cast<T>(step), time_scale);
			else
				return __dmul_rn(static_cast<T>(step), time_scale);
		}
		if (lead_lag) {
			if (letter < static_cast<int>(dimension)) {
				return path[static_cast<uint64_t>(step >> 1) * dimension + letter];
			}
			return path[static_cast<uint64_t>((step + 1) >> 1) * dimension + (letter - static_cast<int>(dimension))];
		}
		return path[static_cast<uint64_t>(step) * dimension + letter];
	}

	template<bool cached>
	__device__ __forceinline__ T increment(const T* cache, const T* path, int step, int letter) const {
		if constexpr (cached) return cache[letter];
		if (time_aug && letter == static_cast<int>(lead_lag ? 2 * dimension : dimension)) {
			if constexpr (sizeof(T) == sizeof(float))
				return __fmul_rn(T(step + 1), time_scale) - __fmul_rn(T(step), time_scale);
			else
				return __dmul_rn(T(step + 1), time_scale) - __dmul_rn(T(step), time_scale);
		}
		if (lead_lag) {
			if (letter < static_cast<int>(dimension)) {
				if (step % 2 == 0) return T(0);
			} else {
				if (step % 2 != 0) return T(0);
				letter -= static_cast<int>(dimension);
			}
			step /= 2;
		}
		const uint64_t position = static_cast<uint64_t>(step) * dimension + letter;
		return path[position + dimension] - path[position];
	}
};

// Convert transformed increment gradients [batch_chunk, t_steps, t_dim] to original path gradients [batch, orig_length, data_dim].
template<typename T>
__global__ void increment_to_path_grad_batch_ker(
	const T* __restrict__ increment_grad,
	T* __restrict__ path_grad,
	int orig_length,
	int t_dim,
	SignaturePath<T> input,
	uint64_t batch_offset,
	uint64_t batch_chunk_size
) {
	const uint64_t local_batch_idx = cuda_batch_index();
	if (local_batch_idx >= batch_chunk_size) return;
	const int data_dim = static_cast<int>(input.dimension);
	const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t path_size = static_cast<uint64_t>(orig_length) * data_dim;
	if (idx >= path_size) return;

	const int step = static_cast<int>(idx / data_dim);
	const int letter = static_cast<int>(idx - static_cast<uint64_t>(step) * data_dim);
	const int orig_steps = orig_length - 1;
	const int t_steps = input.lead_lag ? 2 * orig_steps : orig_steps;
	const uint64_t batch_idx = batch_offset + local_batch_idx;
	const T* ig = increment_grad + local_batch_idx * static_cast<uint64_t>(t_steps) * t_dim;
	T* out = path_grad + batch_idx * path_size;

	auto orig_inc_grad = [&](int k) -> T {
		if (!input.lead_lag)
			return ig[static_cast<uint64_t>(k) * t_dim + letter];
		return ig[static_cast<uint64_t>(2 * k) * t_dim + data_dim + letter]
			+ ig[static_cast<uint64_t>(2 * k + 1) * t_dim + letter];
	};

	if (step == 0) {
		out[idx] = -orig_inc_grad(0);
	} else if (step == orig_steps) {
		out[idx] = orig_inc_grad(orig_steps - 1);
	} else {
		out[idx] = orig_inc_grad(step - 1) - orig_inc_grad(step);
	}
}

#include "cu_signature_horner.cuh"

// ---------------------------------------------------------------------------
// Generic (runtime-degree) per-word forward & backward fallback kernels
// Used for degree > 16 (or degree > 12 / huge dim exceeding shared memory).
// ---------------------------------------------------------------------------

template<typename T, bool use_shared_cache>
__global__ void signature_per_word_generic_ker(
	const T* __restrict__ path,
	T* __restrict__ out,
	const int dim,
	const int steps,
	const int chunk_size,
	const int degree,
	const uint64_t sig_size,
	const uint64_t level_offset,
	const uint64_t level_size,
	SignaturePath<T> input,
	const bool scalar_term,
	const uint64_t batch_offset,
	const uint64_t batch_chunk_size
) {
	const uint64_t word_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t local_batch_idx = cuda_batch_index();
	if (local_batch_idx >= batch_chunk_size) return;
	const uint64_t batch_idx = batch_offset + local_batch_idx;
	const bool active = word_idx < level_size;

	extern __shared__ char smem[];
	T* shared_inc = reinterpret_cast<T*>(smem);

	int letters[MAX_GENERIC_DEGREE];
	if (active) {
		uint64_t w = word_idx;
		for (int i = degree - 1; i >= 0; --i) {
			letters[i] = static_cast<int>(w % dim);
			w /= dim;
		}
	}

	T pref[MAX_GENERIC_DEGREE + 1];
	for (int i = 0; i <= degree; ++i) pref[i] = T(0);
	pref[0] = T(1);

	const T* batch_path = path + batch_idx * input.stride;

	for (int chunk_start = 0; chunk_start < steps; chunk_start += chunk_size) {
		const int chunk_end = (chunk_start + chunk_size < steps) ? chunk_start + chunk_size : steps;
		const int chunk_len = chunk_end - chunk_start;

		__syncthreads();
		if constexpr (use_shared_cache) {
			const int total_elems = chunk_len * dim;
			for (int i = threadIdx.x; i < total_elems; i += blockDim.x) {
				const int t_local = i / dim;
				const int d_idx = i - t_local * dim;
				shared_inc[i] = input.template increment<false>(
					nullptr, batch_path, chunk_start + t_local, d_idx);
			}
		}
		__syncthreads();

		if (!active) continue;

		for (int t_local = 0; t_local < chunk_len; ++t_local) {
			const T* increment = shared_inc + t_local * dim;
			for (int sd = degree; sd > 0; --sd) {
				T h = T(0);
				for (int k = 0; k < sd; ++k) {
					const T scale = input.template increment<use_shared_cache>(
						increment, batch_path, chunk_start + t_local, letters[k])
						* d_recip_rt<T>(sd - k);
					h = scale * (pref[k] + h);
				}
				pref[sd] += h;
			}
		}
	}

	if (active) {
		uint64_t word = word_idx;
		uint64_t offset = level_offset;
		uint64_t size = level_size;
		for (int k = degree; k > 0; --k) {
			out[batch_idx * sig_size + offset + word] = pref[k];
			if (word % dim != 0) break;
			word /= dim;
			size /= dim;
			offset -= size;
		}
		if (word_idx == 0 && scalar_term)
			out[batch_idx * sig_size] = T(1);
	}
}

template<typename T, bool use_shared_cache>
__global__ __launch_bounds__(128)
void sig_backprop_per_word_generic_ker(
	const T* __restrict__ path,
	const T* __restrict__ sig,
	const T* __restrict__ sig_grads,
	T* __restrict__ inc_grads,
	const int dim,
	const int steps,
	const int chunk_size,
	const int degree,
	const uint64_t sig_size,
	const uint64_t level_offset,
	const uint64_t level_size,
	SignaturePath<T> input,
	const bool scalar_term,
	const uint64_t batch_offset,
	const uint64_t batch_chunk_size
) {
	const uint64_t word_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t local_batch_idx = cuda_batch_index();
	if (local_batch_idx >= batch_chunk_size) return;
	const uint64_t batch_idx = batch_offset + local_batch_idx;
	const bool active = word_idx < level_size;

	extern __shared__ char smem[];
	T* shared_inc = reinterpret_cast<T*>(smem);
	const unsigned num_warps = blockDim.x >> 5;
	T* shared_letter_grads = shared_inc + chunk_size * dim;

	if constexpr (use_shared_cache) {
		for (int i = threadIdx.x; i < dim * static_cast<int>(num_warps); i += blockDim.x)
			shared_letter_grads[i] = T(0);
	}

	int letters[MAX_GENERIC_DEGREE];
	if (active) {
		uint64_t w = word_idx;
		for (int i = degree - 1; i >= 0; --i) {
			letters[i] = static_cast<int>(w % dim);
			w /= dim;
		}
	}

	const T* batch_sig = sig + batch_idx * sig_size;
	const T grad_val = active ? sig_grads[batch_idx * sig_size + level_offset + word_idx] : T(0);

	T pref[MAX_GENERIC_DEGREE + 1];
	pref[0] = T(1);
	if (active) {
		uint64_t off = scalar_term ? 1 : 0;
		uint64_t d_pow = static_cast<uint64_t>(dim);
		uint64_t pref_word = 0;
		for (int lvl = 1; lvl < degree; ++lvl) {
			pref_word = pref_word * dim + letters[lvl - 1];
			pref[lvl] = batch_sig[off + pref_word];
			off += d_pow;
			d_pow *= dim;
		}
		pref[degree] = batch_sig[level_offset + word_idx];
	} else {
		for (int i = 1; i <= degree; ++i) pref[i] = T(0);
	}

	T suf[MAX_GENERIC_DEGREE + 1];
	suf[0] = T(1);
	for (int i = 1; i <= degree; ++i) suf[i] = T(0);

	const T* batch_path = path + batch_idx * input.stride;
	T* batch_inc_grad = inc_grads + local_batch_idx * static_cast<uint64_t>(steps) * dim;

	const unsigned warp_id = threadIdx.x >> 5;
	const unsigned lane = threadIdx.x & 31;
	for (int chunk_end = steps; chunk_end > 0; chunk_end -= chunk_size) {
		const int chunk_start = (chunk_end - chunk_size > 0) ? chunk_end - chunk_size : 0;
		const int chunk_len = chunk_end - chunk_start;

		__syncthreads();
		if constexpr (use_shared_cache) {
			const int total_elems = chunk_len * dim;
			for (int i = threadIdx.x; i < total_elems; i += blockDim.x) {
				const int t_local = i / dim;
				const int d_idx = i - t_local * dim;
				shared_inc[i] = input.template increment<false>(
					nullptr, batch_path, chunk_start + t_local, d_idx);
			}
		}
		__syncthreads();

		for (int t_local = chunk_len - 1; t_local >= 0; --t_local) {
			const int t = chunk_start + t_local;
			const T* increment = shared_inc + t_local * dim;
			if (active) {
				for (int sd = degree; sd > 0; --sd) {
					T h = T(0);
					for (int k = 0; k < sd; ++k) {
						const T inc_value = input.template increment<use_shared_cache>(
							increment, batch_path, t, letters[k]);
						h = (-inc_value * d_recip_rt<T>(sd - k)) * (pref[k] + h);
					}
					pref[sd] += h;
				}
			}

			T letter_grads_local[MAX_GENERIC_DEGREE];
			for (int i = 0; i < degree; ++i) letter_grads_local[i] = T(0);

			if (active) {
				T left_prod[MAX_GENERIC_DEGREE];
				for (int pref_len = 0; pref_len < degree; ++pref_len) {
					const T pref_val = pref[pref_len];
					left_prod[pref_len] = T(1);
					for (int lp = pref_len + 1; lp < degree; ++lp) {
						const T inc_value = input.template increment<use_shared_cache>(
							increment, batch_path, t, letters[lp - 1]);
						left_prod[lp] = left_prod[lp - 1] * inc_value * d_recip_rt<T>(lp - pref_len + 1);
					}

					T right = suf[0];
					for (int lp = degree - 1; lp >= pref_len; --lp) {
						letter_grads_local[lp] += pref_val * left_prod[lp] * right;
						if (lp > pref_len) {
							const T inc_value = input.template increment<use_shared_cache>(
								increment, batch_path, t, letters[lp]);
							right = suf[degree - lp] + inc_value * d_recip_rt<T>(lp - pref_len + 1) * right;
						}
					}
				}
			}

			if constexpr (use_shared_cache) {
				for (int letter = 0; letter < dim; ++letter) {
					T val = T(0);
					if (active) {
						for (int lp = 0; lp < degree; ++lp) {
							if (letters[lp] == letter) val += letter_grads_local[lp];
						}
					}
					val *= grad_val;
					val += __shfl_down_sync(0xffffffff, val, 16);
					val += __shfl_down_sync(0xffffffff, val, 8);
					val += __shfl_down_sync(0xffffffff, val, 4);
					val += __shfl_down_sync(0xffffffff, val, 2);
					val += __shfl_down_sync(0xffffffff, val, 1);
					if (lane == 0)
						shared_letter_grads[letter * num_warps + warp_id] = val;
				}
			} else if (active) {
				for (int lp = 0; lp < degree; ++lp) {
					myAtomicAdd(
						&batch_inc_grad[static_cast<uint64_t>(t) * dim + letters[lp]],
						letter_grads_local[lp] * grad_val);
				}
			}

			__syncthreads();

			if constexpr (use_shared_cache) {
				for (int letter = threadIdx.x; letter < dim; letter += blockDim.x) {
					T sum = T(0);
					for (unsigned w = 0; w < num_warps; ++w)
						sum += shared_letter_grads[letter * num_warps + w];
					if (sum != T(0))
						myAtomicAdd(&batch_inc_grad[static_cast<uint64_t>(t) * dim + letter], sum);
				}
			}

			if (active) {
				for (int m = degree - 1; m > 0; --m) {
					const int base_pos = degree - m;
					T h = T(0);
					for (int p = m; p >= 1; --p) {
						int lp = base_pos + (p - 1);
						const T inc_value = input.template increment<use_shared_cache>(
							increment, batch_path, t, letters[lp]);
						h = (inc_value * d_recip_rt<T>(p)) * (suf[m - p] + h);
					}
					suf[m] += h;
				}
			}

			__syncthreads();
		}
	}
}

// ---------------------------------------------------------------------------
// Signature correction helpers & kernels
// ---------------------------------------------------------------------------

inline void validate_signature_correction_args_cuda_(
	const void* correction,
	uint64_t correction_len,
	uint64_t dimension,
	uint64_t degree,
	bool lead_lag
) {
	if (correction == nullptr && correction_len != 0)
		throw std::invalid_argument("correction pointer is null but correction_len is nonzero");
	if (lead_lag && correction_len != 0)
		throw std::invalid_argument("correction cannot be used with lead_lag=true");
	if (correction_len == 0)
		return;
	if (degree < 2)
		throw std::invalid_argument("correction must be empty when degree < 2");

	uint64_t offset = 0;
	uint64_t level_size = dimension;
	for (uint64_t level = 2; level <= degree; ++level) {
		level_size *= dimension;
		offset += level_size;
		if (offset == correction_len)
			return;
		if (offset > correction_len)
			break;
	}
	throw std::invalid_argument("correction length must be a prefix of tensor levels 2..degree");
}

template<typename T>
__device__ void build_correction_block_(
	const T* path,
	uint64_t step,
	T* local_log,
	const T* correction_segment,
	uint64_t correction_len,
	uint64_t data_dimension,
	uint64_t dimension,
	uint64_t degree,
	const uint64_t* level_index
) {
	const int tid = threadIdx.x;
	const int nthreads = blockDim.x;
	const uint64_t sig_len = level_index[degree + 1];

	for (uint64_t i = tid; i < sig_len; i += nthreads) local_log[i] = T(0);
	__syncthreads();

	const T* prev = path + step * dimension;
	const T* next = prev + dimension;
	for (uint64_t d = tid; d < dimension; d += nthreads)
		local_log[level_index[1] + d] = next[d] - prev[d];

	if (correction_segment == nullptr || correction_len == 0) {
		__syncthreads();
		return;
	}

	uint64_t offset = 0;
	uint64_t level_size = data_dimension;
	for (uint64_t level = 2; level <= degree; ++level) {
		level_size *= data_dimension;
		if (offset + level_size > correction_len) break;
		for (uint64_t word_idx = tid; word_idx < level_size; word_idx += nthreads) {
			const T value = correction_segment[offset + word_idx];
			if (value == T(0)) continue;
			uint64_t tmp = word_idx, aug_word_idx = 0, pow = level_size / data_dimension;
			for (uint64_t pos = 0; pos < level; ++pos) {
				const uint64_t label = tmp / pow;
				tmp -= label * pow;
				if (pos + 1 < level) pow /= data_dimension;
				aug_word_idx = aug_word_idx * dimension + label;
			}
			local_log[level_index[level] + aug_word_idx] = value;
		}
		offset += level_size;
	}
	__syncthreads();
}

template<typename T>
__device__ void tensor_exp_block_(
	const T* local_log,
	T* out,
	T* power_prev,
	T* power_curr,
	uint64_t dimension,
	uint64_t degree,
	const uint64_t* level_index
) {
	const int tid = threadIdx.x;
	const int nthreads = blockDim.x;
	const uint64_t sig_len = level_index[degree + 1];

	for (uint64_t i = tid; i < sig_len; i += nthreads) {
		out[i] = T(0);
		power_prev[i] = local_log[i];
	}
	if (tid == 0) out[0] = T(1);
	__syncthreads();

	for (uint64_t i = level_index[1] + tid; i < sig_len; i += nthreads)
		out[i] += local_log[i];
	__syncthreads();

	for (uint64_t n = 2; n <= degree; ++n) {
		const T inv_n = T(1) / static_cast<T>(n);
		for (uint64_t target_level = n; target_level <= degree; ++target_level) {
			const uint64_t target_size = level_index[target_level + 1] - level_index[target_level];
			const uint64_t max_left = target_level - (n - 1);
			for (uint64_t idx = tid; idx < target_size; idx += nthreads) {
				T sum = T(0);
				for (uint64_t left_level = 1; left_level <= max_left; ++left_level) {
					const uint64_t right_level = target_level - left_level;
					const uint64_t right_size = level_index[right_level + 1] - level_index[right_level];
					const uint64_t left_idx = idx / right_size;
					const uint64_t right_idx = idx - left_idx * right_size;
					sum += local_log[level_index[left_level] + left_idx]
						* power_prev[level_index[right_level] + right_idx] * inv_n;
				}
				const uint64_t out_idx = level_index[target_level] + idx;
				power_curr[out_idx] = sum;
				out[out_idx] += sum;
			}
		}
		__syncthreads();
		T* tmp = power_prev; power_prev = power_curr; power_curr = tmp;
		__syncthreads();
	}
}

template<typename T>
__device__ void sig_combine_block_(T* sig1, const T* sig2, uint64_t degree, const uint64_t* level_index) {
	const int tid = threadIdx.x;
	const int nthreads = blockDim.x;
	if (tid == 0) sig1[0] = T(1);
	__syncthreads();

	for (int64_t target_level = static_cast<int64_t>(degree); target_level > 0; --target_level) {
		const uint64_t level = static_cast<uint64_t>(target_level);
		const uint64_t level_start = level_index[level];
		const uint64_t level_size = level_index[level + 1] - level_start;
		for (uint64_t idx = tid; idx < level_size; idx += nthreads) {
			T value = sig1[level_start + idx] + sig2[level_start + idx];
			for (uint64_t left_level = level - 1, right_level = 1;
				left_level > 0; --left_level, ++right_level) {
				const uint64_t right_size = level_index[right_level + 1] - level_index[right_level];
				const uint64_t left_idx = idx / right_size;
				const uint64_t right_idx = idx - left_idx * right_size;
				value += sig1[level_index[left_level] + left_idx]
					* sig2[level_index[right_level] + right_idx];
			}
			sig1[level_start + idx] = value;
		}
		__syncthreads();
	}
}

template<typename T>
__device__ void uncombine_sig_deriv_block_(
	const T* sig1, const T* sig2, T* sig_concat_deriv, T* sig2_deriv,
	uint64_t degree, const uint64_t* level_index, uint64_t sig_len
) {
	const int tid = threadIdx.x;
	const int nthreads = blockDim.x;
	for (uint64_t i = tid; i < sig_len; i += nthreads) sig2_deriv[i] = sig_concat_deriv[i];
	__syncthreads();

	for (uint64_t level = degree; level > 0; --level) {
		for (uint64_t left_level = level - 1, right_level = 1;
			left_level > 0; --left_level, ++right_level) {
			const uint64_t target_start = level_index[level];
			const uint64_t left_start = level_index[left_level];
			const uint64_t right_start = level_index[right_level];
			const uint64_t left_size = level_index[left_level + 1] - left_start;
			const uint64_t right_size = level_index[right_level + 1] - right_start;
			for (uint64_t right_idx = tid; right_idx < right_size; right_idx += nthreads) {
				T accum = T(0);
				for (uint64_t left_idx = 0; left_idx < left_size; ++left_idx)
					accum += sig_concat_deriv[target_start + left_idx * right_size + right_idx]
						* sig1[left_start + left_idx];
				sig2_deriv[right_start + right_idx] += accum;
			}
			__syncthreads();
		}
	}

	for (uint64_t left_level = 1; left_level < degree; ++left_level) {
		for (uint64_t level = left_level + 1, right_level = 1;
			level <= degree; ++level, ++right_level) {
			const uint64_t target_start = level_index[level];
			const uint64_t left_start = level_index[left_level];
			const uint64_t right_start = level_index[right_level];
			const uint64_t left_size = level_index[left_level + 1] - left_start;
			const uint64_t right_size = level_index[right_level + 1] - right_start;
			for (uint64_t left_idx = tid; left_idx < left_size; left_idx += nthreads) {
				T accum = T(0);
				for (uint64_t right_idx = 0; right_idx < right_size; ++right_idx)
					accum += sig_concat_deriv[target_start + left_idx * right_size + right_idx]
						* sig2[right_start + right_idx];
				sig_concat_deriv[left_start + left_idx] += accum;
			}
			__syncthreads();
		}
	}
}

template<typename T>
__device__ void tensor_exp_backprop_block_(
	T* d_logsig, const T* d_sig, const T* log_sig,
	T* p_all, T* d_p, T* d_p_next,
	uint64_t dimension, uint64_t degree, const uint64_t* level_index, uint64_t sig_len
) {
	const int tid = threadIdx.x;
	const int nthreads = blockDim.x;
	for (uint64_t i = tid; i < sig_len; i += nthreads) d_logsig[i] = T(0);
	__syncthreads();

	if (degree <= 1) {
		for (uint64_t i = level_index[1] + tid; i < level_index[degree + 1]; i += nthreads)
			d_logsig[i] = d_sig[i];
		__syncthreads();
		return;
	}

	for (uint64_t i = tid; i < degree * sig_len; i += nthreads) p_all[i] = T(0);
	for (uint64_t i = tid; i < sig_len; i += nthreads) p_all[i] = log_sig[i];
	__syncthreads();

	for (uint64_t n = 2; n <= degree; ++n) {
		const T inv_n = T(1) / static_cast<T>(n);
		T* p_curr = p_all + (n - 1) * sig_len;
		const T* p_prev = p_all + (n - 2) * sig_len;
		for (uint64_t target_level = n; target_level <= degree; ++target_level) {
			const uint64_t target_size = level_index[target_level + 1] - level_index[target_level];
			const uint64_t max_left = target_level - (n - 1);
			for (uint64_t idx = tid; idx < target_size; idx += nthreads) {
				T sum = T(0);
				for (uint64_t left_level = 1; left_level <= max_left; ++left_level) {
					const uint64_t right_level = target_level - left_level;
					const uint64_t right_size = level_index[right_level + 1] - level_index[right_level];
					const uint64_t left_idx = idx / right_size;
					const uint64_t right_idx = idx - left_idx * right_size;
					sum += log_sig[level_index[left_level] + left_idx]
						* p_prev[level_index[right_level] + right_idx] * inv_n;
				}
				p_curr[level_index[target_level] + idx] = sum;
			}
		}
		__syncthreads();
	}

	for (uint64_t i = level_index[1] + tid; i < level_index[degree + 1]; i += nthreads) d_logsig[i] = d_sig[i];
	for (uint64_t i = tid; i < sig_len; i += nthreads) d_p[i] = T(0);
	__syncthreads();

	for (int64_t n_signed = static_cast<int64_t>(degree); n_signed >= 2; --n_signed) {
		const uint64_t n = static_cast<uint64_t>(n_signed);
		const T inv_n = T(1) / static_cast<T>(n);
		const T* p_prev = p_all + (n - 2) * sig_len;
		for (uint64_t i = tid; i < sig_len; i += nthreads) d_p_next[i] = T(0);
		__syncthreads();

		for (uint64_t target_level = n; target_level <= degree; ++target_level) {
			const uint64_t target_size = level_index[target_level + 1] - level_index[target_level];
			const uint64_t max_left = target_level - (n - 1);
			for (uint64_t left_level = 1; left_level <= max_left; ++left_level) {
				const uint64_t right_level = target_level - left_level;
				const uint64_t right_size = level_index[right_level + 1] - level_index[right_level];
				for (uint64_t idx = tid; idx < target_size; idx += nthreads) {
					const uint64_t left_idx = idx / right_size;
					const uint64_t right_idx = idx - left_idx * right_size;
					const uint64_t target_idx = level_index[target_level] + idx;
					const T upstream = (d_sig[target_idx] + d_p[target_idx]) * inv_n;
					myAtomicAdd(d_logsig + level_index[left_level] + left_idx,
						upstream * p_prev[level_index[right_level] + right_idx]);
					myAtomicAdd(d_p_next + level_index[right_level] + right_idx,
						upstream * log_sig[level_index[left_level] + left_idx]);
				}
				__syncthreads();
			}
		}
		T* tmp = d_p; d_p = d_p_next; d_p_next = tmp;
		__syncthreads();
	}

	for (uint64_t i = level_index[1] + tid; i < level_index[degree + 1]; i += nthreads)
		d_logsig[i] += d_p[i];
	__syncthreads();
}

template<typename T>
__global__ void signature_correction_ker(
	const T* __restrict__ path,
	T* __restrict__ out,
	const T* __restrict__ correction,
	uint64_t correction_len,
	uint64_t correction_batch_stride,
	uint64_t correction_segment_stride,
	const uint64_t* __restrict__ level_index,
	uint64_t data_dimension,
	uint64_t dimension,
	uint64_t length,
	uint64_t degree,
	uint64_t full_sig_len,
	uint64_t sig_stride,
	uint64_t path_flat_len,
	T* __restrict__ workspace,
	bool scalar_term,
	uint64_t batch_offset,
	uint64_t batch_chunk_size
) {
	const uint64_t local_batch_idx = cuda_batch_index();
	if (local_batch_idx >= batch_chunk_size) return;
	const uint64_t batch_idx = batch_offset + local_batch_idx;
	const int tid = threadIdx.x;
	const int nthreads = blockDim.x;

	const T* my_path = path + batch_idx * path_flat_len;
	const T* my_correction = correction == nullptr ? nullptr
		: correction + batch_idx * correction_batch_stride;
	T* my_out = out + batch_idx * sig_stride;
	T* acc = workspace + local_batch_idx * 5 * full_sig_len;
	T* local = acc + full_sig_len;
	T* local_log = local + full_sig_len;
	T* power_prev = local_log + full_sig_len;
	T* power_curr = power_prev + full_sig_len;

	build_correction_block_(my_path, 0, local_log, my_correction, correction_len,
		data_dimension, dimension, degree, level_index);
	tensor_exp_block_(local_log, acc, power_prev, power_curr, dimension, degree, level_index);

	for (uint64_t step = 1; step + 1 < length; ++step) {
		const T* seg_corr = my_correction + step * correction_segment_stride;
		build_correction_block_(my_path, step, local_log, seg_corr, correction_len,
			data_dimension, dimension, degree, level_index);
		tensor_exp_block_(local_log, local, power_prev, power_curr, dimension, degree, level_index);
		sig_combine_block_(acc, local, degree, level_index);
	}

	if (scalar_term) {
		for (uint64_t i = tid; i < full_sig_len; i += nthreads) my_out[i] = acc[i];
	} else {
		for (uint64_t i = 1 + tid; i < full_sig_len; i += nthreads) my_out[i - 1] = acc[i];
	}
}

template<typename T>
__global__ void signature_endpoint_ker(
	const T* path,
	T* out,
	uint64_t t_dimension,
	uint64_t t_length,
	uint64_t sig_stride,
	uint64_t output_size,
	SignaturePath<T> input,
	bool scalar_term
) {
	for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		i < output_size; i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
		const uint64_t word = i % sig_stride;
		if (scalar_term && word == 0) { out[i] = T(1); continue; }
		if (t_length <= 1) { out[i] = T(0); continue; }
		const uint64_t batch = i / sig_stride;
		const T* batch_path = path + batch * input.stride;
		if (t_dimension == 1) {
			const T displacement = batch_path[t_length - 1] - batch_path[0];
			T value = T(1);
			const uint64_t level = word + (scalar_term ? 0 : 1);
			for (uint64_t k = 1; k <= level; ++k)
				value *= displacement * d_recip_rt<T>(static_cast<int>(k));
			out[i] = value;
		} else {
			const int letter = static_cast<int>(word - (scalar_term ? 1 : 0));
			out[i] = input.at(batch_path, static_cast<int>(t_length - 1), letter)
				- input.at(batch_path, 0, letter);
		}
	}
}

template<typename T>
void signature_cuda_core_(
	const T* path,
	T* out,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t length,
	uint64_t degree,
	bool scalar_term,
	uint64_t data_dimension,
	const T* correction,
	uint64_t correction_len,
	uint64_t correction_batch_stride,
	uint64_t correction_segment_stride,
	bool time_aug = false,
	bool lead_lag = false,
	T end_time = T(1)
) {
	const uint64_t t_dimension = (correction_len == 0)
		? ((lead_lag ? 2 * dimension : dimension) + (time_aug ? 1 : 0))
		: dimension;
	const uint64_t t_length = (correction_len == 0 && lead_lag) ? (2 * length - 1) : length;
	const uint64_t full_sig_len = host_sig_length(t_dimension, degree);
	const uint64_t sig_stride = scalar_term ? full_sig_len : full_sig_len - 1;
	const uint64_t path_flat_len = dimension * length;

	if (t_length <= 1 || degree <= 1 || (t_dimension == 1 && correction_len == 0)) {
		const size_t output_size = checked_cuda_size_mul(
			static_cast<size_t>(batch_size), static_cast<size_t>(sig_stride),
			"CUDA signature endpoint output");
		if (output_size == 0) return;
		if (t_length <= 1 && !scalar_term) {
			CUDA_CHECK(cudaMemset(out, 0, checked_cuda_size_mul(
				output_size, sizeof(T), "CUDA signature trivial output")));
			return;
		}
		const SignaturePath<T> input = {
			dimension, path_flat_len,
			correction_len == 0 ? time_aug : false,
			correction_len == 0 ? lead_lag : false,
			t_length > 1 ? end_time / T(t_length - 1) : T(0)
		};
		signature_endpoint_ker<T><<<make_cuda_1d_grid(output_size, 128), 128>>>(
			path, out, t_dimension, t_length, sig_stride, output_size, input, scalar_term);
		check_cuda_kernel_launch();
		return;
	}

	if (correction_len != 0) {
		auto level_index_host = std::make_unique<uint64_t[]>(degree + 2);
		host_populate_level_index(level_index_host.get(), dimension, degree + 2);
		const size_t level_index_bytes = (degree + 2) * sizeof(uint64_t);
		CudaBuf<uint64_t> d_level_index(level_index_bytes);
		CUDA_CHECK(cudaMemcpy(d_level_index.get(), level_index_host.get(), level_index_bytes, cudaMemcpyHostToDevice));
		const size_t workspace_row = checked_cuda_size_mul(
			5, static_cast<size_t>(full_sig_len), "CUDA signature correction workspace");
		CudaBatchWorkspace<T> workspace(batch_size, workspace_row, "CUDA signature correction workspace");
		const unsigned int threads_per_block = std::min(host_choose_threads_per_block(full_sig_len), 128u);
		for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
			const auto batch_chunk = make_cuda_batch_grid_chunk(1, batch_size, batch_offset, workspace.capacity());
			signature_correction_ker<T><<<batch_chunk.grid, threads_per_block>>>(
				path, out, correction, correction_len,
				correction_batch_stride, correction_segment_stride,
				d_level_index.get(), data_dimension, dimension, length, degree,
				full_sig_len, sig_stride, path_flat_len, workspace.get(),
				scalar_term, batch_chunk.offset, batch_chunk.size);
			batch_offset += batch_chunk.size;
		}
		check_cuda_kernel_launch();
		return;
	}

	const SignaturePath<T> input = {
		dimension, path_flat_len, time_aug, lead_lag,
		t_length > 1 ? end_time / T(t_length - 1) : T(0)
	};
	const int steps = static_cast<int>(t_length - 1);
	const int dim = static_cast<int>(t_dimension);

	if (cuda_horner::try_forward(path, out, batch_size, dim, static_cast<int>(degree),
		steps, sig_stride, input, scalar_term)) return;

	if (degree > MAX_GENERIC_DEGREE)
		throw std::invalid_argument(
			"signature on CUDA requires degree <= 64. "
			"Use CPU or reduce the truncation level.");

	auto li = std::make_unique<uint64_t[]>(degree + 2);
	host_populate_level_index(li.get(), t_dimension, degree + 2);

	const int requested_chunk = (steps < SIG_CHUNK) ? steps : SIG_CHUNK;
	const size_t bytes_per_step = checked_cuda_size_mul(
		static_cast<size_t>(t_dimension), sizeof(T), "CUDA signature");
	const size_t requested_smem = checked_cuda_size_mul(
		static_cast<size_t>(requested_chunk), bytes_per_step, "CUDA signature");
	CudaSharedMemoryLimits smem_limits = { CUDA_BASE_DYNAMIC_SMEM, CUDA_BASE_DYNAMIC_SMEM };
	if (requested_smem > CUDA_BASE_DYNAMIC_SMEM)
		smem_limits = cuda_shared_memory_limits();
	const size_t max_chunk = smem_limits.optin_bytes / bytes_per_step;
	const bool shared_cache_candidate = max_chunk != 0;
	const int chunk_size = shared_cache_candidate
		? static_cast<int>(std::min<size_t>(static_cast<size_t>(requested_chunk), max_chunk))
		: 1;
	const size_t smem = shared_cache_candidate
		? checked_cuda_size_mul(static_cast<size_t>(chunk_size), bytes_per_step, "CUDA signature")
		: 0;

	const uint64_t level_size = host_power(t_dimension, degree);
	const uint64_t level_offset = scalar_term ? li[degree] : li[degree] - 1;
	const unsigned int block = level_size < 128 ? 32 : 128;
	const uint64_t grid_x = (level_size + block - 1) / block;
	const bool use_shared_cache = shared_cache_candidate
		&& (smem <= CUDA_BASE_DYNAMIC_SMEM
			|| try_configure_dynamic_smem(signature_per_word_generic_ker<T, true>, smem, smem_limits));

	for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
		const auto batch_chunk = make_cuda_batch_grid_chunk(grid_x, batch_size, batch_offset);
		if (use_shared_cache) {
			signature_per_word_generic_ker<T, true><<<batch_chunk.grid, block, smem>>>(
				path, out, dim, steps, chunk_size, static_cast<int>(degree),
				sig_stride, level_offset, level_size, input, scalar_term,
				batch_chunk.offset, batch_chunk.size);
		} else {
			signature_per_word_generic_ker<T, false><<<batch_chunk.grid, block>>>(
				path, out, dim, steps, 1, static_cast<int>(degree),
				sig_stride, level_offset, level_size, input, scalar_term,
				batch_chunk.offset, batch_chunk.size);
		}
		batch_offset += batch_chunk.size;
	}
	check_cuda_kernel_launch();
}

template<typename T>
void signature_cuda_(
	const T* path,
	T* out,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t length,
	uint64_t degree,
	bool time_aug,
	bool lead_lag,
	T end_time,
	bool scalar_term,
	const T* correction,
	uint64_t correction_len,
	uint64_t correction_batch_stride,
	uint64_t correction_segment_stride,
	int method,
	uint64_t ps_split
) {
	if (signature_method::use_prefix_suffix<T>(method, ps_split, batch_size, dimension, length, degree,
		time_aug, lead_lag, correction_len, true, false)) {
		if (correction_len) {
			if (!dimension) throw std::invalid_argument("signature_cuda received path of dimension 0");
			validate_signature_correction_args_cuda_(correction, correction_len, dimension, degree, lead_lag);
			signature_prefix_suffix_correction_cuda<false, T>(path, out, nullptr, batch_size, dimension, length, degree,
				time_aug, end_time, scalar_term, nullptr, ps_split, correction, correction_len, correction_batch_stride, correction_segment_stride);
			return;
		}
		signature_prefix_suffix_cuda(path, out, batch_size, dimension, length, degree,
			time_aug, lead_lag, end_time, scalar_term, nullptr, ps_split);
		return;
	}
	if (dimension == 0) throw std::invalid_argument("signature_cuda received path of dimension 0");
	validate_signature_correction_args_cuda_(correction, correction_len, dimension, degree, lead_lag);
	if (batch_size == 0) return;

	if (correction_len != 0 && (time_aug || lead_lag)) {
		const uint64_t t_dimension = (lead_lag ? 2 * dimension : dimension) + (time_aug ? 1 : 0);
		const uint64_t t_length = lead_lag ? 2 * length - 1 : length;
		const size_t path_stride = checked_cuda_size_mul(
			static_cast<size_t>(length), static_cast<size_t>(dimension), "CUDA signature transformed path");
		const size_t transformed_stride = checked_cuda_size_mul(
			static_cast<size_t>(t_length), static_cast<size_t>(t_dimension), "CUDA signature transformed path");
		const uint64_t full_sig_len = host_sig_length(t_dimension, degree);
		const uint64_t sig_stride = scalar_term ? full_sig_len : full_sig_len - 1;
		CudaBatchWorkspace<T> transformed(batch_size, transformed_stride, "CUDA signature transformed path");
		for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
			const auto chunk = make_cuda_batch_grid_chunk(1, batch_size, batch_offset, transformed.capacity());
			cu_transform_path_<T>(path + chunk.offset * path_stride, transformed.get(), chunk.size,
				dimension, length, time_aug, lead_lag, end_time);
			signature_cuda_core_<T>(transformed.get(), out + chunk.offset * sig_stride, chunk.size,
				t_dimension, t_length, degree, scalar_term, dimension,
				correction + chunk.offset * correction_batch_stride, correction_len,
				correction_batch_stride, correction_segment_stride);
			batch_offset += chunk.size;
		}
	} else {
		signature_cuda_core_<T>(path, out, batch_size, dimension, length, degree,
			scalar_term, dimension, correction, correction_len,
			correction_batch_stride, correction_segment_stride, time_aug, lead_lag, end_time);
	}
}

template<typename T>
__global__ void sig_backprop_correction_ker(
	const T* __restrict__ path,
	T* __restrict__ out,
	const T* __restrict__ sig_derivs,
	const T* __restrict__ sig,
	const T* __restrict__ correction,
	uint64_t correction_len,
	uint64_t correction_batch_stride,
	uint64_t correction_segment_stride,
	const uint64_t* __restrict__ level_index,
	uint64_t data_dimension,
	uint64_t dimension,
	uint64_t length,
	uint64_t degree,
	uint64_t full_sig_len,
	uint64_t sig_stride,
	uint64_t path_flat_len,
	T* __restrict__ workspace,
	bool scalar_term,
	uint64_t batch_offset,
	uint64_t batch_chunk_size
) {
	const uint64_t local_batch_idx = cuda_batch_index();
	if (local_batch_idx >= batch_chunk_size) return;
	const uint64_t batch_idx = batch_offset + local_batch_idx;
	const int tid = threadIdx.x;
	const int nthreads = blockDim.x;

	const T* my_path = path + batch_idx * path_flat_len;
	const T* my_correction = correction + batch_idx * correction_batch_stride;
	T* my_out = out + batch_idx * path_flat_len;
	const T* my_sig = sig + batch_idx * sig_stride;
	const T* my_derivs = sig_derivs + batch_idx * sig_stride;

	const uint64_t arrays_per_batch = degree + 12;
	T* base = workspace + local_batch_idx * arrays_per_batch * full_sig_len;
	T* sig_work = base;
	T* derivs_work = sig_work + full_sig_len;
	T* local_derivs = derivs_work + full_sig_len;
	T* local_log_derivs = local_derivs + full_sig_len;
	T* local_log = local_log_derivs + full_sig_len;
	T* inverse_correction = local_log + full_sig_len;
	T* local_sig = inverse_correction + full_sig_len;
	T* inverse_local_sig = local_sig + full_sig_len;
	T* power_prev = inverse_local_sig + full_sig_len;
	T* power_curr = power_prev + full_sig_len;
	T* p_all = power_curr + full_sig_len;
	T* d_p = p_all + degree * full_sig_len;
	T* d_p_next = d_p + full_sig_len;

	for (uint64_t i = tid; i < path_flat_len; i += nthreads) my_out[i] = T(0);
	__syncthreads();

	if (scalar_term) {
		for (uint64_t i = tid; i < full_sig_len; i += nthreads) {
			sig_work[i] = my_sig[i];
			derivs_work[i] = my_derivs[i];
		}
	} else {
		if (tid == 0) { sig_work[0] = T(1); derivs_work[0] = T(0); }
		for (uint64_t i = 1 + tid; i < full_sig_len; i += nthreads) {
			sig_work[i] = my_sig[i - 1];
			derivs_work[i] = my_derivs[i - 1];
		}
	}
	__syncthreads();

	for (int64_t seg = static_cast<int64_t>(length) - 2; seg >= 0; --seg) {
		const T* seg_corr = my_correction + static_cast<uint64_t>(seg) * correction_segment_stride;
		build_correction_block_(my_path, static_cast<uint64_t>(seg), local_log, seg_corr, correction_len,
			data_dimension, dimension, degree, level_index);
		tensor_exp_block_(local_log, local_sig, power_prev, power_curr, dimension, degree, level_index);

		if (tid == 0) inverse_correction[0] = T(0);
		for (uint64_t i = 1 + tid; i < full_sig_len; i += nthreads) inverse_correction[i] = -local_log[i];
		__syncthreads();

		tensor_exp_block_(inverse_correction, inverse_local_sig, power_prev, power_curr, dimension, degree, level_index);
		sig_combine_block_(sig_work, inverse_local_sig, degree, level_index);
		uncombine_sig_deriv_block_(sig_work, local_sig, derivs_work, local_derivs, degree, level_index, full_sig_len);
		tensor_exp_backprop_block_(local_log_derivs, local_derivs, local_log, p_all, d_p, d_p_next,
			dimension, degree, level_index, full_sig_len);

		for (uint64_t d = tid; d < dimension; d += nthreads) {
			const T value = local_log_derivs[level_index[1] + d];
			my_out[(static_cast<uint64_t>(seg) + 1) * dimension + d] += value;
			my_out[static_cast<uint64_t>(seg) * dimension + d] -= value;
		}
		__syncthreads();
	}
}

// Exported helper used by cu_prefix_suffix.cu as well.
template<typename T>
void signature_degree_two_backprop_cuda(
	const T* path, const T* deriv, T* out, uint64_t batch,
	uint64_t dimension, uint64_t length, uint64_t sig_stride, bool scalar, cudaStream_t stream
) {
	const SignaturePath<T> input = { dimension, length * dimension, false, false, T(0) };
	cuda_horner::backward_degree_two<T>(path, deriv, out, batch,
		static_cast<int>(dimension), static_cast<int>(length), sig_stride, input, scalar, stream);
}

template void signature_degree_two_backprop_cuda(const float*, const float*, float*, uint64_t, uint64_t, uint64_t, uint64_t, bool, cudaStream_t);
template void signature_degree_two_backprop_cuda(const double*, const double*, double*, uint64_t, uint64_t, uint64_t, uint64_t, bool, cudaStream_t);

template<typename T>
void sig_backprop_cuda_stream_(
	const T* path,
	T* out,
	const T* sig_derivs,
	const T* sig,
	uint64_t batch_size,
	uint64_t data_dimension,
	uint64_t orig_length,
	uint64_t degree,
	bool scalar_term,
	bool time_aug,
	bool lead_lag,
	T end_time,
	cudaStream_t stream
) {
	if (data_dimension == 0)
		throw std::invalid_argument("sig_backprop_cuda received path of dimension 0");
	if (orig_length <= 1 || degree == 0) {
		CUDA_CHECK(cudaMemsetAsync(
			out, 0, batch_size * orig_length * data_dimension * sizeof(T), stream));
		check_cuda_kernel_launch();
		return;
	}

	const uint64_t t_dimension = (lead_lag ? 2 * data_dimension : data_dimension) + (time_aug ? 1 : 0);
	const uint64_t t_length = lead_lag ? (2 * orig_length - 1) : orig_length;
	const uint64_t full_sig_len = host_sig_length(t_dimension, degree);
	const uint64_t sig_stride = scalar_term ? full_sig_len : full_sig_len - 1;

	if (degree == 1 || t_dimension == 1) {
		const size_t total = checked_cuda_size_mul(batch_size,
			checked_cuda_size_mul(orig_length, data_dimension, "CUDA signature endpoint backprop"),
			"CUDA signature endpoint backprop");
		cuda_horner::endpoint_backward_kernel<T><<<make_cuda_1d_grid(total, 256), 256, 0, stream>>>(
			out, sig, sig_derivs, data_dimension, orig_length, degree, sig_stride, total, lead_lag, scalar_term);
		check_cuda_kernel_launch();
		return;
	}

	if (degree > MAX_GENERIC_DEGREE)
		throw std::invalid_argument(
			"sig_backprop on CUDA requires degree <= 64. "
			"Use CPU or reduce the truncation level.");

	const int t_steps = static_cast<int>(t_length - 1);
	const int t_dim = static_cast<int>(t_dimension);
	const SignaturePath<T> input = {
		data_dimension, orig_length * data_dimension, time_aug, lead_lag,
		t_length > 1 ? end_time / T(t_length - 1) : T(0)
	};

	if (cuda_horner::try_backward(path, out, sig, sig_derivs, batch_size, t_dim,
		static_cast<int>(degree), t_steps, sig_stride, input, scalar_term, stream)) {
		return;
	}

	// Generic runtime-degree fallback (e.g., degree > 16 or huge dim exceeding shared memory)
	const size_t inc_grad_row = checked_cuda_size_mul(
		static_cast<size_t>(t_steps), static_cast<size_t>(t_dimension), "CUDA signature backprop");
	CudaBatchWorkspace<T> inc_workspace(batch_size, inc_grad_row, "CUDA signature backprop");
	T* d_inc_grads = inc_workspace.get();

	auto level_index = std::make_unique<uint64_t[]>(degree + 2);
	host_populate_level_index(level_index.get(), t_dimension, degree + 2);
	unsigned int block = 128;
	const int requested_chunk = (t_steps < BWD_CHUNK) ? t_steps : BWD_CHUNK;
	const size_t bytes_per_vector = checked_cuda_size_mul(
		static_cast<size_t>(t_dimension), sizeof(T), "CUDA signature backprop");
	const size_t requested_vectors = checked_cuda_size_add(
		static_cast<size_t>(requested_chunk), block / 32, "CUDA signature backprop");
	const size_t requested_smem = checked_cuda_size_mul(
		requested_vectors, bytes_per_vector, "CUDA signature backprop");
	CudaSharedMemoryLimits smem_limits = { CUDA_BASE_DYNAMIC_SMEM, CUDA_BASE_DYNAMIC_SMEM };
	if (requested_smem > CUDA_BASE_DYNAMIC_SMEM)
		smem_limits = cuda_shared_memory_limits();
	size_t max_vectors = bytes_per_vector == 0 ? 0 : smem_limits.optin_bytes / bytes_per_vector;
	while (block > 32 && max_vectors <= block / 32) block /= 2;
	const unsigned int num_warps = block / 32;
	const bool shared_cache_candidate = max_vectors > num_warps;
	const int chunk_size = shared_cache_candidate
		? static_cast<int>(std::min<size_t>(static_cast<size_t>(requested_chunk), max_vectors - num_warps))
		: 1;
	const size_t smem_size = shared_cache_candidate
		? checked_cuda_size_mul(checked_cuda_size_add(static_cast<size_t>(chunk_size), num_warps,
			"CUDA signature backprop"), bytes_per_vector, "CUDA signature backprop")
		: 0;
	const bool use_shared = shared_cache_candidate
		&& (smem_size <= CUDA_BASE_DYNAMIC_SMEM
			|| try_configure_dynamic_smem(sig_backprop_per_word_generic_ker<T, true>, smem_size, smem_limits));
	const size_t orig_path_stride = checked_cuda_size_mul(
		static_cast<size_t>(orig_length), static_cast<size_t>(data_dimension), "CUDA signature backprop");
	const int convert_block = 256;
	const unsigned int convert_grid_x = static_cast<unsigned int>((orig_path_stride + convert_block - 1) / convert_block);

	for (uint64_t outer_offset = 0; outer_offset < batch_size;) {
		const uint64_t outer_size = std::min<uint64_t>(inc_workspace.capacity(), batch_size - outer_offset);
		const size_t chunk_bytes = checked_cuda_size_mul(
			checked_cuda_size_mul(static_cast<size_t>(outer_size), inc_grad_row, "CUDA signature backprop"),
			sizeof(T), "CUDA signature backprop");
		CUDA_CHECK(cudaMemsetAsync(d_inc_grads, 0, chunk_bytes, stream));

		for (uint64_t k = 1; k <= degree; ++k) {
			const uint64_t level_size = host_power(t_dimension, k);
			const uint64_t level_offset = scalar_term ? level_index[k] : level_index[k] - 1;
			const unsigned int grid_x = static_cast<unsigned int>((level_size + block - 1) / block);
			const auto batch_chunk = make_cuda_batch_grid_chunk(grid_x, batch_size, outer_offset, outer_size);
			if (use_shared) {
				sig_backprop_per_word_generic_ker<T, true><<<batch_chunk.grid, block, smem_size, stream>>>(
					path, sig, sig_derivs, d_inc_grads, t_dim, t_steps, chunk_size, static_cast<int>(k),
					sig_stride, level_offset, level_size, input, scalar_term, batch_chunk.offset, batch_chunk.size);
			} else {
				sig_backprop_per_word_generic_ker<T, false><<<batch_chunk.grid, block, 0, stream>>>(
					path, sig, sig_derivs, d_inc_grads, t_dim, t_steps, 1, static_cast<int>(k),
					sig_stride, level_offset, level_size, input, scalar_term, batch_chunk.offset, batch_chunk.size);
			}
		}

		const auto convert_chunk = make_cuda_batch_grid_chunk(convert_grid_x, batch_size, outer_offset, outer_size);
		increment_to_path_grad_batch_ker<T><<<convert_chunk.grid, convert_block, 0, stream>>>(
			d_inc_grads, out, static_cast<int>(orig_length), t_dim, input, convert_chunk.offset, convert_chunk.size);
		outer_offset += outer_size;
	}
	check_cuda_kernel_launch();
}

template<typename T>
void sig_backprop_cuda_correction_(
	const T* path,
	T* out,
	const T* sig_derivs,
	const T* sig,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t length,
	uint64_t degree,
	bool scalar_term,
	uint64_t data_dimension,
	const T* correction,
	uint64_t correction_len,
	uint64_t correction_batch_stride,
	uint64_t correction_segment_stride
) {
	const uint64_t full_sig_len = host_sig_length(dimension, degree);
	const uint64_t sig_stride = scalar_term ? full_sig_len : full_sig_len - 1;
	const uint64_t path_flat_len = dimension * length;
	if (length <= 1 || degree == 0) {
		CUDA_CHECK(cudaMemset(out, 0, batch_size * path_flat_len * sizeof(T)));
		return;
	}
	auto level_index_host = std::make_unique<uint64_t[]>(degree + 2);
	host_populate_level_index(level_index_host.get(), dimension, degree + 2);
	const size_t level_index_bytes = (degree + 2) * sizeof(uint64_t);
	CudaBuf<uint64_t> d_level_index(level_index_bytes);
	CUDA_CHECK(cudaMemcpy(d_level_index.get(), level_index_host.get(), level_index_bytes, cudaMemcpyHostToDevice));
	const size_t workspace_row = checked_cuda_size_mul(
		static_cast<size_t>(degree + 12), static_cast<size_t>(full_sig_len),
		"CUDA signature backprop correction workspace");
	CudaBatchWorkspace<T> workspace(batch_size, workspace_row, "CUDA signature backprop correction workspace");
	int minimum_grid = 0, occupancy_threads = 0;
	CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(&minimum_grid, &occupancy_threads, sig_backprop_correction_ker<T>));
	const unsigned int threads_per_block = std::min(
		host_choose_threads_per_block(full_sig_len), static_cast<unsigned int>(occupancy_threads));
	for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
		const auto batch_chunk = make_cuda_batch_grid_chunk(1, batch_size, batch_offset, workspace.capacity());
		sig_backprop_correction_ker<T><<<batch_chunk.grid, threads_per_block>>>(
			path, out, sig_derivs, sig, correction, correction_len,
			correction_batch_stride, correction_segment_stride,
			d_level_index.get(), data_dimension, dimension, length, degree,
			full_sig_len, sig_stride, path_flat_len, workspace.get(),
			scalar_term, batch_chunk.offset, batch_chunk.size);
		batch_offset += batch_chunk.size;
	}
	check_cuda_kernel_launch();
}

template<typename T>
void sig_backprop_cuda_(
	const T* path,
	T* out,
	const T* sig_derivs,
	const T* sig,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t length,
	uint64_t degree,
	bool time_aug,
	bool lead_lag,
	T end_time,
	bool scalar_term,
	const T* correction,
	uint64_t correction_len,
	uint64_t correction_batch_stride,
	uint64_t correction_segment_stride,
	int method,
	uint64_t ps_split
) {
	if (signature_method::use_prefix_suffix<T>(method, ps_split, batch_size, dimension, length, degree,
		time_aug, lead_lag, correction_len, true, true)) {
		if (correction_len) {
			if (!dimension) throw std::invalid_argument("sig_backprop_cuda received path of dimension 0");
			validate_signature_correction_args_cuda_(correction, correction_len, dimension, degree, lead_lag);
			signature_prefix_suffix_correction_cuda<true, T>(path, out, sig_derivs, batch_size, dimension, length, degree,
				time_aug, end_time, scalar_term, nullptr, ps_split, correction, correction_len, correction_batch_stride, correction_segment_stride);
			return;
		}
		signature_prefix_suffix_backprop_cuda(path, out, sig_derivs, batch_size, dimension, length, degree,
			time_aug, lead_lag, end_time, scalar_term, nullptr, ps_split);
		return;
	}
	if (dimension == 0) throw std::invalid_argument("sig_backprop_cuda received path of dimension 0");
	validate_signature_correction_args_cuda_(correction, correction_len, dimension, degree, lead_lag);
	if (batch_size == 0) return;

	if (correction_len != 0) {
		if (time_aug || lead_lag) {
			const uint64_t t_dimension = (lead_lag ? 2 * dimension : dimension) + (time_aug ? 1 : 0);
			const uint64_t t_length = lead_lag ? 2 * length - 1 : length;
			const size_t path_stride = checked_cuda_size_mul(
				static_cast<size_t>(length), static_cast<size_t>(dimension), "CUDA signature backprop transformed path");
			const size_t transformed_stride = checked_cuda_size_mul(
				static_cast<size_t>(t_length), static_cast<size_t>(t_dimension), "CUDA signature backprop transformed path");
			const size_t workspace_row = checked_cuda_size_mul(2, transformed_stride, "CUDA signature backprop transformed path");
			const uint64_t full_sig_len = host_sig_length(t_dimension, degree);
			const uint64_t sig_stride = scalar_term ? full_sig_len : full_sig_len - 1;
			CudaBatchWorkspace<T> transformed(batch_size, workspace_row, "CUDA signature backprop transformed path");
			T* transformed_derivs = transformed.get() + transformed.capacity() * transformed_stride;
			for (uint64_t batch_offset = 0; batch_offset < batch_size;) {
				const auto chunk = make_cuda_batch_grid_chunk(1, batch_size, batch_offset, transformed.capacity());
				cu_transform_path_<T>(path + chunk.offset * path_stride, transformed.get(), chunk.size,
					dimension, length, time_aug, lead_lag, end_time);
				sig_backprop_cuda_correction_<T>(transformed.get(), transformed_derivs,
					sig_derivs + chunk.offset * sig_stride, sig + chunk.offset * sig_stride,
					chunk.size, t_dimension, t_length, degree, scalar_term, dimension,
					correction + chunk.offset * correction_batch_stride, correction_len,
					correction_batch_stride, correction_segment_stride);
				cu_transform_path_backprop_<T>(transformed_derivs, out + chunk.offset * path_stride, chunk.size,
					dimension, length, time_aug, lead_lag, end_time);
				batch_offset += chunk.size;
			}
		} else {
			sig_backprop_cuda_correction_<T>(path, out, sig_derivs, sig, batch_size, dimension, length, degree,
				scalar_term, dimension, correction, correction_len, correction_batch_stride, correction_segment_stride);
		}
		return;
	}

	sig_backprop_cuda_stream_<T>(path, out, sig_derivs, sig, batch_size, dimension, length, degree,
		scalar_term, time_aug, lead_lag, end_time, nullptr);
}

void release_signature_horner_workspaces() {
	cuda_horner::signature_horner_workspaces().release();
}

#include "cu_macros.h"

extern "C" {

	CUSIG_API int signature_cuda_f(
		const float* path, float* out,
		uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree,
		bool time_aug, bool lead_lag, float end_time,
		bool scalar_term,
		const float* correction, uint64_t correction_len,
		uint64_t correction_batch_stride, uint64_t correction_segment_stride,
		int method, uint64_t ps_split
	) noexcept {
		CUDA_SAFE_CALL(signature_cuda_<float>(path, out, batch_size, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term, correction, correction_len, correction_batch_stride, correction_segment_stride, method, ps_split));
	}

	CUSIG_API int signature_cuda_d(
		const double* path, double* out,
		uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree,
		bool time_aug, bool lead_lag, double end_time,
		bool scalar_term,
		const double* correction, uint64_t correction_len,
		uint64_t correction_batch_stride, uint64_t correction_segment_stride,
		int method, uint64_t ps_split
	) noexcept {
		CUDA_SAFE_CALL(signature_cuda_<double>(path, out, batch_size, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term, correction, correction_len, correction_batch_stride, correction_segment_stride, method, ps_split));
	}

	CUSIG_API int sig_backprop_cuda_f(
		const float* path, float* out,
		const float* sig_derivs, const float* sig,
		uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree,
		bool time_aug, bool lead_lag, float end_time, bool scalar_term,
		const float* correction, uint64_t correction_len,
		uint64_t correction_batch_stride, uint64_t correction_segment_stride,
		int method, uint64_t ps_split
	) noexcept {
		CUDA_SAFE_CALL(sig_backprop_cuda_<float>(path, out, sig_derivs, sig, batch_size, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term, correction, correction_len, correction_batch_stride, correction_segment_stride, method, ps_split));
	}

	CUSIG_API int sig_backprop_cuda_d(
		const double* path, double* out,
		const double* sig_derivs, const double* sig,
		uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree,
		bool time_aug, bool lead_lag, double end_time, bool scalar_term,
		const double* correction, uint64_t correction_len,
		uint64_t correction_batch_stride, uint64_t correction_segment_stride,
		int method, uint64_t ps_split
	) noexcept {
		CUDA_SAFE_CALL(sig_backprop_cuda_<double>(path, out, sig_derivs, sig, batch_size, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term, correction, correction_len, correction_batch_stride, correction_segment_stride, method, ps_split));
	}
}
