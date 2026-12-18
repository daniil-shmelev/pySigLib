/* Copyright 2025 Daniil Shmelev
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

#include "cp_simd_config.h"
#include "hwy/highway.h"
#if defined(CPSIG_CP_SIGNATURE_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CPSIG_CP_SIGNATURE_H_
#undef CPSIG_CP_SIGNATURE_H_
#else
#define CPSIG_CP_SIGNATURE_H_
#endif
#include "cppch.h"
#include <array>
#include <cmath>
#include <cstring>

#include "multithreading.h"
#include "cp_sig_combine.h"
#include "cp_exp_signature.h"

#include "signature_method.h"
#include "cp_path.h"
#include "macros.h"
#include "cp_simd-inl.h"

HWY_BEFORE_NAMESPACE();
namespace cpsig {
namespace HWY_NAMESPACE {

template<std::floating_point T>
void signature_prefix_suffix_(const T* path, T* out, uint64_t batch, uint64_t dimension, uint64_t length, uint64_t degree, bool time_aug, bool lead_lag, T end_time, bool scalar_term, int n_jobs, uint64_t ps_split);

template<std::floating_point T>
void signature_prefix_suffix_backprop_(const T* path, T* out, const T* deriv, const T* final, uint64_t batch, uint64_t dimension, uint64_t length, uint64_t degree, bool time_aug, bool lead_lag, T end_time, bool scalar_term, int n_jobs, uint64_t ps_split);

template<bool Backward, std::floating_point T>
void signature_prefix_suffix_correction_(const T* path, T* out, const T* deriv, uint64_t batch, uint64_t dimension, uint64_t length, uint64_t degree, bool time_aug, T end_time, bool scalar, int n_jobs, uint64_t ps_split, const T* correction, uint64_t correction_len, uint64_t batch_stride, uint64_t segment_stride);

// Keep changes to the selector from changing how the forward kernels are inlined.
template<std::floating_point T>
HWY_NOINLINE bool select_forward_prefix_suffix(int method, uint64_t ps_split, uint64_t batch, uint64_t dimension,
    uint64_t length, uint64_t degree, bool time_aug, bool lead_lag, uint64_t correction_len, int n_jobs) {
    return signature_method::use_prefix_suffix<T>(method, ps_split, batch, dimension, length, degree,
        time_aug, lead_lag, correction_len, false, false, n_jobs);
}

template<typename T>
struct alignas(full_vec_lanes<T> * sizeof(T)) LaneVec {
	T v[full_vec_lanes<T>];
};

template<typename Elem, uint64_t StackBytes>
struct SmallBuf_ {
	static constexpr uint64_t stack_cap = StackBytes >= sizeof(Elem) ? (StackBytes / sizeof(Elem)) : 1;
	Elem stack[stack_cap];
	std::unique_ptr<Elem[]> heap;
	Elem* ptr = stack;

	explicit SmallBuf_(uint64_t count) {
		if (count > stack_cap) {
			heap = std::make_unique<Elem[]>(count);
			ptr = heap.get();
		}
	}
	Elem* data() { return ptr; }
	const Elem* data() const { return ptr; }
};

template<std::floating_point T, uint64_t dim = 0>
void sig_backprop_inplace_(const Path<T>& path, T* out, T* sig_derivs, T* sig, uint64_t degree);

inline void validate_signature_correction_args_(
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

// Build local_log for one segment: zero levels 0..degree, then scatter the
// per-segment correction values (in data-dimension layout) into the augmented
// layout at levels 2..degree. Level 1 is left zero; the caller writes the
// path displacement there. The same function serves the constant-correction
// case (caller passes the same `correction_segment` pointer every step).
template<std::floating_point T>
FORCE_INLINE void apply_segment_correction_(
	T* local_log,
	const T* correction_segment,
	uint64_t correction_len,
	uint64_t data_dimension,
	uint64_t dimension,
	uint64_t degree,
	const uint64_t* level_index
) {
	const uint64_t sig_len = level_index[degree + 1];
	std::fill(local_log, local_log + sig_len, static_cast<T>(0));
	if (correction_segment == nullptr || correction_len == 0)
		return;

	uint64_t offset = 0;
	uint64_t level_size = data_dimension;
	for (uint64_t level = 2; level <= degree; ++level) {
		level_size *= data_dimension;
		if (offset + level_size > correction_len)
			break;

		for (uint64_t word_idx = 0; word_idx < level_size; ++word_idx) {
			const T value = correction_segment[offset + word_idx];
			if (value == static_cast<T>(0))
				continue;

			uint64_t tmp = word_idx;
			uint64_t aug_word_idx = 0;
			uint64_t pow = level_size / data_dimension;
			for (uint64_t pos = 0; pos < level; ++pos) {
				const uint64_t label = tmp / pow;
				tmp -= label * pow;
				if (pos + 1 < level)
					pow /= data_dimension;

				aug_word_idx = aug_word_idx * dimension + label;
			}

			local_log[level_index[level] + aug_word_idx] += value;
		}
		offset += level_size;
	}
}

template<std::floating_point T>
FORCE_INLINE void write_segment_displacement_(
	const Point<T>& prev_pt,
	const Point<T>& next_pt,
	T* local_log,
	uint64_t dimension
) {
	for (uint64_t i = 0; i < dimension; ++i)
		local_log[i + 1] = next_pt[i] - prev_pt[i];
}

template<std::floating_point T>
void signature_correction_inplace_(
	const Path<T>& path,
	T* out,
	uint64_t degree,
	const T* correction,
	uint64_t correction_len,
	uint64_t segment_stride,
	uint64_t sig_len,
	const uint64_t* level_index
) {
	const uint64_t data_dimension = path.data_dimension();
	const uint64_t dimension = path.dimension();

	auto local_log_uptr = std::make_unique<T[]>(sig_len);
	auto local_sig_uptr = std::make_unique<T[]>(sig_len);
	T* local_log = local_log_uptr.get();
	T* local_sig = local_sig_uptr.get();

	Point<T> prev_pt(path.begin());
	Point<T> next_pt(path.begin());
	++next_pt;

	apply_segment_correction_(local_log, correction, correction_len, data_dimension, dimension, degree, level_index);
	write_segment_displacement_(prev_pt, next_pt, local_log, dimension);
	tensor_exp_<T>(local_log, out, dimension, degree);

	if (path.length() == 2)
		return;

	++prev_pt;
	++next_pt;
	Point<T> last_pt(path.end());
	uint64_t step = 1;

	for (; next_pt != last_pt; ++prev_pt, ++next_pt, ++step) {
		const T* seg_corr = correction == nullptr ? nullptr : correction + step * segment_stride;
		apply_segment_correction_(local_log, seg_corr, correction_len, data_dimension, dimension, degree, level_index);
		write_segment_displacement_(prev_pt, next_pt, local_log, dimension);
		tensor_exp_<T>(local_log, local_sig, dimension, degree);
		sig_combine_inplace_(out, local_sig, degree, level_index);
	}
}


// Thin wrapper: computes displacement from two Points, delegates to shared core
template<std::floating_point T>
FORCE_INLINE void linear_signature_(
	const Point<T>& start_pt,
	const Point<T>& end_pt,
	T* out,
	uint64_t dimension,
	uint64_t degree,
	const uint64_t* level_index,
	bool scalar_term = true
) {
	if (scalar_term) out[0] = static_cast<T>(1);
	if (degree == 0) return;
	const uint64_t offset = scalar_term ? 0 : 1;
	for (uint64_t i = 0; i < dimension; ++i)
		out[i + 1 - offset] = end_pt[i] - start_pt[i];

	for (uint64_t level = 2; level <= degree; ++level) {
		T one_over_level = static_cast<T>(1.) / level;
		T* result_ptr = out + level_index[level] - offset;
		const T* const left_end = out + level_index[level] - offset;
		for (const T* left_ptr = out + level_index[level - 1] - offset; left_ptr != left_end; ++left_ptr, result_ptr += dimension) {
			vec_mult_assign(result_ptr, out + 1 - offset, (*left_ptr) * one_over_level, dimension);
		}
	}
}

//////////////////////////////////////////////////////////////////////////////////////////////
// Single-pass fused DFS Horner forward steps (single-path and lane-batched)
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T, uint64_t D>
FORCE_INLINE void step_fwd_m2_single_(T* sig, const T* RESTRICT z, uint64_t dim) {
	const uint64_t d = D ? D : dim;
	const T half = static_cast<T>(0.5);
	T* RESTRICT S1 = sig;
	T* RESTRICT S2 = sig + d;
	for (uint64_t i1 = 0; i1 < d; ++i1) {
		const T z1 = z[i1];
		const T s1 = S1[i1];
		const T u1 = s1 + z1 * half;
		if constexpr (D != 0)
			vec_mult_add_fixed<T, D>(S2 + i1 * D, z, u1);
		else
			vec_mult_add(S2 + i1 * d, z, u1, d);
		S1[i1] = s1 + z1;
	}
}

template<std::floating_point T, uint64_t D>
FORCE_INLINE void step_fwd_m3_single_(T* sig, const T* RESTRICT z, uint64_t dim) {
	const uint64_t d = D ? D : dim;
	const T half = static_cast<T>(0.5);
	const T inv3 = static_cast<T>(1.0 / 3.0);
	T* RESTRICT S1 = sig;
	T* RESTRICT S2 = sig + d;
	T* RESTRICT S3 = sig + d + d * d;
	for (uint64_t i1 = 0; i1 < d; ++i1) {
		const T z1 = z[i1];
		const T s1 = S1[i1];
		const T u1_2 = s1 + z1 * half;
		const T u1_3 = (s1 + z1 * inv3) * half;
		const uint64_t base2 = i1 * d;
		for (uint64_t i2 = 0; i2 < d; ++i2) {
			const uint64_t p2 = base2 + i2;
			const T z2 = z[i2];
			const T s2 = S2[p2];
			const T u2_3 = s2 + u1_3 * z2;
			if constexpr (D != 0)
				vec_mult_add_fixed<T, D>(S3 + p2 * D, z, u2_3);
			else
				vec_mult_add(S3 + p2 * d, z, u2_3, d);
			S2[p2] = s2 + u1_2 * z2;
		}
		S1[i1] = s1 + z1;
	}
}

template<std::floating_point T, uint64_t D>
FORCE_INLINE void step_fwd_m4_single_(T* sig, const T* RESTRICT z, uint64_t dim) {
	const uint64_t d = D ? D : dim;
	const T half = static_cast<T>(0.5);
	const T inv3 = static_cast<T>(1.0 / 3.0);
	const T inv4 = static_cast<T>(0.25);
	T* RESTRICT S1 = sig;
	T* RESTRICT S2 = sig + d;
	T* RESTRICT S3 = sig + d + d * d;
	T* RESTRICT S4 = sig + d + d * d + d * d * d;
	for (uint64_t i1 = 0; i1 < d; ++i1) {
		const T z1 = z[i1];
		const T s1 = S1[i1];
		const T u1_2 = s1 + z1 * half;
		const T u1_3 = (s1 + z1 * inv3) * half;
		const T u1_4 = (s1 + z1 * inv4) * inv3;
		const uint64_t base2 = i1 * d;
		for (uint64_t i2 = 0; i2 < d; ++i2) {
			const uint64_t p2 = base2 + i2;
			const T z2 = z[i2];
			const T s2 = S2[p2];
			const T u2_3 = s2 + u1_3 * z2;
			const T u2_4 = (s2 + u1_4 * z2) * half;
			const uint64_t base3 = p2 * d;
			for (uint64_t i3 = 0; i3 < d; ++i3) {
				const uint64_t p3 = base3 + i3;
				const T z3 = z[i3];
				const T s3 = S3[p3];
				const T u3_4 = s3 + u2_4 * z3;
				if constexpr (D != 0)
					vec_mult_add_fixed<T, D>(S4 + p3 * D, z, u3_4);
				else
					vec_mult_add(S4 + p3 * d, z, u3_4, d);
				S3[p3] = s3 + u2_3 * z3;
			}
			S2[p2] = s2 + u1_2 * z2;
		}
		S1[i1] = s1 + z1;
	}
}

template<std::floating_point T, uint64_t D>
void dfs_fwd_single_(
	T* sig_minus_1,
	const T* RESTRICT z,
	uint64_t dim,
	uint64_t degree,
	const uint64_t* level_index,
	const T* recip,
	uint64_t k,
	uint64_t parent_idx,
	const T* u_prev
) {
	const uint64_t d = D ? D : dim;
	T* Sk = sig_minus_1 + (level_index[k] - 1);
	if (k == degree - 1) {
		T* Sm = sig_minus_1 + (level_index[degree] - 1);
		const T u_pm = u_prev[1];
		const T u_pk = u_prev[0];
		for (uint64_t i = 0; i < d; ++i) {
			const uint64_t idx = parent_idx * d + i;
			const T zi = z[i];
			const T sk = Sk[idx];
			const T uk = sk + u_pm * zi;
			if constexpr (D != 0)
				vec_mult_add_fixed<T, D>(Sm + idx * D, z, uk);
			else
				vec_mult_add(Sm + idx * d, z, uk, d);
			Sk[idx] = sk + u_pk * zi;
		}
		return;
	}
	T u_cur[16];
	const uint64_t rem = degree - k;
	for (uint64_t i = 0; i < d; ++i) {
		const uint64_t idx = parent_idx * d + i;
		const T zi = z[i];
		const T sk = Sk[idx];
		u_cur[0] = sk + u_prev[1] * zi;
		for (uint64_t r = 1; r < rem; ++r)
			u_cur[r] = (sk + u_prev[1 + r] * zi) * recip[r + 1];
		dfs_fwd_single_<T, D>(sig_minus_1, z, dim, degree, level_index, recip, k + 1, idx, u_cur);
		Sk[idx] = sk + u_prev[0] * zi;
	}
}

template<std::floating_point T>
void signature_horner_step_(
	T* sig,
	const T* increments,
	uint64_t dimension,
	uint64_t degree,
	const uint64_t* level_index,
	T* horner_step
)
{
	if (degree == 0) return;
	if (degree == 1) {
		vec_mult_add(sig + 1, increments, static_cast<T>(1.), dimension);
		return;
	}
	if (degree == 2) {
		step_fwd_m2_single_<T, 0>(sig + 1, increments, dimension);
		return;
	}
	if (degree == 3) {
		step_fwd_m3_single_<T, 0>(sig + 1, increments, dimension);
		return;
	}
	if (degree == 4) {
		step_fwd_m4_single_<T, 0>(sig + 1, increments, dimension);
		return;
	}
	if (degree <= 16) {
		T recip[17], u_root[17];
		for (uint64_t level = 1; level <= degree; ++level) {
			recip[level] = static_cast<T>(1) / static_cast<T>(level);
			u_root[level - 1] = recip[level];
		}
		dfs_fwd_single_<T, 0>(sig + 1, increments, dimension, degree, level_index, recip, 1, 0, u_root);
		return;
	}
	// General fallback for degree > 16
	for (int64_t target_level = static_cast<int64_t>(degree); target_level > 1; --target_level) {
		T one_over_level = static_cast<T>(1.) / target_level;
		for (uint64_t i = 0; i < dimension; ++i)
			horner_step[i] = increments[i] * one_over_level;

		for (int64_t left_level = 1, right_level = target_level - 1;
			left_level < target_level - 1;
			++left_level, --right_level) {
			const uint64_t left_level_size = level_index[left_level + 1] - level_index[left_level];
			one_over_level = static_cast<T>(1. / right_level);
			T* sig_ptr = sig + level_index[left_level + 1];
			T* result_ptr = horner_step + level_index[left_level + 2] - level_index[left_level + 1] - dimension;
			for (T* left_ptr = horner_step + left_level_size - 1; left_ptr != horner_step - 1; --left_ptr, result_ptr -= dimension) {
				const T left_over_level = (*left_ptr + *(--sig_ptr)) * one_over_level;
				vec_mult_assign(result_ptr, increments, left_over_level, dimension);
			}
		}

		const uint64_t left_level_size = level_index[target_level] - level_index[target_level - 1];
		T* sig_ptr = sig + level_index[target_level];
		T* result_ptr = sig + level_index[target_level + 1] - dimension;
		for (T* left_ptr = horner_step + left_level_size - 1; left_ptr != horner_step - 1; --left_ptr, result_ptr -= dimension) {
			const T scalar = *left_ptr + *(--sig_ptr);
			vec_mult_add(result_ptr, increments, scalar, dimension);
		}
	}
	vec_mult_add(sig + 1, increments, static_cast<T>(1.), dimension);
}

template<std::floating_point T, uint64_t D>
void signature_horner_single_m3_transposed_(
	const T* path_ptr,
	T* out,
	uint64_t dimension,
	uint64_t length,
	bool scalar_term
) {
	constexpr uint64_t L = full_vec_lanes<T>;
	constexpr uint64_t K = 4;
	const FullSimd<T> desc;
	const uint64_t d = D ? D : dimension;
	const uint64_t d2 = d * d;
	const uint64_t pad2 = (d2 + L - 1) & ~(L - 1);
	const uint64_t vecs2 = pad2 / L;
	if (scalar_term) out[0] = static_cast<T>(1);
	T* S1 = out + (scalar_term ? 1 : 0);
	T* S2 = S1 + d;
	T* S3 = S2 + d2;
	std::memset(S1, 0, (d + d2) * sizeof(T));

	const uint64_t s3_t_vecs = d * vecs2;
	const uint64_t u2_vecs = K * vecs2;
	SmallBuf_<LaneVec<T>, 16384> work_buf(s3_t_vecs + u2_vecs);
	T* s3_t = reinterpret_cast<T*>(work_buf.data());
	T* u2 = reinterpret_cast<T*>(work_buf.data() + s3_t_vecs);
	std::memset(s3_t, 0, s3_t_vecs * sizeof(LaneVec<T>));

	const T half = static_cast<T>(0.5);
	const T inv3 = static_cast<T>(1.0 / 3.0);
	T z_block[K * (D ? D : 16)];
	const uint64_t n_seg = length - 1;
	for (uint64_t t0 = 0; t0 < n_seg; t0 += K) {
		const uint64_t count = std::min<uint64_t>(K, n_seg - t0);
		for (uint64_t s = 0; s < count; ++s) {
			const T* prev = path_ptr + (t0 + s) * d;
			const T* cur = prev + d;
			T* zs = z_block + s * d;
			for (uint64_t c = 0; c < d; ++c) zs[c] = cur[c] - prev[c];
			T* u2_s = u2 + s * pad2;
			for (uint64_t i1 = 0; i1 < d; ++i1) {
				const T z1 = zs[i1], s1 = S1[i1];
				const T u1_2 = s1 + z1 * half;
				const T u1_3 = (s1 + z1 * inv3) * half;
				const uint64_t base2 = i1 * d;
				for (uint64_t i2 = 0; i2 < d; ++i2) {
					const uint64_t p2 = base2 + i2;
					const T z2 = zs[i2], s2 = S2[p2];
					u2_s[p2] = s2 + u1_3 * z2;
					S2[p2] = s2 + u1_2 * z2;
				}
				S1[i1] = s1 + z1;
			}
			for (uint64_t p2 = d2; p2 < pad2; ++p2) u2_s[p2] = static_cast<T>(0);
		}
		if (count == K) {
			const T* u2_0 = u2;
			const T* u2_1 = u2 + pad2;
			const T* u2_2 = u2 + 2 * pad2;
			const T* u2_3 = u2 + 3 * pad2;
			for (uint64_t i3 = 0; i3 < d; ++i3) {
				T* row_t = s3_t + i3 * pad2;
				const auto z0 = hn::Set(desc, z_block[0 * d + i3]);
				const auto z1 = hn::Set(desc, z_block[1 * d + i3]);
				const auto z2 = hn::Set(desc, z_block[2 * d + i3]);
				const auto z3 = hn::Set(desc, z_block[3 * d + i3]);
				for (uint64_t p2 = 0; p2 < pad2; p2 += L) {
					auto acc = hn::Load(desc, row_t + p2);
					acc = hn::MulAdd(hn::Load(desc, u2_0 + p2), z0, acc);
					acc = hn::MulAdd(hn::Load(desc, u2_1 + p2), z1, acc);
					acc = hn::MulAdd(hn::Load(desc, u2_2 + p2), z2, acc);
					acc = hn::MulAdd(hn::Load(desc, u2_3 + p2), z3, acc);
					hn::Store(acc, desc, row_t + p2);
				}
			}
		}
		else {
			for (uint64_t i3 = 0; i3 < d; ++i3) {
				T* row_t = s3_t + i3 * pad2;
				for (uint64_t s = 0; s < count; ++s) {
					const auto zs = hn::Set(desc, z_block[s * d + i3]);
					const T* u2_s = u2 + s * pad2;
					for (uint64_t p2 = 0; p2 < pad2; p2 += L)
						hn::Store(hn::MulAdd(hn::Load(desc, u2_s + p2), zs, hn::Load(desc, row_t + p2)), desc, row_t + p2);
				}
			}
		}
	}
	for (uint64_t p2 = 0; p2 < d2; ++p2) {
		T* dst = S3 + p2 * d;
		for (uint64_t i3 = 0; i3 < d; ++i3)
			dst[i3] = s3_t[i3 * pad2 + p2];
	}
}

template<std::floating_point T, uint64_t Count, uint64_t Offset = 0>
FORCE_INLINE void b1_fwd_i3_fixed_(T* RESTRICT s3_row, T* RESTRICT u3_row, const T* RESTRICT z, T u2_3, T u2_4) {
	constexpr uint64_t rem = Count - Offset;
	if constexpr (rem == 0) {
		return;
	}
	else if constexpr (full_vec_lanes<T> > 1 && rem >= full_vec_lanes<T>) {
		const FullSimd<T> tag;
		const auto zv = hn::LoadU(tag, z + Offset);
		const auto s3 = hn::LoadU(tag, s3_row + Offset);
		hn::StoreU(hn::MulAdd(zv, hn::Set(tag, u2_4), s3), tag, u3_row + Offset);
		hn::StoreU(hn::MulAdd(zv, hn::Set(tag, u2_3), s3), tag, s3_row + Offset);
		b1_fwd_i3_fixed_<T, Count, Offset + full_vec_lanes<T>>(s3_row, u3_row, z, u2_3, u2_4);
	}
	else if constexpr (full_vec_lanes<T> > 4 && rem >= 4) {
		const hn::CappedTag<T, 4> tag;
		const auto zv = hn::LoadU(tag, z + Offset);
		const auto s3 = hn::LoadU(tag, s3_row + Offset);
		hn::StoreU(hn::MulAdd(zv, hn::Set(tag, u2_4), s3), tag, u3_row + Offset);
		hn::StoreU(hn::MulAdd(zv, hn::Set(tag, u2_3), s3), tag, s3_row + Offset);
		b1_fwd_i3_fixed_<T, Count, Offset + 4>(s3_row, u3_row, z, u2_3, u2_4);
	}
	else if constexpr (full_vec_lanes<T> > 2 && rem >= 2 && (HWY_ARCH_X86 || std::is_same_v<T, double>)) {
		const hn::CappedTag<T, 2> tag;
		const auto zv = hn::LoadU(tag, z + Offset);
		const auto s3 = hn::LoadU(tag, s3_row + Offset);
		hn::StoreU(hn::MulAdd(zv, hn::Set(tag, u2_4), s3), tag, u3_row + Offset);
		hn::StoreU(hn::MulAdd(zv, hn::Set(tag, u2_3), s3), tag, s3_row + Offset);
		b1_fwd_i3_fixed_<T, Count, Offset + 2>(s3_row, u3_row, z, u2_3, u2_4);
	}
	else {
		const T s3 = s3_row[Offset];
		const T zv = z[Offset];
		u3_row[Offset] = s3 + u2_4 * zv;
		s3_row[Offset] = s3 + u2_3 * zv;
		b1_fwd_i3_fixed_<T, Count, Offset + 1>(s3_row, u3_row, z, u2_3, u2_4);
	}
}

template<std::floating_point T, uint64_t Count, uint64_t Offset = 0>
FORCE_INLINE T b1_bwd_s1_i3_fixed_(T* RESTRICT s3_row, const T* RESTRICT g3_row, T* RESTRICT u3_row,
	const T* RESTRICT z, T* RESTRICT az1, T u2_3, T u2_4_s) {
	constexpr uint64_t rem = Count - Offset;
	if constexpr (rem == 0) {
		return static_cast<T>(0);
	}
	else if constexpr (full_vec_lanes<T> > 1 && rem >= full_vec_lanes<T>) {
		const FullSimd<T> tag;
		const auto zv = hn::LoadU(tag, z + Offset);
		const auto u23v = hn::Set(tag, u2_3);
		const auto s3 = hn::NegMulAdd(zv, u23v, hn::LoadU(tag, s3_row + Offset));
		hn::StoreU(s3, tag, s3_row + Offset);
		hn::StoreU(hn::MulAdd(zv, hn::Set(tag, u2_4_s), s3), tag, u3_row + Offset);
		const auto g3 = hn::LoadU(tag, g3_row + Offset);
		hn::StoreU(hn::MulAdd(g3, u23v, hn::LoadU(tag, az1 + Offset)), tag, az1 + Offset);
		const T head = hn::ReduceSum(tag, hn::Mul(g3, zv));
		return head + b1_bwd_s1_i3_fixed_<T, Count, Offset + full_vec_lanes<T>>(s3_row, g3_row, u3_row, z, az1, u2_3, u2_4_s);
	}
	else if constexpr (full_vec_lanes<T> > 4 && rem >= 4) {
		const hn::CappedTag<T, 4> tag;
		const auto zv = hn::LoadU(tag, z + Offset);
		const auto u23v = hn::Set(tag, u2_3);
		const auto s3 = hn::NegMulAdd(zv, u23v, hn::LoadU(tag, s3_row + Offset));
		hn::StoreU(s3, tag, s3_row + Offset);
		hn::StoreU(hn::MulAdd(zv, hn::Set(tag, u2_4_s), s3), tag, u3_row + Offset);
		const auto g3 = hn::LoadU(tag, g3_row + Offset);
		hn::StoreU(hn::MulAdd(g3, u23v, hn::LoadU(tag, az1 + Offset)), tag, az1 + Offset);
		const T head = hn::ReduceSum(tag, hn::Mul(g3, zv));
		return head + b1_bwd_s1_i3_fixed_<T, Count, Offset + 4>(s3_row, g3_row, u3_row, z, az1, u2_3, u2_4_s);
	}
	else if constexpr (full_vec_lanes<T> > 2 && rem >= 2 && (HWY_ARCH_X86 || std::is_same_v<T, double>)) {
		const hn::CappedTag<T, 2> tag;
		const auto zv = hn::LoadU(tag, z + Offset);
		const auto u23v = hn::Set(tag, u2_3);
		const auto s3 = hn::NegMulAdd(zv, u23v, hn::LoadU(tag, s3_row + Offset));
		hn::StoreU(s3, tag, s3_row + Offset);
		hn::StoreU(hn::MulAdd(zv, hn::Set(tag, u2_4_s), s3), tag, u3_row + Offset);
		const auto g3 = hn::LoadU(tag, g3_row + Offset);
		hn::StoreU(hn::MulAdd(g3, u23v, hn::LoadU(tag, az1 + Offset)), tag, az1 + Offset);
		const T head = hn::ReduceSum(tag, hn::Mul(g3, zv));
		return head + b1_bwd_s1_i3_fixed_<T, Count, Offset + 2>(s3_row, g3_row, u3_row, z, az1, u2_3, u2_4_s);
	}
	else {
		const T zv = z[Offset];
		const T s3 = s3_row[Offset] - u2_3 * zv;
		s3_row[Offset] = s3;
		u3_row[Offset] = s3 + u2_4_s * zv;
		const T g3 = g3_row[Offset];
		az1[Offset] += g3 * u2_3;
		return g3 * zv + b1_bwd_s1_i3_fixed_<T, Count, Offset + 1>(s3_row, g3_row, u3_row, z, az1, u2_3, u2_4_s);
	}
}

template<std::floating_point T, uint64_t Count, uint64_t Offset = 0>
FORCE_INLINE T b1_bwd_s3_i3_fixed_(T* RESTRICT g3_row, const T* RESTRICT au3_row,
	const T* RESTRICT z, T* RESTRICT az2, T u2_4) {
	constexpr uint64_t rem = Count - Offset;
	if constexpr (rem == 0) {
		return static_cast<T>(0);
	}
	else if constexpr (full_vec_lanes<T> > 1 && rem >= full_vec_lanes<T>) {
		const FullSimd<T> tag;
		const auto a = hn::LoadU(tag, au3_row + Offset);
		hn::StoreU(hn::Add(hn::LoadU(tag, g3_row + Offset), a), tag, g3_row + Offset);
		hn::StoreU(hn::MulAdd(a, hn::Set(tag, u2_4), hn::LoadU(tag, az2 + Offset)), tag, az2 + Offset);
		const T head = hn::ReduceSum(tag, hn::Mul(a, hn::LoadU(tag, z + Offset)));
		return head + b1_bwd_s3_i3_fixed_<T, Count, Offset + full_vec_lanes<T>>(g3_row, au3_row, z, az2, u2_4);
	}
	else if constexpr (full_vec_lanes<T> > 4 && rem >= 4) {
		const hn::CappedTag<T, 4> tag;
		const auto a = hn::LoadU(tag, au3_row + Offset);
		hn::StoreU(hn::Add(hn::LoadU(tag, g3_row + Offset), a), tag, g3_row + Offset);
		hn::StoreU(hn::MulAdd(a, hn::Set(tag, u2_4), hn::LoadU(tag, az2 + Offset)), tag, az2 + Offset);
		const T head = hn::ReduceSum(tag, hn::Mul(a, hn::LoadU(tag, z + Offset)));
		return head + b1_bwd_s3_i3_fixed_<T, Count, Offset + 4>(g3_row, au3_row, z, az2, u2_4);
	}
	else if constexpr (full_vec_lanes<T> > 2 && rem >= 2 && (HWY_ARCH_X86 || std::is_same_v<T, double>)) {
		const hn::CappedTag<T, 2> tag;
		const auto a = hn::LoadU(tag, au3_row + Offset);
		hn::StoreU(hn::Add(hn::LoadU(tag, g3_row + Offset), a), tag, g3_row + Offset);
		hn::StoreU(hn::MulAdd(a, hn::Set(tag, u2_4), hn::LoadU(tag, az2 + Offset)), tag, az2 + Offset);
		const T head = hn::ReduceSum(tag, hn::Mul(a, hn::LoadU(tag, z + Offset)));
		return head + b1_bwd_s3_i3_fixed_<T, Count, Offset + 2>(g3_row, au3_row, z, az2, u2_4);
	}
	else {
		const T a = au3_row[Offset];
		g3_row[Offset] += a;
		az2[Offset] += a * u2_4;
		return a * z[Offset] + b1_bwd_s3_i3_fixed_<T, Count, Offset + 1>(g3_row, au3_row, z, az2, u2_4);
	}
}

template<std::floating_point T, uint64_t D>
void signature_horner_single_m4_transposed_(
	const T* path_ptr,
	T* out,
	uint64_t dimension,
	uint64_t length,
	bool scalar_term
) {
	constexpr uint64_t L = full_vec_lanes<T>;
	constexpr uint64_t K = 4;
	const FullSimd<T> desc;
	const uint64_t d = D ? D : dimension;
	const uint64_t d2 = d * d;
	const uint64_t d3 = d2 * d;
	const uint64_t pad3 = (d3 + L - 1) & ~(L - 1);
	const uint64_t vecs3 = pad3 / L;
	if (scalar_term) out[0] = static_cast<T>(1);
	T* S1 = out + (scalar_term ? 1 : 0);
	T* S2 = S1 + d;
	T* S3 = S2 + d2;
	T* S4 = S3 + d3;
	std::memset(S1, 0, (d + d2 + d3) * sizeof(T));

	// Vector-blocked layout: s4_t[(b * d + i4) * L + lane] is strictly sequential in Step 2.
	const uint64_t s4_t_vecs = vecs3 * d;
	const uint64_t u3_vecs = K * vecs3;
	SmallBuf_<LaneVec<T>, 24576> work_buf(s4_t_vecs + u3_vecs);
	T* s4_t = reinterpret_cast<T*>(work_buf.data());
	T* u3 = reinterpret_cast<T*>(work_buf.data() + s4_t_vecs);
	std::memset(s4_t, 0, s4_t_vecs * sizeof(LaneVec<T>));

	const T half = static_cast<T>(0.5);
	const T inv3 = static_cast<T>(1.0 / 3.0);
	const T inv4 = static_cast<T>(0.25);
	T z_block[K * (D ? D : 16)];
	const uint64_t n_seg = length - 1;
	for (uint64_t t0 = 0; t0 < n_seg; t0 += K) {
		const uint64_t count = std::min<uint64_t>(K, n_seg - t0);
		for (uint64_t s = 0; s < count; ++s) {
			const T* prev = path_ptr + (t0 + s) * d;
			const T* cur = prev + d;
			T* zs = z_block + s * d;
			for (uint64_t c = 0; c < d; ++c) zs[c] = cur[c] - prev[c];
			T* u3_s = u3 + s * pad3;
			for (uint64_t i1 = 0; i1 < d; ++i1) {
				const T z1 = zs[i1], s1 = S1[i1];
				const T u1_2 = s1 + z1 * half;
				const T u1_3 = (s1 + z1 * inv3) * half;
				const T u1_4 = (s1 + z1 * inv4) * inv3;
				const uint64_t base2 = i1 * d;
				for (uint64_t i2 = 0; i2 < d; ++i2) {
					const uint64_t p2 = base2 + i2;
					const T z2 = zs[i2], s2 = S2[p2];
					const T u2_3 = s2 + u1_3 * z2;
					const T u2_4 = (s2 + u1_4 * z2) * half;
					const uint64_t base3 = p2 * d;
					if constexpr (D != 0) {
						b1_fwd_i3_fixed_<T, D>(S3 + base3, u3_s + base3, zs, u2_3, u2_4);
					}
					else {
						for (uint64_t i3 = 0; i3 < d; ++i3) {
							const T z3 = zs[i3], s3 = S3[base3 + i3];
							u3_s[base3 + i3] = s3 + u2_4 * z3;
							S3[base3 + i3] = s3 + u2_3 * z3;
						}
					}
					S2[p2] = s2 + u1_2 * z2;
				}
				S1[i1] = s1 + z1;
			}
			for (uint64_t p3 = d3; p3 < pad3; ++p3) u3_s[p3] = static_cast<T>(0);
		}
		if (count == K) {
			const T* u3_0 = u3;
			const T* u3_1 = u3 + pad3;
			const T* u3_2 = u3 + 2 * pad3;
			const T* u3_3 = u3 + 3 * pad3;
			const T* z0 = z_block;
			const T* z1 = z_block + d;
			const T* z2 = z_block + 2 * d;
			const T* z3 = z_block + 3 * d;
			for (uint64_t b = 0; b < vecs3; ++b) {
				const uint64_t p3 = b * L;
				const auto v0 = hn::Load(desc, u3_0 + p3);
				const auto v1 = hn::Load(desc, u3_1 + p3);
				const auto v2 = hn::Load(desc, u3_2 + p3);
				const auto v3 = hn::Load(desc, u3_3 + p3);
				T* blk = s4_t + b * d * L;
				for (uint64_t i4 = 0; i4 < d; ++i4) {
					T* dst = blk + i4 * L;
					auto acc = hn::Load(desc, dst);
					acc = hn::MulAdd(v0, hn::Set(desc, z0[i4]), acc);
					acc = hn::MulAdd(v1, hn::Set(desc, z1[i4]), acc);
					acc = hn::MulAdd(v2, hn::Set(desc, z2[i4]), acc);
					acc = hn::MulAdd(v3, hn::Set(desc, z3[i4]), acc);
					hn::Store(acc, desc, dst);
				}
			}
		}
		else {
			for (uint64_t b = 0; b < vecs3; ++b) {
				const uint64_t p3 = b * L;
				T* blk = s4_t + b * d * L;
				for (uint64_t s = 0; s < count; ++s) {
					const auto vs = hn::Load(desc, u3 + s * pad3 + p3);
					const T* zs = z_block + s * d;
					for (uint64_t i4 = 0; i4 < d; ++i4) {
						T* dst = blk + i4 * L;
						hn::Store(hn::MulAdd(vs, hn::Set(desc, zs[i4]), hn::Load(desc, dst)), desc, dst);
					}
				}
			}
		}
	}
	for (uint64_t p3 = 0; p3 < d3; ++p3) {
		const uint64_t b = p3 / L, lane = p3 % L;
		const T* blk = s4_t + b * d * L;
		T* dst = S4 + p3 * d;
		for (uint64_t i4 = 0; i4 < d; ++i4)
			dst[i4] = blk[i4 * L + lane];
	}
}

template<std::floating_point T, uint64_t D>
void signature_horner_single_raw_(
	const T* path_ptr,
	T* out,
	uint64_t dimension,
	uint64_t length,
	uint64_t degree,
	bool scalar_term
) {
	const uint64_t d = D ? D : dimension;
	if constexpr (full_vec_lanes<T> > 1) {
		if (length >= 8 && d >= 2 && d <= 16) {
			if (degree == 3) {
				signature_horner_single_m3_transposed_<T, D>(path_ptr, out, d, length, scalar_term);
				return;
			}
			if (degree == 4) {
				signature_horner_single_m4_transposed_<T, D>(path_ptr, out, d, length, scalar_term);
				return;
			}
		}
	}
	if (scalar_term) out[0] = static_cast<T>(1);
	T* const S = out + (scalar_term ? 1 : 0);

	uint64_t level_index_stack[18];
	std::unique_ptr<uint64_t[]> level_index_heap;
	uint64_t* level_index = level_index_stack;
	if (degree > 16) {
		level_index_heap = std::make_unique<uint64_t[]>(degree + 2);
		level_index = level_index_heap.get();
	}
	populate_level_index(level_index, d, degree + 2);
	const uint64_t non_scalar_len = level_index[degree + 1] - 1;

	T z_stack[D ? D : 20];
	std::unique_ptr<T[]> z_heap;
	T* z = z_stack;
	if constexpr (D == 0) {
		if (d > 20) {
			z_heap = std::make_unique<T[]>(d);
			z = z_heap.get();
		}
	}

	// Initialize from first segment directly (avoids full zeroing pass on short paths).
	const T* prev = path_ptr;
	const T* cur = path_ptr + d;
	for (uint64_t i = 0; i < d; ++i) {
		const T inc = cur[i] - prev[i];
		z[i] = inc;
		S[i] = inc;
	}
	for (uint64_t level = 2; level <= degree; ++level) {
		const T inv = static_cast<T>(1) / static_cast<T>(level);
		T* result_ptr = S + (level_index[level] - 1);
		const T* const left_end = result_ptr;
		for (const T* left_ptr = S + (level_index[level - 1] - 1); left_ptr != left_end; ++left_ptr, result_ptr += d)
			vec_mult_assign(result_ptr, z, (*left_ptr) * inv, d);
	}
	if (length == 2) return;

	if (degree == 2) {
		for (uint64_t t = 2; t < length; ++t) {
			prev = cur;
			cur += d;
			for (uint64_t i = 0; i < d; ++i) z[i] = cur[i] - prev[i];
			step_fwd_m2_single_<T, D>(S, z, d);
		}
		return;
	}
	if (degree == 3) {
		for (uint64_t t = 2; t < length; ++t) {
			prev = cur;
			cur += d;
			for (uint64_t i = 0; i < d; ++i) z[i] = cur[i] - prev[i];
			step_fwd_m3_single_<T, D>(S, z, d);
		}
		return;
	}
	if (degree == 4) {
		for (uint64_t t = 2; t < length; ++t) {
			prev = cur;
			cur += d;
			for (uint64_t i = 0; i < d; ++i) z[i] = cur[i] - prev[i];
			step_fwd_m4_single_<T, D>(S, z, d);
		}
		return;
	}
	if (degree <= 16) {
		T recip[17], u_root[17];
		for (uint64_t level = 1; level <= degree; ++level) {
			recip[level] = static_cast<T>(1) / static_cast<T>(level);
			u_root[level - 1] = recip[level];
		}
		for (uint64_t t = 2; t < length; ++t) {
			prev = cur;
			cur += d;
			for (uint64_t i = 0; i < d; ++i) z[i] = cur[i] - prev[i];
			dfs_fwd_single_<T, D>(S, z, d, degree, level_index, recip, 1, 0, u_root);
		}
		return;
	}

	// Fallback for degree > 16
	const uint64_t work_size = level_index[degree] - level_index[degree - 1];
	auto work_uptr = std::make_unique<T[]>(work_size);
	T* const work = work_uptr.get();
	std::vector<T> full_buf;
	T* sig_full = out;
	if (!scalar_term) {
		full_buf.resize(non_scalar_len + 1);
		full_buf[0] = static_cast<T>(1);
		std::memcpy(full_buf.data() + 1, S, non_scalar_len * sizeof(T));
		sig_full = full_buf.data();
	}
	for (uint64_t t = 2; t < length; ++t) {
		prev = cur;
		cur += d;
		for (uint64_t i = 0; i < d; ++i) z[i] = cur[i] - prev[i];
		signature_horner_step_(sig_full, z, d, degree, level_index, work);
	}
	if (!scalar_term)
		std::memcpy(S, full_buf.data() + 1, non_scalar_len * sizeof(T));
}

template<std::floating_point T, uint64_t D>
void signature_horner_single_path_(
	const Path<T>& path,
	T* out,
	uint64_t degree,
	bool scalar_term
) {
	if (!path.time_aug() && !path.lead_lag()) {
		signature_horner_single_raw_<T, D>(path.data(), out, path.dimension(), path.length(), degree, scalar_term);
		return;
	}
	const uint64_t d = D ? D : path.dimension();
	Point<T> prev_pt = path.begin();
	Point<T> next_pt = path.begin();
	++next_pt;

	uint64_t level_index_stack[18];
	std::unique_ptr<uint64_t[]> level_index_heap;
	uint64_t* level_index = level_index_stack;
	if (degree > 16) {
		level_index_heap = std::make_unique<uint64_t[]>(degree + 2);
		level_index = level_index_heap.get();
	}
	populate_level_index(level_index, d, degree + 2);
	linear_signature_(prev_pt, next_pt, out, d, degree, level_index, scalar_term);
	if (path.length() == 2) return;

	T* const S = out + (scalar_term ? 1 : 0);
	T z_stack[D ? D : 20];
	std::unique_ptr<T[]> z_heap;
	T* z = z_stack;
	if constexpr (D == 0) {
		if (d > 20) {
			z_heap = std::make_unique<T[]>(d);
			z = z_heap.get();
		}
	}

	++prev_pt;
	++next_pt;
	Point<T> last_pt(path.end());

	if (degree == 2) {
		for (; next_pt != last_pt; ++prev_pt, ++next_pt) {
			for (uint64_t i = 0; i < d; ++i) z[i] = next_pt[i] - prev_pt[i];
			step_fwd_m2_single_<T, D>(S, z, d);
		}
		return;
	}
	if (degree == 3) {
		for (; next_pt != last_pt; ++prev_pt, ++next_pt) {
			for (uint64_t i = 0; i < d; ++i) z[i] = next_pt[i] - prev_pt[i];
			step_fwd_m3_single_<T, D>(S, z, d);
		}
		return;
	}
	if (degree == 4) {
		for (; next_pt != last_pt; ++prev_pt, ++next_pt) {
			for (uint64_t i = 0; i < d; ++i) z[i] = next_pt[i] - prev_pt[i];
			step_fwd_m4_single_<T, D>(S, z, d);
		}
		return;
	}
	if (degree <= 16) {
		T recip[17], u_root[17];
		for (uint64_t level = 1; level <= degree; ++level) {
			recip[level] = static_cast<T>(1) / static_cast<T>(level);
			u_root[level - 1] = recip[level];
		}
		for (; next_pt != last_pt; ++prev_pt, ++next_pt) {
			for (uint64_t i = 0; i < d; ++i) z[i] = next_pt[i] - prev_pt[i];
			dfs_fwd_single_<T, D>(S, z, d, degree, level_index, recip, 1, 0, u_root);
		}
		return;
	}

	const uint64_t non_scalar_len = level_index[degree + 1] - 1;
	const uint64_t work_size = level_index[degree] - level_index[degree - 1];
	auto work_uptr = std::make_unique<T[]>(work_size);
	T* const work = work_uptr.get();
	std::vector<T> full_buf;
	T* sig_full = out;
	if (!scalar_term) {
		full_buf.resize(non_scalar_len + 1);
		full_buf[0] = static_cast<T>(1);
		std::memcpy(full_buf.data() + 1, S, non_scalar_len * sizeof(T));
		sig_full = full_buf.data();
	}
	for (; next_pt != last_pt; ++prev_pt, ++next_pt) {
		for (uint64_t i = 0; i < d; ++i) z[i] = next_pt[i] - prev_pt[i];
		signature_horner_step_(sig_full, z, d, degree, level_index, work);
	}
	if (!scalar_term)
		std::memcpy(S, full_buf.data() + 1, non_scalar_len * sizeof(T));
}

template<std::floating_point T>
void call_signature_horner_(
	const Path<T>& path,
	T* out,
	uint64_t degree,
	bool scalar_term = true
) {
	switch (path.dimension()) {
	case 1:  return signature_horner_single_path_<T, 1>(path, out, degree, scalar_term);
	case 2:  return signature_horner_single_path_<T, 2>(path, out, degree, scalar_term);
	case 3:  return signature_horner_single_path_<T, 3>(path, out, degree, scalar_term);
	case 4:  return signature_horner_single_path_<T, 4>(path, out, degree, scalar_term);
	case 5:  return signature_horner_single_path_<T, 5>(path, out, degree, scalar_term);
	case 6:  return signature_horner_single_path_<T, 6>(path, out, degree, scalar_term);
	case 7:  return signature_horner_single_path_<T, 7>(path, out, degree, scalar_term);
	case 8:  return signature_horner_single_path_<T, 8>(path, out, degree, scalar_term);
	case 9:  return signature_horner_single_path_<T, 9>(path, out, degree, scalar_term);
	case 10: return signature_horner_single_path_<T, 10>(path, out, degree, scalar_term);
	default: return signature_horner_single_path_<T, 0>(path, out, degree, scalar_term);
	}
}

//////////////////////////////////////////////////////////////////////////////////////////////
// Lane-batched single-pass fused DFS forward kernels (full native SIMD width)
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T, uint64_t D>
FORCE_INLINE void step_fwd_m2_lanes_(LaneVec<T>* sig, const LaneVec<T>* RESTRICT z, uint64_t dim) {
	const FullSimd<T> desc;
	const uint64_t d = D ? D : dim;
	const auto half = hn::Set(desc, static_cast<T>(0.5));
	LaneVec<T>* RESTRICT S1 = sig + 1;
	LaneVec<T>* RESTRICT S2 = sig + 1 + d;
	constexpr uint64_t max_reg_d = (full_vec_lanes<double> >= 8) ? 10 : 8;
	constexpr bool hold_z = !HWY_HAVE_SCALABLE && (D != 0) && (D <= max_reg_d);
#if !HWY_HAVE_SCALABLE
	[[maybe_unused]] hn::Vec<FullSimd<T>> zv[hold_z ? D : 1];
	if constexpr (hold_z) {
		for (uint64_t i = 0; i < D; ++i) zv[i] = hn::Load(desc, z[i].v);
	}
#endif
	auto load_z = [&](uint64_t i) HWY_ATTR {
#if !HWY_HAVE_SCALABLE
		if constexpr (hold_z) return zv[i];
		else
#endif
		return hn::Load(desc, z[i].v);
	};
	for (uint64_t i1 = 0; i1 < d; ++i1) {
		const auto z1 = load_z(i1);
		const auto s1 = hn::Load(desc, S1[i1].v);
		const auto u1 = hn::MulAdd(z1, half, s1);
		hn::Store(hn::Add(s1, z1), desc, S1[i1].v);
		LaneVec<T>* row = S2 + i1 * d;
		for (uint64_t i2 = 0; i2 < d; ++i2)
			hn::Store(hn::MulAdd(u1, load_z(i2), hn::Load(desc, row[i2].v)), desc, row[i2].v);
	}
}

template<std::floating_point T, uint64_t D>
FORCE_INLINE void step_fwd_m3_lanes_(LaneVec<T>* sig, const LaneVec<T>* RESTRICT z, uint64_t dim) {
	const FullSimd<T> desc;
	const uint64_t d = D ? D : dim;
	const auto half = hn::Set(desc, static_cast<T>(0.5));
	const auto inv3 = hn::Set(desc, static_cast<T>(1.0 / 3.0));
	LaneVec<T>* RESTRICT S1 = sig + 1;
	LaneVec<T>* RESTRICT S2 = sig + 1 + d;
	LaneVec<T>* RESTRICT S3 = sig + 1 + d + d * d;
	constexpr uint64_t max_reg_d = (full_vec_lanes<double> >= 8) ? 10 : 8;
	constexpr bool hold_z = !HWY_HAVE_SCALABLE && (D != 0) && (D <= max_reg_d);
#if !HWY_HAVE_SCALABLE
	[[maybe_unused]] hn::Vec<FullSimd<T>> zv[hold_z ? D : 1];
	if constexpr (hold_z) {
		for (uint64_t i = 0; i < D; ++i) zv[i] = hn::Load(desc, z[i].v);
	}
#endif
	auto load_z = [&](uint64_t i) HWY_ATTR {
#if !HWY_HAVE_SCALABLE
		if constexpr (hold_z) return zv[i];
		else
#endif
		return hn::Load(desc, z[i].v);
	};
	for (uint64_t i1 = 0; i1 < d; ++i1) {
		const auto z1 = load_z(i1);
		const auto s1 = hn::Load(desc, S1[i1].v);
		const auto u1_2 = hn::MulAdd(z1, half, s1);
		const auto u1_3 = hn::Mul(hn::MulAdd(z1, inv3, s1), half);
		const uint64_t base2 = i1 * d;
		for (uint64_t i2 = 0; i2 < d; ++i2) {
			const uint64_t p2 = base2 + i2;
			const auto z2 = load_z(i2);
			const auto s2 = hn::Load(desc, S2[p2].v);
			const auto u2_3 = hn::MulAdd(u1_3, z2, s2);
			LaneVec<T>* row3 = S3 + p2 * d;
			for (uint64_t i3 = 0; i3 < d; ++i3)
				hn::Store(hn::MulAdd(u2_3, load_z(i3), hn::Load(desc, row3[i3].v)), desc, row3[i3].v);
			hn::Store(hn::MulAdd(u1_2, z2, s2), desc, S2[p2].v);
		}
		hn::Store(hn::Add(s1, z1), desc, S1[i1].v);
	}
}

template<std::floating_point T, uint64_t D>
FORCE_INLINE void step_fwd_m4_lanes_(LaneVec<T>* sig, const LaneVec<T>* RESTRICT z, uint64_t dim) {
	const FullSimd<T> desc;
	const uint64_t d = D ? D : dim;
	const auto half = hn::Set(desc, static_cast<T>(0.5));
	const auto inv3 = hn::Set(desc, static_cast<T>(1.0 / 3.0));
	const auto inv4 = hn::Set(desc, static_cast<T>(0.25));
	LaneVec<T>* RESTRICT S1 = sig + 1;
	LaneVec<T>* RESTRICT S2 = sig + 1 + d;
	LaneVec<T>* RESTRICT S3 = sig + 1 + d + d * d;
	LaneVec<T>* RESTRICT S4 = sig + 1 + d + d * d + d * d * d;
	constexpr uint64_t max_reg_d = (full_vec_lanes<double> >= 8) ? 10 : 8;
	constexpr bool hold_z = !HWY_HAVE_SCALABLE && (D != 0) && (D <= max_reg_d);
#if !HWY_HAVE_SCALABLE
	[[maybe_unused]] hn::Vec<FullSimd<T>> zv[hold_z ? D : 1];
	if constexpr (hold_z) {
		for (uint64_t i = 0; i < D; ++i) zv[i] = hn::Load(desc, z[i].v);
	}
#endif
	auto load_z = [&](uint64_t i) HWY_ATTR {
#if !HWY_HAVE_SCALABLE
		if constexpr (hold_z) return zv[i];
		else
#endif
		return hn::Load(desc, z[i].v);
	};
	for (uint64_t i1 = 0; i1 < d; ++i1) {
		const auto z1 = load_z(i1);
		const auto s1 = hn::Load(desc, S1[i1].v);
		const auto u1_2 = hn::MulAdd(z1, half, s1);
		const auto u1_3 = hn::Mul(hn::MulAdd(z1, inv3, s1), half);
		const auto u1_4 = hn::Mul(hn::MulAdd(z1, inv4, s1), inv3);
		const uint64_t base2 = i1 * d;
		for (uint64_t i2 = 0; i2 < d; ++i2) {
			const uint64_t p2 = base2 + i2;
			const auto z2 = load_z(i2);
			const auto s2 = hn::Load(desc, S2[p2].v);
			const auto u2_3 = hn::MulAdd(u1_3, z2, s2);
			const auto u2_4 = hn::Mul(hn::MulAdd(u1_4, z2, s2), half);
			const uint64_t base3 = p2 * d;
			for (uint64_t i3 = 0; i3 < d; ++i3) {
				const uint64_t p3 = base3 + i3;
				const auto z3 = load_z(i3);
				const auto s3 = hn::Load(desc, S3[p3].v);
				const auto u3_4 = hn::MulAdd(u2_4, z3, s3);
				LaneVec<T>* row4 = S4 + p3 * d;
				for (uint64_t i4 = 0; i4 < d; ++i4)
					hn::Store(hn::MulAdd(u3_4, load_z(i4), hn::Load(desc, row4[i4].v)), desc, row4[i4].v);
				hn::Store(hn::MulAdd(u2_3, z3, s3), desc, S3[p3].v);
			}
			hn::Store(hn::MulAdd(u1_2, z2, s2), desc, S2[p2].v);
		}
		hn::Store(hn::Add(s1, z1), desc, S1[i1].v);
	}
}

template<std::floating_point T, uint64_t D>
void dfs_fwd_lanes_(
	LaneVec<T>* sig,
	const LaneVec<T>* RESTRICT z,
	uint64_t dim,
	uint64_t degree,
	const uint64_t* level_index,
	const T* recip,
	uint64_t k,
	uint64_t parent_idx,
	const LaneVec<T>* u_prev
) {
	const FullSimd<T> desc;
	const uint64_t d = D ? D : dim;
	LaneVec<T>* Sk = sig + level_index[k];
	if (k == degree - 1) {
		LaneVec<T>* Sm = sig + level_index[degree];
		const auto u_pm = hn::Load(desc, u_prev[1].v);
		const auto u_pk = hn::Load(desc, u_prev[0].v);
		for (uint64_t i = 0; i < d; ++i) {
			const uint64_t idx = parent_idx * d + i;
			const auto zi = hn::Load(desc, z[i].v);
			const auto sk = hn::Load(desc, Sk[idx].v);
			const auto uk = hn::MulAdd(u_pm, zi, sk);
			LaneVec<T>* row = Sm + idx * d;
			for (uint64_t j = 0; j < d; ++j)
				hn::Store(hn::MulAdd(uk, hn::Load(desc, z[j].v), hn::Load(desc, row[j].v)), desc, row[j].v);
			hn::Store(hn::MulAdd(u_pk, zi, sk), desc, Sk[idx].v);
		}
		return;
	}
	LaneVec<T> u_cur[16];
	const uint64_t rem = degree - k;
	for (uint64_t i = 0; i < d; ++i) {
		const uint64_t idx = parent_idx * d + i;
		const auto zi = hn::Load(desc, z[i].v);
		const auto sk = hn::Load(desc, Sk[idx].v);
		hn::Store(hn::MulAdd(hn::Load(desc, u_prev[1].v), zi, sk), desc, u_cur[0].v);
		for (uint64_t r = 1; r < rem; ++r) {
			const auto val = hn::MulAdd(hn::Load(desc, u_prev[1 + r].v), zi, sk);
			hn::Store(hn::Mul(val, hn::Set(desc, recip[r + 1])), desc, u_cur[r].v);
		}
		dfs_fwd_lanes_<T, D>(sig, z, dim, degree, level_index, recip, k + 1, idx, u_cur);
		hn::Store(hn::MulAdd(hn::Load(desc, u_prev[0].v), zi, sk), desc, Sk[idx].v);
	}
}

template<std::floating_point T, uint64_t D>
void step_fwd_m4_lanes_block_(
	LaneVec<T>* sig,
	const LaneVec<T>* RESTRICT z_block,
	uint64_t count,
	uint64_t dim,
	LaneVec<T>* RESTRICT u3_buf
) {
	const FullSimd<T> desc;
	const uint64_t d = D ? D : dim;
	const uint64_t d2 = d * d;
	const uint64_t d3 = d2 * d;
	const auto half = hn::Set(desc, static_cast<T>(0.5));
	const auto inv3 = hn::Set(desc, static_cast<T>(1.0 / 3.0));
	const auto inv4 = hn::Set(desc, static_cast<T>(0.25));
	LaneVec<T>* RESTRICT S1 = sig + 1;
	LaneVec<T>* RESTRICT S2 = sig + 1 + d;
	LaneVec<T>* RESTRICT S3 = sig + 1 + d + d2;
	LaneVec<T>* RESTRICT S4 = sig + 1 + d + d2 + d3;

	// Phase 1: advance L1-resident S1..S3 for all `count` steps, recording u3_buf[s * d3 + p3] sequentially.
	for (uint64_t s = 0; s < count; ++s) {
		const LaneVec<T>* z = z_block + s * d;
		LaneVec<T>* u3_s = u3_buf + s * d3;
		for (uint64_t i1 = 0; i1 < d; ++i1) {
			const auto z1 = hn::Load(desc, z[i1].v);
			const auto s1 = hn::Load(desc, S1[i1].v);
			const auto u1_2 = hn::MulAdd(z1, half, s1);
			const auto u1_3 = hn::Mul(hn::MulAdd(z1, inv3, s1), half);
			const auto u1_4 = hn::Mul(hn::MulAdd(z1, inv4, s1), inv3);
			const uint64_t base2 = i1 * d;
			for (uint64_t i2 = 0; i2 < d; ++i2) {
				const uint64_t p2 = base2 + i2;
				const auto z2 = hn::Load(desc, z[i2].v);
				const auto s2 = hn::Load(desc, S2[p2].v);
				const auto u2_3 = hn::MulAdd(u1_3, z2, s2);
				const auto u2_4 = hn::Mul(hn::MulAdd(u1_4, z2, s2), half);
				const uint64_t base3 = p2 * d;
				for (uint64_t i3 = 0; i3 < d; ++i3) {
					const uint64_t p3 = base3 + i3;
					const auto z3 = hn::Load(desc, z[i3].v);
					const auto s3 = hn::Load(desc, S3[p3].v);
					hn::Store(hn::MulAdd(u2_4, z3, s3), desc, u3_s[p3].v);
					hn::Store(hn::MulAdd(u2_3, z3, s3), desc, S3[p3].v);
				}
				hn::Store(hn::MulAdd(u1_2, z2, s2), desc, S2[p2].v);
			}
			hn::Store(hn::Add(s1, z1), desc, S1[i1].v);
		}
	}

	// Phase 2: single pass over S4 accumulating all `count` steps in registers.
#if !HWY_HAVE_SCALABLE
	if constexpr (D != 0 && D <= 10) {
		if (count == 4) {
			const LaneVec<T>* u0 = u3_buf;
			const LaneVec<T>* u1 = u3_buf + 1 * d3;
			const LaneVec<T>* u2 = u3_buf + 2 * d3;
			const LaneVec<T>* u3 = u3_buf + 3 * d3;
			for (uint64_t p3 = 0; p3 < d3; ++p3) {
				LaneVec<T>* row4 = S4 + p3 * D;
				hn::Vec<FullSimd<T>> acc[D];
				for (uint64_t i4 = 0; i4 < D; ++i4) acc[i4] = hn::Load(desc, row4[i4].v);
				const auto v0 = hn::Load(desc, u0[p3].v);
				for (uint64_t i4 = 0; i4 < D; ++i4) acc[i4] = hn::MulAdd(v0, hn::Load(desc, z_block[0 * D + i4].v), acc[i4]);
				const auto v1 = hn::Load(desc, u1[p3].v);
				for (uint64_t i4 = 0; i4 < D; ++i4) acc[i4] = hn::MulAdd(v1, hn::Load(desc, z_block[1 * D + i4].v), acc[i4]);
				const auto v2 = hn::Load(desc, u2[p3].v);
				for (uint64_t i4 = 0; i4 < D; ++i4) acc[i4] = hn::MulAdd(v2, hn::Load(desc, z_block[2 * D + i4].v), acc[i4]);
				const auto v3 = hn::Load(desc, u3[p3].v);
				for (uint64_t i4 = 0; i4 < D; ++i4) acc[i4] = hn::MulAdd(v3, hn::Load(desc, z_block[3 * D + i4].v), acc[i4]);
				for (uint64_t i4 = 0; i4 < D; ++i4) hn::Store(acc[i4], desc, row4[i4].v);
			}
			return;
		}
		if (count == 8) {
			const LaneVec<T>* u0 = u3_buf;
			const LaneVec<T>* u1 = u3_buf + 1 * d3;
			const LaneVec<T>* u2 = u3_buf + 2 * d3;
			const LaneVec<T>* u3 = u3_buf + 3 * d3;
			const LaneVec<T>* u4 = u3_buf + 4 * d3;
			const LaneVec<T>* u5 = u3_buf + 5 * d3;
			const LaneVec<T>* u6 = u3_buf + 6 * d3;
			const LaneVec<T>* u7 = u3_buf + 7 * d3;
			for (uint64_t p3 = 0; p3 < d3; ++p3) {
				LaneVec<T>* row4 = S4 + p3 * D;
				hn::Vec<FullSimd<T>> acc[D];
				for (uint64_t i4 = 0; i4 < D; ++i4) acc[i4] = hn::Load(desc, row4[i4].v);
				const auto v0 = hn::Load(desc, u0[p3].v);
				for (uint64_t i4 = 0; i4 < D; ++i4) acc[i4] = hn::MulAdd(v0, hn::Load(desc, z_block[0 * D + i4].v), acc[i4]);
				const auto v1 = hn::Load(desc, u1[p3].v);
				for (uint64_t i4 = 0; i4 < D; ++i4) acc[i4] = hn::MulAdd(v1, hn::Load(desc, z_block[1 * D + i4].v), acc[i4]);
				const auto v2 = hn::Load(desc, u2[p3].v);
				for (uint64_t i4 = 0; i4 < D; ++i4) acc[i4] = hn::MulAdd(v2, hn::Load(desc, z_block[2 * D + i4].v), acc[i4]);
				const auto v3 = hn::Load(desc, u3[p3].v);
				for (uint64_t i4 = 0; i4 < D; ++i4) acc[i4] = hn::MulAdd(v3, hn::Load(desc, z_block[3 * D + i4].v), acc[i4]);
				const auto v4 = hn::Load(desc, u4[p3].v);
				for (uint64_t i4 = 0; i4 < D; ++i4) acc[i4] = hn::MulAdd(v4, hn::Load(desc, z_block[4 * D + i4].v), acc[i4]);
				const auto v5 = hn::Load(desc, u5[p3].v);
				for (uint64_t i4 = 0; i4 < D; ++i4) acc[i4] = hn::MulAdd(v5, hn::Load(desc, z_block[5 * D + i4].v), acc[i4]);
				const auto v6 = hn::Load(desc, u6[p3].v);
				for (uint64_t i4 = 0; i4 < D; ++i4) acc[i4] = hn::MulAdd(v6, hn::Load(desc, z_block[6 * D + i4].v), acc[i4]);
				const auto v7 = hn::Load(desc, u7[p3].v);
				for (uint64_t i4 = 0; i4 < D; ++i4) acc[i4] = hn::MulAdd(v7, hn::Load(desc, z_block[7 * D + i4].v), acc[i4]);
				for (uint64_t i4 = 0; i4 < D; ++i4) hn::Store(acc[i4], desc, row4[i4].v);
			}
			return;
		}
		for (uint64_t p3 = 0; p3 < d3; ++p3) {
			LaneVec<T>* row4 = S4 + p3 * D;
			hn::Vec<FullSimd<T>> acc[D];
			for (uint64_t i4 = 0; i4 < D; ++i4) acc[i4] = hn::Load(desc, row4[i4].v);
			for (uint64_t s = 0; s < count; ++s) {
				const auto u = hn::Load(desc, u3_buf[s * d3 + p3].v);
				const LaneVec<T>* zs = z_block + s * D;
				for (uint64_t i4 = 0; i4 < D; ++i4)
					acc[i4] = hn::MulAdd(u, hn::Load(desc, zs[i4].v), acc[i4]);
			}
			for (uint64_t i4 = 0; i4 < D; ++i4) hn::Store(acc[i4], desc, row4[i4].v);
		}
		return;
	}
#endif
	for (uint64_t p3 = 0; p3 < d3; ++p3) {
		LaneVec<T>* row4 = S4 + p3 * d;
		for (uint64_t j0 = 0; j0 < d; j0 += 8) {
			const uint64_t jn = std::min<uint64_t>(8, d - j0);
			LaneVec<T> acc[8];
			for (uint64_t j = 0; j < jn; ++j) hn::Store(hn::Load(desc, row4[j0 + j].v), desc, acc[j].v);
			for (uint64_t s = 0; s < count; ++s) {
				const auto u = hn::Load(desc, u3_buf[s * d3 + p3].v);
				const LaneVec<T>* zs = z_block + s * d + j0;
				for (uint64_t j = 0; j < jn; ++j)
					hn::Store(hn::MulAdd(u, hn::Load(desc, zs[j].v), hn::Load(desc, acc[j].v)), desc, acc[j].v);
			}
			for (uint64_t j = 0; j < jn; ++j) hn::Store(hn::Load(desc, acc[j].v), desc, row4[j0 + j].v);
		}
	}
}

template<std::floating_point T, uint64_t D>
void signature_horner_lanes_group_(
	const T* path_group,
	T* out_group,
	uint64_t valid_lanes,
	uint64_t dimension,
	uint64_t aug_dim,
	uint64_t length,
	uint64_t aug_length,
	uint64_t degree,
	bool time_aug,
	bool lead_lag,
	T end_time,
	bool scalar_term,
	const uint64_t* level_index,
	const T* recip
) {
	constexpr uint64_t L = full_vec_lanes<T>;
	constexpr uint64_t T_BLK_MAX = 16;
	const FullSimd<T> desc;
	const uint64_t d = D ? D : aug_dim;
	const uint64_t flat_path_length = dimension * length;
	const uint64_t sig_len = level_index[degree + 1];
	const uint64_t stride = scalar_term ? sig_len : sig_len - 1;
	// Block S4 across 4 steps for d=5..7 (fits in L1D!) and 8 steps for d<=4 or d>=8.
	const bool use_m4_block = (degree == 4);
	const uint64_t T_BLK = (degree == 4) ? ((d >= 5 && d <= 7) ? 4 : 8) : T_BLK_MAX;

	SmallBuf_<LaneVec<T>, 49152> sig_buf(sig_len);
	LaneVec<T>* sig = sig_buf.data();
	std::memset(sig, 0, sig_len * sizeof(LaneVec<T>));
	hn::Store(hn::Set(desc, static_cast<T>(1)), desc, sig[0].v);

	const uint64_t u3_need = use_m4_block ? (T_BLK * d * d * d) : 0;
	SmallBuf_<LaneVec<T>, 24576> u3_buf(u3_need);

	SmallBuf_<LaneVec<T>, 8192> z_block_buf(T_BLK * d);
	LaneVec<T>* z_block = z_block_buf.data();

	LaneVec<T> u_root[16];
	if (degree >= 5) {
		for (uint64_t r = 0; r < degree; ++r)
			hn::Store(hn::Set(desc, recip[r + 1]), desc, u_root[r].v);
	}

	auto run_block = [&](uint64_t count) HWY_ATTR {
		if (use_m4_block && count >= 2) {
			step_fwd_m4_lanes_block_<T, D>(sig, z_block, count, d, u3_buf.data());
			return;
		}
		for (uint64_t s = 0; s < count; ++s) {
			const LaneVec<T>* zv = z_block + s * d;
			if (degree == 2) step_fwd_m2_lanes_<T, D>(sig, zv, d);
			else if (degree == 3) step_fwd_m3_lanes_<T, D>(sig, zv, d);
			else if (degree == 4) step_fwd_m4_lanes_<T, D>(sig, zv, d);
			else dfs_fwd_lanes_<T, D>(sig, zv, d, degree, level_index, recip, 1, 0, u_root);
		}
	};

	if (!lead_lag) {
		const T time_step = time_aug && length > 1 ? end_time / static_cast<T>(length - 1) : static_cast<T>(0);
		const uint64_t n_seg = length - 1;
		for (uint64_t t0 = 0; t0 < n_seg; t0 += T_BLK) {
			const uint64_t count = std::min<uint64_t>(T_BLK, n_seg - t0);
			for (uint64_t lane = 0; lane < L; ++lane) {
				const uint64_t src_lane = lane < valid_lanes ? lane : valid_lanes - 1;
				const T* p = path_group + src_lane * flat_path_length + t0 * dimension;
				for (uint64_t s = 0; s < count; ++s) {
					const T* prev_p = p + s * dimension;
					const T* next_p = prev_p + dimension;
					LaneVec<T>* dst = z_block + s * d;
					for (uint64_t c = 0; c < dimension; ++c)
						dst[c].v[lane] = next_p[c] - prev_p[c];
				}
			}
			if (time_aug) {
				for (uint64_t s = 0; s < count; ++s) {
					const T dt = static_cast<T>(t0 + s + 1) * time_step - static_cast<T>(t0 + s) * time_step;
					hn::Store(hn::Set(desc, dt), desc, z_block[s * d + dimension].v);
				}
			}
			run_block(count);
		}
	}
	else {
		std::vector<Path<T>> paths;
		paths.reserve(valid_lanes);
		std::array<Point<T>, L> previous;
		std::array<Point<T>, L> next;
		for (uint64_t lane = 0; lane < valid_lanes; ++lane) {
			paths.emplace_back(path_group + lane * flat_path_length, dimension, length, time_aug, lead_lag, end_time);
			previous[lane] = paths.back().begin();
			next[lane] = previous[lane];
			++next[lane];
		}
		for (uint64_t lane = valid_lanes; lane < L; ++lane) {
			previous[lane] = previous[valid_lanes - 1];
			next[lane] = next[valid_lanes - 1];
		}
		const uint64_t n_seg = aug_length - 1;
		for (uint64_t t0 = 0; t0 < n_seg; t0 += T_BLK) {
			const uint64_t count = std::min<uint64_t>(T_BLK, n_seg - t0);
			for (uint64_t s = 0; s < count; ++s) {
				LaneVec<T>* dst = z_block + s * d;
				for (uint64_t lane = 0; lane < valid_lanes; ++lane) {
					for (uint64_t c = 0; c < d; ++c)
						dst[c].v[lane] = next[lane][c] - previous[lane][c];
					++previous[lane];
					++next[lane];
				}
				for (uint64_t lane = valid_lanes; lane < L; ++lane) {
					for (uint64_t c = 0; c < d; ++c)
						dst[c].v[lane] = dst[c].v[valid_lanes - 1];
				}
			}
			run_block(count);
		}
	}

	const uint64_t start_word = scalar_term ? 0 : 1;
	for (uint64_t lane = 0; lane < valid_lanes; ++lane) {
		T* const result = out_group + lane * stride;
		for (uint64_t word = 0; word < stride; ++word)
			result[word] = sig[word + start_word].v[lane];
	}
}

template<std::floating_point T, uint64_t D>
void signature_horner_lanes_(
	const T* path,
	T* out,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t aug_dim,
	uint64_t length,
	uint64_t aug_length,
	uint64_t degree,
	bool time_aug,
	bool lead_lag,
	T end_time,
	bool scalar_term,
	int n_jobs
) {
	constexpr uint64_t L = full_vec_lanes<T>;
	const uint64_t d = D ? D : aug_dim;
	const uint64_t flat_path_length = dimension * length;
	uint64_t level_index[18];
	populate_level_index(level_index, d, degree + 2);
	const uint64_t sig_len = level_index[degree + 1];
	const uint64_t stride = scalar_term ? sig_len : sig_len - 1;
	T recip[17];
	for (uint64_t level = 1; level <= degree; ++level)
		recip[level] = static_cast<T>(1) / static_cast<T>(level);

	const uint64_t group_count = (batch_size + L - 1) / L;
	auto group_func = [&](const T* path_group, T* out_group) HWY_ATTR {
		const uint64_t group_start = static_cast<uint64_t>(path_group - path) / flat_path_length;
		const uint64_t valid_lanes = std::min<uint64_t>(L, batch_size - group_start);
		signature_horner_lanes_group_<T, D>(path_group, out_group, valid_lanes, dimension, aug_dim,
			length, aug_length, degree, time_aug, lead_lag, end_time, scalar_term, level_index, recip);
	};
	multi_threaded_batch(group_func, group_count, n_jobs,
		make_batch(path, flat_path_length * L), make_batch(out, stride * L));
}

template<std::floating_point T>
void dispatch_signature_horner_lanes_(
	const T* path, T* out, uint64_t batch_size, uint64_t dimension, uint64_t aug_dim,
	uint64_t length, uint64_t aug_length, uint64_t degree, bool time_aug, bool lead_lag,
	T end_time, bool scalar_term, int n_jobs
) {
	switch (aug_dim) {
	case 2:  return signature_horner_lanes_<T, 2>(path, out, batch_size, dimension, aug_dim, length, aug_length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	case 3:  return signature_horner_lanes_<T, 3>(path, out, batch_size, dimension, aug_dim, length, aug_length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	case 4:  return signature_horner_lanes_<T, 4>(path, out, batch_size, dimension, aug_dim, length, aug_length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	case 5:  return signature_horner_lanes_<T, 5>(path, out, batch_size, dimension, aug_dim, length, aug_length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	case 6:  return signature_horner_lanes_<T, 6>(path, out, batch_size, dimension, aug_dim, length, aug_length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	case 7:  return signature_horner_lanes_<T, 7>(path, out, batch_size, dimension, aug_dim, length, aug_length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	case 8:  return signature_horner_lanes_<T, 8>(path, out, batch_size, dimension, aug_dim, length, aug_length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	case 9:  return signature_horner_lanes_<T, 9>(path, out, batch_size, dimension, aug_dim, length, aug_length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	case 10: return signature_horner_lanes_<T, 10>(path, out, batch_size, dimension, aug_dim, length, aug_length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	default: return signature_horner_lanes_<T, 0>(path, out, batch_size, dimension, aug_dim, length, aug_length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	}
}

template<std::floating_point T>
void signature_(
	const T* path,
	T* out,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t length,
	uint64_t degree,
	bool time_aug = false,
	bool lead_lag = false,
	T end_time = 1.,
	bool scalar_term = true,
	int n_jobs = 1,
	const T* correction = nullptr,
	uint64_t correction_len = 0,
	uint64_t correction_batch_stride = 0,
	uint64_t correction_segment_stride = 0,
	int method = 0,
	uint64_t ps_split = 0
)
{
	if (select_forward_prefix_suffix<T>(method, ps_split, batch_size, dimension, length, degree,
		time_aug, lead_lag, correction_len, n_jobs)) {
		if (correction_len) {
			if (!dimension) throw std::invalid_argument("signature received path of dimension 0");
			validate_signature_correction_args_(correction, correction_len, dimension, degree, lead_lag);
			signature_prefix_suffix_correction_<false, T>(path, out, nullptr, batch_size, dimension, length, degree, time_aug,
				end_time, scalar_term, n_jobs, ps_split, correction, correction_len, correction_batch_stride, correction_segment_stride);
			return;
		}
		signature_prefix_suffix_(path, out, batch_size, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs, ps_split);
		return;
	}
	//Deal with trivial cases
	if (dimension == 0) { throw std::invalid_argument("signature received path of dimension 0"); }
	validate_signature_correction_args_(correction, correction_len, dimension, degree, lead_lag);

	Path<T> dummy_path_obj(nullptr, dimension, length, time_aug, lead_lag, end_time); //Work with path_obj to capture time_aug, lead_lag transformations

	const uint64_t full_len = ::sig_length(dummy_path_obj.dimension(), degree);
	const uint64_t stride = scalar_term ? full_len : full_len - 1;

	if (dummy_path_obj.length() <= 1) {
		T* const out_end = out + stride * batch_size;
		std::fill(out, out_end, static_cast<T>(0.));
		if (scalar_term) {
			for (T* out_ptr = out; out_ptr < out_end; out_ptr += stride) {
				out_ptr[0] = 1.;
			}
		}
		return;
	}
	if (degree == 0) {
		if (scalar_term) {
			std::fill(out, out + batch_size, static_cast<T>(1.));
		}
		// stride == 0 when !scalar_term && degree == 0, nothing to write
		return;
	}

	//General case and degree = 1 case
	const uint64_t flat_path_length = dimension * length;
	const uint64_t aug_dim = dummy_path_obj.dimension();
	const uint64_t aug_length = dummy_path_obj.length();
	const bool has_correction = correction_len != 0;
	if (aug_dim == 1 && !has_correction) {
		auto sig_func = [&](const T* path_ptr, T* out_ptr) {
			const T increment = path_ptr[length - 1] - path_ptr[0];
			T value = static_cast<T>(1);
			if (scalar_term)
				*(out_ptr++) = value;
			for (uint64_t level = 1; level <= degree; ++level) {
				value *= increment / static_cast<T>(level);
				*(out_ptr++) = value;
			}
		};
		multi_threaded_batch(sig_func, batch_size, n_jobs,
			make_batch(path, flat_path_length), make_batch(out, stride));
		return;
	}

	if constexpr (full_vec_lanes<T> > 1) {
		constexpr uint64_t L = full_vec_lanes<T>;
		const uint64_t min_batch = std::max<uint64_t>(2, L / 2);
		const int max_threads = std::max(1, n_jobs > 0 ? n_jobs : static_cast<int>(get_max_threads()) + 1 + n_jobs);
		const uint64_t group_count = (batch_size + L - 1) / L;
		const bool single_transposed = !time_aug && !lead_lag && (degree == 3 || degree == 4) && aug_length >= 8;
		const bool enough_groups = max_threads == 1
			|| group_count >= static_cast<uint64_t>(max_threads)
			|| (aug_dim <= 3 && group_count >= 4)
			|| (!single_transposed && aug_dim <= 6 && group_count >= 2);
		const bool fits_cache = full_len <= (1ULL << 20) / (L * sizeof(T));
		if (!has_correction && degree >= 2 && degree <= 16 && aug_length >= 4
			&& aug_dim >= 2 && batch_size >= min_batch
			&& fits_cache && enough_groups) {
			const uint64_t rem = batch_size % L;
			if (rem > 0 && rem < min_batch && max_threads == 1) {
				const uint64_t main_batch = batch_size - rem;
				dispatch_signature_horner_lanes_(path, out, main_batch, dimension, aug_dim, length, aug_length,
					degree, time_aug, lead_lag, end_time, scalar_term, 1);
				for (uint64_t b = main_batch; b < batch_size; ++b) {
					Path<T> path_obj(path + b * flat_path_length, dimension, length, time_aug, lead_lag, end_time);
					call_signature_horner_<T>(path_obj, out + b * stride, degree, scalar_term);
				}
				return;
			}
			dispatch_signature_horner_lanes_(path, out, batch_size, dimension, aug_dim, length, aug_length,
				degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
			return;
		}
	}

	if (has_correction) {
		auto level_index_uptr = std::make_unique<uint64_t[]>(degree + 2);
		uint64_t* level_index = level_index_uptr.get();
		populate_level_index(level_index, aug_dim, degree + 2);

		if (scalar_term) {
			auto sig_func = [&](const T* path_ptr, const T* corr_ptr, T* out_ptr) {
				Path<T> path_obj(path_ptr, dimension, length, time_aug, lead_lag, end_time);
				signature_correction_inplace_(
					path_obj, out_ptr, degree, corr_ptr, correction_len,
					correction_segment_stride, full_len, level_index);
			};

			multi_threaded_batch(sig_func, batch_size, n_jobs,
				make_batch(path, flat_path_length),
				make_batch(correction, correction_batch_stride),
				make_batch(out, full_len));
		}
		else {
			auto sig_func = [&](const T* path_ptr, const T* corr_ptr, T* out_ptr) {
				std::vector<T> buf(full_len);
				Path<T> path_obj(path_ptr, dimension, length, time_aug, lead_lag, end_time);
				signature_correction_inplace_(
					path_obj, buf.data(), degree, corr_ptr, correction_len,
					correction_segment_stride, full_len, level_index);
				std::memcpy(out_ptr, buf.data() + 1, (full_len - 1) * sizeof(T));
			};

			multi_threaded_batch(sig_func, batch_size, n_jobs,
				make_batch(path, flat_path_length),
				make_batch(correction, correction_batch_stride),
				make_batch(out, stride));
		}
		return;
	}

	if (scalar_term) {
		auto sig_func = [&](const T* path_ptr, T* out_ptr) {
			Path<T> path_obj(path_ptr, dimension, length, time_aug, lead_lag, end_time);
			if (degree == 1) {
				Point<T> first_pt = path_obj.begin();
				Point<T> last_pt = --path_obj.end();
				out_ptr[0] = 1.;
				for (uint64_t i = 0; i < aug_dim; ++i)
					out_ptr[i + 1] = last_pt[i] - first_pt[i];
			}
			else {
				call_signature_horner_<T>(path_obj, out_ptr, degree, true);
			}
		};

		multi_threaded_batch(sig_func, batch_size, n_jobs,
			make_batch(path, flat_path_length), make_batch(out, full_len));
	} else {
		auto sig_func = [&](const T* path_ptr, T* out_ptr) {
			Path<T> path_obj(path_ptr, dimension, length, time_aug, lead_lag, end_time);
			if (degree == 1) {
				Point<T> first_pt = path_obj.begin();
				Point<T> last_pt = --path_obj.end();
				for (uint64_t i = 0; i < aug_dim; ++i)
					out_ptr[i] = last_pt[i] - first_pt[i];
			}
			else if (n_jobs == 1 || batch_size == 1) {
				call_signature_horner_<T>(path_obj, out_ptr, degree, false);
			}
			else {
				// A local buffer keeps parallel workers' repeated updates in cache.
				std::vector<T> buf(full_len);
				call_signature_horner_<T>(path_obj, buf.data(), degree, true);
				std::memcpy(out_ptr, buf.data() + 1, (full_len - 1) * sizeof(T));
			}
		};

		multi_threaded_batch(sig_func, batch_size, n_jobs,
			make_batch(path, flat_path_length), make_batch(out, stride));
	}
	return;
}

//////////////////////////////////////////////////////////////////////////////////////////////
// backpropagation
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T>
void sig_backprop_correction_inplace_(
	const Path<T>& path,
	T* out,
	T* sig_derivs,
	T* sig,
	uint64_t degree,
	uint64_t sig_len,
	const T* correction,
	uint64_t correction_len,
	uint64_t segment_stride,
	const uint64_t* level_index
);

// Analytic degree == 2 backpropagation (zero rewind, full-width SIMD across vertices).
template<std::floating_point T, uint64_t D>
void sig_backprop_quadratic_path_(
	const T* RESTRICT path,
	const T* RESTRICT g,
	T* RESTRICT out,
	uint64_t length,
	uint64_t dim
) {
	const uint64_t d = D ? D : dim;
	const uint64_t n = length - 1;
	const T* second = g + d;
	const T* last = path + n * d;
	const T* penultimate = last - d;

	T skew_stack[D ? D * D : 256];
	std::vector<T> skew_heap;
	T* skew = skew_stack;
	if constexpr (D == 0) {
		if (d > 16) {
			skew_heap.resize(d * d);
			skew = skew_heap.data();
		}
	}

	bool scaled_skew = false;
	for (uint64_t c = 0; c < d; ++c) {
		T first_value = g[c], last_value = g[c];
		for (uint64_t a = 0; a < d; ++a) {
			const T row = second[c * d + a], col = second[a * d + c];
			const T diff = row - col;
			skew[c * d + a] = diff;
			scaled_skew |= !std::isfinite(diff);
			const T first_half = static_cast<T>(0.5) * (path[d + a] - path[a]);
			const T last_half = static_cast<T>(0.5) * (last[a] - penultimate[a]);
			first_value += row * first_half + col * first_half + row * (last[a] - path[d + a]);
			last_value += row * last_half + col * last_half + col * (penultimate[a] - path[a]);
		}
		out[c] = -first_value;
		out[n * d + c] = last_value;
	}
	if (n <= 1) return;

	if (scaled_skew) {
		for (uint64_t c = 0; c < d; ++c)
			for (uint64_t a = 0; a < d; ++a)
				skew[c * d + a] = static_cast<T>(0.5) * second[c * d + a] - static_cast<T>(0.5) * second[a * d + c];
	}
	else {
		for (uint64_t i = 0; i < d * d; ++i)
			skew[i] *= static_cast<T>(0.5);
	}

	if constexpr (D != 0) {
		constexpr uint64_t T_BLK = 64;
		constexpr uint64_t L = full_vec_lanes<T>;
		const FullSimd<T> desc;
		alignas(64) T span[D][T_BLK];
		alignas(64) T res[D][T_BLK];
		for (uint64_t i = 1; i < n; i += T_BLK) {
			const uint64_t count = std::min<uint64_t>(T_BLK, n - i);
			for (uint64_t t = 0; t < count; ++t) {
				const T* xm = path + (i + t - 1) * D;
				const T* xp = path + (i + t + 1) * D;
				for (uint64_t b = 0; b < D; ++b)
					span[b][t] = xp[b] - xm[b];
			}
			const uint64_t padded = (count + L - 1) & ~(L - 1);
			if (padded > count) {
				for (uint64_t b = 0; b < D; ++b)
					for (uint64_t t = count; t < padded; ++t)
						span[b][t] = static_cast<T>(0);
			}
			for (uint64_t a = 0; a < D; ++a) {
				for (uint64_t t = 0; t < count; t += L) {
					auto acc = hn::Zero(desc);
					for (uint64_t b = 0; b < D; ++b) {
						if (b == a) continue;
						acc = hn::MulAdd(hn::Set(desc, skew[a * D + b]), hn::Load(desc, span[b] + t), acc);
					}
					hn::Store(acc, desc, res[a] + t);
				}
			}
			for (uint64_t t = 0; t < count; ++t) {
				T* dst = out + (i + t) * D;
				for (uint64_t a = 0; a < D; ++a)
					dst[a] = res[a][t];
			}
		}
		return;
	}

	if (d <= 16) {
		constexpr uint64_t T_BLK = 64;
		constexpr uint64_t L = full_vec_lanes<T>;
		const FullSimd<T> desc;
		alignas(64) T span[16][T_BLK];
		alignas(64) T res[16][T_BLK];
		for (uint64_t i = 1; i < n; i += T_BLK) {
			const uint64_t count = std::min<uint64_t>(T_BLK, n - i);
			for (uint64_t t = 0; t < count; ++t) {
				const T* xm = path + (i + t - 1) * d;
				const T* xp = path + (i + t + 1) * d;
				for (uint64_t b = 0; b < d; ++b)
					span[b][t] = xp[b] - xm[b];
			}
			const uint64_t padded = (count + L - 1) & ~(L - 1);
			if (padded > count) {
				for (uint64_t b = 0; b < d; ++b)
					for (uint64_t t = count; t < padded; ++t)
						span[b][t] = static_cast<T>(0);
			}
			for (uint64_t a = 0; a < d; ++a) {
				for (uint64_t t = 0; t < count; t += L) {
					auto acc = hn::Zero(desc);
					for (uint64_t b = 0; b < d; ++b) {
						if (b == a) continue;
						acc = hn::MulAdd(hn::Set(desc, skew[a * d + b]), hn::Load(desc, span[b] + t), acc);
					}
					hn::Store(acc, desc, res[a] + t);
				}
			}
			for (uint64_t t = 0; t < count; ++t) {
				T* dst = out + (i + t) * d;
				for (uint64_t a = 0; a < d; ++a)
					dst[a] = res[a][t];
			}
		}
		return;
	}

	// d > 16: skew^T = -skew, accumulate columns with SIMD vec_mult_add.
	for (uint64_t i = 1; i < n; ++i) {
		const T* xm = path + (i - 1) * d;
		const T* xp = path + (i + 1) * d;
		T* dst = out + i * d;
		std::fill_n(dst, d, static_cast<T>(0));
		for (uint64_t b = 0; b < d; ++b)
			vec_mult_add(dst, skew + b * d, xm[b] - xp[b], d);
	}
}

template<std::floating_point T, uint64_t D>
void sig_backprop_quadratic_batch_(
	const T* path, T* out, const T* sig_derivs,
	uint64_t batch_size, uint64_t dimension, uint64_t length,
	uint64_t flat_path_length, uint64_t in_stride, uint64_t g_off, int n_jobs
) {
	auto fn = [&](const T* path_ptr, const T* deriv_ptr, T* out_ptr) HWY_ATTR {
		sig_backprop_quadratic_path_<T, D>(path_ptr, deriv_ptr + g_off, out_ptr, length, dimension);
	};
	multi_threaded_batch(fn, batch_size, n_jobs,
		make_batch(path, flat_path_length),
		make_batch(sig_derivs, in_stride),
		make_batch(out, flat_path_length));
}

template<std::floating_point T>
void sig_backprop_quadratic_(
	const T* path,
	T* out,
	const T* sig_derivs,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t length,
	bool scalar_term,
	int n_jobs
) {
	const uint64_t flat_path_length = dimension * length;
	const uint64_t sig_len = ::sig_length(dimension, 2);
	const uint64_t in_stride = scalar_term ? sig_len : sig_len - 1;
	const uint64_t g_off = scalar_term ? 1 : 0;

	switch (dimension) {
	case 2:  return sig_backprop_quadratic_batch_<T, 2>(path, out, sig_derivs, batch_size, dimension, length, flat_path_length, in_stride, g_off, n_jobs);
	case 3:  return sig_backprop_quadratic_batch_<T, 3>(path, out, sig_derivs, batch_size, dimension, length, flat_path_length, in_stride, g_off, n_jobs);
	case 4:  return sig_backprop_quadratic_batch_<T, 4>(path, out, sig_derivs, batch_size, dimension, length, flat_path_length, in_stride, g_off, n_jobs);
	case 5:  return sig_backprop_quadratic_batch_<T, 5>(path, out, sig_derivs, batch_size, dimension, length, flat_path_length, in_stride, g_off, n_jobs);
	case 6:  return sig_backprop_quadratic_batch_<T, 6>(path, out, sig_derivs, batch_size, dimension, length, flat_path_length, in_stride, g_off, n_jobs);
	case 7:  return sig_backprop_quadratic_batch_<T, 7>(path, out, sig_derivs, batch_size, dimension, length, flat_path_length, in_stride, g_off, n_jobs);
	case 8:  return sig_backprop_quadratic_batch_<T, 8>(path, out, sig_derivs, batch_size, dimension, length, flat_path_length, in_stride, g_off, n_jobs);
	case 9:  return sig_backprop_quadratic_batch_<T, 9>(path, out, sig_derivs, batch_size, dimension, length, flat_path_length, in_stride, g_off, n_jobs);
	case 10: return sig_backprop_quadratic_batch_<T, 10>(path, out, sig_derivs, batch_size, dimension, length, flat_path_length, in_stride, g_off, n_jobs);
	default: return sig_backprop_quadratic_batch_<T, 0>(path, out, sig_derivs, batch_size, dimension, length, flat_path_length, in_stride, g_off, n_jobs);
	}
}

//////////////////////////////////////////////////////////////////////////////////////////////
// Lane-batched single-pass fused top-down rewind + DFS Horner backpropagation
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T, uint64_t D>
FORCE_INLINE void step_bwd_m3_lanes_(
	LaneVec<T>* sig,
	LaneVec<T>* grad,
	const LaneVec<T>* RESTRICT z,
	LaneVec<T>* RESTRICT zbar,
	uint64_t dim
) {
	const FullSimd<T> desc;
	const uint64_t d = D ? D : dim;
	const auto zero = hn::Zero(desc);
	const auto half = hn::Set(desc, static_cast<T>(0.5));
	const auto inv3 = hn::Set(desc, static_cast<T>(1.0 / 3.0));
	LaneVec<T>* RESTRICT S1 = sig + 1;
	LaneVec<T>* RESTRICT S2 = sig + 1 + d;
	LaneVec<T>* RESTRICT G1 = grad + 1;
	LaneVec<T>* RESTRICT G2 = grad + 1 + d;
	const LaneVec<T>* RESTRICT G3 = grad + 1 + d + d * d;

	constexpr uint64_t max_z_reg_d = (full_vec_lanes<double> >= 8) ? 10 : 5;
	constexpr bool hold_z = !HWY_HAVE_SCALABLE && (D != 0) && (D <= max_z_reg_d);
	constexpr bool hold_az1 = !HWY_HAVE_SCALABLE && (D != 0) && (D <= 10);
	SmallBuf_<LaneVec<T>, 4096> scratch(d * (hold_az1 ? 3 : 4));
	LaneVec<T>* RESTRICT g1_orig = scratch.data();
	LaneVec<T>* RESTRICT az2 = g1_orig + d;
	LaneVec<T>* RESTRICT az3 = az2 + d;
	[[maybe_unused]] LaneVec<T>* RESTRICT az1 = hold_az1 ? nullptr : (az3 + d);
	for (uint64_t c = 0; c < d; ++c) {
		hn::Store(hn::Load(desc, G1[c].v), desc, g1_orig[c].v);
		if constexpr (!hold_az1) hn::Store(zero, desc, az1[c].v);
		hn::Store(zero, desc, az2[c].v);
		hn::Store(zero, desc, az3[c].v);
	}
#if !HWY_HAVE_SCALABLE
	[[maybe_unused]] hn::Vec<FullSimd<T>> zv[hold_z ? D : 1];
	[[maybe_unused]] hn::Vec<FullSimd<T>> az1v[hold_az1 ? D : 1];
	if constexpr (hold_z) {
		for (uint64_t c = 0; c < D; ++c) zv[c] = hn::Load(desc, z[c].v);
	}
	if constexpr (hold_az1) {
		for (uint64_t c = 0; c < D; ++c) az1v[c] = zero;
	}
#endif
	auto load_z = [&](uint64_t i) HWY_ATTR {
#if !HWY_HAVE_SCALABLE
		if constexpr (hold_z) return zv[i];
		else
#endif
		return hn::Load(desc, z[i].v);
	};
	auto add_az1 = [&](uint64_t i, hn::Vec<FullSimd<T>> a, hn::Vec<FullSimd<T>> b) HWY_ATTR {
#if !HWY_HAVE_SCALABLE
		if constexpr (hold_az1) az1v[i] = hn::MulAdd(a, b, az1v[i]);
		else
#endif
		hn::Store(hn::MulAdd(a, b, hn::Load(desc, az1[i].v)), desc, az1[i].v);
	};

	for (uint64_t i1 = 0; i1 < d; ++i1) {
		const auto z1 = load_z(i1);
		const auto s1 = hn::Sub(hn::Load(desc, S1[i1].v), z1);
		hn::Store(s1, desc, S1[i1].v);
		const auto g1 = hn::Load(desc, g1_orig[i1].v);
		const auto u1_2 = hn::MulAdd(z1, half, s1);
		const auto u1_3 = hn::MulAdd(z1, inv3, s1);
		const auto u1_3_s = hn::Mul(u1_3, half);
		auto au1_2 = zero, au1_3 = zero;
		const uint64_t base2 = i1 * d;
		for (uint64_t i2 = 0; i2 < d; ++i2) {
			const uint64_t p2 = base2 + i2;
			const auto z2 = load_z(i2);
			const auto s2 = hn::NegMulAdd(u1_2, z2, hn::Load(desc, S2[p2].v));
			hn::Store(s2, desc, S2[p2].v);
			const auto g2 = hn::Load(desc, G2[p2].v);
			add_az1(i2, g2, u1_2);
			au1_2 = hn::MulAdd(g2, z2, au1_2);

			const auto u2_3 = hn::MulAdd(u1_3_s, z2, s2);
			auto au2_3 = zero;
			const LaneVec<T>* row3 = G3 + p2 * d;
			for (uint64_t i3 = 0; i3 < d; ++i3) {
				const auto g3 = hn::Load(desc, row3[i3].v);
				au2_3 = hn::MulAdd(g3, load_z(i3), au2_3);
				add_az1(i3, g3, u2_3);
			}
			hn::Store(hn::Add(g2, au2_3), desc, G2[p2].v);
			hn::Store(hn::MulAdd(au2_3, u1_3, hn::Load(desc, az2[i2].v)), desc, az2[i2].v);
			au1_3 = hn::MulAdd(au2_3, z2, au1_3);
		}
		au1_3 = hn::Mul(au1_3, half);
		hn::Store(hn::Add(g1, hn::Add(au1_2, au1_3)), desc, G1[i1].v);
		hn::Store(hn::Add(hn::Load(desc, az2[i1].v), au1_2), desc, az2[i1].v);
		hn::Store(hn::Add(hn::Load(desc, az3[i1].v), au1_3), desc, az3[i1].v);
	}
	for (uint64_t c = 0; c < d; ++c) {
		auto acc = hn::Mul(hn::Load(desc, az3[c].v), inv3);
		acc = hn::MulAdd(hn::Load(desc, az2[c].v), half, acc);
#if !HWY_HAVE_SCALABLE
		if constexpr (hold_az1) acc = hn::Add(acc, az1v[c]);
		else
#endif
		acc = hn::Add(acc, hn::Load(desc, az1[c].v));
		hn::Store(hn::Add(hn::Load(desc, g1_orig[c].v), acc), desc, zbar[c].v);
	}
}

template<std::floating_point T, uint64_t D>
FORCE_INLINE void step_bwd_m4_lanes_(
	LaneVec<T>* sig,
	LaneVec<T>* grad,
	const LaneVec<T>* RESTRICT z,
	LaneVec<T>* RESTRICT zbar,
	uint64_t dim
) {
	const FullSimd<T> desc;
	const uint64_t d = D ? D : dim;
	const auto zero = hn::Zero(desc);
	const auto half = hn::Set(desc, static_cast<T>(0.5));
	const auto inv3 = hn::Set(desc, static_cast<T>(1.0 / 3.0));
	const auto inv4 = hn::Set(desc, static_cast<T>(0.25));
	LaneVec<T>* RESTRICT S1 = sig + 1;
	LaneVec<T>* RESTRICT S2 = sig + 1 + d;
	LaneVec<T>* RESTRICT S3 = sig + 1 + d + d * d;
	LaneVec<T>* RESTRICT G1 = grad + 1;
	LaneVec<T>* RESTRICT G2 = grad + 1 + d;
	LaneVec<T>* RESTRICT G3 = grad + 1 + d + d * d;
	const LaneVec<T>* RESTRICT G4 = grad + 1 + d + d * d + d * d * d;

	constexpr uint64_t cap = D ? D : 16;
	constexpr uint64_t max_z_reg_d = (full_vec_lanes<double> >= 8) ? 10 : 5;
	constexpr bool hold_z = !HWY_HAVE_SCALABLE && (D != 0) && (D <= max_z_reg_d);
	constexpr bool hold_az1 = !HWY_HAVE_SCALABLE && (D != 0) && (D <= 10);
	LaneVec<T> g1_orig[cap], az2[cap], az3[cap], az4[cap];
	[[maybe_unused]] LaneVec<T> az1[hold_az1 ? 1 : cap];
	for (uint64_t c = 0; c < d; ++c) {
		hn::Store(hn::Load(desc, G1[c].v), desc, g1_orig[c].v);
		if constexpr (!hold_az1) hn::Store(zero, desc, az1[c].v);
		hn::Store(zero, desc, az2[c].v);
		hn::Store(zero, desc, az3[c].v);
		hn::Store(zero, desc, az4[c].v);
	}
#if !HWY_HAVE_SCALABLE
	[[maybe_unused]] hn::Vec<FullSimd<T>> zv[hold_z ? D : 1];
	[[maybe_unused]] hn::Vec<FullSimd<T>> az1v[hold_az1 ? D : 1];
	if constexpr (hold_z) {
		for (uint64_t c = 0; c < D; ++c) zv[c] = hn::Load(desc, z[c].v);
	}
	if constexpr (hold_az1) {
		for (uint64_t c = 0; c < D; ++c) az1v[c] = zero;
	}
#endif
	auto load_z = [&](uint64_t i) HWY_ATTR {
#if !HWY_HAVE_SCALABLE
		if constexpr (hold_z) return zv[i];
		else
#endif
		return hn::Load(desc, z[i].v);
	};
	auto add_az1 = [&](uint64_t i, hn::Vec<FullSimd<T>> a, hn::Vec<FullSimd<T>> b) HWY_ATTR {
#if !HWY_HAVE_SCALABLE
		if constexpr (hold_az1) az1v[i] = hn::MulAdd(a, b, az1v[i]);
		else
#endif
		hn::Store(hn::MulAdd(a, b, hn::Load(desc, az1[i].v)), desc, az1[i].v);
	};

	for (uint64_t i1 = 0; i1 < d; ++i1) {
		const auto z1 = load_z(i1);
		const auto s1 = hn::Sub(hn::Load(desc, S1[i1].v), z1);
		hn::Store(s1, desc, S1[i1].v);
		const auto g1 = hn::Load(desc, g1_orig[i1].v);
		const auto u1_2 = hn::MulAdd(z1, half, s1);
		const auto u1_3 = hn::MulAdd(z1, inv3, s1);
		const auto u1_4 = hn::MulAdd(z1, inv4, s1);
		const auto u1_3_s = hn::Mul(u1_3, half);
		const auto u1_4_s = hn::Mul(u1_4, inv3);
		auto au1_2 = zero, au1_3 = zero, au1_4 = zero;
		const uint64_t base2 = i1 * d;
		for (uint64_t i2 = 0; i2 < d; ++i2) {
			const uint64_t p2 = base2 + i2;
			const auto z2 = load_z(i2);
			const auto s2 = hn::NegMulAdd(u1_2, z2, hn::Load(desc, S2[p2].v));
			hn::Store(s2, desc, S2[p2].v);
			const auto g2 = hn::Load(desc, G2[p2].v);
			add_az1(i2, g2, u1_2);
			au1_2 = hn::MulAdd(g2, z2, au1_2);

			const auto u2_3 = hn::MulAdd(u1_3_s, z2, s2);
			const auto u2_4 = hn::MulAdd(u1_4_s, z2, s2);
			const auto u2_4_s = hn::Mul(u2_4, half);
			auto au2_3 = zero, au2_4 = zero;
			const uint64_t base3 = p2 * d;
			for (uint64_t i3 = 0; i3 < d; ++i3) {
				const uint64_t p3 = base3 + i3;
				const auto z3 = load_z(i3);
				const auto s3 = hn::NegMulAdd(u2_3, z3, hn::Load(desc, S3[p3].v));
				hn::Store(s3, desc, S3[p3].v);
				const auto g3 = hn::Load(desc, G3[p3].v);
				add_az1(i3, g3, u2_3);
				au2_3 = hn::MulAdd(g3, z3, au2_3);

				const auto u3_4 = hn::MulAdd(u2_4_s, z3, s3);
				auto au3_4 = zero;
				const LaneVec<T>* row4 = G4 + p3 * d;
				for (uint64_t i4 = 0; i4 < d; ++i4) {
					const auto g4 = hn::Load(desc, row4[i4].v);
					au3_4 = hn::MulAdd(g4, load_z(i4), au3_4);
					add_az1(i4, g4, u3_4);
				}
				hn::Store(hn::Add(g3, au3_4), desc, G3[p3].v);
				hn::Store(hn::MulAdd(au3_4, u2_4, hn::Load(desc, az2[i3].v)), desc, az2[i3].v);
				au2_4 = hn::MulAdd(au3_4, z3, au2_4);
			}
			au2_4 = hn::Mul(au2_4, half);
			hn::Store(hn::Add(g2, hn::Add(au2_3, au2_4)), desc, G2[p2].v);
			hn::Store(hn::MulAdd(au2_3, u1_3, hn::Load(desc, az2[i2].v)), desc, az2[i2].v);
			au1_3 = hn::MulAdd(au2_3, z2, au1_3);
			hn::Store(hn::MulAdd(au2_4, u1_4, hn::Load(desc, az3[i2].v)), desc, az3[i2].v);
			au1_4 = hn::MulAdd(au2_4, z2, au1_4);
		}
		au1_3 = hn::Mul(au1_3, half);
		au1_4 = hn::Mul(au1_4, inv3);
		hn::Store(hn::Add(g1, hn::Add(au1_2, hn::Add(au1_3, au1_4))), desc, G1[i1].v);
		hn::Store(hn::Add(hn::Load(desc, az2[i1].v), au1_2), desc, az2[i1].v);
		hn::Store(hn::Add(hn::Load(desc, az3[i1].v), au1_3), desc, az3[i1].v);
		hn::Store(hn::Add(hn::Load(desc, az4[i1].v), au1_4), desc, az4[i1].v);
	}
	for (uint64_t c = 0; c < d; ++c) {
		auto acc = hn::Mul(hn::Load(desc, az4[c].v), inv4);
		acc = hn::MulAdd(hn::Load(desc, az3[c].v), inv3, acc);
		acc = hn::MulAdd(hn::Load(desc, az2[c].v), half, acc);
#if !HWY_HAVE_SCALABLE
		if constexpr (hold_az1) acc = hn::Add(acc, az1v[c]);
		else
#endif
		acc = hn::Add(acc, hn::Load(desc, az1[c].v));
		hn::Store(hn::Add(hn::Load(desc, g1_orig[c].v), acc), desc, zbar[c].v);
	}
}

template<std::floating_point T, uint64_t D>
void dfs_bwd_lanes_(
	LaneVec<T>* sig,
	LaneVec<T>* grad,
	const LaneVec<T>* RESTRICT z,
	LaneVec<T>* RESTRICT az,
	uint64_t dim,
	uint64_t degree,
	const uint64_t* level_index,
	const T* recip,
	uint64_t k,
	uint64_t parent_idx,
	const LaneVec<T>* u_prev,
	LaneVec<T>* au_out
) {
	const FullSimd<T> desc;
	const uint64_t d = D ? D : dim;
	const auto zero = hn::Zero(desc);
	const uint64_t rem = degree - k; // targets t = k+1 .. degree
	LaneVec<T>* Sk = sig + level_index[k];
	LaneVec<T>* Gk = grad + level_index[k];

	if (k >= 2) {
		for (uint64_t r = 0; r <= rem; ++r)
			hn::Store(zero, desc, au_out[r].v);
	}

	LaneVec<T> u_prev_scaled[16];
	if (k == 1) {
		for (uint64_t r = 1; r <= rem; ++r)
			hn::Store(hn::Set(desc, recip[r + 1]), desc, u_prev_scaled[r].v);
	}
	else {
		for (uint64_t r = 1; r <= rem; ++r)
			hn::Store(hn::Mul(hn::Load(desc, u_prev[r].v), hn::Set(desc, recip[r + 1])), desc, u_prev_scaled[r].v);
	}

	if (k == degree - 1) {
		const LaneVec<T>* Gm = grad + level_index[degree];
		const auto u_p0 = hn::Load(desc, u_prev[0].v);
		const auto u_p1 = hn::Load(desc, u_prev[1].v);
		const auto u_p1_s = hn::Load(desc, u_prev_scaled[1].v);
		auto au0 = zero, au1 = zero;
		for (uint64_t i = 0; i < d; ++i) {
			const uint64_t idx = parent_idx * d + i;
			const auto zi = hn::Load(desc, z[i].v);
			const auto sk = hn::NegMulAdd(u_p0, zi, hn::Load(desc, Sk[idx].v));
			hn::Store(sk, desc, Sk[idx].v);
			const auto gk = hn::Load(desc, Gk[idx].v);
			hn::Store(hn::MulAdd(gk, u_p0, hn::Load(desc, az[1 * d + i].v)), desc, az[1 * d + i].v);
			au0 = hn::MulAdd(gk, zi, au0);

			const auto uk = hn::MulAdd(u_p1_s, zi, sk);
			auto aum = zero;
			const LaneVec<T>* row = Gm + idx * d;
			for (uint64_t j = 0; j < d; ++j) {
				const auto gm = hn::Load(desc, row[j].v);
				aum = hn::MulAdd(gm, hn::Load(desc, z[j].v), aum);
				hn::Store(hn::MulAdd(gm, uk, hn::Load(desc, az[1 * d + j].v)), desc, az[1 * d + j].v);
			}
			hn::Store(hn::Add(gk, aum), desc, Gk[idx].v);
			hn::Store(hn::MulAdd(aum, u_p1, hn::Load(desc, az[2 * d + i].v)), desc, az[2 * d + i].v);
			au1 = hn::MulAdd(aum, zi, au1);
		}
		hn::Store(au0, desc, au_out[0].v);
		hn::Store(hn::Mul(au1, hn::Set(desc, recip[2])), desc, au_out[1].v);
		return;
	}

	LaneVec<T> u_cur[16], au_child[16];
	for (uint64_t i = 0; i < d; ++i) {
		const uint64_t idx = parent_idx * d + i;
		const auto zi = hn::Load(desc, z[i].v);
		const auto sk = (k == 1)
			? hn::Sub(hn::Load(desc, Sk[idx].v), zi)
			: hn::NegMulAdd(hn::Load(desc, u_prev[0].v), zi, hn::Load(desc, Sk[idx].v));
		hn::Store(sk, desc, Sk[idx].v);
		const auto gk = hn::Load(desc, Gk[idx].v);
		if (k >= 2) {
			hn::Store(hn::MulAdd(gk, hn::Load(desc, u_prev[0].v), hn::Load(desc, az[1 * d + i].v)), desc, az[1 * d + i].v);
			hn::Store(hn::MulAdd(gk, zi, hn::Load(desc, au_out[0].v)), desc, au_out[0].v);
		}
		for (uint64_t r = 1; r <= rem; ++r)
			hn::Store(hn::MulAdd(hn::Load(desc, u_prev_scaled[r].v), zi, sk), desc, u_cur[r - 1].v);

		dfs_bwd_lanes_<T, D>(sig, grad, z, az, dim, degree, level_index, recip, k + 1, idx, u_cur, au_child);

		auto sum_au = gk;
		for (uint64_t r = 0; r < rem; ++r) {
			const auto auc = hn::Load(desc, au_child[r].v);
			sum_au = hn::Add(sum_au, auc);
			LaneVec<T>& az_slot = az[(r + 2) * d + i];
			if (k == 1) {
				hn::Store(hn::Add(hn::Load(desc, az_slot.v), auc), desc, az_slot.v);
			}
			else {
				hn::Store(hn::MulAdd(auc, hn::Load(desc, u_prev[r + 1].v), hn::Load(desc, az_slot.v)), desc, az_slot.v);
				hn::Store(hn::MulAdd(auc, zi, hn::Load(desc, au_out[r + 1].v)), desc, au_out[r + 1].v);
			}
		}
		hn::Store(sum_au, desc, Gk[idx].v);
	}
	if (k >= 2) {
		for (uint64_t r = 1; r <= rem; ++r)
			hn::Store(hn::Mul(hn::Load(desc, au_out[r].v), hn::Set(desc, recip[r + 1])), desc, au_out[r].v);
	}
}

template<std::floating_point T, uint64_t D>
void sig_backprop_horner_lanes_group_(
	const T* path_group,
	T* out_group,
	const T* deriv_group,
	const T* sig_group,
	uint64_t valid_lanes,
	uint64_t dimension,
	uint64_t aug_dim,
	uint64_t length,
	uint64_t degree,
	bool time_aug,
	bool lead_lag,
	T end_time,
	bool scalar_term,
	const uint64_t* level_index,
	const T* recip
) {
	constexpr uint64_t L = full_vec_lanes<T>;
	constexpr uint64_t T_BLK = 8;
	const FullSimd<T> desc;
	const uint64_t d = D ? D : aug_dim;
	const uint64_t flat_path_length = dimension * length;
	const uint64_t sig_len_m1 = level_index[degree];
	const uint64_t sig_len = level_index[degree + 1];
	const uint64_t in_stride = scalar_term ? sig_len : sig_len - 1;
	const uint64_t src_off = scalar_term ? 1 : 0;
	SmallBuf_<LaneVec<T>, 16384> sig_buf(sig_len_m1);
	SmallBuf_<LaneVec<T>, 49152> grad_buf(sig_len);
	LaneVec<T>* sig_v = sig_buf.data();
	LaneVec<T>* grad_v = grad_buf.data();

	for (uint64_t lane = 0; lane < L; ++lane) {
		const uint64_t src_lane = lane < valid_lanes ? lane : valid_lanes - 1;
		const T* const lane_sig = sig_group + src_lane * in_stride + src_off;
		const T* const lane_deriv = deriv_group + src_lane * in_stride + src_off;
		for (uint64_t word = 1; word < sig_len_m1; ++word) {
			sig_v[word].v[lane] = lane_sig[word - 1];
			grad_v[word].v[lane] = lane_deriv[word - 1];
		}
		for (uint64_t word = sig_len_m1; word < sig_len; ++word)
			grad_v[word].v[lane] = lane_deriv[word - 1];
	}

	SmallBuf_<LaneVec<T>, 8192> blk_buf((2 * T_BLK + 1) * d);
	LaneVec<T>* z_block = blk_buf.data();
	LaneVec<T>* zbar_block = z_block + T_BLK * d;
	LaneVec<T>* z_next = zbar_block + T_BLK * d;
	const auto zero = hn::Zero(desc);
	for (uint64_t c = 0; c < dimension; ++c)
		hn::Store(zero, desc, z_next[c].v);

	SmallBuf_<LaneVec<T>, 4096> az_generic(degree >= 5 ? (degree + 2) * d : 0);

	auto run_bwd_step = [&](const LaneVec<T>* RESTRICT zv, LaneVec<T>* RESTRICT zb) HWY_ATTR {
		if (degree == 2) {
			const auto half = hn::Set(desc, static_cast<T>(0.5));
			LaneVec<T>* RESTRICT S1 = sig_v + 1;
			LaneVec<T>* RESTRICT G1 = grad_v + 1;
			const LaneVec<T>* RESTRICT G2 = grad_v + 1 + d;
			for (uint64_t c = 0; c < d; ++c) hn::Store(hn::Load(desc, G1[c].v), desc, zb[c].v);
			for (uint64_t i1 = 0; i1 < d; ++i1) {
				const auto z1 = hn::Load(desc, zv[i1].v);
				const auto s1 = hn::Sub(hn::Load(desc, S1[i1].v), z1);
				hn::Store(s1, desc, S1[i1].v);
				const auto u1 = hn::MulAdd(z1, half, s1);
				auto au1 = zero;
				const LaneVec<T>* row2 = G2 + i1 * d;
				for (uint64_t i2 = 0; i2 < d; ++i2) {
					const auto g2 = hn::Load(desc, row2[i2].v);
					au1 = hn::MulAdd(g2, hn::Load(desc, zv[i2].v), au1);
					hn::Store(hn::MulAdd(g2, u1, hn::Load(desc, zb[i2].v)), desc, zb[i2].v);
				}
				hn::Store(hn::Add(hn::Load(desc, G1[i1].v), au1), desc, G1[i1].v);
				hn::Store(hn::MulAdd(au1, half, hn::Load(desc, zb[i1].v)), desc, zb[i1].v);
			}
		}
		else if (degree == 3) {
			step_bwd_m3_lanes_<T, D>(sig_v, grad_v, zv, zb, d);
		}
		else if (degree == 4) {
			step_bwd_m4_lanes_<T, D>(sig_v, grad_v, zv, zb, d);
		}
		else {
			LaneVec<T>* g1_orig = az_generic.data() + (degree + 1) * d;
			for (uint64_t c = 0; c < d; ++c)
				hn::Store(hn::Load(desc, grad_v[1 + c].v), desc, g1_orig[c].v);
			std::memset(az_generic.data(), 0, (degree + 1) * d * sizeof(LaneVec<T>));
			dfs_bwd_lanes_<T, D>(sig_v, grad_v, zv, az_generic.data(), d, degree, level_index, recip, 1, 0, nullptr, nullptr);
			for (uint64_t c = 0; c < d; ++c) {
				auto acc = zero;
				for (uint64_t r = degree; r >= 2; --r)
					acc = hn::MulAdd(hn::Load(desc, az_generic.data()[r * d + c].v), hn::Set(desc, recip[r]), acc);
				acc = hn::Add(acc, hn::Load(desc, az_generic.data()[1 * d + c].v));
				hn::Store(hn::Add(hn::Load(desc, g1_orig[c].v), acc), desc, zb[c].v);
			}
		}
	};

	auto run_bwd_block = [&](uint64_t count) HWY_ATTR {
		for (uint64_t s = 0; s < count; ++s)
			run_bwd_step(z_block + s * d, zbar_block + s * d);
	};

	if (!lead_lag) {
		const T time_step = time_aug && length > 1 ? end_time / static_cast<T>(length - 1) : static_cast<T>(0);
		uint64_t rem_steps = length - 1;
		while (rem_steps > 0) {
			const uint64_t count = std::min<uint64_t>(T_BLK, rem_steps);
			const uint64_t seg_start = rem_steps - count;
			for (uint64_t lane = 0; lane < L; ++lane) {
				const uint64_t src_lane = lane < valid_lanes ? lane : valid_lanes - 1;
				const T* p = path_group + src_lane * flat_path_length + seg_start * dimension;
				for (uint64_t s = 0; s < count; ++s) {
					const uint64_t local_seg = count - 1 - s;
					const T* prev_p = p + local_seg * dimension;
					const T* next_p = prev_p + dimension;
					LaneVec<T>* dst = z_block + s * d;
					for (uint64_t c = 0; c < dimension; ++c)
						dst[c].v[lane] = next_p[c] - prev_p[c];
				}
			}
			if (time_aug) {
				for (uint64_t s = 0; s < count; ++s) {
					const uint64_t seg_idx = rem_steps - 1 - s;
					const T dt = static_cast<T>(seg_idx + 1) * time_step - static_cast<T>(seg_idx) * time_step;
					hn::Store(hn::Set(desc, dt), desc, z_block[s * d + dimension].v);
				}
			}

			run_bwd_block(count);

			for (uint64_t s = 0; s < count; ++s) {
				LaneVec<T>* zb = zbar_block + s * d;
				for (uint64_t c = 0; c < dimension; ++c) {
					const auto cur_z = hn::Load(desc, zb[c].v);
					const auto diff = hn::Sub(cur_z, hn::Load(desc, z_next[c].v));
					hn::Store(diff, desc, zb[c].v);
					hn::Store(cur_z, desc, z_next[c].v);
				}
			}

			for (uint64_t lane = 0; lane < valid_lanes; ++lane) {
				T* lane_out = out_group + lane * flat_path_length + (seg_start + 1) * dimension;
				for (uint64_t local_seg = 0; local_seg < count; ++local_seg) {
					const uint64_t s = count - 1 - local_seg;
					const LaneVec<T>* src = zbar_block + s * d;
					T* dst = lane_out + local_seg * dimension;
					for (uint64_t c = 0; c < dimension; ++c)
						dst[c] = src[c].v[lane];
				}
			}
			rem_steps -= count;
		}
	}
	else {
		// lead_lag: each data segment k produces 2 augmented segments in reverse:
		// odd segment (lag channels 0..dim-1 move) then even segment (lead channels dim..2*dim-1 move).
		constexpr uint64_t DATA_BLK = T_BLK / 2;
		const uint64_t aug_len = 2 * length - 1;
		const T time_step = time_aug && aug_len > 1 ? end_time / static_cast<T>(aug_len - 1) : static_cast<T>(0);
		SmallBuf_<LaneVec<T>, 2048> dx_buf(DATA_BLK * dimension);
		LaneVec<T>* dx_block = dx_buf.data();
		uint64_t rem_data = length - 1;
		while (rem_data > 0) {
			const uint64_t data_cnt = std::min<uint64_t>(DATA_BLK, rem_data);
			const uint64_t seg_start = rem_data - data_cnt;
			const uint64_t aug_cnt = 2 * data_cnt;
			std::memset(z_block, 0, aug_cnt * d * sizeof(LaneVec<T>));
			for (uint64_t lane = 0; lane < L; ++lane) {
				const uint64_t src_lane = lane < valid_lanes ? lane : valid_lanes - 1;
				const T* p = path_group + src_lane * flat_path_length + seg_start * dimension;
				for (uint64_t k = 0; k < data_cnt; ++k) {
					const uint64_t local_seg = data_cnt - 1 - k;
					const T* prev_p = p + local_seg * dimension;
					const T* next_p = prev_p + dimension;
					LaneVec<T>* odd_z = z_block + (2 * k) * d;
					LaneVec<T>* even_z = z_block + (2 * k + 1) * d;
					for (uint64_t c = 0; c < dimension; ++c) {
						const T dv = next_p[c] - prev_p[c];
						odd_z[c].v[lane] = dv;
						even_z[dimension + c].v[lane] = dv;
					}
				}
			}
			if (time_aug) {
				for (uint64_t s = 0; s < aug_cnt; ++s) {
					const uint64_t aug_idx = 2 * rem_data - 1 - s;
					const T dt = static_cast<T>(aug_idx + 1) * time_step - static_cast<T>(aug_idx) * time_step;
					hn::Store(hn::Set(desc, dt), desc, z_block[s * d + 2 * dimension].v);
				}
			}

			run_bwd_block(aug_cnt);

			for (uint64_t k = 0; k < data_cnt; ++k) {
				const LaneVec<T>* zb_odd = zbar_block + (2 * k) * d;
				const LaneVec<T>* zb_even = zbar_block + (2 * k + 1) * d;
				LaneVec<T>* dst_k = dx_block + k * dimension;
				for (uint64_t c = 0; c < dimension; ++c) {
					const auto cur_z = hn::Add(hn::Load(desc, zb_odd[c].v), hn::Load(desc, zb_even[dimension + c].v));
					const auto diff = hn::Sub(cur_z, hn::Load(desc, z_next[c].v));
					hn::Store(diff, desc, dst_k[c].v);
					hn::Store(cur_z, desc, z_next[c].v);
				}
			}

			for (uint64_t lane = 0; lane < valid_lanes; ++lane) {
				T* lane_out = out_group + lane * flat_path_length + (seg_start + 1) * dimension;
				for (uint64_t local_seg = 0; local_seg < data_cnt; ++local_seg) {
					const uint64_t k = data_cnt - 1 - local_seg;
					const LaneVec<T>* src = dx_block + k * dimension;
					T* dst = lane_out + local_seg * dimension;
					for (uint64_t c = 0; c < dimension; ++c)
						dst[c] = src[c].v[lane];
				}
			}
			rem_data -= data_cnt;
		}
	}

	for (uint64_t lane = 0; lane < valid_lanes; ++lane) {
		T* lane_out0 = out_group + lane * flat_path_length;
		for (uint64_t c = 0; c < dimension; ++c)
			lane_out0[c] = -z_next[c].v[lane];
	}
}

template<std::floating_point T, uint64_t D>
void sig_backprop_horner_lanes_(
	const T* path,
	T* out,
	const T* sig_derivs,
	const T* sig,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t aug_dim,
	uint64_t length,
	uint64_t degree,
	bool time_aug,
	bool lead_lag,
	T end_time,
	bool scalar_term,
	int n_jobs
) {
	constexpr uint64_t L = full_vec_lanes<T>;
	const uint64_t d = D ? D : aug_dim;
	const uint64_t flat_path_length = dimension * length;
	uint64_t level_index[18];
	populate_level_index(level_index, d, degree + 2);
	const uint64_t sig_len = level_index[degree + 1];
	const uint64_t in_stride = scalar_term ? sig_len : sig_len - 1;
	T recip[17];
	for (uint64_t level = 1; level <= degree; ++level)
		recip[level] = static_cast<T>(1) / static_cast<T>(level);

	const uint64_t group_count = (batch_size + L - 1) / L;
	auto group_func = [&](const T* path_group, T* out_group, const T* deriv_group, const T* sig_group) HWY_ATTR {
		const uint64_t group_start = static_cast<uint64_t>(path_group - path) / flat_path_length;
		const uint64_t valid_lanes = std::min<uint64_t>(L, batch_size - group_start);
		sig_backprop_horner_lanes_group_<T, D>(path_group, out_group, deriv_group, sig_group,
			valid_lanes, dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term, level_index, recip);
	};
	multi_threaded_batch(group_func, group_count, n_jobs,
		make_batch(path, flat_path_length * L),
		make_batch(out, flat_path_length * L),
		make_batch(sig_derivs, in_stride * L),
		make_batch(sig, in_stride * L));
}

template<std::floating_point T>
void dispatch_sig_backprop_horner_lanes_(
	const T* path, T* out, const T* sig_derivs, const T* sig,
	uint64_t batch_size, uint64_t dimension, uint64_t aug_dim,
	uint64_t length, uint64_t degree, bool time_aug, bool lead_lag, T end_time, bool scalar_term, int n_jobs
) {
	switch (aug_dim) {
	case 2:  return sig_backprop_horner_lanes_<T, 2>(path, out, sig_derivs, sig, batch_size, dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	case 3:  return sig_backprop_horner_lanes_<T, 3>(path, out, sig_derivs, sig, batch_size, dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	case 4:  return sig_backprop_horner_lanes_<T, 4>(path, out, sig_derivs, sig, batch_size, dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	case 5:  return sig_backprop_horner_lanes_<T, 5>(path, out, sig_derivs, sig, batch_size, dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	case 6:  return sig_backprop_horner_lanes_<T, 6>(path, out, sig_derivs, sig, batch_size, dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	case 7:  return sig_backprop_horner_lanes_<T, 7>(path, out, sig_derivs, sig, batch_size, dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	case 8:  return sig_backprop_horner_lanes_<T, 8>(path, out, sig_derivs, sig, batch_size, dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	case 9:  return sig_backprop_horner_lanes_<T, 9>(path, out, sig_derivs, sig, batch_size, dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	case 10: return sig_backprop_horner_lanes_<T, 10>(path, out, sig_derivs, sig, batch_size, dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	default: return sig_backprop_horner_lanes_<T, 0>(path, out, sig_derivs, sig, batch_size, dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
	}
}

//////////////////////////////////////////////////////////////////////////////////////////////
// Single-path fused top-down rewind + DFS Horner backpropagation
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T, uint64_t D>
FORCE_INLINE void step_bwd_m3_single_(
	T* sig,
	T* grad,
	const T* RESTRICT z,
	T* RESTRICT zbar,
	uint64_t dim
) {
	const uint64_t d = D ? D : dim;
	const T half = static_cast<T>(0.5);
	const T inv3 = static_cast<T>(1.0 / 3.0);
	T* RESTRICT S1 = sig + 1;
	T* RESTRICT S2 = sig + 1 + d;
	T* RESTRICT G1 = grad + 1;
	T* RESTRICT G2 = grad + 1 + d;
	const T* RESTRICT G3 = grad + 1 + d + d * d;

	SmallBuf_<T, 2048> dyn(4 * d);
	T* g1_orig = dyn.data(), *az1 = g1_orig + d, *az2 = az1 + d, *az3 = az2 + d;
	for (uint64_t c = 0; c < d; ++c) {
		g1_orig[c] = G1[c];
		az1[c] = az2[c] = az3[c] = static_cast<T>(0);
	}
	for (uint64_t i1 = 0; i1 < d; ++i1) {
		const T z1 = z[i1];
		const T s1 = S1[i1] - z1;
		S1[i1] = s1;
		const T g1 = g1_orig[i1];
		const T u1_2 = s1 + z1 * half;
		const T u1_3 = s1 + z1 * inv3;
		const T u1_3_s = u1_3 * half;
		T au1_2 = static_cast<T>(0), au1_3 = static_cast<T>(0);
		const uint64_t base2 = i1 * d;
		for (uint64_t i2 = 0; i2 < d; ++i2) {
			const uint64_t p2 = base2 + i2;
			const T z2 = z[i2];
			const T s2 = S2[p2] - u1_2 * z2;
			S2[p2] = s2;
			const T g2 = G2[p2];
			az1[i2] += g2 * u1_2;
			au1_2 += g2 * z2;

			const T u2_3 = s2 + u1_3_s * z2;
			const T au2_3 = (D != 0)
				? vec_dot_mult_add_fixed<T, D ? D : 1>(G3 + p2 * d, z, az1, u2_3)
				: dot_product_mult_add(z, G3 + p2 * d, az1, u2_3, d);
			G2[p2] = g2 + au2_3;
			az2[i2] += au2_3 * u1_3;
			au1_3 += au2_3 * z2;
		}
		au1_3 *= half;
		G1[i1] = g1 + au1_2 + au1_3;
		az2[i1] += au1_2;
		az3[i1] += au1_3;
	}
	for (uint64_t c = 0; c < d; ++c)
		zbar[c] = g1_orig[c] + (az1[c] + half * az2[c] + inv3 * az3[c]);
}

template<std::floating_point T, uint64_t D>
FORCE_INLINE void step_bwd_m4_single_(
	T* sig,
	T* grad,
	const T* RESTRICT z,
	T* RESTRICT zbar,
	uint64_t dim
) {
	const uint64_t d = D ? D : dim;
	const T half = static_cast<T>(0.5);
	const T inv3 = static_cast<T>(1.0 / 3.0);
	const T inv4 = static_cast<T>(0.25);
	T* RESTRICT S1 = sig + 1;
	T* RESTRICT S2 = sig + 1 + d;
	T* RESTRICT S3 = sig + 1 + d + d * d;
	T* RESTRICT G1 = grad + 1;
	T* RESTRICT G2 = grad + 1 + d;
	T* RESTRICT G3 = grad + 1 + d + d * d;
	const T* RESTRICT G4 = grad + 1 + d + d * d + d * d * d;

	SmallBuf_<T, 2048> dyn(5 * d);
	T* g1_orig = dyn.data(), *az1 = g1_orig + d, *az2 = az1 + d, *az3 = az2 + d, *az4 = az3 + d;
	for (uint64_t c = 0; c < d; ++c) {
		g1_orig[c] = G1[c];
		az1[c] = az2[c] = az3[c] = az4[c] = static_cast<T>(0);
	}
	for (uint64_t i1 = 0; i1 < d; ++i1) {
		const T z1 = z[i1];
		const T s1 = S1[i1] - z1;
		S1[i1] = s1;
		const T g1 = g1_orig[i1];
		const T u1_2 = s1 + z1 * half;
		const T u1_3 = s1 + z1 * inv3;
		const T u1_4 = s1 + z1 * inv4;
		const T u1_3_s = u1_3 * half;
		const T u1_4_s = u1_4 * inv3;
		T au1_2 = static_cast<T>(0), au1_3 = static_cast<T>(0), au1_4 = static_cast<T>(0);
		const uint64_t base2 = i1 * d;
		for (uint64_t i2 = 0; i2 < d; ++i2) {
			const uint64_t p2 = base2 + i2;
			const T z2 = z[i2];
			const T s2 = S2[p2] - u1_2 * z2;
			S2[p2] = s2;
			const T g2 = G2[p2];
			az1[i2] += g2 * u1_2;
			au1_2 += g2 * z2;

			const T u2_3 = s2 + u1_3_s * z2;
			const T u2_4 = s2 + u1_4_s * z2;
			const T u2_4_s = u2_4 * half;
			T au2_3 = static_cast<T>(0), au2_4 = static_cast<T>(0);
			const uint64_t base3 = p2 * d;
			for (uint64_t i3 = 0; i3 < d; ++i3) {
				const uint64_t p3 = base3 + i3;
				const T z3 = z[i3];
				const T s3 = S3[p3] - u2_3 * z3;
				S3[p3] = s3;
				const T g3 = G3[p3];
				az1[i3] += g3 * u2_3;
				au2_3 += g3 * z3;

				const T u3_4 = s3 + u2_4_s * z3;
				const T au3_4 = (D != 0)
					? vec_dot_mult_add_fixed<T, D ? D : 1>(G4 + p3 * d, z, az1, u3_4)
					: dot_product_mult_add(z, G4 + p3 * d, az1, u3_4, d);
				G3[p3] = g3 + au3_4;
				az2[i3] += au3_4 * u2_4;
				au2_4 += au3_4 * z3;
			}
			au2_4 *= half;
			G2[p2] = g2 + au2_3 + au2_4;
			az2[i2] += au2_3 * u1_3;
			au1_3 += au2_3 * z2;
			az3[i2] += au2_4 * u1_4;
			au1_4 += au2_4 * z2;
		}
		au1_3 *= half;
		au1_4 *= inv3;
		G1[i1] = g1 + au1_2 + au1_3 + au1_4;
		az2[i1] += au1_2;
		az3[i1] += au1_3;
		az4[i1] += au1_4;
	}
	for (uint64_t c = 0; c < d; ++c)
		zbar[c] = g1_orig[c] + (az1[c] + half * az2[c] + inv3 * az3[c] + inv4 * az4[c]);
}

template<std::floating_point T, uint64_t D>
void dfs_bwd_single_(
	T* sig,
	T* grad,
	const T* RESTRICT z,
	T* RESTRICT az,
	uint64_t dim,
	uint64_t degree,
	const uint64_t* level_index,
	const T* recip,
	uint64_t k,
	uint64_t parent_idx,
	const T* u_prev,
	T* au_out
) {
	const uint64_t d = D ? D : dim;
	const uint64_t rem = degree - k;
	T* Sk = sig + level_index[k];
	T* Gk = grad + level_index[k];

	if (k >= 2) {
		for (uint64_t r = 0; r <= rem; ++r) au_out[r] = static_cast<T>(0);
	}
	T u_prev_scaled[16];
	if (k == 1) {
		for (uint64_t r = 1; r <= rem; ++r) u_prev_scaled[r] = recip[r + 1];
	}
	else {
		for (uint64_t r = 1; r <= rem; ++r) u_prev_scaled[r] = u_prev[r] * recip[r + 1];
	}

	if (k == degree - 1) {
		const T* Gm = grad + level_index[degree];
		const T u_p0 = u_prev[0];
		const T u_p1 = u_prev[1];
		const T u_p1_s = u_prev_scaled[1];
		T au0 = static_cast<T>(0), au1 = static_cast<T>(0);
		for (uint64_t i = 0; i < d; ++i) {
			const uint64_t idx = parent_idx * d + i;
			const T zi = z[i];
			const T sk = Sk[idx] - u_p0 * zi;
			Sk[idx] = sk;
			const T gk = Gk[idx];
			az[1 * d + i] += gk * u_p0;
			au0 += gk * zi;

			const T uk = sk + u_p1_s * zi;
			const T aum = (D != 0)
				? vec_dot_mult_add_fixed<T, D ? D : 1>(Gm + idx * d, z, az + 1 * d, uk)
				: dot_product_mult_add(z, Gm + idx * d, az + 1 * d, uk, d);
			Gk[idx] = gk + aum;
			az[2 * d + i] += aum * u_p1;
			au1 += aum * zi;
		}
		au_out[0] = au0;
		au_out[1] = au1 * recip[2];
		return;
	}

	T u_cur[16], au_child[16];
	for (uint64_t i = 0; i < d; ++i) {
		const uint64_t idx = parent_idx * d + i;
		const T zi = z[i];
		const T sk = (k == 1) ? (Sk[idx] - zi) : (Sk[idx] - u_prev[0] * zi);
		Sk[idx] = sk;
		const T gk = Gk[idx];
		if (k >= 2) {
			az[1 * d + i] += gk * u_prev[0];
			au_out[0] += gk * zi;
		}
		for (uint64_t r = 1; r <= rem; ++r)
			u_cur[r - 1] = sk + u_prev_scaled[r] * zi;

		dfs_bwd_single_<T, D>(sig, grad, z, az, dim, degree, level_index, recip, k + 1, idx, u_cur, au_child);

		T sum_au = gk;
		for (uint64_t r = 0; r < rem; ++r) {
			const T auc = au_child[r];
			sum_au += auc;
			if (k == 1) {
				az[(r + 2) * d + i] += auc;
			}
			else {
				az[(r + 2) * d + i] += auc * u_prev[r + 1];
				au_out[r + 1] += auc * zi;
			}
		}
		Gk[idx] = sum_au;
	}
	if (k >= 2) {
		for (uint64_t r = 1; r <= rem; ++r)
			au_out[r] *= recip[r + 1];
	}
}

template<std::floating_point T, uint64_t D>
void sig_backprop_single_m3_transposed_(
	const T* path_ptr,
	T* out_ptr,
	const T* deriv_ptr,
	const T* sig_ptr,
	uint64_t dimension,
	uint64_t aug_dim,
	uint64_t length,
	bool time_aug,
	T end_time,
	bool scalar_term
) {
	constexpr uint64_t L = full_vec_lanes<T>;
	const FullSimd<T> desc;
	const uint64_t d = D ? D : aug_dim;
	const uint64_t d2 = d * d;
	const uint64_t pad2 = (d2 + L - 1) & ~(L - 1);
	const uint64_t vecs2 = pad2 / L;
	const uint64_t src_off = scalar_term ? 1 : 0;
	const T half = static_cast<T>(0.5);
	const T inv3 = static_cast<T>(1.0 / 3.0);

	constexpr uint64_t d_cap = D ? D : 16;
	T S1[d_cap], S2[d_cap * d_cap], G1[d_cap], G2[d_cap * d_cap];
	std::memcpy(S1, sig_ptr + src_off, d * sizeof(T));
	std::memcpy(S2, sig_ptr + src_off + d, d2 * sizeof(T));
	std::memcpy(G1, deriv_ptr + src_off, d * sizeof(T));
	std::memcpy(G2, deriv_ptr + src_off + d, d2 * sizeof(T));
	const T* G3_in = deriv_ptr + src_off + d + d2;

	SmallBuf_<LaneVec<T>, 16384> work_buf((d + 2) * vecs2);
	T* g3_t = reinterpret_cast<T*>(work_buf.data());
	T* u2 = reinterpret_cast<T*>(work_buf.data() + d * vecs2);
	T* au2 = reinterpret_cast<T*>(work_buf.data() + (d + 1) * vecs2);
	for (uint64_t i3 = 0; i3 < d; ++i3) {
		T* dst = g3_t + i3 * pad2;
		for (uint64_t p2 = 0; p2 < d2; ++p2) dst[p2] = G3_in[p2 * d + i3];
		for (uint64_t p2 = d2; p2 < pad2; ++p2) dst[p2] = static_cast<T>(0);
	}

	const T time_step = time_aug && length > 1 ? end_time / static_cast<T>(length - 1) : static_cast<T>(0);
	T z[d_cap], z_next[d_cap], u1_3_arr[d_cap], g1_orig[d_cap], az1[d_cap], az2[d_cap], az3[d_cap];
	std::fill_n(z_next, dimension, static_cast<T>(0));
	for (uint64_t t = length - 1; t > 0; --t) {
		const T* prev_p = path_ptr + (t - 1) * dimension;
		const T* next_p = prev_p + dimension;
		for (uint64_t c = 0; c < dimension; ++c) z[c] = next_p[c] - prev_p[c];
		if (time_aug) z[dimension] = static_cast<T>(t) * time_step - static_cast<T>(t - 1) * time_step;
		for (uint64_t c = 0; c < d; ++c) {
			g1_orig[c] = G1[c];
			az1[c] = az2[c] = az3[c] = static_cast<T>(0);
		}
		// Step 1: single top-down rewind of S1..S2 + target=2 adjoint + record u2_3.
		for (uint64_t i1 = 0; i1 < d; ++i1) {
			const T z1 = z[i1], s1 = S1[i1] - z1;
			S1[i1] = s1;
			const T u1_2 = s1 + z1 * half;
			const T u1_3 = s1 + z1 * inv3;
			u1_3_arr[i1] = u1_3;
			const T u1_3_s = u1_3 * half;
			T au1_2 = static_cast<T>(0);
			const uint64_t base2 = i1 * d;
			for (uint64_t i2 = 0; i2 < d; ++i2) {
				const uint64_t p2 = base2 + i2;
				const T z2 = z[i2], s2 = S2[p2] - u1_2 * z2;
				S2[p2] = s2;
				const T g2 = G2[p2];
				az1[i2] += g2 * u1_2;
				au1_2 += g2 * z2;
				u2[p2] = s2 + u1_3_s * z2;
			}
			G1[i1] = g1_orig[i1] + au1_2;
			az2[i1] += au1_2;
		}
		for (uint64_t p2 = d2; p2 < pad2; ++p2) u2[p2] = static_cast<T>(0);

		// Step 2: full-width SIMD pass over transposed G3_T.
		for (uint64_t i3 = 0; i3 < d; ++i3) {
			const T* g_row = g3_t + i3 * pad2;
			const auto zv = hn::Set(desc, z[i3]);
			auto az_acc = hn::Zero(desc);
			if (i3 == 0) {
				for (uint64_t p2 = 0; p2 < pad2; p2 += L) {
					const auto g = hn::Load(desc, g_row + p2);
					az_acc = hn::MulAdd(g, hn::Load(desc, u2 + p2), az_acc);
					hn::Store(hn::Mul(g, zv), desc, au2 + p2);
				}
			}
			else {
				for (uint64_t p2 = 0; p2 < pad2; p2 += L) {
					const auto g = hn::Load(desc, g_row + p2);
					az_acc = hn::MulAdd(g, hn::Load(desc, u2 + p2), az_acc);
					hn::Store(hn::MulAdd(g, zv, hn::Load(desc, au2 + p2)), desc, au2 + p2);
				}
			}
			az1[i3] += hn::ReduceSum(desc, az_acc);
		}

		// Step 3: propagate au2 into G2, G1, az2, az3.
		for (uint64_t i1 = 0; i1 < d; ++i1) {
			const T u1_3 = u1_3_arr[i1];
			T au1_3 = static_cast<T>(0);
			const uint64_t base2 = i1 * d;
			for (uint64_t i2 = 0; i2 < d; ++i2) {
				const uint64_t p2 = base2 + i2;
				const T a = au2[p2];
				G2[p2] += a;
				az2[i2] += a * u1_3;
				au1_3 += a * z[i2];
			}
			au1_3 *= half;
			G1[i1] += au1_3;
			az3[i1] += au1_3;
		}
		T* dst = out_ptr + t * dimension;
		for (uint64_t c = 0; c < dimension; ++c) {
			const T zb = g1_orig[c] + (az1[c] + half * az2[c] + inv3 * az3[c]);
			dst[c] = zb - z_next[c];
			z_next[c] = zb;
		}
	}
	for (uint64_t c = 0; c < dimension; ++c) out_ptr[c] = -z_next[c];
}

template<std::floating_point T, uint64_t D>
void sig_backprop_single_m4_transposed_(
	const T* path_ptr,
	T* out_ptr,
	const T* deriv_ptr,
	const T* sig_ptr,
	uint64_t dimension,
	uint64_t aug_dim,
	uint64_t length,
	bool time_aug,
	T end_time,
	bool scalar_term
) {
	constexpr uint64_t L = full_vec_lanes<T>;
	const FullSimd<T> desc;
	const uint64_t d = D ? D : aug_dim;
	const uint64_t d2 = d * d;
	const uint64_t d3 = d2 * d;
	const uint64_t pad3 = (d3 + L - 1) & ~(L - 1);
	const uint64_t vecs3 = pad3 / L;
	const uint64_t src_off = scalar_term ? 1 : 0;
	const uint64_t sig_len_m1_ns = d + d2 + d3;
	const T half = static_cast<T>(0.5);
	const T inv3 = static_cast<T>(1.0 / 3.0);
	const T inv4 = static_cast<T>(0.25);

	SmallBuf_<T, 8192> sg_buf(2 * sig_len_m1_ns);
	SmallBuf_<LaneVec<T>, 24576> work_buf((d + 2) * vecs3);
	T* S1 = sg_buf.data();
	T* S2 = S1 + d;
	T* S3 = S2 + d2;
	T* G1 = S1 + sig_len_m1_ns;
	T* G2 = G1 + d;
	T* G3 = G2 + d2;
	std::memcpy(S1, sig_ptr + src_off, sig_len_m1_ns * sizeof(T));
	std::memcpy(G1, deriv_ptr + src_off, sig_len_m1_ns * sizeof(T));
	const T* G4_in = deriv_ptr + src_off + sig_len_m1_ns;

	T* g4_t = reinterpret_cast<T*>(work_buf.data());
	T* u3 = reinterpret_cast<T*>(work_buf.data() + d * vecs3);
	T* au3 = reinterpret_cast<T*>(work_buf.data() + (d + 1) * vecs3);
	// Pack G4 into vector-blocked layout g4_t[(b * d + i4) * L + lane] (strictly sequential reads).
	std::memset(g4_t, 0, d * vecs3 * sizeof(LaneVec<T>));
	for (uint64_t p3 = 0; p3 < d3; ++p3) {
		const uint64_t b = p3 / L, lane = p3 % L;
		T* blk = g4_t + b * d * L;
		const T* src = G4_in + p3 * d;
		for (uint64_t i4 = 0; i4 < d; ++i4)
			blk[i4 * L + lane] = src[i4];
	}

	constexpr uint64_t d_cap = D ? D : 16;
	const T time_step = time_aug && length > 1 ? end_time / static_cast<T>(length - 1) : static_cast<T>(0);
	T z[d_cap], z_next[d_cap], u1_4_arr[d_cap], u2_4_arr[d_cap * d_cap];
	T g1_orig[d_cap], az1[d_cap], az2[d_cap], az3[d_cap], az4[d_cap];
	std::fill_n(z_next, dimension, static_cast<T>(0));
	for (uint64_t t = length - 1; t > 0; --t) {
		const T* prev_p = path_ptr + (t - 1) * dimension;
		const T* next_p = prev_p + dimension;
		for (uint64_t c = 0; c < dimension; ++c) z[c] = next_p[c] - prev_p[c];
		if (time_aug) z[dimension] = static_cast<T>(t) * time_step - static_cast<T>(t - 1) * time_step;
		for (uint64_t c = 0; c < d; ++c) {
			g1_orig[c] = G1[c];
			az1[c] = az2[c] = az3[c] = az4[c] = static_cast<T>(0);
		}
		// Step 1: single top-down rewind of S1..S3 + target=2,3 adjoints + record u1_4, u2_4, u3_4.
		for (uint64_t i1 = 0; i1 < d; ++i1) {
			const T z1 = z[i1], s1 = S1[i1] - z1;
			S1[i1] = s1;
			const T u1_2 = s1 + z1 * half;
			const T u1_3 = s1 + z1 * inv3;
			const T u1_4 = s1 + z1 * inv4;
			u1_4_arr[i1] = u1_4;
			const T u1_3_s = u1_3 * half;
			const T u1_4_s = u1_4 * inv3;
			T au1_2 = static_cast<T>(0), au1_3 = static_cast<T>(0);
			const uint64_t base2 = i1 * d;
			for (uint64_t i2 = 0; i2 < d; ++i2) {
				const uint64_t p2 = base2 + i2;
				const T z2 = z[i2], s2 = S2[p2] - u1_2 * z2;
				S2[p2] = s2;
				const T g2 = G2[p2];
				az1[i2] += g2 * u1_2;
				au1_2 += g2 * z2;
				const T u2_3 = s2 + u1_3_s * z2;
				const T u2_4 = s2 + u1_4_s * z2;
				u2_4_arr[p2] = u2_4;
				const T u2_4_s = u2_4 * half;
				const uint64_t base3 = p2 * d;
				T au2_3 = static_cast<T>(0);
				if constexpr (D != 0) {
					au2_3 = b1_bwd_s1_i3_fixed_<T, D>(S3 + base3, G3 + base3, u3 + base3, z, az1, u2_3, u2_4_s);
				}
				else {
					for (uint64_t i3 = 0; i3 < d; ++i3) {
						const uint64_t p3 = base3 + i3;
						const T z3 = z[i3], s3 = S3[p3] - u2_3 * z3;
						S3[p3] = s3;
						const T g3 = G3[p3];
						az1[i3] += g3 * u2_3;
						au2_3 += g3 * z3;
						u3[p3] = s3 + u2_4_s * z3;
					}
				}
				G2[p2] = g2 + au2_3;
				az2[i2] += au2_3 * u1_3;
				au1_3 += au2_3 * z2;
			}
			au1_3 *= half;
			G1[i1] = g1_orig[i1] + au1_2 + au1_3;
			az2[i1] += au1_2;
			az3[i1] += au1_3;
		}
		for (uint64_t p3 = d3; p3 < pad3; ++p3) u3[p3] = static_cast<T>(0);

		// Step 2: full-width SIMD sequential pass over vector-blocked G4_T.
#if !HWY_HAVE_SCALABLE
		constexpr uint64_t max_reg_d = (full_vec_lanes<double> >= 8) ? 10 : 5;
		if constexpr (D != 0 && D <= max_reg_d) {
			hn::Vec<FullSimd<T>> zv[D], az1v[D];
			for (uint64_t i4 = 0; i4 < D; ++i4) {
				zv[i4] = hn::Set(desc, z[i4]);
				az1v[i4] = hn::Zero(desc);
			}
			for (uint64_t b = 0; b < vecs3; ++b) {
				const uint64_t p3 = b * L;
				const auto u = hn::Load(desc, u3 + p3);
				const T* blk = g4_t + b * D * L;
				auto au = hn::Zero(desc);
				for (uint64_t i4 = 0; i4 < D; ++i4) {
					const auto g = hn::Load(desc, blk + i4 * L);
					au = hn::MulAdd(g, zv[i4], au);
					az1v[i4] = hn::MulAdd(g, u, az1v[i4]);
				}
				hn::Store(au, desc, au3 + p3);
			}
			for (uint64_t i4 = 0; i4 < D; ++i4)
				az1[i4] += hn::ReduceSum(desc, az1v[i4]);
		}
		else
#endif
		{
			LaneVec<T> az1_acc[d_cap];
			for (uint64_t i4 = 0; i4 < d; ++i4) hn::Store(hn::Zero(desc), desc, az1_acc[i4].v);
			for (uint64_t b = 0; b < vecs3; ++b) {
				const uint64_t p3 = b * L;
				const auto u = hn::Load(desc, u3 + p3);
				const T* blk = g4_t + b * d * L;
				auto au = hn::Zero(desc);
				for (uint64_t i4 = 0; i4 < d; ++i4) {
					const auto g = hn::Load(desc, blk + i4 * L);
					au = hn::MulAdd(g, hn::Set(desc, z[i4]), au);
					hn::Store(hn::MulAdd(g, u, hn::Load(desc, az1_acc[i4].v)), desc, az1_acc[i4].v);
				}
				hn::Store(au, desc, au3 + p3);
			}
			for (uint64_t i4 = 0; i4 < d; ++i4)
				az1[i4] += hn::ReduceSum(desc, hn::Load(desc, az1_acc[i4].v));
		}

		// Step 3: propagate target=4 adjoint au3 into G3, G2, G1, az2, az3, az4.
		for (uint64_t i1 = 0; i1 < d; ++i1) {
			const T u1_4 = u1_4_arr[i1];
			T au1_4 = static_cast<T>(0);
			const uint64_t base2 = i1 * d;
			for (uint64_t i2 = 0; i2 < d; ++i2) {
				const uint64_t p2 = base2 + i2;
				const T u2_4 = u2_4_arr[p2];
				const uint64_t base3 = p2 * d;
				T au2_4 = static_cast<T>(0);
				if constexpr (D != 0) {
					au2_4 = b1_bwd_s3_i3_fixed_<T, D>(G3 + base3, au3 + base3, z, az2, u2_4);
				}
				else {
					for (uint64_t i3 = 0; i3 < d; ++i3) {
						const uint64_t p3 = base3 + i3;
						const T a = au3[p3];
						G3[p3] += a;
						az2[i3] += a * u2_4;
						au2_4 += a * z[i3];
					}
				}
				au2_4 *= half;
				G2[p2] += au2_4;
				az3[i2] += au2_4 * u1_4;
				au1_4 += au2_4 * z[i2];
			}
			au1_4 *= inv3;
			G1[i1] += au1_4;
			az4[i1] += au1_4;
		}
		T* dst = out_ptr + t * dimension;
		for (uint64_t c = 0; c < dimension; ++c) {
			const T zb = g1_orig[c] + (az1[c] + half * az2[c] + inv3 * az3[c] + inv4 * az4[c]);
			dst[c] = zb - z_next[c];
			z_next[c] = zb;
		}
	}
	for (uint64_t c = 0; c < dimension; ++c) out_ptr[c] = -z_next[c];
}

template<std::floating_point T, uint64_t D>
void sig_backprop_single_path_(
	const T* path_ptr,
	T* out_ptr,
	const T* deriv_ptr,
	const T* sig_ptr,
	uint64_t dimension,
	uint64_t length,
	uint64_t degree,
	bool time_aug,
	bool lead_lag,
	T end_time,
	bool scalar_term
) {
	const Path<T> path_obj(path_ptr, dimension, length, time_aug, lead_lag, end_time);
	const uint64_t d = D ? D : path_obj.dimension();
	if constexpr (full_vec_lanes<T> > 1) {
		if (!lead_lag && length >= 4 && d >= 2 && d <= 16) {
			if (degree == 3) {
				sig_backprop_single_m3_transposed_<T, D>(path_ptr, out_ptr, deriv_ptr, sig_ptr,
					dimension, d, length, time_aug, end_time, scalar_term);
				return;
			}
			if (degree == 4) {
				sig_backprop_single_m4_transposed_<T, D>(path_ptr, out_ptr, deriv_ptr, sig_ptr,
					dimension, d, length, time_aug, end_time, scalar_term);
				return;
			}
		}
	}
	uint64_t level_index[18];
	populate_level_index(level_index, d, degree + 2);
	const uint64_t sig_len_m1 = level_index[degree];
	const uint64_t sig_len = level_index[degree + 1];
	const uint64_t src_off = scalar_term ? 1 : 0;

	SmallBuf_<T, 16384> sig_storage(sig_len_m1);
	SmallBuf_<T, 32768> grad_storage(sig_len);
	T* sig_buf = sig_storage.data();
	T* grad_buf = grad_storage.data();
	sig_buf[0] = static_cast<T>(1);
	std::memcpy(sig_buf + 1, sig_ptr + src_off, (sig_len_m1 - 1) * sizeof(T));
	grad_buf[0] = static_cast<T>(0);
	std::memcpy(grad_buf + 1, deriv_ptr + src_off, (sig_len - 1) * sizeof(T));

	T recip[17];
	for (uint64_t level = 1; level <= degree; ++level)
		recip[level] = static_cast<T>(1) / static_cast<T>(level);

	SmallBuf_<T, 2048> z_storage(3 * d);
	T* z = z_storage.data(), *zb = z + d, *z_next = zb + d;
	SmallBuf_<T, 2048> az_storage(degree >= 5 ? (degree + 2) * d : 0);
	T* az_generic = az_storage.data();
	T* g1_generic = az_generic + (degree + 1) * d;

	auto run_step = [&]() HWY_ATTR {
		if (degree == 2) {
			// Handles time_aug / lead_lag degree == 2 cleanly via M=2 step
			const T half = static_cast<T>(0.5);
			T* RESTRICT S1 = sig_buf + 1;
			T* RESTRICT G1 = grad_buf + 1;
			const T* RESTRICT G2 = grad_buf + 1 + d;
			for (uint64_t c = 0; c < d; ++c) zb[c] = G1[c];
			for (uint64_t i1 = 0; i1 < d; ++i1) {
				const T z1 = z[i1];
				const T s1 = S1[i1] - z1;
				S1[i1] = s1;
				const T u1_2 = s1 + z1 * half;
				const T au1_2 = (D != 0)
					? vec_dot_mult_add_fixed<T, D ? D : 1>(G2 + i1 * d, z, zb, u1_2)
					: dot_product_mult_add(z, G2 + i1 * d, zb, u1_2, d);
				G1[i1] += au1_2;
				zb[i1] += half * au1_2;
			}
		}
		else if (degree == 3) {
			step_bwd_m3_single_<T, D>(sig_buf, grad_buf, z, zb, d);
		}
		else if (degree == 4) {
			step_bwd_m4_single_<T, D>(sig_buf, grad_buf, z, zb, d);
		}
		else {
			std::memcpy(g1_generic, grad_buf + 1, d * sizeof(T));
			std::memset(az_generic, 0, (degree + 1) * d * sizeof(T));
			dfs_bwd_single_<T, D>(sig_buf, grad_buf, z, az_generic, d, degree, level_index, recip, 1, 0, nullptr, nullptr);
			for (uint64_t c = 0; c < d; ++c) {
				T acc = static_cast<T>(0);
				for (uint64_t r = degree; r >= 2; --r)
					acc += az_generic[r * d + c] * recip[r];
				zb[c] = g1_generic[c] + (az_generic[1 * d + c] + acc);
			}
		}
	};

	if (!lead_lag) {
		const T time_step = time_aug && length > 1 ? end_time / static_cast<T>(length - 1) : static_cast<T>(0);
		std::fill_n(z_next, dimension, static_cast<T>(0));
		for (uint64_t t = length - 1; t > 0; --t) {
			const T* prev_p = path_ptr + (t - 1) * dimension;
			const T* next_p = prev_p + dimension;
			for (uint64_t c = 0; c < dimension; ++c) z[c] = next_p[c] - prev_p[c];
			if (time_aug) z[dimension] = static_cast<T>(t) * time_step - static_cast<T>(t - 1) * time_step;
			run_step();
			T* dst = out_ptr + t * dimension;
			for (uint64_t c = 0; c < dimension; ++c) {
				dst[c] = zb[c] - z_next[c];
				z_next[c] = zb[c];
			}
		}
		for (uint64_t c = 0; c < dimension; ++c)
			out_ptr[c] = -z_next[c];
		return;
	}

	// lead_lag == true: accumulate into zeroed output
	std::fill_n(out_ptr, length * dimension, static_cast<T>(0));
	Point<T> prev_pt(path_obj.end());
	Point<T> next_pt(path_obj.end());
	--prev_pt;
	--prev_pt;
	--next_pt;
	Point<T> first_pt(path_obj.begin());
	T* pos = out_ptr + (length - 1) * dimension;
	bool parity = false;

	while (next_pt != first_pt) {
		for (uint64_t i = 0; i < d; ++i) z[i] = next_pt[i] - prev_pt[i];
		run_step();
		T* neg = pos - dimension;
		const T* s = zb + (parity ? dimension : 0);
		for (uint64_t c = 0; c < dimension; ++c) {
			pos[c] += s[c];
			neg[c] -= s[c];
		}
		--next_pt;
		if (next_pt != first_pt) {
			--prev_pt;
			if (parity) pos -= dimension;
			parity = !parity;
		}
	}
}

template<std::floating_point T>
void dispatch_sig_backprop_single_path_(
	const T* path_ptr, T* out_ptr, const T* deriv_ptr, const T* sig_ptr,
	uint64_t dimension, uint64_t aug_dim, uint64_t length, uint64_t degree,
	bool time_aug, bool lead_lag, T end_time, bool scalar_term
) {
	switch (aug_dim) {
	case 2:  return sig_backprop_single_path_<T, 2>(path_ptr, out_ptr, deriv_ptr, sig_ptr, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term);
	case 3:  return sig_backprop_single_path_<T, 3>(path_ptr, out_ptr, deriv_ptr, sig_ptr, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term);
	case 4:  return sig_backprop_single_path_<T, 4>(path_ptr, out_ptr, deriv_ptr, sig_ptr, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term);
	case 5:  return sig_backprop_single_path_<T, 5>(path_ptr, out_ptr, deriv_ptr, sig_ptr, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term);
	case 6:  return sig_backprop_single_path_<T, 6>(path_ptr, out_ptr, deriv_ptr, sig_ptr, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term);
	case 7:  return sig_backprop_single_path_<T, 7>(path_ptr, out_ptr, deriv_ptr, sig_ptr, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term);
	case 8:  return sig_backprop_single_path_<T, 8>(path_ptr, out_ptr, deriv_ptr, sig_ptr, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term);
	case 9:  return sig_backprop_single_path_<T, 9>(path_ptr, out_ptr, deriv_ptr, sig_ptr, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term);
	case 10: return sig_backprop_single_path_<T, 10>(path_ptr, out_ptr, deriv_ptr, sig_ptr, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term);
	default: return sig_backprop_single_path_<T, 0>(path_ptr, out_ptr, deriv_ptr, sig_ptr, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term);
	}
}

template<std::floating_point T>
void sig_backprop_(
	const T* path,
	T* out,
	const T* sig_derivs,
	const T* sig,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t length,
	uint64_t degree,
	bool time_aug = false,
	bool lead_lag = false,
	T end_time = 1.,
	bool scalar_term = true,
	int n_jobs = 1,
	const T* correction = nullptr,
	uint64_t correction_len = 0,
	uint64_t correction_batch_stride = 0,
	uint64_t correction_segment_stride = 0,
	int method = 0,
	uint64_t ps_split = 0
)
{
	if (signature_method::use_prefix_suffix<T>(method, ps_split, batch_size, dimension, length, degree,
		time_aug, lead_lag, correction_len, false, true, n_jobs)) {
		if (correction_len) {
			if (!dimension) throw std::invalid_argument("sig_backprop received path of dimension 0");
			validate_signature_correction_args_(correction, correction_len, dimension, degree, lead_lag);
			signature_prefix_suffix_correction_<true, T>(path, out, sig_derivs, batch_size, dimension, length, degree, time_aug,
				end_time, scalar_term, n_jobs, ps_split, correction, correction_len, correction_batch_stride, correction_segment_stride);
			return;
		}
		signature_prefix_suffix_backprop_(path, out, sig_derivs, sig, batch_size, dimension, length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs, ps_split);
		return;
	}
	//Deal with trivial cases
	if (dimension == 0) { throw std::invalid_argument("sig_backprop received path of dimension 0"); }
	validate_signature_correction_args_(correction, correction_len, dimension, degree, lead_lag);

	Path<T> dummy_path_obj(nullptr, dimension, length, time_aug, lead_lag, end_time); //Work with path_obj to capture time_aug, lead_lag transformations

	const uint64_t flat_path_length = dimension * length;
	const uint64_t aug_dim = dummy_path_obj.dimension();
	const uint64_t sig_len_ = ::sig_length(aug_dim, degree);
	const uint64_t in_stride = scalar_term ? sig_len_ : sig_len_ - 1;
	const bool has_correction = correction_len != 0;

	if (dummy_path_obj.length() <= 1 || degree == 0) {
		std::fill_n(out, flat_path_length * batch_size, static_cast<T>(0.));
		return;
	}

	// Analytic O(d) fast path for degree == 1 or aug_dim == 1 without correction.
	if (!has_correction && (degree == 1 || aug_dim == 1)) {
		const uint64_t g_off = scalar_term ? 1 : 0;
		auto fn = [&](const T* path_ptr, const T* deriv_ptr, T* out_ptr) {
			std::fill_n(out_ptr, flat_path_length, static_cast<T>(0.));
			const T* g = deriv_ptr + g_off;
			for (uint64_t c = 0; c < dimension; ++c) {
				T value = g[c];
				if (lead_lag) value += g[dimension + c];
				if (aug_dim == 1) {
					T power = static_cast<T>(1);
					const T v = path_ptr[length - 1] - path_ptr[0];
					for (uint64_t k = 2; k <= degree; ++k) {
						power *= v / static_cast<T>(k - 1);
						value += g[k - 1] * power;
					}
				}
				out_ptr[c] = -value;
				out_ptr[(length - 1) * dimension + c] = value;
			}
		};
		multi_threaded_batch(fn, batch_size, n_jobs,
			make_batch(path, flat_path_length),
			make_batch(sig_derivs, in_stride),
			make_batch(out, flat_path_length));
		return;
	}

	// Analytic degree == 2 fast path without transforms/correction.
	if (!has_correction && !time_aug && !lead_lag && degree == 2) {
		sig_backprop_quadratic_<T>(path, out, sig_derivs, batch_size, dimension, length, scalar_term, n_jobs);
		return;
	}

	// Lane-batched fused top-down rewind + DFS Horner backprop.
	if constexpr (full_vec_lanes<T> > 1) {
		constexpr uint64_t L = full_vec_lanes<T>;
		const uint64_t min_batch = std::max<uint64_t>(2, L / 2);
		const int max_threads = std::max(1, n_jobs > 0 ? n_jobs : static_cast<int>(get_max_threads()) + 1 + n_jobs);
		const uint64_t group_count = (batch_size + L - 1) / L;
		const bool enough_groups = max_threads == 1
			|| group_count >= static_cast<uint64_t>(max_threads)
			|| (aug_dim <= 6 && group_count >= 2)
			|| (aug_dim <= 10 && group_count * 2 >= static_cast<uint64_t>(max_threads));
		const bool fits_cache = sig_len_ <= (1ULL << 20) / (L * sizeof(T));
		if (!has_correction && degree >= 2 && degree <= 16
			&& (degree >= 3 || time_aug || lead_lag)
			&& aug_dim >= 2 && (aug_dim <= 16 || degree <= 3) && batch_size >= min_batch
			&& fits_cache && enough_groups) {
			const uint64_t rem = batch_size % L;
			if (rem > 0 && rem < min_batch && max_threads == 1) {
				const uint64_t main_batch = batch_size - rem;
				dispatch_sig_backprop_horner_lanes_(path, out, sig_derivs, sig, main_batch,
					dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term, 1);
				for (uint64_t b = main_batch; b < batch_size; ++b) {
					dispatch_sig_backprop_single_path_(
						path + b * flat_path_length, out + b * flat_path_length,
						sig_derivs + b * in_stride, sig + b * in_stride,
						dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term);
				}
				return;
			}
			dispatch_sig_backprop_horner_lanes_(path, out, sig_derivs, sig, batch_size,
				dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
			return;
		}
	}

	// Single-path fused DFS backprop for degree <= 16 without correction.
	if (!has_correction && degree <= 16) {
		auto sig_backprop_func = [&](const T* path_ptr, const T* deriv_ptr, const T* sig_ptr, T* out_ptr) HWY_ATTR {
			dispatch_sig_backprop_single_path_(path_ptr, out_ptr, deriv_ptr, sig_ptr,
				dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term);
		};
		multi_threaded_batch(sig_backprop_func, batch_size, n_jobs,
			make_batch(path, flat_path_length),
			make_batch(sig_derivs, in_stride),
			make_batch(sig, in_stride),
			make_batch(out, flat_path_length));
		return;
	}

	// General fallback (has_correction or degree > 16)
	std::fill_n(out, flat_path_length * batch_size, static_cast<T>(0.));
	auto sig_derivs_copy_uptr = std::make_unique<T[]>(sig_len_ * batch_size);
	T* sig_derivs_copy = sig_derivs_copy_uptr.get();

	auto sig_copy_uptr = std::make_unique<T[]>(sig_len_ * batch_size);
	T* sig_copy = sig_copy_uptr.get();

	if (scalar_term) {
		std::memcpy(sig_derivs_copy, sig_derivs, sig_len_ * batch_size * sizeof(T));
		std::memcpy(sig_copy, sig, sig_len_ * batch_size * sizeof(T));
	} else {
		for (uint64_t b = 0; b < batch_size; ++b) {
			sig_derivs_copy[b * sig_len_] = static_cast<T>(0);
			std::memcpy(sig_derivs_copy + b * sig_len_ + 1, sig_derivs + b * in_stride, in_stride * sizeof(T));
			sig_copy[b * sig_len_] = static_cast<T>(1);
			std::memcpy(sig_copy + b * sig_len_ + 1, sig + b * in_stride, in_stride * sizeof(T));
		}
	}

	if (has_correction) {
		auto level_index_uptr = std::make_unique<uint64_t[]>(degree + 2);
		populate_level_index(level_index_uptr.get(), aug_dim, degree + 2);

		auto sig_backprop_func = [&](const T* path_ptr, const T* corr_ptr, T* sig_derivs_ptr, T* sig_ptr, T* out_ptr) {
			Path<T> path_obj(path_ptr, dimension, length, time_aug, lead_lag, end_time);
			sig_backprop_correction_inplace_<T>(
				path_obj, out_ptr, sig_derivs_ptr, sig_ptr, degree, sig_len_,
				corr_ptr, correction_len, correction_segment_stride,
				level_index_uptr.get());
		};

		multi_threaded_batch(sig_backprop_func, batch_size, n_jobs,
			make_batch(path, flat_path_length),
			make_batch(correction, correction_batch_stride),
			make_batch(sig_derivs_copy, sig_len_),
			make_batch(sig_copy, sig_len_),
			make_batch(out, flat_path_length));
	}
	else {
		auto sig_backprop_func = [&](const T* path_ptr, T* sig_derivs_ptr, T* sig_ptr, T* out_ptr) {
			Path<T> path_obj(path_ptr, dimension, length, time_aug, lead_lag, end_time);
			switch (path_obj.dimension()) {
			case 1: sig_backprop_inplace_<T, 1>(path_obj, out_ptr, sig_derivs_ptr, sig_ptr, degree); break;
			case 2: sig_backprop_inplace_<T, 2>(path_obj, out_ptr, sig_derivs_ptr, sig_ptr, degree); break;
			case 3: sig_backprop_inplace_<T, 3>(path_obj, out_ptr, sig_derivs_ptr, sig_ptr, degree); break;
			case 4: sig_backprop_inplace_<T, 4>(path_obj, out_ptr, sig_derivs_ptr, sig_ptr, degree); break;
			default: sig_backprop_inplace_<T>(path_obj, out_ptr, sig_derivs_ptr, sig_ptr, degree); break;
			}
		};

		multi_threaded_batch(sig_backprop_func, batch_size, n_jobs,
			make_batch(path, flat_path_length),
			make_batch(sig_derivs_copy, sig_len_),
			make_batch(sig_copy, sig_len_),
			make_batch(out, flat_path_length));
	}
}

template<std::floating_point T>
void sig_backprop_correction_inplace_(
	const Path<T>& path,
	T* out,
	T* sig_derivs,
	T* sig,
	uint64_t degree,
	uint64_t sig_len,
	const T* correction,
	uint64_t correction_len,
	uint64_t segment_stride,
	const uint64_t* level_index
) {
	const uint64_t data_dimension = path.data_dimension();
	const uint64_t dimension = path.dimension();
	const uint64_t data_length = path.data_length();
	const uint64_t length = path.length();

	auto local_derivs_uptr = std::make_unique<T[]>(sig_len);
	T* local_derivs = local_derivs_uptr.get();

	auto local_log_derivs_uptr = std::make_unique<T[]>(sig_len);
	T* local_log_derivs = local_log_derivs_uptr.get();

	auto local_log_uptr = std::make_unique<T[]>(sig_len);
	T* local_log = local_log_uptr.get();

	auto inverse_correction_uptr = std::make_unique<T[]>(sig_len);
	T* inverse_correction = inverse_correction_uptr.get();

	auto local_sig_uptr = std::make_unique<T[]>(sig_len);
	T* local_sig = local_sig_uptr.get();

	auto inverse_local_sig_uptr = std::make_unique<T[]>(sig_len);
	T* inverse_local_sig = inverse_local_sig_uptr.get();

	Point<T> prev_pt(path.end());
	Point<T> next_pt(path.end());
	--prev_pt;
	--prev_pt;
	--next_pt;

	Point<T> first_pt(path.begin());
	T* pos = out + (data_length - 1) * data_dimension;
	uint64_t step = length - 2;

	while (next_pt != first_pt) {
		const T* seg_corr = correction == nullptr ? nullptr : correction + step * segment_stride;
		apply_segment_correction_(local_log, seg_corr, correction_len, data_dimension, dimension, degree, level_index);
		write_segment_displacement_(prev_pt, next_pt, local_log, dimension);
		tensor_exp_<T>(local_log, local_sig, dimension, degree);

		inverse_correction[0] = static_cast<T>(0);
		for (uint64_t i = 1; i < sig_len; ++i)
			inverse_correction[i] = -local_log[i];
		tensor_exp_<T>(inverse_correction, inverse_local_sig, dimension, degree);
		sig_combine_inplace_(sig, inverse_local_sig, degree, level_index);

		uncombine_sig_deriv(sig, local_sig, sig_derivs, local_derivs, dimension, degree, level_index);
		tensor_exp_backprop_<T>(local_log_derivs, local_derivs, local_log, dimension, degree);

		T* neg = pos - data_dimension;
		T* s = local_log_derivs + 1;
		for (uint64_t d = 0; d < data_dimension; ++d) {
			pos[d] += s[d];
			neg[d] -= s[d];
		}

		--next_pt;
		if (next_pt != first_pt) {
			--prev_pt;
			pos -= data_dimension;
			--step;
		}
	}
}

template<std::floating_point T, uint64_t dim>
void sig_backprop_inplace_(
	const Path<T>& path, 
	T* out, 
	T* sig_derivs, 
	T* sig, 
	uint64_t degree
) {
	const uint64_t data_dimension = path.data_dimension();
	const uint64_t dimension = dim ? dim : path.dimension();
	const uint64_t data_length = path.data_length();
	const bool lead_lag = path.lead_lag();

	auto level_index_uptr = std::make_unique<uint64_t[]>(degree + 2);
	uint64_t* level_index = level_index_uptr.get();
	populate_level_index(level_index, dimension, degree + 2);

	auto horner_step_uptr = std::make_unique<T[]>(level_index[degree]);
	T* horner_step = horner_step_uptr.get();
	auto horner_derivs_uptr = std::make_unique<T[]>(level_index[degree] - level_index[degree - 1]);
	T* horner_derivs = horner_derivs_uptr.get();
	auto increments_uptr = std::make_unique<T[]>(3 * dimension);
	T* increments = increments_uptr.get();
	T* increment_derivs = increments + dimension;
	T* increment_partials = increment_derivs + dimension;
	auto reciprocals_uptr = std::make_unique<T[]>(degree + 1);
	T* reciprocals = reciprocals_uptr.get();
	for (uint64_t level = 1; level <= degree; ++level)
		reciprocals[level] = static_cast<T>(1) / static_cast<T>(level);

	Point<T> prev_pt(path.end());
	Point<T> next_pt(path.end());
	--prev_pt;
	--prev_pt;
	--next_pt;
	Point<T> first_pt(path.begin());
	T* pos = out + (data_length - 1) * data_dimension;
	bool parity = false;

	while (next_pt != first_pt) {
		for (uint64_t i = 0; i < dimension; ++i)
			increments[i] = prev_pt[i] - next_pt[i];
		// Adjoint only reads sig through degree - 1.
		if (degree > 1)
			signature_horner_step_(sig, increments, dimension, degree - 1, level_index, horner_step);
		for (uint64_t i = 0; i < dimension; ++i) {
			increments[i] = -increments[i];
			increment_derivs[i] = sig_derivs[1 + i];
		}

		// Reverse the in-place Horner updates in ascending level order.
		for (uint64_t target_level = 2; target_level <= degree; ++target_level) {
			for (uint64_t i = 0; i < dimension; ++i)
				horner_step[1 + i] = increments[i] * reciprocals[target_level];
			for (uint64_t level = 1; level + 1 < target_level; ++level) {
				const uint64_t size = level_index[level + 1] - level_index[level];
				const T scale = reciprocals[target_level - level];
				for (uint64_t i = 0; i < size; ++i) {
					const T value = (horner_step[level_index[level] + i] + sig[level_index[level] + i]) * scale;
					vec_mult_assign(horner_step + level_index[level + 1] + i * dimension, increments, value, dimension);
				}
			}
			const T* incoming = sig_derivs + level_index[target_level];
			for (uint64_t level = target_level - 1; level > 0; --level) {
				const uint64_t size = level_index[level + 1] - level_index[level];
				const T scale = reciprocals[target_level - level];
				std::fill_n(increment_partials, dimension, static_cast<T>(0));
				for (uint64_t i = 0; i < size; ++i) {
					const T value = (horner_step[level_index[level] + i] + sig[level_index[level] + i]) * scale;
					const T* row = incoming + i * dimension;
					T reduced = static_cast<T>(0);
					if constexpr (dim != 0) {
						for (uint64_t j = 0; j < dimension; ++j) {
							increment_partials[j] += row[j] * value;
							reduced += row[j] * increments[j];
						}
					}
					else {
						reduced = dot_product_mult_add(increments, row, increment_partials, value, dimension);
					}
					reduced *= scale;
					horner_derivs[i] = reduced;
					sig_derivs[level_index[level] + i] += reduced;
				}
				// Add small high-level contributions only after summing the level.
				vec_mult_add(increment_derivs, increment_partials, static_cast<T>(1), dimension);
				incoming = horner_derivs;
			}
			for (uint64_t i = 0; i < dimension; ++i)
				increment_derivs[i] += horner_derivs[i] * reciprocals[target_level];
		}

		T* neg = pos - data_dimension;
		const T* s = increment_derivs + (lead_lag && parity ? data_dimension : 0);
		for (uint64_t d = 0; d < data_dimension; ++d) {
			pos[d] += s[d];
			neg[d] -= s[d];
		}
		--next_pt;
		if (next_pt != first_pt) {
			--prev_pt;
			if (!lead_lag || parity)
				pos -= data_dimension;
			parity = !parity;
		}
	}
}

}  // namespace HWY_NAMESPACE
}  // namespace cpsig
HWY_AFTER_NAMESPACE();
#endif
