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


template<typename T, class Tag = FullSimd<T>>
struct alignas(hn::MaxLanes(Tag()) * sizeof(T)) LaneVec {
	static constexpr uint64_t lanes = hn::MaxLanes(Tag());
	T v[lanes];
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

template<template<std::floating_point, uint64_t> class Op, std::floating_point T, class... Args>
FORCE_INLINE void dispatch_dim_(uint64_t dim, Args&&... args) {
	switch (dim) {
	case 2:  return Op<T, 2>::run(std::forward<Args>(args)...);
	case 3:  return Op<T, 3>::run(std::forward<Args>(args)...);
	case 4:  return Op<T, 4>::run(std::forward<Args>(args)...);
	case 5:  return Op<T, 5>::run(std::forward<Args>(args)...);
	case 6:  return Op<T, 6>::run(std::forward<Args>(args)...);
	case 7:  return Op<T, 7>::run(std::forward<Args>(args)...);
	case 8:  return Op<T, 8>::run(std::forward<Args>(args)...);
	case 9:  return Op<T, 9>::run(std::forward<Args>(args)...);
	case 10: return Op<T, 10>::run(std::forward<Args>(args)...);
	default: return Op<T, 0>::run(std::forward<Args>(args)...);
	}
}

template<std::floating_point T, uint64_t D, uint64_t MaxRegD, class Tag = FullSimd<T>>
struct LaneZCache_ {
	static constexpr bool in_reg = !HWY_HAVE_SCALABLE && (D != 0) && (D <= MaxRegD);
	const LaneVec<T, Tag>* src;
#if !HWY_HAVE_SCALABLE
	[[maybe_unused]] hn::Vec<Tag> reg[in_reg ? D : 1];
#endif
	FORCE_INLINE explicit LaneZCache_(const LaneVec<T, Tag>* z) : src(z) {
#if !HWY_HAVE_SCALABLE
		if constexpr (in_reg) {
			const Tag desc;
			for (uint64_t c = 0; c < D; ++c) reg[c] = hn::Load(desc, z[c].v);
		}
#endif
	}
	FORCE_INLINE auto load(uint64_t i) const {
#if !HWY_HAVE_SCALABLE
		if constexpr (in_reg) return reg[i];
		else
#endif
		return hn::Load(Tag{}, src[i].v);
	}
};

template<std::floating_point T, uint64_t D, uint64_t MaxRegD, class Tag = FullSimd<T>>
struct LaneAzAcc_ {
	static constexpr bool in_reg = !HWY_HAVE_SCALABLE && (D != 0) && (D <= MaxRegD);
	SmallBuf_<LaneVec<T, Tag>, in_reg ? sizeof(LaneVec<T, Tag>) : 1024> mem;
#if !HWY_HAVE_SCALABLE
	[[maybe_unused]] hn::Vec<Tag> reg[in_reg ? D : 1];
#endif
	FORCE_INLINE explicit LaneAzAcc_(uint64_t d) : mem(in_reg ? 0 : d) {
		const Tag desc;
		const auto zero = hn::Zero(desc);
#if !HWY_HAVE_SCALABLE
		if constexpr (in_reg) {
			for (uint64_t c = 0; c < D; ++c) reg[c] = zero;
		}
		else
#endif
		{
			for (uint64_t c = 0; c < d; ++c) hn::Store(zero, desc, mem.data()[c].v);
		}
	}
	FORCE_INLINE void add_mul(uint64_t i, hn::Vec<Tag> a, hn::Vec<Tag> b) {
#if !HWY_HAVE_SCALABLE
		if constexpr (in_reg) reg[i] = hn::MulAdd(a, b, reg[i]);
		else
#endif
		{
			const Tag desc;
			hn::Store(hn::MulAdd(a, b, hn::Load(desc, mem.data()[i].v)), desc, mem.data()[i].v);
		}
	}
	FORCE_INLINE auto get(uint64_t i) const {
#if !HWY_HAVE_SCALABLE
		if constexpr (in_reg) return reg[i];
		else
#endif
		return hn::Load(Tag{}, mem.data()[i].v);
	}
};

template<std::floating_point T, uint64_t D>
struct ScalarDfsOps_ {
	using Slot = T;
	using Val = T;
	static FORCE_INLINE Val zero() { return static_cast<T>(0); }
	static FORCE_INLINE Val set(T s) { return s; }
	static FORCE_INLINE Val load(const Slot* p) { return *p; }
	static FORCE_INLINE void store(Slot* p, Val v) { *p = v; }
	static FORCE_INLINE Val add(Val a, Val b) { return a + b; }
	static FORCE_INLINE Val sub(Val a, Val b) { return a - b; }
	static FORCE_INLINE Val mul(Val a, Val b) { return a * b; }
	static FORCE_INLINE Val mul_add(Val a, Val b, Val c) { return a * b + c; }
	static FORCE_INLINE Val neg_mul_add(Val a, Val b, Val c) { return c - a * b; }
	static FORCE_INLINE void leaf_fwd(Slot* row, const Slot* z, Val u, uint64_t d) {
		if constexpr (D != 0) vec_mult_add_fixed<T, D>(row, z, u);
		else vec_mult_add(row, z, u, d);
	}
	static FORCE_INLINE Val leaf_bwd(const Slot* row, const Slot* z, Slot* az1, Val u, uint64_t d) {
		if constexpr (D != 0) return vec_dot_mult_add_fixed<T, D>(row, z, az1, u);
		else return dot_product_mult_add(z, row, az1, u, d);
	}
};

template<std::floating_point T, uint64_t D, class Tag = FullSimd<T>>
struct LaneDfsOps_ {
	using Slot = LaneVec<T, Tag>;
	using Val = hn::Vec<Tag>;
	static FORCE_INLINE Val zero() { return hn::Zero(Tag{}); }
	static FORCE_INLINE Val set(T s) { return hn::Set(Tag{}, s); }
	static FORCE_INLINE Val load(const Slot* p) { return hn::Load(Tag{}, p->v); }
	static FORCE_INLINE void store(Slot* p, Val v) { hn::Store(v, Tag{}, p->v); }
	static FORCE_INLINE Val add(Val a, Val b) { return hn::Add(a, b); }
	static FORCE_INLINE Val sub(Val a, Val b) { return hn::Sub(a, b); }
	static FORCE_INLINE Val mul(Val a, Val b) { return hn::Mul(a, b); }
	static FORCE_INLINE Val mul_add(Val a, Val b, Val c) { return hn::MulAdd(a, b, c); }
	static FORCE_INLINE Val neg_mul_add(Val a, Val b, Val c) { return hn::NegMulAdd(a, b, c); }
	static FORCE_INLINE void leaf_fwd(Slot* row, const Slot* z, Val u, uint64_t d) {
		for (uint64_t j = 0; j < d; ++j)
			store(row + j, mul_add(u, load(z + j), load(row + j)));
	}
	static FORCE_INLINE Val leaf_bwd(const Slot* row, const Slot* z, Slot* az1, Val u, uint64_t d) {
		auto aum = zero();
		for (uint64_t j = 0; j < d; ++j) {
			const auto gm = load(row + j);
			aum = mul_add(gm, load(z + j), aum);
			store(az1 + j, mul_add(gm, u, load(az1 + j)));
		}
		return aum;
	}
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
// Single-pass fused DFS Horner forward kernels (scalar and lane-batched)
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T, uint64_t D>
FORCE_INLINE void step_fwd_m2_single_(T* sig, const T* RESTRICT z, uint64_t dim) {
	const uint64_t d = D ? D : dim;
	const T half = static_cast<T>(0.5);
	T* RESTRICT S1 = sig;
	T* RESTRICT S2 = sig + d;
	for (uint64_t i1 = 0; i1 < d; ++i1) {
		const T z1 = z[i1], s1 = S1[i1];
		const T u1 = s1 + z1 * half;
		if constexpr (D != 0) vec_mult_add_fixed<T, D>(S2 + i1 * D, z, u1);
		else vec_mult_add(S2 + i1 * d, z, u1, d);
		S1[i1] = s1 + z1;
	}
}

template<class Ops, std::floating_point T, uint64_t D>
void dfs_fwd_(
	typename Ops::Slot* sig_base,
	const typename Ops::Slot* RESTRICT z,
	uint64_t dim,
	uint64_t degree,
	const uint64_t* level_off,
	const T* recip,
	uint64_t k,
	uint64_t parent_idx,
	const typename Ops::Slot* u_prev
) {
	using Slot = typename Ops::Slot;
	const uint64_t d = D ? D : dim;
	Slot* Sk = sig_base + level_off[k];
	if (k == degree - 1) {
		Slot* Sm = sig_base + level_off[degree];
		const auto u_pm = Ops::load(u_prev + 1);
		const auto u_pk = Ops::load(u_prev);
		for (uint64_t i = 0; i < d; ++i) {
			const uint64_t idx = parent_idx * d + i;
			const auto zi = Ops::load(z + i);
			const auto sk = Ops::load(Sk + idx);
			Ops::leaf_fwd(Sm + idx * d, z, Ops::mul_add(u_pm, zi, sk), d);
			Ops::store(Sk + idx, Ops::mul_add(u_pk, zi, sk));
		}
		return;
	}
	Slot u_cur[16];
	const uint64_t rem = degree - k;
	for (uint64_t i = 0; i < d; ++i) {
		const uint64_t idx = parent_idx * d + i;
		const auto zi = Ops::load(z + i);
		const auto sk = Ops::load(Sk + idx);
		Ops::store(u_cur, Ops::mul_add(Ops::load(u_prev + 1), zi, sk));
		for (uint64_t r = 1; r < rem; ++r)
			Ops::store(u_cur + r, Ops::mul(Ops::mul_add(Ops::load(u_prev + 1 + r), zi, sk), Ops::set(recip[r + 1])));
		dfs_fwd_<Ops, T, D>(sig_base, z, dim, degree, level_off, recip, k + 1, idx, u_cur);
		Ops::store(Sk + idx, Ops::mul_add(Ops::load(u_prev), zi, sk));
	}
}

template<std::floating_point T, uint64_t D>
void signature_horner_step_iterative_(
	T* sig,
	const T* RESTRICT increments,
	uint64_t dimension,
	uint64_t degree,
	const uint64_t* level_index,
	T* horner_step,
	const T* recip
) {
	const uint64_t d = D ? D : dimension;
	T z_loc[D ? D : 1];
	if constexpr (D != 0) {
		for (uint64_t j = 0; j < D; ++j) z_loc[j] = increments[j];
	}
	const T* const z_ptr = D ? z_loc : increments;
	for (int64_t target_level = static_cast<int64_t>(degree); target_level > 1; --target_level) {
		const T inv_target = recip[target_level];
		if constexpr (D != 0) vec_mult_assign_fixed<T, D>(horner_step, z_ptr, inv_target);
		else vec_mult_assign(horner_step, z_ptr, inv_target, d);

		for (int64_t left_level = 1, right_level = target_level - 1;
			left_level < target_level - 1;
			++left_level, --right_level) {
			const uint64_t left_level_size = level_index[left_level + 1] - level_index[left_level];
			const T one_over_level = recip[right_level];
			const T* sig_lvl = sig + level_index[left_level];
			for (uint64_t idx = left_level_size; idx-- > 0;) {
				const T left_over_level = (horner_step[idx] + sig_lvl[idx]) * one_over_level;
				if constexpr (D != 0) vec_mult_assign_fixed<T, D>(horner_step + idx * D, z_ptr, left_over_level);
				else vec_mult_assign(horner_step + idx * d, z_ptr, left_over_level, d);
			}
		}

		const uint64_t left_level_size = level_index[target_level] - level_index[target_level - 1];
		const T* sig_lvl = sig + level_index[target_level - 1];
		T* result_ptr = sig + level_index[target_level];
		for (uint64_t i = 0; i < left_level_size; ++i) {
			const T scalar = horner_step[i] + sig_lvl[i];
			if constexpr (D != 0) vec_mult_add_fixed<T, D>(result_ptr + i * D, z_ptr, scalar);
			else vec_mult_add(result_ptr + i * d, z_ptr, scalar, d);
		}
	}
	if constexpr (D != 0) vec_mult_add_fixed<T, D>(sig + level_index[1], z_ptr, static_cast<T>(1));
	else vec_mult_add(sig + level_index[1], z_ptr, static_cast<T>(1), d);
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
	if (degree <= 4) {
		T recip[5], u_root[5];
		for (uint64_t level = 1; level <= degree; ++level) {
			recip[level] = static_cast<T>(1) / static_cast<T>(level);
			u_root[level - 1] = recip[level];
		}
		dfs_fwd_<ScalarDfsOps_<T, 0>, T, 0>(sig, increments, dimension, degree, level_index, recip, 1, 0, u_root);
		return;
	}
	SmallBuf_<T, 128> recip_buf(degree + 1);
	T* recip = recip_buf.data();
	for (uint64_t level = 1; level <= degree; ++level)
		recip[level] = static_cast<T>(1) / static_cast<T>(level);
	signature_horner_step_iterative_<T, 0>(sig, increments, dimension, degree, level_index, horner_step, recip);
}

//////////////////////////////////////////////////////////////////////////////////////////////
// Vector-blocked single-path transposed forward kernels (m = 3, 4) and fixed-width row helpers
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T>
struct B1FwdI3Op_ {
	T* RESTRICT s3;
	T* RESTRICT u3;
	const T* RESTRICT z;
	T u23, u24;
	template<class Tag>
	FORCE_INLINE void vec(Tag tag, size_t off) const {
		const auto s3v = hn::LoadU(tag, s3 + off);
		const auto zv = hn::LoadU(tag, z + off);
		hn::StoreU(hn::MulAdd(zv, hn::Set(tag, u24), s3v), tag, u3 + off);
		hn::StoreU(hn::MulAdd(zv, hn::Set(tag, u23), s3v), tag, s3 + off);
	}
	FORCE_INLINE void scalar(size_t off) const {
		const T s3v = s3[off], zv = z[off];
		u3[off] = s3v + u24 * zv;
		s3[off] = s3v + u23 * zv;
	}
};

template<std::floating_point T, uint64_t Count>
FORCE_INLINE void b1_fwd_i3_fixed_(T* RESTRICT s3_row, T* RESTRICT u3_row, const T* RESTRICT z, T u2_3, T u2_4) {
	B1FwdI3Op_<T> op{ s3_row, u3_row, z, u2_3, u2_4 };
	for_each_fixed_chunk<T, Count>(op);
}

template<std::floating_point T>
struct B1BwdS1I3Op_ {
	T* RESTRICT s3;
	const T* RESTRICT g3;
	T* RESTRICT u3;
	const T* RESTRICT z;
	T* RESTRICT az1;
	T u23, u24s, sum;
	template<class Tag>
	FORCE_INLINE void vec(Tag tag, size_t off) {
		const auto zv = hn::LoadU(tag, z + off);
		const auto u23v = hn::Set(tag, u23);
		const auto s3v = hn::NegMulAdd(zv, u23v, hn::LoadU(tag, s3 + off));
		hn::StoreU(s3v, tag, s3 + off);
		hn::StoreU(hn::MulAdd(zv, hn::Set(tag, u24s), s3v), tag, u3 + off);
		const auto g3v = hn::LoadU(tag, g3 + off);
		hn::StoreU(hn::MulAdd(g3v, u23v, hn::LoadU(tag, az1 + off)), tag, az1 + off);
		sum += hn::ReduceSum(tag, hn::Mul(g3v, zv));
	}
	FORCE_INLINE void scalar(size_t off) {
		const T zv = z[off], s3v = s3[off] - u23 * zv, g3v = g3[off];
		s3[off] = s3v;
		u3[off] = s3v + u24s * zv;
		az1[off] += g3v * u23;
		sum += g3v * zv;
	}
};

template<std::floating_point T, uint64_t Count>
FORCE_INLINE T b1_bwd_s1_i3_fixed_(T* RESTRICT s3_row, const T* RESTRICT g3_row, T* RESTRICT u3_row,
	const T* RESTRICT z, T* RESTRICT az1, T u2_3, T u2_4_s) {
	B1BwdS1I3Op_<T> op{ s3_row, g3_row, u3_row, z, az1, u2_3, u2_4_s, static_cast<T>(0) };
	for_each_fixed_chunk<T, Count>(op);
	return op.sum;
}

template<std::floating_point T>
struct B1BwdS3I3Op_ {
	T* RESTRICT g3;
	const T* RESTRICT au3;
	const T* RESTRICT z;
	T* RESTRICT az2;
	T u24, sum;
	template<class Tag>
	FORCE_INLINE void vec(Tag tag, size_t off) {
		const auto a = hn::LoadU(tag, au3 + off);
		hn::StoreU(hn::Add(hn::LoadU(tag, g3 + off), a), tag, g3 + off);
		hn::StoreU(hn::MulAdd(a, hn::Set(tag, u24), hn::LoadU(tag, az2 + off)), tag, az2 + off);
		sum += hn::ReduceSum(tag, hn::Mul(a, hn::LoadU(tag, z + off)));
	}
	FORCE_INLINE void scalar(size_t off) {
		const T a = au3[off];
		g3[off] += a;
		az2[off] += a * u24;
		sum += a * z[off];
	}
};

template<std::floating_point T, uint64_t Count>
FORCE_INLINE T b1_bwd_s3_i3_fixed_(T* RESTRICT g3_row, const T* RESTRICT au3_row,
	const T* RESTRICT z, T* RESTRICT az2, T u2_4) {
	B1BwdS3I3Op_<T> op{ g3_row, au3_row, z, az2, u2_4, static_cast<T>(0) };
	for_each_fixed_chunk<T, Count>(op);
	return op.sum;
}

template<std::floating_point T, uint64_t D, uint64_t K>
FORCE_INLINE void transposed_fwd_accum_(
	T* RESTRICT s_t,
	const T* RESTRICT u_buf,
	const T* RESTRICT z_block,
	uint64_t count,
	uint64_t dim,
	uint64_t vecs,
	uint64_t pad
) {
	constexpr uint64_t L = full_vec_lanes<T>;
	const FullSimd<T> desc;
	const uint64_t d = D ? D : dim;
	if (count == K) {
		for (uint64_t b = 0; b < vecs; ++b) {
			const uint64_t p = b * L;
			hn::Vec<FullSimd<T>> vs[K];
			for (uint64_t s = 0; s < K; ++s) vs[s] = hn::Load(desc, u_buf + s * pad + p);
			T* blk = s_t + b * d * L;
			for (uint64_t i = 0; i < d; ++i) {
				T* dst = blk + i * L;
				auto acc = hn::Load(desc, dst);
				for (uint64_t s = 0; s < K; ++s)
					acc = hn::MulAdd(vs[s], hn::Set(desc, z_block[s * d + i]), acc);
				hn::Store(acc, desc, dst);
			}
		}
	}
	else {
		for (uint64_t b = 0; b < vecs; ++b) {
			const uint64_t p = b * L;
			T* blk = s_t + b * d * L;
			for (uint64_t s = 0; s < count; ++s) {
				const auto vs = hn::Load(desc, u_buf + s * pad + p);
				const T* zs = z_block + s * d;
				for (uint64_t i = 0; i < d; ++i) {
					T* dst = blk + i * L;
					hn::Store(hn::MulAdd(vs, hn::Set(desc, zs[i]), hn::Load(desc, dst)), desc, dst);
				}
			}
		}
	}
}

template<std::floating_point T, uint64_t D>
FORCE_INLINE void transposed_fwd_unpack_(T* RESTRICT S_top, const T* RESTRICT s_t, uint64_t d_prev, uint64_t dim) {
	constexpr uint64_t L = full_vec_lanes<T>;
	const uint64_t d = D ? D : dim;
	for (uint64_t p = 0; p < d_prev; ++p) {
		const T* blk = s_t + (p / L) * d * L;
		const uint64_t lane = p % L;
		T* dst = S_top + p * d;
		for (uint64_t i = 0; i < d; ++i)
			dst[i] = blk[i * L + lane];
	}
}

template<std::floating_point T, uint64_t D>
void signature_horner_single_m3_transposed_(const T* path_ptr, T* out, uint64_t dimension, uint64_t length, bool scalar_term) {
	constexpr uint64_t L = full_vec_lanes<T>, K = 4;
	const FullSimd<T> desc;
	const uint64_t d = D ? D : dimension, d2 = d * d;
	const uint64_t pad2 = (d2 + L - 1) & ~(L - 1), vecs2 = pad2 / L;
	if (scalar_term) out[0] = static_cast<T>(1);
	T* S1 = out + (scalar_term ? 1 : 0);
	T* S2 = S1 + d;
	T* S3 = S2 + d2;
	std::memset(S1, 0, (d + d2) * sizeof(T));

	const uint64_t s3_t_vecs = d * vecs2;
	SmallBuf_<LaneVec<T>, 16384> work_buf(s3_t_vecs + K * vecs2);
	T* s3_t = reinterpret_cast<T*>(work_buf.data());
	T* u2 = reinterpret_cast<T*>(work_buf.data() + s3_t_vecs);
	std::memset(s3_t, 0, s3_t_vecs * sizeof(LaneVec<T>));

	const T half = static_cast<T>(0.5), inv3 = static_cast<T>(1.0 / 3.0);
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
				const T u1_2 = s1 + z1 * half, u1_3 = (s1 + z1 * inv3) * half;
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
			const T* u0 = u2, *u1 = u2 + pad2, *u2p = u2 + 2 * pad2, *u3p = u2 + 3 * pad2;
			for (uint64_t i3 = 0; i3 < d; ++i3) {
				const auto z0 = hn::Set(desc, z_block[0 * d + i3]);
				const auto z1 = hn::Set(desc, z_block[1 * d + i3]);
				const auto z2 = hn::Set(desc, z_block[2 * d + i3]);
				const auto z3 = hn::Set(desc, z_block[3 * d + i3]);
				T* row = s3_t + i3 * pad2;
				for (uint64_t p2 = 0; p2 < pad2; p2 += L) {
					auto acc = hn::Load(desc, row + p2);
					acc = hn::MulAdd(hn::Load(desc, u0 + p2), z0, acc);
					acc = hn::MulAdd(hn::Load(desc, u1 + p2), z1, acc);
					acc = hn::MulAdd(hn::Load(desc, u2p + p2), z2, acc);
					acc = hn::MulAdd(hn::Load(desc, u3p + p2), z3, acc);
					hn::Store(acc, desc, row + p2);
				}
			}
		}
		else {
			for (uint64_t s = 0; s < count; ++s) {
				const T* us = u2 + s * pad2;
				const T* zs = z_block + s * d;
				for (uint64_t i3 = 0; i3 < d; ++i3) {
					const auto zv = hn::Set(desc, zs[i3]);
					T* row = s3_t + i3 * pad2;
					for (uint64_t p2 = 0; p2 < pad2; p2 += L)
						hn::Store(hn::MulAdd(hn::Load(desc, us + p2), zv, hn::Load(desc, row + p2)), desc, row + p2);
				}
			}
		}
	}
	for (uint64_t p2 = 0; p2 < d2; ++p2) {
		T* dst = S3 + p2 * d;
		for (uint64_t i3 = 0; i3 < d; ++i3) dst[i3] = s3_t[i3 * pad2 + p2];
	}
}

template<std::floating_point T, uint64_t D>
void signature_horner_single_m4_transposed_(const T* path_ptr, T* out, uint64_t dimension, uint64_t length, bool scalar_term) {
	constexpr uint64_t L = full_vec_lanes<T>, K = 4;
	const uint64_t d = D ? D : dimension, d2 = d * d, d3 = d2 * d;
	const uint64_t pad3 = (d3 + L - 1) & ~(L - 1), vecs3 = pad3 / L;
	if (scalar_term) out[0] = static_cast<T>(1);
	T* S1 = out + (scalar_term ? 1 : 0);
	T* S2 = S1 + d;
	T* S3 = S2 + d2;
	T* S4 = S3 + d3;
	std::memset(S1, 0, (d + d2 + d3) * sizeof(T));

	const uint64_t s4_t_vecs = d * vecs3;
	SmallBuf_<LaneVec<T>, 24576> work_buf(s4_t_vecs + K * vecs3);
	T* s4_t = reinterpret_cast<T*>(work_buf.data());
	T* u3 = reinterpret_cast<T*>(work_buf.data() + s4_t_vecs);
	std::memset(s4_t, 0, s4_t_vecs * sizeof(LaneVec<T>));

	const T half = static_cast<T>(0.5), inv3 = static_cast<T>(1.0 / 3.0), inv4 = static_cast<T>(0.25);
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
				const T u1_2 = s1 + z1 * half, u1_3 = (s1 + z1 * inv3) * half, u1_4 = (s1 + z1 * inv4) * inv3;
				const uint64_t base2 = i1 * d;
				for (uint64_t i2 = 0; i2 < d; ++i2) {
					const uint64_t p2 = base2 + i2;
					const T z2 = zs[i2], s2 = S2[p2];
					const T u2_3 = s2 + u1_3 * z2, u2_4 = (s2 + u1_4 * z2) * half;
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
		transposed_fwd_accum_<T, D, K>(s4_t, u3, z_block, count, d, vecs3, pad3);
	}
	transposed_fwd_unpack_<T, D>(S4, s4_t, d3, d);
}

template<std::floating_point T, uint64_t D>
void signature_horner_single_path_(const Path<T>& path, T* out, uint64_t degree, bool scalar_term) {
	const uint64_t d = D ? D : path.dimension();
	const bool is_raw = !path.time_aug() && !path.lead_lag();
	if constexpr (full_vec_lanes<T> > 1) {
		if (is_raw && path.length() >= 8 && d >= 2 && d <= 16) {
			if (degree == 3) { signature_horner_single_m3_transposed_<T, D>(path.data(), out, d, path.length(), scalar_term); return; }
			if (degree == 4) { signature_horner_single_m4_transposed_<T, D>(path.data(), out, d, path.length(), scalar_term); return; }
		}
	}

	SmallBuf_<uint64_t, 18 * sizeof(uint64_t)> li_buf(degree + 2);
	uint64_t* level_index = li_buf.data();
	populate_level_index(level_index, d, degree + 2);
	SmallBuf_<T, 2048> z_buf(d);
	T* z = z_buf.data();
	T* const S = out + (scalar_term ? 1 : 0);

	if (is_raw) {
		if (scalar_term) out[0] = static_cast<T>(1);
		const T* prev = path.data();
		const T* cur = prev + d;
		for (uint64_t i = 0; i < d; ++i) { const T inc = cur[i] - prev[i]; z[i] = inc; S[i] = inc; }
		for (uint64_t level = 2; level <= degree; ++level) {
			const T inv = static_cast<T>(1) / static_cast<T>(level);
			T* result_ptr = S + (level_index[level] - 1);
			const T* const left_end = result_ptr;
			for (const T* left_ptr = S + (level_index[level - 1] - 1); left_ptr != left_end; ++left_ptr, result_ptr += d) {
				if constexpr (D != 0) vec_mult_assign_fixed<T, D>(result_ptr, z, (*left_ptr) * inv);
				else vec_mult_assign(result_ptr, z, (*left_ptr) * inv, d);
			}
		}
	}
	else {
		Point<T> p0 = path.begin(), p1 = p0;
		++p1;
		linear_signature_(p0, p1, out, d, degree, level_index, scalar_term);
	}
	if (path.length() == 2) return;

	SmallBuf_<uint64_t, 18 * sizeof(uint64_t)> lo_buf(degree + 2);
	uint64_t* level_off = lo_buf.data();
	level_off[0] = 0;
	for (uint64_t level = 1; level <= degree + 1; ++level) level_off[level] = level_index[level] - 1;

	SmallBuf_<T, 128> recip_buf(degree + 1);
	T* recip = recip_buf.data();
	T u_root[5];
	for (uint64_t level = 1; level <= degree; ++level) {
		recip[level] = static_cast<T>(1) / static_cast<T>(level);
		if (level <= 4) u_root[level - 1] = recip[level];
	}

	SmallBuf_<T, 16384> horner_work(degree >= 5 ? (level_index[degree] - level_index[degree - 1]) : 0);

	auto apply_step = [&]() HWY_ATTR {
		if (degree == 2) step_fwd_m2_single_<T, D>(S, z, d);
		else if (degree <= 4) dfs_fwd_<ScalarDfsOps_<T, D>, T, D>(S, z, d, degree, level_off, recip, 1, 0, u_root);
		else signature_horner_step_iterative_<T, D>(S, z, d, degree, level_off, horner_work.data(), recip);
	};

	if (is_raw) {
		const T* cur = path.data() + d;
		for (uint64_t t = 2; t < path.length(); ++t) {
			const T* prev = cur;
			cur += d;
			for (uint64_t i = 0; i < d; ++i) z[i] = cur[i] - prev[i];
			apply_step();
		}
	}
	else {
		Point<T> prev_pt = path.begin(), next_pt = prev_pt, last_pt = path.end();
		++prev_pt; ++next_pt; ++next_pt;
		for (; next_pt != last_pt; ++prev_pt, ++next_pt) {
			for (uint64_t i = 0; i < d; ++i) z[i] = next_pt[i] - prev_pt[i];
			apply_step();
		}
	}
}

template<std::floating_point T, uint64_t D>
struct CallSignatureHornerOp_ {
	static FORCE_INLINE void run(const Path<T>& path, T* out, uint64_t degree, bool scalar_term) {
		signature_horner_single_path_<T, D>(path, out, degree, scalar_term);
	}
};

template<std::floating_point T>
void call_signature_horner_(const Path<T>& path, T* out, uint64_t degree, bool scalar_term = true) {
	dispatch_dim_<CallSignatureHornerOp_, T>(path.dimension(), path, out, degree, scalar_term);
}

//////////////////////////////////////////////////////////////////////////////////////////////
// Lane-batched single-pass fused DFS forward kernels (full native SIMD width)
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T, uint64_t D, class Tag = FullSimd<T>>
FORCE_INLINE void step_fwd_m2_lanes_(LaneVec<T, Tag>* sig, const LaneVec<T, Tag>* RESTRICT z, uint64_t dim) {
	const Tag desc;
	const uint64_t d = D ? D : dim;
	const auto half = hn::Set(desc, static_cast<T>(0.5));
	LaneVec<T, Tag>* RESTRICT S1 = sig + 1;
	LaneVec<T, Tag>* RESTRICT S2 = sig + 1 + d;
	constexpr uint64_t max_reg_d = (full_vec_lanes<double> >= 8) ? 10 : 8;
	const LaneZCache_<T, D, max_reg_d, Tag> zc(z);
	for (uint64_t i1 = 0; i1 < d; ++i1) {
		const auto z1 = zc.load(i1), s1 = hn::Load(desc, S1[i1].v);
		const auto u1 = hn::MulAdd(z1, half, s1);
		hn::Store(hn::Add(s1, z1), desc, S1[i1].v);
		LaneVec<T, Tag>* row = S2 + i1 * d;
		for (uint64_t i2 = 0; i2 < d; ++i2)
			hn::Store(hn::MulAdd(u1, zc.load(i2), hn::Load(desc, row[i2].v)), desc, row[i2].v);
	}
}

template<std::floating_point T, uint64_t D, class Tag = FullSimd<T>>
FORCE_INLINE void step_fwd_m3_lanes_(LaneVec<T, Tag>* sig, const LaneVec<T, Tag>* RESTRICT z, uint64_t dim) {
	const Tag desc;
	const uint64_t d = D ? D : dim;
	const auto half = hn::Set(desc, static_cast<T>(0.5));
	const auto inv3 = hn::Set(desc, static_cast<T>(1.0 / 3.0));
	LaneVec<T, Tag>* RESTRICT S1 = sig + 1;
	LaneVec<T, Tag>* RESTRICT S2 = sig + 1 + d;
	LaneVec<T, Tag>* RESTRICT S3 = sig + 1 + d + d * d;
	constexpr uint64_t max_reg_d = (full_vec_lanes<double> >= 8) ? 10 : 8;
	const LaneZCache_<T, D, max_reg_d, Tag> zc(z);
	for (uint64_t i1 = 0; i1 < d; ++i1) {
		const auto z1 = zc.load(i1), s1 = hn::Load(desc, S1[i1].v);
		const auto u1_2 = hn::MulAdd(z1, half, s1);
		const auto u1_3 = hn::Mul(hn::MulAdd(z1, inv3, s1), half);
		const uint64_t base2 = i1 * d;
		for (uint64_t i2 = 0; i2 < d; ++i2) {
			const uint64_t p2 = base2 + i2;
			const auto z2 = zc.load(i2), s2 = hn::Load(desc, S2[p2].v);
			const auto u2_3 = hn::MulAdd(u1_3, z2, s2);
			LaneVec<T, Tag>* row3 = S3 + p2 * d;
			for (uint64_t i3 = 0; i3 < d; ++i3)
				hn::Store(hn::MulAdd(u2_3, zc.load(i3), hn::Load(desc, row3[i3].v)), desc, row3[i3].v);
			hn::Store(hn::MulAdd(u1_2, z2, s2), desc, S2[p2].v);
		}
		hn::Store(hn::Add(s1, z1), desc, S1[i1].v);
	}
}

#if !HWY_HAVE_SCALABLE
template<std::floating_point T, uint64_t D, uint64_t K, class Tag, uint64_t S = 0>
FORCE_INLINE void accum_s4_step_(
	hn::Vec<Tag>* acc, const LaneVec<T, Tag>* const* u_ptrs,
	const LaneVec<T, Tag>* RESTRICT z_block, uint64_t p3
) {
	if constexpr (S < K) {
		const Tag desc;
		const auto v = hn::Load(desc, u_ptrs[S][p3].v);
		for (uint64_t i4 = 0; i4 < D; ++i4)
			acc[i4] = hn::MulAdd(v, hn::Load(desc, z_block[S * D + i4].v), acc[i4]);
		accum_s4_step_<T, D, K, Tag, S + 1>(acc, u_ptrs, z_block, p3);
	}
}

template<std::floating_point T, uint64_t D, uint64_t K, class Tag = FullSimd<T>>
FORCE_INLINE void accum_s4_fixed_(LaneVec<T, Tag>* RESTRICT S4, const LaneVec<T, Tag>* RESTRICT u3_buf,
	const LaneVec<T, Tag>* RESTRICT z_block, uint64_t d3) {
	const Tag desc;
	const LaneVec<T, Tag>* u_ptrs[K];
	for (uint64_t s = 0; s < K; ++s) u_ptrs[s] = u3_buf + s * d3;
	for (uint64_t p3 = 0; p3 < d3; ++p3) {
		LaneVec<T, Tag>* row4 = S4 + p3 * D;
		hn::Vec<Tag> acc[D];
		for (uint64_t i4 = 0; i4 < D; ++i4) acc[i4] = hn::Load(desc, row4[i4].v);
		accum_s4_step_<T, D, K, Tag>(acc, u_ptrs, z_block, p3);
		for (uint64_t i4 = 0; i4 < D; ++i4) hn::Store(acc[i4], desc, row4[i4].v);
	}
}
#endif

template<std::floating_point T, uint64_t D, class Tag = FullSimd<T>>
void step_fwd_m4_lanes_block_(
	LaneVec<T, Tag>* sig,
	const LaneVec<T, Tag>* RESTRICT z_block,
	uint64_t count,
	uint64_t dim,
	LaneVec<T, Tag>* RESTRICT u3_buf
) {
	const Tag desc;
	const uint64_t d = D ? D : dim, d2 = d * d, d3 = d2 * d;
	const auto half = hn::Set(desc, static_cast<T>(0.5));
	const auto inv3 = hn::Set(desc, static_cast<T>(1.0 / 3.0));
	const auto inv4 = hn::Set(desc, static_cast<T>(0.25));
	LaneVec<T, Tag>* RESTRICT S1 = sig + 1;
	LaneVec<T, Tag>* RESTRICT S2 = sig + 1 + d;
	LaneVec<T, Tag>* RESTRICT S3 = sig + 1 + d + d2;
	LaneVec<T, Tag>* RESTRICT S4 = sig + 1 + d + d2 + d3;

	// Phase 1: advance L1-resident S1..S3 for all `count` steps, recording u3_buf[s * d3 + p3] sequentially.
	for (uint64_t s = 0; s < count; ++s) {
		const LaneVec<T, Tag>* z = z_block + s * d;
		LaneVec<T, Tag>* u3_s = u3_buf + s * d3;
		for (uint64_t i1 = 0; i1 < d; ++i1) {
			const auto z1 = hn::Load(desc, z[i1].v), s1 = hn::Load(desc, S1[i1].v);
			const auto u1_2 = hn::MulAdd(z1, half, s1);
			const auto u1_3 = hn::Mul(hn::MulAdd(z1, inv3, s1), half);
			const auto u1_4 = hn::Mul(hn::MulAdd(z1, inv4, s1), inv3);
			const uint64_t base2 = i1 * d;
			for (uint64_t i2 = 0; i2 < d; ++i2) {
				const uint64_t p2 = base2 + i2;
				const auto z2 = hn::Load(desc, z[i2].v), s2 = hn::Load(desc, S2[p2].v);
				const auto u2_3 = hn::MulAdd(u1_3, z2, s2);
				const auto u2_4 = hn::Mul(hn::MulAdd(u1_4, z2, s2), half);
				const uint64_t base3 = p2 * d;
				for (uint64_t i3 = 0; i3 < d; ++i3) {
					const uint64_t p3 = base3 + i3;
					const auto z3 = hn::Load(desc, z[i3].v), s3 = hn::Load(desc, S3[p3].v);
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
		if (count == 4) { accum_s4_fixed_<T, D, 4, Tag>(S4, u3_buf, z_block, d3); return; }
		if (count == 8) { accum_s4_fixed_<T, D, 8, Tag>(S4, u3_buf, z_block, d3); return; }
		for (uint64_t p3 = 0; p3 < d3; ++p3) {
			LaneVec<T, Tag>* row4 = S4 + p3 * D;
			hn::Vec<Tag> acc[D];
			for (uint64_t i4 = 0; i4 < D; ++i4) acc[i4] = hn::Load(desc, row4[i4].v);
			for (uint64_t s = 0; s < count; ++s) {
				const auto u = hn::Load(desc, u3_buf[s * d3 + p3].v);
				const LaneVec<T, Tag>* zs = z_block + s * D;
				for (uint64_t i4 = 0; i4 < D; ++i4)
					acc[i4] = hn::MulAdd(u, hn::Load(desc, zs[i4].v), acc[i4]);
			}
			for (uint64_t i4 = 0; i4 < D; ++i4) hn::Store(acc[i4], desc, row4[i4].v);
		}
		return;
	}
#endif
	for (uint64_t p3 = 0; p3 < d3; ++p3) {
		LaneVec<T, Tag>* row4 = S4 + p3 * d;
		for (uint64_t j0 = 0; j0 < d; j0 += 8) {
			const uint64_t jn = std::min<uint64_t>(8, d - j0);
			LaneVec<T, Tag> acc[8];
			for (uint64_t j = 0; j < jn; ++j) hn::Store(hn::Load(desc, row4[j0 + j].v), desc, acc[j].v);
			for (uint64_t s = 0; s < count; ++s) {
				const auto u = hn::Load(desc, u3_buf[s * d3 + p3].v);
				const LaneVec<T, Tag>* zs = z_block + s * d + j0;
				for (uint64_t j = 0; j < jn; ++j)
					hn::Store(hn::MulAdd(u, hn::Load(desc, zs[j].v), hn::Load(desc, acc[j].v)), desc, acc[j].v);
			}
			for (uint64_t j = 0; j < jn; ++j) hn::Store(hn::Load(desc, acc[j].v), desc, row4[j0 + j].v);
		}
	}
}

template<std::floating_point T, uint64_t D, class Tag = FullSimd<T>>
void signature_horner_lanes_group_(
	const T* path_group, T* out_group, uint64_t valid_lanes,
	uint64_t dimension, uint64_t aug_dim, uint64_t length, uint64_t aug_length,
	uint64_t degree, bool time_aug, bool lead_lag, T end_time, bool scalar_term,
	const uint64_t* level_index, const T* recip
) {
	constexpr uint64_t L = hn::MaxLanes(Tag()), T_BLK_MAX = 16;
	const Tag desc;
	const uint64_t d = D ? D : aug_dim;
	const uint64_t flat_path_length = dimension * length;
	const uint64_t sig_len = level_index[degree + 1];
	const uint64_t stride = scalar_term ? sig_len : sig_len - 1;
	// Block S4 across 4 steps for d=5..7 (fits in L1D) and 8 steps for d<=4 or d>=8.
	const uint64_t T_BLK = (degree == 4) ? ((d >= 5 && d <= 7) ? 4 : 8) : T_BLK_MAX;

	SmallBuf_<LaneVec<T, Tag>, 49152> sig_buf(sig_len);
	LaneVec<T, Tag>* sig = sig_buf.data();
	std::memset(sig, 0, sig_len * sizeof(LaneVec<T, Tag>));
	hn::Store(hn::Set(desc, static_cast<T>(1)), desc, sig[0].v);

	SmallBuf_<LaneVec<T, Tag>, 24576> u3_buf(degree == 4 ? T_BLK * d * d * d : 0);
	SmallBuf_<LaneVec<T, Tag>, 8192> z_block_buf(T_BLK * d);
	LaneVec<T, Tag>* z_block = z_block_buf.data();

	LaneVec<T, Tag> u_root[16];
	if (degree >= 5) {
		for (uint64_t r = 0; r < degree; ++r)
			hn::Store(hn::Set(desc, recip[r + 1]), desc, u_root[r].v);
	}

	auto run_block = [&](uint64_t count) HWY_ATTR {
		if (degree == 4) {
			step_fwd_m4_lanes_block_<T, D, Tag>(sig, z_block, count, d, u3_buf.data());
			return;
		}
		for (uint64_t s = 0; s < count; ++s) {
			const LaneVec<T, Tag>* zv = z_block + s * d;
			if (degree == 2) step_fwd_m2_lanes_<T, D, Tag>(sig, zv, d);
			else if (degree == 3) step_fwd_m3_lanes_<T, D, Tag>(sig, zv, d);
			else dfs_fwd_<LaneDfsOps_<T, D, Tag>, T, D>(sig, zv, d, degree, level_index, recip, 1, 0, u_root);
		}
	};

	const T time_step = time_aug && aug_length > 1 ? end_time / static_cast<T>(aug_length - 1) : static_cast<T>(0);
	const uint64_t n_data_seg = length - 1;
	if (!lead_lag) {
		for (uint64_t t0 = 0; t0 < n_data_seg; t0 += T_BLK) {
			const uint64_t count = std::min<uint64_t>(T_BLK, n_data_seg - t0);
			for (uint64_t lane = 0; lane < L; ++lane) {
				const uint64_t src_lane = lane < valid_lanes ? lane : valid_lanes - 1;
				const T* p = path_group + src_lane * flat_path_length + t0 * dimension;
				for (uint64_t s = 0; s < count; ++s) {
					const T* prev_p = p + s * dimension;
					const T* next_p = prev_p + dimension;
					LaneVec<T, Tag>* dst = z_block + s * d;
					for (uint64_t c = 0; c < dimension; ++c) dst[c].v[lane] = next_p[c] - prev_p[c];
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
		const uint64_t data_blk = T_BLK / 2;
		for (uint64_t t0 = 0; t0 < n_data_seg; t0 += data_blk) {
			const uint64_t data_cnt = std::min<uint64_t>(data_blk, n_data_seg - t0);
			const uint64_t aug_cnt = 2 * data_cnt;
			std::memset(z_block, 0, aug_cnt * d * sizeof(LaneVec<T, Tag>));
			for (uint64_t lane = 0; lane < L; ++lane) {
				const uint64_t src_lane = lane < valid_lanes ? lane : valid_lanes - 1;
				const T* p = path_group + src_lane * flat_path_length + t0 * dimension;
				for (uint64_t k = 0; k < data_cnt; ++k) {
					const T* prev_p = p + k * dimension;
					const T* next_p = prev_p + dimension;
					LaneVec<T, Tag>* even_z = z_block + (2 * k) * d;
					LaneVec<T, Tag>* odd_z = z_block + (2 * k + 1) * d;
					for (uint64_t c = 0; c < dimension; ++c) {
						const T dv = next_p[c] - prev_p[c];
						even_z[dimension + c].v[lane] = dv;
						odd_z[c].v[lane] = dv;
					}
				}
			}
			if (time_aug) {
				for (uint64_t s = 0; s < aug_cnt; ++s) {
					const uint64_t aug_idx = 2 * t0 + s;
					const T dt = static_cast<T>(aug_idx + 1) * time_step - static_cast<T>(aug_idx) * time_step;
					hn::Store(hn::Set(desc, dt), desc, z_block[s * d + 2 * dimension].v);
				}
			}
			run_block(aug_cnt);
		}
	}

	const uint64_t start_word = scalar_term ? 0 : 1;
	for (uint64_t lane = 0; lane < valid_lanes; ++lane) {
		T* const result = out_group + lane * stride;
		for (uint64_t word = 0; word < stride; ++word)
			result[word] = sig[word + start_word].v[lane];
	}
}

template<class Tag>
struct SignatureHornerLanesDispatch_ {
	template<std::floating_point T, uint64_t D>
	struct Op {
		static void run(
			const T* path, T* out, uint64_t batch_size, uint64_t dimension, uint64_t aug_dim,
			uint64_t length, uint64_t aug_length, uint64_t degree, bool time_aug, bool lead_lag,
			T end_time, bool scalar_term, int n_jobs
		) {
			constexpr uint64_t L = hn::MaxLanes(Tag());
			const uint64_t d = D ? D : aug_dim, flat_path_length = dimension * length;
			uint64_t level_index[18];
			populate_level_index(level_index, d, degree + 2);
			const uint64_t sig_len = level_index[degree + 1];
			const uint64_t stride = scalar_term ? sig_len : sig_len - 1;
			T recip[17];
			for (uint64_t level = 1; level <= degree; ++level) recip[level] = static_cast<T>(1) / static_cast<T>(level);

			const uint64_t group_count = (batch_size + L - 1) / L;
			auto group_func = [&](const T* path_group, T* out_group) HWY_ATTR {
				const uint64_t group_start = static_cast<uint64_t>(path_group - path) / flat_path_length;
				const uint64_t valid_lanes = std::min<uint64_t>(L, batch_size - group_start);
				signature_horner_lanes_group_<T, D, Tag>(path_group, out_group, valid_lanes, dimension, aug_dim,
					length, aug_length, degree, time_aug, lead_lag, end_time, scalar_term, level_index, recip);
			};
			multi_threaded_batch(group_func, group_count, n_jobs,
				make_batch(path, flat_path_length * L), make_batch(out, stride * L));
		}
	};
};

template<class Tag, std::floating_point T>
bool try_signature_horner_lanes_(
	const T* path, T* out, uint64_t batch_size, uint64_t dimension, uint64_t aug_dim,
	uint64_t length, uint64_t aug_length, uint64_t degree, bool time_aug, bool lead_lag,
	T end_time, bool scalar_term, int n_jobs, uint64_t full_len, uint64_t flat_path_length, uint64_t stride
) {
	constexpr uint64_t L = hn::MaxLanes(Tag());
	if constexpr (L > 1) {
		const uint64_t min_batch = std::max<uint64_t>(2, L / 2);
		const int max_threads = std::max(1, n_jobs > 0 ? n_jobs : static_cast<int>(get_max_threads()) + 1 + n_jobs);
		const uint64_t group_count = (batch_size + L - 1) / L;
		const bool single_transposed = !time_aug && !lead_lag && (degree == 3 || degree == 4) && aug_length >= 8;
		const bool enough_groups = max_threads == 1
			|| group_count >= static_cast<uint64_t>(max_threads)
			|| (aug_dim <= 3 && group_count >= 4)
			|| (!single_transposed && aug_dim <= 6 && group_count >= 2);
		const bool fits_cache = full_len <= (1ULL << 20) / (L * sizeof(T));
		if (degree >= 2 && degree <= 16 && aug_length >= 4 && aug_dim >= 2
			&& batch_size >= min_batch && fits_cache && enough_groups) {
			const uint64_t rem = batch_size % L;
			if (rem > 0 && rem < min_batch && max_threads == 1) {
				const uint64_t main_batch = batch_size - rem;
				dispatch_dim_<SignatureHornerLanesDispatch_<Tag>::template Op, T>(aug_dim, path, out, main_batch,
					dimension, aug_dim, length, aug_length, degree, time_aug, lead_lag, end_time, scalar_term, 1);
				for (uint64_t b = main_batch; b < batch_size; ++b) {
					Path<T> path_obj(path + b * flat_path_length, dimension, length, time_aug, lead_lag, end_time);
					call_signature_horner_<T>(path_obj, out + b * stride, degree, scalar_term);
				}
				return true;
			}
			dispatch_dim_<SignatureHornerLanesDispatch_<Tag>::template Op, T>(aug_dim, path, out, batch_size,
				dimension, aug_dim, length, aug_length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
			return true;
		}
	}
	return false;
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

	if (!has_correction) {
		if constexpr (full_vec_lanes<T> > vec_batch_lanes<T>) {
			if (batch_size <= vec_batch_lanes<T> && try_signature_horner_lanes_<Simd<T>, T>(
				path, out, batch_size, dimension, aug_dim, length, aug_length, degree,
				time_aug, lead_lag, end_time, scalar_term, n_jobs, full_len, flat_path_length, stride))
				return;
		}
		if (try_signature_horner_lanes_<FullSimd<T>, T>(
			path, out, batch_size, dimension, aug_dim, length, aug_length, degree,
			time_aug, lead_lag, end_time, scalar_term, n_jobs, full_len, flat_path_length, stride))
			return;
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

	SmallBuf_<T, 2048> skew_buf(d * d);
	T* skew = skew_buf.data();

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
		for (uint64_t i = 0; i < d * d; ++i) skew[i] *= static_cast<T>(0.5);
	}

	if (D != 0 || d <= 16) {
		constexpr uint64_t T_BLK = 64, L = full_vec_lanes<T>, cap = D ? D : 16;
		const FullSimd<T> desc;
		alignas(64) T span[cap][T_BLK];
		alignas(64) T res[cap][T_BLK];
		for (uint64_t i = 1; i < n; i += T_BLK) {
			const uint64_t count = std::min<uint64_t>(T_BLK, n - i);
			for (uint64_t t = 0; t < count; ++t) {
				const T* xm = path + (i + t - 1) * d;
				const T* xp = path + (i + t + 1) * d;
				for (uint64_t b = 0; b < d; ++b) span[b][t] = xp[b] - xm[b];
			}
			const uint64_t padded = (count + L - 1) & ~(L - 1);
			for (uint64_t b = 0; b < d; ++b)
				for (uint64_t t = count; t < padded; ++t) span[b][t] = static_cast<T>(0);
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
				for (uint64_t a = 0; a < d; ++a) dst[a] = res[a][t];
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
struct SigBackpropQuadraticOp_ {
	static void run(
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
};

template<std::floating_point T>
void sig_backprop_quadratic_(
	const T* path, T* out, const T* sig_derivs,
	uint64_t batch_size, uint64_t dimension, uint64_t length, bool scalar_term, int n_jobs
) {
	const uint64_t flat_path_length = dimension * length;
	const uint64_t sig_len = ::sig_length(dimension, 2);
	dispatch_dim_<SigBackpropQuadraticOp_, T>(dimension, path, out, sig_derivs, batch_size, dimension, length,
		flat_path_length, scalar_term ? sig_len : sig_len - 1, scalar_term ? 1 : 0, n_jobs);
}

//////////////////////////////////////////////////////////////////////////////////////////////
// Single-pass fused top-down rewind + DFS Horner backpropagation (lane-batched and scalar)
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T, uint64_t D, class Tag = FullSimd<T>>
FORCE_INLINE void step_bwd_m3_lanes_(LaneVec<T, Tag>* sig, LaneVec<T, Tag>* grad, const LaneVec<T, Tag>* RESTRICT z, LaneVec<T, Tag>* RESTRICT zbar, uint64_t dim) {
	const Tag desc;
	const uint64_t d = D ? D : dim;
	const auto zero = hn::Zero(desc), half = hn::Set(desc, static_cast<T>(0.5)), inv3 = hn::Set(desc, static_cast<T>(1.0 / 3.0));
	LaneVec<T, Tag>* RESTRICT S1 = sig + 1;
	LaneVec<T, Tag>* RESTRICT S2 = sig + 1 + d;
	LaneVec<T, Tag>* RESTRICT G1 = grad + 1;
	LaneVec<T, Tag>* RESTRICT G2 = grad + 1 + d;
	const LaneVec<T, Tag>* RESTRICT G3 = grad + 1 + d + d * d;

	constexpr uint64_t max_z_reg_d = (full_vec_lanes<double> >= 8) ? 10 : 5;
	const LaneZCache_<T, D, max_z_reg_d, Tag> zc(z);
	LaneAzAcc_<T, D, 10, Tag> az1(d);
	SmallBuf_<LaneVec<T, Tag>, 3072> scratch(3 * d);
	LaneVec<T, Tag>* RESTRICT g1_orig = scratch.data();
	LaneVec<T, Tag>* RESTRICT az2 = g1_orig + d;
	LaneVec<T, Tag>* RESTRICT az3 = az2 + d;
	for (uint64_t c = 0; c < d; ++c) {
		hn::Store(hn::Load(desc, G1[c].v), desc, g1_orig[c].v);
		hn::Store(zero, desc, az2[c].v);
		hn::Store(zero, desc, az3[c].v);
	}

	for (uint64_t i1 = 0; i1 < d; ++i1) {
		const auto z1 = zc.load(i1), s1 = hn::Sub(hn::Load(desc, S1[i1].v), z1);
		hn::Store(s1, desc, S1[i1].v);
		const auto g1 = hn::Load(desc, g1_orig[i1].v);
		const auto u1_2 = hn::MulAdd(z1, half, s1), u1_3 = hn::MulAdd(z1, inv3, s1), u1_3_s = hn::Mul(u1_3, half);
		auto au1_2 = zero, au1_3 = zero;
		const uint64_t base2 = i1 * d;
		for (uint64_t i2 = 0; i2 < d; ++i2) {
			const uint64_t p2 = base2 + i2;
			const auto z2 = zc.load(i2), s2 = hn::NegMulAdd(u1_2, z2, hn::Load(desc, S2[p2].v));
			hn::Store(s2, desc, S2[p2].v);
			const auto g2 = hn::Load(desc, G2[p2].v);
			az1.add_mul(i2, g2, u1_2);
			au1_2 = hn::MulAdd(g2, z2, au1_2);

			const auto u2_3 = hn::MulAdd(u1_3_s, z2, s2);
			auto au2_3 = zero;
			const LaneVec<T, Tag>* row3 = G3 + p2 * d;
			for (uint64_t i3 = 0; i3 < d; ++i3) {
				const auto g3 = hn::Load(desc, row3[i3].v);
				au2_3 = hn::MulAdd(g3, zc.load(i3), au2_3);
				az1.add_mul(i3, g3, u2_3);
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
		hn::Store(hn::Add(hn::Load(desc, g1_orig[c].v), hn::Add(acc, az1.get(c))), desc, zbar[c].v);
	}
}

template<std::floating_point T, uint64_t D, class Tag = FullSimd<T>>
FORCE_INLINE void step_bwd_m4_lanes_(LaneVec<T, Tag>* sig, LaneVec<T, Tag>* grad, const LaneVec<T, Tag>* RESTRICT z, LaneVec<T, Tag>* RESTRICT zbar, uint64_t dim) {
	const Tag desc;
	const uint64_t d = D ? D : dim;
	const auto zero = hn::Zero(desc), half = hn::Set(desc, static_cast<T>(0.5));
	const auto inv3 = hn::Set(desc, static_cast<T>(1.0 / 3.0)), inv4 = hn::Set(desc, static_cast<T>(0.25));
	LaneVec<T, Tag>* RESTRICT S1 = sig + 1;
	LaneVec<T, Tag>* RESTRICT S2 = sig + 1 + d;
	LaneVec<T, Tag>* RESTRICT S3 = sig + 1 + d + d * d;
	LaneVec<T, Tag>* RESTRICT G1 = grad + 1;
	LaneVec<T, Tag>* RESTRICT G2 = grad + 1 + d;
	LaneVec<T, Tag>* RESTRICT G3 = grad + 1 + d + d * d;
	const LaneVec<T, Tag>* RESTRICT G4 = grad + 1 + d + d * d + d * d * d;

	constexpr uint64_t max_z_reg_d = (full_vec_lanes<double> >= 8) ? 10 : 5;
	const LaneZCache_<T, D, max_z_reg_d, Tag> zc(z);
	LaneAzAcc_<T, D, 10, Tag> az1(d);
	constexpr uint64_t cap = D ? D : 16;
	LaneVec<T, Tag> g1_orig[cap], az2[cap], az3[cap], az4[cap];
	for (uint64_t c = 0; c < d; ++c) {
		hn::Store(hn::Load(desc, G1[c].v), desc, g1_orig[c].v);
		hn::Store(zero, desc, az2[c].v);
		hn::Store(zero, desc, az3[c].v);
		hn::Store(zero, desc, az4[c].v);
	}

	for (uint64_t i1 = 0; i1 < d; ++i1) {
		const auto z1 = zc.load(i1), s1 = hn::Sub(hn::Load(desc, S1[i1].v), z1);
		hn::Store(s1, desc, S1[i1].v);
		const auto g1 = hn::Load(desc, g1_orig[i1].v);
		const auto u1_2 = hn::MulAdd(z1, half, s1), u1_3 = hn::MulAdd(z1, inv3, s1), u1_4 = hn::MulAdd(z1, inv4, s1);
		const auto u1_3_s = hn::Mul(u1_3, half), u1_4_s = hn::Mul(u1_4, inv3);
		auto au1_2 = zero, au1_3 = zero, au1_4 = zero;
		const uint64_t base2 = i1 * d;
		for (uint64_t i2 = 0; i2 < d; ++i2) {
			const uint64_t p2 = base2 + i2;
			const auto z2 = zc.load(i2), s2 = hn::NegMulAdd(u1_2, z2, hn::Load(desc, S2[p2].v));
			hn::Store(s2, desc, S2[p2].v);
			const auto g2 = hn::Load(desc, G2[p2].v);
			az1.add_mul(i2, g2, u1_2);
			au1_2 = hn::MulAdd(g2, z2, au1_2);

			const auto u2_3 = hn::MulAdd(u1_3_s, z2, s2), u2_4 = hn::MulAdd(u1_4_s, z2, s2);
			const auto u2_4_s = hn::Mul(u2_4, half);
			auto au2_3 = zero, au2_4 = zero;
			const uint64_t base3 = p2 * d;
			for (uint64_t i3 = 0; i3 < d; ++i3) {
				const uint64_t p3 = base3 + i3;
				const auto z3 = zc.load(i3), s3 = hn::NegMulAdd(u2_3, z3, hn::Load(desc, S3[p3].v));
				hn::Store(s3, desc, S3[p3].v);
				const auto g3 = hn::Load(desc, G3[p3].v);
				az1.add_mul(i3, g3, u2_3);
				au2_3 = hn::MulAdd(g3, z3, au2_3);

				const auto u3_4 = hn::MulAdd(u2_4_s, z3, s3);
				auto au3_4 = zero;
				const LaneVec<T, Tag>* row4 = G4 + p3 * d;
				for (uint64_t i4 = 0; i4 < d; ++i4) {
					const auto g4 = hn::Load(desc, row4[i4].v);
					au3_4 = hn::MulAdd(g4, zc.load(i4), au3_4);
					az1.add_mul(i4, g4, u3_4);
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
		hn::Store(hn::Add(hn::Load(desc, g1_orig[c].v), hn::Add(acc, az1.get(c))), desc, zbar[c].v);
	}
}

template<class Ops, std::floating_point T, uint64_t D>
void dfs_bwd_(
	typename Ops::Slot* sig,
	typename Ops::Slot* grad,
	const typename Ops::Slot* RESTRICT z,
	typename Ops::Slot* RESTRICT az,
	uint64_t dim,
	uint64_t degree,
	const uint64_t* level_index,
	const T* recip,
	uint64_t k,
	uint64_t parent_idx,
	const typename Ops::Slot* u_prev,
	typename Ops::Slot* au_out
) {
	using Slot = typename Ops::Slot;
	const uint64_t d = D ? D : dim;
	const uint64_t rem = degree - k;
	Slot* Sk = sig + level_index[k];
	Slot* Gk = grad + level_index[k];

	if (k >= 2) {
		for (uint64_t r = 0; r <= rem; ++r) Ops::store(au_out + r, Ops::zero());
	}
	Slot u_prev_scaled[16];
	if (k == 1) {
		for (uint64_t r = 1; r <= rem; ++r) Ops::store(u_prev_scaled + r, Ops::set(recip[r + 1]));
	}
	else {
		for (uint64_t r = 1; r <= rem; ++r)
			Ops::store(u_prev_scaled + r, Ops::mul(Ops::load(u_prev + r), Ops::set(recip[r + 1])));
	}

	if (k == degree - 1) {
		const Slot* Gm = grad + level_index[degree];
		const auto u_p1_s = Ops::load(u_prev_scaled + 1);
		if (k == 1) {
			for (uint64_t i = 0; i < d; ++i) {
				const auto zi = Ops::load(z + i);
				const auto sk = Ops::sub(Ops::load(Sk + i), zi);
				Ops::store(Sk + i, sk);
				const auto aum = Ops::leaf_bwd(Gm + i * d, z, az + 1 * d, Ops::mul_add(u_p1_s, zi, sk), d);
				Ops::store(Gk + i, Ops::add(Ops::load(Gk + i), aum));
				Ops::store(az + 2 * d + i, Ops::add(Ops::load(az + 2 * d + i), aum));
			}
			return;
		}
		const auto u_p0 = Ops::load(u_prev), u_p1 = Ops::load(u_prev + 1);
		auto au0 = Ops::zero(), au1 = Ops::zero();
		for (uint64_t i = 0; i < d; ++i) {
			const uint64_t idx = parent_idx * d + i;
			const auto zi = Ops::load(z + i);
			const auto sk = Ops::neg_mul_add(u_p0, zi, Ops::load(Sk + idx));
			Ops::store(Sk + idx, sk);
			const auto gk = Ops::load(Gk + idx);
			Ops::store(az + 1 * d + i, Ops::mul_add(gk, u_p0, Ops::load(az + 1 * d + i)));
			au0 = Ops::mul_add(gk, zi, au0);

			const auto aum = Ops::leaf_bwd(Gm + idx * d, z, az + 1 * d, Ops::mul_add(u_p1_s, zi, sk), d);
			Ops::store(Gk + idx, Ops::add(gk, aum));
			Ops::store(az + 2 * d + i, Ops::mul_add(aum, u_p1, Ops::load(az + 2 * d + i)));
			au1 = Ops::mul_add(aum, zi, au1);
		}
		Ops::store(au_out, au0);
		Ops::store(au_out + 1, Ops::mul(au1, Ops::set(recip[2])));
		return;
	}

	Slot u_cur[16], au_child[16];
	for (uint64_t i = 0; i < d; ++i) {
		const uint64_t idx = parent_idx * d + i;
		const auto zi = Ops::load(z + i);
		const auto sk = (k == 1)
			? Ops::sub(Ops::load(Sk + idx), zi)
			: Ops::neg_mul_add(Ops::load(u_prev), zi, Ops::load(Sk + idx));
		Ops::store(Sk + idx, sk);
		const auto gk = Ops::load(Gk + idx);
		if (k >= 2) {
			Ops::store(az + 1 * d + i, Ops::mul_add(gk, Ops::load(u_prev), Ops::load(az + 1 * d + i)));
			Ops::store(au_out, Ops::mul_add(gk, zi, Ops::load(au_out)));
		}
		for (uint64_t r = 1; r <= rem; ++r)
			Ops::store(u_cur + r - 1, Ops::mul_add(Ops::load(u_prev_scaled + r), zi, sk));

		dfs_bwd_<Ops, T, D>(sig, grad, z, az, dim, degree, level_index, recip, k + 1, idx, u_cur, au_child);

		auto sum_au = gk;
		for (uint64_t r = 0; r < rem; ++r) {
			const auto auc = Ops::load(au_child + r);
			sum_au = Ops::add(sum_au, auc);
			Slot* az_slot = az + (r + 2) * d + i;
			if (k == 1) {
				Ops::store(az_slot, Ops::add(Ops::load(az_slot), auc));
			}
			else {
				Ops::store(az_slot, Ops::mul_add(auc, Ops::load(u_prev + r + 1), Ops::load(az_slot)));
				Ops::store(au_out + r + 1, Ops::mul_add(auc, zi, Ops::load(au_out + r + 1)));
			}
		}
		Ops::store(Gk + idx, sum_au);
	}
	if (k >= 2) {
		for (uint64_t r = 1; r <= rem; ++r)
			Ops::store(au_out + r, Ops::mul(Ops::load(au_out + r), Ops::set(recip[r + 1])));
	}
}

template<class Ops, std::floating_point T, uint64_t D>
FORCE_INLINE void run_dfs_bwd_step_(
	typename Ops::Slot* sig, typename Ops::Slot* grad,
	const typename Ops::Slot* RESTRICT z, typename Ops::Slot* RESTRICT zb,
	typename Ops::Slot* az_buf, uint64_t d, uint64_t degree,
	const uint64_t* level_index, const T* recip
) {
	using Slot = typename Ops::Slot;
	Slot* g1_orig = az_buf + (degree + 1) * d;
	for (uint64_t c = 0; c < d; ++c) Ops::store(g1_orig + c, Ops::load(grad + 1 + c));
	std::memset(az_buf, 0, (degree + 1) * d * sizeof(Slot));
	dfs_bwd_<Ops, T, D>(sig, grad, z, az_buf, d, degree, level_index, recip, 1, 0, nullptr, nullptr);
	for (uint64_t c = 0; c < d; ++c) {
		auto acc = Ops::zero();
		for (uint64_t r = degree; r >= 2; --r)
			acc = Ops::mul_add(Ops::load(az_buf + r * d + c), Ops::set(recip[r]), acc);
		acc = Ops::add(acc, Ops::load(az_buf + 1 * d + c));
		Ops::store(zb + c, Ops::add(Ops::load(g1_orig + c), acc));
	}
}

template<std::floating_point T, uint64_t D, class Tag = FullSimd<T>>
void sig_backprop_horner_lanes_group_(
	const T* path_group, T* out_group, const T* deriv_group, const T* sig_group,
	uint64_t valid_lanes, uint64_t dimension, uint64_t aug_dim, uint64_t length,
	uint64_t degree, bool time_aug, bool lead_lag, T end_time, bool scalar_term,
	const uint64_t* level_index, const T* recip
) {
	constexpr uint64_t L = hn::MaxLanes(Tag()), T_BLK = 8;
	const Tag desc;
	const uint64_t d = D ? D : aug_dim;
	const uint64_t flat_path_length = dimension * length;
	const uint64_t sig_len_m1 = level_index[degree], sig_len = level_index[degree + 1];
	const uint64_t in_stride = scalar_term ? sig_len : sig_len - 1, src_off = scalar_term ? 1 : 0;

	SmallBuf_<LaneVec<T, Tag>, 16384> sig_buf(sig_len_m1);
	SmallBuf_<LaneVec<T, Tag>, 49152> grad_buf(sig_len);
	LaneVec<T, Tag>* sig_v = sig_buf.data();
	LaneVec<T, Tag>* grad_v = grad_buf.data();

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

	SmallBuf_<LaneVec<T, Tag>, 8192> blk_buf((2 * T_BLK + 1) * d);
	LaneVec<T, Tag>* z_block = blk_buf.data();
	LaneVec<T, Tag>* zbar_block = z_block + T_BLK * d;
	LaneVec<T, Tag>* z_next = zbar_block + T_BLK * d;
	const auto zero = hn::Zero(desc);
	for (uint64_t c = 0; c < dimension; ++c) hn::Store(zero, desc, z_next[c].v);

	SmallBuf_<LaneVec<T, Tag>, 4096> az_generic((degree == 2 || degree >= 5) ? (degree + 2) * d : 0);

	auto run_bwd_block = [&](uint64_t count) HWY_ATTR {
		for (uint64_t s = 0; s < count; ++s) {
			const LaneVec<T, Tag>* zv = z_block + s * d;
			LaneVec<T, Tag>* zb = zbar_block + s * d;
			if (degree == 3) step_bwd_m3_lanes_<T, D, Tag>(sig_v, grad_v, zv, zb, d);
			else if (degree == 4) step_bwd_m4_lanes_<T, D, Tag>(sig_v, grad_v, zv, zb, d);
			else run_dfs_bwd_step_<LaneDfsOps_<T, D, Tag>, T, D>(sig_v, grad_v, zv, zb, az_generic.data(), d, degree, level_index, recip);
		}
	};

	const uint64_t aug_len = lead_lag ? (2 * length - 1) : length;
	const T time_step = time_aug && aug_len > 1 ? end_time / static_cast<T>(aug_len - 1) : static_cast<T>(0);
	if (!lead_lag) {
		uint64_t rem_steps = length - 1;
		while (rem_steps > 0) {
			const uint64_t count = std::min<uint64_t>(T_BLK, rem_steps), seg_start = rem_steps - count;
			for (uint64_t lane = 0; lane < L; ++lane) {
				const uint64_t src_lane = lane < valid_lanes ? lane : valid_lanes - 1;
				const T* p = path_group + src_lane * flat_path_length + seg_start * dimension;
				for (uint64_t s = 0; s < count; ++s) {
					const T* prev_p = p + (count - 1 - s) * dimension;
					const T* next_p = prev_p + dimension;
					LaneVec<T, Tag>* dst = z_block + s * d;
					for (uint64_t c = 0; c < dimension; ++c) dst[c].v[lane] = next_p[c] - prev_p[c];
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
				LaneVec<T, Tag>* zb = zbar_block + s * d;
				for (uint64_t c = 0; c < dimension; ++c) {
					const auto cur_z = hn::Load(desc, zb[c].v);
					hn::Store(hn::Sub(cur_z, hn::Load(desc, z_next[c].v)), desc, zb[c].v);
					hn::Store(cur_z, desc, z_next[c].v);
				}
			}
			for (uint64_t lane = 0; lane < valid_lanes; ++lane) {
				T* lane_out = out_group + lane * flat_path_length + (seg_start + 1) * dimension;
				for (uint64_t local_seg = 0; local_seg < count; ++local_seg) {
					const LaneVec<T, Tag>* src = zbar_block + (count - 1 - local_seg) * d;
					T* dst = lane_out + local_seg * dimension;
					for (uint64_t c = 0; c < dimension; ++c) dst[c] = src[c].v[lane];
				}
			}
			rem_steps -= count;
		}
	}
	else {
		constexpr uint64_t DATA_BLK = T_BLK / 2;
		SmallBuf_<LaneVec<T, Tag>, 2048> dx_buf(DATA_BLK * dimension);
		LaneVec<T, Tag>* dx_block = dx_buf.data();
		uint64_t rem_data = length - 1;
		while (rem_data > 0) {
			const uint64_t data_cnt = std::min<uint64_t>(DATA_BLK, rem_data), seg_start = rem_data - data_cnt;
			const uint64_t aug_cnt = 2 * data_cnt;
			std::memset(z_block, 0, aug_cnt * d * sizeof(LaneVec<T, Tag>));
			for (uint64_t lane = 0; lane < L; ++lane) {
				const uint64_t src_lane = lane < valid_lanes ? lane : valid_lanes - 1;
				const T* p = path_group + src_lane * flat_path_length + seg_start * dimension;
				for (uint64_t k = 0; k < data_cnt; ++k) {
					const T* prev_p = p + (data_cnt - 1 - k) * dimension;
					const T* next_p = prev_p + dimension;
					LaneVec<T, Tag>* odd_z = z_block + (2 * k) * d;
					LaneVec<T, Tag>* even_z = z_block + (2 * k + 1) * d;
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
				const LaneVec<T, Tag>* zb_odd = zbar_block + (2 * k) * d;
				const LaneVec<T, Tag>* zb_even = zbar_block + (2 * k + 1) * d;
				LaneVec<T, Tag>* dst_k = dx_block + k * dimension;
				for (uint64_t c = 0; c < dimension; ++c) {
					const auto cur_z = hn::Add(hn::Load(desc, zb_odd[c].v), hn::Load(desc, zb_even[dimension + c].v));
					hn::Store(hn::Sub(cur_z, hn::Load(desc, z_next[c].v)), desc, dst_k[c].v);
					hn::Store(cur_z, desc, z_next[c].v);
				}
			}
			for (uint64_t lane = 0; lane < valid_lanes; ++lane) {
				T* lane_out = out_group + lane * flat_path_length + (seg_start + 1) * dimension;
				for (uint64_t local_seg = 0; local_seg < data_cnt; ++local_seg) {
					const LaneVec<T, Tag>* src = dx_block + (data_cnt - 1 - local_seg) * dimension;
					T* dst = lane_out + local_seg * dimension;
					for (uint64_t c = 0; c < dimension; ++c) dst[c] = src[c].v[lane];
				}
			}
			rem_data -= data_cnt;
		}
	}

	for (uint64_t lane = 0; lane < valid_lanes; ++lane) {
		T* lane_out0 = out_group + lane * flat_path_length;
		for (uint64_t c = 0; c < dimension; ++c) lane_out0[c] = -z_next[c].v[lane];
	}
}

template<class Tag>
struct SigBackpropHornerLanesDispatch_ {
	template<std::floating_point T, uint64_t D>
	struct Op {
		static void run(
			const T* path, T* out, const T* sig_derivs, const T* sig,
			uint64_t batch_size, uint64_t dimension, uint64_t aug_dim,
			uint64_t length, uint64_t degree, bool time_aug, bool lead_lag, T end_time, bool scalar_term, int n_jobs
		) {
			constexpr uint64_t L = hn::MaxLanes(Tag());
			const uint64_t d = D ? D : aug_dim, flat_path_length = dimension * length;
			uint64_t level_index[18];
			populate_level_index(level_index, d, degree + 2);
			const uint64_t sig_len = level_index[degree + 1], in_stride = scalar_term ? sig_len : sig_len - 1;
			T recip[17];
			for (uint64_t level = 1; level <= degree; ++level) recip[level] = static_cast<T>(1) / static_cast<T>(level);

			const uint64_t group_count = (batch_size + L - 1) / L;
			auto group_func = [&](const T* path_group, T* out_group, const T* deriv_group, const T* sig_group) HWY_ATTR {
				const uint64_t group_start = static_cast<uint64_t>(path_group - path) / flat_path_length;
				const uint64_t valid_lanes = std::min<uint64_t>(L, batch_size - group_start);
				sig_backprop_horner_lanes_group_<T, D, Tag>(path_group, out_group, deriv_group, sig_group,
					valid_lanes, dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term, level_index, recip);
			};
			multi_threaded_batch(group_func, group_count, n_jobs,
				make_batch(path, flat_path_length * L), make_batch(out, flat_path_length * L),
				make_batch(sig_derivs, in_stride * L), make_batch(sig, in_stride * L));
		}
	};
};

//////////////////////////////////////////////////////////////////////////////////////////////
// Single-path fused top-down rewind + transposed/DFS backpropagation
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T, uint64_t D>
FORCE_INLINE void transposed_bwd_pack_(T* RESTRICT g_t, const T* RESTRICT G_in, uint64_t d_prev, uint64_t dim, uint64_t vecs) {
	constexpr uint64_t L = full_vec_lanes<T>;
	const uint64_t d = D ? D : dim;
	std::memset(g_t, 0, d * vecs * sizeof(LaneVec<T>));
	for (uint64_t p = 0; p < d_prev; ++p) {
		T* blk = g_t + (p / L) * d * L;
		const uint64_t lane = p % L;
		const T* src = G_in + p * d;
		for (uint64_t i = 0; i < d; ++i) blk[i * L + lane] = src[i];
	}
}

template<std::floating_point T, uint64_t D>
FORCE_INLINE void transposed_bwd_step2_(
	const T* RESTRICT g_t, const T* RESTRICT u_buf, T* RESTRICT au_buf,
	const T* RESTRICT z, T* RESTRICT az1, uint64_t dim, uint64_t vecs
) {
	constexpr uint64_t L = full_vec_lanes<T>;
	const FullSimd<T> desc;
	const uint64_t d = D ? D : dim;
#if !HWY_HAVE_SCALABLE
	constexpr uint64_t max_reg_d = (full_vec_lanes<double> >= 8) ? 10 : 5;
	if constexpr (D != 0 && D <= max_reg_d) {
		hn::Vec<FullSimd<T>> zv[D], az1v[D];
		for (uint64_t i = 0; i < D; ++i) { zv[i] = hn::Set(desc, z[i]); az1v[i] = hn::Zero(desc); }
		for (uint64_t b = 0; b < vecs; ++b) {
			const uint64_t p = b * L;
			const auto u = hn::Load(desc, u_buf + p);
			const T* blk = g_t + b * D * L;
			auto au = hn::Zero(desc);
			for (uint64_t i = 0; i < D; ++i) {
				const auto g = hn::Load(desc, blk + i * L);
				au = hn::MulAdd(g, zv[i], au);
				az1v[i] = hn::MulAdd(g, u, az1v[i]);
			}
			hn::Store(au, desc, au_buf + p);
		}
		for (uint64_t i = 0; i < D; ++i) az1[i] += hn::ReduceSum(desc, az1v[i]);
		return;
	}
#endif
	LaneVec<T> az1_acc[D ? D : 16];
	for (uint64_t i = 0; i < d; ++i) hn::Store(hn::Zero(desc), desc, az1_acc[i].v);
	for (uint64_t b = 0; b < vecs; ++b) {
		const uint64_t p = b * L;
		const auto u = hn::Load(desc, u_buf + p);
		const T* blk = g_t + b * d * L;
		auto au = hn::Zero(desc);
		for (uint64_t i = 0; i < d; ++i) {
			const auto g = hn::Load(desc, blk + i * L);
			au = hn::MulAdd(g, hn::Set(desc, z[i]), au);
			hn::Store(hn::MulAdd(g, u, hn::Load(desc, az1_acc[i].v)), desc, az1_acc[i].v);
		}
		hn::Store(au, desc, au_buf + p);
	}
	for (uint64_t i = 0; i < d; ++i) az1[i] += hn::ReduceSum(desc, hn::Load(desc, az1_acc[i].v));
}

template<std::floating_point T, uint64_t D>
void sig_backprop_single_m3_transposed_(
	const T* path_ptr, T* out_ptr, const T* deriv_ptr, const T* sig_ptr,
	uint64_t dimension, uint64_t aug_dim, uint64_t length, bool time_aug, T end_time, bool scalar_term
) {
	constexpr uint64_t L = full_vec_lanes<T>, d_cap = D ? D : 16;
	const uint64_t d = D ? D : aug_dim, d2 = d * d;
	const uint64_t pad2 = (d2 + L - 1) & ~(L - 1), vecs2 = pad2 / L;
	const uint64_t src_off = scalar_term ? 1 : 0;
	const T half = static_cast<T>(0.5), inv3 = static_cast<T>(1.0 / 3.0);

	T S1[d_cap], S2[d_cap * d_cap], G1[d_cap], G2[d_cap * d_cap];
	std::memcpy(S1, sig_ptr + src_off, d * sizeof(T));
	std::memcpy(S2, sig_ptr + src_off + d, d2 * sizeof(T));
	std::memcpy(G1, deriv_ptr + src_off, d * sizeof(T));
	std::memcpy(G2, deriv_ptr + src_off + d, d2 * sizeof(T));

	SmallBuf_<LaneVec<T>, 16384> work_buf((d + 2) * vecs2);
	T* g3_t = reinterpret_cast<T*>(work_buf.data());
	T* u2 = reinterpret_cast<T*>(work_buf.data() + d * vecs2);
	T* au2 = reinterpret_cast<T*>(work_buf.data() + (d + 1) * vecs2);
	transposed_bwd_pack_<T, D>(g3_t, deriv_ptr + src_off + d + d2, d2, d, vecs2);

	const T time_step = time_aug && length > 1 ? end_time / static_cast<T>(length - 1) : static_cast<T>(0);
	T z[d_cap], z_next[d_cap], u1_3_arr[d_cap], g1_orig[d_cap], az1[d_cap], az2[d_cap], az3[d_cap];
	std::fill_n(z_next, dimension, static_cast<T>(0));
	for (uint64_t t = length - 1; t > 0; --t) {
		const T* prev_p = path_ptr + (t - 1) * dimension;
		const T* next_p = prev_p + dimension;
		for (uint64_t c = 0; c < dimension; ++c) z[c] = next_p[c] - prev_p[c];
		if (time_aug) z[dimension] = static_cast<T>(t) * time_step - static_cast<T>(t - 1) * time_step;
		for (uint64_t c = 0; c < d; ++c) { g1_orig[c] = G1[c]; az1[c] = az2[c] = az3[c] = static_cast<T>(0); }
		for (uint64_t i1 = 0; i1 < d; ++i1) {
			const T z1 = z[i1], s1 = S1[i1] - z1;
			S1[i1] = s1;
			const T u1_2 = s1 + z1 * half, u1_3 = s1 + z1 * inv3, u1_3_s = u1_3 * half;
			u1_3_arr[i1] = u1_3;
			T au1_2 = static_cast<T>(0);
			const uint64_t base2 = i1 * d;
			for (uint64_t i2 = 0; i2 < d; ++i2) {
				const uint64_t p2 = base2 + i2;
				const T z2 = z[i2], s2 = S2[p2] - u1_2 * z2, g2 = G2[p2];
				S2[p2] = s2;
				az1[i2] += g2 * u1_2;
				au1_2 += g2 * z2;
				u2[p2] = s2 + u1_3_s * z2;
			}
			G1[i1] = g1_orig[i1] + au1_2;
			az2[i1] += au1_2;
		}
		for (uint64_t p2 = d2; p2 < pad2; ++p2) u2[p2] = static_cast<T>(0);
		transposed_bwd_step2_<T, D>(g3_t, u2, au2, z, az1, d, vecs2);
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
	const T* path_ptr, T* out_ptr, const T* deriv_ptr, const T* sig_ptr,
	uint64_t dimension, uint64_t aug_dim, uint64_t length, bool time_aug, T end_time, bool scalar_term
) {
	constexpr uint64_t L = full_vec_lanes<T>, d_cap = D ? D : 16;
	const uint64_t d = D ? D : aug_dim, d2 = d * d, d3 = d2 * d;
	const uint64_t pad3 = (d3 + L - 1) & ~(L - 1), vecs3 = pad3 / L;
	const uint64_t src_off = scalar_term ? 1 : 0, sig_len_m1_ns = d + d2 + d3;
	const T half = static_cast<T>(0.5), inv3 = static_cast<T>(1.0 / 3.0), inv4 = static_cast<T>(0.25);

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

	T* g4_t = reinterpret_cast<T*>(work_buf.data());
	T* u3 = reinterpret_cast<T*>(work_buf.data() + d * vecs3);
	T* au3 = reinterpret_cast<T*>(work_buf.data() + (d + 1) * vecs3);
	transposed_bwd_pack_<T, D>(g4_t, deriv_ptr + src_off + sig_len_m1_ns, d3, d, vecs3);

	const T time_step = time_aug && length > 1 ? end_time / static_cast<T>(length - 1) : static_cast<T>(0);
	T z[d_cap], z_next[d_cap], u1_4_arr[d_cap], u2_4_arr[d_cap * d_cap];
	T g1_orig[d_cap], az1[d_cap], az2[d_cap], az3[d_cap], az4[d_cap];
	std::fill_n(z_next, dimension, static_cast<T>(0));
	for (uint64_t t = length - 1; t > 0; --t) {
		const T* prev_p = path_ptr + (t - 1) * dimension;
		const T* next_p = prev_p + dimension;
		for (uint64_t c = 0; c < dimension; ++c) z[c] = next_p[c] - prev_p[c];
		if (time_aug) z[dimension] = static_cast<T>(t) * time_step - static_cast<T>(t - 1) * time_step;
		for (uint64_t c = 0; c < d; ++c) { g1_orig[c] = G1[c]; az1[c] = az2[c] = az3[c] = az4[c] = static_cast<T>(0); }
		for (uint64_t i1 = 0; i1 < d; ++i1) {
			const T z1 = z[i1], s1 = S1[i1] - z1;
			S1[i1] = s1;
			const T u1_2 = s1 + z1 * half, u1_3 = s1 + z1 * inv3, u1_4 = s1 + z1 * inv4;
			u1_4_arr[i1] = u1_4;
			const T u1_3_s = u1_3 * half, u1_4_s = u1_4 * inv3;
			T au1_2 = static_cast<T>(0), au1_3 = static_cast<T>(0);
			const uint64_t base2 = i1 * d;
			for (uint64_t i2 = 0; i2 < d; ++i2) {
				const uint64_t p2 = base2 + i2;
				const T z2 = z[i2], s2 = S2[p2] - u1_2 * z2, g2 = G2[p2];
				S2[p2] = s2;
				az1[i2] += g2 * u1_2;
				au1_2 += g2 * z2;
				const T u2_3 = s2 + u1_3_s * z2, u2_4 = s2 + u1_4_s * z2, u2_4_s = u2_4 * half;
				u2_4_arr[p2] = u2_4;
				const uint64_t base3 = p2 * d;
				T au2_3 = static_cast<T>(0);
				if constexpr (D != 0) {
					au2_3 = b1_bwd_s1_i3_fixed_<T, D>(S3 + base3, G3 + base3, u3 + base3, z, az1, u2_3, u2_4_s);
				}
				else {
					for (uint64_t i3 = 0; i3 < d; ++i3) {
						const uint64_t p3 = base3 + i3;
						const T z3 = z[i3], s3 = S3[p3] - u2_3 * z3, g3 = G3[p3];
						S3[p3] = s3;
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
		transposed_bwd_step2_<T, D>(g4_t, u3, au3, z, az1, d, vecs3);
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
	const T* path_ptr, T* out_ptr, const T* deriv_ptr, const T* sig_ptr,
	uint64_t dimension, uint64_t length, uint64_t degree,
	bool time_aug, bool lead_lag, T end_time, bool scalar_term
) {
	Path<T> path_obj(path_ptr, dimension, length, time_aug, lead_lag, end_time);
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
	SmallBuf_<uint64_t, 18 * sizeof(uint64_t)> li_buf(degree + 2);
	uint64_t* level_index = li_buf.data();
	populate_level_index(level_index, d, degree + 2);
	const uint64_t sig_len_m1 = level_index[degree], sig_len = level_index[degree + 1];
	const uint64_t src_off = scalar_term ? 1 : 0;

	SmallBuf_<T, 16384> sig_storage(sig_len_m1);
	SmallBuf_<T, 32768> grad_storage(sig_len);
	T* sig_buf = sig_storage.data();
	T* grad_buf = grad_storage.data();
	sig_buf[0] = static_cast<T>(1);
	std::memcpy(sig_buf + 1, sig_ptr + src_off, (sig_len_m1 - 1) * sizeof(T));
	grad_buf[0] = static_cast<T>(0);
	std::memcpy(grad_buf + 1, deriv_ptr + src_off, (sig_len - 1) * sizeof(T));

	if (degree >= 5) {
		std::fill_n(out_ptr, length * dimension, static_cast<T>(0));
		sig_backprop_inplace_<T, D>(path_obj, out_ptr, grad_buf, sig_buf, degree);
		return;
	}

	T recip[5];
	for (uint64_t level = 1; level <= degree; ++level) recip[level] = static_cast<T>(1) / static_cast<T>(level);

	SmallBuf_<T, 2048> z_storage(3 * d);
	T* z = z_storage.data(), *zb = z + d, *z_next = zb + d;
	SmallBuf_<T, 2048> az_storage((degree + 2) * d);

	if (!lead_lag) {
		const T time_step = time_aug && length > 1 ? end_time / static_cast<T>(length - 1) : static_cast<T>(0);
		std::fill_n(z_next, dimension, static_cast<T>(0));
		for (uint64_t t = length - 1; t > 0; --t) {
			const T* prev_p = path_ptr + (t - 1) * dimension;
			const T* next_p = prev_p + dimension;
			for (uint64_t c = 0; c < dimension; ++c) z[c] = next_p[c] - prev_p[c];
			if (time_aug) z[dimension] = static_cast<T>(t) * time_step - static_cast<T>(t - 1) * time_step;
			run_dfs_bwd_step_<ScalarDfsOps_<T, D>, T, D>(sig_buf, grad_buf, z, zb, az_storage.data(), d, degree, level_index, recip);
			T* dst = out_ptr + t * dimension;
			for (uint64_t c = 0; c < dimension; ++c) { dst[c] = zb[c] - z_next[c]; z_next[c] = zb[c]; }
		}
		for (uint64_t c = 0; c < dimension; ++c) out_ptr[c] = -z_next[c];
		return;
	}

	// lead_lag == true: accumulate into zeroed output
	std::fill_n(out_ptr, length * dimension, static_cast<T>(0));
	Point<T> prev_pt(path_obj.end()), next_pt(path_obj.end()), first_pt(path_obj.begin());
	--prev_pt; --prev_pt; --next_pt;
	T* pos = out_ptr + (length - 1) * dimension;
	bool parity = false;
	while (next_pt != first_pt) {
		for (uint64_t i = 0; i < d; ++i) z[i] = next_pt[i] - prev_pt[i];
		run_dfs_bwd_step_<ScalarDfsOps_<T, D>, T, D>(sig_buf, grad_buf, z, zb, az_storage.data(), d, degree, level_index, recip);
		const T* zb_src = parity ? (zb + dimension) : zb;
		for (uint64_t c = 0; c < dimension; ++c) { pos[c] += zb_src[c]; pos[c - dimension] -= zb_src[c]; }
		if (parity) pos -= dimension;
		parity = !parity;
		--prev_pt; --next_pt;
	}
}

template<std::floating_point T, uint64_t D>
struct SigBackpropSinglePathOp_ {
	static FORCE_INLINE void run(
		const T* path_ptr, T* out_ptr, const T* deriv_ptr, const T* sig_ptr,
		uint64_t dimension, uint64_t length, uint64_t degree,
		bool time_aug, bool lead_lag, T end_time, bool scalar_term
	) {
		sig_backprop_single_path_<T, D>(path_ptr, out_ptr, deriv_ptr, sig_ptr,
			dimension, length, degree, time_aug, lead_lag, end_time, scalar_term);
	}
};

template<std::floating_point T>
void dispatch_sig_backprop_single_path_(
	const T* path_ptr, T* out_ptr, const T* deriv_ptr, const T* sig_ptr,
	uint64_t dimension, uint64_t aug_dim, uint64_t length, uint64_t degree,
	bool time_aug, bool lead_lag, T end_time, bool scalar_term
) {
	dispatch_dim_<SigBackpropSinglePathOp_, T>(aug_dim, path_ptr, out_ptr, deriv_ptr, sig_ptr,
		dimension, length, degree, time_aug, lead_lag, end_time, scalar_term);
}

template<class Tag, std::floating_point T>
bool try_sig_backprop_horner_lanes_(
	const T* path, T* out, const T* sig_derivs, const T* sig,
	uint64_t batch_size, uint64_t dimension, uint64_t aug_dim,
	uint64_t length, uint64_t degree, bool time_aug, bool lead_lag, T end_time, bool scalar_term, int n_jobs,
	uint64_t sig_len_, uint64_t flat_path_length, uint64_t in_stride
) {
	constexpr uint64_t L = hn::MaxLanes(Tag());
	if constexpr (L > 1) {
		const uint64_t min_batch = std::max<uint64_t>(2, L / 2);
		const int max_threads = std::max(1, n_jobs > 0 ? n_jobs : static_cast<int>(get_max_threads()) + 1 + n_jobs);
		const uint64_t group_count = (batch_size + L - 1) / L;
		const bool enough_groups = max_threads == 1
			|| group_count >= static_cast<uint64_t>(max_threads)
			|| (aug_dim <= 6 && group_count >= 2)
			|| (aug_dim <= 10 && group_count * 2 >= static_cast<uint64_t>(max_threads));
		const bool fits_cache = sig_len_ <= (1ULL << 20) / (L * sizeof(T));
		if (degree >= 2 && degree <= 16
			&& (degree >= 3 || time_aug || lead_lag)
			&& aug_dim >= 2 && (aug_dim <= 16 || degree <= 3) && batch_size >= min_batch
			&& fits_cache && enough_groups) {
			const uint64_t rem = batch_size % L;
			if (rem > 0 && rem < min_batch && max_threads == 1) {
				const uint64_t main_batch = batch_size - rem;
				dispatch_dim_<SigBackpropHornerLanesDispatch_<Tag>::template Op, T>(aug_dim, path, out, sig_derivs, sig, main_batch,
					dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term, 1);
				for (uint64_t b = main_batch; b < batch_size; ++b) {
					dispatch_sig_backprop_single_path_(
						path + b * flat_path_length, out + b * flat_path_length,
						sig_derivs + b * in_stride, sig + b * in_stride,
						dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term);
				}
				return true;
			}
			dispatch_dim_<SigBackpropHornerLanesDispatch_<Tag>::template Op, T>(aug_dim, path, out, sig_derivs, sig, batch_size,
				dimension, aug_dim, length, degree, time_aug, lead_lag, end_time, scalar_term, n_jobs);
			return true;
		}
	}
	return false;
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
	if (!has_correction) {
		if constexpr (full_vec_lanes<T> > vec_batch_lanes<T>) {
			if (batch_size <= vec_batch_lanes<T> && try_sig_backprop_horner_lanes_<Simd<T>, T>(
				path, out, sig_derivs, sig, batch_size, dimension, aug_dim, length, degree,
				time_aug, lead_lag, end_time, scalar_term, n_jobs, sig_len_, flat_path_length, in_stride))
				return;
		}
		if (try_sig_backprop_horner_lanes_<FullSimd<T>, T>(
			path, out, sig_derivs, sig, batch_size, dimension, aug_dim, length, degree,
			time_aug, lead_lag, end_time, scalar_term, n_jobs, sig_len_, flat_path_length, in_stride))
			return;

		// Single-path backprop (transposed m=3,4, fused DFS m<=4, iterative Horner m>=5).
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

	// Correction path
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

	SmallBuf_<uint64_t, 18 * sizeof(uint64_t)> li_buf(degree + 2);
	uint64_t* level_index = li_buf.data();
	populate_level_index(level_index, dimension, degree + 2);

	SmallBuf_<T, 16384> horner_step_buf(level_index[degree]);
	T* horner_step = horner_step_buf.data();
	SmallBuf_<T, 8192> horner_derivs_buf(level_index[degree] - level_index[degree - 1]);
	T* horner_derivs = horner_derivs_buf.data();
	SmallBuf_<T, 2048> inc_buf(3 * dimension);
	T* increments = inc_buf.data();
	T* increment_derivs = increments + dimension;
	T* increment_partials = increment_derivs + dimension;
	SmallBuf_<T, 128> recip_buf(degree + 1);
	T* reciprocals = recip_buf.data();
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
		if (degree > 1) {
			if (degree - 1 == 1) {
				if constexpr (dim != 0) vec_mult_add_fixed<T, dim>(sig + 1, increments, static_cast<T>(1));
				else vec_mult_add(sig + 1, increments, static_cast<T>(1), dimension);
			}
			else if (degree - 1 == 2) {
				step_fwd_m2_single_<T, dim>(sig + 1, increments, dimension);
			}
			else {
				signature_horner_step_iterative_<T, dim>(sig, increments, dimension, degree - 1, level_index, horner_step, reciprocals);
			}
		}
		for (uint64_t i = 0; i < dimension; ++i) {
			increments[i] = -increments[i];
			increment_derivs[i] = sig_derivs[1 + i];
		}

		// Reverse the in-place Horner updates in ascending level order.
		for (uint64_t target_level = 2; target_level <= degree; ++target_level) {
			if constexpr (dim != 0) vec_mult_assign_fixed<T, dim>(horner_step + 1, increments, reciprocals[target_level]);
			else vec_mult_assign(horner_step + 1, increments, reciprocals[target_level], dimension);
			for (uint64_t level = 1; level + 1 < target_level; ++level) {
				const uint64_t size = level_index[level + 1] - level_index[level];
				const T scale = reciprocals[target_level - level];
				const T* hs_lvl = horner_step + level_index[level];
				const T* sig_lvl = sig + level_index[level];
				T* hs_next = horner_step + level_index[level + 1];
				for (uint64_t i = 0; i < size; ++i) {
					const T value = (hs_lvl[i] + sig_lvl[i]) * scale;
					if constexpr (dim != 0) vec_mult_assign_fixed<T, dim>(hs_next + i * dim, increments, value);
					else vec_mult_assign(hs_next + i * dimension, increments, value, dimension);
				}
			}
			const T* incoming = sig_derivs + level_index[target_level];
			for (uint64_t level = target_level - 1; level > 0; --level) {
				const uint64_t size = level_index[level + 1] - level_index[level];
				const T scale = reciprocals[target_level - level];
				const T* hs_lvl = horner_step + level_index[level];
				const T* sig_lvl = sig + level_index[level];
				T* sd_lvl = sig_derivs + level_index[level];
				if constexpr (dim != 0) {
					T ip[dim] = {};
					T inc_loc[dim];
					for (uint64_t j = 0; j < dim; ++j) inc_loc[j] = increments[j];
					for (uint64_t i = 0; i < size; ++i) {
						const T value = (hs_lvl[i] + sig_lvl[i]) * scale;
						const T* row = incoming + i * dim;
						T reduced = static_cast<T>(0);
						for (uint64_t j = 0; j < dim; ++j) {
							const T rj = row[j];
							ip[j] += rj * value;
							reduced += rj * inc_loc[j];
						}
						reduced *= scale;
						horner_derivs[i] = reduced;
						sd_lvl[i] += reduced;
					}
					for (uint64_t j = 0; j < dim; ++j) increment_derivs[j] += ip[j];
				}
				else {
					std::fill_n(increment_partials, dimension, static_cast<T>(0));
					for (uint64_t i = 0; i < size; ++i) {
						const T value = (hs_lvl[i] + sig_lvl[i]) * scale;
						const T* row = incoming + i * dimension;
						const T reduced = dot_product_mult_add(increments, row, increment_partials, value, dimension) * scale;
						horner_derivs[i] = reduced;
						sd_lvl[i] += reduced;
					}
					vec_mult_add(increment_derivs, increment_partials, static_cast<T>(1), dimension);
				}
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
