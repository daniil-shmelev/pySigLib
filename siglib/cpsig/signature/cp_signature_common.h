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

#include "common/cp_simd_config.h"
#include "hwy/highway.h"
#if defined(CPSIG_CP_SIGNATURE_COMMON_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CPSIG_CP_SIGNATURE_COMMON_H_
#undef CPSIG_CP_SIGNATURE_COMMON_H_
#else
#define CPSIG_CP_SIGNATURE_COMMON_H_
#endif
#include "common/cppch.h"
#include <array>
#include <cmath>
#include <cstring>
#include "common/multithreading.h"
#include "signature/cp_sig_combine.h"
#include "log_sig/cp_exp_signature.h"
#include "signature_method.h"
#include "signature_rows.h"
#include "common/cp_path.h"
#include "common/cp_small_buf.h"
#include "common/macros.h"
#include "common/cp_simd-inl.h"
#include "signature/cp_signature_horner_step.h"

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

// Transposes an L x L block of lanes in place.
template<std::floating_point T, class Tag>
FORCE_INLINE void transpose_lanes_(LaneVec<T, Tag>* rows) {
	constexpr uint64_t L = hn::MaxLanes(Tag());
#if !HWY_HAVE_SCALABLE
	// Each perfect shuffle of the rows rotates the (row, lane) index bits by one.
	const Tag desc;
	hn::Vec<Tag> v[L], w[L];
	for (uint64_t i = 0; i < L; ++i) v[i] = hn::Load(desc, rows[i].v);
	for (uint64_t stage = 1; stage < L; stage *= 2) {
		for (uint64_t i = 0; i < L / 2; ++i) {
			w[2 * i] = hn::InterleaveWholeLower(desc, v[i], v[i + L / 2]);
			w[2 * i + 1] = hn::InterleaveWholeUpper(desc, v[i], v[i + L / 2]);
		}
		for (uint64_t i = 0; i < L; ++i) v[i] = w[i];
	}
	for (uint64_t i = 0; i < L; ++i) hn::Store(v[i], desc, rows[i].v);
#else
	for (uint64_t i = 0; i < L; ++i)
		for (uint64_t j = 0; j < i; ++j) std::swap(rows[i].v[j], rows[j].v[i]);
#endif
}

template<template<typename, uint64_t> class Op, std::floating_point T, class... Args>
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
	SmallByteBuf<LaneVec<T, Tag>, in_reg ? sizeof(LaneVec<T, Tag>) : 1024> mem;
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

}  // namespace HWY_NAMESPACE
}  // namespace cpsig
HWY_AFTER_NAMESPACE();
#endif
