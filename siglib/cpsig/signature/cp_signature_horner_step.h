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
#if defined(CPSIG_CP_SIGNATURE_HORNER_STEP_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CPSIG_CP_SIGNATURE_HORNER_STEP_H_
#undef CPSIG_CP_SIGNATURE_HORNER_STEP_H_
#else
#define CPSIG_CP_SIGNATURE_HORNER_STEP_H_
#endif
#include "common/cppch.h"
#include "common/cp_path.h"
#include "common/cp_small_buf.h"
#include "common/macros.h"
#include "common/cp_simd-inl.h"

HWY_BEFORE_NAMESPACE();
namespace cpsig {
namespace HWY_NAMESPACE {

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
	SmallByteBuf<T, 128> recip_buf(degree + 1);
	T* recip = recip_buf.data();
	for (uint64_t level = 1; level <= degree; ++level)
		recip[level] = static_cast<T>(1) / static_cast<T>(level);
	signature_horner_step_iterative_<T, 0>(sig, increments, dimension, degree, level_index, horner_step, recip);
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

}  // namespace HWY_NAMESPACE
}  // namespace cpsig
HWY_AFTER_NAMESPACE();
#endif
