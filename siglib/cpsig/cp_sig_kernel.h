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
#if defined(CPSIG_CP_SIG_KERNEL_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CPSIG_CP_SIG_KERNEL_H_
#undef CPSIG_CP_SIG_KERNEL_H_
#else
#define CPSIG_CP_SIG_KERNEL_H_
#endif
#include "cppch.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>

#include "multithreading.h"
#include "macros.h"
#include "cp_simd-inl.h"
#include "hwy/contrib/math/math-inl.h"

HWY_BEFORE_NAMESPACE();
namespace cpsig {
namespace HWY_NAMESPACE {

/* Signature kernel PDE solver (CPU).
 *
 * Forward recurrence (second-order Goursat scheme):
 *   K[i+1, j+1] = (K[i, j+1] + K[i+1, j]) * A(c) - K[i, j] * B(c)
 * where c = G[p, q] * dyadic_frac, alpha = A(c) - 1 = c/2 + c^2/12,
 * beta = 1 - B(c) = c^2/12.
 *
 * Sweeps use increment form carrying R = K[i+1, j+1] - K[i+1, j] along the
 * inner axis so A and B are never explicitly formed (preserving float32
 * accuracy on fine grids) and multiple independent pairs execute in SIMD lanes.
 *
 * Backward adjoint (arXiv:2509.10613) uses the matching two-column FMA
 * increment form requiring O(min(dl1, dl2)) adjoint workspace per lane group.
 */

inline void validate_sig_kernel_dims_(
	uint64_t length1, uint64_t length2, uint64_t do1, uint64_t do2
) {
	if (length1 == 0 || length2 == 0)
		throw std::invalid_argument("sig_kernel: paths must have length >= 1");
	if (do1 >= 63 || do2 >= 63 || do1 + do2 >= 63)
		throw std::invalid_argument("sig_kernel: dyadic_order too large");
	if ((length1 - 1) > (UINT64_MAX >> do1) || (length2 - 1) > (UINT64_MAX >> do2))
		throw std::invalid_argument("sig_kernel: path length * dyadic refinement would overflow");
}

template<std::floating_point T>
inline void validate_path_kernel_args_(
	uint64_t d, uint64_t length1, uint64_t length2, uint64_t do1, uint64_t do2,
	int kernel_type, T kernel_param
) {
	if (d == 0)
		throw std::invalid_argument("signature kernel received path of dimension 0");
	if (kernel_type != 0 && kernel_type != 1)
		throw std::invalid_argument("sig_kernel_paths: unsupported kernel_type");
	if (kernel_type == 1 && kernel_param <= static_cast<T>(0))
		throw std::invalid_argument("sig_kernel_paths: RBF parameter must be positive");
	validate_sig_kernel_dims_(length1, length2, do1, do2);
}

template<typename Elem, uint64_t StackBytes>
struct KernelSmallBuf_ {
	static constexpr uint64_t stack_cap = StackBytes >= sizeof(Elem) ? (StackBytes / sizeof(Elem)) : 1;
	Elem stack[stack_cap];
	std::unique_ptr<Elem[]> heap;
	Elem* ptr = stack;

	explicit KernelSmallBuf_(uint64_t count) {
		if (count > stack_cap) {
			heap = std::make_unique<Elem[]>(count);
			ptr = heap.get();
		}
	}
	Elem* data() { return ptr; }
	const Elem* data() const { return ptr; }
};

template<typename T, class Tag, uint64_t W>
struct alignas(hn::MaxLanes(Tag()) * sizeof(T)) LaneTile_ {
	static_assert(W == 1 || W == 2, "LaneTile_ supports W == 1 or W == 2");
	static constexpr uint64_t VL = hn::MaxLanes(Tag());
	static constexpr uint64_t L = W * VL;
	T v[L];
};

template<std::floating_point T>
struct PathKernelParams_ {
	uint64_t d, length1, length2, do1, do2;
	T param;
};

template<class Fn>
FORCE_INLINE void run_parallel_for_(uint64_t count, int n_jobs, Fn&& fn) {
	if (count <= 1 || n_jobs == 1) fn(uint64_t{ 0 }, count);
	else spawn_batch_threads(count, n_jobs, std::forward<Fn>(fn));
}

template<std::floating_point T>
inline bool should_use_w2_(uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, int n_jobs) {
#if HWY_HAVE_SCALABLE
	(void)batch1; (void)batch2; (void)is_gram; (void)symmetric; (void)n_jobs;
	return false;
#else
	if constexpr (full_vec_lanes<T> <= 1) {
		(void)batch1; (void)batch2; (void)is_gram; (void)symmetric; (void)n_jobs;
		return false;
	}
	else {
		const uint64_t lane_batch = is_gram ? batch2 : batch1;
		const uint64_t l2 = 2 * full_vec_lanes<T>;
		if (lane_batch < l2 || (symmetric && batch2 < 2 * l2)) return false;
		const int threads = std::max(1, n_jobs > 0 ? n_jobs : static_cast<int>(get_max_threads()) + 1 + n_jobs);
		if (threads == 1) return true;
		const uint64_t col_groups = (lane_batch + l2 - 1) / l2;
		const uint64_t total_groups = is_gram ? (symmetric ? (batch1 * col_groups + batch1) / 2 : batch1 * col_groups) : col_groups;
		return total_groups >= static_cast<uint64_t>(threads);
	}
#endif
}

template<std::floating_point T, bool AllowW2, class Fn>
void dispatch_lane_tag_(
	uint64_t lane_batch, bool force_scalar, bool force_half, bool use_w2, Fn&& fn
) {
	(void)force_half;
	(void)use_w2;
	constexpr std::integral_constant<uint64_t, 1> w1{};
	if (lane_batch == 1 || force_scalar) {
		fn(hn::CappedTag<T, 1>{}, w1);
		return;
	}
	if constexpr (full_vec_lanes<T> > vec_batch_lanes<T>) {
		if (lane_batch <= vec_batch_lanes<T> || force_half) {
			fn(Simd<T>{}, w1);
			return;
		}
	}
#if !HWY_HAVE_SCALABLE
	if constexpr (AllowW2) {
		if (use_w2) {
			fn(FullSimd<T>{}, std::integral_constant<uint64_t, 2>{});
			return;
		}
	}
#endif
	fn(FullSimd<T>{}, w1);
}

template<typename T, class Tag, uint64_t W>
FORCE_INLINE void pack_row_lanes_(
	const T* base, LaneTile_<T, Tag, W>* dst, uint64_t b0, uint64_t valid,
	uint64_t batch_stride, uint64_t row_off, uint64_t len, T scale, bool zero_pad
) {
	constexpr uint64_t L = LaneTile_<T, Tag, W>::L;
	for (uint64_t l = 0; l < L; ++l) {
		if (zero_pad && l >= valid) {
			for (uint64_t j = 0; j < len; ++j) dst[j].v[l] = static_cast<T>(0);
		}
		else {
			const T* src = base + (b0 + (l < valid ? l : valid - 1)) * batch_stride + row_off;
			for (uint64_t j = 0; j < len; ++j) dst[j].v[l] = src[j] * scale;
		}
	}
}

template<typename T, class Tag>
FORCE_INLINE hn::Vec<Tag> rbf_exp_(Tag desc, hn::Vec<Tag> d2, hn::Vec<Tag> neg_inv_sigma) {
	const auto exp_lo = hn::Set(desc, static_cast<T>(sizeof(T) == 4 ? -105.0 : -1001.0));
	const auto arg = hn::Mul(d2, neg_inv_sigma);
	return hn::Exp(desc, hn::IfThenElse(hn::Lt(arg, exp_lo), exp_lo, arg));
}

//////////////////////////////////////////////////////////////////////////////////////////////
// Core unified lane-tiled PDE forward (W = 1 or 2) and backward (W = 1) column sweeps
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T, class Tag, uint64_t W, bool UnitInner, uint64_t ChunkIdx, class CellOp>
FORCE_INLINE void pde_fwd_chunk_step_(
	const LaneTile_<T, Tag, W>* RESTRICT prev, LaneTile_<T, Tag, W>* RESTRICT cur,
	LaneTile_<T, Tag, W>* RESTRICT A_buf, LaneTile_<T, Tag, W>* RESTRICT B_buf,
	uint64_t p, uint64_t base_i, uint64_t r_inner, bool reuse_ab, bool store_ab,
	hn::Vec<Tag> half, hn::Vec<Tag> twelfth, hn::Vec<Tag>& rw, hn::Vec<Tag>& piv,
	const CellOp& cell_op
) {
	const Tag desc;
	constexpr uint64_t off = ChunkIdx * hn::MaxLanes(Tag());
	hn::Vec<Tag> aw, bw;
	if (!reuse_ab) {
		const auto cw = cell_op.template eval<ChunkIdx>(p);
		bw = hn::Mul(hn::Mul(cw, cw), twelfth);
		aw = hn::MulAdd(cw, half, bw);
		if (store_ab) {
			hn::Store(aw, desc, A_buf[p].v + off);
			hn::Store(bw, desc, B_buf[p].v + off);
		}
	}
	else {
		aw = hn::Load(desc, A_buf[p].v + off);
		bw = hn::Load(desc, B_buf[p].v + off);
	}
	const uint64_t r_cnt = UnitInner ? 1 : r_inner;
	for (uint64_t u = 0; u < r_cnt; ++u) {
		const auto pn = hn::Load(desc, prev[base_i + u + 1].v + off);
		const auto wt = hn::MulAdd(hn::Add(piv, pn), aw, hn::Mul(piv, bw));
		rw = hn::Add(rw, hn::MulAdd(rw, aw, wt));
		hn::Store(hn::Add(pn, rw), desc, cur[base_i + u + 1].v + off);
		piv = pn;
	}
}

template<std::floating_point T, class Tag, uint64_t W, bool UnitInner, class CellOp>
FORCE_INLINE void pde_fwd_sweep_col_(
	const LaneTile_<T, Tag, W>* RESTRICT prev, LaneTile_<T, Tag, W>* RESTRICT cur,
	LaneTile_<T, Tag, W>* RESTRICT A_buf, LaneTile_<T, Tag, W>* RESTRICT B_buf,
	uint64_t n_inner, uint64_t r_inner, bool reuse_ab, bool store_ab, const CellOp& cell_op
) {
	const Tag desc;
	constexpr uint64_t VL = hn::MaxLanes(Tag());
	const auto half = hn::Set(desc, static_cast<T>(0.5));
	const auto twelfth = hn::Set(desc, static_cast<T>(1.0 / 12.0));
	const auto ones = hn::Set(desc, static_cast<T>(1));

	auto r0 = hn::Zero(desc), pi0 = ones;
	hn::Store(ones, desc, cur[0].v);
	auto r1 = hn::Zero(desc), pi1 = ones;
	if constexpr (W == 2) hn::Store(ones, desc, cur[0].v + VL);

	for (uint64_t p = 0; p < n_inner; ++p) {
		const uint64_t base_i = UnitInner ? p : p * r_inner;
		pde_fwd_chunk_step_<T, Tag, W, UnitInner, 0>(
			prev, cur, A_buf, B_buf, p, base_i, r_inner, reuse_ab, store_ab, half, twelfth, r0, pi0, cell_op);
		if constexpr (W == 2) {
			pde_fwd_chunk_step_<T, Tag, W, UnitInner, 1>(
				prev, cur, A_buf, B_buf, p, base_i, r_inner, reuse_ab, store_ab, half, twelfth, r1, pi1, cell_op);
		}
	}
}

template<std::floating_point T, class Tag, uint64_t W, class CellOp>
FORCE_INLINE void pde_fwd_sweep_(
	const LaneTile_<T, Tag, W>* RESTRICT prev, LaneTile_<T, Tag, W>* RESTRICT cur,
	LaneTile_<T, Tag, W>* RESTRICT A_buf, LaneTile_<T, Tag, W>* RESTRICT B_buf,
	uint64_t n_inner, uint64_t r_inner, bool reuse_ab, bool store_ab, const CellOp& cell_op
) {
	if (r_inner == 1)
		pde_fwd_sweep_col_<T, Tag, W, true>(prev, cur, A_buf, B_buf, n_inner, 1, reuse_ab, store_ab, cell_op);
	else
		pde_fwd_sweep_col_<T, Tag, W, false>(prev, cur, A_buf, B_buf, n_inner, r_inner, reuse_ab, store_ab, cell_op);
}

template<std::floating_point T, class Tag, bool HasExt, bool UnitInner, class CellOp>
FORCE_INLINE void pde_bwd_sweep_col_(
	const LaneTile_<T, Tag, 1>* RESTRICT Kn, LaneTile_<T, Tag, 1>* RESTRICT Kc,
	const LaneTile_<T, Tag, 1>* RESTRICT Eo, LaneTile_<T, Tag, 1>* RESTRICT En,
	const LaneTile_<T, Tag, 1>* RESTRICT k_prev, const LaneTile_<T, Tag, 1>* RESTRICT k_cur,
	const LaneTile_<T, Tag, 1>* RESTRICT d_ext, LaneTile_<T, Tag, 1>* RESTRICT Gb,
	LaneTile_<T, Tag, 1>* C_buf, uint64_t n_inner, uint64_t r_inner,
	bool first_subcol, bool cache_c, const CellOp& cell_op
) {
	const Tag desc;
	const auto half = hn::Set(desc, static_cast<T>(0.5));
	const auto twelfth = hn::Set(desc, static_cast<T>(1.0 / 12.0));
	const auto sixth = hn::Set(desc, static_cast<T>(1.0 / 6.0));

	const uint64_t last_idx = n_inner * (UnitInner ? 1 : r_inner);
	auto rw = hn::Load(desc, Eo[last_idx].v);
	if constexpr (HasExt) rw = hn::Add(rw, hn::Load(desc, d_ext[last_idx].v));
	auto gw = hn::Add(hn::Load(desc, Kn[last_idx].v), rw);
	hn::Store(gw, desc, Kc[last_idx].v);
	auto pendw = hn::Zero(desc);
	auto k10 = hn::Load(desc, k_prev[last_idx].v);

	for (uint64_t p_rev = n_inner; p_rev > 0; --p_rev) {
		const uint64_t p = p_rev - 1;
		const uint64_t base_i = UnitInner ? p : p * r_inner;
		const auto cw = first_subcol ? cell_op.template eval<0>(p) : hn::Load(desc, C_buf[p].v);
		if (first_subcol && cache_c) hn::Store(cw, desc, C_buf[p].v);

		const auto bw = hn::Mul(hn::Mul(cw, cw), twelfth);
		const auto aw = hn::MulAdd(cw, half, bw);
		const auto dbw = hn::Mul(cw, sixth);
		const auto daw = hn::Add(half, dbw);

		auto accw = hn::Zero(desc);
		for (uint64_t u_rev = UnitInner ? 1 : r_inner; u_rev > 0; --u_rev) {
			const uint64_t ui = base_i + u_rev - 1;
			const auto k00 = hn::Load(desc, k_prev[ui].v);
			const auto k01 = hn::Load(desc, k_cur[ui].v);
			const auto term = hn::MulAdd(hn::Add(k10, k01), daw, hn::Mul(k00, dbw));
			if constexpr (UnitInner) accw = hn::Mul(gw, term);
			else accw = hn::MulAdd(gw, term, accw);
			k10 = k00;

			auto r_base = hn::Add(rw, hn::Load(desc, Eo[ui].v));
			if constexpr (HasExt) r_base = hn::Add(r_base, hn::Load(desc, d_ext[ui].v));
			hn::Store(hn::MulAdd(aw, gw, pendw), desc, En[ui + 1].v);
			pendw = hn::Mul(bw, gw);
			rw = hn::MulAdd(aw, gw, r_base);
			gw = hn::Add(hn::Load(desc, Kn[ui].v), rw);
			hn::Store(gw, desc, Kc[ui].v);
		}
		if (first_subcol) hn::Store(accw, desc, Gb[p].v);
		else hn::Store(hn::Add(hn::Load(desc, Gb[p].v), accw), desc, Gb[p].v);
	}
	hn::Store(pendw, desc, En[0].v);
}

template<std::floating_point T, class Tag, bool HasExt, class CellOp>
FORCE_INLINE void pde_bwd_sweep_(
	const LaneTile_<T, Tag, 1>* RESTRICT Kn, LaneTile_<T, Tag, 1>* RESTRICT Kc,
	const LaneTile_<T, Tag, 1>* RESTRICT Eo, LaneTile_<T, Tag, 1>* RESTRICT En,
	const LaneTile_<T, Tag, 1>* RESTRICT k_prev, const LaneTile_<T, Tag, 1>* RESTRICT k_cur,
	const LaneTile_<T, Tag, 1>* RESTRICT d_ext, LaneTile_<T, Tag, 1>* RESTRICT Gb,
	LaneTile_<T, Tag, 1>* C_buf, uint64_t n_inner, uint64_t r_inner,
	bool first_subcol, bool cache_c, const CellOp& cell_op
) {
	if (r_inner == 1)
		pde_bwd_sweep_col_<T, Tag, HasExt, true>(Kn, Kc, Eo, En, k_prev, k_cur, d_ext, Gb, C_buf, n_inner, 1, first_subcol, cache_c, cell_op);
	else
		pde_bwd_sweep_col_<T, Tag, HasExt, false>(Kn, Kc, Eo, En, k_prev, k_cur, d_ext, Gb, C_buf, n_inner, r_inner, first_subcol, cache_c, cell_op);
}

//////////////////////////////////////////////////////////////////////////////////////////////
// Cell operators for Gram, Linear/ScaledLinear, and RBF static kernels
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T, class Tag, uint64_t W>
struct GramRowCellOp_ {
	const LaneTile_<T, Tag, W>* RESTRICT g_row;
	template<uint64_t ChunkIdx>
	FORCE_INLINE hn::Vec<Tag> eval(uint64_t q) const {
		return hn::Load(Tag{}, g_row[q].v + ChunkIdx * hn::MaxLanes(Tag()));
	}
};

template<std::floating_point T, class Tag, uint64_t W, bool SharedX, uint64_t D>
struct LinearCellOp_ {
	using Tile = LaneTile_<T, Tag, W>;
	static constexpr uint64_t VL = hn::MaxLanes(Tag());
	static constexpr bool use_cache = !HWY_HAVE_SCALABLE && (D == 2 || D == 3);

	const T* RESTRICT xs_s;
	const Tile* RESTRICT xs_v;
	const Tile* RESTRICT ys_q;
	uint64_t d;
#if !HWY_HAVE_SCALABLE
	[[maybe_unused]] hn::Vec<Tag> y_cache[use_cache ? W : 1][use_cache ? D : 1];
#endif

	FORCE_INLINE LinearCellOp_(const T* xs_s_, const Tile* xs_v_, const Tile* ys_q_, uint64_t d_)
		: xs_s(xs_s_), xs_v(xs_v_), ys_q(ys_q_), d(D ? D : d_) {
#if !HWY_HAVE_SCALABLE
		if constexpr (use_cache) {
			const Tag desc;
			for (uint64_t k = 0; k < D; ++k) {
				y_cache[0][k] = hn::Load(desc, ys_q[k].v);
				if constexpr (W == 2) y_cache[1][k] = hn::Load(desc, ys_q[k].v + VL);
			}
		}
#endif
	}

	template<uint64_t ChunkIdx>
	FORCE_INLINE hn::Vec<Tag> eval(uint64_t p) const {
		const Tag desc;
		constexpr uint64_t off = ChunkIdx * VL;
		const uint64_t dim = D ? D : d, base = p * dim;
		auto get_y = [&](uint64_t k) FORCE_INLINE_LAMBDA HWY_ATTR {
#if !HWY_HAVE_SCALABLE
			if constexpr (use_cache) return y_cache[ChunkIdx][k];
			else return hn::Load(desc, ys_q[k].v + off);
#else
			return hn::Load(desc, ys_q[k].v + off);
#endif
		};
		auto get_x = [&](uint64_t k) FORCE_INLINE_LAMBDA HWY_ATTR {
			if constexpr (SharedX) return hn::Set(desc, xs_s[base + k]);
			else return hn::Load(desc, xs_v[base + k].v + off);
		};
		if constexpr (D == 3)
			return hn::MulAdd(get_x(2), get_y(2), hn::MulAdd(get_x(1), get_y(1), hn::Mul(get_x(0), get_y(0))));
		else if constexpr (D == 2)
			return hn::MulAdd(get_x(1), get_y(1), hn::Mul(get_x(0), get_y(0)));
		else {
			auto c = hn::Mul(get_x(0), get_y(0));
			for (uint64_t k = 1; k < dim; ++k) c = hn::MulAdd(get_x(k), get_y(k), c);
			return c;
		}
	}
};

template<std::floating_point T, class Tag, uint64_t W, bool SharedX, class Fn>
FORCE_INLINE void dispatch_linear_cell_op_(
	const T* xs_s, const LaneTile_<T, Tag, W>* xs_v, const LaneTile_<T, Tag, W>* ys_q, uint64_t d, Fn&& fn
) {
	if (d == 3) fn(LinearCellOp_<T, Tag, W, SharedX, 3>(xs_s, xs_v, ys_q, 3));
	else if (d == 2) fn(LinearCellOp_<T, Tag, W, SharedX, 2>(xs_s, xs_v, ys_q, 2));
	else fn(LinearCellOp_<T, Tag, W, SharedX, 0>(xs_s, xs_v, ys_q, d));
}

template<std::floating_point T, class Tag, uint64_t W, bool SharedX, uint64_t ChunkIdx>
FORCE_INLINE hn::Vec<Tag> rbf_point_val_c_(
	const T* xs_s, const LaneTile_<T, Tag, W>* xs_v, const LaneTile_<T, Tag, W>* ys_q,
	uint64_t p, uint64_t d, hn::Vec<Tag> neg_inv_sigma
) {
	const Tag desc;
	constexpr uint64_t off = ChunkIdx * hn::MaxLanes(Tag());
	const uint64_t base = p * d;
	auto diff_k = [&](uint64_t k) FORCE_INLINE_LAMBDA HWY_ATTR {
		const auto xk = SharedX ? hn::Set(desc, xs_s[base + k]) : hn::Load(desc, xs_v[base + k].v + off);
		return hn::Sub(xk, hn::Load(desc, ys_q[k].v + off));
	};
	const auto d0 = diff_k(0);
	auto d2 = hn::Mul(d0, d0);
	for (uint64_t k = 1; k < d; ++k) {
		const auto dk = diff_k(k);
		d2 = hn::MulAdd(dk, dk, d2);
	}
	return rbf_exp_<T>(desc, d2, neg_inv_sigma);
}

template<std::floating_point T, class Tag, uint64_t W, bool SharedX>
struct RbfCellOp_ {
	using Tile = LaneTile_<T, Tag, W>;
	const T* xs_s;
	const Tile* xs_v;
	const Tile* ys_q;
	const Tile* Pc;
	Tile* Pn;
	uint64_t d;
	T neg_inv_sigma;
	T dyadic_frac;

	template<uint64_t ChunkIdx>
	FORCE_INLINE hn::Vec<Tag> eval(uint64_t p) const {
		const Tag desc;
		constexpr uint64_t off = ChunkIdx * hn::MaxLanes(Tag());
		const auto p11 = rbf_point_val_c_<T, Tag, W, SharedX, ChunkIdx>(xs_s, xs_v, ys_q, p + 1, d, hn::Set(desc, neg_inv_sigma));
		hn::Store(p11, desc, Pn[p + 1].v + off);
		const auto p10 = hn::Load(desc, Pc[p + 1].v + off);
		const auto p01 = hn::Load(desc, Pn[p].v + off);
		const auto p00 = hn::Load(desc, Pc[p].v + off);
		return hn::Mul(hn::Sub(hn::Sub(p11, p10), hn::Sub(p01, p00)), hn::Set(desc, dyadic_frac));
	}
};

template<std::floating_point T, class Tag>
struct RbfCachedCellOp_ {
	using Tile = LaneTile_<T, Tag, 1>;
	const Tile* RESTRICT Pc;
	const Tile* RESTRICT Pn;
	T dyadic_frac;

	template<uint64_t ChunkIdx>
	FORCE_INLINE hn::Vec<Tag> eval(uint64_t p) const {
		const Tag desc;
		const auto p11 = hn::Load(desc, Pn[p + 1].v), p10 = hn::Load(desc, Pc[p + 1].v);
		const auto p01 = hn::Load(desc, Pn[p].v), p00 = hn::Load(desc, Pc[p].v);
		return hn::Mul(hn::Sub(hn::Sub(p11, p10), hn::Sub(p01, p00)), hn::Set(desc, dyadic_frac));
	}
};

//////////////////////////////////////////////////////////////////////////////////////////////
// Existing gram-based sig_kernel_ and batch_sig_kernel_backprop_ (lane-tiled SIMD)
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T, class Tag, uint64_t W>
void sig_kernel_gram_tiled_(
	const T* gram, T* out, uint64_t batch_size, uint64_t length1, uint64_t length2,
	uint64_t do1, uint64_t do2, bool return_grid, int n_jobs
) {
	using Tile = LaneTile_<T, Tag, W>;
	constexpr uint64_t L = Tile::L, VL = hn::MaxLanes(Tag());
	const uint64_t n1 = length1 - 1, n2 = length2 - 1;
	const uint64_t r1 = 1ULL << do1, r2 = 1ULL << do2;
	const uint64_t dl1 = (n1 << do1) + 1, dl2 = (n2 << do2) + 1;
	const uint64_t gram_len = n1 * n2, grid_len = dl1 * dl2;
	const T s = static_cast<T>(1.0) / static_cast<T>(1ULL << (do1 + do2));

	run_parallel_for_((batch_size + L - 1) / L, n_jobs, [&](uint64_t g_begin, uint64_t g_end) HWY_ATTR {
		const Tag desc;
		KernelSmallBuf_<Tile, 16384> prev_buf(dl2), cur_buf(dl2);
		KernelSmallBuf_<Tile, 8192> g_row_buf(n2), A_buf(r1 > 1 ? n2 : 0), B_buf(r1 > 1 ? n2 : 0);
		Tile* prev = prev_buf.data(), *cur = cur_buf.data(), *g_row = g_row_buf.data();
		GramRowCellOp_<T, Tag, W> cell_op{ g_row };

		for (uint64_t g = g_begin; g < g_end; ++g) {
			const uint64_t b0 = g * L, valid = std::min<uint64_t>(L, batch_size - b0);
			const auto ones = hn::Set(desc, static_cast<T>(1));
			for (uint64_t j = 0; j < dl2; ++j) {
				hn::Store(ones, desc, prev[j].v);
				if constexpr (W == 2) hn::Store(ones, desc, prev[j].v + VL);
			}
			if (return_grid) {
				for (uint64_t l = 0; l < valid; ++l)
					std::fill_n(out + (b0 + l) * grid_len, dl2, static_cast<T>(1));
			}
			for (uint64_t p = 0; p < n1; ++p) {
				pack_row_lanes_(gram, g_row, b0, valid, gram_len, p * n2, n2, s, false);
				for (uint64_t t = 0; t < r1; ++t) {
					pde_fwd_sweep_<T, Tag, W>(prev, cur, A_buf.data(), B_buf.data(), n2, r2, t > 0, r1 > 1, cell_op);
					if (return_grid) {
						const uint64_t row_idx = p * r1 + t + 1;
						for (uint64_t l = 0; l < valid; ++l) {
							T* dst = out + (b0 + l) * grid_len + row_idx * dl2;
							for (uint64_t j = 0; j < dl2; ++j) dst[j] = cur[j].v[l];
						}
					}
					std::swap(prev, cur);
				}
			}
			if (!return_grid) {
				for (uint64_t l = 0; l < valid; ++l) out[b0 + l] = prev[dl2 - 1].v[l];
			}
		}
	});
}

template<std::floating_point T, class Tag>
void sig_kernel_backprop_gram_tiled_(
	const T* gram, T* out, const T* derivs, const T* k_grid, uint64_t batch_size,
	uint64_t length1, uint64_t length2, uint64_t do1, uint64_t do2, bool return_grid, int n_jobs
) {
	using Tile = LaneTile_<T, Tag, 1>;
	constexpr uint64_t L = Tile::L;
	const uint64_t n1 = length1 - 1, n2 = length2 - 1;
	const uint64_t r1 = 1ULL << do1, r2 = 1ULL << do2;
	const uint64_t dl1 = (n1 << do1) + 1, dl2 = (n2 << do2) + 1;
	const uint64_t gram_len = n1 * n2, grid_len = dl1 * dl2;
	const T s = static_cast<T>(1.0) / static_cast<T>(1ULL << (do1 + do2));

	run_parallel_for_((batch_size + L - 1) / L, n_jobs, [&](uint64_t g_begin, uint64_t g_end) HWY_ATTR {
		KernelSmallBuf_<Tile, 8192> kn_buf(dl2), kc_buf(dl2), eo_buf(dl2), en_buf(dl2);
		KernelSmallBuf_<Tile, 8192> kp_buf(dl2), kcur_buf(dl2), dext_buf(return_grid ? dl2 : 0);
		KernelSmallBuf_<Tile, 8192> g_row_buf(n2), gb_buf(n2);
		Tile* Kn = kn_buf.data(), *Kc = kc_buf.data(), *Eo = eo_buf.data(), *En = en_buf.data();
		Tile* k_prev = kp_buf.data(), *k_cur = kcur_buf.data();
		Tile* d_ext = return_grid ? dext_buf.data() : nullptr;
		Tile* g_row = g_row_buf.data(), *Gb = gb_buf.data();
		GramRowCellOp_<T, Tag, 1> cell_op{ g_row };

		for (uint64_t g = g_begin; g < g_end; ++g) {
			const uint64_t b0 = g * L, valid = std::min<uint64_t>(L, batch_size - b0);
			std::memset(Kn, 0, dl2 * sizeof(Tile));
			std::memset(Eo, 0, dl2 * sizeof(Tile));
			if (!return_grid) {
				for (uint64_t l = 0; l < valid; ++l) Eo[dl2 - 1].v[l] = derivs[b0 + l];
			}
			pack_row_lanes_(k_grid, k_cur, b0, valid, grid_len, (dl1 - 1) * dl2, dl2, static_cast<T>(1), false);

			for (uint64_t p_rev = n1; p_rev > 0; --p_rev) {
				const uint64_t p = p_rev - 1;
				pack_row_lanes_(gram, g_row, b0, valid, gram_len, p * n2, n2, s, false);
				for (uint64_t t_rev = r1; t_rev > 0; --t_rev) {
					const uint64_t t = t_rev - 1, row = p * r1 + t;
					const bool first_sub = (t == r1 - 1);
					pack_row_lanes_(k_grid, k_prev, b0, valid, grid_len, row * dl2, dl2, static_cast<T>(1), false);
					if (return_grid) {
						pack_row_lanes_(derivs, d_ext, b0, valid, grid_len, (row + 1) * dl2, dl2, static_cast<T>(1), true);
						pde_bwd_sweep_<T, Tag, true>(Kn, Kc, Eo, En, k_prev, k_cur, d_ext, Gb, g_row, n2, r2, first_sub, false, cell_op);
					}
					else {
						pde_bwd_sweep_<T, Tag, false>(Kn, Kc, Eo, En, k_prev, k_cur, nullptr, Gb, g_row, n2, r2, first_sub, false, cell_op);
					}
					std::swap(Kn, Kc);
					std::swap(Eo, En);
					std::swap(k_prev, k_cur);
				}
				for (uint64_t l = 0; l < valid; ++l) {
					T* dst = out + (b0 + l) * gram_len + p * n2;
					for (uint64_t q = 0; q < n2; ++q) dst[q] = Gb[q].v[l] * s;
				}
			}
		}
	});
}

template<std::floating_point T>
void sig_kernel_(
	const T* gram, T* out, uint64_t batch_size, uint64_t dimension,
	uint64_t length1, uint64_t length2, uint64_t do1, uint64_t do2, bool return_grid, int n_jobs
) {
	if (dimension == 0) throw std::invalid_argument("signature kernel received path of dimension 0");
	validate_sig_kernel_dims_(length1, length2, do1, do2);
	if (batch_size == 0) return;
	const uint64_t dl1 = ((length1 - 1) << do1) + 1, dl2 = ((length2 - 1) << do2) + 1;
	if (!gram || length1 == 1 || length2 == 1) {
		std::fill_n(out, batch_size * (return_grid ? dl1 * dl2 : 1), static_cast<T>(1));
		return;
	}
	const bool use_w2 = should_use_w2_<T>(batch_size, batch_size, false, false, n_jobs);
	dispatch_lane_tag_<T, true>(batch_size, false, false, use_w2, [&](auto tag, auto w_c) HWY_ATTR {
		sig_kernel_gram_tiled_<T, decltype(tag), decltype(w_c)::value>(
			gram, out, batch_size, length1, length2, do1, do2, return_grid, n_jobs);
	});
}

template<std::floating_point T>
void batch_sig_kernel_backprop_(
	const T* gram, T* out, const T* derivs, const T* k_grid,
	uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2,
	uint64_t do1, uint64_t do2, bool return_grid, int n_jobs
) {
	if (dimension == 0) throw std::invalid_argument("signature kernel received path of dimension 0");
	validate_sig_kernel_dims_(length1, length2, do1, do2);
	if (batch_size == 0) return;
	const uint64_t gram_len = (length1 - 1) * (length2 - 1);
	if (!gram || gram_len == 0) {
		std::fill_n(out, batch_size * gram_len, static_cast<T>(0));
		return;
	}
	dispatch_lane_tag_<T, false>(batch_size, false, false, false, [&](auto tag, auto) HWY_ATTR {
		sig_kernel_backprop_gram_tiled_<T, decltype(tag)>(
			gram, out, derivs, k_grid, batch_size, length1, length2, do1, do2, return_grid, n_jobs);
	});
}

//////////////////////////////////////////////////////////////////////////////////////////////
// Path packing, unified gradient accumulation & workspaces
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T, class Tag, uint64_t W>
FORCE_INLINE void pack_path_lanes_(
	const T* paths, LaneTile_<T, Tag, W>* dst, uint64_t b0, uint64_t valid,
	uint64_t length, uint64_t d, bool is_rbf, T scale
) {
	constexpr uint64_t L = LaneTile_<T, Tag, W>::L;
	const uint64_t path_stride = length * d, rows = is_rbf ? length : (length - 1);
	for (uint64_t l = 0; l < L; ++l) {
		const T* src = paths + (b0 + (l < valid ? l : valid - 1)) * path_stride;
		for (uint64_t p = 0; p < rows; ++p) {
			const T* p0 = src + p * d;
			if (!is_rbf) for (uint64_t k = 0; k < d; ++k) dst[p * d + k].v[l] = (p0[d + k] - p0[k]) * scale;
			else for (uint64_t k = 0; k < d; ++k) dst[p * d + k].v[l] = p0[k];
		}
	}
}

template<std::floating_point T>
FORCE_INLINE void pack_single_path_(const T* path, T* dst, uint64_t length, uint64_t d, bool is_rbf) {
	if (!is_rbf) {
		for (uint64_t p = 0, n = length - 1; p < n; ++p) {
			const T* p0 = path + p * d;
			for (uint64_t k = 0; k < d; ++k) dst[p * d + k] = p0[d + k] - p0[k];
		}
	}
	else std::memcpy(dst, path, length * d * sizeof(T));
}

template<std::floating_point T, class Tag, uint64_t W>
std::unique_ptr<LaneTile_<T, Tag, W>[]> pack_gram_y_tiles_(
	const T* path2, uint64_t batch2, uint64_t length2, uint64_t d,
	bool is_rbf, T scale_s, uint64_t& num_col_tiles, uint64_t& y_tile_elems
) {
	using Tile = LaneTile_<T, Tag, W>;
	constexpr uint64_t L = Tile::L;
	num_col_tiles = (batch2 + L - 1) / L;
	y_tile_elems = (is_rbf ? length2 : (length2 - 1)) * d;
	std::unique_ptr<Tile[]> y_tiles(new Tile[num_col_tiles * y_tile_elems]);
	for (uint64_t cg = 0; cg < num_col_tiles; ++cg) {
		const uint64_t b0 = cg * L;
		pack_path_lanes_<T, Tag, W>(path2, y_tiles.get() + cg * y_tile_elems, b0,
			std::min<uint64_t>(L, batch2 - b0), length2, d, is_rbf, scale_s);
	}
	return y_tiles;
}

template<std::floating_point T, class Tag, bool SharedX, bool IsRbf, bool CalcX, bool CalcY, uint64_t K>
FORCE_INLINE void accum_xy_k_(
	const LaneTile_<T, Tag, 1>* RESTRICT W_col, const LaneTile_<T, Tag, 1>* RESTRICT P_col,
	const T* RESTRICT xs_s, const LaneTile_<T, Tag, 1>* RESTRICT xs_v,
	const LaneTile_<T, Tag, 1>* RESTRICT yq,
	LaneTile_<T, Tag, 1>* RESTRICT xbar, LaneTile_<T, Tag, 1>* RESTRICT ybar_q,
	uint64_t rows, uint64_t d, uint64_t k, T two_inv_sigma
) {
	(void)P_col;
	const Tag desc;
	[[maybe_unused]] const auto two_is = hn::Set(desc, two_inv_sigma);
	auto load_x = [&](uint64_t xoff, uint64_t j) FORCE_INLINE_LAMBDA HWY_ATTR {
		if constexpr (SharedX) return hn::Set(desc, xs_s[xoff + j]);
		else return hn::Load(desc, xs_v[xoff + j].v);
	};
	auto step_j = [&](uint64_t xoff, uint64_t j, auto wt, auto yj, auto& ybj) FORCE_INLINE_LAMBDA HWY_ATTR {
		(void)yj;
		(void)ybj;
		if constexpr (IsRbf) {
			const auto vj = hn::Mul(wt, hn::Sub(yj, load_x(xoff, j)));
			if constexpr (CalcX) hn::Store(hn::Add(hn::Load(desc, xbar[xoff + j].v), vj), desc, xbar[xoff + j].v);
			if constexpr (CalcY) ybj = hn::Sub(ybj, vj);
		}
		else {
			if constexpr (CalcX) hn::Store(hn::MulAdd(wt, yj, hn::Load(desc, xbar[xoff + j].v)), desc, xbar[xoff + j].v);
			if constexpr (CalcY) ybj = hn::MulAdd(wt, load_x(xoff, j), ybj);
		}
	};
#if HWY_HAVE_SCALABLE
	const auto y0 = (CalcX || IsRbf) ? hn::Load(desc, yq[k].v) : hn::Zero(desc);
	auto yb0 = hn::Zero(desc);
	for (uint64_t p = 0; p < rows; ++p) {
		auto wt = hn::Load(desc, W_col[p].v);
		if constexpr (IsRbf) wt = hn::Mul(two_is, hn::Mul(wt, hn::Load(desc, P_col[p].v)));
		step_j(p * d + k, 0, wt, y0, yb0);
	}
	if constexpr (CalcY) hn::Store(yb0, desc, ybar_q[k].v);
#else
	hn::Vec<Tag> y[K], yb[K];
	for (uint64_t j = 0; j < K; ++j) {
		y[j] = (CalcX || IsRbf) ? hn::Load(desc, yq[k + j].v) : hn::Zero(desc);
		yb[j] = hn::Zero(desc);
	}
	for (uint64_t p = 0; p < rows; ++p) {
		auto wt = hn::Load(desc, W_col[p].v);
		if constexpr (IsRbf) wt = hn::Mul(two_is, hn::Mul(wt, hn::Load(desc, P_col[p].v)));
		const uint64_t xoff = p * d + k;
		for (uint64_t j = 0; j < K; ++j) step_j(xoff, j, wt, y[j], yb[j]);
	}
	if constexpr (CalcY) {
		for (uint64_t j = 0; j < K; ++j) hn::Store(yb[j], desc, ybar_q[k + j].v);
	}
#endif
}

template<std::floating_point T, class Tag, bool SharedX, bool IsRbf>
FORCE_INLINE void accum_xy_(
	const LaneTile_<T, Tag, 1>* RESTRICT W_col, const LaneTile_<T, Tag, 1>* RESTRICT P_col,
	const T* RESTRICT xs_s, const LaneTile_<T, Tag, 1>* RESTRICT xs_v,
	const LaneTile_<T, Tag, 1>* RESTRICT yq,
	LaneTile_<T, Tag, 1>* RESTRICT xbar, LaneTile_<T, Tag, 1>* RESTRICT ybar_q,
	uint64_t rows, uint64_t d, T two_inv_sigma, bool calc_x, bool calc_y
) {
	auto run = [&](auto cx, auto cy) FORCE_INLINE_LAMBDA HWY_ATTR {
		constexpr bool CX = decltype(cx)::value, CY = decltype(cy)::value;
		constexpr uint64_t KM = HWY_HAVE_SCALABLE ? 1 : (IsRbf ? 3 : 4);
		uint64_t k = 0;
		for (; k + KM <= d; k += KM)
			accum_xy_k_<T, Tag, SharedX, IsRbf, CX, CY, KM>(W_col, P_col, xs_s, xs_v, yq, xbar, ybar_q, rows, d, k, two_inv_sigma);
		if constexpr (KM >= 4) {
			if (k + 3 == d) {
				accum_xy_k_<T, Tag, SharedX, IsRbf, CX, CY, 3>(W_col, P_col, xs_s, xs_v, yq, xbar, ybar_q, rows, d, k, two_inv_sigma);
				return;
			}
		}
		if constexpr (KM >= 3) {
			if (k + 2 == d) {
				accum_xy_k_<T, Tag, SharedX, IsRbf, CX, CY, 2>(W_col, P_col, xs_s, xs_v, yq, xbar, ybar_q, rows, d, k, two_inv_sigma);
				return;
			}
		}
		if constexpr (KM >= 2) {
			if (k < d)
				accum_xy_k_<T, Tag, SharedX, IsRbf, CX, CY, 1>(W_col, P_col, xs_s, xs_v, yq, xbar, ybar_q, rows, d, k, two_inv_sigma);
		}
	};
	if (calc_x && calc_y) run(std::true_type{}, std::true_type{});
	else if (calc_x) run(std::true_type{}, std::false_type{});
	else if (calc_y) run(std::false_type{}, std::true_type{});
}

template<typename Tile>
struct FwdBufs_ {
	Tile *prev, *cur, *A, *B, *Pc, *Pn, *K_out, *P_out;
};

template<typename Tile>
struct FwdWorkspace_ {
	KernelSmallBuf_<Tile, 16384> prev, cur;
	KernelSmallBuf_<Tile, 8192> A, B, Pc, Pn;
	FwdWorkspace_(uint64_t dl1, uint64_t n1, uint64_t length1, bool need_ab, bool need_p)
		: prev(dl1), cur(dl1), A(need_ab ? n1 : 0), B(need_ab ? n1 : 0),
		  Pc(need_p ? length1 : 0), Pn(need_p ? length1 : 0) {}
	FwdBufs_<Tile> bufs() { return { prev.data(), cur.data(), A.data(), B.data(), Pc.data(), Pn.data(), nullptr, nullptr }; }
};

template<typename Tile>
struct BwdWorkspace_ {
	KernelSmallBuf_<Tile, 8192> A, B, Kn, Kc, Eo, En, Gb, C, Pbc, Pbn;
	KernelSmallBuf_<Tile, 16384> xbar;
	KernelSmallBuf_<Tile, 4096> ybar_q;
	std::unique_ptr<Tile[]> K, P;
	BwdWorkspace_(
		uint64_t dl1, uint64_t dl2, uint64_t n1, uint64_t length1, uint64_t length2,
		uint64_t x_rows, uint64_t d, bool need_ab, bool is_rbf, bool calc_x, bool calc_y
	)
		: A(need_ab ? n1 : 0), B(need_ab ? n1 : 0),
		  Kn(dl1), Kc(dl1), Eo(dl1), En(dl1), Gb(n1), C(need_ab ? n1 : 0),
		  Pbc(is_rbf ? length1 : 0), Pbn(is_rbf ? length1 : 0),
		  xbar(calc_x ? x_rows * d : 0), ybar_q(calc_y ? d : 0),
		  K(new Tile[dl1 * dl2]), P(is_rbf ? new Tile[length1 * length2] : nullptr) {}
	FwdBufs_<Tile> fwd_bufs() { return { nullptr, nullptr, A.data(), B.data(), nullptr, nullptr, K.get(), P.get() }; }
};

//////////////////////////////////////////////////////////////////////////////////////////////
// Fused path-to-kernel tile forward & backward engines
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T, class Tag, uint64_t W, bool SharedX, bool IsRbf>
void run_path_tile_fwd_(
	const T* xs_s, const LaneTile_<T, Tag, W>* xs_v, const LaneTile_<T, Tag, W>* ys_v,
	FwdBufs_<LaneTile_<T, Tag, W>> bufs, const PathKernelParams_<T>& kp, LaneTile_<T, Tag, W>& final_out
) {
	using Tile = LaneTile_<T, Tag, W>;
	const Tag desc;
	constexpr uint64_t VL = hn::MaxLanes(Tag());
	const uint64_t n1 = kp.length1 - 1, n2 = kp.length2 - 1;
	const uint64_t r1 = 1ULL << kp.do1, r2 = 1ULL << kp.do2;
	const uint64_t dl1 = (n1 << kp.do1) + 1;
	const T s = static_cast<T>(1.0) / static_cast<T>(1ULL << (kp.do1 + kp.do2));
	const T neg_inv_sigma = -kp.param;

	const auto ones = hn::Set(desc, static_cast<T>(1));
	Tile* init_col = bufs.K_out ? bufs.K_out : bufs.prev;
	for (uint64_t i = 0; i < dl1; ++i) {
		hn::Store(ones, desc, init_col[i].v);
		if constexpr (W == 2) hn::Store(ones, desc, init_col[i].v + VL);
	}

	if constexpr (IsRbf) {
		const auto nis = hn::Set(desc, neg_inv_sigma);
		Tile* p0_dst = bufs.P_out ? bufs.P_out : bufs.Pc;
		for (uint64_t p = 0; p < kp.length1; ++p) {
			hn::Store(rbf_point_val_c_<T, Tag, W, SharedX, 0>(xs_s, xs_v, ys_v, p, kp.d, nis), desc, p0_dst[p].v);
			if constexpr (W == 2)
				hn::Store(rbf_point_val_c_<T, Tag, W, SharedX, 1>(xs_s, xs_v, ys_v, p, kp.d, nis), desc, p0_dst[p].v + VL);
		}
	}

	uint64_t col_idx = 0;
	auto run_subcols = [&](const auto& cell_op) FORCE_INLINE_LAMBDA HWY_ATTR {
		for (uint64_t t = 0; t < r2; ++t) {
			const Tile* col_prev = bufs.K_out ? (bufs.K_out + col_idx * dl1) : bufs.prev;
			Tile* col_cur = bufs.K_out ? (bufs.K_out + (col_idx + 1) * dl1) : bufs.cur;
			pde_fwd_sweep_<T, Tag, W>(col_prev, col_cur, bufs.A, bufs.B, n1, r1, t > 0, r2 > 1, cell_op);
			++col_idx;
			if (!bufs.K_out) std::swap(bufs.prev, bufs.cur);
		}
	};

	for (uint64_t q = 0; q < n2; ++q) {
		if constexpr (IsRbf) {
			Tile* pc_cur = bufs.P_out ? (bufs.P_out + q * kp.length1) : bufs.Pc;
			Tile* pn_cur = bufs.P_out ? (bufs.P_out + (q + 1) * kp.length1) : bufs.Pn;
			const Tile* yq1 = ys_v + (q + 1) * kp.d;
			const auto nis = hn::Set(desc, neg_inv_sigma);
			hn::Store(rbf_point_val_c_<T, Tag, W, SharedX, 0>(xs_s, xs_v, yq1, 0, kp.d, nis), desc, pn_cur[0].v);
			if constexpr (W == 2)
				hn::Store(rbf_point_val_c_<T, Tag, W, SharedX, 1>(xs_s, xs_v, yq1, 0, kp.d, nis), desc, pn_cur[0].v + VL);
			run_subcols(RbfCellOp_<T, Tag, W, SharedX>{ xs_s, xs_v, yq1, pc_cur, pn_cur, kp.d, neg_inv_sigma, s });
			if (!bufs.P_out) std::swap(bufs.Pc, bufs.Pn);
		}
		else {
			dispatch_linear_cell_op_<T, Tag, W, SharedX>(xs_s, xs_v, ys_v + q * kp.d, kp.d, run_subcols);
		}
	}
	final_out = (bufs.K_out ? (bufs.K_out + col_idx * dl1) : bufs.prev)[dl1 - 1];
}

template<std::floating_point T, class Tag, bool SharedX, bool IsRbf>
void run_path_tile_bwd_(
	const T* xs_s, const LaneTile_<T, Tag, 1>* xs_v, const LaneTile_<T, Tag, 1>* ys_v,
	BwdWorkspace_<LaneTile_<T, Tag, 1>>& ws, const LaneTile_<T, Tag, 1>& init_w,
	T* grad1_base, T* grad2_base, uint64_t b0, uint64_t valid, uint64_t a_row,
	bool symmetric, const T* derivs, uint64_t batch2, const PathKernelParams_<T>& kp
) {
	using Tile = LaneTile_<T, Tag, 1>;
	const Tag desc;
	const uint64_t d = kp.d, n1 = kp.length1 - 1, n2 = kp.length2 - 1;
	const uint64_t r1 = 1ULL << kp.do1, r2 = 1ULL << kp.do2;
	const uint64_t dl1 = (n1 << kp.do1) + 1;
	const T s = static_cast<T>(1.0) / static_cast<T>(1ULL << (kp.do1 + kp.do2));
	const T scale_s = kp.param * s, two_is = static_cast<T>(2.0) * kp.param;
	const uint64_t x_rows = IsRbf ? kp.length1 : n1;
	const uint64_t path1_stride = kp.length1 * d, path2_stride = kp.length2 * d;

	const Tile* K = ws.K.get(), *P_in = ws.P.get();
	Tile* Kn = ws.Kn.data(), *Kc = ws.Kc.data(), *Eo = ws.Eo.data(), *En = ws.En.data();
	Tile* Gb = ws.Gb.data(), *C_buf = ws.C.data();
	Tile* Pbar_c = ws.Pbc.data(), *Pbar_n = ws.Pbn.data();
	Tile* xbar = ws.xbar.data(), *ybar_q = ws.ybar_q.data();

	const bool calc_x = (grad1_base != nullptr) || (symmetric && grad2_base != nullptr);
	const bool calc_y = (grad2_base != nullptr) || (symmetric && grad1_base != nullptr);
	if (calc_x) std::memset(xbar, 0, x_rows * d * sizeof(Tile));
	std::memset(Kn, 0, dl1 * sizeof(Tile));
	std::memset(Eo, 0, dl1 * sizeof(Tile));
	Eo[dl1 - 1] = init_w;

	auto run_bwd_subcols = [&](uint64_t q, const auto& cell_op) FORCE_INLINE_LAMBDA HWY_ATTR {
		for (uint64_t t_rev = r2; t_rev > 0; --t_rev) {
			const uint64_t t = t_rev - 1, col = q * r2 + t;
			pde_bwd_sweep_<T, Tag, false>(
				Kn, Kc, Eo, En, K + col * dl1, K + (col + 1) * dl1, nullptr,
				Gb, C_buf, n1, r1, t == r2 - 1, r2 > 1, cell_op);
			std::swap(Kn, Kc);
			std::swap(Eo, En);
		}
	};

	auto add_grad = [&](T* base, uint64_t row, uint64_t k, T val) FORCE_INLINE_LAMBDA {
		if constexpr (IsRbf) base[row * d + k] += val;
		else { base[(row + 1) * d + k] += val; base[row * d + k] -= val; }
	};
	auto scatter_y_col = [&](uint64_t q_idx) HWY_ATTR {
		if (!calc_y) return;
		const T sc = IsRbf ? static_cast<T>(1) : scale_s;
		for (uint64_t l = 0; l < valid; ++l) {
			const uint64_t b = b0 + l;
			if (symmetric && b < a_row) continue;
			const T d_ab = symmetric ? derivs[a_row * batch2 + b] : static_cast<T>(1);
			if (grad2_base) {
				for (uint64_t k = 0; k < d; ++k)
					add_grad(grad2_base + b * path2_stride, q_idx, k, ybar_q[k].v[l] * sc * d_ab);
			}
			if (symmetric && b != a_row && grad1_base) {
				const T mult = sc * derivs[b * batch2 + a_row];
				for (uint64_t k = 0; k < d; ++k)
					add_grad(grad1_base + b * path1_stride, q_idx, k, ybar_q[k].v[l] * mult);
			}
		}
	};
	auto do_rbf_points = [&](uint64_t q_pt, const Tile* Pb_col) HWY_ATTR {
		accum_xy_<T, Tag, SharedX, true>(Pb_col, P_in + q_pt * kp.length1, xs_s, xs_v, ys_v + q_pt * d, xbar, ybar_q, kp.length1, d, two_is, calc_x, calc_y);
		scatter_y_col(q_pt);
	};

	if constexpr (IsRbf) std::memset(Pbar_n, 0, kp.length1 * sizeof(Tile));

	for (uint64_t q_rev = n2; q_rev > 0; --q_rev) {
		const uint64_t q = q_rev - 1;
		if constexpr (IsRbf) {
			run_bwd_subcols(q, RbfCachedCellOp_<T, Tag>{ P_in + q * kp.length1, P_in + (q + 1) * kp.length1, s });
			std::memset(Pbar_c, 0, kp.length1 * sizeof(Tile));
			const auto sv = hn::Set(desc, s);
			for (uint64_t p = 0; p < n1; ++p) {
				const auto g = hn::Mul(hn::Load(desc, Gb[p].v), sv);
				hn::Store(hn::Add(hn::Load(desc, Pbar_n[p + 1].v), g), desc, Pbar_n[p + 1].v);
				hn::Store(hn::Sub(hn::Load(desc, Pbar_n[p].v), g), desc, Pbar_n[p].v);
				hn::Store(hn::Sub(hn::Load(desc, Pbar_c[p + 1].v), g), desc, Pbar_c[p + 1].v);
				hn::Store(hn::Add(hn::Load(desc, Pbar_c[p].v), g), desc, Pbar_c[p].v);
			}
			do_rbf_points(q + 1, Pbar_n);
			std::swap(Pbar_c, Pbar_n);
		}
		else {
			const Tile* yq = ys_v + q * d;
			dispatch_linear_cell_op_<T, Tag, 1, SharedX>(xs_s, xs_v, yq, d, [&](const auto& op) HWY_ATTR {
				run_bwd_subcols(q, op);
			});
			accum_xy_<T, Tag, SharedX, false>(Gb, nullptr, xs_s, xs_v, yq, xbar, ybar_q, n1, d, static_cast<T>(0), calc_x, calc_y);
			scatter_y_col(q);
		}
	}
	if constexpr (IsRbf) {
		if (n2 >= 1) do_rbf_points(0, Pbar_n);
	}

	if (!calc_x) return;
	if constexpr (!SharedX) {
		for (uint64_t l = 0; l < valid; ++l) {
			T* g1 = grad1_base + (b0 + l) * path1_stride;
			for (uint64_t p = 0; p < x_rows; ++p)
				for (uint64_t k = 0; k < d; ++k) add_grad(g1, p, k, xbar[p * d + k].v[l]);
		}
	}
	else {
		T* g1_a = grad1_base ? (grad1_base + a_row * path1_stride) : nullptr;
		T* g2_a = (symmetric && grad2_base) ? (grad2_base + a_row * path2_stride) : nullptr;
		for (uint64_t p = 0; p < x_rows; ++p) {
			for (uint64_t k = 0; k < d; ++k) {
				const Tile& xpk = xbar[p * d + k];
				T sum1 = static_cast<T>(0), sum2 = static_cast<T>(0);
				for (uint64_t l = 0; l < valid; ++l) {
					const uint64_t b = b0 + l;
					if (symmetric && b < a_row) continue;
					if (g1_a) sum1 += (symmetric ? derivs[a_row * batch2 + b] : static_cast<T>(1)) * xpk.v[l];
					if (g2_a && b != a_row) sum2 += derivs[b * batch2 + a_row] * xpk.v[l];
				}
				if (g1_a) add_grad(g1_a, p, k, sum1);
				if (g2_a) add_grad(g2_a, p, k, sum2);
			}
		}
	}
}

//////////////////////////////////////////////////////////////////////////////////////////////
// Top-level drivers and entry points for sig_kernel_paths_ and sig_kernel_paths_backprop_
//////////////////////////////////////////////////////////////////////////////////////////////

struct GramTileTask_ { uint64_t a, cg; };

inline std::vector<GramTileTask_> build_gram_tasks_(uint64_t batch1, uint64_t num_col_tiles, uint64_t L, bool symmetric) {
	std::vector<GramTileTask_> tasks;
	tasks.reserve(symmetric ? (batch1 * num_col_tiles + batch1) / 2 : batch1 * num_col_tiles);
	for (uint64_t a = 0; a < batch1; ++a)
		for (uint64_t cg = symmetric ? (a / L) : 0; cg < num_col_tiles; ++cg) tasks.push_back({ a, cg });
	return tasks;
}

template<std::floating_point T>
inline bool normalize_path_kernel_axes_(
	const T*& path1, const T*& path2, T*& grad1, T*& grad2,
	uint64_t& batch1, uint64_t& batch2, bool is_gram, bool& symmetric, PathKernelParams_<T>& kp
) {
	if (symmetric && (!is_gram || batch1 != batch2 || kp.length1 != kp.length2 || kp.do1 != kp.do2))
		symmetric = false;
	const uint64_t dl1 = ((kp.length1 - 1) << kp.do1) + 1;
	const uint64_t dl2 = ((kp.length2 - 1) << kp.do2) + 1;
	if (!is_gram && dl1 > dl2) {
		std::swap(path1, path2); std::swap(grad1, grad2);
		std::swap(kp.length1, kp.length2); std::swap(kp.do1, kp.do2);
		return false;
	}
	if (is_gram && !symmetric && batch2 < full_vec_lanes<T> && batch1 > batch2) {
		std::swap(path1, path2); std::swap(grad1, grad2); std::swap(batch1, batch2);
		std::swap(kp.length1, kp.length2); std::swap(kp.do1, kp.do2);
		return true;
	}
	return false;
}

template<std::floating_point T, class Tag, uint64_t W, bool IsRbf, class Fn>
FORCE_INLINE void for_each_pair_group_(
	uint64_t g_begin, uint64_t g_end, const T* path1, const T* path2,
	uint64_t batch1, const PathKernelParams_<T>& kp, T scale_s, Fn&& fn
) {
	using Tile = LaneTile_<T, Tag, W>;
	constexpr uint64_t L = Tile::L;
	const uint64_t x_rows = IsRbf ? kp.length1 : (kp.length1 - 1);
	const uint64_t y_rows = IsRbf ? kp.length2 : (kp.length2 - 1);
	KernelSmallBuf_<Tile, 16384> xs_buf(x_rows * kp.d), ys_buf(y_rows * kp.d);
	for (uint64_t g = g_begin; g < g_end; ++g) {
		const uint64_t b0 = g * L, valid = std::min<uint64_t>(L, batch1 - b0);
		pack_path_lanes_<T, Tag, W>(path1, xs_buf.data(), b0, valid, kp.length1, kp.d, IsRbf, static_cast<T>(1));
		pack_path_lanes_<T, Tag, W>(path2, ys_buf.data(), b0, valid, kp.length2, kp.d, IsRbf, scale_s);
		fn(b0, valid, xs_buf.data(), ys_buf.data());
	}
}

template<std::floating_point T, class Tag, uint64_t W, bool IsRbf, class Fn>
FORCE_INLINE void for_each_gram_task_(
	const std::vector<GramTileTask_>& tasks, uint64_t t_begin, uint64_t t_end,
	const T* path1, const LaneTile_<T, Tag, W>* y_tiles, uint64_t y_tile_elems,
	uint64_t batch2, const PathKernelParams_<T>& kp, Fn&& fn
) {
	constexpr uint64_t L = LaneTile_<T, Tag, W>::L;
	KernelSmallBuf_<T, 8192> xs_buf((IsRbf ? kp.length1 : (kp.length1 - 1)) * kp.d);
	uint64_t cached_a = UINT64_MAX;
	for (uint64_t ti = t_begin; ti < t_end; ++ti) {
		const uint64_t a = tasks[ti].a, cg = tasks[ti].cg;
		if (a != cached_a) {
			pack_single_path_(path1 + a * kp.length1 * kp.d, xs_buf.data(), kp.length1, kp.d, IsRbf);
			cached_a = a;
		}
		const uint64_t b0 = cg * L, valid = std::min<uint64_t>(L, batch2 - b0);
		fn(a, b0, valid, xs_buf.data(), y_tiles + cg * y_tile_elems);
	}
}

template<std::floating_point T, class Tag, uint64_t W, bool IsRbf>
void run_sig_kernel_paths_fwd_impl_(
	const T* path1, const T* path2, T* out,
	uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, bool transposed_out,
	const PathKernelParams_<T>& kp, int n_jobs
) {
	using Tile = LaneTile_<T, Tag, W>;
	constexpr uint64_t L = Tile::L;
	const uint64_t n1 = kp.length1 - 1, dl1 = (n1 << kp.do1) + 1;
	const T scale_s = kp.param / static_cast<T>(1ULL << (kp.do1 + kp.do2));

	if (!is_gram) {
		run_parallel_for_((batch1 + L - 1) / L, n_jobs, [&](uint64_t g_begin, uint64_t g_end) HWY_ATTR {
			FwdWorkspace_<Tile> ws(dl1, n1, kp.length1, kp.do2 > 0, IsRbf);
			for_each_pair_group_<T, Tag, W, IsRbf>(g_begin, g_end, path1, path2, batch1, kp, scale_s,
				[&](uint64_t b0, uint64_t valid, const Tile* xs, const Tile* ys) HWY_ATTR {
					Tile res;
					run_path_tile_fwd_<T, Tag, W, false, IsRbf>(nullptr, xs, ys, ws.bufs(), kp, res);
					for (uint64_t l = 0; l < valid; ++l) out[b0 + l] = res.v[l];
				});
		});
		return;
	}

	uint64_t num_col_tiles = 0, y_tile_elems = 0;
	auto y_tiles = pack_gram_y_tiles_<T, Tag, W>(path2, batch2, kp.length2, kp.d, IsRbf, scale_s, num_col_tiles, y_tile_elems);
	auto tasks = build_gram_tasks_(batch1, num_col_tiles, L, symmetric);
	run_parallel_for_(tasks.size(), n_jobs, [&](uint64_t t_begin, uint64_t t_end) HWY_ATTR {
		FwdWorkspace_<Tile> ws(dl1, n1, kp.length1, kp.do2 > 0, IsRbf);
		for_each_gram_task_<T, Tag, W, IsRbf>(tasks, t_begin, t_end, path1, y_tiles.get(), y_tile_elems, batch2, kp,
			[&](uint64_t a, uint64_t b0, uint64_t valid, const T* xs, const Tile* ys) HWY_ATTR {
				Tile res;
				run_path_tile_fwd_<T, Tag, W, true, IsRbf>(xs, nullptr, ys, ws.bufs(), kp, res);
				for (uint64_t l = 0; l < valid; ++l) {
					const uint64_t b = b0 + l;
					if (symmetric && b < a) continue;
					if (transposed_out) out[b * batch1 + a] = res.v[l];
					else {
						out[a * batch2 + b] = res.v[l];
						if (symmetric && b != a) out[b * batch2 + a] = res.v[l];
					}
				}
			});
	});
}

template<std::floating_point T, class Tag, bool IsRbf>
void run_sig_kernel_paths_bwd_impl_(
	const T* path1, const T* path2, const T* derivs, T* grad1, T* grad2,
	uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, bool transposed_out,
	const PathKernelParams_<T>& kp, int n_jobs
) {
	using Tile = LaneTile_<T, Tag, 1>;
	constexpr uint64_t L = Tile::L;
	const uint64_t n1 = kp.length1 - 1, dl1 = (n1 << kp.do1) + 1, dl2 = ((kp.length2 - 1) << kp.do2) + 1;
	const uint64_t x_rows = IsRbf ? kp.length1 : n1;
	const T scale_s = kp.param / static_cast<T>(1ULL << (kp.do1 + kp.do2));
	const bool need_x = grad1 != nullptr, need_y = grad2 != nullptr;

	if (!is_gram) {
		run_parallel_for_((batch1 + L - 1) / L, n_jobs, [&](uint64_t g_begin, uint64_t g_end) HWY_ATTR {
			BwdWorkspace_<Tile> ws(dl1, dl2, n1, kp.length1, kp.length2, x_rows, kp.d, kp.do2 > 0, IsRbf, need_x, need_y);
			for_each_pair_group_<T, Tag, 1, IsRbf>(g_begin, g_end, path1, path2, batch1, kp, scale_s,
				[&](uint64_t b0, uint64_t valid, const Tile* xs, const Tile* ys) HWY_ATTR {
					Tile dummy_out, init_w{};
					run_path_tile_fwd_<T, Tag, 1, false, IsRbf>(nullptr, xs, ys, ws.fwd_bufs(), kp, dummy_out);
					for (uint64_t l = 0; l < valid; ++l) init_w.v[l] = derivs[b0 + l];
					run_path_tile_bwd_<T, Tag, false, IsRbf>(nullptr, xs, ys, ws, init_w, grad1, grad2, b0, valid, 0, false, derivs, batch2, kp);
				});
		});
		return;
	}

	uint64_t num_col_tiles = 0, y_tile_elems = 0;
	auto y_tiles = pack_gram_y_tiles_<T, Tag, 1>(path2, batch2, kp.length2, kp.d, IsRbf, scale_s, num_col_tiles, y_tile_elems);
	auto tasks = build_gram_tasks_(batch1, num_col_tiles, L, symmetric);
	const uint64_t n_tasks = tasks.size();
	const int req_threads = std::max(1, n_jobs > 0 ? n_jobs : static_cast<int>(get_max_threads()) + 1 + n_jobs);
	const uint64_t num_workers = (n_jobs == 1 || n_tasks <= 1) ? 1 : std::min<uint64_t>(static_cast<uint64_t>(req_threads), n_tasks);

	auto run_range = [&](uint64_t t_begin, uint64_t t_end, T* g1_dst, T* g2_dst) HWY_ATTR {
		const bool calc_x = (g1_dst != nullptr) || (symmetric && g2_dst != nullptr);
		const bool calc_y = (g2_dst != nullptr) || (symmetric && g1_dst != nullptr);
		BwdWorkspace_<Tile> ws(dl1, dl2, n1, kp.length1, kp.length2, x_rows, kp.d, kp.do2 > 0, IsRbf, calc_x, calc_y);
		for_each_gram_task_<T, Tag, 1, IsRbf>(tasks, t_begin, t_end, path1, y_tiles.get(), y_tile_elems, batch2, kp,
			[&](uint64_t a, uint64_t b0, uint64_t valid, const T* xs, const Tile* ys) HWY_ATTR {
				Tile dummy_out, init_w{};
				run_path_tile_fwd_<T, Tag, 1, true, IsRbf>(xs, nullptr, ys, ws.fwd_bufs(), kp, dummy_out);
				for (uint64_t l = 0; l < valid; ++l) {
					const uint64_t b = b0 + l;
					if (symmetric) init_w.v[l] = (b >= a) ? static_cast<T>(1) : static_cast<T>(0);
					else init_w.v[l] = transposed_out ? derivs[b * batch1 + a] : derivs[a * batch2 + b];
				}
				run_path_tile_bwd_<T, Tag, true, IsRbf>(xs, nullptr, ys, ws, init_w, g1_dst, g2_dst, b0, valid, a, symmetric, derivs, batch2, kp);
			});
	};

	if (num_workers == 1) {
		run_range(0, n_tasks, grad1, grad2);
		return;
	}

	const uint64_t g1_size = need_x ? batch1 * kp.length1 * kp.d : 0;
	const uint64_t g2_size = need_y ? batch2 * kp.length2 * kp.d : 0;
	std::vector<std::vector<T>> loc_g1(num_workers), loc_g2(num_workers);
	const uint64_t chunk = (n_tasks + num_workers - 1) / num_workers;
	spawn_batch_threads(num_workers, n_jobs, [&](uint64_t w_begin, uint64_t w_end) HWY_ATTR {
		for (uint64_t wi = w_begin; wi < w_end; ++wi) {
			const uint64_t tb = wi * chunk, te = std::min<uint64_t>(n_tasks, tb + chunk);
			if (tb >= te) continue;
			if (need_x) loc_g1[wi].assign(g1_size, static_cast<T>(0));
			if (need_y) loc_g2[wi].assign(g2_size, static_cast<T>(0));
			run_range(tb, te, need_x ? loc_g1[wi].data() : nullptr, need_y ? loc_g2[wi].data() : nullptr);
		}
	});
	for (uint64_t wi = 0; wi < num_workers; ++wi) {
		if (need_x && !loc_g1[wi].empty())
			for (uint64_t idx = 0; idx < g1_size; ++idx) grad1[idx] += loc_g1[wi][idx];
		if (need_y && !loc_g2[wi].empty())
			for (uint64_t idx = 0; idx < g2_size; ++idx) grad2[idx] += loc_g2[wi][idx];
	}
}

template<std::floating_point T>
void sig_kernel_paths_(
	const T* path1, const T* path2, T* out,
	uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric,
	uint64_t dimension, uint64_t length1, uint64_t length2,
	uint64_t do1, uint64_t do2, int kernel_type, T kernel_param, int n_jobs
) {
	validate_path_kernel_args_(dimension, length1, length2, do1, do2, kernel_type, kernel_param);
	if (batch1 == 0 || batch2 == 0) return;
	if (length1 == 1 || length2 == 1) {
		std::fill_n(out, is_gram ? batch1 * batch2 : batch1, static_cast<T>(1));
		return;
	}

	PathKernelParams_<T> kp{ dimension, length1, length2, do1, do2, kernel_param };
	T* dummy1 = nullptr, *dummy2 = nullptr;
	const bool transposed_out = normalize_path_kernel_axes_(path1, path2, dummy1, dummy2, batch1, batch2, is_gram, symmetric, kp);
	const bool use_w2 = should_use_w2_<T>(batch1, batch2, is_gram, symmetric, n_jobs);
	dispatch_lane_tag_<T, true>(is_gram ? batch2 : batch1, false, false, use_w2, [&](auto tag, auto w_c) HWY_ATTR {
		if (kernel_type == 0)
			run_sig_kernel_paths_fwd_impl_<T, decltype(tag), decltype(w_c)::value, false>(
				path1, path2, out, batch1, batch2, is_gram, symmetric, transposed_out, kp, n_jobs);
		else
			run_sig_kernel_paths_fwd_impl_<T, decltype(tag), decltype(w_c)::value, true>(
				path1, path2, out, batch1, batch2, is_gram, symmetric, transposed_out, kp, n_jobs);
	});
}

template<std::floating_point T>
void sig_kernel_paths_backprop_(
	const T* path1, const T* path2, const T* derivs, T* grad1, T* grad2,
	uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric,
	uint64_t dimension, uint64_t length1, uint64_t length2,
	uint64_t do1, uint64_t do2, int kernel_type, T kernel_param, int n_jobs
) {
	validate_path_kernel_args_(dimension, length1, length2, do1, do2, kernel_type, kernel_param);
	if (batch1 == 0 || batch2 == 0 || (!grad1 && !grad2)) return;

	if (grad1) std::fill_n(grad1, batch1 * length1 * dimension, static_cast<T>(0));
	if (grad2) std::fill_n(grad2, batch2 * length2 * dimension, static_cast<T>(0));
	if (length1 == 1 || length2 == 1) return;

	PathKernelParams_<T> kp{ dimension, length1, length2, do1, do2, kernel_param };
	const bool transposed_out = normalize_path_kernel_axes_(path1, path2, grad1, grad2, batch1, batch2, is_gram, symmetric, kp);

	const uint64_t max_grid_bytes = (kernel_type == 1) ? (32ULL << 20) : (64ULL << 20);
	const uint64_t dl1 = ((kp.length1 - 1) << kp.do1) + 1, dl2 = ((kp.length2 - 1) << kp.do2) + 1;
	const uint64_t cell_bytes = (dl1 <= UINT64_MAX / dl2 && dl1 * dl2 <= UINT64_MAX / sizeof(T))
		? dl1 * dl2 * sizeof(T) : UINT64_MAX;
	const bool force_scalar = cell_bytes > max_grid_bytes / std::max<uint64_t>(1, vec_batch_lanes<T>);
	const bool force_half = cell_bytes > max_grid_bytes / std::max<uint64_t>(1, full_vec_lanes<T>);

	dispatch_lane_tag_<T, false>(is_gram ? batch2 : batch1, force_scalar, force_half, false, [&](auto tag, auto) HWY_ATTR {
		if (kernel_type == 0)
			run_sig_kernel_paths_bwd_impl_<T, decltype(tag), false>(
				path1, path2, derivs, grad1, grad2, batch1, batch2, is_gram, symmetric, transposed_out, kp, n_jobs);
		else
			run_sig_kernel_paths_bwd_impl_<T, decltype(tag), true>(
				path1, path2, derivs, grad1, grad2, batch1, batch2, is_gram, symmetric, transposed_out, kp, n_jobs);
	});
}

}  // namespace HWY_NAMESPACE
}  // namespace cpsig
HWY_AFTER_NAMESPACE();
#endif
