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
#include <vector>

#include "multithreading.h"
#include "macros.h"
#include "cp_simd-inl.h"
#include "hwy/contrib/math/math-inl.h"

HWY_BEFORE_NAMESPACE();
namespace cpsig {
namespace HWY_NAMESPACE {

inline void validate_sig_kernel_dims_(
	uint64_t length1, uint64_t length2,
	uint64_t dyadic_order_1, uint64_t dyadic_order_2
) {
	if (length1 == 0 || length2 == 0)
		throw std::invalid_argument("sig_kernel: paths must have length >= 1");
	if (dyadic_order_1 >= 63 || dyadic_order_2 >= 63 || dyadic_order_1 + dyadic_order_2 >= 63)
		throw std::invalid_argument("sig_kernel: dyadic_order too large");
	if ((length1 - 1) > (UINT64_MAX >> dyadic_order_1) ||
	    (length2 - 1) > (UINT64_MAX >> dyadic_order_2))
		throw std::invalid_argument("sig_kernel: path length * dyadic refinement would overflow");
}

template<std::floating_point T>
inline void validate_path_kernel_args_(
	uint64_t dimension, uint64_t length1, uint64_t length2,
	uint64_t dyadic_order_1, uint64_t dyadic_order_2,
	int kernel_type, T kernel_param
) {
	if (dimension == 0)
		throw std::invalid_argument("signature kernel received path of dimension 0");
	if (kernel_type != 0 && kernel_type != 1)
		throw std::invalid_argument("sig_kernel_paths: unsupported kernel_type");
	if (kernel_type == 1 && kernel_param <= static_cast<T>(0))
		throw std::invalid_argument("sig_kernel_paths: RBF parameter must be positive");
	validate_sig_kernel_dims_(length1, length2, dyadic_order_1, dyadic_order_2);
}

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

template<typename T, class Tag>
FORCE_INLINE hn::Vec<Tag> rbf_exp_(Tag desc, hn::Vec<Tag> d2, hn::Vec<Tag> neg_inv_sigma) {
	const auto exp_lo = hn::Set(desc, static_cast<T>(sizeof(T) == 4 ? -105.0 : -1001.0));
	const auto arg = hn::Mul(d2, neg_inv_sigma);
	const auto clamped = hn::IfThenElse(hn::Lt(arg, exp_lo), exp_lo, arg);
	return hn::Exp(desc, clamped);
}

//////////////////////////////////////////////////////////////////////////////////////////////
// Core unified lane-tiled PDE forward (W = 1 or 2) and backward (W = 1) column sweeps
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T, class Tag, uint64_t W, bool UnitInner, uint64_t ChunkIdx, class CellOp>
FORCE_INLINE void pde_fwd_chunk_step_(
	const LaneTile_<T, Tag, W>* RESTRICT prev,
	LaneTile_<T, Tag, W>* RESTRICT cur,
	LaneTile_<T, Tag, W>* RESTRICT A_buf,
	LaneTile_<T, Tag, W>* RESTRICT B_buf,
	uint64_t p, uint64_t base_i, uint64_t r_inner,
	bool reuse_ab, bool store_ab,
	hn::Vec<Tag> half, hn::Vec<Tag> twelfth,
	hn::Vec<Tag>& rw, hn::Vec<Tag>& piv,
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

	if constexpr (UnitInner) {
		const auto pn = hn::Load(desc, prev[base_i + 1].v + off);
		const auto wt = hn::MulAdd(hn::Add(piv, pn), aw, hn::Mul(piv, bw));
		rw = hn::Add(rw, hn::MulAdd(rw, aw, wt));
		hn::Store(hn::Add(pn, rw), desc, cur[base_i + 1].v + off);
		piv = pn;
	}
	else {
		for (uint64_t u = 0; u < r_inner; ++u) {
			const auto pn = hn::Load(desc, prev[base_i + u + 1].v + off);
			const auto wt = hn::MulAdd(hn::Add(piv, pn), aw, hn::Mul(piv, bw));
			rw = hn::Add(rw, hn::MulAdd(rw, aw, wt));
			hn::Store(hn::Add(pn, rw), desc, cur[base_i + u + 1].v + off);
			piv = pn;
		}
	}
}

template<std::floating_point T, class Tag, uint64_t W, bool UnitInner, class CellOp>
FORCE_INLINE void pde_fwd_sweep_col_(
	const LaneTile_<T, Tag, W>* RESTRICT prev,
	LaneTile_<T, Tag, W>* RESTRICT cur,
	LaneTile_<T, Tag, W>* RESTRICT A_buf,
	LaneTile_<T, Tag, W>* RESTRICT B_buf,
	uint64_t n_inner, uint64_t r_inner,
	bool reuse_ab, bool store_ab,
	const CellOp& cell_op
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

template<std::floating_point T, class Tag, bool HasExt, bool UnitInner, class CellOp>
FORCE_INLINE void pde_bwd_sweep_col_(
	const LaneTile_<T, Tag, 1>* RESTRICT Kn,
	LaneTile_<T, Tag, 1>* RESTRICT Kc,
	const LaneTile_<T, Tag, 1>* RESTRICT Eo,
	LaneTile_<T, Tag, 1>* RESTRICT En,
	const LaneTile_<T, Tag, 1>* RESTRICT k_prev,
	const LaneTile_<T, Tag, 1>* RESTRICT k_cur,
	const LaneTile_<T, Tag, 1>* RESTRICT d_ext,
	LaneTile_<T, Tag, 1>* RESTRICT Gb,
	LaneTile_<T, Tag, 1>* C_buf,
	uint64_t n_inner, uint64_t r_inner,
	bool first_subcol, bool cache_c,
	const CellOp& cell_op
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

		hn::Vec<Tag> accw;
		if constexpr (UnitInner) {
			const auto k00 = hn::Load(desc, k_prev[p].v);
			const auto k01 = hn::Load(desc, k_cur[p].v);
			accw = hn::Mul(gw, hn::MulAdd(hn::Add(k10, k01), daw, hn::Mul(k00, dbw)));
			k10 = k00;

			auto r_base = hn::Add(rw, hn::Load(desc, Eo[p].v));
			if constexpr (HasExt) r_base = hn::Add(r_base, hn::Load(desc, d_ext[p].v));
			hn::Store(hn::MulAdd(aw, gw, pendw), desc, En[p + 1].v);
			pendw = hn::Mul(bw, gw);
			rw = hn::MulAdd(aw, gw, r_base);
			gw = hn::Add(hn::Load(desc, Kn[p].v), rw);
			hn::Store(gw, desc, Kc[p].v);
		}
		else {
			accw = hn::Zero(desc);
			for (uint64_t u_rev = r_inner; u_rev > 0; --u_rev) {
				const uint64_t ui = base_i + u_rev - 1;
				const auto k00 = hn::Load(desc, k_prev[ui].v);
				const auto k01 = hn::Load(desc, k_cur[ui].v);
				accw = hn::MulAdd(gw, hn::MulAdd(hn::Add(k10, k01), daw, hn::Mul(k00, dbw)), accw);
				k10 = k00;

				auto r_base = hn::Add(rw, hn::Load(desc, Eo[ui].v));
				if constexpr (HasExt) r_base = hn::Add(r_base, hn::Load(desc, d_ext[ui].v));
				hn::Store(hn::MulAdd(aw, gw, pendw), desc, En[ui + 1].v);
				pendw = hn::Mul(bw, gw);
				rw = hn::MulAdd(aw, gw, r_base);
				gw = hn::Add(hn::Load(desc, Kn[ui].v), rw);
				hn::Store(gw, desc, Kc[ui].v);
			}
		}

		if (first_subcol) hn::Store(accw, desc, Gb[p].v);
		else hn::Store(hn::Add(hn::Load(desc, Gb[p].v), accw), desc, Gb[p].v);
	}
	hn::Store(pendw, desc, En[0].v);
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
		const uint64_t dim = D ? D : d;
		const uint64_t base = p * dim;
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
		if constexpr (D == 3) {
			auto c = hn::Mul(get_x(0), get_y(0));
			c = hn::MulAdd(get_x(1), get_y(1), c);
			return hn::MulAdd(get_x(2), get_y(2), c);
		}
		else if constexpr (D == 2) {
			return hn::MulAdd(get_x(1), get_y(1), hn::Mul(get_x(0), get_y(0)));
		}
		else {
			auto c = hn::Mul(get_x(0), get_y(0));
			for (uint64_t k = 1; k < dim; ++k) c = hn::MulAdd(get_x(k), get_y(k), c);
			return c;
		}
	}
};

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

template<std::floating_point T, class Tag, uint64_t W, bool SharedX, bool FillUp>
struct RbfCellOp_ {
	using Tile = LaneTile_<T, Tag, W>;
	const T* xs_s;
	const Tile* xs_v;
	const Tile* ys_q;
	Tile* Pc;
	Tile* Pn;
	uint64_t d;
	T neg_inv_sigma;
	T dyadic_frac;

	template<uint64_t ChunkIdx>
	FORCE_INLINE hn::Vec<Tag> eval(uint64_t p) const {
		const Tag desc;
		constexpr uint64_t off = ChunkIdx * hn::MaxLanes(Tag());
		const auto nis = hn::Set(desc, neg_inv_sigma);
		const auto s = hn::Set(desc, dyadic_frac);
		hn::Vec<Tag> p11, p10, p01, p00;
		if constexpr (FillUp) {
			p11 = rbf_point_val_c_<T, Tag, W, SharedX, ChunkIdx>(xs_s, xs_v, ys_q, p + 1, d, nis);
			hn::Store(p11, desc, Pn[p + 1].v + off);
			p10 = hn::Load(desc, Pc[p + 1].v + off);
			p01 = hn::Load(desc, Pn[p].v + off);
			p00 = hn::Load(desc, Pc[p].v + off);
		}
		else {
			p00 = rbf_point_val_c_<T, Tag, W, SharedX, ChunkIdx>(xs_s, xs_v, ys_q, p, d, nis);
			hn::Store(p00, desc, Pc[p].v + off);
			p11 = hn::Load(desc, Pn[p + 1].v + off);
			p10 = hn::Load(desc, Pc[p + 1].v + off);
			p01 = hn::Load(desc, Pn[p].v + off);
		}
		return hn::Mul(hn::Sub(hn::Sub(p11, p10), hn::Sub(p01, p00)), s);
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
		const auto p11 = hn::Load(desc, Pn[p + 1].v);
		const auto p10 = hn::Load(desc, Pc[p + 1].v);
		const auto p01 = hn::Load(desc, Pn[p].v);
		const auto p00 = hn::Load(desc, Pc[p].v);
		return hn::Mul(hn::Sub(hn::Sub(p11, p10), hn::Sub(p01, p00)), hn::Set(desc, dyadic_frac));
	}
};

//////////////////////////////////////////////////////////////////////////////////////////////
// Existing gram-based sig_kernel_ and batch_sig_kernel_backprop_ (lane-tiled SIMD)
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T, class Tag, uint64_t W>
void sig_kernel_gram_tiled_(
	const T* gram, T* out, uint64_t batch_size,
	uint64_t length1, uint64_t length2,
	uint64_t dyadic_order_1, uint64_t dyadic_order_2,
	bool return_grid, int n_jobs
) {
	using Tile = LaneTile_<T, Tag, W>;
	constexpr uint64_t L = Tile::L, VL = hn::MaxLanes(Tag());
	const uint64_t n1 = length1 - 1, n2 = length2 - 1;
	const uint64_t r1 = 1ULL << dyadic_order_1, r2 = 1ULL << dyadic_order_2;
	const uint64_t dl1 = (n1 << dyadic_order_1) + 1, dl2 = (n2 << dyadic_order_2) + 1;
	const uint64_t gram_len = n1 * n2, grid_len = dl1 * dl2;
	const T s = static_cast<T>(1.0) / static_cast<T>(1ULL << (dyadic_order_1 + dyadic_order_2));
	const uint64_t num_groups = (batch_size + L - 1) / L;

	auto worker = [&](uint64_t g_begin, uint64_t g_end) HWY_ATTR {
		const Tag desc;
		KernelSmallBuf_<Tile, 16384> prev_buf(dl2), cur_buf(dl2);
		KernelSmallBuf_<Tile, 8192> g_row_buf(n2), A_buf(r1 > 1 ? n2 : 0), B_buf(r1 > 1 ? n2 : 0);
		Tile* prev = prev_buf.data(), *cur = cur_buf.data(), *g_row = g_row_buf.data();
		GramRowCellOp_<T, Tag, W> cell_op{ g_row };

		for (uint64_t g = g_begin; g < g_end; ++g) {
			const uint64_t b0 = g * L;
			const uint64_t valid = std::min<uint64_t>(L, batch_size - b0);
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
				for (uint64_t l = 0; l < L; ++l) {
					const T* src = gram + (b0 + (l < valid ? l : valid - 1)) * gram_len + p * n2;
					for (uint64_t q = 0; q < n2; ++q) g_row[q].v[l] = src[q] * s;
				}
				for (uint64_t t = 0; t < r1; ++t) {
					if (r2 == 1)
						pde_fwd_sweep_col_<T, Tag, W, true>(prev, cur, A_buf.data(), B_buf.data(), n2, 1, t > 0, r1 > 1, cell_op);
					else
						pde_fwd_sweep_col_<T, Tag, W, false>(prev, cur, A_buf.data(), B_buf.data(), n2, r2, t > 0, r1 > 1, cell_op);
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
	};

	if (num_groups <= 1 || n_jobs == 1) worker(0, num_groups);
	else spawn_batch_threads(num_groups, n_jobs, worker);
}

template<std::floating_point T, class Tag>
void sig_kernel_backprop_gram_tiled_(
	const T* gram, T* out, const T* derivs, const T* k_grid, uint64_t batch_size,
	uint64_t length1, uint64_t length2,
	uint64_t dyadic_order_1, uint64_t dyadic_order_2,
	bool return_grid, int n_jobs
) {
	using Tile = LaneTile_<T, Tag, 1>;
	constexpr uint64_t L = Tile::L;
	const uint64_t n1 = length1 - 1, n2 = length2 - 1;
	const uint64_t r1 = 1ULL << dyadic_order_1, r2 = 1ULL << dyadic_order_2;
	const uint64_t dl1 = (n1 << dyadic_order_1) + 1, dl2 = (n2 << dyadic_order_2) + 1;
	const uint64_t gram_len = n1 * n2, grid_len = dl1 * dl2;
	const T s = static_cast<T>(1.0) / static_cast<T>(1ULL << (dyadic_order_1 + dyadic_order_2));
	const uint64_t num_groups = (batch_size + L - 1) / L;

	auto worker = [&](uint64_t g_begin, uint64_t g_end) HWY_ATTR {
		KernelSmallBuf_<Tile, 8192> kn_buf(dl2), kc_buf(dl2), eo_buf(dl2), en_buf(dl2);
		KernelSmallBuf_<Tile, 8192> kp_buf(dl2), kcur_buf(dl2), dext_buf(return_grid ? dl2 : 0);
		KernelSmallBuf_<Tile, 8192> g_row_buf(n2), gb_buf(n2);
		Tile* Kn = kn_buf.data(), *Kc = kc_buf.data(), *Eo = eo_buf.data(), *En = en_buf.data();
		Tile* k_prev = kp_buf.data(), *k_cur = kcur_buf.data();
		Tile* d_ext = return_grid ? dext_buf.data() : nullptr;
		Tile* g_row = g_row_buf.data(), *Gb = gb_buf.data();
		GramRowCellOp_<T, Tag, 1> cell_op{ g_row };

		for (uint64_t g = g_begin; g < g_end; ++g) {
			const uint64_t b0 = g * L;
			const uint64_t valid = std::min<uint64_t>(L, batch_size - b0);
			std::memset(Kn, 0, dl2 * sizeof(Tile));
			std::memset(Eo, 0, dl2 * sizeof(Tile));
			if (!return_grid) {
				for (uint64_t l = 0; l < valid; ++l) Eo[dl2 - 1].v[l] = derivs[b0 + l];
			}
			for (uint64_t l = 0; l < L; ++l) {
				const T* src = k_grid + (b0 + (l < valid ? l : valid - 1)) * grid_len + (dl1 - 1) * dl2;
				for (uint64_t j = 0; j < dl2; ++j) k_cur[j].v[l] = src[j];
			}

			for (uint64_t p_rev = n1; p_rev > 0; --p_rev) {
				const uint64_t p = p_rev - 1;
				for (uint64_t l = 0; l < L; ++l) {
					const T* src = gram + (b0 + (l < valid ? l : valid - 1)) * gram_len + p * n2;
					for (uint64_t q = 0; q < n2; ++q) g_row[q].v[l] = src[q] * s;
				}
				for (uint64_t t_rev = r1; t_rev > 0; --t_rev) {
					const uint64_t t = t_rev - 1;
					const uint64_t row = p * r1 + t;
					const bool first_sub = (t == r1 - 1);
					for (uint64_t l = 0; l < L; ++l) {
						const T* ksrc = k_grid + (b0 + (l < valid ? l : valid - 1)) * grid_len + row * dl2;
						for (uint64_t j = 0; j < dl2; ++j) k_prev[j].v[l] = ksrc[j];
					}
					if (return_grid) {
						for (uint64_t l = 0; l < L; ++l) {
							const T* dsrc = derivs + (b0 + (l < valid ? l : valid - 1)) * grid_len + (row + 1) * dl2;
							for (uint64_t j = 0; j < dl2; ++j) d_ext[j].v[l] = (l < valid) ? dsrc[j] : static_cast<T>(0);
						}
						if (r2 == 1)
							pde_bwd_sweep_col_<T, Tag, true, true>(Kn, Kc, Eo, En, k_prev, k_cur, d_ext, Gb, g_row, n2, 1, first_sub, false, cell_op);
						else
							pde_bwd_sweep_col_<T, Tag, true, false>(Kn, Kc, Eo, En, k_prev, k_cur, d_ext, Gb, g_row, n2, r2, first_sub, false, cell_op);
					}
					else {
						if (r2 == 1)
							pde_bwd_sweep_col_<T, Tag, false, true>(Kn, Kc, Eo, En, k_prev, k_cur, nullptr, Gb, g_row, n2, 1, first_sub, false, cell_op);
						else
							pde_bwd_sweep_col_<T, Tag, false, false>(Kn, Kc, Eo, En, k_prev, k_cur, nullptr, Gb, g_row, n2, r2, first_sub, false, cell_op);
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
	};

	if (num_groups <= 1 || n_jobs == 1) worker(0, num_groups);
	else spawn_batch_threads(num_groups, n_jobs, worker);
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

template<std::floating_point T>
void sig_kernel_(
	const T* gram, T* out, uint64_t batch_size, uint64_t dimension,
	uint64_t length1, uint64_t length2,
	uint64_t dyadic_order_1, uint64_t dyadic_order_2,
	bool return_grid, int n_jobs
) {
	if (dimension == 0) throw std::invalid_argument("signature kernel received path of dimension 0");
	validate_sig_kernel_dims_(length1, length2, dyadic_order_1, dyadic_order_2);
	if (batch_size == 0) return;
	const uint64_t dl1 = ((length1 - 1) << dyadic_order_1) + 1;
	const uint64_t dl2 = ((length2 - 1) << dyadic_order_2) + 1;
	if (!gram || length1 == 1 || length2 == 1) {
		std::fill_n(out, batch_size * (return_grid ? dl1 * dl2 : 1), static_cast<T>(1));
		return;
	}
	if (batch_size == 1) {
		sig_kernel_gram_tiled_<T, hn::CappedTag<T, 1>, 1>(gram, out, 1, length1, length2, dyadic_order_1, dyadic_order_2, return_grid, 1);
		return;
	}
	if constexpr (full_vec_lanes<T> > vec_batch_lanes<T>) {
		if (batch_size <= vec_batch_lanes<T>) {
			sig_kernel_gram_tiled_<T, Simd<T>, 1>(gram, out, batch_size, length1, length2, dyadic_order_1, dyadic_order_2, return_grid, n_jobs);
			return;
		}
	}
#if !HWY_HAVE_SCALABLE
	if (should_use_w2_<T>(batch_size, batch_size, false, false, n_jobs)) {
		sig_kernel_gram_tiled_<T, FullSimd<T>, 2>(gram, out, batch_size, length1, length2, dyadic_order_1, dyadic_order_2, return_grid, n_jobs);
		return;
	}
#endif
	sig_kernel_gram_tiled_<T, FullSimd<T>, 1>(gram, out, batch_size, length1, length2, dyadic_order_1, dyadic_order_2, return_grid, n_jobs);
}

template<std::floating_point T>
void batch_sig_kernel_backprop_(
	const T* gram, T* out, const T* derivs, const T* k_grid,
	uint64_t batch_size, uint64_t dimension,
	uint64_t length1, uint64_t length2,
	uint64_t dyadic_order_1, uint64_t dyadic_order_2,
	bool return_grid, int n_jobs
) {
	if (dimension == 0) throw std::invalid_argument("signature kernel received path of dimension 0");
	validate_sig_kernel_dims_(length1, length2, dyadic_order_1, dyadic_order_2);
	if (batch_size == 0) return;
	const uint64_t gram_len = (length1 - 1) * (length2 - 1);
	if (!gram || gram_len == 0) {
		std::fill_n(out, batch_size * gram_len, static_cast<T>(0));
		return;
	}
	if (batch_size == 1) {
		sig_kernel_backprop_gram_tiled_<T, hn::CappedTag<T, 1>>(gram, out, derivs, k_grid, 1, length1, length2, dyadic_order_1, dyadic_order_2, return_grid, 1);
		return;
	}
	if constexpr (full_vec_lanes<T> > vec_batch_lanes<T>) {
		if (batch_size <= vec_batch_lanes<T>) {
			sig_kernel_backprop_gram_tiled_<T, Simd<T>>(gram, out, derivs, k_grid, batch_size, length1, length2, dyadic_order_1, dyadic_order_2, return_grid, n_jobs);
			return;
		}
	}
	sig_kernel_backprop_gram_tiled_<T, FullSimd<T>>(gram, out, derivs, k_grid, batch_size, length1, length2, dyadic_order_1, dyadic_order_2, return_grid, n_jobs);
}

//////////////////////////////////////////////////////////////////////////////////////////////
// Single-pair (B = 1) unit-stride reversed-increment anti-diagonal SIMD forward (Linear)
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T>
T sig_kernel_single_linear_antidiag_(
	const T* path1, const T* path2, uint64_t d,
	uint64_t length1, uint64_t length2,
	uint64_t do1, uint64_t do2, T scale_sq
) {
	uint64_t dl1 = ((length1 - 1) << do1) + 1;
	uint64_t dl2 = ((length2 - 1) << do2) + 1;
	if (dl1 < dl2) {
		std::swap(path1, path2);
		std::swap(length1, length2);
		std::swap(do1, do2);
		std::swap(dl1, dl2);
	}
	const uint64_t nx = dl1 - 1, ny = dl2 - 1;
	const T scale_s = scale_sq / static_cast<T>(1ULL << (do1 + do2));

	KernelSmallBuf_<T, 16384> dx_rev_buf(d * nx), dy_buf(d * ny), diag_buf(4 * dl2);
	T* RESTRICT dx_rev = dx_rev_buf.data();
	T* RESTRICT dy = dy_buf.data();
	for (uint64_t i = 0; i < nx; ++i) {
		const T* p0 = path1 + (i >> do1) * d;
		const uint64_t rev = nx - 1 - i;
		for (uint64_t ch = 0; ch < d; ++ch) dx_rev[ch * nx + rev] = (p0[d + ch] - p0[ch]) * scale_s;
	}
	for (uint64_t j = 0; j < ny; ++j) {
		const T* p0 = path2 + (j >> do2) * d;
		for (uint64_t ch = 0; ch < d; ++ch) dy[ch * ny + j] = p0[d + ch] - p0[ch];
	}

	T* prev_prev = diag_buf.data(), *prev = prev_prev + dl2, *next = prev + dl2;
	T* RESTRICT h = next + dl2;
	std::fill_n(prev_prev, 3 * dl2, static_cast<T>(1));
	std::fill_n(h, dl2, static_cast<T>(0));

	const FullSimd<T> desc;
	constexpr uint64_t VL = full_vec_lanes<T>;
	const auto half_v = hn::Set(desc, static_cast<T>(0.5)), twelfth_v = hn::Set(desc, static_cast<T>(1.0 / 12.0));
	const T half = static_cast<T>(0.5), twelfth = static_cast<T>(1.0 / 12.0);

	for (uint64_t diag = 2, num_diag = dl1 + dl2 - 1; diag < num_diag; ++diag) {
		const uint64_t startj = dl1 > diag ? 1 : diag - dl1 + 1;
		const uint64_t span = (dl2 > diag ? diag : dl2) - startj;
		const uint64_t u_base = nx - (diag - startj), j_base = startj - 1;

		uint64_t k = 0;
		if constexpr (VL > 1) {
			for (; k + VL <= span; k += VL) {
				auto c = hn::Mul(hn::LoadU(desc, dx_rev + u_base + k), hn::LoadU(desc, dy + j_base + k));
				for (uint64_t ch = 1; ch < d; ++ch)
					c = hn::MulAdd(hn::LoadU(desc, dx_rev + ch * nx + u_base + k),
					               hn::LoadU(desc, dy + ch * ny + j_base + k), c);
				const auto beta = hn::Mul(hn::Mul(c, c), twelfth_v);
				const auto alpha = hn::MulAdd(c, half_v, beta);
				const auto west = hn::LoadU(desc, prev + startj - 1 + k);
				const auto north = hn::LoadU(desc, prev + startj + k);
				const auto nw = hn::LoadU(desc, prev_prev + startj - 1 + k);
				const auto hk = hn::Add(hn::LoadU(desc, h + startj + k),
				                        hn::MulAdd(hn::Add(north, west), alpha, hn::Mul(nw, beta)));
				hn::StoreU(hk, desc, h + startj + k);
				hn::StoreU(hn::Add(west, hk), desc, next + startj + k);
			}
		}
		for (; k < span; ++k) {
			T c = dx_rev[u_base + k] * dy[j_base + k];
			for (uint64_t ch = 1; ch < d; ++ch) c += dx_rev[ch * nx + u_base + k] * dy[ch * ny + j_base + k];
			const T beta = c * c * twelfth, alpha = c * half + beta;
			const T west = prev[startj - 1 + k];
			const T hk = h[startj + k] + (prev[startj + k] + west) * alpha + prev_prev[startj - 1 + k] * beta;
			h[startj + k] = hk;
			next[startj + k] = west + hk;
		}
		T* tmp = prev_prev; prev_prev = prev; prev = next; next = tmp;
	}
	return prev[dl2 - 1];
}

//////////////////////////////////////////////////////////////////////////////////////////////
// Path packing, register-blocked gradient accumulation & workspaces
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T, class Tag, uint64_t W>
FORCE_INLINE void pack_path_lanes_(
	const T* paths, LaneTile_<T, Tag, W>* dst,
	uint64_t b0, uint64_t valid, uint64_t length, uint64_t d,
	bool is_rbf, T scale
) {
	constexpr uint64_t L = LaneTile_<T, Tag, W>::L;
	const uint64_t path_stride = length * d;
	const uint64_t rows = is_rbf ? length : (length - 1);
	for (uint64_t l = 0; l < L; ++l) {
		const T* src = paths + (b0 + (l < valid ? l : valid - 1)) * path_stride;
		for (uint64_t p = 0; p < rows; ++p) {
			const T* p0 = src + p * d;
			if (!is_rbf) {
				for (uint64_t k = 0; k < d; ++k) dst[p * d + k].v[l] = (p0[d + k] - p0[k]) * scale;
			}
			else {
				for (uint64_t k = 0; k < d; ++k) dst[p * d + k].v[l] = p0[k];
			}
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
	else {
		std::memcpy(dst, path, length * d * sizeof(T));
	}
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

template<std::floating_point T, class Tag, bool SharedX, bool CalcX, bool CalcY, uint64_t K>
FORCE_INLINE void accum_linear_xy_k_(
	const LaneTile_<T, Tag, 1>* RESTRICT Gb,
	const T* RESTRICT xs_s, const LaneTile_<T, Tag, 1>* RESTRICT xs_v,
	const LaneTile_<T, Tag, 1>* RESTRICT yq,
	LaneTile_<T, Tag, 1>* RESTRICT xbar, LaneTile_<T, Tag, 1>* RESTRICT ybar_q,
	uint64_t n1, uint64_t d, uint64_t k
) {
	const Tag desc;
	auto load_y = [&](uint64_t j) FORCE_INLINE_LAMBDA HWY_ATTR {
		return CalcX ? hn::Load(desc, yq[k + j].v) : hn::Zero(desc);
	};
	auto load_x = [&](uint64_t xoff, uint64_t j) FORCE_INLINE_LAMBDA HWY_ATTR {
		if constexpr (SharedX) return hn::Set(desc, xs_s[xoff + j]);
		else return hn::Load(desc, xs_v[xoff + j].v);
	};
	const auto y0 = load_y(0);
	const auto y1 = (K >= 2) ? load_y(1) : hn::Zero(desc);
	const auto y2 = (K >= 3) ? load_y(2) : hn::Zero(desc);
	const auto y3 = (K >= 4) ? load_y(3) : hn::Zero(desc);
	auto yb0 = hn::Zero(desc), yb1 = hn::Zero(desc), yb2 = hn::Zero(desc), yb3 = hn::Zero(desc);

	for (uint64_t p = 0; p < n1; ++p) {
		const auto gv = hn::Load(desc, Gb[p].v);
		const uint64_t xoff = p * d + k;
		if constexpr (CalcX) {
			hn::Store(hn::MulAdd(gv, y0, hn::Load(desc, xbar[xoff + 0].v)), desc, xbar[xoff + 0].v);
			if constexpr (K >= 2) hn::Store(hn::MulAdd(gv, y1, hn::Load(desc, xbar[xoff + 1].v)), desc, xbar[xoff + 1].v);
			if constexpr (K >= 3) hn::Store(hn::MulAdd(gv, y2, hn::Load(desc, xbar[xoff + 2].v)), desc, xbar[xoff + 2].v);
			if constexpr (K >= 4) hn::Store(hn::MulAdd(gv, y3, hn::Load(desc, xbar[xoff + 3].v)), desc, xbar[xoff + 3].v);
		}
		if constexpr (CalcY) {
			yb0 = hn::MulAdd(gv, load_x(xoff, 0), yb0);
			if constexpr (K >= 2) yb1 = hn::MulAdd(gv, load_x(xoff, 1), yb1);
			if constexpr (K >= 3) yb2 = hn::MulAdd(gv, load_x(xoff, 2), yb2);
			if constexpr (K >= 4) yb3 = hn::MulAdd(gv, load_x(xoff, 3), yb3);
		}
	}
	if constexpr (CalcY) {
		hn::Store(yb0, desc, ybar_q[k + 0].v);
		if constexpr (K >= 2) hn::Store(yb1, desc, ybar_q[k + 1].v);
		if constexpr (K >= 3) hn::Store(yb2, desc, ybar_q[k + 2].v);
		if constexpr (K >= 4) hn::Store(yb3, desc, ybar_q[k + 3].v);
	}
}

template<std::floating_point T, class Tag, bool SharedX, bool CalcX, bool CalcY>
FORCE_INLINE void accum_linear_xy_(
	const LaneTile_<T, Tag, 1>* RESTRICT Gb,
	const T* RESTRICT xs_s, const LaneTile_<T, Tag, 1>* RESTRICT xs_v,
	const LaneTile_<T, Tag, 1>* RESTRICT yq,
	LaneTile_<T, Tag, 1>* RESTRICT xbar, LaneTile_<T, Tag, 1>* RESTRICT ybar_q,
	uint64_t n1, uint64_t d
) {
	uint64_t k = 0;
	for (; k + 4 <= d; k += 4)
		accum_linear_xy_k_<T, Tag, SharedX, CalcX, CalcY, 4>(Gb, xs_s, xs_v, yq, xbar, ybar_q, n1, d, k);
	if (k + 3 == d)
		accum_linear_xy_k_<T, Tag, SharedX, CalcX, CalcY, 3>(Gb, xs_s, xs_v, yq, xbar, ybar_q, n1, d, k);
	else if (k + 2 == d)
		accum_linear_xy_k_<T, Tag, SharedX, CalcX, CalcY, 2>(Gb, xs_s, xs_v, yq, xbar, ybar_q, n1, d, k);
	else if (k < d)
		accum_linear_xy_k_<T, Tag, SharedX, CalcX, CalcY, 1>(Gb, xs_s, xs_v, yq, xbar, ybar_q, n1, d, k);
}

template<std::floating_point T, class Tag, bool SharedX, bool CalcX, bool CalcY, uint64_t K>
FORCE_INLINE void accum_rbf_xy_k_(
	const LaneTile_<T, Tag, 1>* RESTRICT P_col, const LaneTile_<T, Tag, 1>* RESTRICT Pb_col,
	const T* RESTRICT xs_s, const LaneTile_<T, Tag, 1>* RESTRICT xs_v,
	const LaneTile_<T, Tag, 1>* RESTRICT yq,
	LaneTile_<T, Tag, 1>* RESTRICT xbar, LaneTile_<T, Tag, 1>* RESTRICT ybar_q,
	uint64_t length1, uint64_t d, uint64_t k, hn::Vec<Tag> two_is
) {
	const Tag desc;
	auto load_x = [&](uint64_t xoff, uint64_t j) FORCE_INLINE_LAMBDA HWY_ATTR {
		if constexpr (SharedX) return hn::Set(desc, xs_s[xoff + j]);
		else return hn::Load(desc, xs_v[xoff + j].v);
	};
	const auto y0 = hn::Load(desc, yq[k + 0].v);
	const auto y1 = (K >= 2) ? hn::Load(desc, yq[k + 1].v) : hn::Zero(desc);
	const auto y2 = (K >= 3) ? hn::Load(desc, yq[k + 2].v) : hn::Zero(desc);
	auto yb0 = hn::Zero(desc), yb1 = hn::Zero(desc), yb2 = hn::Zero(desc);

	for (uint64_t p = 0; p < length1; ++p) {
		const auto wt = hn::Mul(two_is, hn::Mul(hn::Load(desc, Pb_col[p].v), hn::Load(desc, P_col[p].v)));
		const uint64_t xoff = p * d + k;
		const auto v0 = hn::Mul(wt, hn::Sub(y0, load_x(xoff, 0)));
		const auto v1 = (K >= 2) ? hn::Mul(wt, hn::Sub(y1, load_x(xoff, 1))) : hn::Zero(desc);
		const auto v2 = (K >= 3) ? hn::Mul(wt, hn::Sub(y2, load_x(xoff, 2))) : hn::Zero(desc);
		if constexpr (CalcX) {
			hn::Store(hn::Add(hn::Load(desc, xbar[xoff + 0].v), v0), desc, xbar[xoff + 0].v);
			if constexpr (K >= 2) hn::Store(hn::Add(hn::Load(desc, xbar[xoff + 1].v), v1), desc, xbar[xoff + 1].v);
			if constexpr (K >= 3) hn::Store(hn::Add(hn::Load(desc, xbar[xoff + 2].v), v2), desc, xbar[xoff + 2].v);
		}
		if constexpr (CalcY) {
			yb0 = hn::Sub(yb0, v0);
			if constexpr (K >= 2) yb1 = hn::Sub(yb1, v1);
			if constexpr (K >= 3) yb2 = hn::Sub(yb2, v2);
		}
	}
	if constexpr (CalcY) {
		hn::Store(yb0, desc, ybar_q[k + 0].v);
		if constexpr (K >= 2) hn::Store(yb1, desc, ybar_q[k + 1].v);
		if constexpr (K >= 3) hn::Store(yb2, desc, ybar_q[k + 2].v);
	}
}

template<std::floating_point T, class Tag, bool SharedX, bool CalcX, bool CalcY>
FORCE_INLINE void accum_rbf_xy_(
	const LaneTile_<T, Tag, 1>* RESTRICT P_col, const LaneTile_<T, Tag, 1>* RESTRICT Pb_col,
	const T* RESTRICT xs_s, const LaneTile_<T, Tag, 1>* RESTRICT xs_v,
	const LaneTile_<T, Tag, 1>* RESTRICT yq,
	LaneTile_<T, Tag, 1>* RESTRICT xbar, LaneTile_<T, Tag, 1>* RESTRICT ybar_q,
	uint64_t length1, uint64_t d, T two_inv_sigma
) {
	const auto two_is = hn::Set(Tag{}, two_inv_sigma);
	uint64_t k = 0;
	for (; k + 3 <= d; k += 3)
		accum_rbf_xy_k_<T, Tag, SharedX, CalcX, CalcY, 3>(P_col, Pb_col, xs_s, xs_v, yq, xbar, ybar_q, length1, d, k, two_is);
	if (k + 2 == d)
		accum_rbf_xy_k_<T, Tag, SharedX, CalcX, CalcY, 2>(P_col, Pb_col, xs_s, xs_v, yq, xbar, ybar_q, length1, d, k, two_is);
	else if (k < d)
		accum_rbf_xy_k_<T, Tag, SharedX, CalcX, CalcY, 1>(P_col, Pb_col, xs_s, xs_v, yq, xbar, ybar_q, length1, d, k, two_is);
}

template<typename Tile>
struct FwdWorkspace_ {
	KernelSmallBuf_<Tile, 16384> prev, cur;
	KernelSmallBuf_<Tile, 8192> A, B, Pc, Pn;
	FwdWorkspace_(uint64_t dl1, uint64_t n1, uint64_t length1, bool need_ab, bool need_p)
		: prev(dl1), cur(dl1), A(need_ab ? n1 : 0), B(need_ab ? n1 : 0),
		  Pc(need_p ? length1 : 0), Pn(need_p ? length1 : 0) {}
};

template<typename Tile>
struct BwdWorkspace_ {
	KernelSmallBuf_<Tile, 8192> A, B, Kn, Kc, Eo, En, Gb, C, Pc, Pn, Pbc, Pbn;
	KernelSmallBuf_<Tile, 16384> xbar;
	KernelSmallBuf_<Tile, 4096> ybar_q;
	std::unique_ptr<Tile[]> K, P;
	BwdWorkspace_(
		uint64_t dl1, uint64_t dl2, uint64_t n1, uint64_t length1, uint64_t length2,
		uint64_t x_rows, uint64_t d, bool need_ab, bool is_rbf, bool cache_p,
		bool calc_x, bool calc_y
	)
		: A(need_ab ? n1 : 0), B(need_ab ? n1 : 0),
		  Kn(dl1), Kc(dl1), Eo(dl1), En(dl1), Gb(n1), C(need_ab ? n1 : 0),
		  Pc((is_rbf && !cache_p) ? length1 : 0), Pn((is_rbf && !cache_p) ? length1 : 0),
		  Pbc(is_rbf ? length1 : 0), Pbn(is_rbf ? length1 : 0),
		  xbar(calc_x ? x_rows * d : 0), ybar_q(calc_y ? d : 0),
		  K(new Tile[dl1 * dl2]), P(cache_p ? new Tile[length1 * length2] : nullptr) {}
};

template<std::floating_point T, class Tag, uint64_t W, class CellOp>
FORCE_INLINE void run_fwd_subcols_(
	LaneTile_<T, Tag, W>*& prev, LaneTile_<T, Tag, W>*& cur,
	LaneTile_<T, Tag, W>* A_buf, LaneTile_<T, Tag, W>* B_buf,
	LaneTile_<T, Tag, W>* K_out, uint64_t& col_idx,
	uint64_t n1, uint64_t dl1, uint64_t r1, uint64_t r2,
	const CellOp& cell_op
) {
	for (uint64_t t = 0; t < r2; ++t) {
		const LaneTile_<T, Tag, W>* col_prev = K_out ? (K_out + col_idx * dl1) : prev;
		LaneTile_<T, Tag, W>* col_cur = K_out ? (K_out + (col_idx + 1) * dl1) : cur;
		if (r1 == 1)
			pde_fwd_sweep_col_<T, Tag, W, true>(col_prev, col_cur, A_buf, B_buf, n1, 1, t > 0, r2 > 1, cell_op);
		else
			pde_fwd_sweep_col_<T, Tag, W, false>(col_prev, col_cur, A_buf, B_buf, n1, r1, t > 0, r2 > 1, cell_op);
		++col_idx;
		if (!K_out) std::swap(prev, cur);
	}
}

template<std::floating_point T, class Tag, class CellOp>
FORCE_INLINE void run_bwd_subcols_(
	const LaneTile_<T, Tag, 1>* K,
	LaneTile_<T, Tag, 1>*& Kn, LaneTile_<T, Tag, 1>*& Kc,
	LaneTile_<T, Tag, 1>*& Eo, LaneTile_<T, Tag, 1>*& En,
	LaneTile_<T, Tag, 1>* Gb, LaneTile_<T, Tag, 1>* C_buf,
	uint64_t q, uint64_t n1, uint64_t dl1, uint64_t r1, uint64_t r2,
	const CellOp& cell_op
) {
	for (uint64_t t_rev = r2; t_rev > 0; --t_rev) {
		const uint64_t t = t_rev - 1;
		const uint64_t col = q * r2 + t;
		const bool first_sub = (t == r2 - 1);
		if (r1 == 1)
			pde_bwd_sweep_col_<T, Tag, false, true>(Kn, Kc, Eo, En, K + col * dl1, K + (col + 1) * dl1, nullptr, Gb, C_buf, n1, 1, first_sub, r2 > 1, cell_op);
		else
			pde_bwd_sweep_col_<T, Tag, false, false>(Kn, Kc, Eo, En, K + col * dl1, K + (col + 1) * dl1, nullptr, Gb, C_buf, n1, r1, first_sub, r2 > 1, cell_op);
		std::swap(Kn, Kc);
		std::swap(Eo, En);
	}
}

//////////////////////////////////////////////////////////////////////////////////////////////
// Fused path-to-kernel tile forward & backward engines
//////////////////////////////////////////////////////////////////////////////////////////////

template<std::floating_point T, class Tag, uint64_t W, bool SharedX, bool IsRbf>
void run_path_tile_fwd_(
	const T* xs_s, const LaneTile_<T, Tag, W>* xs_v, const LaneTile_<T, Tag, W>* ys_v,
	LaneTile_<T, Tag, W>* prev, LaneTile_<T, Tag, W>* cur,
	LaneTile_<T, Tag, W>* A_buf, LaneTile_<T, Tag, W>* B_buf,
	LaneTile_<T, Tag, W>* Pc, LaneTile_<T, Tag, W>* Pn,
	LaneTile_<T, Tag, W>* K_out, LaneTile_<T, Tag, W>* P_out,
	uint64_t d, uint64_t length1, uint64_t length2,
	uint64_t do1, uint64_t do2, T kernel_param,
	LaneTile_<T, Tag, W>& final_out
) {
	using Tile = LaneTile_<T, Tag, W>;
	const Tag desc;
	constexpr uint64_t VL = hn::MaxLanes(Tag());
	const uint64_t n1 = length1 - 1, n2 = length2 - 1;
	const uint64_t r1 = 1ULL << do1, r2 = 1ULL << do2;
	const uint64_t dl1 = (n1 << do1) + 1;
	const T s = static_cast<T>(1.0) / static_cast<T>(1ULL << (do1 + do2));
	const T neg_inv_sigma = -kernel_param;

	const auto ones = hn::Set(desc, static_cast<T>(1));
	Tile* init_col = K_out ? K_out : prev;
	for (uint64_t i = 0; i < dl1; ++i) {
		hn::Store(ones, desc, init_col[i].v);
		if constexpr (W == 2) hn::Store(ones, desc, init_col[i].v + VL);
	}

	if constexpr (IsRbf) {
		const auto nis = hn::Set(desc, neg_inv_sigma);
		Tile* p0_dst = P_out ? P_out : Pc;
		for (uint64_t p = 0; p < length1; ++p) {
			hn::Store(rbf_point_val_c_<T, Tag, W, SharedX, 0>(xs_s, xs_v, ys_v, p, d, nis), desc, p0_dst[p].v);
			if constexpr (W == 2)
				hn::Store(rbf_point_val_c_<T, Tag, W, SharedX, 1>(xs_s, xs_v, ys_v, p, d, nis), desc, p0_dst[p].v + VL);
		}
	}

	uint64_t col_idx = 0;
	for (uint64_t q = 0; q < n2; ++q) {
		if constexpr (IsRbf) {
			Tile* pc_cur = P_out ? (P_out + q * length1) : Pc;
			Tile* pn_cur = P_out ? (P_out + (q + 1) * length1) : Pn;
			const Tile* yq1 = ys_v + (q + 1) * d;
			const auto nis = hn::Set(desc, neg_inv_sigma);
			hn::Store(rbf_point_val_c_<T, Tag, W, SharedX, 0>(xs_s, xs_v, yq1, 0, d, nis), desc, pn_cur[0].v);
			if constexpr (W == 2)
				hn::Store(rbf_point_val_c_<T, Tag, W, SharedX, 1>(xs_s, xs_v, yq1, 0, d, nis), desc, pn_cur[0].v + VL);
			RbfCellOp_<T, Tag, W, SharedX, true> cell_op{ xs_s, xs_v, yq1, pc_cur, pn_cur, d, neg_inv_sigma, s };
			run_fwd_subcols_<T, Tag, W>(prev, cur, A_buf, B_buf, K_out, col_idx, n1, dl1, r1, r2, cell_op);
			if (!P_out) std::swap(Pc, Pn);
		}
		else {
			const Tile* yq = ys_v + q * d;
			if (d == 3)
				run_fwd_subcols_<T, Tag, W>(prev, cur, A_buf, B_buf, K_out, col_idx, n1, dl1, r1, r2, LinearCellOp_<T, Tag, W, SharedX, 3>(xs_s, xs_v, yq, 3));
			else if (d == 2)
				run_fwd_subcols_<T, Tag, W>(prev, cur, A_buf, B_buf, K_out, col_idx, n1, dl1, r1, r2, LinearCellOp_<T, Tag, W, SharedX, 2>(xs_s, xs_v, yq, 2));
			else
				run_fwd_subcols_<T, Tag, W>(prev, cur, A_buf, B_buf, K_out, col_idx, n1, dl1, r1, r2, LinearCellOp_<T, Tag, W, SharedX, 0>(xs_s, xs_v, yq, d));
		}
	}
	final_out = (K_out ? (K_out + col_idx * dl1) : prev)[dl1 - 1];
}

template<std::floating_point T, class Tag, bool SharedX, bool IsRbf>
void run_path_tile_bwd_(
	const T* xs_s, const LaneTile_<T, Tag, 1>* xs_v, const LaneTile_<T, Tag, 1>* ys_v,
	BwdWorkspace_<LaneTile_<T, Tag, 1>>& ws, const LaneTile_<T, Tag, 1>& init_w,
	T* grad1_base, T* grad2_base, uint64_t b0, uint64_t valid, uint64_t a_row,
	bool symmetric, const T* derivs, uint64_t batch2,
	uint64_t d, uint64_t length1, uint64_t length2,
	uint64_t do1, uint64_t do2, T kernel_param
) {
	using Tile = LaneTile_<T, Tag, 1>;
	const Tag desc;
	const uint64_t n1 = length1 - 1, n2 = length2 - 1;
	const uint64_t r1 = 1ULL << do1, r2 = 1ULL << do2;
	const uint64_t dl1 = (n1 << do1) + 1;
	const T s = static_cast<T>(1.0) / static_cast<T>(1ULL << (do1 + do2));
	const T scale_s = kernel_param * s;
	const T neg_inv_sigma = -kernel_param;
	const uint64_t x_rows = IsRbf ? length1 : n1;
	const uint64_t path1_stride = length1 * d, path2_stride = length2 * d;

	const Tile* K = ws.K.get(), *P_in = ws.P.get();
	Tile* Kn = ws.Kn.data(), *Kc = ws.Kc.data(), *Eo = ws.Eo.data(), *En = ws.En.data();
	Tile* Gb = ws.Gb.data(), *C_buf = ws.C.data();
	Tile* Pc = ws.Pc.data(), *Pn = ws.Pn.data(), *Pbar_c = ws.Pbc.data(), *Pbar_n = ws.Pbn.data();
	Tile* xbar = ws.xbar.data(), *ybar_q = ws.ybar_q.data();

	const bool calc_x = (grad1_base != nullptr) || (symmetric && grad2_base != nullptr);
	const bool calc_y = (grad2_base != nullptr) || (symmetric && grad1_base != nullptr);
	if (calc_x) std::memset(xbar, 0, x_rows * d * sizeof(Tile));

	std::memset(Kn, 0, dl1 * sizeof(Tile));
	std::memset(Eo, 0, dl1 * sizeof(Tile));
	Eo[dl1 - 1] = init_w;

	auto add_y_target = [&](T* dst, uint64_t l, T mult, bool is_point) FORCE_INLINE_LAMBDA HWY_ATTR {
		if (!is_point) {
			for (uint64_t k = 0; k < d; ++k) {
				const T v = ybar_q[k].v[l] * mult;
				dst[d + k] += v;
				dst[k] -= v;
			}
		}
		else {
			for (uint64_t k = 0; k < d; ++k) dst[k] += ybar_q[k].v[l] * mult;
		}
	};

	auto scatter_y_col = [&](uint64_t q_idx, bool is_point) HWY_ATTR {
		if (!calc_y) return;
		const T sc = is_point ? static_cast<T>(1) : scale_s;
		for (uint64_t l = 0; l < valid; ++l) {
			const uint64_t b = b0 + l;
			if (symmetric && b < a_row) continue;
			const T d_ab = symmetric ? derivs[a_row * batch2 + b] : static_cast<T>(1);
			if (grad2_base) add_y_target(grad2_base + b * path2_stride + q_idx * d, l, sc * d_ab, is_point);
			if (symmetric && b != a_row && grad1_base)
				add_y_target(grad1_base + b * path1_stride + q_idx * d, l, sc * derivs[b * batch2 + a_row], is_point);
		}
	};

	auto do_rbf_points = [&](uint64_t q_pt, const Tile* P_col, const Tile* Pb_col) HWY_ATTR {
		const Tile* yq = ys_v + q_pt * d;
		const T two_is = static_cast<T>(2.0) * kernel_param;
		if (calc_x && calc_y)
			accum_rbf_xy_<T, Tag, SharedX, true, true>(P_col, Pb_col, xs_s, xs_v, yq, xbar, ybar_q, length1, d, two_is);
		else if (calc_x)
			accum_rbf_xy_<T, Tag, SharedX, true, false>(P_col, Pb_col, xs_s, xs_v, yq, xbar, ybar_q, length1, d, two_is);
		else if (calc_y)
			accum_rbf_xy_<T, Tag, SharedX, false, true>(P_col, Pb_col, xs_s, xs_v, yq, xbar, ybar_q, length1, d, two_is);
		scatter_y_col(q_pt, true);
	};

	if constexpr (IsRbf) {
		if (!P_in) {
			const auto nis = hn::Set(desc, neg_inv_sigma);
			const Tile* yn = ys_v + n2 * d;
			for (uint64_t p = 0; p < length1; ++p)
				hn::Store(rbf_point_val_c_<T, Tag, 1, SharedX, 0>(xs_s, xs_v, yn, p, d, nis), desc, Pn[p].v);
		}
		std::memset(Pbar_n, 0, length1 * sizeof(Tile));
	}

	for (uint64_t q_rev = n2; q_rev > 0; --q_rev) {
		const uint64_t q = q_rev - 1;
		if constexpr (IsRbf) {
			if (P_in) {
				RbfCachedCellOp_<T, Tag> cell_op{ P_in + q * length1, P_in + (q + 1) * length1, s };
				run_bwd_subcols_<T, Tag>(K, Kn, Kc, Eo, En, Gb, C_buf, q, n1, dl1, r1, r2, cell_op);
			}
			else {
				const Tile* yq = ys_v + q * d;
				hn::Store(rbf_point_val_c_<T, Tag, 1, SharedX, 0>(xs_s, xs_v, yq, n1, d, hn::Set(desc, neg_inv_sigma)), desc, Pc[n1].v);
				RbfCellOp_<T, Tag, 1, SharedX, false> cell_op{ xs_s, xs_v, yq, Pc, Pn, d, neg_inv_sigma, s };
				run_bwd_subcols_<T, Tag>(K, Kn, Kc, Eo, En, Gb, C_buf, q, n1, dl1, r1, r2, cell_op);
			}
			std::memset(Pbar_c, 0, length1 * sizeof(Tile));
			const auto sv = hn::Set(desc, s);
			for (uint64_t p = 0; p < n1; ++p) {
				const auto g = hn::Mul(hn::Load(desc, Gb[p].v), sv);
				hn::Store(hn::Add(hn::Load(desc, Pbar_n[p + 1].v), g), desc, Pbar_n[p + 1].v);
				hn::Store(hn::Sub(hn::Load(desc, Pbar_n[p].v), g), desc, Pbar_n[p].v);
				hn::Store(hn::Sub(hn::Load(desc, Pbar_c[p + 1].v), g), desc, Pbar_c[p + 1].v);
				hn::Store(hn::Add(hn::Load(desc, Pbar_c[p].v), g), desc, Pbar_c[p].v);
			}
			do_rbf_points(q + 1, P_in ? (P_in + (q + 1) * length1) : Pn, Pbar_n);
			if (!P_in) std::swap(Pc, Pn);
			std::swap(Pbar_c, Pbar_n);
		}
		else {
			const Tile* yq = ys_v + q * d;
			if (d == 3)
				run_bwd_subcols_<T, Tag>(K, Kn, Kc, Eo, En, Gb, C_buf, q, n1, dl1, r1, r2, LinearCellOp_<T, Tag, 1, SharedX, 3>(xs_s, xs_v, yq, 3));
			else if (d == 2)
				run_bwd_subcols_<T, Tag>(K, Kn, Kc, Eo, En, Gb, C_buf, q, n1, dl1, r1, r2, LinearCellOp_<T, Tag, 1, SharedX, 2>(xs_s, xs_v, yq, 2));
			else
				run_bwd_subcols_<T, Tag>(K, Kn, Kc, Eo, En, Gb, C_buf, q, n1, dl1, r1, r2, LinearCellOp_<T, Tag, 1, SharedX, 0>(xs_s, xs_v, yq, d));

			if (calc_x && calc_y)
				accum_linear_xy_<T, Tag, SharedX, true, true>(Gb, xs_s, xs_v, yq, xbar, ybar_q, n1, d);
			else if (calc_x)
				accum_linear_xy_<T, Tag, SharedX, true, false>(Gb, xs_s, xs_v, yq, xbar, ybar_q, n1, d);
			else if (calc_y)
				accum_linear_xy_<T, Tag, SharedX, false, true>(Gb, xs_s, xs_v, yq, xbar, ybar_q, n1, d);
			scatter_y_col(q, false);
		}
	}
	if constexpr (IsRbf) {
		if (n2 >= 1) do_rbf_points(0, P_in ? P_in : Pn, Pbar_n);
	}

	if (!calc_x) return;
	if constexpr (!SharedX) {
		for (uint64_t l = 0; l < valid; ++l) {
			T* g1 = grad1_base + (b0 + l) * path1_stride;
			for (uint64_t p = 0; p < x_rows; ++p) {
				T* gp = g1 + p * d;
				for (uint64_t k = 0; k < d; ++k) {
					const T v = xbar[p * d + k].v[l];
					if constexpr (!IsRbf) { gp[d + k] += v; gp[k] -= v; }
					else gp[k] += v;
				}
			}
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
					const T v = xpk.v[l];
					if (g1_a) sum1 += (symmetric ? derivs[a_row * batch2 + b] : static_cast<T>(1)) * v;
					if (g2_a && b != a_row) sum2 += derivs[b * batch2 + a_row] * v;
				}
				if constexpr (!IsRbf) {
					if (g1_a) { g1_a[(p + 1) * d + k] += sum1; g1_a[p * d + k] -= sum1; }
					if (g2_a) { g2_a[(p + 1) * d + k] += sum2; g2_a[p * d + k] -= sum2; }
				}
				else {
					if (g1_a) g1_a[p * d + k] += sum1;
					if (g2_a) g2_a[p * d + k] += sum2;
				}
			}
		}
	}
}

//////////////////////////////////////////////////////////////////////////////////////////////
// Top-level drivers and dispatchers for sig_kernel_paths_ and sig_kernel_paths_backprop_
//////////////////////////////////////////////////////////////////////////////////////////////

struct GramTileTask_ { uint64_t a, cg; };

inline std::vector<GramTileTask_> build_gram_tasks_(uint64_t batch1, uint64_t num_col_tiles, uint64_t L, bool symmetric) {
	std::vector<GramTileTask_> tasks;
	tasks.reserve(symmetric ? (batch1 * num_col_tiles + batch1) / 2 : batch1 * num_col_tiles);
	for (uint64_t a = 0; a < batch1; ++a) {
		for (uint64_t cg = symmetric ? (a / L) : 0; cg < num_col_tiles; ++cg) tasks.push_back({ a, cg });
	}
	return tasks;
}

template<std::floating_point T, class Tag, uint64_t W, bool IsRbf>
void run_sig_kernel_paths_fwd_impl_(
	const T* path1, const T* path2, T* out,
	uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, bool transposed_out,
	uint64_t d, uint64_t length1, uint64_t length2,
	uint64_t do1, uint64_t do2, T kernel_param, int n_jobs
) {
	using Tile = LaneTile_<T, Tag, W>;
	constexpr uint64_t L = Tile::L;
	const uint64_t n1 = length1 - 1, n2 = length2 - 1;
	const uint64_t dl1 = (n1 << do1) + 1;
	const uint64_t x_rows = IsRbf ? length1 : n1, y_rows = IsRbf ? length2 : n2;
	const T scale_s = kernel_param / static_cast<T>(1ULL << (do1 + do2));

	if (!is_gram) {
		const uint64_t num_groups = (batch1 + L - 1) / L;
		auto worker = [&](uint64_t g_begin, uint64_t g_end) HWY_ATTR {
			KernelSmallBuf_<Tile, 16384> xs_buf(x_rows * d), ys_buf(y_rows * d);
			FwdWorkspace_<Tile> ws(dl1, n1, length1, do2 > 0, IsRbf);
			for (uint64_t g = g_begin; g < g_end; ++g) {
				const uint64_t b0 = g * L, valid = std::min<uint64_t>(L, batch1 - b0);
				pack_path_lanes_<T, Tag, W>(path1, xs_buf.data(), b0, valid, length1, d, IsRbf, static_cast<T>(1));
				pack_path_lanes_<T, Tag, W>(path2, ys_buf.data(), b0, valid, length2, d, IsRbf, scale_s);
				Tile res;
				run_path_tile_fwd_<T, Tag, W, false, IsRbf>(
					nullptr, xs_buf.data(), ys_buf.data(),
					ws.prev.data(), ws.cur.data(), ws.A.data(), ws.B.data(), ws.Pc.data(), ws.Pn.data(),
					nullptr, nullptr, d, length1, length2, do1, do2, kernel_param, res);
				for (uint64_t l = 0; l < valid; ++l) out[b0 + l] = res.v[l];
			}
		};
		if (num_groups <= 1 || n_jobs == 1) worker(0, num_groups);
		else spawn_batch_threads(num_groups, n_jobs, worker);
		return;
	}

	uint64_t num_col_tiles = 0, y_tile_elems = 0;
	auto y_tiles = pack_gram_y_tiles_<T, Tag, W>(path2, batch2, length2, d, IsRbf, scale_s, num_col_tiles, y_tile_elems);
	auto tasks = build_gram_tasks_(batch1, num_col_tiles, L, symmetric);
	const uint64_t n_tasks = tasks.size();

	auto worker = [&](uint64_t t_begin, uint64_t t_end) HWY_ATTR {
		KernelSmallBuf_<T, 8192> xs_buf(x_rows * d);
		FwdWorkspace_<Tile> ws(dl1, n1, length1, do2 > 0, IsRbf);
		uint64_t cached_a = UINT64_MAX;
		for (uint64_t ti = t_begin; ti < t_end; ++ti) {
			const uint64_t a = tasks[ti].a, cg = tasks[ti].cg;
			if (a != cached_a) {
				pack_single_path_(path1 + a * length1 * d, xs_buf.data(), length1, d, IsRbf);
				cached_a = a;
			}
			const uint64_t b0 = cg * L, valid = std::min<uint64_t>(L, batch2 - b0);
			Tile res;
			run_path_tile_fwd_<T, Tag, W, true, IsRbf>(
				xs_buf.data(), nullptr, y_tiles.get() + cg * y_tile_elems,
				ws.prev.data(), ws.cur.data(), ws.A.data(), ws.B.data(), ws.Pc.data(), ws.Pn.data(),
				nullptr, nullptr, d, length1, length2, do1, do2, kernel_param, res);
			for (uint64_t l = 0; l < valid; ++l) {
				const uint64_t b = b0 + l;
				if (symmetric && b < a) continue;
				if (transposed_out) out[b * batch1 + a] = res.v[l];
				else {
					out[a * batch2 + b] = res.v[l];
					if (symmetric && b != a) out[b * batch2 + a] = res.v[l];
				}
			}
		}
	};
	if (n_tasks <= 1 || n_jobs == 1) worker(0, n_tasks);
	else spawn_batch_threads(n_tasks, n_jobs, worker);
}

template<std::floating_point T, class Tag, bool IsRbf>
void run_sig_kernel_paths_bwd_impl_(
	const T* path1, const T* path2, const T* derivs, T* grad1, T* grad2,
	uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, bool transposed_out,
	uint64_t d, uint64_t length1, uint64_t length2,
	uint64_t do1, uint64_t do2, T kernel_param, int n_jobs
) {
	using Tile = LaneTile_<T, Tag, 1>;
	constexpr uint64_t L = Tile::L;
	const uint64_t n1 = length1 - 1, n2 = length2 - 1;
	const uint64_t dl1 = (n1 << do1) + 1, dl2 = (n2 << do2) + 1;
	const uint64_t x_rows = IsRbf ? length1 : n1, y_rows = IsRbf ? length2 : n2;
	const T scale_s = kernel_param / static_cast<T>(1ULL << (do1 + do2));
	const bool need_x = grad1 != nullptr, need_y = grad2 != nullptr;
	const bool cache_p = IsRbf && (length1 <= UINT64_MAX / length2) && (length1 * length2 <= (32ULL << 20) / sizeof(Tile));

	if (!is_gram) {
		const uint64_t num_groups = (batch1 + L - 1) / L;
		auto worker = [&](uint64_t g_begin, uint64_t g_end) HWY_ATTR {
			KernelSmallBuf_<Tile, 16384> xs_buf(x_rows * d), ys_buf(y_rows * d);
			BwdWorkspace_<Tile> ws(dl1, dl2, n1, length1, length2, x_rows, d, do2 > 0, IsRbf, cache_p, need_x, need_y);
			for (uint64_t g = g_begin; g < g_end; ++g) {
				const uint64_t b0 = g * L, valid = std::min<uint64_t>(L, batch1 - b0);
				pack_path_lanes_<T, Tag, 1>(path1, xs_buf.data(), b0, valid, length1, d, IsRbf, static_cast<T>(1));
				pack_path_lanes_<T, Tag, 1>(path2, ys_buf.data(), b0, valid, length2, d, IsRbf, scale_s);
				Tile dummy_out, init_w;
				run_path_tile_fwd_<T, Tag, 1, false, IsRbf>(
					nullptr, xs_buf.data(), ys_buf.data(), nullptr, nullptr, ws.A.data(), ws.B.data(),
					ws.Pc.data(), ws.Pn.data(), ws.K.get(), ws.P.get(), d, length1, length2, do1, do2, kernel_param, dummy_out);
				std::memset(&init_w, 0, sizeof(Tile));
				for (uint64_t l = 0; l < valid; ++l) init_w.v[l] = derivs[b0 + l];
				run_path_tile_bwd_<T, Tag, false, IsRbf>(
					nullptr, xs_buf.data(), ys_buf.data(), ws, init_w,
					grad1, grad2, b0, valid, 0, false, derivs, batch2, d, length1, length2, do1, do2, kernel_param);
			}
		};
		if (num_groups <= 1 || n_jobs == 1) worker(0, num_groups);
		else spawn_batch_threads(num_groups, n_jobs, worker);
		return;
	}

	uint64_t num_col_tiles = 0, y_tile_elems = 0;
	auto y_tiles = pack_gram_y_tiles_<T, Tag, 1>(path2, batch2, length2, d, IsRbf, scale_s, num_col_tiles, y_tile_elems);
	auto tasks = build_gram_tasks_(batch1, num_col_tiles, L, symmetric);
	const uint64_t n_tasks = tasks.size();
	const int req_threads = std::max(1, n_jobs > 0 ? n_jobs : static_cast<int>(get_max_threads()) + 1 + n_jobs);
	const uint64_t num_workers = (n_jobs == 1 || n_tasks <= 1) ? 1 : std::min<uint64_t>(static_cast<uint64_t>(req_threads), n_tasks);

	auto run_range = [&](uint64_t t_begin, uint64_t t_end, T* g1_dst, T* g2_dst) HWY_ATTR {
		KernelSmallBuf_<T, 8192> xs_buf(x_rows * d);
		const bool calc_x = (g1_dst != nullptr) || (symmetric && g2_dst != nullptr);
		const bool calc_y = (g2_dst != nullptr) || (symmetric && g1_dst != nullptr);
		BwdWorkspace_<Tile> ws(dl1, dl2, n1, length1, length2, x_rows, d, do2 > 0, IsRbf, cache_p, calc_x, calc_y);
		uint64_t cached_a = UINT64_MAX;
		for (uint64_t ti = t_begin; ti < t_end; ++ti) {
			const uint64_t a = tasks[ti].a, cg = tasks[ti].cg;
			if (a != cached_a) {
				pack_single_path_(path1 + a * length1 * d, xs_buf.data(), length1, d, IsRbf);
				cached_a = a;
			}
			const uint64_t b0 = cg * L, valid = std::min<uint64_t>(L, batch2 - b0);
			Tile dummy_out, init_w;
			run_path_tile_fwd_<T, Tag, 1, true, IsRbf>(
				xs_buf.data(), nullptr, y_tiles.get() + cg * y_tile_elems, nullptr, nullptr,
				ws.A.data(), ws.B.data(), ws.Pc.data(), ws.Pn.data(), ws.K.get(), ws.P.get(),
				d, length1, length2, do1, do2, kernel_param, dummy_out);
			std::memset(&init_w, 0, sizeof(Tile));
			for (uint64_t l = 0; l < valid; ++l) {
				const uint64_t b = b0 + l;
				if (symmetric) init_w.v[l] = (b >= a) ? static_cast<T>(1) : static_cast<T>(0);
				else init_w.v[l] = transposed_out ? derivs[b * batch1 + a] : derivs[a * batch2 + b];
			}
			run_path_tile_bwd_<T, Tag, true, IsRbf>(
				xs_buf.data(), nullptr, y_tiles.get() + cg * y_tile_elems, ws, init_w,
				g1_dst, g2_dst, b0, valid, a, symmetric, derivs, batch2, d, length1, length2, do1, do2, kernel_param);
		}
	};

	if (num_workers == 1) {
		run_range(0, n_tasks, grad1, grad2);
		return;
	}

	const uint64_t g1_size = need_x ? batch1 * length1 * d : 0;
	const uint64_t g2_size = need_y ? batch2 * length2 * d : 0;
	std::vector<std::vector<T>> loc_g1(num_workers), loc_g2(num_workers);
	const uint64_t chunk = (n_tasks + num_workers - 1) / num_workers;
	auto par_worker = [&](uint64_t w_begin, uint64_t w_end) HWY_ATTR {
		for (uint64_t wi = w_begin; wi < w_end; ++wi) {
			const uint64_t tb = wi * chunk, te = std::min<uint64_t>(n_tasks, tb + chunk);
			if (tb >= te) continue;
			if (need_x) loc_g1[wi].assign(g1_size, static_cast<T>(0));
			if (need_y) loc_g2[wi].assign(g2_size, static_cast<T>(0));
			run_range(tb, te, need_x ? loc_g1[wi].data() : nullptr, need_y ? loc_g2[wi].data() : nullptr);
		}
	};
	spawn_batch_threads(num_workers, n_jobs, par_worker);
	for (uint64_t wi = 0; wi < num_workers; ++wi) {
		if (need_x && !loc_g1[wi].empty())
			for (uint64_t idx = 0; idx < g1_size; ++idx) grad1[idx] += loc_g1[wi][idx];
		if (need_y && !loc_g2[wi].empty())
			for (uint64_t idx = 0; idx < g2_size; ++idx) grad2[idx] += loc_g2[wi][idx];
	}
}

template<std::floating_point T, bool IsRbf>
void dispatch_path_fwd_width_(
	const T* path1, const T* path2, T* out,
	uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, bool transposed_out,
	uint64_t d, uint64_t length1, uint64_t length2,
	uint64_t do1, uint64_t do2, T kernel_param, int n_jobs
) {
	const uint64_t lane_batch = is_gram ? batch2 : batch1;
	if (lane_batch == 1) {
		run_sig_kernel_paths_fwd_impl_<T, hn::CappedTag<T, 1>, 1, IsRbf>(
			path1, path2, out, batch1, batch2, is_gram, symmetric, transposed_out, d, length1, length2, do1, do2, kernel_param, n_jobs);
		return;
	}
	if constexpr (full_vec_lanes<T> > vec_batch_lanes<T>) {
		if (lane_batch <= vec_batch_lanes<T>) {
			run_sig_kernel_paths_fwd_impl_<T, Simd<T>, 1, IsRbf>(
				path1, path2, out, batch1, batch2, is_gram, symmetric, transposed_out, d, length1, length2, do1, do2, kernel_param, n_jobs);
			return;
		}
	}
#if !HWY_HAVE_SCALABLE
	if (should_use_w2_<T>(batch1, batch2, is_gram, symmetric, n_jobs)) {
		run_sig_kernel_paths_fwd_impl_<T, FullSimd<T>, 2, IsRbf>(
			path1, path2, out, batch1, batch2, is_gram, symmetric, transposed_out, d, length1, length2, do1, do2, kernel_param, n_jobs);
		return;
	}
#endif
	run_sig_kernel_paths_fwd_impl_<T, FullSimd<T>, 1, IsRbf>(
		path1, path2, out, batch1, batch2, is_gram, symmetric, transposed_out, d, length1, length2, do1, do2, kernel_param, n_jobs);
}

template<std::floating_point T, bool IsRbf>
void dispatch_path_bwd_width_(
	const T* path1, const T* path2, const T* derivs, T* grad1, T* grad2,
	uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, bool transposed_out,
	uint64_t d, uint64_t length1, uint64_t length2,
	uint64_t do1, uint64_t do2, T kernel_param, int n_jobs
) {
	constexpr uint64_t kMaxGridBytes = 64ULL << 20;
	const uint64_t dl1 = ((length1 - 1) << do1) + 1;
	const uint64_t dl2 = ((length2 - 1) << do2) + 1;
	const uint64_t cell_bytes = (dl1 <= UINT64_MAX / dl2 && dl1 * dl2 <= UINT64_MAX / sizeof(T))
		? dl1 * dl2 * sizeof(T) : UINT64_MAX;
	const uint64_t lane_batch = is_gram ? batch2 : batch1;

	if (lane_batch == 1 || cell_bytes > kMaxGridBytes / std::max<uint64_t>(1, vec_batch_lanes<T>)) {
		run_sig_kernel_paths_bwd_impl_<T, hn::CappedTag<T, 1>, IsRbf>(
			path1, path2, derivs, grad1, grad2, batch1, batch2, is_gram, symmetric, transposed_out, d, length1, length2, do1, do2, kernel_param, n_jobs);
		return;
	}
	if constexpr (full_vec_lanes<T> > vec_batch_lanes<T>) {
		if (lane_batch <= vec_batch_lanes<T> || cell_bytes > kMaxGridBytes / full_vec_lanes<T>) {
			run_sig_kernel_paths_bwd_impl_<T, Simd<T>, IsRbf>(
				path1, path2, derivs, grad1, grad2, batch1, batch2, is_gram, symmetric, transposed_out, d, length1, length2, do1, do2, kernel_param, n_jobs);
			return;
		}
	}
	run_sig_kernel_paths_bwd_impl_<T, FullSimd<T>, IsRbf>(
		path1, path2, derivs, grad1, grad2, batch1, batch2, is_gram, symmetric, transposed_out, d, length1, length2, do1, do2, kernel_param, n_jobs);
}

template<std::floating_point T>
void sig_kernel_paths_(
	const T* path1, const T* path2, T* out,
	uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric,
	uint64_t dimension, uint64_t length1, uint64_t length2,
	uint64_t dyadic_order_1, uint64_t dyadic_order_2,
	int kernel_type, T kernel_param, int n_jobs
) {
	validate_path_kernel_args_(dimension, length1, length2, dyadic_order_1, dyadic_order_2, kernel_type, kernel_param);
	if (batch1 == 0 || batch2 == 0) return;

	if (length1 == 1 || length2 == 1) {
		std::fill_n(out, is_gram ? batch1 * batch2 : batch1, static_cast<T>(1));
		return;
	}
	if (symmetric && (!is_gram || batch1 != batch2 || length1 != length2 || dyadic_order_1 != dyadic_order_2))
		symmetric = false;

	const uint64_t dl1 = ((length1 - 1) << dyadic_order_1) + 1;
	const uint64_t dl2 = ((length2 - 1) << dyadic_order_2) + 1;
	if (!is_gram && batch1 == 1 && kernel_type == 0 && dl1 + dl2 <= 8192) {
		out[0] = sig_kernel_single_linear_antidiag_(path1, path2, dimension, length1, length2, dyadic_order_1, dyadic_order_2, kernel_param);
		return;
	}

	bool transposed_out = false;
	if (!is_gram && dl1 > dl2) {
		std::swap(path1, path2); std::swap(length1, length2); std::swap(dyadic_order_1, dyadic_order_2);
	}
	else if (is_gram && !symmetric && batch2 < full_vec_lanes<T> && batch1 > batch2) {
		std::swap(path1, path2); std::swap(batch1, batch2);
		std::swap(length1, length2); std::swap(dyadic_order_1, dyadic_order_2);
		transposed_out = true;
	}

	if (kernel_type == 0)
		dispatch_path_fwd_width_<T, false>(path1, path2, out, batch1, batch2, is_gram, symmetric, transposed_out,
			dimension, length1, length2, dyadic_order_1, dyadic_order_2, kernel_param, n_jobs);
	else
		dispatch_path_fwd_width_<T, true>(path1, path2, out, batch1, batch2, is_gram, symmetric, transposed_out,
			dimension, length1, length2, dyadic_order_1, dyadic_order_2, kernel_param, n_jobs);
}

template<std::floating_point T>
void sig_kernel_paths_backprop_(
	const T* path1, const T* path2, const T* derivs, T* grad1, T* grad2,
	uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric,
	uint64_t dimension, uint64_t length1, uint64_t length2,
	uint64_t dyadic_order_1, uint64_t dyadic_order_2,
	int kernel_type, T kernel_param, int n_jobs
) {
	validate_path_kernel_args_(dimension, length1, length2, dyadic_order_1, dyadic_order_2, kernel_type, kernel_param);
	if (batch1 == 0 || batch2 == 0 || (!grad1 && !grad2)) return;

	if (grad1) std::fill_n(grad1, batch1 * length1 * dimension, static_cast<T>(0));
	if (grad2) std::fill_n(grad2, batch2 * length2 * dimension, static_cast<T>(0));
	if (length1 == 1 || length2 == 1) return;

	if (symmetric && (!is_gram || batch1 != batch2 || length1 != length2 || dyadic_order_1 != dyadic_order_2))
		symmetric = false;

	const uint64_t dl1 = ((length1 - 1) << dyadic_order_1) + 1;
	const uint64_t dl2 = ((length2 - 1) << dyadic_order_2) + 1;
	bool transposed_out = false;
	if (!is_gram && dl1 > dl2) {
		std::swap(path1, path2); std::swap(grad1, grad2);
		std::swap(length1, length2); std::swap(dyadic_order_1, dyadic_order_2);
	}
	else if (is_gram && !symmetric && batch2 < full_vec_lanes<T> && batch1 > batch2) {
		std::swap(path1, path2); std::swap(grad1, grad2); std::swap(batch1, batch2);
		std::swap(length1, length2); std::swap(dyadic_order_1, dyadic_order_2);
		transposed_out = true;
	}

	if (kernel_type == 0)
		dispatch_path_bwd_width_<T, false>(path1, path2, derivs, grad1, grad2, batch1, batch2, is_gram, symmetric, transposed_out,
			dimension, length1, length2, dyadic_order_1, dyadic_order_2, kernel_param, n_jobs);
	else
		dispatch_path_bwd_width_<T, true>(path1, path2, derivs, grad1, grad2, batch1, batch2, is_gram, symmetric, transposed_out,
			dimension, length1, length2, dyadic_order_1, dyadic_order_2, kernel_param, n_jobs);
}

}  // namespace HWY_NAMESPACE
}  // namespace cpsig
HWY_AFTER_NAMESPACE();
#endif
