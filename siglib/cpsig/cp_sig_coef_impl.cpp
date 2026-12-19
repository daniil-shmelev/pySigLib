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

#include "cppch.h"
#include "cp_simd_config.h"
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "cp_sig_coef_impl.cpp"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "cpsig.h"
#include "cp_sig_coef.h"
#include "macros.h"
#include "cp_simd-inl.h"
#include <array>

HWY_BEFORE_NAMESPACE();
namespace cpsig {
namespace HWY_NAMESPACE {

constexpr uint64_t k_horner_stack_deg = 24;
constexpr uint64_t k_horner_precomp_stack = 2048;
constexpr uint64_t k_horner_precomp_cap = 32768;

template<class T, uint64_t StackCap>
struct SmallBuf_ {
	alignas(64) std::array<T, StackCap> stack;
	std::vector<T> heap;
	T* ptr = stack.data();
	explicit SmallBuf_(uint64_t n) {
		if (n > StackCap) { heap.resize(n); ptr = heap.data(); }
	}
	T* data() { return ptr; }
};

template<class T>
FORCE_INLINE void fill_inv_fact_(T* ovf, T* signed_ovf, uint64_t max_degree) {
	ovf[0] = T(1);
	if (signed_ovf) signed_ovf[0] = T(1);
	T sgn = T(-1);
	for (uint64_t i = 1; i <= max_degree; ++i, sgn = -sgn) {
		ovf[i] = ovf[i - 1] / T(i);
		if (signed_ovf) signed_ovf[i] = sgn * ovf[i];
	}
}

template<class T>
FORCE_INLINE T load_seg_dx_(
	const T* path, uint64_t t, uint64_t c, uint64_t dim, uint64_t aug_dim,
	bool time_aug, bool lead_lag, T dt
) {
	if (time_aug && c == aug_dim - 1) return dt;
	if (!lead_lag) return path[t * dim + c] - path[(t - 1) * dim + c];
	const bool lead = c >= dim;
	const uint64_t r0 = (t - 1 + lead) >> 1, r1 = (t + lead) >> 1;
	if (r0 == r1) return T(0);
	const uint64_t col = lead ? c - dim : c;
	return path[r1 * dim + col] - path[r0 * dim + col];
}

template<class T>
FORCE_INLINE void scatter_seg_grad_(
	T* out, uint64_t t, uint64_t c, T val, uint64_t dim, uint64_t aug_dim,
	bool time_aug, bool lead_lag
) {
	if (time_aug && c == aug_dim - 1) return;
	if (!lead_lag) { out[t * dim + c] += val; out[(t - 1) * dim + c] -= val; return; }
	const bool lead = c >= dim;
	const uint64_t r0 = (t - 1 + lead) >> 1, r1 = (t + lead) >> 1;
	if (r0 == r1) return;
	const uint64_t col = lead ? c - dim : c;
	out[r1 * dim + col] += val;
	out[r0 * dim + col] -= val;
}

template<class T>
HWY_ATTR void precompute_group_dx_(
	const T* gp, uint64_t flat_path_len, uint64_t count, uint64_t length, uint64_t segments,
	uint64_t dim, uint64_t aug_dim, bool time_aug, bool lead_lag, T dt, T* HWY_RESTRICT dx_grp
) {
	constexpr uint64_t lanes = vec_batch_lanes<T>;
	if (!lead_lag) {
		for (uint64_t s = 0; s < segments; ++s) {
			T* row = dx_grp + s * aug_dim * lanes;
			for (uint64_t c = 0; c < dim; ++c) {
				T* dst = row + c * lanes;
				const T* p0 = gp + s * dim + c, *p1 = p0 + dim;
				for (uint64_t l = 0; l < count; ++l) dst[l] = p1[l * flat_path_len] - p0[l * flat_path_len];
				for (uint64_t l = count; l < lanes; ++l) dst[l] = T(0);
			}
			if (time_aug) std::fill_n(row + dim * lanes, lanes, dt);
		}
		return;
	}
	for (uint64_t k = 0; k + 1 < length; ++k) {
		T* row_even = dx_grp + (2 * k) * aug_dim * lanes;
		T* row_odd = dx_grp + (2 * k + 1) * aug_dim * lanes;
		for (uint64_t c = 0; c < dim; ++c) {
			T* d_lead = row_even + (dim + c) * lanes, *d_lag = row_odd + c * lanes;
			std::fill_n(row_even + c * lanes, lanes, T(0));
			std::fill_n(row_odd + (dim + c) * lanes, lanes, T(0));
			const T* p0 = gp + k * dim + c, *p1 = p0 + dim;
			for (uint64_t l = 0; l < count; ++l) {
				const T dv = p1[l * flat_path_len] - p0[l * flat_path_len];
				d_lead[l] = dv;
				d_lag[l] = dv;
			}
			for (uint64_t l = count; l < lanes; ++l) { d_lead[l] = T(0); d_lag[l] = T(0); }
		}
		if (time_aug) {
			std::fill_n(row_even + 2 * dim * lanes, lanes, dt);
			std::fill_n(row_odd + 2 * dim * lanes, lanes, dt);
		}
	}
}

template<class T>
HWY_ATTR void scatter_group_grad_(
	const T* HWY_RESTRICT grad_grp, T* HWY_RESTRICT gout, uint64_t flat_path_len, uint64_t count,
	uint64_t length, uint64_t segments, uint64_t dim, uint64_t aug_dim, bool lead_lag
) {
	constexpr uint64_t lanes = vec_batch_lanes<T>;
	for (uint64_t l = 0; l < count; ++l) {
		T* op = gout + l * flat_path_len;
		for (uint64_t c = 0; c < dim; ++c) {
			T prev = T(0);
			for (uint64_t k = 0; k + 1 < length; ++k) {
				const T next = !lead_lag
					? grad_grp[(k * aug_dim + c) * lanes + l]
					: grad_grp[((2 * k) * aug_dim + dim + c) * lanes + l]
					  + grad_grp[((2 * k + 1) * aug_dim + c) * lanes + l];
				op[k * dim + c] = prev - next;
				prev = next;
			}
			op[(length - 1) * dim + c] = prev;
		}
	}
}

template<class T, uint64_t FixedDeg>
HWY_ATTR void horner_fwd_precomp_(
	const T* HWY_RESTRICT dx_grp, const uint64_t* indices, uint64_t dyn_deg,
	uint64_t segments, uint64_t aug_dim, const T* ovf, T* HWY_RESTRICT coefs
) {
	const Simd<T> d;
	constexpr uint64_t lanes = vec_batch_lanes<T>;
	const uint64_t row_stride = aug_dim * lanes;
	if constexpr (FixedDeg >= 1 && FixedDeg <= 4) {
		uint64_t off[FixedDeg];
		for (uint64_t i = 0; i < FixedDeg; ++i) off[i] = indices[i] * lanes;
		hn::Vec<Simd<T>> cv[FixedDeg + 1];
		auto prod = hn::Set(d, T(1));
		for (uint64_t i = 0; i < FixedDeg; ++i) {
			prod = hn::Mul(prod, hn::LoadU(d, dx_grp + off[i]));
			cv[i + 1] = hn::Mul(prod, hn::Set(d, ovf[i + 1]));
		}
		const T* row = dx_grp + row_stride;
		for (uint64_t s = 1; s < segments; ++s, row += row_stride) {
			hn::Vec<Simd<T>> dv[FixedDeg];
			for (uint64_t i = 0; i < FixedDeg; ++i) dv[i] = hn::LoadU(d, row + off[i]);
			for (uint64_t i = FixedDeg; i > 0; --i) {
				auto acc = hn::Set(d, ovf[i]);
				for (uint64_t j = 0; j + 1 < i; ++j)
					acc = hn::MulAdd(acc, dv[j], hn::Mul(cv[j + 1], hn::Set(d, ovf[i - j - 1])));
				cv[i] = hn::MulAdd(acc, dv[i - 1], cv[i]);
			}
		}
		for (uint64_t i = 1; i <= FixedDeg; ++i) hn::StoreU(cv[i], d, coefs + i * lanes);
		return;
	}
	const uint64_t deg = FixedDeg ? FixedDeg : dyn_deg;
	auto prod = hn::Set(d, T(1));
	for (uint64_t i = 0; i < deg; ++i) {
		prod = hn::Mul(prod, hn::LoadU(d, dx_grp + indices[i] * lanes));
		hn::StoreU(hn::Mul(prod, hn::Set(d, ovf[i + 1])), d, coefs + (i + 1) * lanes);
	}
	const T* row = dx_grp + row_stride;
	for (uint64_t s = 1; s < segments; ++s, row += row_stride) {
		for (uint64_t i = deg; i > 0; --i) {
			auto acc = hn::Set(d, ovf[i]);
			for (uint64_t j = 0; j + 1 < i; ++j)
				acc = hn::MulAdd(acc, hn::LoadU(d, row + indices[j] * lanes),
					hn::Mul(hn::LoadU(d, coefs + (j + 1) * lanes), hn::Set(d, ovf[i - j - 1])));
			T* dst = coefs + i * lanes;
			hn::StoreU(hn::MulAdd(acc, hn::LoadU(d, row + indices[i - 1] * lanes), hn::LoadU(d, dst)), d, dst);
		}
	}
}

template<class T, uint64_t FixedDeg>
HWY_ATTR void horner_bwd_precomp_(
	const T* HWY_RESTRICT dx_grp, T* HWY_RESTRICT grad_grp, const uint64_t* indices, uint64_t dyn_deg,
	uint64_t segments, uint64_t aug_dim, const T* ovf, const T* signed_ovf,
	T* HWY_RESTRICT c_buf, T* HWY_RESTRICT d_buf, T* HWY_RESTRICT states
) {
	const Simd<T> d;
	constexpr uint64_t lanes = vec_batch_lanes<T>;
	const uint64_t row_stride = aug_dim * lanes;
	const auto zero = hn::Zero(d);

	if constexpr (FixedDeg >= 1 && FixedDeg <= 4) {
		uint64_t off[FixedDeg];
		hn::Vec<Simd<T>> cv[FixedDeg + 1], adj[FixedDeg];
		for (uint64_t i = 0; i < FixedDeg; ++i) {
			off[i] = indices[i] * lanes;
			cv[i + 1] = hn::LoadU(d, c_buf + (i + 1) * lanes);
			adj[i] = hn::LoadU(d, d_buf + i * lanes);
		}
		for (uint64_t s = segments; s-- > 0;) {
			const T* row = dx_grp + s * row_stride;
			T* grow = grad_grp + s * row_stride;
			hn::Vec<Simd<T>> dv[FixedDeg], upd[FixedDeg], st_arr[FixedDeg];
			for (uint64_t i = 0; i < FixedDeg; ++i) {
				dv[i] = hn::LoadU(d, row + off[i]);
				upd[i] = zero;
			}
			if (s == 0) {
				for (uint64_t i = 1; i <= FixedDeg; ++i) cv[i] = zero;
			} else {
				for (uint64_t i = FixedDeg; i > 0; --i) {
					auto acc = hn::Set(d, signed_ovf[i]);
					for (uint64_t j = 0; j + 1 < i; ++j)
						acc = hn::MulAdd(acc, dv[j], hn::Mul(cv[j + 1], hn::Set(d, signed_ovf[i - j - 1])));
					cv[i] = hn::MulAdd(acc, dv[i - 1], cv[i]);
				}
			}
			for (uint64_t i = 1; i <= FixedDeg; ++i) {
				auto st = hn::Set(d, ovf[i]);
				st_arr[0] = st;
				for (uint64_t j = 0; j + 1 < i; ++j) {
					st = hn::MulAdd(st, dv[j], hn::Mul(cv[j + 1], hn::Set(d, ovf[i - j - 1])));
					st_arr[j + 1] = st;
				}
				const auto out_d = adj[i - 1];
				upd[i - 1] = hn::MulAdd(out_d, st, upd[i - 1]);
				auto sd = hn::Mul(out_d, dv[i - 1]);
				for (uint64_t j = i - 1; j-- > 0;) {
					upd[j] = hn::MulAdd(sd, st_arr[j], upd[j]);
					adj[j] = hn::MulAdd(sd, hn::Set(d, ovf[i - j - 1]), adj[j]);
					sd = hn::Mul(sd, dv[j]);
				}
			}
			for (uint64_t k = 0; k < FixedDeg; ++k) {
				T* gdst = grow + off[k];
				hn::StoreU(hn::Add(hn::LoadU(d, gdst), upd[k]), d, gdst);
			}
		}
		return;
	}

	const uint64_t deg = FixedDeg ? FixedDeg : dyn_deg;
	for (uint64_t s = segments; s-- > 0;) {
		const T* row = dx_grp + s * row_stride;
		T* grow = grad_grp + s * row_stride;
		if (s == 0) {
			for (uint64_t i = 1; i <= deg; ++i) hn::StoreU(zero, d, c_buf + i * lanes);
		} else {
			for (uint64_t i = deg; i > 0; --i) {
				auto acc = hn::Set(d, signed_ovf[i]);
				for (uint64_t j = 0; j + 1 < i; ++j)
					acc = hn::MulAdd(acc, hn::LoadU(d, row + indices[j] * lanes),
						hn::Mul(hn::LoadU(d, c_buf + (j + 1) * lanes), hn::Set(d, signed_ovf[i - j - 1])));
				T* dst = c_buf + i * lanes;
				hn::StoreU(hn::MulAdd(acc, hn::LoadU(d, row + indices[i - 1] * lanes), hn::LoadU(d, dst)), d, dst);
			}
		}
		for (uint64_t i = 1; i <= deg; ++i) {
			auto st = hn::Set(d, ovf[i]);
			hn::StoreU(st, d, states);
			for (uint64_t j = 0; j + 1 < i; ++j) {
				st = hn::MulAdd(st, hn::LoadU(d, row + indices[j] * lanes),
					hn::Mul(hn::LoadU(d, c_buf + (j + 1) * lanes), hn::Set(d, ovf[i - j - 1])));
				hn::StoreU(st, d, states + (j + 1) * lanes);
			}
			const auto out_d = hn::LoadU(d, d_buf + (i - 1) * lanes);
			T* glast = grow + indices[i - 1] * lanes;
			hn::StoreU(hn::MulAdd(out_d, st, hn::LoadU(d, glast)), d, glast);
			auto sd = hn::Mul(out_d, hn::LoadU(d, row + indices[i - 1] * lanes));
			for (uint64_t j = i - 1; j-- > 0;) {
				T* gj = grow + indices[j] * lanes;
				hn::StoreU(hn::MulAdd(sd, hn::LoadU(d, states + j * lanes), hn::LoadU(d, gj)), d, gj);
				T* dj = d_buf + j * lanes;
				hn::StoreU(hn::MulAdd(sd, hn::Set(d, ovf[i - j - 1]), hn::LoadU(d, dj)), d, dj);
				sd = hn::Mul(sd, hn::LoadU(d, row + indices[j] * lanes));
			}
		}
	}
}

template<class T, bool WordMode>
FORCE_INLINE void load_dx_lanes_(
	const T* base_path, uint64_t flat_path_len, uint64_t count,
	const uint64_t* indices, const uint64_t* const* wptr, uint64_t deg,
	uint64_t t, uint64_t dim, uint64_t aug_dim, bool plain, bool time_aug, bool lead_lag, T dt, T* incr
) {
	constexpr uint64_t lanes = vec_batch_lanes<T>;
	if (plain) {
		const T* b0 = base_path + (t - 1) * dim, *b1 = b0 + dim;
		for (uint64_t i = 0; i < deg; ++i) {
			T* dst = incr + i * lanes;
			if constexpr (!WordMode) {
				const uint64_t c = indices[i];
				for (uint64_t l = 0; l < count; ++l) dst[l] = b1[l * flat_path_len + c] - b0[l * flat_path_len + c];
			} else {
				for (uint64_t l = 0; l < count; ++l) { const uint64_t c = wptr[l][i]; dst[l] = b1[c] - b0[c]; }
			}
		}
		return;
	}
	for (uint64_t i = 0; i < deg; ++i) {
		T* dst = incr + i * lanes;
		for (uint64_t l = 0; l < count; ++l) {
			const uint64_t c = WordMode ? wptr[l][i] : indices[i];
			const T* xp = WordMode ? base_path : base_path + l * flat_path_len;
			dst[l] = load_seg_dx_(xp, t, c, dim, aug_dim, time_aug, lead_lag, dt);
		}
	}
}

// Streaming SIMD Horner (handles both batch-SIMD fallback when L*D > precomp cap and word-SIMD for B < lanes, incl. cnt == 1).
template<class T, bool WordMode>
HWY_ATTR void horner_fwd_stream_simd_(
	const T* base_path, uint64_t flat_path_len, uint64_t count,
	const uint64_t* indices, const uint64_t* const* wptr, uint64_t deg,
	uint64_t segments, uint64_t dim, uint64_t aug_dim, bool plain, bool time_aug, bool lead_lag, T dt,
	const T* ovf, T* HWY_RESTRICT coefs, T* HWY_RESTRICT incr
) {
	const Simd<T> d;
	constexpr uint64_t lanes = vec_batch_lanes<T>;
	load_dx_lanes_<T, WordMode>(base_path, flat_path_len, count, indices, wptr, deg, 1, dim, aug_dim, plain, time_aug, lead_lag, dt, incr);
	auto prod = hn::Set(d, T(1));
	for (uint64_t i = 0; i < deg; ++i) {
		prod = hn::Mul(prod, hn::LoadU(d, incr + i * lanes));
		hn::StoreU(hn::Mul(prod, hn::Set(d, ovf[i + 1])), d, coefs + (i + 1) * lanes);
	}
	for (uint64_t t = 2; t <= segments; ++t) {
		load_dx_lanes_<T, WordMode>(base_path, flat_path_len, count, indices, wptr, deg, t, dim, aug_dim, plain, time_aug, lead_lag, dt, incr);
		for (uint64_t i = deg; i > 0; --i) {
			auto acc = hn::Set(d, ovf[i]);
			for (uint64_t j = 0; j + 1 < i; ++j)
				acc = hn::MulAdd(acc, hn::LoadU(d, incr + j * lanes),
					hn::Mul(hn::LoadU(d, coefs + (j + 1) * lanes), hn::Set(d, ovf[i - j - 1])));
			T* dst = coefs + i * lanes;
			hn::StoreU(hn::MulAdd(acc, hn::LoadU(d, incr + (i - 1) * lanes), hn::LoadU(d, dst)), d, dst);
		}
	}
}

template<class T, bool WordMode>
HWY_ATTR void horner_bwd_stream_simd_(
	const T* base_path, T* base_out, uint64_t flat_path_len, uint64_t count,
	const uint64_t* indices, const uint64_t* const* wptr, uint64_t deg,
	uint64_t segments, uint64_t dim, uint64_t aug_dim, bool plain, bool time_aug, bool lead_lag, T dt,
	const T* ovf, const T* signed_ovf,
	T* HWY_RESTRICT c_buf, T* HWY_RESTRICT d_buf, T* HWY_RESTRICT incr,
	T* HWY_RESTRICT states, T* HWY_RESTRICT cur_upd, T* HWY_RESTRICT prev_upd
) {
	const Simd<T> d;
	constexpr uint64_t lanes = vec_batch_lanes<T>;
	const auto zero = hn::Zero(d);
	for (uint64_t t = segments; t >= 1; --t) {
		load_dx_lanes_<T, WordMode>(base_path, flat_path_len, count, indices, wptr, deg, t, dim, aug_dim, plain, time_aug, lead_lag, dt, incr);
		if (t == 1) {
			for (uint64_t i = 1; i <= deg; ++i) hn::StoreU(zero, d, c_buf + i * lanes);
		} else {
			for (uint64_t i = deg; i > 0; --i) {
				auto acc = hn::Set(d, signed_ovf[i]);
				for (uint64_t j = 0; j + 1 < i; ++j)
					acc = hn::MulAdd(acc, hn::LoadU(d, incr + j * lanes),
						hn::Mul(hn::LoadU(d, c_buf + (j + 1) * lanes), hn::Set(d, signed_ovf[i - j - 1])));
				T* dst = c_buf + i * lanes;
				hn::StoreU(hn::MulAdd(acc, hn::LoadU(d, incr + (i - 1) * lanes), hn::LoadU(d, dst)), d, dst);
			}
		}
		for (uint64_t k = 0; k < deg; ++k) hn::StoreU(zero, d, cur_upd + k * lanes);
		for (uint64_t i = 1; i <= deg; ++i) {
			auto st = hn::Set(d, ovf[i]);
			hn::StoreU(st, d, states);
			for (uint64_t j = 0; j + 1 < i; ++j) {
				st = hn::MulAdd(st, hn::LoadU(d, incr + j * lanes),
					hn::Mul(hn::LoadU(d, c_buf + (j + 1) * lanes), hn::Set(d, ovf[i - j - 1])));
				hn::StoreU(st, d, states + (j + 1) * lanes);
			}
			const auto out_d = hn::LoadU(d, d_buf + (i - 1) * lanes);
			T* u_last = cur_upd + (i - 1) * lanes;
			hn::StoreU(hn::MulAdd(out_d, st, hn::LoadU(d, u_last)), d, u_last);
			auto sd = hn::Mul(out_d, hn::LoadU(d, incr + (i - 1) * lanes));
			for (uint64_t j = i - 1; j-- > 0;) {
				T* uj = cur_upd + j * lanes;
				hn::StoreU(hn::MulAdd(sd, hn::LoadU(d, states + j * lanes), hn::LoadU(d, uj)), d, uj);
				T* dj = d_buf + j * lanes;
				hn::StoreU(hn::MulAdd(sd, hn::Set(d, ovf[i - j - 1]), hn::LoadU(d, dj)), d, dj);
				sd = hn::Mul(sd, hn::LoadU(d, incr + j * lanes));
			}
		}
		for (uint64_t i = 0; i < deg; ++i) {
			const T* cu = cur_upd + i * lanes;
			T* pu = prev_upd + i * lanes;
			for (uint64_t l = 0; l < count; ++l) {
				const uint64_t c = WordMode ? wptr[l][i] : indices[i];
				T* op = WordMode ? base_out : base_out + l * flat_path_len;
				if (!lead_lag) {
					if (!(time_aug && c == aug_dim - 1)) op[t * dim + c] += cu[l] - pu[l];
					pu[l] = cu[l];
				} else {
					scatter_seg_grad_(op, t, c, cu[l], dim, aug_dim, time_aug, true);
				}
			}
		}
	}
	if (!lead_lag) {
		for (uint64_t i = 0; i < deg; ++i) {
			const T* pu = prev_upd + i * lanes;
			for (uint64_t l = 0; l < count; ++l) {
				const uint64_t c = WordMode ? wptr[l][i] : indices[i];
				if (time_aug && c == aug_dim - 1) continue;
				(WordMode ? base_out : base_out + l * flat_path_len)[c] -= pu[l];
			}
		}
	}
}

struct HornerWordMeta {
	uint64_t max_degree = 0, result_length = 0, idx_total = 0, aug_dim = 0, segments = 0;
};

struct HornerWordOrder {
	SmallBuf_<uint64_t, 64> idx_off, out_off, ord;
	HornerWordOrder(const uint64_t* degrees, uint64_t num_words, bool prefixes, bool sort_by_deg)
		: idx_off(num_words), out_off(num_words), ord(num_words) {
		uint64_t ci = 0, co = 0;
		for (uint64_t w = 0; w < num_words; ++w) {
			idx_off.data()[w] = ci;
			out_off.data()[w] = co;
			ord.data()[w] = w;
			ci += degrees[w];
			co += (prefixes && degrees[w]) ? degrees[w] : 1;
		}
		if (sort_by_deg && num_words > 1)
			std::stable_sort(ord.data(), ord.data() + num_words, [&](uint64_t a, uint64_t b) { return degrees[a] < degrees[b]; });
	}
};

template<class T>
HornerWordMeta validate_horner_meta_(
	const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees,
	uint64_t dimension, uint64_t length, bool time_aug, bool lead_lag, bool prefixes, int n_jobs, const char* op
) {
	if (dimension == 0) throw std::invalid_argument(std::string(op) + " received path of dimension 0");
	if (n_jobs == 0) throw std::invalid_argument("n_jobs cannot be 0");
	HornerWordMeta m;
	for (uint64_t i = 0; i < num_multi_idx; ++i) {
		m.max_degree = std::max(m.max_degree, degrees[i]);
		m.result_length += (prefixes && degrees[i]) ? degrees[i] : 1;
		m.idx_total += degrees[i];
	}
	m.aug_dim = (lead_lag ? 2 * dimension : dimension) + (time_aug ? 1 : 0);
	for (uint64_t k = 0; k < m.idx_total; ++k)
		if (multi_idx[k] >= m.aug_dim)
			throw std::invalid_argument(std::string(op) + ": multi_idx element out of range");
	m.segments = length > 1 ? (length - 1) * (lead_lag ? 2 : 1) : 0;
	return m;
}

template<std::floating_point T>
void sig_coef_(
	const T* path, T* out, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees,
	uint64_t dimension, uint64_t length, bool time_aug, bool lead_lag, T end_time, bool prefixes
) {
	sig_coef_<T>(path, out, multi_idx, num_multi_idx, degrees, 1, dimension, length, time_aug, lead_lag, end_time, prefixes, 1);
}

template<std::floating_point T>
void sig_coef_(
	const T* path, T* out, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees,
	uint64_t batch_size, uint64_t dimension, uint64_t length,
	bool time_aug, bool lead_lag, T end_time, bool prefixes, int n_jobs
) {
	const auto m = validate_horner_meta_<T>(multi_idx, num_multi_idx, degrees, dimension, length, time_aug, lead_lag, prefixes, n_jobs, "sig_coef");
	if (batch_size == 0 || num_multi_idx == 0) return;
	const uint64_t flat_path_len = dimension * length;
	if (length <= 1) {
		for (uint64_t b = 0; b < batch_size; ++b) {
			T* dst = out + b * m.result_length;
			std::fill_n(dst, m.result_length, T(0));
			uint64_t off = 0;
			for (uint64_t i = 0; i < num_multi_idx; ++i) {
				if (!degrees[i]) dst[off] = T(1);
				off += (prefixes && degrees[i]) ? degrees[i] : 1;
			}
		}
		return;
	}

	SmallBuf_<T, k_horner_stack_deg + 1> ovf_buf(m.max_degree + 1);
	fill_inv_fact_<T>(ovf_buf.data(), nullptr, m.max_degree);
	const T* ovf = ovf_buf.data();
	const T dt = end_time / T(m.segments);
	const bool plain = !time_aug && !lead_lag;
	constexpr uint64_t lanes = vec_batch_lanes<T>;

	if (lanes > 1 && batch_size >= lanes) {
		const uint64_t groups = (batch_size + lanes - 1) / lanes;
		const uint64_t dx_elems = m.segments * m.aug_dim * lanes;
		const bool use_precomp = dx_elems <= k_horner_precomp_cap;
		auto work_range = [&](uint64_t start, uint64_t end) HWY_ATTR {
			SmallBuf_<T, (2 * k_horner_stack_deg + 1) * lanes> ws((2 * m.max_degree + 1) * lanes);
			T* coefs = ws.data(), *incr = coefs + (m.max_degree + 1) * lanes;
			SmallBuf_<T, k_horner_precomp_stack> dx_buf(use_precomp ? dx_elems : 1);
			if (!use_precomp) std::fill_n(incr, m.max_degree * lanes, T(0));
			for (uint64_t group = start; group < end; ++group) {
				const uint64_t first = group * lanes, count = std::min(lanes, batch_size - first);
				const T* gp = path + first * flat_path_len;
				if (use_precomp)
					precompute_group_dx_<T>(gp, flat_path_len, count, length, m.segments, dimension, m.aug_dim, time_aug, lead_lag, dt, dx_buf.data());
				const uint64_t* indices = multi_idx;
				uint64_t out_off = 0;
				for (uint64_t w = 0; w < num_multi_idx; ++w) {
					const uint64_t deg = degrees[w];
					if (!deg) {
						for (uint64_t l = 0; l < count; ++l) out[(first + l) * m.result_length + out_off] = T(1);
						++out_off;
						continue;
					}
					if (use_precomp) {
						switch (deg) {
						case 1:  horner_fwd_precomp_<T, 1>(dx_buf.data(), indices, deg, m.segments, m.aug_dim, ovf, coefs); break;
						case 2:  horner_fwd_precomp_<T, 2>(dx_buf.data(), indices, deg, m.segments, m.aug_dim, ovf, coefs); break;
						case 3:  horner_fwd_precomp_<T, 3>(dx_buf.data(), indices, deg, m.segments, m.aug_dim, ovf, coefs); break;
						case 4:  horner_fwd_precomp_<T, 4>(dx_buf.data(), indices, deg, m.segments, m.aug_dim, ovf, coefs); break;
						default: horner_fwd_precomp_<T, 0>(dx_buf.data(), indices, deg, m.segments, m.aug_dim, ovf, coefs); break;
						}
					} else {
						horner_fwd_stream_simd_<T, false>(gp, flat_path_len, count, indices, nullptr, deg,
							m.segments, dimension, m.aug_dim, plain, time_aug, lead_lag, dt, ovf, coefs, incr);
					}
					const uint64_t out_sz = prefixes ? deg : 1;
					for (uint64_t l = 0; l < count; ++l)
						for (uint64_t i = 0; i < out_sz; ++i)
							out[(first + l) * m.result_length + out_off + i] = coefs[(prefixes ? i + 1 : deg) * lanes + l];
					out_off += out_sz;
					indices += deg;
				}
			}
		};
		if (groups == 1 || n_jobs == 1) work_range(0, groups);
		else spawn_batch_threads(groups, n_jobs, work_range);
		return;
	}

	HornerWordOrder layout(degrees, num_multi_idx, prefixes, lanes > 1);
	auto work_batch = [&](uint64_t begin, uint64_t end) HWY_ATTR {
		SmallBuf_<T, (2 * k_horner_stack_deg + 1) * lanes> ws((2 * m.max_degree + 1) * lanes);
		T* coefs = ws.data(), *incr = coefs + (m.max_degree + 1) * lanes;
		for (uint64_t b = begin; b < end; ++b) {
			const T* xp = path + b * flat_path_len;
			T* op = out + b * m.result_length;
			for (uint64_t pos = 0; pos < num_multi_idx;) {
				const uint64_t w0 = layout.ord.data()[pos], deg = degrees[w0];
				if (!deg) { op[layout.out_off.data()[w0]] = T(1); ++pos; continue; }
				uint64_t g_end = pos + 1;
				while (g_end < num_multi_idx && degrees[layout.ord.data()[g_end]] == deg && g_end - pos < lanes) ++g_end;
				const uint64_t cnt = g_end - pos;
				const uint64_t* wptr[lanes];
				for (uint64_t l = 0; l < cnt; ++l) wptr[l] = multi_idx + layout.idx_off.data()[layout.ord.data()[pos + l]];
				std::fill_n(incr, deg * lanes, T(0));
				horner_fwd_stream_simd_<T, true>(xp, flat_path_len, cnt, nullptr, wptr, deg,
					m.segments, dimension, m.aug_dim, plain, time_aug, lead_lag, dt, ovf, coefs, incr);
				const uint64_t out_sz = prefixes ? deg : 1;
				for (uint64_t l = 0; l < cnt; ++l) {
					T* dst = op + layout.out_off.data()[layout.ord.data()[pos + l]];
					for (uint64_t i = 0; i < out_sz; ++i) dst[i] = coefs[(prefixes ? i + 1 : deg) * lanes + l];
				}
				pos = g_end;
			}
		}
	};
	if (batch_size == 1 || n_jobs == 1) work_batch(0, batch_size);
	else spawn_batch_threads(batch_size, n_jobs, work_batch);
}

template<std::floating_point T>
void sig_coef_backprop_(
	const T* path, T* out, const T* coefs, const T* derivs,
	const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees,
	uint64_t batch_size, uint64_t dimension, uint64_t length,
	bool time_aug, bool lead_lag, T end_time, int n_jobs
) {
	const auto m = validate_horner_meta_<T>(multi_idx, num_multi_idx, degrees, dimension, length, time_aug, lead_lag, true, n_jobs, "sig_coef_backprop");
	if (batch_size == 0) return;
	const uint64_t flat_path_len = dimension * length;
	if (length <= 1 || num_multi_idx == 0) {
		std::fill_n(out, batch_size * flat_path_len, T(0));
		return;
	}

	SmallBuf_<T, k_horner_stack_deg + 1> ovf_buf(m.max_degree + 1), sovf_buf(m.max_degree + 1);
	fill_inv_fact_<T>(ovf_buf.data(), sovf_buf.data(), m.max_degree);
	const T* ovf = ovf_buf.data(), *signed_ovf = sovf_buf.data();
	const T dt = end_time / T(m.segments);
	const bool plain = !time_aug && !lead_lag;
	constexpr uint64_t lanes = vec_batch_lanes<T>;

	if (lanes > 1 && batch_size >= lanes) {
		const uint64_t groups = (batch_size + lanes - 1) / lanes;
		const uint64_t dx_elems = m.segments * m.aug_dim * lanes;
		const bool use_precomp = dx_elems <= k_horner_precomp_cap;
		auto work_range = [&](uint64_t start, uint64_t end) HWY_ATTR {
			SmallBuf_<T, (6 * k_horner_stack_deg + 1) * lanes> ws((6 * m.max_degree + 1) * lanes);
			T* c_buf = ws.data(), *d_buf = c_buf + (m.max_degree + 1) * lanes;
			T* incr = d_buf + m.max_degree * lanes, *states = incr + m.max_degree * lanes;
			T* cur_upd = states + m.max_degree * lanes, *prev_upd = cur_upd + m.max_degree * lanes;
			SmallBuf_<T, k_horner_precomp_stack> pre_buf(use_precomp ? 2 * dx_elems : 1);
			T* dx_grp = pre_buf.data(), *grad_grp = dx_grp + dx_elems;

			for (uint64_t group = start; group < end; ++group) {
				const uint64_t first = group * lanes, count = std::min(lanes, batch_size - first);
				const T* gp = path + first * flat_path_len;
				T* gout = out + first * flat_path_len;
				if (use_precomp) {
					precompute_group_dx_<T>(gp, flat_path_len, count, length, m.segments, dimension, m.aug_dim, time_aug, lead_lag, dt, dx_grp);
					std::fill_n(grad_grp, dx_elems, T(0));
				} else {
					std::fill_n(gout, count * flat_path_len, T(0));
				}
				const uint64_t* indices = multi_idx;
				uint64_t coef_off = 0;
				for (uint64_t w = 0; w < num_multi_idx; ++w) {
					const uint64_t deg = degrees[w];
					if (!deg) { ++coef_off; continue; }
					std::fill_n(c_buf, (deg + 1) * lanes, T(0));
					std::fill_n(d_buf, deg * lanes, T(0));
					for (uint64_t l = 0; l < count; ++l) {
						c_buf[l] = T(1);
						const T* mc = coefs + (first + l) * m.result_length + coef_off;
						const T* md = derivs + (first + l) * m.result_length + coef_off;
						for (uint64_t i = 0; i < deg; ++i) { c_buf[(i + 1) * lanes + l] = mc[i]; d_buf[i * lanes + l] = md[i]; }
					}
					if (use_precomp) {
						switch (deg) {
						case 1:  horner_bwd_precomp_<T, 1>(dx_grp, grad_grp, indices, deg, m.segments, m.aug_dim, ovf, signed_ovf, c_buf, d_buf, states); break;
						case 2:  horner_bwd_precomp_<T, 2>(dx_grp, grad_grp, indices, deg, m.segments, m.aug_dim, ovf, signed_ovf, c_buf, d_buf, states); break;
						case 3:  horner_bwd_precomp_<T, 3>(dx_grp, grad_grp, indices, deg, m.segments, m.aug_dim, ovf, signed_ovf, c_buf, d_buf, states); break;
						case 4:  horner_bwd_precomp_<T, 4>(dx_grp, grad_grp, indices, deg, m.segments, m.aug_dim, ovf, signed_ovf, c_buf, d_buf, states); break;
						default: horner_bwd_precomp_<T, 0>(dx_grp, grad_grp, indices, deg, m.segments, m.aug_dim, ovf, signed_ovf, c_buf, d_buf, states); break;
						}
					} else {
						std::fill_n(incr, deg * lanes, T(0));
						std::fill_n(prev_upd, deg * lanes, T(0));
						horner_bwd_stream_simd_<T, false>(gp, gout, flat_path_len, count, indices, nullptr, deg,
							m.segments, dimension, m.aug_dim, plain, time_aug, lead_lag, dt, ovf, signed_ovf,
							c_buf, d_buf, incr, states, cur_upd, prev_upd);
					}
					coef_off += deg;
					indices += deg;
				}
				if (use_precomp)
					scatter_group_grad_<T>(grad_grp, gout, flat_path_len, count, length, m.segments, dimension, m.aug_dim, lead_lag);
			}
		};
		if (groups == 1 || n_jobs == 1) work_range(0, groups);
		else spawn_batch_threads(groups, n_jobs, work_range);
		return;
	}

	HornerWordOrder layout(degrees, num_multi_idx, true, lanes > 1);
	auto work_batch = [&](uint64_t begin, uint64_t end) HWY_ATTR {
		SmallBuf_<T, (6 * k_horner_stack_deg + 1) * lanes> ws((6 * m.max_degree + 1) * lanes);
		T* c_buf = ws.data(), *d_buf = c_buf + (m.max_degree + 1) * lanes;
		T* incr = d_buf + m.max_degree * lanes, *states = incr + m.max_degree * lanes;
		T* cur_upd = states + m.max_degree * lanes, *prev_upd = cur_upd + m.max_degree * lanes;

		for (uint64_t b = begin; b < end; ++b) {
			const T* xp = path + b * flat_path_len;
			T* op = out + b * flat_path_len;
			std::fill_n(op, flat_path_len, T(0));
			const T* bc = coefs + b * m.result_length, *bd = derivs + b * m.result_length;
			for (uint64_t pos = 0; pos < num_multi_idx;) {
				const uint64_t w0 = layout.ord.data()[pos], deg = degrees[w0];
				if (!deg) { ++pos; continue; }
				uint64_t g_end = pos + 1;
				while (g_end < num_multi_idx && degrees[layout.ord.data()[g_end]] == deg && g_end - pos < lanes) ++g_end;
				const uint64_t cnt = g_end - pos;
				const uint64_t* wptr[lanes];
				std::fill_n(c_buf, (deg + 1) * lanes, T(0));
				std::fill_n(d_buf, deg * lanes, T(0));
				std::fill_n(incr, deg * lanes, T(0));
				std::fill_n(prev_upd, deg * lanes, T(0));
				for (uint64_t l = 0; l < cnt; ++l) {
					const uint64_t wl = layout.ord.data()[pos + l];
					wptr[l] = multi_idx + layout.idx_off.data()[wl];
					c_buf[l] = T(1);
					for (uint64_t i = 0; i < deg; ++i) {
						c_buf[(i + 1) * lanes + l] = bc[layout.out_off.data()[wl] + i];
						d_buf[i * lanes + l] = bd[layout.out_off.data()[wl] + i];
					}
				}
				horner_bwd_stream_simd_<T, true>(xp, op, flat_path_len, cnt, nullptr, wptr, deg,
					m.segments, dimension, m.aug_dim, plain, time_aug, lead_lag, dt, ovf, signed_ovf,
					c_buf, d_buf, incr, states, cur_upd, prev_upd);
				pos = g_end;
			}
		}
	};
	if (batch_size == 1 || n_jobs == 1) work_batch(0, batch_size);
	else spawn_batch_threads(batch_size, n_jobs, work_batch);
}

template void sig_coef_<float>(const float*, float*, const uint64_t*, uint64_t, const uint64_t*, uint64_t, uint64_t, uint64_t, bool, bool, float, bool, int);
template void sig_coef_<double>(const double*, double*, const uint64_t*, uint64_t, const uint64_t*, uint64_t, uint64_t, uint64_t, bool, bool, double, bool, int);
template void sig_coef_backprop_<float>(const float*, float*, const float*, const float*, const uint64_t*, uint64_t, const uint64_t*, uint64_t, uint64_t, uint64_t, bool, bool, float, int);
template void sig_coef_backprop_<double>(const double*, double*, const double*, const double*, const uint64_t*, uint64_t, const uint64_t*, uint64_t, uint64_t, uint64_t, bool, bool, double, int);

}
}
HWY_AFTER_NAMESPACE();
