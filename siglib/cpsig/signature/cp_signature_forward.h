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
#if defined(CPSIG_CP_SIGNATURE_FORWARD_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CPSIG_CP_SIGNATURE_FORWARD_H_
#undef CPSIG_CP_SIGNATURE_FORWARD_H_
#else
#define CPSIG_CP_SIGNATURE_FORWARD_H_
#endif
#include "signature/cp_signature_common.h"

HWY_BEFORE_NAMESPACE();
namespace cpsig {
namespace HWY_NAMESPACE {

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
	SmallByteBuf<LaneVec<T>, 16384> work_buf(s3_t_vecs + K * vecs2);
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
	SmallByteBuf<LaneVec<T>, 24576> work_buf(s4_t_vecs + K * vecs3);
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

	SmallByteBuf<uint64_t, 18 * sizeof(uint64_t)> li_buf(degree + 2);
	uint64_t* level_index = li_buf.data();
	populate_level_index(level_index, d, degree + 2);
	SmallByteBuf<T, 2048> z_buf(d);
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

	SmallByteBuf<uint64_t, 18 * sizeof(uint64_t)> lo_buf(degree + 2);
	uint64_t* level_off = lo_buf.data();
	level_off[0] = 0;
	for (uint64_t level = 1; level <= degree + 1; ++level) level_off[level] = level_index[level] - 1;

	SmallByteBuf<T, 128> recip_buf(degree + 1);
	T* recip = recip_buf.data();
	T u_root[5];
	for (uint64_t level = 1; level <= degree; ++level) {
		recip[level] = static_cast<T>(1) / static_cast<T>(level);
		if (level <= 4) u_root[level - 1] = recip[level];
	}

	SmallByteBuf<T, 16384> horner_work(degree >= 5 ? (level_index[degree] - level_index[degree - 1]) : 0);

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

template<typename T, uint64_t D>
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

	SmallByteBuf<LaneVec<T, Tag>, 49152> sig_buf(sig_len);
	LaneVec<T, Tag>* sig = sig_buf.data();
	std::memset(sig, 0, sig_len * sizeof(LaneVec<T, Tag>));
	hn::Store(hn::Set(desc, static_cast<T>(1)), desc, sig[0].v);

	SmallByteBuf<LaneVec<T, Tag>, 24576> u3_buf(degree == 4 ? T_BLK * d * d * d : 0);
	SmallByteBuf<LaneVec<T, Tag>, 8192> z_block_buf(T_BLK * d);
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
	template<typename T, uint64_t D>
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

}  // namespace HWY_NAMESPACE
}  // namespace cpsig
HWY_AFTER_NAMESPACE();
#endif
