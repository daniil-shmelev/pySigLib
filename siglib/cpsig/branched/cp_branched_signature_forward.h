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
#if defined(CPSIG_CP_BRANCHED_SIGNATURE_FORWARD_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CPSIG_CP_BRANCHED_SIGNATURE_FORWARD_H_
#undef CPSIG_CP_BRANCHED_SIGNATURE_FORWARD_H_
#else
#define CPSIG_CP_BRANCHED_SIGNATURE_FORWARD_H_
#endif
#include "branched/cp_branched_signature_common.h"

HWY_BEFORE_NAMESPACE();
namespace cpsig {
namespace HWY_NAMESPACE {

// Pack adjacent signatures so each coproduct term updates one SIMD vector.
template<std::floating_point T>
void branched_sig_combine_batch_(
	const T* bsig1, const T* bsig2, T* out,
	uint64_t batch_size, const BranchedSigCache& cache, bool scalar_term
) {
	constexpr uint64_t width = vec_batch_lanes<T>;
	const Simd<T> d;
	const uint64_t total_len = cache.total_length;
	const uint64_t offset = scalar_term ? 0 : 1;
	const uint64_t stride = total_len - offset;
	thread_local std::vector<T> packed;
	packed.assign(2 * total_len * width, T(0));
	T* x = packed.data();
	T* y = x + total_len * width;
	const uint64_t* order_index = cache.order_index.data();
	const uint64_t* coproduct_offsets = cache.coproduct_offsets.data();
	const uint64_t* coproduct_data = cache.coproduct_data.data();
	const uint64_t packed_count = (batch_size + width - 1) / width;
	for (uint64_t pack = 0; pack < packed_count; ++pack) {
		const uint64_t batch_start = pack * width;
		const uint64_t count = std::min(width, batch_size - batch_start);
		for (uint64_t lane = 0; lane < count; ++lane) {
			const T* left = bsig1 + (batch_start + lane) * stride;
			const T* right = bsig2 + (batch_start + lane) * stride;
			x[lane] = y[lane] = T(1);
			for (uint64_t k = 0; k < stride; ++k) {
				x[(k + offset) * width + lane] = left[k];
				y[(k + offset) * width + lane] = right[k];
			}
		}
		for (int64_t order = static_cast<int64_t>(cache.max_nodes); order >= 1; --order) {
			for (uint64_t tree_idx = order_index[order];
				tree_idx < order_index[order + 1]; ++tree_idx) {
				const uint64_t flat = tree_idx + 1;
				auto value = hn::Add(hn::LoadU(d, x + flat * width),
					hn::LoadU(d, y + flat * width));
				uint64_t pos = coproduct_offsets[tree_idx];
				const uint64_t end = coproduct_offsets[tree_idx + 1];
				while (pos < end) {
					const uint64_t forest_size = coproduct_data[pos++];
					auto term = hn::LoadU(d, y + coproduct_data[pos++] * width);
					for (uint64_t j = 0; j < forest_size; ++j)
						term = hn::Mul(term, hn::LoadU(d, x + coproduct_data[pos++] * width));
					value = hn::Add(value, term);
				}
				hn::StoreU(value, d, x + flat * width);
			}
		}
		for (uint64_t lane = 0; lane < count; ++lane) {
			T* result = out + (batch_start + lane) * stride;
			for (uint64_t k = 0; k < stride; ++k)
				result[k] = x[(k + offset) * width + lane];
		}
	}
}


template<std::floating_point T>
void branched_signature_with_buffers_(
	const Path<T>& path,
	T* out,
	T* increment,
	T* local_log,
	T* local_sig,
	T* horner_base,
	T* horner_current,
	T* horner_next,
	T* correction_nodes,
	const T* correction,
	uint64_t correction_len,
	uint64_t correction_segment_stride,
	bool has_correction,
	const BranchedSigCache& cache
) {
	uint64_t total_len = cache.total_length;
	uint64_t dim = path.dimension();
	uint64_t data_dim = path.data_dimension();
	uint64_t len = path.length();

	if (len <= 1) {
		out[0] = static_cast<T>(1.);
		std::memset(out + 1, 0, (total_len - 1) * sizeof(T));
		return;
	}

	auto p0 = path[0];
	auto p1 = path[1];
	for (uint64_t d = 0; d < dim; ++d) {
		increment[d] = p1[d] - p0[d];
	}
	if (!has_correction) {
		linear_branched_sig_(increment, out, cache);
	} else {
		branched_correction_(
			increment, local_log, correction, correction_len, data_dim, cache);
		correction_horner_exp_(
			local_log, out, correction_nodes, cache);
	}

	for (uint64_t seg = 1; seg < len - 1; ++seg) {
		auto seg_start = path[seg];
		auto seg_end = path[seg + 1];

		for (uint64_t d = 0; d < dim; ++d) {
			increment[d] = seg_end[d] - seg_start[d];
		}

		if (!has_correction) {
			if (cache.planar) {
				linear_planar_log_(increment, local_log, horner_base, cache);
				planar_branched_horner_step_(
					out, local_log, horner_current, horner_next, cache);
			}
			else {
				branched_horner_step_(
					out, increment, horner_base, horner_current, horner_next, cache);
			}
		} else {
			const T* seg_correction = correction + seg * correction_segment_stride;
			branched_correction_(
				increment, local_log, seg_correction,
				correction_len, data_dim, cache);
			correction_horner_exp_(
				local_log, local_sig, correction_nodes, cache);
			branched_horner_combine_step_(
				out, local_sig, horner_base, horner_current, cache);
		}
	}
}


template<std::floating_point T>
struct BranchedSigForwardWorkspace_ {
	std::unique_ptr<T[]> increment;
	std::unique_ptr<T[]> local_log;
	std::unique_ptr<T[]> local_sig;
	std::unique_ptr<T[]> horner_base;
	std::unique_ptr<T[]> horner_current;
	std::unique_ptr<T[]> horner_next;
	std::unique_ptr<T[]> correction_nodes;
	std::unique_ptr<T[]> full_output;

	BranchedSigForwardWorkspace_(
		uint64_t dimension,
		uint64_t total_length,
		uint64_t product_count,
		uint64_t planar_monomial_count,
		uint64_t correction_node_count,
		bool has_correction,
		bool planar,
		bool scalar_term
	) : increment(std::make_unique<T[]>(dimension)) {
		if (has_correction) {
			local_log = std::make_unique<T[]>(total_length);
			local_sig = std::make_unique<T[]>(total_length);
			horner_base = std::make_unique<T[]>(product_count);
			horner_current = std::make_unique<T[]>(product_count);
			correction_nodes = std::make_unique<T[]>(correction_node_count);
		}
		else if (planar) {
			local_log = std::make_unique<T[]>(total_length);
			horner_base = std::make_unique<T[]>(planar_monomial_count);
			horner_current = std::make_unique<T[]>(total_length);
			horner_next = std::make_unique<T[]>(total_length);
		}
		else {
			horner_base = std::make_unique<T[]>(product_count);
			horner_current = std::make_unique<T[]>(product_count);
			horner_next = std::make_unique<T[]>(product_count);
		}
		if (!scalar_term)
			full_output = std::make_unique<T[]>(total_length);
	}
};


template<std::floating_point T>
void branched_signature_(
	const T* path,
	T* out,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t length,
	uint64_t max_nodes,
	int n_jobs,
	bool time_aug = false,
	bool lead_lag = false,
	T end_time = static_cast<T>(1.),
	bool planar = false,
	bool scalar_term = true,
	const T* correction = nullptr,
	uint64_t correction_len = 0,
	uint64_t correction_batch_stride = 0,
	uint64_t correction_segment_stride = 0
) {
	validate_correction_len_(dimension, max_nodes, correction_len);
	if (correction == nullptr && correction_len != 0)
		throw std::invalid_argument("correction pointer is null but correction_len is nonzero");
	if (lead_lag && correction_len != 0)
		throw std::invalid_argument("correction cannot be used with lead_lag=true");
	const bool has_correction = correction_len != 0;
	uint64_t aug_dim = (lead_lag ? 2 * dimension : dimension) + (time_aug ? 1 : 0);
	const auto cache_ptr = get_branched_sig_cache(aug_dim, max_nodes, planar);
	const auto& cache = *cache_ptr;
	uint64_t total_len = cache.total_length;
	uint64_t flat_path_length = length * dimension;
	uint64_t out_stride = scalar_term ? total_len : total_len - 1;

	auto compute_one = [&](const T* path_ptr, T* out_ptr,
		BranchedSigForwardWorkspace_<T>& workspace,
		const T* correction_ptr) {
		Path<T> path_obj(path_ptr, dimension, length, time_aug, lead_lag, end_time);
		if (scalar_term) {
			branched_signature_with_buffers_(path_obj, out_ptr,
				workspace.increment.get(), workspace.local_log.get(),
				workspace.local_sig.get(), workspace.horner_base.get(),
				workspace.horner_current.get(),
				workspace.horner_next.get(),
				workspace.correction_nodes.get(),
				correction_ptr, correction_len,
				correction_segment_stride, has_correction, cache);
		} else {
			branched_signature_with_buffers_(path_obj, workspace.full_output.get(),
				workspace.increment.get(), workspace.local_log.get(),
				workspace.local_sig.get(), workspace.horner_base.get(),
				workspace.horner_current.get(),
				workspace.horner_next.get(),
				workspace.correction_nodes.get(),
				correction_ptr, correction_len,
				correction_segment_stride, has_correction, cache);
			std::memcpy(out_ptr, workspace.full_output.get() + 1,
				(total_len - 1) * sizeof(T));
		}
	};

	auto work_range = [&](uint64_t start, uint64_t end) {
		if (start == end)
			return;
		BranchedSigForwardWorkspace_<T> workspace(
			aug_dim, total_len, cache.horner.product_count,
			cache.horner.planar_log_monomial_parent.size(),
			cache.horner.correction_horner_constants.size(),
			has_correction, cache.planar, scalar_term);
		for (uint64_t b = start; b < end; ++b) {
			const T* correction_ptr = has_correction
				? correction + b * correction_batch_stride
				: nullptr;
			compute_one(
				path + b * flat_path_length,
				out + b * out_stride,
				workspace,
				correction_ptr);
		}
	};
	if (n_jobs == 1 || batch_size == 1)
		work_range(0, batch_size);
	else
		spawn_batch_threads(batch_size, n_jobs, work_range);
}


template<std::floating_point T>
void branched_sig_combine_(
	const T* bsig1,
	const T* bsig2,
	T* out,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t max_nodes,
	int n_jobs,
	bool planar = false,
	bool scalar_term = true
) {
	const auto cache_ptr = get_branched_sig_cache(dimension, max_nodes, planar);
	const auto& cache = *cache_ptr;
	uint64_t total_len = cache.total_length;
	uint64_t stride = scalar_term ? total_len : total_len - 1;
	auto work_range = [&](uint64_t start, uint64_t end) {
		if (start == end)
			return;
		if constexpr (vec_batch_lanes<T> > 1) {
			if ((HWY_ARCH_ARM || max_nodes >= 2) && end - start >= vec_batch_lanes<T>) {
				branched_sig_combine_batch_(bsig1 + start * stride, bsig2 + start * stride,
					out + start * stride, end - start, cache, scalar_term);
				return;
			}
		}
		if (scalar_term) {
			for (uint64_t b = start; b < end; ++b) {
				T* out_ptr = out + b * total_len;
				std::memcpy(out_ptr, bsig1 + b * total_len, total_len * sizeof(T));
				butcher_product_inplace_(out_ptr, bsig2 + b * total_len, cache);
			}
			return;
		}

		std::vector<T> s1(total_len);
		std::vector<T> s2(total_len);
		std::vector<T> combined(total_len);
		for (uint64_t b = start; b < end; ++b) {
			const T* sig1_ptr = bsig1 + b * stride;
			const T* sig2_ptr = bsig2 + b * stride;
			s1[0] = static_cast<T>(1);
			s2[0] = static_cast<T>(1);
			std::memcpy(s1.data() + 1, sig1_ptr, (total_len - 1) * sizeof(T));
			std::memcpy(s2.data() + 1, sig2_ptr, (total_len - 1) * sizeof(T));
			std::memcpy(combined.data(), s1.data(), total_len * sizeof(T));
			butcher_product_inplace_(combined.data(), s2.data(), cache);
			std::memcpy(out + b * stride, combined.data() + 1,
				(total_len - 1) * sizeof(T));
		}
	};
	if (n_jobs == 1 || batch_size == 1)
		work_range(0, batch_size);
	else
		spawn_batch_threads(batch_size, n_jobs, work_range);
}


template<std::floating_point T>
void branched_sig_combine_backprop_(
	const T* bsig1,
	const T* bsig2,
	const T* derivs_in,
	T* out1,
	T* out2,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t max_nodes,
	int n_jobs,
	bool planar = false,
	bool scalar_term = true
) {
	const auto cache_ptr = get_branched_sig_cache(dimension, max_nodes, planar);
	const auto& cache = *cache_ptr;
	uint64_t total_len = cache.total_length;
	uint64_t stride = scalar_term ? total_len : total_len - 1;

	auto work = [&](uint64_t b) {
		if (scalar_term) {
			uint64_t off = b * total_len;
			std::memcpy(out1 + off, derivs_in + off, total_len * sizeof(T));
			butcher_product_deriv_(bsig1 + off, bsig2 + off, out1 + off, out2 + off, cache);
		}
	};

	auto work_range = [&](uint64_t start, uint64_t end) {
		if (start == end)
			return;
		if (scalar_term) {
			for (uint64_t b = start; b < end; ++b)
				work(b);
			return;
		}

		std::vector<T> s1(total_len);
		std::vector<T> s2(total_len);
		std::vector<T> derivs(total_len);
		std::vector<T> d1(total_len);
		std::vector<T> d2(total_len);
		for (uint64_t b = start; b < end; ++b) {
			const uint64_t off = b * stride;
			s1[0] = static_cast<T>(1);
			s2[0] = static_cast<T>(1);
			derivs[0] = static_cast<T>(0);
			std::memcpy(s1.data() + 1, bsig1 + off, (total_len - 1) * sizeof(T));
			std::memcpy(s2.data() + 1, bsig2 + off, (total_len - 1) * sizeof(T));
			std::memcpy(derivs.data() + 1, derivs_in + off, (total_len - 1) * sizeof(T));
			std::memcpy(d1.data(), derivs.data(), total_len * sizeof(T));
			butcher_product_deriv_(s1.data(), s2.data(), d1.data(), d2.data(), cache);
			std::memcpy(out1 + off, d1.data() + 1, (total_len - 1) * sizeof(T));
			std::memcpy(out2 + off, d2.data() + 1, (total_len - 1) * sizeof(T));
		}
	};
	if (n_jobs == 1 || batch_size == 1)
		work_range(0, batch_size);
	else
		spawn_batch_threads(batch_size, n_jobs, work_range);
}

}  // namespace HWY_NAMESPACE
}  // namespace cpsig
HWY_AFTER_NAMESPACE();
#endif
