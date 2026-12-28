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

#include "common/cppch.h"
#include "common/cp_simd_config.h"
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "branched/cp_branched_log_signature_impl.cpp"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "cpsig.h"
#include "cache_lifecycle/cp_branched_log_cache.h"
#include "cache_lifecycle/cp_branched_cache.h"
#include "log_sig/cp_bch.h"
#include "../../shared/preparation/branched_sig/branched_log_plan.h"
#include "../../shared/branched_log_horner.h"
#include "common/multithreading.h"
#include "common/macros.h"

HWY_BEFORE_NAMESPACE();
namespace cpsig {
namespace HWY_NAMESPACE {

namespace {
template<std::floating_point T, bool ScalarTerm>
FORCE_INLINE T sig_tree_value_(const T* bsig, uint64_t flat_idx) {
	if constexpr (ScalarTerm) {
		return bsig[flat_idx];
	} else {
		return bsig[flat_idx - 1];
	}
}


template<bool ScalarTerm>
FORCE_INLINE uint64_t log_output_idx_(uint64_t flat_idx) {
	if constexpr (ScalarTerm) {
		return flat_idx;
	} else {
		return flat_idx - 1;
	}
}


template<std::floating_point T>
struct BranchedLogHornerBackpropWorkspace_ {
	std::vector<T> h;
	std::vector<T> states;
	std::vector<T> d_h;
	std::vector<T> d_current;
	std::vector<T> d_next;

	BranchedLogHornerBackpropWorkspace_(uint64_t size, uint64_t max_nodes)
		: h(size),
		states(size * (max_nodes > 1 ? max_nodes - 1 : 0)),
		d_h(size),
		d_current(size),
		d_next(size) {}
};


template<std::floating_point T, bool ScalarTerm>
void branched_sig_to_log_sig_horner_row_(
	const T* bsig,
	T* out,
	const BranchedSigCache& cache,
	const BranchedLogHornerPlan& plan,
	BranchedLogHornerWorkspace<T>& workspace
) {
	if constexpr (ScalarTerm)
		out[0] = T(0);
	auto flat_value = [bsig](uint64_t flat) {
		return sig_tree_value_<T, ScalarTerm>(bsig, flat);
	};
	auto set_output = [out](uint64_t flat, T value) {
		out[log_output_idx_<ScalarTerm>(flat)] = value;
	};
	branched_log_horner_forward<T>(
		cache.total_length, cache.max_nodes, cache.planar,
		plan, flat_value, set_output, workspace);
}


template<std::floating_point T, bool ScalarTerm>
void branched_sig_to_log_sig_backprop_horner_row_(
	const T* bsig,
	const T* derivs,
	T* out,
	uint64_t stride,
	const BranchedSigCache& cache,
	const BranchedLogHornerPlan& plan,
	BranchedLogHornerBackpropWorkspace_<T>& workspace
) {
	std::fill(out, out + stride, T(0));
	if (cache.max_nodes == 0)
		return;

	const uint64_t total_len = cache.total_length;
	const uint64_t num_products = plan.product_count;
	T* const h = workspace.h.data();
	auto flat_value = [bsig](uint64_t flat) {
		return sig_tree_value_<T, ScalarTerm>(bsig, flat);
	};
	fill_branched_log_horner_products<T>(
		plan, cache.planar, flat_value, h);

	for (uint64_t flat = 1; flat < total_len; ++flat) {
		const uint64_t idx = log_output_idx_<ScalarTerm>(flat);
		out[idx] = derivs[idx];
	}
	if (cache.max_nodes == 1)
		return;

	std::fill(workspace.states.begin(), workspace.states.end(), T(0));
	T* const last = workspace.states.data()
		+ (cache.max_nodes - 2) * num_products;
	const T initial_scale = T(1) / static_cast<T>(cache.max_nodes);
	for (uint64_t product = 1; product < num_products; ++product) {
		if (plan.product_node_counts[product] == 1)
			last[product] = initial_scale * h[product];
	}

	for (uint64_t k = cache.max_nodes - 1; k > 1; --k) {
		T* const current = workspace.states.data() + (k - 2) * num_products;
		const T* const next = current + num_products;
		const T scale = T(1) / static_cast<T>(k);
		const uint64_t max_product_nodes = cache.max_nodes - k + 1;
		for (uint64_t product = 1; product < num_products; ++product) {
			if (plan.product_node_counts[product] > max_product_nodes)
				continue;
			T value = T(0);
			const uint64_t start = plan.coproduct_offsets[product];
			const uint64_t end = plan.coproduct_offsets[product + 1];
			for (uint64_t pos = start; pos < end; pos += 2) {
				value += next[plan.coproduct_pairs[pos]]
					* h[plan.coproduct_pairs[pos + 1]];
			}
			current[product] = scale * h[product] - value;
		}
	}

	std::fill(workspace.d_h.begin(), workspace.d_h.end(), T(0));
	std::fill(workspace.d_current.begin(), workspace.d_current.end(), T(0));
	std::fill(workspace.d_next.begin(), workspace.d_next.end(), T(0));
	T* const d_h = workspace.d_h.data();
	T* d_current = workspace.d_current.data();
	T* d_next = workspace.d_next.data();
	const T* const b2 = workspace.states.data();
	for (uint64_t flat = 1; flat < total_len; ++flat) {
		const T d = derivs[log_output_idx_<ScalarTerm>(flat)];
		const uint64_t product = branched_log_product_for_flat(
			plan, cache.planar, flat);
		const uint64_t start = plan.coproduct_offsets[product];
		const uint64_t end = plan.coproduct_offsets[product + 1];
		for (uint64_t pos = start; pos < end; pos += 2) {
			const uint64_t left = plan.coproduct_pairs[pos];
			const uint64_t right = plan.coproduct_pairs[pos + 1];
			d_current[left] -= d * h[right];
			d_h[right] -= d * b2[left];
		}
	}

	for (uint64_t k = 2; k < cache.max_nodes; ++k) {
		const T* const next_state = workspace.states.data()
			+ (k - 1) * num_products;
		const T scale = T(1) / static_cast<T>(k);
		const uint64_t max_product_nodes = cache.max_nodes - k + 1;
		for (uint64_t product = 1; product < num_products; ++product) {
			if (plan.product_node_counts[product] > max_product_nodes)
				continue;
			const T d = d_current[product];
			d_h[product] += scale * d;
			const uint64_t start = plan.coproduct_offsets[product];
			const uint64_t end = plan.coproduct_offsets[product + 1];
			for (uint64_t pos = start; pos < end; pos += 2) {
				const uint64_t left = plan.coproduct_pairs[pos];
				const uint64_t right = plan.coproduct_pairs[pos + 1];
				d_next[left] -= d * h[right];
				d_h[right] -= d * next_state[left];
			}
		}
		std::swap(d_current, d_next);
		std::fill(d_next, d_next + num_products, T(0));
	}
	const T last_scale = T(1) / static_cast<T>(cache.max_nodes);
	for (uint64_t product = 1; product < num_products; ++product) {
		if (plan.product_node_counts[product] == 1)
			d_h[product] += last_scale * d_current[product];
	}

	if (cache.planar) {
		for (uint64_t product = 1; product < num_products; ++product) {
			if (plan.product_node_counts[product] < cache.max_nodes)
				out[log_output_idx_<ScalarTerm>(product)] += d_h[product];
		}
		return;
	}
	for (uint64_t product = num_products - 1; product > 0; --product) {
		if (plan.product_node_counts[product] >= cache.max_nodes)
			continue;
		const uint64_t factor = plan.cpu_products.last_factor[product];
		const uint64_t parent = plan.cpu_products.parent[product];
		const T d = d_h[product];
		if (parent == 0) {
			out[log_output_idx_<ScalarTerm>(factor)] += d;
		} else {
			d_h[parent] += d * sig_tree_value_<T, ScalarTerm>(bsig, factor);
			out[log_output_idx_<ScalarTerm>(factor)] += d * h[parent];
		}
	}
}


template<std::floating_point T, bool ScalarTerm>
void fill_branched_log_horner_products_range_(
	const T* bsig,
	uint64_t row_count,
	uint64_t stride,
	const BranchedSigCache& cache,
	const BranchedLogHornerPlan& plan,
	T* h
) {
	const uint64_t product_count = plan.product_count;
	if (cache.planar) {
		for (uint64_t product = 1; product < product_count; ++product) {
			T* const h_product = h + product * row_count;
			for (uint64_t row = 0; row < row_count; ++row) {
				h_product[row] = sig_tree_value_<T, ScalarTerm>(
					bsig + row * stride, product);
			}
		}
		return;
	}

	for (uint64_t product = 1; product < product_count; ++product) {
		T* const h_product = h + product * row_count;
		const uint64_t parent = plan.cpu_products.parent[product];
		const uint64_t factor = plan.cpu_products.last_factor[product];
		const T* const h_parent = h + parent * row_count;
		for (uint64_t row = 0; row < row_count; ++row) {
			const T factor_value = sig_tree_value_<T, ScalarTerm>(
				bsig + row * stride, factor);
			h_product[row] = parent == 0
				? factor_value
				: h_parent[row] * factor_value;
		}
	}
}


template<std::floating_point T, bool ScalarTerm>
void branched_sig_to_log_sig_horner_range_(
	const T* bsig,
	T* out,
	uint64_t start,
	uint64_t end,
	uint64_t stride,
	const BranchedSigCache& cache,
	const BranchedLogHornerPlan& plan
) {
	if (start == end || stride == 0)
		return;
	const uint64_t row_count = end - start;
	constexpr uint64_t tile_rows = 64;
	if (row_count > tile_rows) {
		for (uint64_t tile_start = start; tile_start < end; tile_start += tile_rows) {
			branched_sig_to_log_sig_horner_range_<T, ScalarTerm>(
				bsig, out, tile_start, (std::min)(tile_start + tile_rows, end),
				stride, cache, plan);
		}
		return;
	}
	if (row_count < 4 || cache.max_nodes <= 1) {
		thread_local BranchedLogHornerWorkspace<T> workspace(0);
		workspace.h.resize(plan.product_count);
		workspace.current.resize(plan.product_count);
		workspace.next.resize(plan.product_count);
		for (uint64_t row = start; row < end; ++row) {
			branched_sig_to_log_sig_horner_row_<T, ScalarTerm>(
				bsig + row * stride, out + row * stride,
				cache, plan, workspace);
		}
		return;
	}

	const T* const bsig_start = bsig + start * stride;
	T* const out_start = out + start * stride;
	const uint64_t product_count = plan.product_count;
	const uint64_t workspace_size = product_count * row_count;
	thread_local std::vector<T> workspace;
	workspace.resize(3 * workspace_size + row_count);
	T* const h = workspace.data();
	T* current = h + workspace_size;
	T* next = current + workspace_size;
	T* const values = next + workspace_size;
	std::fill(h, h + row_count, T(0));
	std::fill(current, current + row_count, T(0));
	std::fill(next, next + row_count, T(0));
	fill_branched_log_horner_products_range_<T, ScalarTerm>(
		bsig_start, row_count, stride, cache, plan, h);

	const T initial_scale = T(1) / static_cast<T>(cache.max_nodes);
	for (uint64_t product = 1; product < product_count; ++product) {
		if (plan.product_node_counts[product] != 1)
			continue;
		T* const current_product = current + product * row_count;
		const T* const h_product = h + product * row_count;
		for (uint64_t row = 0; row < row_count; ++row)
			current_product[row] = initial_scale * h_product[row];
	}

	for (uint64_t k = cache.max_nodes - 1; k > 1; --k) {
		const T scale = T(1) / static_cast<T>(k);
		const uint64_t max_product_nodes = cache.max_nodes - k + 1;
		for (uint64_t product = 1; product < product_count; ++product) {
			if (plan.product_node_counts[product] > max_product_nodes)
				continue;
			T* const next_product = next + product * row_count;
			const T* const h_product = h + product * row_count;
			for (uint64_t row = 0; row < row_count; ++row)
				next_product[row] = scale * h_product[row];
			const uint64_t coprod_start = plan.coproduct_offsets[product];
			const uint64_t coprod_end = plan.coproduct_offsets[product + 1];
			for (uint64_t pos = coprod_start; pos < coprod_end; pos += 2) {
				const T* const left = current
					+ plan.coproduct_pairs[pos] * row_count;
				const T* const right = h
					+ plan.coproduct_pairs[pos + 1] * row_count;
				for (uint64_t row = 0; row < row_count; ++row)
					next_product[row] -= left[row] * right[row];
			}
		}
		std::swap(current, next);
	}

	if constexpr (ScalarTerm) {
		for (uint64_t row = 0; row < row_count; ++row)
			out_start[row * stride] = T(0);
	}
	for (uint64_t flat = 1; flat < cache.total_length; ++flat) {
		const uint64_t product = branched_log_product_for_flat(
			plan, cache.planar, flat);
		const uint64_t coprod_start = plan.coproduct_offsets[product];
		const uint64_t coprod_end = plan.coproduct_offsets[product + 1];
		std::fill(values, values + row_count, T(0));
		for (uint64_t pos = coprod_start; pos < coprod_end; pos += 2) {
			const T* const left = current
				+ plan.coproduct_pairs[pos] * row_count;
			const T* const right = h
				+ plan.coproduct_pairs[pos + 1] * row_count;
			for (uint64_t row = 0; row < row_count; ++row)
				values[row] += left[row] * right[row];
		}
		for (uint64_t row = 0; row < row_count; ++row) {
			out_start[row * stride + log_output_idx_<ScalarTerm>(flat)]
				= sig_tree_value_<T, ScalarTerm>(
					bsig_start + row * stride, flat) - values[row];
		}
	}
}


template<std::floating_point T, bool ScalarTerm>
void branched_sig_to_log_sig_backprop_horner_range_(
	const T* bsig,
	const T* derivs,
	T* out,
	uint64_t start,
	uint64_t end,
	uint64_t stride,
	const BranchedSigCache& cache,
	const BranchedLogHornerPlan& plan
) {
	if (start == end || stride == 0)
		return;
	const uint64_t row_count = end - start;
	constexpr uint64_t tile_rows = 64;
	if (row_count > tile_rows) {
		for (uint64_t tile_start = start; tile_start < end; tile_start += tile_rows) {
			branched_sig_to_log_sig_backprop_horner_range_<T, ScalarTerm>(
				bsig, derivs, out, tile_start,
				(std::min)(tile_start + tile_rows, end), stride, cache, plan);
		}
		return;
	}
	if (row_count < 4 || cache.max_nodes <= 1) {
		thread_local BranchedLogHornerBackpropWorkspace_<T> workspace(0, 0);
		workspace.h.resize(plan.product_count);
		workspace.states.resize(
			plan.product_count * (cache.max_nodes > 1 ? cache.max_nodes - 1 : 0));
		workspace.d_h.resize(plan.product_count);
		workspace.d_current.resize(plan.product_count);
		workspace.d_next.resize(plan.product_count);
		for (uint64_t row = start; row < end; ++row) {
			branched_sig_to_log_sig_backprop_horner_row_<T, ScalarTerm>(
				bsig + row * stride, derivs + row * stride, out + row * stride,
				stride, cache, plan, workspace);
		}
		return;
	}

	const T* const bsig_start = bsig + start * stride;
	const T* const derivs_start = derivs + start * stride;
	T* const out_start = out + start * stride;
	const uint64_t product_count = plan.product_count;
	const uint64_t workspace_size = product_count * row_count;
	thread_local std::vector<T> workspace;
	workspace.resize((cache.max_nodes + 3) * workspace_size);
	T* const h = workspace.data();
	T* const states = h + workspace_size;
	T* const d_h = states + (cache.max_nodes - 1) * workspace_size;
	T* d_current = d_h + workspace_size;
	T* d_next = d_current + workspace_size;
	std::fill(h, h + row_count, T(0));
	for (uint64_t state = 0; state < cache.max_nodes - 1; ++state) {
		std::fill(
			states + state * workspace_size,
			states + state * workspace_size + row_count,
			T(0));
	}
	for (uint64_t product = 1; product < product_count; ++product) {
		const uint64_t product_nodes = plan.product_node_counts[product];
		if (product_nodes < cache.max_nodes) {
			std::fill(
				d_h + product * row_count,
				d_h + (product + 1) * row_count, T(0));
			std::fill(
				d_current + product * row_count,
				d_current + (product + 1) * row_count, T(0));
		}
		if (product_nodes + 1 < cache.max_nodes) {
			std::fill(
				d_next + product * row_count,
				d_next + (product + 1) * row_count, T(0));
		}
	}
	fill_branched_log_horner_products_range_<T, ScalarTerm>(
		bsig_start, row_count, stride, cache, plan, h);

	for (uint64_t row = 0; row < row_count; ++row) {
		std::copy_n(
			derivs_start + row * stride, stride, out_start + row * stride);
		if constexpr (ScalarTerm)
			out_start[row * stride] = T(0);
	}

	T* const last = states
		+ (cache.max_nodes - 2) * workspace_size;
	const T initial_scale = T(1) / static_cast<T>(cache.max_nodes);
	for (uint64_t product = 1; product < product_count; ++product) {
		if (plan.product_node_counts[product] != 1)
			continue;
		T* const last_product = last + product * row_count;
		const T* const h_product = h + product * row_count;
		for (uint64_t row = 0; row < row_count; ++row)
			last_product[row] = initial_scale * h_product[row];
	}

	for (uint64_t k = cache.max_nodes - 1; k > 1; --k) {
		T* const current_state = states + (k - 2) * workspace_size;
		const T* const next_state = current_state + workspace_size;
		const T scale = T(1) / static_cast<T>(k);
		const uint64_t max_product_nodes = cache.max_nodes - k + 1;
		for (uint64_t product = 1; product < product_count; ++product) {
			if (plan.product_node_counts[product] > max_product_nodes)
				continue;
			T* const current_product = current_state + product * row_count;
			const T* const h_product = h + product * row_count;
			for (uint64_t row = 0; row < row_count; ++row)
				current_product[row] = scale * h_product[row];
			const uint64_t coprod_start = plan.coproduct_offsets[product];
			const uint64_t coprod_end = plan.coproduct_offsets[product + 1];
			for (uint64_t pos = coprod_start; pos < coprod_end; pos += 2) {
				const T* const left = next_state
					+ plan.coproduct_pairs[pos] * row_count;
				const T* const right = h
					+ plan.coproduct_pairs[pos + 1] * row_count;
				for (uint64_t row = 0; row < row_count; ++row)
					current_product[row] -= left[row] * right[row];
			}
		}
	}

	const T* const b2 = states;
	for (uint64_t flat = 1; flat < cache.total_length; ++flat) {
		const uint64_t product = branched_log_product_for_flat(
			plan, cache.planar, flat);
		const uint64_t coprod_start = plan.coproduct_offsets[product];
		const uint64_t coprod_end = plan.coproduct_offsets[product + 1];
		for (uint64_t pos = coprod_start; pos < coprod_end; pos += 2) {
			const uint64_t left = plan.coproduct_pairs[pos];
			const uint64_t right = plan.coproduct_pairs[pos + 1];
			T* const d_current_left = d_current + left * row_count;
			T* const d_h_right = d_h + right * row_count;
			const T* const h_right = h + right * row_count;
			const T* const b2_left = b2 + left * row_count;
			for (uint64_t row = 0; row < row_count; ++row) {
				const T d = derivs_start[
					row * stride + log_output_idx_<ScalarTerm>(flat)];
				d_current_left[row] -= d * h_right[row];
				d_h_right[row] -= d * b2_left[row];
			}
		}
	}

	for (uint64_t k = 2; k < cache.max_nodes; ++k) {
		const T* const next_state = states + (k - 1) * workspace_size;
		const T scale = T(1) / static_cast<T>(k);
		const uint64_t max_product_nodes = cache.max_nodes - k + 1;
		for (uint64_t product = 1; product < product_count; ++product) {
			if (plan.product_node_counts[product] > max_product_nodes)
				continue;
			T* const d_h_product = d_h + product * row_count;
			const T* const d_current_product
				= d_current + product * row_count;
			for (uint64_t row = 0; row < row_count; ++row)
				d_h_product[row] += scale * d_current_product[row];
			const uint64_t coprod_start = plan.coproduct_offsets[product];
			const uint64_t coprod_end = plan.coproduct_offsets[product + 1];
			for (uint64_t pos = coprod_start; pos < coprod_end; pos += 2) {
				const uint64_t left = plan.coproduct_pairs[pos];
				const uint64_t right = plan.coproduct_pairs[pos + 1];
				T* const d_next_left = d_next + left * row_count;
				T* const d_h_right = d_h + right * row_count;
				const T* const h_right = h + right * row_count;
				const T* const next_state_left
					= next_state + left * row_count;
				for (uint64_t row = 0; row < row_count; ++row) {
					const T d = d_current_product[row];
					d_next_left[row] -= d * h_right[row];
					d_h_right[row] -= d * next_state_left[row];
				}
			}
		}
		std::swap(d_current, d_next);
		if (k + 1 < cache.max_nodes) {
			const uint64_t max_next_nodes = cache.max_nodes - k - 1;
			for (uint64_t product = 1; product < product_count; ++product) {
				if (plan.product_node_counts[product] <= max_next_nodes) {
					std::fill(
						d_next + product * row_count,
						d_next + (product + 1) * row_count, T(0));
				}
			}
		}
	}
	const T last_scale = T(1) / static_cast<T>(cache.max_nodes);
	for (uint64_t product = 1; product < product_count; ++product) {
		if (plan.product_node_counts[product] != 1)
			continue;
		T* const d_h_product = d_h + product * row_count;
		const T* const d_current_product = d_current + product * row_count;
		for (uint64_t row = 0; row < row_count; ++row)
			d_h_product[row] += last_scale * d_current_product[row];
	}

	if (cache.planar) {
		for (uint64_t product = 1; product < product_count; ++product) {
			if (plan.product_node_counts[product] >= cache.max_nodes)
				continue;
			const T* const d_h_product = d_h + product * row_count;
			for (uint64_t row = 0; row < row_count; ++row) {
				out_start[row * stride + log_output_idx_<ScalarTerm>(product)]
					+= d_h_product[row];
			}
		}
		return;
	}
	for (uint64_t product = product_count - 1; product > 0; --product) {
		if (plan.product_node_counts[product] >= cache.max_nodes)
			continue;
		const uint64_t factor = plan.cpu_products.last_factor[product];
		const uint64_t parent = plan.cpu_products.parent[product];
		const T* const h_parent = h + parent * row_count;
		T* const d_h_product = d_h + product * row_count;
		T* const d_h_parent = d_h + parent * row_count;
		for (uint64_t row = 0; row < row_count; ++row) {
			const T d = d_h_product[row];
			T& out_factor = out_start[
				row * stride + log_output_idx_<ScalarTerm>(factor)];
			if (parent == 0) {
				out_factor += d;
			} else {
				d_h_parent[row] += d * sig_tree_value_<T, ScalarTerm>(
					bsig_start + row * stride, factor);
				out_factor += d * h_parent[row];
			}
		}
	}
}


template<std::floating_point T, bool ScalarTerm>
void branched_sig_to_log_sig_(
	const T* bsig,
	T* out,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t max_nodes,
	int n_jobs,
	bool planar
) {
	const auto cache_ptr = get_branched_sig_cache(dimension, max_nodes, planar);
	const auto& cache = *cache_ptr;
	uint64_t total_len = cache.total_length;
	uint64_t stride = ScalarTerm ? total_len : total_len - 1;

	const auto log_cache_ptr = get_branched_log_sig_cache_(cache, BranchedLogSigMethod::Expanded);
	const auto& plan = log_cache_ptr->horner_plan();
	auto work_range = [&](uint64_t start, uint64_t end) {
		branched_sig_to_log_sig_horner_range_<T, ScalarTerm>(
			bsig, out, start, end, stride, cache, plan);
	};
	if (batch_size == 0 || n_jobs == 1 || batch_size == 1) {
		work_range(0, batch_size);
		return;
	}
	spawn_batch_threads(batch_size, n_jobs, work_range);
}


template<std::floating_point T, bool ScalarTerm>
void branched_sig_to_log_sig_backprop_(
	const T* bsig,
	const T* derivs,
	T* out,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t max_nodes,
	int n_jobs,
	bool planar
) {
	const auto cache_ptr = get_branched_sig_cache(dimension, max_nodes, planar);
	const auto& cache = *cache_ptr;
	uint64_t total_len = cache.total_length;
	uint64_t stride = ScalarTerm ? total_len : total_len - 1;

	const auto log_cache_ptr = get_branched_log_sig_cache_(cache, BranchedLogSigMethod::Expanded);
	const auto& plan = log_cache_ptr->horner_plan();
	auto work_range = [&](uint64_t start, uint64_t end) {
		branched_sig_to_log_sig_backprop_horner_range_<T, ScalarTerm>(
			bsig, derivs, out, start, end, stride, cache, plan);
	};
	if (batch_size == 0 || n_jobs == 1 || batch_size == 1) {
		work_range(0, batch_size);
		return;
	}
	spawn_batch_threads(batch_size, n_jobs, work_range);
}


template<std::floating_point T, bool ScalarTerm>
void branched_sig_to_log_sig_compressed_(
	const T* bsig,
	T* out,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t max_nodes,
	BranchedLogSigMethod method,
	int n_jobs
) {
	const auto cache_ptr = get_branched_sig_cache(dimension, max_nodes, true);
	const auto& cache = *cache_ptr;
	const uint64_t input_stride = ScalarTerm
		? cache.total_length
		: cache.total_length - 1;
	const auto log_cache_ptr = get_branched_log_sig_cache_(cache, method);
	const auto& plan = log_cache_ptr->horner_plan();
	const auto& basis_cache = log_cache_ptr->basis_cache(method);
	const uint64_t output_stride = basis_cache.lyndon_idx.size();
	if (output_stride == 0)
		return;

	auto work_range = [&](uint64_t start, uint64_t end) {
		thread_local std::vector<T> expanded;
		thread_local BranchedLogHornerWorkspace<T> workspace(0);
		expanded.resize(input_stride);
		workspace.h.resize(plan.product_count);
		workspace.current.resize(plan.product_count);
		workspace.next.resize(plan.product_count);
		for (uint64_t row = start; row < end; ++row) {
			const T* bsig_row = bsig + row * input_stride;
			branched_sig_to_log_sig_horner_row_<T, ScalarTerm>(
				bsig_row, expanded.data(), cache, plan, workspace);
			T* out_row = out + row * output_stride;
			for (uint64_t i = 0; i < output_stride; ++i) {
				const uint64_t flat_idx = basis_cache.lyndon_idx[i];
				out_row[i] = expanded[ScalarTerm ? flat_idx : flat_idx - 1];
			}
			if (method == BranchedLogSigMethod::MkwBasis)
				basis_cache.inv_proj_mat.mul_vec_inplace_lower(out_row);
		}
	};
	if (batch_size == 0 || n_jobs == 1 || batch_size == 1) {
		work_range(0, batch_size);
		return;
	}
	spawn_batch_threads(batch_size, n_jobs, work_range);
}


template<std::floating_point T, bool ScalarTerm>
void branched_sig_to_log_sig_backprop_compressed_(
	const T* bsig,
	const T* derivs,
	T* out,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t max_nodes,
	BranchedLogSigMethod method,
	int n_jobs
) {
	const auto cache_ptr = get_branched_sig_cache(dimension, max_nodes, true);
	const auto& cache = *cache_ptr;
	const uint64_t input_stride = ScalarTerm
		? cache.total_length
		: cache.total_length - 1;
	const auto log_cache_ptr = get_branched_log_sig_cache_(cache, method);
	const auto& plan = log_cache_ptr->horner_plan();
	const auto& basis_cache = log_cache_ptr->basis_cache(method);
	const uint64_t deriv_stride = basis_cache.lyndon_idx.size();
	if (input_stride == 0)
		return;

	auto work_range = [&](uint64_t start, uint64_t end) {
		thread_local std::vector<T> compact;
		thread_local std::vector<T> expanded_derivs;
		thread_local BranchedLogHornerBackpropWorkspace_<T> workspace(0, 0);
		compact.resize(deriv_stride);
		expanded_derivs.resize(input_stride);
		workspace.h.resize(plan.product_count);
		workspace.states.resize(
			plan.product_count * (cache.max_nodes > 1 ? cache.max_nodes - 1 : 0));
		workspace.d_h.resize(plan.product_count);
		workspace.d_current.resize(plan.product_count);
		workspace.d_next.resize(plan.product_count);
		for (uint64_t row = start; row < end; ++row) {
			if (deriv_stride != 0)
				std::copy_n(derivs + row * deriv_stride, deriv_stride, compact.begin());
			if (method == BranchedLogSigMethod::MkwBasis)
				basis_cache.inv_proj_mat_transpose.mul_vec_inplace_upper(compact.data());
			std::fill(expanded_derivs.begin(), expanded_derivs.end(), static_cast<T>(0));
			for (uint64_t i = 0; i < deriv_stride; ++i) {
				const uint64_t flat_idx = basis_cache.lyndon_idx[i];
				expanded_derivs[ScalarTerm ? flat_idx : flat_idx - 1] = compact[i];
			}
			branched_sig_to_log_sig_backprop_horner_row_<T, ScalarTerm>(
				bsig + row * input_stride,
				expanded_derivs.data(),
				out + row * input_stride,
				input_stride, cache, plan, workspace);
		}
	};
	if (batch_size == 0 || n_jobs == 1 || batch_size == 1) {
		work_range(0, batch_size);
		return;
	}
	spawn_batch_threads(batch_size, n_jobs, work_range);
}

template<std::floating_point T>
void linear_mkw_log_sig_(
	const T* increment,
	T* out,
	const BranchedSigCache& branched_cache,
	const BranchedBchCache& branched_bch,
	uint64_t output_stride = 1
) {
	const BchCache& bch = branched_bch.bch;
	for (uint64_t k = 0; k < bch.m; ++k) out[k * output_stride] = T(0);
	for (uint32_t coordinate : bch.linear_input_idx) {
		const uint64_t basis_idx = branched_bch.linear_basis_idx[coordinate];
		T value = static_cast<T>(
			branched_bch.linear_coefficients[coordinate]);
		for (uint64_t j = branched_cache.node_labels_offsets[basis_idx];
			j < branched_cache.node_labels_offsets[basis_idx + 1]; ++j)
			value *= increment[branched_cache.node_labels_data[j]];
		out[coordinate * output_stride] = value;
	}
}

template<std::floating_point T>
void linear_mkw_log_sig_backprop_(
	const T* derivs,
	const T* increment,
	T* increment_derivs,
	const BranchedSigCache& branched_cache,
	const BranchedBchCache& branched_bch,
	uint64_t input_stride = 1
) {
	std::fill(
		increment_derivs,
		increment_derivs + branched_cache.dimension,
		T(0));
	for (uint32_t coordinate : branched_bch.bch.linear_input_idx) {
		const uint64_t basis_idx = branched_bch.linear_basis_idx[coordinate];
		const T base = derivs[coordinate * input_stride]
			* static_cast<T>(branched_bch.linear_coefficients[coordinate]);
		const uint64_t start = branched_cache.node_labels_offsets[basis_idx];
		const uint64_t end = branched_cache.node_labels_offsets[basis_idx + 1];
		T prefix = T(1);
		for (uint64_t j = start; j < end; ++j) {
			T suffix = T(1);
			for (uint64_t k = j + 1; k < end; ++k)
				suffix *= increment[branched_cache.node_labels_data[k]];
			increment_derivs[branched_cache.node_labels_data[j]]
				+= base * prefix * suffix;
			prefix *= increment[branched_cache.node_labels_data[j]];
		}
	}
}

}  // namespace

template<std::floating_point T>
void branched_log_sig_from_path_(
	const T* path,
	T* out,
	uint64_t batch_size,
	uint64_t length,
	uint64_t dimension,
	uint64_t max_nodes,
	int n_jobs,
	bool stream
) {
	if (length == 0)
		throw std::invalid_argument("branched_log_sig method 3 received an empty path");
	const auto branched_cache_ptr = get_branched_sig_cache(
		dimension, max_nodes, true);
	const BranchedSigCache& branched_cache = *branched_cache_ptr;
	const auto log_cache_ptr = get_branched_log_sig_cache_(branched_cache, BranchedLogSigMethod::DirectBCH);
	const BranchedBchCache& branched_bch = log_cache_ptr->bch_cache();
	const BchCache& bch = branched_bch.bch;
	const auto rows = SignatureRows::make(length, false, bch.m, true, stream);
	if (rows.stride() == 0)
		return;
	const uint64_t path_stride = length * dimension;
	const auto& schedule = bch.linear_schedule;
	const uint64_t input_stride = std::min(bch_tile, length - 1);

	auto work_range = [&](uint64_t start, uint64_t end) {
		thread_local std::vector<T> scratch;
		scratch.resize(schedule.bch_memo_size * bch_tile + bch.m * input_stride + dimension);
		T* segments = scratch.data() + schedule.bch_memo_size * bch_tile;
		T* increment = segments + bch.m * input_stride;
		for (uint64_t row = start; row < end; ++row) {
			const T* path_row = path + row * path_stride;
			T* out_rows = out + row * rows.stride();
			T* result = rows.state<T>(out_rows, nullptr);
			std::fill_n(result, bch.m, T(0));
			for (uint64_t first = 0; first < length - 1; first += bch_tile) {
				const uint64_t count = std::min(bch_tile, length - 1 - first);
				for (uint64_t lane = 0; lane < count; ++lane) {
					const T* left = path_row + (first + lane) * dimension;
					for (uint64_t k = 0; k < dimension; ++k)
						increment[k] = left[dimension + k] - left[k];
					linear_mkw_log_sig_(increment, segments + lane,
						branched_cache, branched_bch, input_stride);
				}
				if (stream)
					bch_combine_batch_<T, true, true>(nullptr, segments, result,
						schedule, scratch.data(), count, input_stride, 0, out_rows + first * bch.m);
				else
					bch_combine_batch_<T, true>(nullptr, segments, result,
						schedule, scratch.data(), count, input_stride);
			}
		}
	};
	if (batch_size == 0 || n_jobs == 1 || batch_size == 1) {
		work_range(0, batch_size);
		return;
	}
	spawn_batch_threads(batch_size, n_jobs, work_range);
}

template<std::floating_point T, bool Backward>
void branched_log_sig_join_(
	const T* logsig, const T* displacement, T* out, T* displacement_derivs,
	const T* derivs, uint64_t batch_size, uint64_t dimension,
	uint64_t max_nodes, bool prepend, int n_jobs
) {
	const auto cache_ptr = get_branched_sig_cache(dimension, max_nodes, true);
	const auto& cache = *cache_ptr;
	const auto log_cache_ptr = get_branched_log_sig_cache_(cache, BranchedLogSigMethod::DirectBCH);
	const auto& branched_bch = log_cache_ptr->bch_cache();
	const auto& bch = branched_bch.bch;
	if (batch_size == 0) return;
	if (bch.m == 0) {
		if constexpr (Backward)
			std::fill(displacement_derivs, displacement_derivs + batch_size * dimension, T(0));
		return;
	}
	const T sign = prepend ? T(-1) : T(1);
	auto work_range = [&](uint64_t start, uint64_t end) {
		const auto& schedule = bch.linear_schedule;
		const uint64_t capacity = std::min(bch_tile, end - start);
		const uint64_t ws = Backward ? bch_backward_workspace_size(schedule) : schedule.bch_memo_size * bch_tile;
		thread_local std::vector<T> scratch;
		scratch.resize(ws + (Backward ? 3 : 2) * bch.m * capacity);
		T* left = scratch.data() + ws;
		T* segments = left + bch.m * capacity;
		T* segment_derivs = segments + bch.m * capacity;
		for (uint64_t first = start; first < end; first += bch_tile) {
			const uint64_t count = std::min(bch_tile, end - first);
			for (uint64_t lane = 0; lane < count; ++lane) {
				linear_mkw_log_sig_(displacement + (first + lane) * dimension,
					segments + lane * bch.m, cache, branched_bch);
				for (uint64_t k = 0; k < bch.m; ++k) {
					left[lane * bch.m + k] = sign * logsig[(first + lane) * bch.m + k];
					segments[lane * bch.m + k] *= sign;
				}
			}
			if constexpr (Backward) {
				// Input and output sign changes cancel for prepend.
				bch_combine_backprop_batch_(derivs + first * bch.m, out + first * bch.m,
					segment_derivs, left, segments, schedule, scratch.data(), count);
				for (uint64_t lane = 0; lane < count; ++lane)
					linear_mkw_log_sig_backprop_(segment_derivs + lane * bch.m,
						displacement + (first + lane) * dimension,
						displacement_derivs + (first + lane) * dimension, cache, branched_bch);
			} else {
				bch_combine_batch_(left, segments, out + first * bch.m, schedule, scratch.data(), count);
				if (prepend)
					for (uint64_t k = 0; k < count * bch.m; ++k) out[first * bch.m + k] *= sign;
			}
		}
	};
	if (n_jobs == 1 || batch_size == 1) work_range(0, batch_size);
	else spawn_batch_threads(batch_size, n_jobs, work_range);
}

template<std::floating_point T>
void branched_log_sig_from_path_backprop_(
	const T* derivs,
	T* path_derivs,
	const T* path,
	uint64_t batch_size,
	uint64_t length,
	uint64_t dimension,
	uint64_t max_nodes,
	int n_jobs,
	bool stream
) {
	if (length == 0)
		throw std::invalid_argument("branched_log_sig method 3 received an empty path");
	const auto branched_cache_ptr = get_branched_sig_cache(
		dimension, max_nodes, true);
	const BranchedSigCache& branched_cache = *branched_cache_ptr;
	const auto log_cache_ptr = get_branched_log_sig_cache_(branched_cache, BranchedLogSigMethod::DirectBCH);
	const BranchedBchCache& branched_bch = log_cache_ptr->bch_cache();
	const BchCache& bch = branched_bch.bch;
	const uint64_t path_stride = length * dimension;
	if (bch.m == 0) {
		std::fill(path_derivs, path_derivs + batch_size * path_stride, T(0));
		return;
	}
	const uint64_t deriv_stride = SignatureRows::make(length, false, bch.m, true, stream).stride();
	auto lift = [&](const T* increment, T* out, uint64_t stride) {
		linear_mkw_log_sig_(increment, out, branched_cache, branched_bch, stride);
	};
	auto pullback = [&](const T* gradient, const T* increment, T* out, uint64_t stride) {
		linear_mkw_log_sig_backprop_(gradient, increment, out, branched_cache, branched_bch, stride);
	};
	auto work = [&](uint64_t begin, uint64_t end) {
		for (uint64_t b = begin; b < end; ++b)
			bch_path_backprop_(derivs + b * deriv_stride, path_derivs + b * path_stride,
				path + b * path_stride, length, dimension, bch.linear_schedule, bch.m, lift, pullback, stream);
	};
	if (n_jobs == 1 || batch_size < 2) work(0, batch_size);
	else spawn_batch_threads(batch_size, n_jobs, work);
}

template<std::floating_point T>
void branched_sig_to_log_sig_(
	const T* bsig,
	T* out,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t max_nodes,
	BranchedLogSigMethod method,
	int n_jobs,
	bool planar,
	bool scalar_term
) {
	if (method == BranchedLogSigMethod::DirectBCH)
		throw std::invalid_argument(
			"method=3 is not supported in branched_sig_to_log_sig; use branched_log_sig instead");
	if (method != BranchedLogSigMethod::Expanded && !planar)
		throw std::invalid_argument("compressed branched log signatures require planar=True");
	if (method == BranchedLogSigMethod::Expanded) {
		if (scalar_term) {
			branched_sig_to_log_sig_<T, true>(
				bsig, out, batch_size, dimension, max_nodes, n_jobs, planar);
		} else {
			branched_sig_to_log_sig_<T, false>(
				bsig, out, batch_size, dimension, max_nodes, n_jobs, planar);
		}
	} else if (scalar_term) {
		branched_sig_to_log_sig_compressed_<T, true>(
			bsig, out, batch_size, dimension, max_nodes, method, n_jobs);
	} else {
		branched_sig_to_log_sig_compressed_<T, false>(
			bsig, out, batch_size, dimension, max_nodes, method, n_jobs);
	}
}


template<std::floating_point T>
void branched_sig_to_log_sig_backprop_(
	const T* bsig,
	const T* derivs,
	T* out,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t max_nodes,
	BranchedLogSigMethod method,
	int n_jobs,
	bool planar,
	bool scalar_term
) {
	if (method == BranchedLogSigMethod::DirectBCH)
		throw std::invalid_argument(
			"method=3 is not supported in branched_sig_to_log_sig_backprop");
	if (method != BranchedLogSigMethod::Expanded && !planar)
		throw std::invalid_argument("compressed branched log signatures require planar=True");
	if (method == BranchedLogSigMethod::Expanded) {
		if (scalar_term) {
			branched_sig_to_log_sig_backprop_<T, true>(
				bsig, derivs, out, batch_size, dimension, max_nodes, n_jobs, planar);
		} else {
			branched_sig_to_log_sig_backprop_<T, false>(
				bsig, derivs, out, batch_size, dimension, max_nodes, n_jobs, planar);
		}
	} else if (scalar_term) {
		branched_sig_to_log_sig_backprop_compressed_<T, true>(
			bsig, derivs, out, batch_size, dimension, max_nodes, method, n_jobs);
	} else {
		branched_sig_to_log_sig_backprop_compressed_<T, false>(
			bsig, derivs, out, batch_size, dimension, max_nodes, method, n_jobs);
	}
}

template<std::floating_point T>
void batch_branched_log_sig_join_(const T* logsig, const T* displacement, T* out,
	uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool prepend, int n_jobs) {
	branched_log_sig_join_<T, false>(logsig, displacement, out, nullptr, nullptr,
		batch_size, dimension, max_nodes, prepend, n_jobs);
}

template<std::floating_point T>
void batch_branched_log_sig_join_backprop_(const T* derivs, T* d_logsig, T* d_displacement,
	const T* logsig, const T* displacement, uint64_t batch_size, uint64_t dimension,
	uint64_t max_nodes, bool prepend, int n_jobs) {
	branched_log_sig_join_<T, true>(logsig, displacement, d_logsig, d_displacement, derivs,
		batch_size, dimension, max_nodes, prepend, n_jobs);
}

template void branched_sig_to_log_sig_<float>(const float* bsig, float* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, BranchedLogSigMethod method, int n_jobs, bool planar, bool scalar_term);

template void branched_sig_to_log_sig_<double>(const double* bsig, double* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, BranchedLogSigMethod method, int n_jobs, bool planar, bool scalar_term);

template void branched_sig_to_log_sig_backprop_<float>(const float* bsig, const float* derivs, float* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, BranchedLogSigMethod method, int n_jobs, bool planar, bool scalar_term);

template void branched_sig_to_log_sig_backprop_<double>(const double* bsig, const double* derivs, double* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, BranchedLogSigMethod method, int n_jobs, bool planar, bool scalar_term);

template void branched_log_sig_from_path_<float>(const float* path, float* out, uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t max_nodes, int n_jobs, bool stream);

template void batch_branched_log_sig_join_<float>(const float* logsig, const float* displacement, float* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool prepend, int n_jobs);

template void batch_branched_log_sig_join_<double>(const double* logsig, const double* displacement, double* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool prepend, int n_jobs);

template void batch_branched_log_sig_join_backprop_<float>(const float* derivs, float* d_logsig, float* d_displacement, const float* logsig, const float* displacement, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool prepend, int n_jobs);

template void batch_branched_log_sig_join_backprop_<double>(const double* derivs, double* d_logsig, double* d_displacement, const double* logsig, const double* displacement, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool prepend, int n_jobs);

template void branched_log_sig_from_path_<double>(const double* path, double* out, uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t max_nodes, int n_jobs, bool stream);

template void branched_log_sig_from_path_backprop_<float>(const float* derivs, float* path_derivs, const float* path, uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t max_nodes, int n_jobs, bool stream);

template void branched_log_sig_from_path_backprop_<double>(const double* derivs, double* path_derivs, const double* path, uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t max_nodes, int n_jobs, bool stream);

}
}
HWY_AFTER_NAMESPACE();
