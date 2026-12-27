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
#if defined(CPSIG_CP_BRANCHED_SIGNATURE_COMMON_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CPSIG_CP_BRANCHED_SIGNATURE_COMMON_H_
#undef CPSIG_CP_BRANCHED_SIGNATURE_COMMON_H_
#else
#define CPSIG_CP_BRANCHED_SIGNATURE_COMMON_H_
#endif
#include "common/cppch.h"
#include "cache_lifecycle/cp_branched_cache.h"
#include "common/cp_path.h"
#include "signature_rows.h"
#include "common/cp_simd-inl.h"
#include "common/multithreading.h"
#include "common/macros.h"
#include <new>

HWY_BEFORE_NAMESPACE();
namespace cpsig {
namespace HWY_NAMESPACE {

template<std::floating_point T>
void linear_branched_sig_(
	const T* increment,
	T* out,
	const BranchedSigCache& cache
) {
	out[0] = static_cast<T>(1.);

	uint64_t num_trees = cache.total_length - 1;
	const uint8_t* labels = cache.node_labels_data.data();
	const uint64_t* offsets = cache.node_labels_offsets.data();

	for (uint64_t i = 0; i < num_trees; ++i) {
		T product = static_cast<T>(1.);
		uint64_t start = offsets[i];
		uint64_t end = offsets[i + 1];
		for (uint64_t j = start; j < end; ++j) {
			product *= increment[labels[j]];
		}
		out[i + 1] = product * static_cast<T>(cache.inv_tree_factorial[i]);
	}
}

template<std::floating_point T>
void linear_planar_log_(
	const T* increment,
	T* out,
	T* monomials,
	const BranchedSigCache& cache
) {
	out[0] = static_cast<T>(0);
	const auto& plan = cache.horner;
	monomials[0] = static_cast<T>(1);
	for (uint64_t i = 1; i < plan.planar_log_monomial_parent.size(); ++i) {
		monomials[i] = monomials[plan.planar_log_monomial_parent[i]]
			* increment[plan.planar_log_monomial_label[i]];
	}
	for (uint64_t pos = 0; pos < plan.planar_log_flats.size(); ++pos) {
		const uint64_t flat = plan.planar_log_flats[pos];
		out[flat] = static_cast<T>(plan.planar_log_coefficients[flat])
			* monomials[plan.planar_log_flat_monomial[pos]];
	}
}

template<std::floating_point T>
void linear_planar_log_deriv_to_increment_deriv_(
	const T* d_local_log,
	const T* increment,
	T* inc_derivs,
	const T* monomials,
	T* d_monomials,
	const BranchedSigCache& cache
) {
	std::memset(inc_derivs, 0, cache.dimension * sizeof(T));
	const auto& plan = cache.horner;
	const uint64_t monomial_count = plan.planar_log_monomial_parent.size();
	std::memset(d_monomials, 0, monomial_count * sizeof(T));
	for (uint64_t pos = 0; pos < plan.planar_log_flats.size(); ++pos) {
		const uint64_t flat = plan.planar_log_flats[pos];
		d_monomials[plan.planar_log_flat_monomial[pos]]
			+= static_cast<T>(plan.planar_log_coefficients[flat])
			* d_local_log[flat];
	}
	for (uint64_t i = monomial_count - 1; i > 0; --i) {
		const uint64_t parent = plan.planar_log_monomial_parent[i];
		const uint64_t label = plan.planar_log_monomial_label[i];
		const T deriv = d_monomials[i];
		d_monomials[parent] += deriv * increment[label];
		inc_derivs[label] += deriv * monomials[parent];
	}
}

template<std::floating_point T>
void fill_branched_horner_products_(
	const T* sig,
	T* products,
	const BranchedSigCache& cache
) {
	const auto& plan = cache.horner;
	products[0] = sig[0];
	for (uint64_t pos = 0; pos < plan.product_build.size(); ++pos) {
		const uint64_t product = plan.product_build[pos];
		products[product] = products[plan.product_build_parent[pos]]
			* sig[plan.product_build_factor[pos]];
	}
}

template<std::floating_point T>
void branched_horner_derivative_level_(
	const T* base,
	const T* extra,
	const T* increment,
	T* out,
	uint64_t target_order,
	uint64_t stage_order,
	T scale,
	const BranchedSigCache& cache
) {
	const auto& plan = cache.horner;
	const uint64_t stage_width = cache.max_nodes + 1;
	const uint64_t stage_key = target_order * stage_width + stage_order;
	const uint64_t start = plan.stage_offsets[stage_key];
	const uint64_t end = plan.stage_offsets[stage_key + 1];
	for (uint64_t stage_pos = start; stage_pos < end; ++stage_pos) {
		const uint64_t target = plan.stage_products[stage_pos];
		T value = static_cast<T>(0);
		const uint64_t term_start = plan.derivative_offsets[target];
		const uint64_t term_end = plan.derivative_offsets[target + 1];
		for (uint64_t pos = term_start; pos < term_end; ++pos) {
			const uint64_t left = plan.derivative_left[pos];
			const uint64_t label = plan.derivative_label[pos];
			const T source = base[left]
				+ (extra == nullptr ? static_cast<T>(0) : extra[left]);
			value += source * increment[label];
		}
		out[target] = scale * value;
	}
}

template<std::floating_point T>
void branched_horner_step_(
	T* sig,
	const T* increment,
	T* base,
	T* current,
	T* next,
	const BranchedSigCache& cache
) {
	if (cache.max_nodes == 0)
		return;
	const auto& plan = cache.horner;
	fill_branched_horner_products_(sig, base, cache);

	branched_horner_derivative_level_(
		base, static_cast<const T*>(nullptr), increment, current, 1, 1,
		static_cast<T>(1), cache);
	for (uint64_t flat_idx = cache.order_index[1];
		flat_idx < cache.order_index[2]; ++flat_idx) {
		const uint64_t flat = flat_idx + 1;
		const uint64_t product = plan.flat_to_product[flat];
		sig[flat] = base[product] + current[product];
	}

	for (uint64_t target_order = 2;
		target_order <= cache.max_nodes; ++target_order) {
		branched_horner_derivative_level_(
			base, static_cast<const T*>(nullptr), increment, current,
			target_order, 1,
			static_cast<T>(1) / static_cast<T>(target_order), cache);
		for (uint64_t source_order = 1;
			source_order + 1 < target_order; ++source_order) {
			branched_horner_derivative_level_(
				base, current, increment, next, target_order, source_order + 1,
				static_cast<T>(1)
					/ static_cast<T>(target_order - source_order), cache);
			std::swap(current, next);
		}

		branched_horner_derivative_level_(
			base, current, increment, next, target_order, target_order,
			static_cast<T>(1), cache);
		for (uint64_t flat_idx = cache.order_index[target_order];
			flat_idx < cache.order_index[target_order + 1]; ++flat_idx) {
			const uint64_t flat = flat_idx + 1;
			const uint64_t product = plan.flat_to_product[flat];
			sig[flat] = base[product] + next[product];
		}
	}
}

template<std::floating_point T>
void branched_horner_derivative_level_backprop_(
	const T* base,
	const T* extra,
	const T* increment,
	const T* d_target,
	T* d_base,
	T* d_extra,
	T* d_increment,
	uint64_t target_order,
	uint64_t stage_order,
	T scale,
	const BranchedSigCache& cache
) {
	const auto& plan = cache.horner;
	const uint64_t stage_width = cache.max_nodes + 1;
	const uint64_t stage_key = target_order * stage_width + stage_order;
	const uint64_t start = plan.stage_offsets[stage_key];
	const uint64_t end = plan.stage_offsets[stage_key + 1];
	for (uint64_t stage_pos = start; stage_pos < end; ++stage_pos) {
		const uint64_t target = plan.stage_products[stage_pos];
		const T deriv = scale * d_target[target];
		if (deriv == static_cast<T>(0))
			continue;
		const uint64_t term_start = plan.derivative_offsets[target];
		const uint64_t term_end = plan.derivative_offsets[target + 1];
		for (uint64_t pos = term_start; pos < term_end; ++pos) {
			const uint64_t left = plan.derivative_left[pos];
			const uint64_t label = plan.derivative_label[pos];
			const T source = base[left]
				+ (extra == nullptr ? static_cast<T>(0) : extra[left]);
			const T source_deriv = deriv * increment[label];
			d_base[left] += source_deriv;
			if (d_extra != nullptr)
				d_extra[left] += source_deriv;
			d_increment[label] += deriv * source;
		}
	}
}

template<std::floating_point T>
void branched_horner_step_backprop_(
	const T* sig,
	const T* increment,
	const T* d_out,
	T* d_sig,
	T* d_increment,
	T* base,
	T* states,
	T* d_base,
	T* d_current_buffer,
	T* d_next_buffer,
	const BranchedSigCache& cache
) {
	const auto& plan = cache.horner;
	const uint64_t product_count = plan.product_count;
	fill_branched_horner_products_(sig, base, cache);
	std::memset(d_base, 0, product_count * sizeof(T));
	std::memset(d_increment, 0, cache.dimension * sizeof(T));
	d_base[0] = d_out[0];
	for (uint64_t flat = 1; flat < cache.total_length; ++flat)
		d_base[plan.flat_to_product[flat]] += d_out[flat];

	for (uint64_t target_order = 1;
		target_order <= cache.max_nodes; ++target_order) {
		T* d_current = d_current_buffer;
		T* d_next = d_next_buffer;
		const uint64_t stage_width = cache.max_nodes + 1;
		uint64_t stage_key = target_order * stage_width + target_order;
		for (uint64_t pos = plan.stage_offsets[stage_key];
			pos < plan.stage_offsets[stage_key + 1]; ++pos) {
			d_current[plan.stage_products[pos]] = static_cast<T>(0);
		}
		for (uint64_t flat_idx = cache.order_index[target_order];
			flat_idx < cache.order_index[target_order + 1]; ++flat_idx) {
			const uint64_t flat = flat_idx + 1;
			d_current[plan.flat_to_product[flat]] += d_out[flat];
		}

		if (target_order == 1) {
			branched_horner_derivative_level_backprop_(
				base, static_cast<const T*>(nullptr), increment, d_current, d_base,
				static_cast<T*>(nullptr),
				d_increment, 1, 1, static_cast<T>(1), cache);
			continue;
		}

		T* state = states + product_count;
		branched_horner_derivative_level_(
			base, static_cast<const T*>(nullptr), increment, state,
			target_order, 1,
			static_cast<T>(1) / static_cast<T>(target_order), cache);
		for (uint64_t source_order = 1;
			source_order + 1 < target_order; ++source_order) {
			T* next_state = states + (source_order + 1) * product_count;
			branched_horner_derivative_level_(
				base, state, increment, next_state,
				target_order, source_order + 1,
				static_cast<T>(1)
					/ static_cast<T>(target_order - source_order), cache);
			state = next_state;
		}

		stage_key = target_order * stage_width + target_order - 1;
		for (uint64_t pos = plan.stage_offsets[stage_key];
			pos < plan.stage_offsets[stage_key + 1]; ++pos) {
			d_next[plan.stage_products[pos]] = static_cast<T>(0);
		}
		branched_horner_derivative_level_backprop_(
			base, state, increment, d_current, d_base, d_next,
			d_increment, target_order, target_order, static_cast<T>(1), cache);
		std::swap(d_current, d_next);

		for (uint64_t source_order = target_order - 2;
			source_order >= 1; --source_order) {
			state = states + source_order * product_count;
			stage_key = target_order * stage_width + source_order;
			for (uint64_t pos = plan.stage_offsets[stage_key];
				pos < plan.stage_offsets[stage_key + 1]; ++pos) {
				d_next[plan.stage_products[pos]] = static_cast<T>(0);
			}
			branched_horner_derivative_level_backprop_(
				base, state, increment, d_current, d_base, d_next,
				d_increment, target_order, source_order + 1,
				static_cast<T>(1)
					/ static_cast<T>(target_order - source_order), cache);
			std::swap(d_current, d_next);
		}

		branched_horner_derivative_level_backprop_(
			base, static_cast<const T*>(nullptr), increment, d_current, d_base,
			static_cast<T*>(nullptr),
			d_increment, target_order, 1,
			static_cast<T>(1) / static_cast<T>(target_order), cache);
	}

	std::memset(d_sig, 0, cache.total_length * sizeof(T));
	for (uint64_t pos = plan.product_build.size(); pos > 0; --pos) {
		const uint64_t product = plan.product_build[pos - 1];
		const uint64_t parent = plan.product_build_parent[pos - 1];
		const uint64_t factor = plan.product_build_factor[pos - 1];
		const T deriv = d_base[product];
		d_base[parent] += deriv * sig[factor];
		d_sig[factor] += deriv * base[parent];
	}
	d_sig[0] = d_base[0];
}

template<std::floating_point T>
FORCE_INLINE T planar_horner_convolution_value_(
	const T* left,
	const T* right,
	uint64_t target,
	const BranchedSigCache& cache
) {
	const auto& plan = cache.horner;
	T value = plan.planar_log_coefficients[target] == 0.0
		? static_cast<T>(0) : left[0] * right[target];
	const uint64_t start = plan.planar_coproduct_offsets[target];
	const uint64_t end = plan.planar_coproduct_offsets[target + 1];
	const uint64_t* left_indices = plan.planar_coproduct_left.data();
	const uint64_t* right_indices = plan.planar_coproduct_right.data();
	for (uint64_t pos = start; pos < end; ++pos) {
		value += left[left_indices[pos]] * right[right_indices[pos]];
	}
	return value;
}

template<std::floating_point T>
FORCE_INLINE void planar_horner_convolution_value_backprop_(
	const T* left,
	const T* right,
	T deriv,
	uint64_t target,
	T* d_left,
	T* d_right,
	const BranchedSigCache& cache
) {
	const auto& plan = cache.horner;
	if (plan.planar_log_coefficients[target] != 0.0)
		d_right[target] += deriv * left[0];
	const uint64_t start = plan.planar_coproduct_offsets[target];
	const uint64_t end = plan.planar_coproduct_offsets[target + 1];
	const uint64_t* left_indices = plan.planar_coproduct_left.data();
	const uint64_t* right_indices = plan.planar_coproduct_right.data();
	for (uint64_t pos = start; pos < end; ++pos) {
		const uint64_t left_idx = left_indices[pos];
		const uint64_t right_idx = right_indices[pos];
		d_left[left_idx] += deriv * right[right_idx];
		d_right[right_idx] += deriv * left[left_idx];
	}
}

template<std::floating_point T>
void planar_branched_horner_step_(
	T* sig,
	const T* local_log,
	T* current,
	T* next,
	const BranchedSigCache& cache
) {
	if (cache.max_nodes == 0)
		return;
	const T* source = sig;
	T* target = current;
	for (uint64_t stage = 1; stage <= cache.max_nodes; ++stage) {
		const uint64_t end = cache.order_index[stage + 1] + 1;
		const T scale = static_cast<T>(1)
			/ static_cast<T>(cache.max_nodes - stage + 1);
		target[0] = sig[0];
		for (uint64_t flat = 1; flat < end; ++flat) {
			target[flat] = sig[flat] + scale
				* planar_horner_convolution_value_(
					source, local_log, flat, cache);
		}
		source = target;
		target = target == current ? next : current;
	}
	std::memcpy(sig, source, cache.total_length * sizeof(T));
}

template<std::floating_point T>
void planar_branched_horner_step_backprop_(
	const T* sig,
	const T* local_log,
	const T* d_out,
	T* d_sig,
	T* d_local_log,
	T* states,
	T* d_current_buffer,
	T* d_previous_buffer,
	const BranchedSigCache& cache
) {
	const uint64_t total_length = cache.total_length;
	const T* source = sig;
	for (uint64_t stage = 1; stage <= cache.max_nodes; ++stage) {
		T* target = states + stage * total_length;
		const uint64_t end = cache.order_index[stage + 1] + 1;
		const T scale = static_cast<T>(1)
			/ static_cast<T>(cache.max_nodes - stage + 1);
		target[0] = sig[0];
		for (uint64_t flat = 1; flat < end; ++flat) {
			target[flat] = sig[flat] + scale
				* planar_horner_convolution_value_(
					source, local_log, flat, cache);
		}
		source = target;
	}

	std::memset(d_sig, 0, total_length * sizeof(T));
	for (const uint64_t flat : cache.horner.planar_log_flats)
		d_local_log[flat] = static_cast<T>(0);
	T* d_current = d_current_buffer;
	T* d_previous = d_previous_buffer;
	std::memcpy(d_current, d_out, total_length * sizeof(T));
	for (uint64_t stage = cache.max_nodes; stage > 0; --stage) {
		const uint64_t source_stage = stage - 1;
		const uint64_t source_end = source_stage == 0
			? 1 : cache.order_index[source_stage + 1] + 1;
		std::memset(d_previous, 0, source_end * sizeof(T));
		const T* stage_source = source_stage == 0
			? sig : states + source_stage * total_length;
		const uint64_t target_end = cache.order_index[stage + 1] + 1;
		const T scale = static_cast<T>(1)
			/ static_cast<T>(cache.max_nodes - stage + 1);
		for (uint64_t flat = 1; flat < target_end; ++flat) {
			const T deriv = d_current[flat];
			d_sig[flat] += deriv;
			planar_horner_convolution_value_backprop_(
				stage_source, local_log, scale * deriv, flat,
				d_previous, d_local_log, cache);
		}
		if (source_stage != 0)
			std::swap(d_current, d_previous);
	}
}

FORCE_INLINE uint64_t branched_horner_product_for_flat_(
	uint64_t flat,
	const BranchedSigCache& cache
) {
	return cache.planar ? flat : cache.horner.flat_to_product[flat];
}

template<std::floating_point T>
void fill_branched_horner_forest_products_(
	const T* values,
	T* products,
	const BranchedSigCache& cache
) {
	const auto& plan = cache.horner;
	if (cache.planar) {
		std::memcpy(products, values, cache.total_length * sizeof(T));
		return;
	}
	products[0] = values[0];
	for (uint64_t product = 1; product < plan.product_count; ++product) {
		const uint64_t parent = plan.product_parent[product];
		const uint64_t factor = plan.product_factor[product];
		products[product] = parent == 0
			? values[factor] : products[parent] * values[factor];
	}
}

template<std::floating_point T>
void branched_horner_forest_products_backprop_(
	const T* products,
	T* d_products,
	T* d_values,
	const BranchedSigCache& cache
) {
	const auto& plan = cache.horner;
	if (cache.planar) {
		for (uint64_t flat = 0; flat < cache.total_length; ++flat)
			d_values[flat] += d_products[flat];
		return;
	}
	d_values[0] += d_products[0];
	for (uint64_t product = plan.product_count - 1; product > 0; --product) {
		const uint64_t parent = plan.product_parent[product];
		const uint64_t factor = plan.product_factor[product];
		const T deriv = d_products[product];
		if (parent == 0) {
			d_values[factor] += deriv;
		}
		else {
			const uint64_t factor_product = plan.flat_to_product[factor];
			d_products[parent] += deriv * products[factor_product];
			d_values[factor] += deriv * products[parent];
		}
	}
}

template<std::floating_point T>
void correction_horner_exp_(
	const T* local_log,
	T* out,
	T* node_values,
	const BranchedSigCache& cache
) {
	const auto& plan = cache.horner;
	for (uint64_t node = 0;
		node < plan.correction_horner_constants.size(); ++node) {
		T value = static_cast<T>(plan.correction_horner_constants[node]);
		const uint64_t start = plan.correction_horner_node_offsets[node];
		const uint64_t end = plan.correction_horner_node_offsets[node + 1];
		for (uint64_t pos = start; pos < end; ++pos) {
			value += local_log[plan.correction_horner_variables[pos]]
				* node_values[plan.correction_horner_children[pos]];
		}
		node_values[node] = value;
	}
	out[0] = static_cast<T>(1);
	for (uint64_t flat = 1; flat < cache.total_length; ++flat) {
		const uint64_t root = plan.correction_horner_roots[flat];
		out[flat] = root == UINT64_MAX
			? static_cast<T>(0) : node_values[root];
	}
}

template<std::floating_point T>
void correction_horner_exp_backprop_(
	const T* local_log,
	const T* d_out,
	T* d_local_log,
	const T* node_values,
	T* d_node_values,
	const BranchedSigCache& cache
) {
	const auto& plan = cache.horner;
	std::memset(d_local_log, 0, cache.total_length * sizeof(T));
	std::memset(d_node_values, 0,
		plan.correction_horner_constants.size() * sizeof(T));
	for (uint64_t flat = 1; flat < cache.total_length; ++flat) {
		const uint64_t root = plan.correction_horner_roots[flat];
		if (root != UINT64_MAX)
			d_node_values[root] += d_out[flat];
	}
	for (uint64_t node = plan.correction_horner_constants.size(); node > 0; --node) {
		const uint64_t node_idx = node - 1;
		const T deriv = d_node_values[node_idx];
		const uint64_t start = plan.correction_horner_node_offsets[node_idx];
		const uint64_t end = plan.correction_horner_node_offsets[node_idx + 1];
		for (uint64_t pos = start; pos < end; ++pos) {
			const uint64_t variable = plan.correction_horner_variables[pos];
			const uint64_t child = plan.correction_horner_children[pos];
			d_local_log[variable] += deriv * node_values[child];
			d_node_values[child] += deriv * local_log[variable];
		}
	}
}

template<std::floating_point T>
void branched_horner_combine_step_(
	T* sig,
	const T* local_sig,
	T* products,
	T* local_products,
	const BranchedSigCache& cache
) {
	const auto& plan = cache.horner;
	fill_branched_horner_forest_products_(sig, products, cache);
	fill_branched_horner_forest_products_(local_sig, local_products, cache);
	const T sig_scalar = sig[0];
	const T local_scalar = local_sig[0];
	for (uint64_t flat = 1; flat < cache.total_length; ++flat) {
		const uint64_t product = branched_horner_product_for_flat_(flat, cache);
		T value = sig[flat] * local_scalar + sig_scalar * local_sig[flat];
		const uint64_t start = plan.coproduct_offsets[product];
		const uint64_t end = plan.coproduct_offsets[product + 1];
		for (uint64_t pos = start; pos < end; pos += 2) {
			value += products[plan.coproduct_pairs[pos]]
				* local_products[plan.coproduct_pairs[pos + 1]];
		}
		sig[flat] = value;
	}
	sig[0] = sig_scalar * local_scalar;
}

template<std::floating_point T>
void branched_horner_uncombine_step_(
	T* combined,
	const T* local_sig,
	T* products,
	T* local_products,
	const BranchedSigCache& cache
) {
	const auto& plan = cache.horner;
	fill_branched_horner_forest_products_(local_sig, local_products, cache);
	std::memset(products, 0, plan.product_count * sizeof(T));
	const T local_scalar = local_sig[0];
	const T previous_scalar = combined[0] / local_scalar;
	products[0] = previous_scalar;
	for (uint64_t order = 1; order <= cache.max_nodes; ++order) {
		const uint64_t flat_start = cache.order_index[order] + 1;
		const uint64_t flat_end = cache.order_index[order + 1] + 1;
		for (uint64_t flat = flat_start; flat < flat_end; ++flat) {
			const uint64_t product = branched_horner_product_for_flat_(flat, cache);
			T value = combined[flat] - previous_scalar * local_sig[flat];
			const uint64_t start = plan.coproduct_offsets[product];
			const uint64_t end = plan.coproduct_offsets[product + 1];
			for (uint64_t pos = start; pos < end; pos += 2) {
				value -= products[plan.coproduct_pairs[pos]]
					* local_products[plan.coproduct_pairs[pos + 1]];
			}
			combined[flat] = value / local_scalar;
		}
		if (cache.planar) {
			for (uint64_t flat = flat_start; flat < flat_end; ++flat)
				products[flat] = combined[flat];
		}
		else {
			for (uint64_t product = 1; product < plan.product_count; ++product) {
				if (plan.product_node_counts[product] != order)
					continue;
				const uint64_t parent = plan.product_parent[product];
				const uint64_t factor = plan.product_factor[product];
				products[product] = parent == 0
					? combined[factor] : products[parent] * combined[factor];
			}
		}
	}
	combined[0] = previous_scalar;
}

template<std::floating_point T>
void branched_horner_combine_step_backprop_(
	const T* sig,
	const T* local_sig,
	const T* d_out,
	T* d_sig,
	T* d_local_sig,
	T* products,
	T* local_products,
	T* d_products,
	T* d_local_products,
	const BranchedSigCache& cache
) {
	const auto& plan = cache.horner;
	const uint64_t product_count = plan.product_count;
	fill_branched_horner_forest_products_(sig, products, cache);
	fill_branched_horner_forest_products_(local_sig, local_products, cache);
	std::memset(d_sig, 0, cache.total_length * sizeof(T));
	std::memset(d_local_sig, 0, cache.total_length * sizeof(T));
	std::memset(d_products, 0, product_count * sizeof(T));
	std::memset(d_local_products, 0, product_count * sizeof(T));
	d_sig[0] += d_out[0] * local_sig[0];
	d_local_sig[0] += d_out[0] * sig[0];
	for (uint64_t flat = 1; flat < cache.total_length; ++flat) {
		const T deriv = d_out[flat];
		d_sig[flat] += deriv * local_sig[0];
		d_local_sig[0] += deriv * sig[flat];
		d_sig[0] += deriv * local_sig[flat];
		d_local_sig[flat] += deriv * sig[0];
		const uint64_t product = branched_horner_product_for_flat_(flat, cache);
		const uint64_t start = plan.coproduct_offsets[product];
		const uint64_t end = plan.coproduct_offsets[product + 1];
		for (uint64_t pos = start; pos < end; pos += 2) {
			const uint64_t left = plan.coproduct_pairs[pos];
			const uint64_t right = plan.coproduct_pairs[pos + 1];
			d_products[left] += deriv * local_products[right];
			d_local_products[right] += deriv * products[left];
		}
	}
	branched_horner_forest_products_backprop_(
		products, d_products, d_sig, cache);
	branched_horner_forest_products_backprop_(
		local_products, d_local_products, d_local_sig, cache);
}

template<std::floating_point T>
void build_correction_base_(
	T* out,
	const T* correction,
	uint64_t correction_len,
	uint64_t data_dimension,
	const BranchedSigCache& cache
) {
	std::memset(out, 0, cache.total_length * sizeof(T));
	if (correction == nullptr || correction_len == 0)
		return;

	uint64_t offset = 0;
	uint64_t level_size = data_dimension;
	for (uint64_t level = 2; level <= cache.max_nodes; ++level) {
		level_size *= data_dimension;
		if (offset + level_size > correction_len)
			break;

		for (uint64_t word_idx = 0; word_idx < level_size; ++word_idx) {
			const T value = correction[offset + word_idx];
			if (value == static_cast<T>(0))
				continue;

			uint64_t tmp = word_idx;
			uint64_t aug_word_idx = 0;
			uint64_t pow = level_size / data_dimension;
			for (uint64_t pos = level; pos > 0; --pos) {
				const uint64_t label = tmp / pow;
				tmp -= label * pow;
				if (pos > 1)
					pow /= data_dimension;

				aug_word_idx = aug_word_idx * cache.dimension + label;
			}

			uint64_t idx = cache.chain_indices[cache.chain_index_offsets[level] + aug_word_idx];
			if (idx != 0)
				out[idx] += value;
		}
		offset += level_size;
	}
}

template<std::floating_point T>
void branched_correction_(
	const T* increment,
	T* out,
	const T* correction,
	uint64_t correction_len,
	uint64_t data_dimension,
	const BranchedSigCache& cache
) {
	build_correction_base_(out, correction, correction_len, data_dimension, cache);

	if (cache.max_nodes >= 1) {
		for (uint64_t d = 0; d < cache.dimension; ++d) {
			out[cache.order_index[1] + d + 1] = increment[d];
		}
	}
}

// Processes trees from highest order down to order 1 so that forest
// references (always lower-order) use un-updated X values.
template<std::floating_point T>
void butcher_product_inplace_(
	T* X,
	const T* Y,
	const BranchedSigCache& cache
) {
	const uint64_t* order_index = cache.order_index.data();
	const uint64_t* coproduct_offsets = cache.coproduct_offsets.data();
	const uint64_t* coproduct_data = cache.coproduct_data.data();

	if (cache.planar) {
		for (int64_t order = static_cast<int64_t>(cache.max_nodes); order >= 1; --order) {
			uint64_t start = order_index[order];
			uint64_t end = order_index[order + 1];

			for (uint64_t tree_idx = start; tree_idx < end; ++tree_idx) {
				uint64_t flat_idx = tree_idx + 1;
				T new_val = X[flat_idx] + Y[flat_idx];

				uint64_t pos = coproduct_offsets[tree_idx];
				uint64_t pos_end = coproduct_offsets[tree_idx + 1];

				while (pos < pos_end) {
					uint64_t has_forest = coproduct_data[pos++];
					uint64_t trunk_flat = coproduct_data[pos++];
					T term = Y[trunk_flat];

					if (has_forest)
						term *= X[coproduct_data[pos++]];

					new_val += term;
				}

				X[flat_idx] = new_val;
			}
		}
		return;
	}

	for (int64_t order = static_cast<int64_t>(cache.max_nodes); order >= 1; --order) {
		uint64_t start = order_index[order];
		uint64_t end = order_index[order + 1];

		for (uint64_t tree_idx = start; tree_idx < end; ++tree_idx) {
			uint64_t flat_idx = tree_idx + 1;
			T new_val = X[flat_idx] + Y[flat_idx];

			uint64_t pos = coproduct_offsets[tree_idx];
			uint64_t pos_end = coproduct_offsets[tree_idx + 1];

			while (pos < pos_end) {
				uint64_t num_forest = coproduct_data[pos++];
				uint64_t trunk_flat = coproduct_data[pos++];
				T term = Y[trunk_flat];

				for (uint64_t j = 0; j < num_forest; ++j) {
					term *= X[coproduct_data[pos++]];
				}

				new_val += term;
			}

			X[flat_idx] = new_val;
		}
	}
}

// Differentiate the Butcher product.
// Given dF/dX_combined, compute dF/dX_prev and dF/dY.
// X_prev and Y must be the values from before the product.
template<std::floating_point T>
void butcher_product_deriv_(
	const T* X_prev,
	const T* Y,
	T* dF_dX,        // in: dF/dX_combined, out: dF/dX_prev
	T* dF_dY,        // out: dF/dY
	const BranchedSigCache& cache
) {
	uint64_t num_trees = cache.total_length - 1;
	const uint64_t* const coproduct_offsets = cache.coproduct_offsets.data();
	const uint64_t* const coproduct_data = cache.coproduct_data.data();

	// Initialize dF_dY = dF_dX (the Y[\tau] direct term)
	dF_dY[0] = static_cast<T>(0);
	std::memcpy(dF_dY + 1, dF_dX + 1, num_trees * sizeof(T));

	for (uint64_t tree_idx = 0; tree_idx < num_trees; ++tree_idx) {
		uint64_t flat_idx = tree_idx + 1;
		T dF_dXcomb_tau = dF_dX[flat_idx];
		if (dF_dXcomb_tau == static_cast<T>(0)) continue;

		uint64_t pos = coproduct_offsets[tree_idx];
		uint64_t pos_end = coproduct_offsets[tree_idx + 1];

		while (pos < pos_end) {
			uint64_t num_forest = coproduct_data[pos++];
			uint64_t trunk_flat = coproduct_data[pos++];

			uint64_t forest_start = pos;
			T forest_product = static_cast<T>(1);
			for (uint64_t j = 0; j < num_forest; ++j)
				forest_product *= X_prev[coproduct_data[pos++]];

			dF_dY[trunk_flat] += dF_dXcomb_tau * forest_product;

			if (num_forest > 0) {
				T base = dF_dXcomb_tau * Y[trunk_flat];
				for (uint64_t k = 0; k < num_forest; ++k) {
					uint64_t fk_flat = coproduct_data[forest_start + k];
					T partial = base;
					for (uint64_t j = 0; j < num_forest; ++j) {
						if (j != k)
								partial *= X_prev[coproduct_data[forest_start + j]];
					}
					dF_dX[fk_flat] += partial;
				}
			}
		}
	}
	// dF_dX now contains dF/dX_prev (initial copy + accumulated forest terms)
}

}  // namespace HWY_NAMESPACE
}  // namespace cpsig
HWY_AFTER_NAMESPACE();
#endif
