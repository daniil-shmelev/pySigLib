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

#include "cu_branched_log_sig_cache.h"
#include "../../shared/errors.h"
#include "../../shared/preparation/branched_sig/branched_log_plan.h"
#include "../../shared/preparation/branched_sig/branched_sig_cache.h"

#include <climits>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

uint32_t narrow_mkw_u32_(uint64_t value, const char* label) {
	if (value > UINT32_MAX)
		throw std::overflow_error(std::string(label) + " exceeds uint32 range");
	return static_cast<uint32_t>(value);
}

std::vector<uint32_t> narrow_horner_vec_(const std::vector<uint64_t>& src) {
	std::vector<uint32_t> dst(src.size());
	for (size_t i = 0; i < src.size(); ++i) {
		if (src[i] > UINT32_MAX)
			throw std::overflow_error("Branched log sig cache value exceeds uint32 range");
		dst[i] = static_cast<uint32_t>(src[i]);
	}
	return dst;
}

void upload_mkw_csr_(
	const SparseIntMatrix& matrix,
	CudaBuf<int>& d_values,
	CudaBuf<uint32_t>& d_columns,
	CudaBuf<uint32_t>& d_row_offsets
) {
	const uint32_t row_count = narrow_mkw_u32_(matrix.n, "MKW matrix row count");
	uint64_t nnz64 = 0;
	for (const auto& row : matrix.rows) {
		if (row.size() > UINT32_MAX
			|| nnz64 > UINT32_MAX - static_cast<uint64_t>(row.size()))
			throw std::overflow_error("MKW matrix entry count exceeds uint32 range");
		nnz64 += row.size();
	}
	const uint32_t nnz = static_cast<uint32_t>(nnz64);
	std::vector<int> values(nnz);
	std::vector<uint32_t> columns(nnz);
	std::vector<uint32_t> row_offsets(static_cast<uint64_t>(row_count) + 1);
	uint32_t entry = 0;
	for (uint32_t row = 0; row < row_count; ++row) {
		row_offsets[row] = entry;
		for (const Entry& item : matrix.rows[row]) {
			values[entry] = item.val;
			columns[entry] = narrow_mkw_u32_(
				item.col, "MKW matrix column index");
			++entry;
		}
	}
	row_offsets[row_count] = entry;

	auto staged_values = upload_cuda_buf(values);
	auto staged_columns = upload_cuda_buf(columns);
	auto staged_offsets = upload_cuda_buf(row_offsets);
	d_values = std::move(staged_values);
	d_columns = std::move(staged_columns);
	d_row_offsets = std::move(staged_offsets);
}

void upload_mkw_projection_(
	CuMkwBasisGpuCache& gpu,
	const BasisCache& host
) {
	// Keep both orientations because forward and backward use opposite products.
	// Values stay signed integers because the projection is integral.
	CudaBuf<int> values;
	CudaBuf<uint32_t> columns;
	CudaBuf<uint32_t> row_offsets;
	CudaBuf<int> values_t;
	CudaBuf<uint32_t> columns_t;
	CudaBuf<uint32_t> row_offsets_t;
	upload_mkw_csr_(host.inv_proj_mat, values, columns, row_offsets);
	upload_mkw_csr_(host.inv_proj_mat_transpose, values_t, columns_t, row_offsets_t);

	gpu.d_sparse_vals = std::move(values);
	gpu.d_sparse_cols = std::move(columns);
	gpu.d_sparse_row_ptr = std::move(row_offsets);
	gpu.d_sparse_vals_t = std::move(values_t);
	gpu.d_sparse_cols_t = std::move(columns_t);
	gpu.d_sparse_row_ptr_t = std::move(row_offsets_t);
	gpu.method = BranchedLogSigMethod::MkwBasis;
}

}  // namespace

std::unordered_map<
	CuBranchedLogCacheKey,
	CudaBranchedLogSigCache,
	CuBranchedLogCacheKeyHash
>& get_cuda_branched_log_sig_cache_map_() {
	static std::unordered_map<
		CuBranchedLogCacheKey,
		CudaBranchedLogSigCache,
		CuBranchedLogCacheKeyHash
	> cache;
	return cache;
}

std::mutex& get_cuda_branched_log_sig_cache_mu_() {
	static std::mutex mu;
	return mu;
}

void release_branched_log_sig_gpu_state() {
	std::lock_guard<std::mutex> lock(get_cuda_branched_log_sig_cache_mu_());
	cuda_sync_and_clear_device_map(
		get_cuda_branched_log_sig_cache_map_(),
		[](const CuBranchedLogCacheKey& key) { return key.device; });
}

void clear_cuda_branched_log_sig_gpu_cache_() {
	release_branched_log_sig_gpu_state();
}

void prepare_cuda_mkw_basis_cache_(
	const BranchedSigCache& cache,
	const BasisCache& host
) {
	if (!cache.planar)
		throw std::invalid_argument(
			"compressed branched log signatures require planar=True");
	const auto key = make_cuda_branched_log_cache_key_(
		cache.dimension, cache.max_nodes, true);
	std::lock_guard<std::mutex> lock(get_cuda_branched_log_sig_cache_mu_());
	auto [found, inserted] = get_cuda_branched_log_sig_cache_map_().try_emplace(key);
	if (found->second.basis) {
		if (host.method >= LogSigMethod::LyndonBasis
			&& found->second.basis->method < BranchedLogSigMethod::MkwBasis)
			upload_mkw_projection_(*found->second.basis, host);
		return;
	}

	auto gpu = std::make_unique<CuMkwBasisGpuCache>();
	gpu->compact_length = narrow_mkw_u32_(
		host.lyndon_idx.size(), "MKW basis length");
	if (gpu->compact_length != 0) {
		std::vector<uint32_t> indices(gpu->compact_length);
		for (uint32_t i = 0; i < gpu->compact_length; ++i)
			indices[i] = narrow_mkw_u32_(
				host.lyndon_idx[i], "MKW Lyndon flat index");
		gpu->d_lyndon_idx = upload_cuda_buf(indices);
	}
	gpu->method = BranchedLogSigMethod::MkwWords;
	if (host.method >= LogSigMethod::LyndonBasis)
		upload_mkw_projection_(*gpu, host);
	found->second.basis = std::move(gpu);
}

const CuMkwBasisGpuCache& get_cuda_mkw_basis_gpu_cache_(
	uint64_t dimension,
	uint64_t max_nodes,
	BranchedLogSigMethod method
) {
	const BranchedLogSigMethod basis_method = (std::min)(method, BranchedLogSigMethod::MkwBasis);
	const auto key = make_cuda_branched_log_cache_key_(dimension, max_nodes, true);
	std::lock_guard<std::mutex> lock(get_cuda_branched_log_sig_cache_mu_());
	auto found = get_cuda_branched_log_sig_cache_map_().find(key);
	if (found == get_cuda_branched_log_sig_cache_map_().end()
		|| !found->second.basis
		|| found->second.basis->method < basis_method)
		throw cache_not_found_error(
			"CUDA MKW basis cache not found - call prepare_branched_log_sig first");
	return *found->second.basis;
}

bool is_cuda_branched_log_horner_plan_prepared_(
	uint64_t dimension,
	uint64_t max_nodes,
	bool planar
) {
	const auto key = make_cuda_branched_log_cache_key_(
		dimension, max_nodes, planar);
	std::lock_guard<std::mutex> lock(get_cuda_branched_log_sig_cache_mu_());
	const auto found = get_cuda_branched_log_sig_cache_map_().find(key);
	return found != get_cuda_branched_log_sig_cache_map_().end()
		&& found->second.horner;
}

void prepare_cuda_branched_log_horner_plan_(
	const BranchedSigCache& c,
	const BranchedLogHornerPlan& plan
) {
	const uint64_t dimension = c.dimension;
	const uint64_t max_nodes = c.max_nodes;
	const bool planar = c.planar;
	const auto key = make_cuda_branched_log_cache_key_(
		dimension, max_nodes, planar);
	{
		std::lock_guard<std::mutex> lock(get_cuda_branched_log_sig_cache_mu_());
		auto found = get_cuda_branched_log_sig_cache_map_().find(key);
		if (found != get_cuda_branched_log_sig_cache_map_().end()
			&& found->second.horner)
			return;
	}

	const uint64_t num_trees = c.total_length - 1;
	const auto product_offsets32 = narrow_horner_vec_(plan.cuda_products.offsets);
	const auto product_factors32 = narrow_horner_vec_(plan.cuda_products.factors);
	const auto coproduct_offsets32 = narrow_horner_vec_(plan.coproduct_offsets);
	const auto coproduct_pairs32 = narrow_horner_vec_(plan.coproduct_pairs);
	const auto flat_to_product32 = narrow_horner_vec_(plan.flat_to_product);

	auto narrow32 = [](uint64_t v) -> uint32_t {
		if (v > UINT32_MAX)
			throw std::overflow_error("Branched log sig cache value exceeds uint32 range");
		return static_cast<uint32_t>(v);
	};

	auto gpu = std::make_unique<BranchedLogHornerPlanGPU>();
	gpu->total_length = narrow32(c.total_length);
	gpu->num_trees = narrow32(num_trees);
	gpu->product_count = narrow32(plan.product_count);
	gpu->max_nodes = static_cast<int>(max_nodes);
	gpu->d_product_offsets = upload_cuda_buf(product_offsets32);
	gpu->d_product_factors = upload_cuda_buf(product_factors32);
	gpu->d_coproduct_offsets = upload_cuda_buf(coproduct_offsets32);
	gpu->d_coproduct_pairs = upload_cuda_buf(coproduct_pairs32);
	gpu->d_flat_to_product = upload_cuda_buf(flat_to_product32);

	std::lock_guard<std::mutex> lock(get_cuda_branched_log_sig_cache_mu_());
	auto [found, inserted] = get_cuda_branched_log_sig_cache_map_().try_emplace(key);
	if (!found->second.horner)
		found->second.horner = std::move(gpu);
}

const BranchedLogHornerPlanGPU& get_branched_log_horner_plan_gpu_(
	uint64_t dimension,
	uint64_t max_nodes,
	bool planar
) {
	const auto key = make_cuda_branched_log_cache_key_(
		dimension, max_nodes, planar);
	std::lock_guard<std::mutex> lock(get_cuda_branched_log_sig_cache_mu_());
	auto found = get_cuda_branched_log_sig_cache_map_().find(key);
	if (found != get_cuda_branched_log_sig_cache_map_().end()
		&& found->second.horner)
		return *found->second.horner;
	throw cache_not_found_error(
		"CUDA branched log sig cache not found - call prepare_branched_log_sig with device='cuda' first");
}
