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

#include "cu_branched_sig_cache.h"
#include "cu_disk_cache.h"
#include "../../shared/errors.h"
#include "../../shared/preparation/branched_sig/branched_sig_cache_io.h"
#include "../../shared/preparation/branched_sig/branched_sig_coef_cache.h"

#include <climits>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

struct BranchedSigCacheKey {
	int device = 0;
	uint64_t dimension = 0;
	uint64_t max_nodes = 0;
	bool planar = false;

	bool operator==(const BranchedSigCacheKey& other) const noexcept {
		return device == other.device
			&& dimension == other.dimension
			&& max_nodes == other.max_nodes
			&& planar == other.planar;
	}
};

struct BranchedSigCacheKeyHash {
	size_t operator()(const BranchedSigCacheKey& key) const noexcept {
		size_t h = std::hash<int>{}(key.device);
		auto combine = [&h](uint64_t value) {
			h ^= std::hash<uint64_t>{}(value) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
		};
		combine(key.dimension);
		combine(key.max_nodes);
		combine(static_cast<uint64_t>(key.planar));
		return h;
	}
};

struct BranchedSigCoefCacheKey {
	int device = 0;
	uint64_t data_dimension = 0;
	uint64_t dimension = 0;
	uint64_t max_nodes = 0;
	bool planar = false;
	std::vector<uint64_t> tree_data;

	bool operator==(const BranchedSigCoefCacheKey& other) const noexcept {
		return device == other.device
			&& data_dimension == other.data_dimension
			&& dimension == other.dimension
			&& max_nodes == other.max_nodes
			&& planar == other.planar
			&& tree_data == other.tree_data;
	}
};

struct BranchedSigCoefCacheKeyHash {
	size_t operator()(const BranchedSigCoefCacheKey& key) const noexcept {
		size_t h = std::hash<int>{}(key.device);
		auto combine = [&h](uint64_t value) {
			h ^= std::hash<uint64_t>{}(value) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
		};
		combine(key.data_dimension);
		combine(key.dimension);
		combine(key.max_nodes);
		combine(static_cast<uint64_t>(key.planar));
		for (uint64_t value : key.tree_data)
			combine(value);
		return h;
	}
};

std::unordered_map<
	BranchedSigCacheKey,
	std::unique_ptr<BranchedSigCacheGPU>,
	BranchedSigCacheKeyHash
> s_gpu_cache_map;
std::mutex s_gpu_cache_map_mu;

std::unordered_map<
	BranchedSigCoefCacheKey,
	std::unique_ptr<BranchedSigCoefCacheGPU>,
	BranchedSigCoefCacheKeyHash
> s_gpu_coef_cache_map;
std::mutex s_gpu_coef_cache_map_mu;

uint32_t narrow_u32_(uint64_t value, const char* msg) {
	if (value > UINT32_MAX)
		throw std::overflow_error(msg);
	return static_cast<uint32_t>(value);
}

std::vector<uint32_t> narrow_vec_u32_(const std::vector<uint64_t>& src, const char* msg) {
	std::vector<uint32_t> dst(src.size());
	for (size_t i = 0; i < src.size(); ++i)
		dst[i] = narrow_u32_(src[i], msg);
	return dst;
}

}  // namespace

void release_branched_sig_gpu_state() {
	{
		std::lock_guard<std::mutex> lock(s_gpu_cache_map_mu);
		cuda_sync_and_clear_device_map(
			s_gpu_cache_map,
			[](const BranchedSigCacheKey& key) { return key.device; });
	}
	{
		std::lock_guard<std::mutex> lock(s_gpu_coef_cache_map_mu);
		cuda_sync_and_clear_device_map(
			s_gpu_coef_cache_map,
			[](const BranchedSigCoefCacheKey& key) { return key.device; });
	}
}

void clear_cuda_branched_sig_gpu_cache_() {
	release_branched_sig_gpu_state();
}

void prepare_branched_sig_gpu_cache_(
	uint64_t dimension,
	uint64_t max_nodes,
	bool planar,
	bool use_disk,
	BranchedSigCache* host_cache
) {
	BranchedSigCacheKey key;
	CUDA_CHECK(cudaGetDevice(&key.device));
	key.dimension = dimension;
	key.max_nodes = max_nodes;
	key.planar = planar;
	if (host_cache == nullptr) {
		std::lock_guard<std::mutex> lock(s_gpu_cache_map_mu);
		if (s_gpu_cache_map.find(key) != s_gpu_cache_map.end())
			return;
	}

	BranchedSigCache c;
	if (use_disk)
		ensure_cuda_cache_dir_();
	if (!use_disk || !read_branched_sig_cache(
		get_cuda_cache_dir_() / cu_cache_folder_name,
		dimension, max_nodes, planar, c)) {
		c = BranchedSigCache(dimension, max_nodes, planar);
		if (use_disk)
			write_branched_sig_cache(
				get_cuda_cache_dir_() / cu_cache_folder_name, c);
	}
	{
		std::lock_guard<std::mutex> lock(s_gpu_cache_map_mu);
		if (s_gpu_cache_map.find(key) != s_gpu_cache_map.end()) {
			if (host_cache != nullptr)
				*host_cache = std::move(c);
			return;
		}
	}

	const uint64_t num_trees = c.total_length - 1;
	constexpr const char* kOverflow = "Branched sig cache value exceeds uint32 range";

	const auto coprod_data32 = narrow_vec_u32_(c.coproduct_data, kOverflow);
	const auto coprod_offsets32 = narrow_vec_u32_(c.coproduct_offsets, kOverflow);
	const auto labels_offsets32 = narrow_vec_u32_(c.node_labels_offsets, kOverflow);
	const auto order_index32 = narrow_vec_u32_(c.order_index, kOverflow);
	const auto chain_index_offsets32 = narrow_vec_u32_(c.chain_index_offsets, kOverflow);
	const auto chain_indices32 = narrow_vec_u32_(c.chain_indices, kOverflow);

	std::vector<float> inv_factorial_f32(num_trees);
	for (size_t i = 0; i < num_trees; ++i)
		inv_factorial_f32[i] = static_cast<float>(c.inv_tree_factorial[i]);

	auto gpu = std::make_unique<BranchedSigCacheGPU>();
	gpu->total_length = narrow_u32_(c.total_length, kOverflow);
	gpu->num_trees = narrow_u32_(num_trees, kOverflow);
	gpu->coprod_data_len = narrow_u32_(c.coproduct_data.size(), kOverflow);
	gpu->deriv_target_count = order_index32[static_cast<size_t>(max_nodes)] + 1;
	gpu->max_nodes = static_cast<int>(max_nodes);

	gpu->d_coprod_data32 = upload_cuda_buf(coprod_data32);
	gpu->d_coprod_offsets32 = upload_cuda_buf(coprod_offsets32);
	gpu->d_labels_offsets32 = upload_cuda_buf(labels_offsets32);
	gpu->d_order_index32 = upload_cuda_buf(order_index32);
	gpu->d_chain_index_offsets32 = upload_cuda_buf(chain_index_offsets32);
	gpu->d_chain_indices32 = upload_cuda_buf(chain_indices32);
	gpu->d_inv_factorial_f64 = upload_cuda_buf(c.inv_tree_factorial);
	gpu->d_inv_factorial_f32 = upload_cuda_buf(inv_factorial_f32);
	gpu->d_labels_data = upload_cuda_buf(c.node_labels_data);

	std::lock_guard<std::mutex> lock(s_gpu_cache_map_mu);
	s_gpu_cache_map.try_emplace(key, std::move(gpu));
	if (host_cache != nullptr)
		*host_cache = std::move(c);
}

const BranchedSigCacheGPU& get_gpu_cache(
	uint64_t dimension,
	uint64_t max_nodes,
	bool planar
) {
	BranchedSigCacheKey key;
	CUDA_CHECK(cudaGetDevice(&key.device));
	key.dimension = dimension;
	key.max_nodes = max_nodes;
	key.planar = planar;
	std::lock_guard<std::mutex> lock(s_gpu_cache_map_mu);
	const auto it = s_gpu_cache_map.find(key);
	if (it != s_gpu_cache_map.end())
		return *(it->second);
	throw cache_not_found_error(
		"CUDA branched sig cache not found - call prepare_branched_sig with device='cuda' first");
}

void prepare_branched_sig_coef_cache_cuda_(
	const uint64_t* tree_data,
	uint64_t tree_data_len,
	uint64_t data_dimension,
	uint64_t dimension,
	uint64_t max_nodes,
	bool planar,
	bool use_disk
) {
	if (data_dimension == 0)
		throw std::invalid_argument("prepare_branched_sig_coef_cuda received dimension 0");
	if (tree_data == nullptr && tree_data_len != 0)
		throw std::invalid_argument("prepare_branched_sig_coef_cuda received null tree_data");

	BranchedSigCoefCacheKey key;
	CUDA_CHECK(cudaGetDevice(&key.device));
	key.data_dimension = data_dimension;
	key.dimension = dimension;
	key.max_nodes = max_nodes;
	key.planar = planar;
	if (tree_data_len != 0)
		key.tree_data.assign(tree_data, tree_data + tree_data_len);

	{
		std::lock_guard<std::mutex> lock(s_gpu_coef_cache_map_mu);
		if (s_gpu_coef_cache_map.find(key) != s_gpu_coef_cache_map.end())
			return;
	}

	BranchedSigCoefCache cache;
	if (use_disk)
		ensure_cuda_cache_dir_();
	if (!use_disk || !read_branched_sig_coef_cache(
		get_cuda_cache_dir_() / cu_cache_folder_name, data_dimension, dimension,
		max_nodes, planar, key.tree_data, cache)) {
		cache = BranchedSigCoefCache(
			key.tree_data.data(), key.tree_data.size(), data_dimension, dimension,
			max_nodes, planar);
		if (use_disk)
			write_branched_sig_coef_cache(
				get_cuda_cache_dir_() / cu_cache_folder_name, data_dimension,
				dimension, max_nodes, planar, key.tree_data, cache);
	}

	constexpr const char* kValOverflow = "Branched sig coef cache value exceeds uint32 range";
	constexpr const char* kSizeOverflow = "Branched sig coef cache size exceeds uint32 range";

	const auto target_indices = narrow_vec_u32_(cache.target_indices, kValOverflow);
	const auto coprod_data = narrow_vec_u32_(cache.coproduct_data, kValOverflow);
	const auto coprod_offsets = narrow_vec_u32_(cache.coproduct_offsets, kValOverflow);
	const auto labels_offsets = narrow_vec_u32_(cache.node_labels_offsets, kValOverflow);
	const auto order_index = narrow_vec_u32_(cache.order_index, kValOverflow);
	const auto leaf_indices = narrow_vec_u32_(cache.leaf_indices, kValOverflow);
	std::vector<uint32_t> correction_offsets(cache.correction_indices.size());
	std::vector<uint32_t> correction_locals(cache.correction_indices.size());
	for (size_t i = 0; i < cache.correction_indices.size(); ++i) {
		correction_offsets[i] = narrow_u32_(cache.correction_indices[i].first, kSizeOverflow);
		correction_locals[i] = narrow_u32_(cache.correction_indices[i].second, kSizeOverflow);
	}
	std::vector<float> inv_factorial_f32(cache.inv_tree_factorial.size());
	for (size_t i = 0; i < cache.inv_tree_factorial.size(); ++i)
		inv_factorial_f32[i] = static_cast<float>(cache.inv_tree_factorial[i]);

	auto gpu = std::make_unique<BranchedSigCoefCacheGPU>();
	gpu->cache_size = narrow_u32_(cache.inv_tree_factorial.size(), kSizeOverflow);
	gpu->num_targets = narrow_u32_(cache.target_indices.size(), kSizeOverflow);
	gpu->coprod_data_len = narrow_u32_(cache.coproduct_data.size(), kSizeOverflow);
	gpu->correction_offsets = correction_offsets;
	gpu->dimension = narrow_u32_(dimension, kSizeOverflow);
	gpu->max_nodes = narrow_u32_(cache.max_nodes, kSizeOverflow);

	gpu->d_target_indices = upload_cuda_buf(target_indices);
	gpu->d_coprod_data = upload_cuda_buf(coprod_data);
	gpu->d_coprod_offsets = upload_cuda_buf(coprod_offsets);
	gpu->d_labels_offsets = upload_cuda_buf(labels_offsets);
	gpu->d_order_index = upload_cuda_buf(order_index);
	gpu->d_leaf_indices = upload_cuda_buf(leaf_indices);
	gpu->d_correction_offsets = upload_cuda_buf(correction_offsets);
	gpu->d_correction_locals = upload_cuda_buf(correction_locals);
	gpu->d_inv_factorial_f64 = upload_cuda_buf(cache.inv_tree_factorial);
	gpu->d_inv_factorial_f32 = upload_cuda_buf(inv_factorial_f32);
	gpu->d_labels_data = upload_cuda_buf(cache.node_labels_data);

	std::lock_guard<std::mutex> lock(s_gpu_coef_cache_map_mu);
	s_gpu_coef_cache_map.try_emplace(std::move(key), std::move(gpu));
}

const BranchedSigCoefCacheGPU& get_branched_sig_coef_cache_cuda_(
	const uint64_t* tree_data,
	uint64_t tree_data_len,
	uint64_t data_dimension,
	uint64_t dimension,
	uint64_t max_nodes,
	bool planar
) {
	if (tree_data == nullptr && tree_data_len != 0)
		throw std::invalid_argument("branched_sig_coef_cuda received null tree_data");
	BranchedSigCoefCacheKey key;
	CUDA_CHECK(cudaGetDevice(&key.device));
	key.data_dimension = data_dimension;
	key.dimension = dimension;
	key.max_nodes = max_nodes;
	key.planar = planar;
	if (tree_data_len != 0)
		key.tree_data.assign(tree_data, tree_data + tree_data_len);

	std::lock_guard<std::mutex> lock(s_gpu_coef_cache_map_mu);
	const auto it = s_gpu_coef_cache_map.find(key);
	if (it == s_gpu_coef_cache_map.end())
		throw cache_not_found_error(
			"CUDA branched signature coefficient cache not found - call prepare_branched_sig_coef with device='cuda' first");
	return *(it->second);
}
