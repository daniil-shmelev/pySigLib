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

#pragma once

#include "common/cu_runtime_utils.h"

#include <cstdint>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <vector>

struct CuPolyTableCacheKey {
	int device = 0;
	uint64_t order = 0;

	bool operator==(const CuPolyTableCacheKey& other) const noexcept {
		return device == other.device && order == other.order;
	}
};

struct CuPolyTableCacheKeyHash {
	size_t operator()(const CuPolyTableCacheKey& key) const noexcept {
		size_t h = std::hash<int>{}(key.device);
		h ^= std::hash<uint64_t>{}(key.order) + 0x9e3779b97f4a7c15ULL
			+ (h << 6) + (h >> 2);
		return h;
	}
};

template<typename Tag>
class CudaPolyTableCache {
public:
	template<typename T, typename Builder>
	const T* get_or_build(uint64_t order, Builder&& build_host_tables) {
		CuPolyTableCacheKey key;
		CUDA_CHECK(cudaGetDevice(&key.device));
		key.order = order;

		std::lock_guard<std::mutex> lock(mutex_);
		auto& map = table_map_<T>();
		if (const auto it = map.find(key); it != map.end())
			return it->second.get();

		const std::vector<T> host_tables = build_host_tables(order);
		auto [inserted_it, _] = map.emplace(key, upload_cuda_buf(host_tables));
		return inserted_it->second.get();
	}

	void release() {
		std::lock_guard<std::mutex> lock(mutex_);
		cuda_sync_and_clear_device_map(
			table_map_<float>(),
			[](const CuPolyTableCacheKey& key) { return key.device; });
		cuda_sync_and_clear_device_map(
			table_map_<double>(),
			[](const CuPolyTableCacheKey& key) { return key.device; });
	}

private:
	template<typename T>
	std::unordered_map<
		CuPolyTableCacheKey, CudaBuf<T>, CuPolyTableCacheKeyHash
	>& table_map_() {
		if constexpr (std::is_same_v<T, float>)
			return float_tables_;
		else
			return double_tables_;
	}

	std::mutex mutex_;
	std::unordered_map<
		CuPolyTableCacheKey, CudaBuf<float>, CuPolyTableCacheKeyHash
	> float_tables_;
	std::unordered_map<
		CuPolyTableCacheKey, CudaBuf<double>, CuPolyTableCacheKeyHash
	> double_tables_;
};
