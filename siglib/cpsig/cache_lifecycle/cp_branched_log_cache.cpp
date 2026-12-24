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
#include "errors.h"
#include "cp_branched_log_cache.h"

#include "disk_cache.h"
#include "locked_cache_registry.h"
#include "preparation/log_sig/lyndon_words.h"

namespace {
using BranchedLogSigCacheRegistry_ = LockedCacheRegistry<
	std::pair<uint64_t, uint64_t>,
	BranchedLogSigCache,
	PairHash>;

BranchedLogSigCacheRegistry_& branched_log_sig_cache_registry_() {
	static BranchedLogSigCacheRegistry_ registry;
	return registry;
}
}  // namespace

void prepare_branched_log_sig_cache(
	const BranchedSigCache& cache,
	BranchedLogSigMethod method,
	bool use_disk
) {
	const auto key = make_branched_sig_cache_key(cache.dimension, cache.max_nodes, cache.planar);
	auto& registry = branched_log_sig_cache_registry_();
	if (registry.find_if(key, [method](const BranchedLogSigCache& entry) { return entry.supports(method); }))
		return;

	const std::filesystem::path cache_directory = use_disk ? get_cache_dir() / cache_folder_name : std::filesystem::path{};
	auto built = std::make_shared<BranchedLogSigCache>(cache, method, cache_directory, use_disk);
	registry.insert_or_replace_if(
		key,
		std::move(built),
		[method](const BranchedLogSigCache& existing) { return !existing.supports(method); });
}

std::shared_ptr<const BranchedLogSigCache> get_branched_log_sig_cache_(
	const BranchedSigCache& cache,
	BranchedLogSigMethod method
) {
	const auto key = make_branched_sig_cache_key(
		cache.dimension, cache.max_nodes, cache.planar);
	auto entry = branched_log_sig_cache_registry_().find_if(
		key,
		[method](const BranchedLogSigCache& cached) { return cached.supports(method); });
	if (!entry)
		throw cache_not_found_error(
			"Branched log signature cache not found - call prepare_branched_log_sig first");
	return entry;
}

void clear_branched_log_sig_cache() {
	branched_log_sig_cache_registry_().clear();
}
