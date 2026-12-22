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

#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <utility>

// Thread-safe cache registry storing immutable std::shared_ptr<const Value>
// snapshots so readers remain safe across concurrent upgrades and clear().
template<typename Key, typename Value, typename Hash = std::hash<Key>>
class LockedCacheRegistry {
public:
	std::shared_ptr<const Value> find(const Key& key) const {
		std::shared_lock lock(mu_);
		const auto it = map_.find(key);
		return it != map_.end() ? it->second : nullptr;
	}

	template<typename Pred>
	std::shared_ptr<const Value> find_if(const Key& key, Pred&& pred) const {
		std::shared_lock lock(mu_);
		const auto it = map_.find(key);
		if (it != map_.end() && pred(*it->second))
			return it->second;
		return nullptr;
	}

	std::shared_ptr<const Value> insert_if_absent(
		Key key,
		std::shared_ptr<const Value> value
	) {
		std::unique_lock lock(mu_);
		auto [it, inserted] = map_.try_emplace(std::move(key), std::move(value));
		return it->second;
	}

	template<typename Pred>
	std::shared_ptr<const Value> insert_or_replace_if(
		Key key,
		std::shared_ptr<const Value> value,
		Pred&& should_replace
	) {
		std::unique_lock lock(mu_);
		const auto it = map_.find(key);
		if (it == map_.end()) {
			auto [inserted_it, inserted] = map_.emplace(std::move(key), std::move(value));
			return inserted_it->second;
		}
		if (should_replace(*it->second))
			it->second = std::move(value);
		return it->second;
	}

	void clear() {
		std::unique_lock lock(mu_);
		map_.clear();
	}

private:
	mutable std::shared_mutex mu_;
	std::unordered_map<Key, std::shared_ptr<const Value>, Hash> map_;
};
