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

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>

// Each coordinate starts with its root count, followed by (label, child count) pairs in preorder.
inline std::pair<uint64_t, uint64_t> validate_tree_data(
	std::span<const uint64_t> data,
	uint64_t dimension,
	bool planar
) {
	if (data.empty())
		throw std::invalid_argument("branched_sig_coef tree_data must not be empty");
	const uint64_t count = data.front();
	data = data.subspan(1);
	if (count == 0)
		throw std::invalid_argument("branched_sig_coef requires at least one tree");
	if (count > data.size())
		throw std::invalid_argument("branched_sig_coef tree_data is truncated");

	uint64_t max_nodes = 0;
	for (uint64_t i = 0; i < count; ++i) {
		if (data.empty())
			throw std::invalid_argument("branched_sig_coef tree_data is truncated");
		uint64_t pending = data.front();
		data = data.subspan(1);
		if (!planar && pending > 1)
			throw std::invalid_argument("non-planar branched_sig_coef element must contain at most one tree");
		if (pending > data.size() / 2)
			throw std::invalid_argument("branched_sig_coef root count is invalid");

		uint64_t nodes = 0;
		while (pending != 0) {
			const uint64_t label = data[0];
			const uint64_t children = data[1];
			data = data.subspan(2);
			if (label >= dimension)
				throw std::invalid_argument("branched_sig_coef tree label is outside the path dimension");
			--pending;
			if (children > data.size() / 2 - pending)
				throw std::invalid_argument("branched_sig_coef child count is invalid");
			pending += children;
			++nodes;
		}
		max_nodes = std::max(max_nodes, nodes);
	}
	if (!data.empty())
		throw std::invalid_argument("branched_sig_coef tree_data has trailing values");
	return {count, max_nodes};
}
