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

#include <cstdint>
#include <stdexcept>
#include <string>

inline void validate_path_transform(uint64_t dimension, uint64_t length, bool time_aug, bool lead_lag) {
	if (dimension == 0)
		throw std::invalid_argument("transform_path received path of dimension 0");
	if ((time_aug || lead_lag) && length == 0)
		throw std::invalid_argument("transform_path received an empty path");
	if (time_aug && length < 2)
		throw std::invalid_argument("transform_path(time_aug=True) requires path length >= 2, got " + std::to_string(length) + ".");
}

inline void validate_path_transform_backprop(uint64_t dimension, uint64_t length, bool lead_lag) {
	if (dimension == 0)
		throw std::invalid_argument("transform_path_backprop received path of dimension 0");
	if (lead_lag && length == 0)
		throw std::invalid_argument("transform_path_backprop received an empty path");
}

inline void validate_signature_correction(
	const void* correction,
	uint64_t correction_len,
	uint64_t dimension,
	uint64_t degree,
	bool lead_lag
) {
	if (correction_len == 0)
		return;
	if (correction == nullptr)
		throw std::invalid_argument("correction pointer is null but correction_len is nonzero");
	if (lead_lag)
		throw std::invalid_argument("correction cannot be used with lead_lag=True");
	if (degree < 2)
		throw std::invalid_argument("correction must be empty when degree < 2");

	uint64_t offset = 0;
	uint64_t level_size = dimension;
	for (uint64_t level = 2; level <= degree; ++level) {
		if (dimension != 0 && level_size > UINT64_MAX / dimension)
			throw std::overflow_error("correction level size overflow");
		level_size *= dimension;
		if (offset > UINT64_MAX - level_size)
			throw std::overflow_error("correction length overflow");
		offset += level_size;
		if (offset == correction_len)
			return;
		if (offset > correction_len)
			break;
	}
	throw std::invalid_argument("correction length must be a prefix of tensor levels 2..degree");
}
