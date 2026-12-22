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

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace pysiglib_math {

inline uint64_t checked_add(uint64_t a, uint64_t b, const char* message) {
	if (b > std::numeric_limits<uint64_t>::max() - a)
		throw std::overflow_error(message);
	return a + b;
}

inline uint64_t checked_mul(uint64_t a, uint64_t b, const char* message) {
	if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
		throw std::overflow_error(message);
	return a * b;
}

inline size_t checked_size_add(size_t left, size_t right, const char* op_name) {
	if (right > std::numeric_limits<size_t>::max() - left)
		throw std::overflow_error(std::string(op_name) + ": size addition overflow");
	return left + right;
}

inline size_t checked_size_mul(size_t left, size_t right, const char* op_name) {
	if (left != 0 && right > std::numeric_limits<size_t>::max() / left)
		throw std::overflow_error(std::string(op_name) + ": size multiplication overflow");
	return left * right;
}

}  // namespace pysiglib_math
