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

// Hardcoded BCH coefficients for log(exp(e0) * exp(e1)) in the 2-letter
// Lyndon bracket basis, degrees 1-20 (111013 entries total). These universal
// constants were generated offline by Harald Hofstatter's BCH implementation
// at commit d84ed5d3b77ce14c637f30963972ee6719ee2857. Lower degrees are strict
// prefixes of the arrays, and exact rational zeroes are normalized to 0.0.

#pragma once
#include <cstdint>

struct BchHardcodedData {
	const double* coefficients;
	const uint64_t* left_factor;
	const uint64_t* right_factor;
	uint64_t size;
};

const BchHardcodedData* get_hardcoded_bch_data(uint64_t degree) noexcept;
