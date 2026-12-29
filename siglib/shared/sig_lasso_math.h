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
#include <limits>

namespace siglasso {

inline double terminal_roundoff(size_t degree, size_t samples, size_t segments) {
    const double d = static_cast<double>(degree + 2);
    const double s = static_cast<double>(segments + 1);
    const double n = static_cast<double>(samples + 1);
    return (32. * d * d * s + 16. * n) * std::numeric_limits<double>::epsilon();
}

} // namespace siglasso
