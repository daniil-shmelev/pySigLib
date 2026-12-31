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
#include <cmath>
#include <cstddef>
#include <limits>

namespace siglasso {

inline double terminal_roundoff(size_t degree, size_t samples, size_t segments) {
    const double d = static_cast<double>(degree + 2);
    const double s = static_cast<double>(segments + 1);
    const double n = static_cast<double>(samples + 1);
    return (32. * d * d * s + 16. * n) * std::numeric_limits<double>::epsilon();
}

// Solves A x = rhs in place for symmetric positive-definite A whose upper triangle
// (matrix[i * n + j], j >= i) is populated in row-major order. Writes lower factor L
// into matrix[i * n + j] (j <= i) without overwriting unread upper-triangle entries.
inline bool solve_positive_definite(double* matrix, double* rhs, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        double* row_i = matrix + i * n;
        for (size_t j = 0; j <= i; ++j) {
            const double* row_j = matrix + j * n;
            double sum = row_j[i];
            for (size_t k = 0; k < j; ++k) sum -= row_i[k] * row_j[k];
            if (i == j) {
                if (!(sum > 0.) || !std::isfinite(sum)) return false;
                row_i[i] = std::sqrt(sum);
            } else {
                row_i[j] = sum / row_j[j];
            }
        }
    }
    for (size_t i = 0; i < n; ++i) {
        const double* row_i = matrix + i * n;
        double sum = rhs[i];
        for (size_t k = 0; k < i; ++k) sum -= row_i[k] * rhs[k];
        rhs[i] = sum / row_i[i];
    }
    for (size_t i = n; i-- > 0;) {
        double sum = rhs[i];
        for (size_t k = i + 1; k < n; ++k) sum -= matrix[k * n + i] * rhs[k];
        rhs[i] = sum / matrix[i * n + i];
        if (!std::isfinite(rhs[i])) return false;
    }
    return true;
}

} // namespace siglasso
