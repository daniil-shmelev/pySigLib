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
#include <cstdint>
#include <limits>
#include <stdexcept>

// For the full BCK equation K = exp(V K), W = K^(-1/2) is bilinear on
// every pair of piecewise linear segments. Its vertex determinant is
// W00*W11 - W10*W01 = -Delta/2.
// Fit each signed self grid before evaluating any cross pairs.
// See benchmarks/branched_normalization/normalization.tex.

// Solve min_i W_ii(a) = (4 - 3a^2)^(-1/2) by bracketed interpolation.
// A failed trial (w = 0) lies above the root. At an admissible scale
// every displacement is bounded by sqrt(log 4) at the first level.
struct BranchedScaleSearch {
    double lo = 0., hi = 1., flo = .5, fhi = 0., a = 1.;
    int trials = 0;

#ifdef __CUDACC__
    __host__ __device__
#endif
    bool update(double w, double tolerance) {
        const double f = w - 1./sqrt(4.-3.*a*a);
        if (w > 0. && (fabs(f) < tolerance || hi-lo < 8.e-15*a)) return true;
        if (++trials >= 96) {
            a = 0.;
            return true;
        }
        if (f > 0.) { lo = a; flo = f; }
        else { hi = a; fhi = f; }
        const double t = flo/(flo-fhi);
        a = lo+(hi-lo)*fmin(.95, fmax(.05, t));
        return false;
    }
};

inline uint64_t branched_poly_mul(uint64_t a, uint64_t b) {
    if (b && a > std::numeric_limits<size_t>::max() / b)
        throw std::invalid_argument("branched polynomial kernel dimensions overflow");
    return a * b;
}

struct BranchedPolyDims {
    uint64_t rows, cols, cells, vertices, output;
    BranchedPolyDims(uint64_t length1, uint64_t length2, bool grid,
                      uint64_t batch, uint64_t dimension)
        : rows(length1), cols(length2) {
        if (!rows || !cols || !dimension)
            throw std::invalid_argument("branched polynomial kernel path lengths and dimension must be positive");
        cells = branched_poly_mul(rows - 1, cols - 1);
        vertices = branched_poly_mul(rows, cols);
        output = grid ? vertices : 1;
        branched_poly_mul(batch, branched_poly_mul(vertices, sizeof(double)));
        branched_poly_mul(vertices, 8 * sizeof(double));
    }
};

inline void branched_poly_check_status(int status) {
    if (status & 1)
        throw std::invalid_argument("branched polynomial kernel requires finite static-kernel increments");
    if (status & 2)
        throw std::invalid_argument("branched polynomial kernel could not fit a positive scale to the self increments");
    if (status & 4)
        throw std::invalid_argument("branched polynomial kernel encountered a nonpositive or nonfinite transformed value, check the static kernel or use float64");
    if (status & 8)
        throw std::invalid_argument("branched polynomial kernel output overflow, try float64");
    if (status & 16)
        throw std::invalid_argument("invalid branched polynomial kernel state: expected positive finite vertices and unit boundary values from a matching forward call");
}

// G[i,j] = dL/dDelta[i-1,j-1] = -(dL/dW[i,j]) / (2 W[i-1,j-1]).
// Substituting G into the reverse determinant rule cancels the three
// neighbouring denominators. Only the next row or two diagonals are needed.
template<class T>
#ifdef __CUDACC__
__host__ __device__
#endif
inline double branched_poly_gradient(const T* w, double seed, double down, double right,
                                      double diagonal, uint64_t i, uint64_t j,
                                      uint64_t rows, uint64_t cols) {
    const uint64_t k = i*cols+j;
    double g = seed == 0. ? 0. : seed/w[k]/w[k]/w[k];
    if (i+1 < rows) g += down*w[k+cols-1];
    if (j+1 < cols) g += right*w[k-cols+1];
    if (i+1 < rows && j+1 < cols) g -= diagonal*w[k+cols+1];
    return g/w[k-cols-1];
}
