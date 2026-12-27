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
#include "../../shared/branched_polynomial.h"
#include <cmath>

// The solver accepts precomputed increments or two paths. The kernel type
// and parameter follow sig_kernel_paths (squared scale or inverse bandwidth).
enum class PolySource { Gram, Linear, Rbf };

template<class T, PolySource source>
struct PolyInput {
    static constexpr bool paths = source != PolySource::Gram;
    static constexpr bool rbf = source == PolySource::Rbf;
    const T* x;
    const T* y = nullptr;
    uint64_t dim = 0;
    T param = 1;
    const T* gain = nullptr;
    T* pullback = nullptr;

    double factor() const {
        if constexpr (paths) return *gain;
        return 1.;
    }

    PolyInput pair(uint64_t b, const BranchedPolyDims& d) const {
        if constexpr (paths)
            return {x+b*d.rows*dim, y+b*d.cols*dim, dim, param, gain+b, pullback ? pullback+b : nullptr};
        else
            return {x ? x+b*d.cells : nullptr};
    }

    double increment(uint64_t i, uint64_t j, uint64_t cols) const {
        if constexpr (!paths) return x[(i-1)*(cols-1)+j-1];
        const T* a = x+(i-1)*dim;
        const T* b = y+(j-1)*dim;
        double dot = 0.;
        for (uint64_t k = 0; k < dim; ++k)
            dot += (double(a[dim+k])-a[k])*(double(b[dim+k])-b[k]);
        return param*dot;
    }

    double similarity(uint64_t i, uint64_t j) const {
        double dist = 0.;
        for (uint64_t k = 0; k < dim; ++k) {
            const double diff = double(x[i*dim+k])-y[j*dim+k];
            dist += diff*diff;
        }
        // An infinite coordinate would otherwise give a finite value and
        // a NaN gradient (zero times infinity).
        return std::isfinite(dist) ? exp(-param*dist) : dist;
    }

    // G is the increment gradient. Undo the two differences to get the
    // coefficient of each RBF vertex. For linear kernels keep one difference
    // on each path to avoid cancellation under large translations.
    double accumulate(T* dx, T* dy, uint64_t i, uint64_t j,
                      double g, double down, double right, double diagonal) const {
        const T* a = x+i*dim;
        const T* b = y+j*dim;
        if constexpr (rbf) {
            const double p = factor()*(g-down-right+diagonal)*similarity(i,j);
            const double weight = 2.*param*p;
            for (uint64_t k = 0; k < dim; ++k) {
                const double v = weight*(double(b[k])-a[k]);
                if (dx) dx[i*dim+k] += T(v);
                if (dy) dy[j*dim+k] -= T(v);
            }
            return p;
        } else {
            const double weight = factor()*param;
            if (dx && j)
                for (uint64_t k = 0; k < dim; ++k)
                    dx[i*dim+k] += T(weight*(g-down)*(double(b[k])-(b-dim)[k]));
            if (dy && i)
                for (uint64_t k = 0; k < dim; ++k)
                    dy[j*dim+k] += T(weight*(g-right)*(double(a[k])-(a-dim)[k]));
            return i && j ? factor()*g*increment(i,j,0) : 0.;
        }
    }
};

template<class T, class Fn>
void with_poly_paths(const T* x, const T* y, uint64_t batch, uint64_t dim,
                     const BranchedPolyDims& d, int kernel_type, T param,
                     const T* gain, T* pullback, Fn fn) {
    if (batch && (!x || !y || !gain)) throw std::invalid_argument("null branched polynomial path buffer");
    branched_poly_mul(branched_poly_mul(batch, d.rows + d.cols),
                    branched_poly_mul(dim, sizeof(T)));
    if (kernel_type == 0 && param >= 0 && std::isfinite(param))
        fn(PolyInput<T, PolySource::Linear>{x, y, dim, param, gain, pullback});
    else if (kernel_type == 1 && param > 0 && std::isfinite(param))
        fn(PolyInput<T, PolySource::Rbf>{x, y, dim, param, gain, pullback});
    else
        throw std::invalid_argument("invalid branched polynomial static kernel type or parameter");
}
