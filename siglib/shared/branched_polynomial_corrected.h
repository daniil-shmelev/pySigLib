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
#include "branched_polynomial.h"

// Infinite-depth BCK kernel with per-segment corrections.
//
// Each segment has generators g_w for the words w of length 1..levels: the
// increment, then the corrections. With F = log K, U_w = <B_w(Z_x), Z_y> and
// V_w = <Z_x, B_w(Z_y)> for |w| < levels, and a_p = sum_u g_pu U_u,
// b_p = sum_u h_pu V_u (U = V = 1 at the empty word),
//
//     F_st = sum_p K^|p| a_p b_p,
//     dU_w/dt = sum_{w=pu} K^|p| b_p U_u,   dV_w/ds = sum_{w=pu} K^|p| a_p V_u.
//
// Each cell is solved by collocation at q x q Gauss-Legendre points, with the
// right-hand sides interpolated by polynomials of degree q-1 in s and in t.
// The error is of order 2q in the step size. Neighbouring cells only exchange
// F and U at the Gauss points of edges along path 1, F and V at those of edges
// along path 2, and F at the vertices.
//
// The value type V is double, or a SIMD vector that holds several cells.

#if defined(__CUDACC__)
#define BRANCHED_FN __host__ __device__ __forceinline__
#define BRANCHED_CONST __host__ __device__
#define BRANCHED_LAMBDA
#elif defined(_MSC_VER)
#define BRANCHED_FN __forceinline
#define BRANCHED_CONST
#define BRANCHED_LAMBDA
#else
// Lambdas need the attribute as well, or they are compiled for the baseline CPU.
#define BRANCHED_FN inline __attribute__((always_inline))
#define BRANCHED_CONST
#define BRANCHED_LAMBDA __attribute__((always_inline))
#endif

constexpr int BRANCHED_MAX_LEVELS = 16;
constexpr int BRANCHED_MAX_NODES = 16;

// Gauss-Legendre rule on [0, 1]. Column j of the matrix holds the integrals
// from 0 to every node of the j-th Lagrange polynomial.
template<int Q>
struct GaussRule {
    double weight[Q], matrix[Q*Q];
    explicit GaussRule(int q) {
        double x[Q], p[Q+1][Q];
        auto legendre = [&](double z, auto&& set) {
            double previous = 1., value = z;
            set(0, 1.);
            for (int k = 1; k <= q; ++k) {
                set(k, value);
                const double next = ((2*k+1)*z*value-k*previous)/(k+1);
                previous = value;
                value = next;
            }
        };
        for (int i = 0; i < q; ++i) {
            double z = -cos(3.14159265358979323846*(i+.75)/(q+.5)), slope = 1.;
            for (int step = 0; step < 100; ++step) {
                double top = 0., below = 0.;
                legendre(z, [&](int k, double v) { if (k == q) top = v; if (k == q-1) below = v; });
                slope = q*(z*top-below)/(z*z-1.);
                const double move = top/slope;
                z -= move;
                if (fabs(move) < 1.e-16) break;
            }
            x[i] = z;
            weight[i] = 1./((1.-z*z)*slope*slope);
        }
        for (int i = 0; i < q; ++i) legendre(x[i], [&](int k, double v) { p[k][i] = v; });
        for (int j = 0; j < q; ++j)
            for (int i = 0; i < q; ++i) {
                double sum = x[i]+1.;
                for (int k = 1; k < q; ++k) sum += (p[k+1][i]-p[k-1][i])*p[k][j];
                matrix[j*q+i] = .5*weight[j]*sum;
            }
    }
    BRANCHED_FN double operator()(int i, int j, int q) const { return matrix[j*q+i]; }
};

// The points of a cell form rows with a common node along s. On the CPU one
// caller handles all rows. On CUDA every row has its own thread, and the shape
// is replaced by one that exchanges values between them.
struct CorrectedRows {
    static constexpr bool split = false;
    BRANCHED_FN static constexpr int node(int row) { return row; }
    BRANCHED_FN static constexpr bool owns(int) { return true; }
    template<class V> BRANCHED_FN static V sum(V x) { return x; }
    BRANCHED_FN static double largest(double x) { return x; }
};

// Words are ordered by length and then lexicographically.
template<int D, int M, int Q>
struct CorrectedShape : CorrectedRows {
    static constexpr bool fixed = true;
    // Rule for the first trials of the scale search. It fits in the same buffers.
    using Coarse = CorrectedShape<D, M, (Q < 2 ? Q : 2)>;
    Coarse coarse() const { return {}; }
    GaussRule<Q> rule{Q};
    BRANCHED_FN static constexpr int levels() { return M; }
    BRANCHED_FN static constexpr int nodes() { return Q; }
    BRANCHED_FN static constexpr int rows() { return Q; }
    BRANCHED_CONST static constexpr uint64_t words(int k) { uint64_t r = 1; for (int i = 0; i < k; ++i) r *= D; return r; }
    BRANCHED_CONST static constexpr uint64_t offset(int k) { uint64_t r = 0; for (int i = 1; i < k; ++i) r += words(i); return r; }
    // Doubles per point in the scratch space, for arrays of fixed size.
    static constexpr uint64_t per_point() {
        uint64_t fields = 0;
        for (int i = 1, words = D; i < M; ++i, words *= D) fields += words;
        return 5+8*fields;
    }
};

template<>
struct CorrectedShape<0, 0, 0> : CorrectedRows {
    static constexpr bool fixed = false;
    using Coarse = CorrectedShape;
    Coarse coarse() const { return {count[1], m, q < 2 ? q : 2}; }
    int m, q;
    uint64_t count[BRANCHED_MAX_LEVELS+1], start[BRANCHED_MAX_LEVELS+2];
    GaussRule<BRANCHED_MAX_NODES> rule;
    CorrectedShape(uint64_t dim, int levels, int nodes) : m(levels), q(nodes), rule(nodes) {
        count[0] = 1;
        start[0] = start[1] = 0;
        for (int k = 1; k <= m; ++k) {
            count[k] = branched_poly_mul(count[k-1], dim);
            start[k+1] = start[k]+count[k];
        }
    }
    BRANCHED_FN int levels() const { return m; }
    BRANCHED_FN int nodes() const { return q; }
    BRANCHED_FN int rows() const { return q; }
    BRANCHED_FN uint64_t words(int k) const { return count[k]; }
    BRANCHED_FN uint64_t offset(int k) const { return start[k]; }
};

// Sizes in doubles. Fields are the words shorter than levels.
template<class S> BRANCHED_CONST constexpr uint64_t corrected_fields(const S& s) { return s.offset(s.levels()); }
template<class S> BRANCHED_CONST constexpr uint64_t corrected_generators(const S& s) { return s.offset(s.levels()+1); }
template<class S> BRANCHED_CONST constexpr uint64_t corrected_points(const S& s) { return uint64_t(s.rows())*s.nodes(); }
// An edge holds F and its fields at the nodes, then F at both ends.
template<class S> BRANCHED_CONST constexpr uint64_t corrected_edge(const S& s) { return s.nodes()*(1+corrected_fields(s))+2; }
// K, U and V at the points of one cell, then F at its upper vertex.
template<class S> BRANCHED_CONST constexpr uint64_t corrected_values(const S& s) { return corrected_points(s)*(1+2*corrected_fields(s))+1; }
template<class S> BRANCHED_CONST constexpr uint64_t corrected_scratch(const S& s) { return corrected_points(s)*(5+8*corrected_fields(s)); }
constexpr int CORRECTED_MAX_ITERATIONS = 200;

// Overloaded for SIMD vectors: corrected_top is the largest lane, and every
// lane must be below the limit. NaN is not.
BRANCHED_FN double corrected_max(double x, double y) { return x > y ? x : y; }
BRANCHED_FN double corrected_abs(double x) { return fabs(x); }
BRANCHED_FN double corrected_exp(double x) { return exp(x); }
BRANCHED_FN double corrected_top(double x) { return x; }
BRANCHED_FN bool corrected_below(double x, double limit) { return x < limit; }

// Fix the common sizes at compile time.
template<class Fn>
void with_corrected_shape(uint64_t dim, uint64_t levels, uint64_t order, Fn&& fn) {
    if (!dim || !levels || levels > BRANCHED_MAX_LEVELS)
        throw std::invalid_argument("branched corrections support levels up to 16 and need a positive dimension");
    if (order >= BRANCHED_MAX_NODES) throw std::invalid_argument("the order of the corrected kernel is too large");
    auto fixed = [&]<int D>() {
        if (order == 1) fn(CorrectedShape<D, 2, 2>{});
        else if (order == 2) fn(CorrectedShape<D, 2, 3>{});
        else if (order == 3) fn(CorrectedShape<D, 2, 4>{});
        else return false;
        return true;
    };
    if (levels == 2) {
        if (dim == 1 && fixed.template operator()<1>()) return;
        if (dim == 2 && fixed.template operator()<2>()) return;
        if (dim == 3 && fixed.template operator()<3>()) return;
        if (dim == 4 && fixed.template operator()<4>()) return;
    }
    fn(CorrectedShape<0, 0, 0>(dim, static_cast<int>(levels), static_cast<int>(order)+1));
}

// Generators of one segment. Words of length k are multiplied by a^k.
struct CorrectedPowers {
    double power[BRANCHED_MAX_LEVELS+1];
    BRANCHED_CONST CorrectedPowers(int levels, double a) {
        power[0] = 1.;
        for (int k = 1; k <= levels; ++k) power[k] = power[k-1]*a;
    }
};

template<class T>
struct CorrectedSegment {
    const T* values;
    const double* power;
    BRANCHED_FN double operator()(uint64_t index, int length) const { return double(values[index])*power[length]; }
};

// Fixed-point iteration: stop once the next change would be below tol, or
// when rounding errors keep the change from falling further.
struct CorrectedIteration {
    double tol, last = 0.;
    int count = 0;
    BRANCHED_FN bool converged(double change, double size) {
        const double goal = tol*size;
        const bool done = change <= goal || (change < .1*last && change*change <= goal*last)
                          || (change >= last && change <= 1.e-12*size && count);
        last = change;
        ++count;
        return done;
    }
    // Also true for NaN.
    BRANCHED_FN bool failed(double change) const { return !(change < 1.e100) || count >= CORRECTED_MAX_ITERATIONS; }
};

// Solve min_i W_ii(a) = (4 - 3a^2)^(-1/2), where W = K^(-1/2). One straight
// segment without corrections has W = 1 - c a^2, so the search looks for the
// fixed point of a -> model(c(a)), by secant steps inside a bracket. A failed
// sweep reports w = 0 and lies above the root. The first trials use the coarse
// rule and only locate the root.
struct CorrectedScaleSearch {
    double lo = 0., hi = 1., a, last = 0., miss = 0., slope = 1.;
    bool coarse = true;
    int trials = 0;

    // The root of 1 - c a^2 = (4 - 3a^2)^(-1/2).
    BRANCHED_FN static double model(double c) {
        double t = 1./(1.+c);
        for (int k = 0; k < 40; ++k) {
            const double r = 1./sqrt(4.-3.*t), move = (1.-c*t-r)/(c+1.5*r*r*r);
            t += move;
            if (fabs(move) < 1.e-16*t) break;
        }
        return sqrt(t < 1. ? t : 1.);
    }
    // size is the largest prefix displacement.
    BRANCHED_FN explicit CorrectedScaleSearch(double size) { a = model(.5*size*size); }
    BRANCHED_FN double tol() const { return coarse ? 1.e-7 : 1.e-15; }

    // Returns true when finished. A failed search leaves a = 0.
    BRANCHED_FN bool update(double w) {
        const double f = w-1./sqrt(4.-3.*a*a);
        if (f > 0.) lo = a; else hi = a;
        if (!coarse && w > 0. && (fabs(f) < 1.e-14 || hi-lo < 1.e-15*a)) return true;
        if (++trials >= 128) { a = 0.; return true; }
        double step = -1., spread = 1., now = 1.;
        if (w > 0.) {
            now = a-model(w < 1. ? (1.-w)/(a*a) : 0.);
            if (last > 0. && a != last) {
                slope = (now-miss)/(a-last);
                spread = fabs(a-last)/a;
            }
            last = a;
            miss = now;
            step = a-now/slope;
        }
        const bool inside = step >= lo && step <= hi;
        // The error of a secant step is about the miss times the last distance.
        const double error = fabs(now)*spread/a;
        if (coarse && ((inside && error < 1.e-5) || hi-lo < 1.e-3*a)) {
            // The accurate rule has a slightly different root.
            coarse = false;
            if (inside) a = step;
            lo = last = 0.;
            hi = 1.;
            return false;
        }
        a = inside ? step : lo > 0. ? .5*(lo+hi) : .7*hi;
        return !coarse && inside && error < 1.e-15;
    }
};

struct CorrectedDims {
    uint64_t batch, dim, segments1, segments2, output;
    bool grid;
    CorrectedDims(uint64_t batch, uint64_t dim, uint64_t segments1, uint64_t segments2, bool grid)
        : batch(batch), dim(dim), segments1(segments1), segments2(segments2), grid(grid) {
        output = grid ? branched_poly_mul(segments1+1, segments2+1) : 1;
        branched_poly_mul(batch, branched_poly_mul(output, sizeof(double)));
        branched_poly_mul(branched_poly_mul(segments1+1, segments2+1), 4096*sizeof(double));
    }
    // Position of the upper vertex of cell (i, j) in the output of one pair, or -1.
    BRANCHED_FN int64_t target(uint64_t i, uint64_t j) const {
        if (grid) return (i+1)*(segments2+1)+j+1;
        return i+1 == segments1 && j+1 == segments2 ? 0 : -1;
    }
    BRANCHED_FN bool border(uint64_t k) const { return grid ? k <= segments2 || k%(segments2+1) == 0 : !segments1 || !segments2; }
};
