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
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#endif

#ifdef __CUDACC__
#define WORD_HD __host__ __device__
#define WORD_INLINE __forceinline__
#elif defined(_MSC_VER)
#define WORD_HD
#define WORD_INLINE __forceinline
#else
#define WORD_HD
#define WORD_INLINE inline __attribute__((always_inline))
#endif

namespace word_coefficient {

enum Method { horner = 0, prefix_suffix = 1 };

inline void check_method(int method) {
    if (method != horner && method != prefix_suffix) throw std::invalid_argument("Invalid coefficient method");
}

inline uint64_t add(uint64_t a, uint64_t b) {
    if (b > UINT64_MAX - a) throw std::overflow_error("Coefficient size addition overflow");
    return a + b;
}
inline uint64_t mul(uint64_t a, uint64_t b) {
    if (a && b > UINT64_MAX / a) throw std::overflow_error("Coefficient size multiplication overflow");
    return a * b;
}
inline uint64_t environment_option(const char* name, uint64_t fallback) {
#ifdef _WIN32
    char buffer[32];
    const auto size = GetEnvironmentVariableA(name, buffer, sizeof(buffer));
    if (!size) return fallback;
    if (size >= sizeof(buffer)) throw std::invalid_argument("Coefficient environment option is too long");
    const char* value = buffer;
#else
    const char* value = std::getenv(name);
#endif
    if (!value || !*value) return fallback;
    uint64_t bytes = 0;
    for (const char* digit = value; *digit; ++digit) {
        if (*digit < '0' || *digit > '9') throw std::invalid_argument("Coefficient environment option must be an unsigned integer");
        bytes = add(mul(bytes, 10), *digit - '0');
    }
    return bytes;
}
inline uint64_t workspace_limit() {
    const uint64_t bytes = environment_option("PYSIGLIB_COEFFICIENT_WORKSPACE_BYTES", 256ULL << 20);
    if (!bytes) throw std::invalid_argument("PYSIGLIB_COEFFICIENT_WORKSPACE_BYTES must be positive");
    return bytes;
}

struct Words {
    static constexpr uint64_t stack_capacity = 256;
    uint64_t stack_buf[stack_capacity];
    std::vector<uint64_t> heap_buf;
    uint64_t* packed = stack_buf;
    uint64_t count, width = 0, max_degree = 0, index_count = 0;
    Words(const uint64_t* indices, const uint64_t* degrees, uint64_t size, uint64_t dimension, bool prefixes)
        : count(size) {
        if (!dimension || !size || !degrees) throw std::invalid_argument("Invalid coefficient dimensions");
        for (uint64_t w = 0; w < size; ++w) index_count = add(index_count, degrees[w]);
        if (index_count && !indices) throw std::invalid_argument("Missing coefficient word indices");
        const uint64_t total = add(mul(size, 3), index_count);
        if (total > stack_capacity) {
            heap_buf.resize(total);
            packed = heap_buf.data();
        }
        uint64_t offset = 0;
        for (uint64_t w = 0; w < size; ++w) {
            packed[w] = degrees[w];
            packed[size + w] = offset;
            packed[2 * size + w] = width;
            max_degree = std::max(max_degree, degrees[w]);
            width = add(width, prefixes ? std::max<uint64_t>(degrees[w], 1) : 1);
            offset += degrees[w];
        }
        for (uint64_t i = 0; i < index_count; ++i) {
            if (indices[i] >= dimension) throw std::invalid_argument("Coefficient word index out of range");
            packed[3 * size + i] = indices[i];
        }
    }
    const uint64_t* word(uint64_t w) const { return packed + 3 * count + packed[count + w]; }
};

template<class T>
struct ScalarOps {
    static constexpr T maximum = std::numeric_limits<T>::max();
    static constexpr T minimum = std::numeric_limits<T>::min();
    WORD_HD static bool finite(T x) { return x <= maximum && x >= -maximum; }
    WORD_HD static bool tiny(T raw, T x) {
        return raw != T(0) && x < minimum && x > -minimum;
    }
    WORD_HD static T mul_div(T x, T y, uint64_t j) {
        const T bound = T(j) * minimum;
        return x < bound && x > -bound ? (x * y) / T(j) : (x / T(j)) * y;
    }
};

template<class T>
WORD_HD WORD_INLINE T point(const T* path, uint64_t vertex, uint64_t channel, uint64_t dimension,
    uint64_t n, bool time_aug, bool lead_lag, T end_time) {
    if (time_aug && channel == dimension * (lead_lag ? 2 : 1))
        return n ? T(vertex) * (end_time / T(n)) : T(0);
    const uint64_t row = lead_lag ? vertex / 2 + ((vertex % 2) && channel >= dimension) : vertex;
    return path[row * dimension + (lead_lag && channel >= dimension ? channel - dimension : channel)];
}

template<class T>
WORD_HD void axis_forward(T dx, uint64_t degree, T* result, bool prefixes) {
    T term = 1;
    for (uint64_t j = 1; j <= degree; ++j) {
        term = ScalarOps<T>::mul_div(dx, term, j);
        if (prefixes) result[j - 1] = term;
    }
    if (!prefixes || !degree) result[0] = term;
}

template<class T>
WORD_HD T axis_backward(T dx, const T* seeds, uint64_t degree, bool terminal) {
    T grad = seeds[terminal ? 0 : degree - 1];
    for (uint64_t j = degree - 1; j > 0; --j)
        grad = (terminal ? T(0) : seeds[j - 1]) + ScalarOps<T>::mul_div(dx, grad, j);
    return grad;
}

// Keep the exponent separately when a prefix leaves the scalar range.
struct Scaled {
    double fraction;
    int64_t exponent;

    WORD_HD explicit Scaled(double value) : fraction(value), exponent(0) {}
    WORD_HD void multiply_divide(double x, double divisor) {
        int a, b, shift;
        const double ratio = x / divisor, product = fraction * ratio;
        if (fabs(ratio) >= ScalarOps<double>::minimum && fabs(product) >= ScalarOps<double>::minimum
            && ScalarOps<double>::finite(product)) {
            fraction = frexp(product, &shift);
            exponent += shift;
            return;
        }
        if (x == 0 || fraction == 0) {
            fraction = 0;
            exponent = 0;
            return;
        }
        const double numerator = frexp(x, &a), denominator = frexp(divisor, &b);
        fraction = frexp(fraction * (numerator / denominator), &shift);
        exponent += a - b + shift;
    }
    WORD_HD double shifted(int64_t shift) const {
        return ldexp(fraction, int(shift < -2048 ? -2048 : shift > 2048 ? 2048 : shift));
    }
    WORD_HD void add(double value) {
        if (value == 0) return;
        int shift;
        const double mantissa = frexp(value, &shift);
        if (fraction == 0 || shift >= exponent) {
            fraction = shifted(exponent - shift) + mantissa;
            exponent = shift;
        } else {
            const int64_t gap = exponent - shift;
            if (gap <= 1074) fraction += ldexp(mantissa, -int(gap));
        }
    }
};

template<class T>
constexpr unsigned normal_factorial_degree = sizeof(T) == sizeof(float) ? 33 : 170;

// A deep axis word can have a finite endpoint even when an intermediate power overflows.
template<bool Backward, class T>
WORD_HD T scaled_axis(T dx, uint64_t degree, const T* seeds, T* output, bool all_prefixes) {
    int dx_exponent = 0, shift = 0;
    const double step = frexp(double(dx), &dx_exponent);
    Scaled value(frexp(Backward ? double(seeds[all_prefixes ? degree - 1 : 0]) : 1., &shift));
    value.exponent = shift;
    const uint64_t count = Backward ? degree - 1 : degree;
    for (uint64_t k = 1; k <= count; ++k) {
        const uint64_t j = Backward ? degree - k : k;
        value.fraction = frexp(value.fraction * (step / double(j)), &shift);
        value.exponent += dx_exponent + shift;
        if constexpr (Backward) {
            if (all_prefixes) value.add(seeds[j - 1]);
        } else if (all_prefixes) output[j - 1] = T(value.shifted(value.exponent));
    }
    return T(value.shifted(value.exponent));
}

template<class T, bool Backward, class Scatter>
WORD_HD bool axis_word(const T* x, T* out, const T* weights, const uint64_t* word, uint64_t m,
    uint64_t dim, uint64_t length, bool prefixes, bool terminal, bool ta, bool ll, T time, Scatter scatter) {
    if (!m) { if constexpr (!Backward) *out = 1; return true; }
    const uint64_t c = word[0], n = (length - 1) * (ll ? 2 : 1);
    const bool clock = ta && c == dim * (ll ? 2 : 1);
    if (Backward && clock) return true;
    const T dx = point(x, n, c, dim, n, ta, ll, time) - point(x, 0, c, dim, n, ta, ll, time);
    if (!ScalarOps<T>::finite(dx)) return false;
    const bool deep = m > normal_factorial_degree<T> && (dx > T(1) || dx < T(-1));
    if constexpr (Backward) {
        const T value = deep ? scaled_axis<true>(dx, m, weights, static_cast<T*>(nullptr), !terminal)
                             : axis_backward(dx, weights, m, terminal);
        const uint64_t col = ll && c >= dim ? c - dim : c;
        scatter(out + col, -value);
        scatter(out + (length - 1) * dim + col, value);
    } else if (deep) {
        const T value = scaled_axis<false>(dx, m, static_cast<const T*>(nullptr), out, prefixes);
        if (!prefixes) *out = value;
    } else axis_forward(dx, m, out, prefixes);
    return true;
}

template<bool Backward, class T, class A>
WORD_HD void single_segment_word(const T* dx, uint64_t m, const T* seeds, bool terminal,
    bool prefixes, T* output, A* state, T* grad) {
    using Ops = ScalarOps<A>;
    bool scaled = false;
    state[0] = 1;
    for (uint64_t j = 1; j <= m; ++j) {
        const A v = Ops::mul_div(dx[j-1], state[j-1], j);
        scaled |= !Ops::finite(v) || (dx[j-1] != 0 && Ops::tiny(state[j-1], v));
        state[j] = v;
    }
    if constexpr (Backward) {
        A weight = seeds[terminal ? 0 : m-1];
        for (uint64_t j = m; j; --j) {
            const A derivative = Ops::mul_div(state[j-1], weight, j);
            grad[j-1] = T(derivative);
            scaled |= !Ops::finite(derivative) || (state[j-1] != 0 && Ops::tiny(weight, derivative));
            if (j > 1) {
                const A v = Ops::mul_div(dx[j-1], weight, j);
                scaled |= !Ops::finite(v) || (dx[j-1] != 0 && Ops::tiny(weight, v));
                weight = terminal ? v : v + seeds[j-2];
                scaled |= !Ops::finite(weight);
            }
        }
    }
    if (scaled) {
        for (uint64_t j = 0; scaled && j < m; ++j) {
            scaled = ScalarOps<T>::finite(dx[j]);
            if constexpr (Backward) scaled = scaled && ScalarOps<T>::finite(seeds[terminal ? 0 : j]);
        }
    }
    if (!scaled) {
        if constexpr (!Backward) {
            if (prefixes) for (uint64_t j = 0; j < m; ++j) output[j] = T(state[j+1]);
            else *output = T(state[m]);
        }
        return;
    }

    Scaled prefix(1);
    uint64_t zeros = 0;
    for (uint64_t j = 1; j <= m; ++j) {
        const T v = dx[j-1];
        zeros += v == 0;
        prefix.multiply_divide(v == 0 ? 1. : double(v), double(j));
        if constexpr (!Backward) if (prefixes || j == m)
            output[prefixes ? j-1 : 0] = zeros ? T(0) : T(prefix.shifted(prefix.exponent));
    }
    if constexpr (Backward) {
        Scaled weight(1);
        weight.multiply_divide(seeds[terminal ? 0 : m-1], 1.);
        for (uint64_t j = m; j; --j) {
            const T v = dx[j-1];
            zeros -= v == 0;
            prefix.multiply_divide(double(j), v == 0 ? 1. : double(v));
            const Scaled derivative(weight.fraction * prefix.fraction / double(j));
            grad[j-1] = zeros ? T(0) : T(derivative.shifted(weight.exponent + prefix.exponent));
            if (j > 1) {
                weight.multiply_divide(v, double(j));
                if (!terminal) weight.add(seeds[j-2]);
            }
        }
    }
}

// Divided Horner rows keep the factorial inside the product. Used on range-sensitive inputs.
template<bool Backward, bool Replay = false, class T, class Scatter>
WORD_HD void horner_word(const T* x, T* output, const T* saved, const T* seeds, const uint64_t* word,
    uint64_t m, uint64_t dim, uint64_t length, bool ta, bool ll, T time, bool prefixes, bool terminal,
    T* scratch, Scatter scatter, uint64_t scratch_size = 0) {
    const uint64_t n = length ? (length - 1) * (ll ? 2 : 1) : 0;
    T* state = scratch;
    T* dx = state + m + 1;
    T* adj = dx + m;
    T* row = adj + m;
    T* grad = row + m;
    T* after = grad + m;
    state[0] = T(1);
    if (!m) { if constexpr (!Backward) output[0] = 1; return; }
    auto increments = [&](uint64_t t) {
        for (uint64_t j = 0; j < m; ++j)
            dx[j] = point(x, t + 1, word[j], dim, n, ta, ll, time) - point(x, t, word[j], dim, n, ta, ll, time);
    };
    if (n == 1) {
        increments(0);
        if (sizeof(T) == sizeof(float) && m <= 20) {
            double wide[21];
            single_segment_word<Backward>(dx, m, seeds, terminal, prefixes, output, wide, grad);
        } else single_segment_word<Backward>(dx, m, seeds, terminal, prefixes, output, state, grad);
        if constexpr (Backward) for (uint64_t j = 0; j < m; ++j) {
            const uint64_t c = word[j];
            if (ta && c == dim) continue;
            scatter(output + c, -grad[j]);
            scatter(output + dim + c, grad[j]);
        }
        return;
    }
    auto update = [&](uint64_t depth, T sign) {
        for (uint64_t j = depth; j; --j) {
            T value = T(1);
            for (uint64_t k = 0; k < j; ++k)
                value = state[k + 1] + ScalarOps<T>::mul_div(sign * dx[k], value, j - k);
            state[j] = value;
        }
    };
    for (uint64_t j = 1; j <= m; ++j) state[j] = 0;
    if (!Backward || (!Replay && !saved && n > 1)) {
        for (uint64_t t = 0; t < n; ++t) {
            increments(t);
            if (!t) {
                for (uint64_t j = 1; j <= m; ++j) state[j] = ScalarOps<T>::mul_div(dx[j-1], state[j-1], j);
            } else update(m, T(1));
        }
    }
    if constexpr (!Backward) {
        if (prefixes) for (uint64_t j = 0; j < m; ++j) output[j] = state[j+1];
        else output[0] = state[m];
    } else {
        for (uint64_t j = 0; j < m; ++j) {
            if (!Replay && saved) state[j+1] = saved[j];
            adj[j] = terminal ? (j+1 == m ? seeds[0] : T(0)) : seeds[j];
            after[j] = 0;
        }
        uint64_t block_begin = n;
        T* tape = after + m;
        const uint64_t slots = Replay ? (scratch_size - (6 * m + 1)) / m : 0;
        for (uint64_t t = n; t-- > 0;) {
            if constexpr (Replay) if (t) {
                // Replay positive-time products to avoid cancellation in deep inverse products.
                if (t < block_begin) {
                    block_begin = slots > t ? 1 : t + 1 - (slots ? slots : 1);
                    for (uint64_t j = 1; j < m; ++j) state[j] = 0;
                    for (uint64_t k = 0; k < t; ++k) {
                        increments(k);
                        update(m-1, T(1));
                        if (slots && k+1 >= block_begin) for (uint64_t j = 1; j < m; ++j)
                            tape[(k+1-block_begin)*m + j] = state[j];
                    }
                }
                if (slots) for (uint64_t j = 1; j < m; ++j) state[j] = tape[(t-block_begin)*m + j];
            }
            increments(t);
            if (!t) {
                for (uint64_t j = 1; j < m; ++j) state[j] = ScalarOps<T>::mul_div(dx[j-1], state[j-1], j);
                for (uint64_t j = m; j; --j) {
                    grad[j-1] = ScalarOps<T>::mul_div(state[j-1], adj[j-1], j);
                    if (j > 1) adj[j-2] += ScalarOps<T>::mul_div(dx[j-1], adj[j-1], j);
                }
            } else {
                if constexpr (!Replay) update(m-1, T(-1));
                for (uint64_t k = 0; k < m; ++k) grad[k] = 0;
                for (uint64_t j = 1; j <= m; ++j) {
                    row[0] = 1;
                    for (uint64_t k = 1; k < j; ++k)
                        row[k] = state[k] + ScalarOps<T>::mul_div(dx[k-1], row[k-1], j-k+1);
                    T weight = adj[j-1];
                    for (uint64_t k = j; k-- > 0;) {
                        grad[k] += ScalarOps<T>::mul_div(row[k], weight, j-k);
                        weight = ScalarOps<T>::mul_div(dx[k], weight, j-k);
                        if (k) adj[k-1] += weight;
                    }
                }
            }
            // A segment followed by its inverse has identity signature for every turnaround point.
            bool retraced = t + 1 < n;
            for (uint64_t j = 0; retraced && j < m; ++j) {
                const uint64_t c = word[j];
                retraced = point(x, t, c, dim, n, ta, ll, time) == point(x, t + 2, c, dim, n, ta, ll, time);
            }
            for (uint64_t j = 0; j < m; ++j) {
                const uint64_t c = word[j];
                if (ta && c == dim * (ll ? 2 : 1)) continue;
                const bool lead = ll && c >= dim;
                const uint64_t vertex = ll ? (t+1)/2 + ((t+1)%2 && lead) : t+1;
                const uint64_t col = lead ? c-dim : c;
                if (!retraced) scatter(output + vertex * dim + col, grad[j] - after[j]);
                if (!t) scatter(output+col, -grad[j]);
                after[j] = grad[j];
            }
        }
    }
}

} // namespace word_coefficient
