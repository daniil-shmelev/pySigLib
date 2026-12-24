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

#include "common/cp_simd_config.h"
#include "hwy/highway.h"
#if defined(CPSIG_CP_PREFIX_SUFFIX_DETAIL_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CPSIG_CP_PREFIX_SUFFIX_DETAIL_H_
#undef CPSIG_CP_PREFIX_SUFFIX_DETAIL_H_
#else
#define CPSIG_CP_PREFIX_SUFFIX_DETAIL_H_
#endif
#include "prefix_suffix.h"
#include "common/cp_simd-inl.h"

HWY_BEFORE_NAMESPACE();
namespace cpsig {
namespace HWY_NAMESPACE {
namespace cpu_detail {
using namespace prefix_suffix;

template<typename T>
void right_factor(T* result, const T* suffix, const T* v, uint64_t j, uint64_t b, const Layout& l) {
    const Simd<T> simd;
    const uint64_t lanes = hn::Lanes(simd);
    result[0] = 1;
    T scale = 1;
    for (uint64_t f = 2; f <= j + 1; ++f) scale /= T(f);
    for (uint64_t level = 1; level <= b; ++level) {
        const uint64_t previous = l.power[level - 1];
        const T reciprocal = T(1) / T(j + b - level + 2);
        for (uint64_t channel = l.d; channel-- > 0;) {
            T* destination = result + channel * previous;
            const T* source = suffix + l.offset[level] + channel * previous;
            const T multiplier = v[channel] * reciprocal;
            uint64_t x = 0;
            for (; x + lanes <= previous; x += lanes) {
                auto value = hn::Add(hn::LoadU(simd, source + x), hn::Mul(hn::Set(simd, multiplier), hn::LoadU(simd, result + x)));
                if (level == b) value = hn::Mul(value, hn::Set(simd, scale));
                hn::StoreU(value, simd, destination + x);
            }
            for (; x < previous; ++x) {
                const T value = source[x] + multiplier * result[x];
                destination[x] = level == b ? value * scale : value;
            }
        }
    }
    if (!b) result[0] = scale;
}

template<typename T>
HWY_INLINE void prepend_level_values(T* destination, const T* source, T* work, const T* v,
    uint64_t d, uint64_t previous, T reciprocal, bool last) {
    for (uint64_t channel = d; channel-- > 0;) {
        T* row = destination + channel * previous;
        const T multiplier = v[channel] * reciprocal;
        if (last) {
            vec_mult_add(row, source, multiplier, previous);
            vec_mult_add(row, work, multiplier, previous);
        } else {
            vec_add_scaled(row, source, work, multiplier, previous);
        }
    }
}

template<typename T>
inline void prepend_generic(T* state, const T* v, const Layout& layout, T* work, uint64_t degree) {
    for (uint64_t k = degree; k > 1; --k) {
        const T initial_reciprocal = T(1) / T(k);
        for (uint64_t channel = 0; channel < layout.d; ++channel)
            work[channel] = v[channel] * initial_reciprocal;
        for (uint64_t level = 1; level < k; ++level) {
            const uint64_t previous = layout.power[level];
            const T reciprocal = T(1) / T(k - level);
            prepend_level_values(level + 1 == k ? state + layout.offset[k] : work,
                state + layout.offset[level], work, v, layout.d, previous, reciprocal, level + 1 == k);
        }
    }
    for (uint64_t channel = 0; channel < layout.d; ++channel) state[1 + channel] += v[channel];
}

template<typename T>
inline void prepend(T* state, const T* v, const Layout& layout, T* work) {
    prepend_generic(state, v, layout, work, layout.scan_degree);
}

template<typename T>
void tensor_powers(const T* v, T* powers, uint64_t degree, const Layout& l) {
    powers[0] = 1;
    for (uint64_t k = 1; k <= degree; ++k)
        for (uint64_t x = 0; x < l.power[k - 1]; ++x)
            vec_mult_assign(powers + l.offset[k] + x * l.d, v, powers[l.offset[k - 1] + x], l.d);
}

template<typename T>
void tensor_powers_backprop(const T* v, const T* powers, T* deriv, T* dv, uint64_t degree, const Layout& l) {
    for (uint64_t k = degree; k > 1; --k)
        for (uint64_t x = 0; x < l.power[k - 1]; ++x)
            deriv[l.offset[k - 1] + x] += dot_product_mult_add(v, deriv + l.offset[k] + x * l.d,
                dv, powers[l.offset[k - 1] + x], l.d);
    if (degree) for (uint64_t c = 0; c < l.d; ++c) dv[c] += deriv[1 + c];
}

template<typename T>
void right_factor_backprop(const T* suffix, const T* v, const T* deriv, T* dsuffix, T* dv,
    uint64_t j, uint64_t b, const Layout& l, T* history, T* work) {
    history[0] = 1;
    T scale = 1;
    for (uint64_t f = 2; f <= j + 1; ++f) scale /= T(f);
    for (uint64_t k = 1; k < b; ++k) {
        const uint64_t previous = l.power[k - 1];
        const T reciprocal = T(1) / T(j + b - k + 2);
        for (uint64_t c = 0; c < l.d; ++c) {
            T* row = history + l.offset[k] + c * previous;
            std::copy_n(suffix + l.offset[k] + c * previous, previous, row);
            vec_mult_add(row, history + l.offset[k - 1], v[c] * reciprocal, previous);
        }
    }
    vec_mult_assign(work + l.offset[b], deriv, scale, l.power[b]);
    for (uint64_t k = b; k > 0; --k) {
        const uint64_t previous = l.power[k - 1];
        const T reciprocal = T(1) / T(j + b - k + 2);
        if (k == 1) {
            for (uint64_t c = 0; c < l.d; ++c) {
                dsuffix[1 + c] += work[1 + c];
                dv[c] += work[1 + c] * reciprocal;
            }
            break;
        }
        T* lower = work + l.offset[k - 1];
        std::fill_n(lower, previous, T(0));
        for (uint64_t c = 0; c < l.d; ++c) {
            const uint64_t word = l.offset[k] + c * previous;
            vec_mult_add(dsuffix + word, work + word, T(1), previous);
            dv[c] += dot_product_mult_add(history + l.offset[k - 1],
                work + word, lower, v[c] * reciprocal, previous) * reciprocal;
        }
    }
}

template<bool Prepend, typename T>
void horner_backprop(const T* state, const T* v, T* deriv, T* dv, uint64_t degree,
    const Layout& l, T* history, T* work) {
    for (uint64_t c = 0; c < l.d; ++c) dv[c] += deriv[1 + c];
    // Reverse the descending level updates in ascending order.
    for (uint64_t target = 2; target <= degree; ++target) {
        for (uint64_t c = 0; c < l.d; ++c) history[1 + c] = v[c] / T(target);
        for (uint64_t k = 1; k + 1 < target; ++k) {
            const uint64_t size = l.power[k];
            const T reciprocal = T(1) / T(target - k);
            if constexpr (Prepend) {
                for (uint64_t c = 0; c < l.d; ++c)
                    vec_add_scaled(history + l.offset[k + 1] + c * size, state + l.offset[k],
                        history + l.offset[k], v[c] * reciprocal, size);
            } else {
                for (uint64_t x = 0; x < size; ++x)
                    vec_mult_assign(history + l.offset[k + 1] + x * l.d, v,
                        (state[l.offset[k] + x] + history[l.offset[k] + x]) * reciprocal, l.d);
            }
        }
        const T* upper = deriv + l.offset[target];
        for (uint64_t k = target - 1; k > 0; --k) {
            const uint64_t size = l.power[k];
            const T reciprocal = T(1) / T(target - k);
            T* lower = work + l.offset[k];
            T* node = history + l.offset[k];
            vec_mult_add(node, state + l.offset[k], T(1), size);
            if constexpr (Prepend) {
                std::fill_n(lower, size, T(0));
                for (uint64_t c = 0; c < l.d; ++c) {
                    dv[c] += reciprocal * dot_product_mult_add(node, upper + c * size,
                        lower, v[c] * reciprocal, size);
                }
            } else {
                for (uint64_t x = 0; x < size; ++x)
                    lower[x] = reciprocal * dot_product_mult_add(v, upper + x * l.d, dv, node[x] * reciprocal, l.d);
            }
            vec_mult_add(deriv + l.offset[k], lower, T(1), size);
            upper = lower;
        }
        for (uint64_t c = 0; c < l.d; ++c) dv[c] += work[1 + c] / T(target);
    }
}

} // namespace cpu_detail
}
}
HWY_AFTER_NAMESPACE();
#endif
