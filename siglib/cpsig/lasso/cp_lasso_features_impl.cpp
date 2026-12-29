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

#include "common/cppch.h"
#include "common/cp_simd_config.h"
#include "lasso/cp_lasso_features.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "lasso/cp_lasso_features_impl.cpp"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace cpsig { namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

// Reverse-p pass fuses the shift from log-series level p+1 directly into level p's writes.
template<typename D>
void log_polynomial_block(D tag, const double* parent, const double* increments, double* out, double* values,
    size_t n, size_t l, size_t degree, size_t levels, size_t i) {
    const size_t stride = n * l;
    const auto inv_deg = hn::Set(tag, 1.0 / static_cast<double>(degree));
    auto shift = hn::Zero(tag);
    for (size_t p = levels + 1; p-- > 0;) {
        auto value = hn::Zero(tag);
        const auto root_c = hn::Set(tag, (p % 2 ? -1. : 1.) / (p + 1));
        for (size_t j = 0; j < l; ++j) {
            const size_t sample = j * n + i;
            const auto step = hn::Mul(hn::LoadU(tag, increments + sample), inv_deg);
            if (p < levels) hn::StoreU(hn::Add(value, shift), tag, out + p * (degree + 1) * stride + sample);
            for (size_t k = 0; k < degree; ++k) {
                const auto coefficient = parent ? hn::LoadU(tag, parent + (p * degree + k) * stride + sample) : root_c;
                value = hn::MulAdd(step, coefficient, value);
                if (p < levels) hn::StoreU(hn::Add(value, shift), tag, out + (p * (degree + 1) + k + 1) * stride + sample);
            }
        }
        if (!p) {
            if (!hn::AllTrue(tag, hn::IsFinite(value))) throw siglasso::NonfiniteError("Nonfinite log coefficient");
            hn::StoreU(value, tag, values + i);
        }
        shift = value;
    }
}

void log_polynomial_(const double* parent, const double* increments, double* out, double* values,
    uint64_t n, uint64_t l, uint64_t degree, uint64_t levels, uint64_t begin, uint64_t end) {
    const hn::ScalableTag<double> tag;
    const size_t lanes = hn::Lanes(tag);
    size_t i = begin;
    for (; i + lanes <= end; i += lanes) log_polynomial_block(tag, parent, increments, out, values, n, l, degree, levels, i);
    for (; i < end; ++i) log_polynomial_block(hn::CappedTag<double, 1>(), parent, increments, out, values, n, l, degree, levels, i);
}

// Integrate a child directly into the three moments (I, J, K) used by the final two
// letters and fuse the three per-sample terminal statistics into the shift pass.
template<size_t fixed_degree, typename D>
HWY_INLINE void log_child_integrals_block(D tag, const double* parent, const double* dx, double* out, double* values,
    double* stats, size_t n, size_t l, size_t degree, size_t i) {
    const size_t h = fixed_degree ? fixed_degree : degree;
    const size_t plane = n * l;
    auto first = hn::Zero(tag), second = hn::Zero(tag), third = hn::Zero(tag);
    const auto mean = hn::Set(tag, 1. / (h + 1)), moment = hn::Set(tag, 1. / ((h + 1) * (h + 2)));
    const auto inv_h = hn::Set(tag, 1. / h);
    const auto vhalf = hn::Set(tag, .5);
    const auto c1 = hn::Set(tag, 1.), c2 = hn::Set(tag, -.5), c3 = hn::Set(tag, 1. / 3.);
    for (size_t j = 0; j < l; ++j) {
        const size_t index = j * n + i;
        const auto step = hn::Mul(hn::LoadU(tag, dx + index), inv_h);
        auto integral = first, linear = first, extra = second;
        for (size_t k = 0; k < h; ++k) {
            const auto a = parent ? hn::LoadU(tag, parent + k * plane + index) : c1;
            const auto b = parent ? hn::LoadU(tag, parent + (h + k) * plane + index) : c2;
            const auto c = parent ? hn::LoadU(tag, parent + (2 * h + k) * plane + index) : c3;
            first = hn::MulAdd(step, a, first); second = hn::MulAdd(step, b, second); third = hn::MulAdd(step, c, third);
            integral = hn::Add(integral, first); linear = hn::MulAdd(hn::Set(tag, double(k + 2)), first, linear);
            extra = hn::Add(extra, second);
        }
        hn::StoreU(hn::Mul(integral, mean), tag, out + index);
        hn::StoreU(hn::Mul(linear, moment), tag, out + plane + index);
        hn::StoreU(hn::Mul(extra, mean), tag, out + 2 * plane + index);
    }
    if (!hn::AllTrue(tag, hn::IsFinite(first))) throw siglasso::NonfiniteError("Nonfinite log coefficient");
    hn::StoreU(first, tag, values + i);
    auto pw_sq = hn::Zero(tag), s_i2 = hn::Zero(tag), s_abs = hn::Zero(tag);
    for (size_t j = 0; j < l; ++j) {
        double* base = out + j * n + i;
        const auto iv = hn::Add(hn::LoadU(tag, base), second);
        const auto jv = hn::MulAdd(vhalf, second, hn::LoadU(tag, base + plane));
        const auto kv = hn::Add(hn::LoadU(tag, base + 2 * plane), third);
        hn::StoreU(iv, tag, base);
        hn::StoreU(jv, tag, base + plane);
        hn::StoreU(kv, tag, base + 2 * plane);
        if (stats) {
            const auto upper = hn::Add(iv, kv);
            const auto diag = hn::Sub(upper, jv);
            auto term = hn::Mul(diag, diag);
            term = hn::MulAdd(hn::Set(tag, static_cast<double>(j)), hn::Mul(kv, kv), term);
            term = hn::MulAdd(hn::Set(tag, static_cast<double>(l - j - 1)), hn::Mul(upper, upper), term);
            pw_sq = hn::Add(pw_sq, term);
            s_i2 = hn::MulAdd(iv, iv, s_i2);
            s_abs = hn::Add(s_abs, hn::Abs(iv));
        }
    }
    if (stats) {
        hn::StoreU(pw_sq, tag, stats + i);
        hn::StoreU(s_i2, tag, stats + n + i);
        hn::StoreU(s_abs, tag, stats + 2 * n + i);
    }
}

void log_child_integrals_(const double* parent, const double* dx, double* out, double* values, double* stats,
                         size_t n, size_t l, size_t h, size_t begin, size_t end) {
    const hn::ScalableTag<double> tag;
    const size_t lanes = hn::Lanes(tag);
    const auto apply = [&]<size_t degree>() {
        size_t i = begin;
        for (; i + lanes <= end; i += lanes) log_child_integrals_block<degree>(tag, parent, dx, out, values, stats, n, l, h, i);
        for (; i < end; ++i) log_child_integrals_block<degree>(hn::CappedTag<double, 1>(), parent, dx, out, values, stats, n, l, h, i);
    };
    if (h == 1) apply.template operator()<1>();
    else if (h == 2) apply.template operator()<2>();
    else if (h == 3) apply.template operator()<3>();
    else apply.template operator()<0>();
}

template<typename D>
void log_terminal_products_block(D tag, const double* integrals, const double* increments, const double* endpoints,
    const double* residual, double* out, size_t n, size_t l, size_t i) {
    const size_t stride = n * l;
    auto displacement = hn::Zero(tag);
    if (endpoints) displacement = hn::LoadU(tag, endpoints + i);
    else for (size_t j = 0; j < l; ++j)
        displacement = hn::Add(displacement, hn::LoadU(tag, increments + j * n + i));
    auto tail = displacement, squared = hn::Zero(tag), magnitude = hn::Zero(tag);
    const auto c1 = hn::Set(tag, 1.), chalf = hn::Set(tag, .5), cnhalf = hn::Set(tag, -.5);
    for (size_t j = 0; j < l; ++j) {
        const size_t idx = j * n + i;
        const auto step = hn::LoadU(tag, increments + idx);
        const auto left = hn::Mul(integrals ? hn::LoadU(tag, integrals + idx) : c1, tail);
        const auto right = hn::Mul(step, integrals ? hn::LoadU(tag, integrals + stride + idx) : chalf);
        const auto extra = hn::Mul(displacement, integrals ? hn::LoadU(tag, integrals + 2 * stride + idx) : cnhalf);
        const auto value = hn::Add(hn::Sub(left, right), extra);
        const auto absolute = hn::Add(hn::Add(hn::Abs(left), hn::Abs(right)), hn::Abs(extra));
        tail = hn::Sub(tail, step);
        hn::StoreU(value, tag, out + idx);
        squared = hn::MulAdd(value, value, squared);
        magnitude = hn::Add(magnitude, absolute);
    }
    const auto weight = hn::Abs(hn::LoadU(tag, residual + i));
    const auto norm = hn::Sqrt(hn::Add(squared, hn::Set(tag, 32. * (l + 1) * std::numeric_limits<double>::min())));
    hn::StoreU(hn::Mul(norm, weight), tag, out + stride + i);
    hn::StoreU(hn::Mul(magnitude, weight), tag, out + stride + n + i);
}

void log_terminal_products_(const double* integrals, const double* increments, const double* endpoints, const double* residual,
    double* out, uint64_t n, uint64_t l, uint64_t begin, uint64_t end) {
    const hn::ScalableTag<double> tag;
    const size_t lanes = hn::Lanes(tag);
    size_t i = begin;
    for (; i + lanes <= end; i += lanes) log_terminal_products_block(tag, integrals, increments, endpoints, residual, out, n, l, i);
    for (; i < end; ++i) log_terminal_products_block(hn::CappedTag<double, 1>(), integrals, increments, endpoints, residual, out, n, l, i);
}

template<bool HasProducts, typename D>
HWY_INLINE void log_terminal_values_block(D tag, const double* products, const double* increments, double* out,
    size_t n, size_t l, size_t i) {
    auto value = hn::Zero(tag);
    for (size_t j = 0; j < l; ++j) {
        const size_t idx = j * n + i;
        const auto step = hn::LoadU(tag, increments + idx);
        if constexpr (HasProducts) value = hn::MulAdd(hn::LoadU(tag, products + idx), step, value);
        else value = hn::Add(value, step);
    }
    if (!hn::AllTrue(tag, hn::IsFinite(value))) throw siglasso::NonfiniteError("Nonfinite log coefficient");
    hn::StoreU(value, tag, out + i);
}

template<bool HasProducts>
void log_terminal_values_loop(const double* products, const double* increments, double* out,
    uint64_t n, uint64_t l, uint64_t begin, uint64_t end) {
    const hn::ScalableTag<double> tag;
    const size_t lanes = hn::Lanes(tag);
    size_t i = begin;
    for (; i + 4 * lanes <= end; i += 4 * lanes) {
        auto v0 = hn::Zero(tag), v1 = v0, v2 = v0, v3 = v0;
        for (size_t j = 0; j < l; ++j) {
            const double* dx = increments + j * n + i;
            if constexpr (HasProducts) {
                const double* pr = products + j * n + i;
                v0 = hn::MulAdd(hn::LoadU(tag, pr), hn::LoadU(tag, dx), v0);
                v1 = hn::MulAdd(hn::LoadU(tag, pr + lanes), hn::LoadU(tag, dx + lanes), v1);
                v2 = hn::MulAdd(hn::LoadU(tag, pr + 2 * lanes), hn::LoadU(tag, dx + 2 * lanes), v2);
                v3 = hn::MulAdd(hn::LoadU(tag, pr + 3 * lanes), hn::LoadU(tag, dx + 3 * lanes), v3);
            } else {
                v0 = hn::Add(v0, hn::LoadU(tag, dx));
                v1 = hn::Add(v1, hn::LoadU(tag, dx + lanes));
                v2 = hn::Add(v2, hn::LoadU(tag, dx + 2 * lanes));
                v3 = hn::Add(v3, hn::LoadU(tag, dx + 3 * lanes));
            }
        }
        if (!hn::AllTrue(tag, hn::And(hn::And(hn::IsFinite(v0), hn::IsFinite(v1)), hn::And(hn::IsFinite(v2), hn::IsFinite(v3)))))
            throw siglasso::NonfiniteError("Nonfinite log coefficient");
        hn::StoreU(v0, tag, out + i); hn::StoreU(v1, tag, out + i + lanes);
        hn::StoreU(v2, tag, out + i + 2 * lanes); hn::StoreU(v3, tag, out + i + 3 * lanes);
    }
    for (; i + lanes <= end; i += lanes) log_terminal_values_block<HasProducts>(tag, products, increments, out, n, l, i);
    for (; i < end; ++i) log_terminal_values_block<HasProducts>(hn::CappedTag<double, 1>(), products, increments, out, n, l, i);
}

void log_terminal_values_(const double* products, const double* increments, double* out,
    uint64_t n, uint64_t l, uint64_t begin, uint64_t end) {
    if (products) log_terminal_values_loop<true>(products, increments, out, n, l, begin, end);
    else log_terminal_values_loop<false>(products, increments, out, n, l, begin, end);
}

} }
HWY_AFTER_NAMESPACE();
