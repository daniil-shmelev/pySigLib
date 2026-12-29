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
#include "cpsig.h"
#include "common/cp_simd_config.h"
#include "sig_lasso_core.h"
#include "sig_lasso_math.h"
#include "lasso/cp_lasso_features.h"
#include "common/multithreading.h"
#include <bit>
#include <cstring>
#include <tuple>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "lasso/cp_sig_lasso_impl.cpp"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace cpsig { namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

inline double ipow(double x, size_t p) {
    double r = 1.;
    while (p) {
        if (p & 1u) r *= x;
        p >>= 1;
        if (p) x *= x;
    }
    return r;
}

class LassoCPU final : public siglasso::Backend {
    using FloatBuf = siglasso::FloatArray;
    FloatBuf alloc_float(size_t size) {
        const size_t bytes = siglasso::multiply(size, sizeof(float));
        budget->acquire(bytes);
        float* data;
        try { data = new float[size]; } catch (...) { budget->release(bytes); throw; }
        return {data, size, std::shared_ptr<void>(data, [account = budget, bytes](void* p) { delete[] static_cast<float*>(p); account->release(bytes); })};
    }
    static float upper_float(double value) {
        const auto code = static_cast<float>(value);
        return code < value ? std::nextafter(code, std::numeric_limits<float>::infinity()) : code;
    }
    static double panel_value(uint16_t bits) {
        return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
    }
    static uint16_t upper_panel(double value) {
        if (value <= 0.) return 0;
        const float f = upper_float(value);
        const uint32_t u = std::bit_cast<uint32_t>(f);
        return static_cast<uint16_t>((u + 0xFFFFu) >> 16);
    }

    bool terminal_only_ = false;
    size_t proposal_degree = 0;
    size_t batch_leaf_count_ = 0;
    const double* batch_leaf_res_[siglasso::max_response_batch]{};
    double batch_leaf_allow_[siglasso::max_response_batch]{};
    double batch_leaf_pen_[siglasso::max_response_batch]{};
    const std::atomic<double>* target_scaled_cut_ = nullptr;
    const std::atomic<double>* target_raw_cut_ = nullptr;
    bool max_global_mode_ = false;

    double target_cut(size_t t, double fallback) const {
        if (target_scaled_cut_) {
            const double v = target_scaled_cut_[t].load(std::memory_order_relaxed);
            if (v > fallback) return v;
        }
        return fallback;
    }
    double leaf_pen(size_t t) const {
        if (target_raw_cut_) return target_raw_cut_[t].load(std::memory_order_relaxed);
        if (max_global_mode_ && shared_cutoff) return shared_cutoff->load(std::memory_order_relaxed);
        return batch_leaf_pen_[t];
    }

    FloatBuf tt_suffix_;
    siglasso::Array responses_, endpoints_cache_;
    std::vector<size_t> channel_map_, ext_of_int_, int_of_ext_;
    std::vector<double> channel_energy_;

    bool joint_search_enabled() const { return options.response_batch_size > 1; }

    siglasso::Array terminal_workspace_, terminal_child_storage_, inc_tiled_;
    siglasso::NodePtr terminal_node_;
    std::weak_ptr<siglasso::Node> terminal_parent_;
    siglasso::Array terminal_basis_;
    std::vector<uint8_t> a_mask_;
    std::vector<size_t> common_a_, pair01_a_, pair23_a_;
    std::array<std::vector<size_t>, 4> extra_a_;
    std::vector<double> tt_panel_acc_, tt_l2_acc_, contract_acc_;
    size_t compact_hot_target_ = 0;

    std::vector<std::unique_ptr<LassoCPU>> search_workers_;
    std::vector<std::unique_ptr<siglasso::Search>> searches_;
    std::vector<size_t> frontier_;
    LassoCPU* channel_source_ = nullptr;

    FloatBuf terminal_sample_norms_, tail_l2_norms_;
    siglasso::Array channel_group_norms_;
    FloatBuf projection_boxes_, leaf_boxes_, projection_workspace_f_;
    std::vector<FloatBuf> batch_signed_f_, batch_abs_f_;
    FloatBuf single_signed_f_, single_abs_f_;
    double proj_r_scale_ = 0.;
    static constexpr size_t projection_panels = 4;
    static constexpr size_t leaf_planes = projection_panels + 1;
    static constexpr size_t box_planes = 2 * projection_panels + 1;
    static constexpr size_t sample_groups = 8;
    std::vector<double> root_work_;
    std::array<double, 2> terminal_caps_{};
    double residual_mass_ = 0.;

    struct PanelEnvelopes {
        std::vector<uint16_t> codes;
        std::shared_ptr<void> storage;
    };
    std::shared_ptr<PanelEnvelopes> compact_panels_;

    static double normalized_position(double delta, double total, double reciprocal) {
        return siglasso::finite(std::isfinite(reciprocal) ? delta * reciprocal : delta / total);
    }

    template<class T>
    static double step_variation(const T* previous, const T* next, size_t dimension) {
        double maximum = 0.;
        size_t a = 0;
        const hn::ScalableTag<T> tag;
        const size_t lanes = hn::Lanes(tag);
        auto largest = hn::Zero(tag);
        auto valid = hn::Eq(largest, largest);
        for (; a + lanes <= dimension; a += lanes) {
            const auto delta = hn::Sub(hn::LoadU(tag, next + a), hn::LoadU(tag, previous + a));
            valid = hn::And(valid, hn::IsFinite(delta));
            largest = hn::Max(largest, hn::Abs(delta));
        }
        if (hn::AllTrue(tag, valid)) maximum = static_cast<double>(hn::ReduceMax(tag, largest));
        else a = 0;
        for (; a < dimension; ++a) {
            if (!std::isfinite(next[a])) throw std::invalid_argument("Paths must be finite");
            maximum = std::max(maximum, std::abs(siglasso::finite(double(next[a]) - previous[a])));
        }
        return maximum;
    }

    siglasso::Channel channel(size_t r) override {
        if (channel_source_) return channel_source_->channel(r);
        const size_t slot = !channel_map_.empty() ? channel_map_[r] : (ext_of_int_.empty() ? r : ext_of_int_[r]);
        return {{increments.size ? increments.data + slot * (options.length - 1) * options.samples : increments.data, 0, increments.owner}, 1};
    }

    const double* channel_endpoints(size_t r) const override {
        if (channel_source_) return channel_source_->channel_endpoints(r);
        return endpoints_cache_.owner ? endpoints_cache_.data + r * options.samples : nullptr;
    }

    bool has_channel_permutation() const override { return !ext_of_int_.empty(); }

    siglasso::Word to_external_word(const siglasso::Word& w) const override {
        if (ext_of_int_.empty()) return w;
        siglasso::Word out(w.size());
        for (size_t i = 0; i < w.size(); ++i) out[i] = ext_of_int_[w[i]];
        return out;
    }

    siglasso::Word to_internal_word(const siglasso::Word& w) const override {
        if (int_of_ext_.empty()) return w;
        siglasso::Word out(w.size());
        for (size_t i = 0; i < w.size(); ++i) out[i] = int_of_ext_[w[i]];
        return out;
    }

    template<bool square = false, class T> double reduction(const T* a, const double* b, size_t n) const {
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        auto s0 = hn::Zero(tag), s1 = s0, s2 = s0, s3 = s0;
        const auto add = [&](auto sum, size_t i) {
            const auto x = [&] {
                if constexpr (std::is_same_v<T, float>) return hn::PromoteTo(tag, hn::LoadU(hn::Rebind<float, decltype(tag)>(), a + i));
                else return hn::LoadU(tag, a + i);
            }();
            const auto y = hn::LoadU(tag, b + i);
            if constexpr (square) {
                const auto product = hn::Mul(x, y);
                return hn::MulAdd(product, product, sum);
            } else return hn::MulAdd(x, y, sum);
        };
        size_t i = 0;
        for (; i + 4 * lanes <= n; i += 4 * lanes) {
            s0 = add(s0, i); s1 = add(s1, i + lanes);
            s2 = add(s2, i + 2 * lanes); s3 = add(s3, i + 3 * lanes);
        }
        auto sum = hn::Add(hn::Add(s0, s1), hn::Add(s2, s3));
        for (; i + lanes <= n; i += lanes) sum = add(sum, i);
        double value = hn::ReduceSum(tag, sum);
        for (; i < n; ++i) {
            const double product = a[i] * b[i];
            value += square ? product * product : product;
        }
        return std::isfinite(value) ? value : std::numeric_limits<double>::infinity();
    }

    // Monotonic nonnegative dot product with early abort once sum >= limit.
    double bound_dot_cutoff(const float* a, const double* b, size_t n, double limit) const {
        if (n <= 512 || !(limit < std::numeric_limits<double>::infinity())) return reduction(a, b, n);
        const hn::ScalableTag<double> tag;
        const hn::Rebind<float, decltype(tag)> ftag;
        const size_t lanes = hn::Lanes(tag);
        double total = 0.;
        constexpr size_t B = 512;
        for (size_t i0 = 0; i0 < n; i0 += B) {
            const size_t end = std::min(n, i0 + B);
            auto s0 = hn::Zero(tag), s1 = s0, s2 = s0, s3 = s0;
            size_t i = i0;
            for (; i + 4 * lanes <= end; i += 4 * lanes) {
                s0 = hn::MulAdd(hn::PromoteTo(tag, hn::LoadU(ftag, a + i)), hn::LoadU(tag, b + i), s0);
                s1 = hn::MulAdd(hn::PromoteTo(tag, hn::LoadU(ftag, a + i + lanes)), hn::LoadU(tag, b + i + lanes), s1);
                s2 = hn::MulAdd(hn::PromoteTo(tag, hn::LoadU(ftag, a + i + 2 * lanes)), hn::LoadU(tag, b + i + 2 * lanes), s2);
                s3 = hn::MulAdd(hn::PromoteTo(tag, hn::LoadU(ftag, a + i + 3 * lanes)), hn::LoadU(tag, b + i + 3 * lanes), s3);
            }
            auto sum = hn::Add(hn::Add(s0, s1), hn::Add(s2, s3));
            for (; i + lanes <= end; i += lanes)
                sum = hn::MulAdd(hn::PromoteTo(tag, hn::LoadU(ftag, a + i)), hn::LoadU(tag, b + i), sum);
            total += hn::ReduceSum(tag, sum);
            for (; i < end; ++i) total += double(a[i]) * b[i];
            if (!(total < limit)) return total;
        }
        return std::isfinite(total) ? total : std::numeric_limits<double>::infinity();
    }

    double bound_dot(const double* a, const double* b, size_t n) override { return reduction(a, b, n); }
    double bound_dot(const float* a, const double* b, size_t n) override { return reduction(a, b, n); }
    double weighted_square(const double* a, const double* b, size_t n) override { return reduction<true>(a, b, n); }

    template<typename Function> void batch(size_t count, Function action) {
        if (options.n_jobs == 1 || count <= 1) action(0, count);
        else spawn_batch_threads(count, options.n_jobs, action);
    }

public:
    LassoCPU(const LassoCPU& source, const siglasso::SearchOptions& options)
        : Backend(options, source.budget, true), responses_(source.responses_) {
        weights = source.weights;
        tt_suffix_ = source.tt_suffix_;
        terminal_only_ = source.terminal_only_;
        channel_group_norms_ = source.channel_group_norms_;
        ext_of_int_ = source.ext_of_int_;
        int_of_ext_ = source.int_of_ext_;
        endpoints_cache_ = source.endpoints_cache_;
        inc_tiled_ = source.inc_tiled_;
        projection_boxes_ = source.projection_boxes_;
        leaf_boxes_ = source.leaf_boxes_;
        terminal_sample_norms_ = source.terminal_sample_norms_;
        tail_l2_norms_ = source.tail_l2_norms_;
        compact_panels_ = source.compact_panels_;
        total_variation = source.total_variation;
        channel_map_ = source.channel_map_;
    }

    template<typename T>
    LassoCPU(const siglasso::SearchOptions& o, const T* paths, const T* y,
             std::shared_ptr<siglasso::Budget> budget = {},
             const std::vector<size_t>* used_channel_map = nullptr, size_t n_used_channels = 0)
        : Backend(o, std::move(budget)) {
        terminal_only_ = y && !o.lyndon_products && o.degree <= 2;
        const size_t segments = o.length - 1;
        const size_t eff_d = used_channel_map ? n_used_channels : size_t(o.dimension);
        if (used_channel_map) channel_map_ = *used_channel_map;
        increments = alloc(siglasso::multiply(siglasso::multiply(o.samples, segments), eff_d));
        if (y) responses_ = alloc(siglasso::multiply(o.samples, o.targets));
        for (size_t j = 0; j < responses_.size; ++j) {
            const double v = y[j];
            if (!std::isfinite(v)) throw std::invalid_argument("Targets must be finite");
            if (o.loss == 1 && v != 0 && v != 1) throw std::invalid_argument("Logistic targets must be binary");
            if (o.loss == 2 && (v < 0 || std::floor(v) != v)) throw std::invalid_argument("Poisson targets must be nonnegative counts");
            responses_.data[j] = v;
        }
        if (!o.selected_only) total_variation = alloc(o.samples);
        std::vector<size_t> active_letters(used_channel_map ? n_used_channels : 0);
        if (used_channel_map)
            for (size_t a = 0; a < o.dimension; ++a)
                if ((*used_channel_map)[a] != SIZE_MAX) active_letters[(*used_channel_map)[a]] = a;
        const bool permute = !o.selected_only && !o.lyndon_products &&
            !used_channel_map && o.dimension > 1 && o.degree > 1 && segments > 0;
        std::vector<double> total_energy(permute ? o.dimension : 0, 0.);
        std::mutex energy_mtx;
        batch(o.samples, [&](uint64_t begin, uint64_t end) {
            std::vector<double> prev_buf(eff_d), energy(permute ? o.dimension : 0, 0.);
            for (size_t i = begin; i < end; ++i) {
                const T* sample = paths + i * o.length * o.dimension;
                for (size_t a = 0; a < o.dimension; ++a)
                    if (!std::isfinite(sample[a])) throw std::invalid_argument("Paths must be finite");
                double total = 0.;
                for (size_t j = 0; j < segments; ++j)
                    total = siglasso::finite(total + step_variation(sample + j * o.dimension, sample + (j + 1) * o.dimension, o.dimension));
                const double inv = total ? 1. / total : 0.;
                std::fill(prev_buf.begin(), prev_buf.end(), 0.);
                double norm_tot = 0.;
                for (size_t j = 0; j < segments; ++j) {
                    const T* next = sample + (j + 1) * o.dimension;
                    double seg_max = 0.;
                    for (size_t slot = 0; slot < eff_d; ++slot) {
                        const size_t a = used_channel_map ? active_letters[slot] : slot;
                        const double pos = total ? normalized_position(double(next[a]) - sample[a], total, inv) : 0.;
                        const double step = pos - prev_buf[slot];
                        prev_buf[slot] = pos;
                        increments.data[(slot * segments + j) * o.samples + i] = step;
                        if (permute) energy[a] += step * step;
                        if (total_variation.owner) seg_max = std::max(seg_max, std::abs(step));
                    }
                    norm_tot += seg_max;
                }
                if (total_variation.owner) total_variation.data[i] = norm_tot;
            }
            if (permute) {
                std::lock_guard lock(energy_mtx);
                for (size_t a = 0; a < o.dimension; ++a) total_energy[a] += energy[a];
            }
        });
        if (permute) {
            std::vector<std::pair<double, size_t>> rank(o.dimension);
            for (size_t a = 0; a < o.dimension; ++a) rank[a] = {-total_energy[a], a};
            std::sort(rank.begin(), rank.end());
            ext_of_int_.resize(o.dimension); int_of_ext_.resize(o.dimension); channel_energy_.resize(o.dimension);
            for (size_t r = 0; r < o.dimension; ++r) {
                ext_of_int_[r] = rank[r].second;
                int_of_ext_[rank[r].second] = r;
                channel_energy_[r] = -rank[r].first;
            }
        }
    }

    siglasso::Array alloc(size_t size) override {
        const size_t bytes = siglasso::multiply(size, sizeof(double));
        budget->acquire(bytes);
        double* data;
        try { data = new double[size]; } catch (...) { budget->release(bytes); throw; }
        return {data, size, std::shared_ptr<void>(data, [account = budget, bytes](void* p) { delete[] static_cast<double*>(p); account->release(bytes); })};
    }
    void fill(const siglasso::Array& a, double value) override { std::fill_n(a.data, a.size, value); }
    void copy(const double* from, double* to, size_t n) override { if (n) std::memcpy(to, from, n * sizeof(double)); }

    double dot(const double* a, const double* b, size_t n) override {
        const hn::ScalableTag<double> d;
        const auto lanes = hn::Lanes(d);
        auto sum0 = hn::Zero(d), sum1 = sum0, sum2 = sum0, sum3 = sum0;
        auto err0 = sum0, err1 = sum0, err2 = sum0, err3 = sum0;
        const auto accumulate = [&](size_t j, auto& sum, auto& correction) {
            const auto product = hn::Mul(hn::LoadU(d, a + j), hn::LoadU(d, b + j));
            const auto next = hn::Add(sum, product);
            correction = hn::Add(correction, hn::IfThenElse(hn::Ge(hn::Abs(sum), hn::Abs(product)),
                hn::Add(hn::Sub(sum, next), product), hn::Add(hn::Sub(product, next), sum)));
            sum = next;
        };
        size_t j = 0;
        for (; j + 4 * lanes <= n; j += 4 * lanes) {
            accumulate(j, sum0, err0); accumulate(j + lanes, sum1, err1);
            accumulate(j + 2 * lanes, sum2, err2); accumulate(j + 3 * lanes, sum3, err3);
        }
        for (; j + lanes <= n; j += lanes) accumulate(j, sum0, err0);
        const auto merge = [&](auto other) {
            const auto next = hn::Add(sum0, other);
            err0 = hn::Add(err0, hn::IfThenElse(hn::Ge(hn::Abs(sum0), hn::Abs(other)),
                hn::Add(hn::Sub(sum0, next), other), hn::Add(hn::Sub(other, next), sum0)));
            sum0 = next;
        };
        merge(sum1); merge(sum2); merge(sum3);
        double result = hn::ReduceSum(d, sum0), error = hn::ReduceSum(d, hn::Add(hn::Add(err0, err1), hn::Add(err2, err3)));
        for (; j < n; ++j) {
            const double value = a[j] * b[j], next = result + value;
            error += std::abs(result) >= std::abs(value) ? (result - next) + value : (value - next) + result;
            result = next;
        }
        return siglasso::finite(result + error);
    }

    void axpy(double alpha, const double* a, double* b, size_t n) override {
        const hn::ScalableTag<double> d;
        const auto lanes = hn::Lanes(d);
        const auto factor = hn::Set(d, alpha);
        size_t j = 0;
        for (; j + lanes <= n; j += lanes) hn::StoreU(hn::MulAdd(factor, hn::LoadU(d, a + j), hn::LoadU(d, b + j)), d, b + j);
        for (; j < n; ++j) b[j] += alpha * a[j];
    }

    void axpy4(double a0, double a1, double a2, double a3, const double* x,
               double* y0, double* y1, double* y2, double* y3, size_t n) const {
        const hn::ScalableTag<double> d;
        const auto lanes = hn::Lanes(d);
        const auto v0 = hn::Set(d, a0), v1 = hn::Set(d, a1), v2 = hn::Set(d, a2), v3 = hn::Set(d, a3);
        size_t j = 0;
        for (; j + lanes <= n; j += lanes) {
            const auto xv = hn::LoadU(d, x + j);
            hn::StoreU(hn::MulAdd(v0, xv, hn::LoadU(d, y0 + j)), d, y0 + j);
            hn::StoreU(hn::MulAdd(v1, xv, hn::LoadU(d, y1 + j)), d, y1 + j);
            hn::StoreU(hn::MulAdd(v2, xv, hn::LoadU(d, y2 + j)), d, y2 + j);
            hn::StoreU(hn::MulAdd(v3, xv, hn::LoadU(d, y3 + j)), d, y3 + j);
        }
        for (; j < n; ++j) {
            const double xv = x[j];
            y0[j] += a0 * xv; y1[j] += a1 * xv; y2[j] += a2 * xv; y3[j] += a3 * xv;
        }
    }

    void mul_arrays(const double* a, const double* b, double* out, size_t n) override {
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        size_t i = 0;
        for (; i + lanes <= n; i += lanes) hn::StoreU(hn::Mul(hn::LoadU(tag, a + i), hn::LoadU(tag, b + i)), tag, out + i);
        for (; i < n; ++i) out[i] = a[i] * b[i];
    }

    void mul_float_array(const float* a, const double* b, double* out, size_t n) override {
        const hn::ScalableTag<double> tag;
        const hn::Rebind<float, decltype(tag)> ftag;
        const size_t lanes = hn::Lanes(tag);
        size_t i = 0;
        for (; i + lanes <= n; i += lanes)
            hn::StoreU(hn::Mul(hn::PromoteTo(tag, hn::LoadU(ftag, a + i)), hn::LoadU(tag, b + i)), tag, out + i);
        for (; i < n; ++i) out[i] = double(a[i]) * b[i];
    }

    void parallel_for(size_t count, const std::function<void(size_t, size_t)>& fn) override { batch(count, fn); }

    void bound_dots_multi(const double* a, const double* const* bs, size_t m, size_t n, double* out) override {
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        size_t t = 0;
        for (; t + 4 <= m; t += 4) {
            auto s0 = hn::Zero(tag), s1 = s0, s2 = s0, s3 = s0;
            const double* b0 = bs[t], *b1 = bs[t + 1], *b2 = bs[t + 2], *b3 = bs[t + 3];
            size_t i = 0;
            for (; i + lanes <= n; i += lanes) {
                const auto av = hn::LoadU(tag, a + i);
                s0 = hn::MulAdd(av, hn::LoadU(tag, b0 + i), s0);
                s1 = hn::MulAdd(av, hn::LoadU(tag, b1 + i), s1);
                s2 = hn::MulAdd(av, hn::LoadU(tag, b2 + i), s2);
                s3 = hn::MulAdd(av, hn::LoadU(tag, b3 + i), s3);
            }
            double r0 = hn::ReduceSum(tag, s0), r1 = hn::ReduceSum(tag, s1);
            double r2 = hn::ReduceSum(tag, s2), r3 = hn::ReduceSum(tag, s3);
            for (; i < n; ++i) {
                const double av = a[i];
                r0 += av * b0[i]; r1 += av * b1[i]; r2 += av * b2[i]; r3 += av * b3[i];
            }
            out[t] = r0; out[t + 1] = r1; out[t + 2] = r2; out[t + 3] = r3;
        }
        for (; t < m; ++t) out[t] = reduction(a, bs[t], n);
    }

    double gram_dot(const double* a, const double* b, size_t n) override {
        return options.tolerance >= 1e-10 && n <= 65536 ? bound_dot(a, b, n) : dot(a, b, n);
    }

    double absolute_sum(const siglasso::Array& values) override {
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        auto s0 = hn::Zero(tag), s1 = s0;
        size_t j = 0;
        for (; j + 2 * lanes <= values.size; j += 2 * lanes) {
            s0 = hn::Add(s0, hn::Abs(hn::LoadU(tag, values.data + j)));
            s1 = hn::Add(s1, hn::Abs(hn::LoadU(tag, values.data + j + lanes)));
        }
        auto sum = hn::Add(s0, s1);
        for (; j + lanes <= values.size; j += lanes) sum = hn::Add(sum, hn::Abs(hn::LoadU(tag, values.data + j)));
        double result = hn::ReduceSum(tag, sum);
        for (; j < values.size; ++j) result += std::abs(values.data[j]);
        return siglasso::finite(result);
    }

    void scale(double value, double* data, size_t n) override {
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        const auto vv = hn::Set(tag, value);
        size_t j = 0;
        for (; j + lanes <= n; j += lanes) hn::StoreU(hn::Mul(hn::LoadU(tag, data + j), vv), tag, data + j);
        for (; j < n; ++j) data[j] *= value;
    }

    double center(double* data, size_t n, bool enabled) override {
        if (!enabled || !n) return 0;
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        auto s0 = hn::Zero(tag), s1 = s0;
        size_t j = 0;
        for (; j + 2 * lanes <= n; j += 2 * lanes) {
            s0 = hn::Add(s0, hn::LoadU(tag, data + j));
            s1 = hn::Add(s1, hn::LoadU(tag, data + j + lanes));
        }
        auto sum = hn::Add(s0, s1);
        for (; j + lanes <= n; j += lanes) sum = hn::Add(sum, hn::LoadU(tag, data + j));
        double total = hn::ReduceSum(tag, sum);
        for (; j < n; ++j) total += data[j];
        const double mean = siglasso::finite(total / n);
        const auto vmean = hn::Set(tag, mean);
        j = 0;
        for (; j + lanes <= n; j += lanes) hn::StoreU(hn::Sub(hn::LoadU(tag, data + j), vmean), tag, data + j);
        for (; j < n; ++j) data[j] -= mean;
        return mean;
    }

    void correlations(const std::vector<siglasso::Column>& columns, const siglasso::Array& v, std::vector<double>& out) override {
        out.resize(columns.size());
        batch(out.size(), [&](uint64_t begin, uint64_t end) {
            for (size_t j = begin; j < end; ++j) out[j] = dot(columns[j].values.data, v.data, v.size) / v.size;
        });
    }

    size_t panel_width() const {
        const size_t l = options.length - 1;
        return !options.memory_limit && options.degree >= 3 && options.dimension <= 128 && l <= 32 ? 4 : 6;
    }
    size_t panels() const {
        const size_t pw = panel_width();
        return (options.length - 1 + pw - 1) / pw;
    }
    size_t norm_index(size_t block) const {
        const auto [low, high] = alphabet[block];
        return high - low == 1 ? low : options.dimension + block - low;
    }
    // Pad projection plane stride off 4KB (512 double / 1024 float) aliasing multiples.
    size_t proj_stride() const {
        const size_t s = (options.samples + 7) & ~size_t(7);
        return (s & 63) == 0 ? s + 8 : s;
    }

    // L1-tiled compact bound with monotonic early exit on non-pruned subtrees.
    double compact_bound(size_t block, const float* moments, const float* moment_l2,
                         const siglasso::Array& residual, double slack, double threshold) {
        const size_t n = options.samples, n_panels = panels();
        if (!n_panels || !compact_panels_) return 0.;
        const float* bnorm = moment_l2 ? terminal_sample_norms_.data + norm_index(block) * n : nullptr;
        const uint16_t* codes_base = compact_panels_->codes.data() + block * n_panels * n;
        const hn::ScalableTag<double> tag;
        const hn::Rebind<float, decltype(tag)> ftag;
        const hn::Rebind<uint32_t, decltype(tag)> u32tag;
        const hn::Rebind<uint16_t, decltype(tag)> u16tag;
        const size_t lanes = hn::Lanes(tag);
        constexpr size_t B = 256;
        alignas(32) double maj[B];
        const size_t nr = batch_absolute.size();
        const bool single = nr == 0;
        double dots[siglasso::max_response_batch]{};
        double single_sum = 0.;
        if (!single && compact_hot_target_ >= nr) compact_hot_target_ = 0;

        for (size_t i0 = 0; i0 < n; i0 += B) {
            const size_t len = std::min(B, n - i0);
            for (size_t j = 0; j < n_panels; ++j) {
                const float* moment = moments + j * n + i0;
                const uint16_t* step = codes_base + j * n + i0;
                size_t k = 0;
                if (!j) {
                    for (; k + lanes <= len; k += lanes) {
                        const auto m = hn::PromoteTo(tag, hn::LoadU(ftag, moment + k));
                        const auto s = hn::PromoteTo(tag, hn::BitCast(ftag, hn::ShiftLeft<16>(hn::PromoteTo(u32tag, hn::LoadU(u16tag, step + k)))));
                        hn::StoreU(hn::Mul(m, s), tag, maj + k);
                    }
                    for (; k < len; ++k) maj[k] = double(moment[k]) * panel_value(step[k]);
                } else {
                    for (; k + lanes <= len; k += lanes) {
                        const auto m = hn::PromoteTo(tag, hn::LoadU(ftag, moment + k));
                        const auto s = hn::PromoteTo(tag, hn::BitCast(ftag, hn::ShiftLeft<16>(hn::PromoteTo(u32tag, hn::LoadU(u16tag, step + k)))));
                        hn::StoreU(hn::MulAdd(m, s, hn::LoadU(tag, maj + k)), tag, maj + k);
                    }
                    for (; k < len; ++k) maj[k] += double(moment[k]) * panel_value(step[k]);
                }
            }
            if (bnorm) {
                const float* ml = moment_l2 + i0;
                const float* bn = bnorm + i0;
                size_t k = 0;
                for (; k + lanes <= len; k += lanes) {
                    const auto cap = hn::Mul(hn::PromoteTo(tag, hn::LoadU(ftag, ml + k)), hn::PromoteTo(tag, hn::LoadU(ftag, bn + k)));
                    hn::StoreU(hn::Min(hn::LoadU(tag, maj + k), cap), tag, maj + k);
                }
                for (; k < len; ++k) maj[k] = std::min(maj[k], double(ml[k]) * double(bn[k]));
            }
            if (single) {
                const double* r = residual.data + i0;
                auto s0 = hn::Zero(tag), s1 = s0;
                size_t k = 0;
                for (; k + 2 * lanes <= len; k += 2 * lanes) {
                    s0 = hn::MulAdd(hn::Abs(hn::LoadU(tag, r + k)), hn::LoadU(tag, maj + k), s0);
                    s1 = hn::MulAdd(hn::Abs(hn::LoadU(tag, r + k + lanes)), hn::LoadU(tag, maj + k + lanes), s1);
                }
                auto sum = hn::Add(s0, s1);
                for (; k + lanes <= len; k += lanes)
                    sum = hn::MulAdd(hn::Abs(hn::LoadU(tag, r + k)), hn::LoadU(tag, maj + k), sum);
                single_sum += hn::ReduceSum(tag, sum);
                for (; k < len; ++k) single_sum += std::abs(r[k]) * maj[k];
                if (!(single_sum + slack < threshold)) return threshold;
            } else {
                const size_t ht = compact_hot_target_;
                dots[ht] += reduction(maj, batch_absolute[ht].data + i0, len);
                if (!(dots[ht] + slack < target_cut(ht, threshold))) return threshold;
                if (nr > 1) {
                    const double* rem_ptrs[siglasso::max_response_batch];
                    size_t rem_idx[siglasso::max_response_batch];
                    size_t n_rem = 0;
                    for (size_t t = 0; t < nr; ++t) if (t != ht) {
                        rem_idx[n_rem] = t;
                        rem_ptrs[n_rem++] = batch_absolute[t].data + i0;
                    }
                    double tile_dots[siglasso::max_response_batch];
                    bound_dots_multi(maj, rem_ptrs, n_rem, len, tile_dots);
                    for (size_t u = 0; u < n_rem; ++u) {
                        const size_t t = rem_idx[u];
                        dots[t] += tile_dots[u];
                        if (!(dots[t] + slack < target_cut(t, threshold))) {
                            compact_hot_target_ = t;
                            return threshold;
                        }
                    }
                }
            }
        }
        if (single) return single_sum;
        if (target_scaled_cut_) {
            bool all_below = true;
            double maximum = 0.;
            for (size_t t = 0; t < nr; ++t) {
                maximum = std::max(maximum, dots[t]);
                const double cand = (dots[t] + slack) * (1. + 1e-9) + 1e-14;
                if (!std::isfinite(cand) || !(cand < target_scaled_cut_[t].load(std::memory_order_relaxed)))
                    all_below = false;
            }
            return all_below ? -1. : std::max(threshold, maximum);
        }
        double maximum = 0.;
        for (size_t t = 0; t < nr; ++t) maximum = std::max(maximum, dots[t]);
        return maximum;
    }

    void prepare_compact_panels() {
        const size_t n = options.samples, l = options.length - 1, d = options.dimension, count = panels(), pw = panel_width();
        const size_t stride = siglasso::multiply(count, n);
        compact_panels_ = std::make_shared<PanelEnvelopes>();
        auto& table = *compact_panels_;
        const size_t size = siglasso::multiply(alphabet.size(), stride);
        table.storage = account(siglasso::multiply(size, sizeof(uint16_t)));
        table.codes.resize(size, 0);
        std::vector<size_t> leaf_block(d);
        for (size_t block = 0; block < alphabet.size(); ++block) {
            const auto [low, high] = alphabet[block];
            if (high - low == 1) leaf_block[low] = block;
        }
        batch(d, [&](size_t begin, size_t end) {
            const hn::ScalableTag<double> tag;
            const hn::Rebind<float, decltype(tag)> ftag;
            const hn::Rebind<uint32_t, decltype(tag)> u32tag;
            const hn::Rebind<uint16_t, decltype(tag)> u16tag;
            const size_t lanes = hn::Lanes(tag);
            const auto vup_mul = hn::Set(tag, 1.0 + 1.5e-7);
            const auto vup_add = hn::Set(tag, 1e-37);
            const auto vzero = hn::Zero(tag);
            const auto vround = hn::Set(u32tag, 0xFFFFu);
            for (size_t r = begin; r < end; ++r) {
                const auto steps = channel(r);
                const size_t blk = leaf_block[r];
                for (size_t g = 0; g < count; ++g) {
                    uint16_t* out = table.codes.data() + (blk * count + g) * n;
                    for (size_t j = g * pw; j < std::min(l, (g + 1) * pw); ++j) {
                        const double* x = steps.values.data + j * n;
                        size_t i = 0;
                        for (; i + lanes <= n; i += lanes) {
                            const auto ax = hn::Abs(hn::LoadU(tag, x + i));
                            const auto up = hn::IfThenElseZero(hn::Gt(ax, vzero), hn::MulAdd(ax, vup_mul, vup_add));
                            const auto u32 = hn::BitCast(u32tag, hn::DemoteTo(ftag, up));
                            const auto code = hn::DemoteTo(u16tag, hn::ShiftRight<16>(hn::Add(u32, vround)));
                            hn::StoreU(hn::Max(hn::LoadU(u16tag, out + i), code), u16tag, out + i);
                        }
                        for (; i < n; ++i) out[i] = std::max(out[i], upper_panel(std::abs(x[i])));
                    }
                }
            }
        });
        const hn::ScalableTag<uint16_t> u16tag;
        const size_t u16_lanes = hn::Lanes(u16tag);
        for (size_t block = alphabet.size(); block-- > 0;) {
            const auto [low, high] = alphabet[block];
            if (high - low == 1) continue;
            const size_t right = block + 2 * ((low + high) / 2 - low);
            const uint16_t* left_child = table.codes.data() + (block + 1) * stride;
            const uint16_t* right_child = table.codes.data() + right * stride;
            uint16_t* out = table.codes.data() + block * stride;
            size_t i = 0;
            for (; i + u16_lanes <= stride; i += u16_lanes)
                hn::StoreU(hn::Max(hn::LoadU(u16tag, left_child + i), hn::LoadU(u16tag, right_child + i)), u16tag, out + i);
            for (; i < stride; ++i) out[i] = std::max(left_child[i], right_child[i]);
        }
    }

    void prepare() override {
        const size_t n = options.samples, l = options.length - 1, d = options.dimension;
        if (options.lyndon_products || options.selected_only) return;
        prepare_alphabet();
        terminal_sample_norms_ = alloc_float(siglasso::multiply(n, alphabet.size()));
        if (l && (!options.memory_limit || siglasso::multiply(n, alphabet.size()) * sizeof(float) <= budget->available() / 8))
            tail_l2_norms_ = alloc_float(siglasso::multiply(n, alphabet.size()));
        if (l && !options.memory_limit) endpoints_cache_ = alloc(siglasso::multiply(d, n));
        const size_t ps = proj_stride();
        if (l) {
            leaf_boxes_ = alloc_float(siglasso::multiply(leaf_planes * d, ps));
            if (alphabet.size() > d)
                projection_boxes_ = alloc_float(siglasso::multiply(box_planes * (alphabet.size() - d), ps));
        }
        // Build L1-friendly [t4][d][l][tw] tiled increments (eliminates 4KB aliasing & shared_ptr contention).
        {
            const size_t tw = hn::Lanes(hn::ScalableTag<double>());
            const size_t n_tiles = n / tw;
            const size_t tiled_elems = siglasso::multiply(siglasso::multiply(n_tiles * tw, d), l);
            if (l && d > 1 && n_tiles > 0 && tiled_elems * sizeof(double) <= (32u << 20) &&
                (!options.memory_limit || tiled_elems * sizeof(double) <= budget->available() / 8)) {
                inc_tiled_ = alloc(tiled_elems);
                batch(n_tiles, [&](uint64_t t_begin, uint64_t t_end) {
                    for (size_t t4 = t_begin; t4 < t_end; ++t4) {
                        const size_t i0 = t4 * tw;
                        double* tile_base = inc_tiled_.data + t4 * d * l * tw;
                        for (size_t r = 0; r < d; ++r) {
                            const auto steps = channel(r);
                            double* dst = tile_base + r * l * tw;
                            for (size_t j = 0; j < l; ++j)
                                std::memcpy(dst + j * tw, steps.values.data + j * n + i0, tw * sizeof(double));
                        }
                    }
                });
            }
        }
        channel_group_norms_ = alloc(alphabet.size() * sample_groups);
        const double error = siglasso::terminal_roundoff(0, n * l, l);
        const double sqrt_l = std::sqrt(static_cast<double>(l));
        const double tiny_l = 32. * (l + 1) * std::numeric_limits<double>::min();
        const double tiny_n = 32. * (n + 1) * std::numeric_limits<double>::min();
        const bool need_tail = l && tail_l2_norms_.owner;
        const bool need_ep = l && endpoints_cache_.owner;

        batch(d, [&](size_t begin, size_t end) {
            const hn::ScalableTag<double> tag;
            const hn::Rebind<float, decltype(tag)> ftag;
            const size_t lanes = hn::Lanes(tag);
            const auto vup_mul = hn::Set(tag, 1.0 + 1.5e-7), vup_add = hn::Set(tag, 1e-37);
            const auto to_up_f = [&](auto v) { return hn::DemoteTo(ftag, hn::MulAdd(v, vup_mul, vup_add)); };
            const auto verr1 = hn::Set(tag, 1. + error), vtiny_l = hn::Set(tag, tiny_l);
            const auto vpad_mul = hn::Set(tag, error * sqrt_l), vsqrt_l = hn::Set(tag, sqrt_l);
            constexpr size_t B = 64;
            alignas(32) double tmp_norm[B], tmp_end[B], tmp_tail[B], tmp_rem[B], tmp_mean[B];
            for (size_t r = begin; r < end; ++r) {
                const auto steps = channel(r);
                float* norms_out = terminal_sample_norms_.data + r * n;
                float* tail_out = need_tail ? tail_l2_norms_.data + r * n : nullptr;
                double* ep_out = need_ep ? endpoints_cache_.data + r * n : nullptr;
                for (size_t i0 = 0; i0 < n; i0 += B) {
                    const size_t len = std::min(B, n - i0);
                    std::fill_n(tmp_norm, len, 0.);
                    std::fill_n(tmp_end, len, 0.);
                    if (need_tail) std::fill_n(tmp_tail, len, 0.);
                    for (size_t j = l; j-- > 0;) {
                        const double* dx = steps.values.data + j * n + i0;
                        size_t k = 0;
                        for (; k + lanes <= len; k += lanes) {
                            const auto v = hn::LoadU(tag, dx + k);
                            hn::StoreU(hn::MulAdd(v, v, hn::LoadU(tag, tmp_norm + k)), tag, tmp_norm + k);
                            const auto e = hn::Add(hn::LoadU(tag, tmp_end + k), v);
                            hn::StoreU(e, tag, tmp_end + k);
                            if (need_tail && j) hn::StoreU(hn::MulAdd(e, e, hn::LoadU(tag, tmp_tail + k)), tag, tmp_tail + k);
                        }
                        for (; k < len; ++k) {
                            tmp_norm[k] += dx[k] * dx[k];
                            tmp_end[k] += dx[k];
                            if (need_tail && j) tmp_tail[k] += tmp_end[k] * tmp_end[k];
                        }
                    }
                    if (ep_out) std::memcpy(ep_out + i0, tmp_end, len * sizeof(double));
                    size_t k = 0;
                    for (; k + lanes <= len; k += lanes) {
                        const auto nrm = hn::Mul(hn::Sqrt(hn::Add(hn::LoadU(tag, tmp_norm + k), vtiny_l)), verr1);
                        hn::StoreU(to_up_f(nrm), ftag, norms_out + i0 + k);
                        if (tail_out) {
                            const auto e = hn::LoadU(tag, tmp_end + k);
                            const auto ft = hn::MulAdd(vsqrt_l, hn::Mul(vpad_mul, nrm),
                                hn::Mul(hn::Sqrt(hn::MulAdd(e, e, hn::LoadU(tag, tmp_tail + k))), verr1));
                            hn::StoreU(to_up_f(ft), ftag, tail_out + i0 + k);
                        }
                    }
                    for (; k < len; ++k) {
                        const double nrm = std::sqrt(tmp_norm[k] + tiny_l) * (1. + error);
                        norms_out[i0 + k] = upper_float(nrm);
                        if (tail_out)
                            tail_out[i0 + k] = upper_float(std::sqrt(tmp_tail[k] + tmp_end[k] * tmp_end[k]) * (1. + error) + error * double(l) * nrm);
                    }
                    if (leaf_boxes_.owner) {
                        float* box = leaf_boxes_.data + leaf_planes * r * ps;
                        std::fill_n(tmp_rem, len, 0.);
                        for (size_t p = 0; p < projection_panels; ++p) {
                            const size_t first = p * l / projection_panels, stop = (p + 1) * l / projection_panels;
                            const double plen = static_cast<double>(std::max<size_t>(1, stop - first)), inv_plen = 1. / plen;
                            std::fill_n(tmp_mean, len, 0.);
                            for (size_t j = first; j < stop; ++j) {
                                const double* dx = steps.values.data + j * n + i0;
                                size_t m = 0;
                                for (; m + lanes <= len; m += lanes) hn::StoreU(hn::Add(hn::LoadU(tag, tmp_mean + m), hn::LoadU(tag, dx + m)), tag, tmp_mean + m);
                                for (; m < len; ++m) tmp_mean[m] += dx[m];
                            }
                            float* mean_out = box + p * ps + i0;
                            for (size_t m = 0; m < len; ++m) {
                                tmp_mean[m] *= inv_plen;
                                const float mf = static_cast<float>(tmp_mean[m]);
                                mean_out[m] = mf;
                                const double diff = tmp_mean[m] - double(mf);
                                tmp_rem[m] += plen * diff * diff;
                            }
                            for (size_t j = first; j < stop; ++j) {
                                const double* dx = steps.values.data + j * n + i0;
                                size_t m2 = 0;
                                for (; m2 + lanes <= len; m2 += lanes) {
                                    const auto delta = hn::Sub(hn::LoadU(tag, dx + m2), hn::LoadU(tag, tmp_mean + m2));
                                    hn::StoreU(hn::MulAdd(delta, delta, hn::LoadU(tag, tmp_rem + m2)), tag, tmp_rem + m2);
                                }
                                for (; m2 < len; ++m2) { const double delta = dx[m2] - tmp_mean[m2]; tmp_rem[m2] += delta * delta; }
                            }
                        }
                        float* remainder = box + projection_panels * ps + i0;
                        for (size_t m = 0; m < len; ++m)
                            remainder[m] = upper_float(std::sqrt(tmp_rem[m] + std::numeric_limits<double>::min()) * (1. + error));
                    }
                }
                for (size_t g = 0; g < sample_groups; ++g) {
                    const size_t first = n * g / sample_groups, stop = n * (g + 1) / sample_groups;
                    double sum = 0.;
                    for (size_t i = first; i < stop; ++i) { const double v = norms_out[i]; sum += v * v; }
                    channel_group_norms_.data[r * sample_groups + g] = std::sqrt(sum + tiny_n);
                }
            }
        });

        root_work_.resize(alphabet.size());
        for (size_t block = alphabet.size(); block-- > 0;) {
            const auto [lo, hi] = alphabet[block];
            root_work_[block] = (hi - lo == 1)
                ? (!channel_energy_.empty() ? channel_energy_[lo]
                    : bound_dot(channel_group_norms_.data + lo * sample_groups, channel_group_norms_.data + lo * sample_groups, sample_groups))
                : (root_work_[block + 1] + root_work_[block + 2 * ((hi - lo) / 2)]);
        }

        batch(n, [&](uint64_t begin, uint64_t end) {
            const hn::ScalableTag<float> ftag;
            const size_t flanes = hn::Lanes(ftag);
            const hn::ScalableTag<double> dtag;
            const hn::Rebind<float, decltype(dtag)> dftag;
            const size_t dlanes = hn::Lanes(dtag);
            const auto vhalf = hn::Set(dtag, 0.5), vup_mul = hn::Set(dtag, 1.0 + 1.5e-7), vup_add = hn::Set(dtag, 1e-37);
            const auto to_up_f = [&](auto v) { return hn::DemoteTo(dftag, hn::MulAdd(v, vup_mul, vup_add)); };
            const auto vmax_merge = [&](float* dst_p, const float* a_p, const float* b_p) {
                size_t i = begin;
                for (; i + flanes <= end; i += flanes) hn::StoreU(hn::Max(hn::LoadU(ftag, a_p + i), hn::LoadU(ftag, b_p + i)), ftag, dst_p + i);
                for (; i < end; ++i) dst_p[i] = std::max(a_p[i], b_p[i]);
            };
            for (size_t block = alphabet.size(); block-- > 0;) {
                const auto [low, high] = alphabet[block];
                if (high - low == 1) continue;
                const size_t right = block + 2 * ((low + high) / 2 - low);
                const size_t dst = norm_index(block), left = norm_index(block + 1), other = norm_index(right);
                vmax_merge(terminal_sample_norms_.data + dst * n, terminal_sample_norms_.data + left * n, terminal_sample_norms_.data + other * n);
                if (tail_l2_norms_.owner) vmax_merge(tail_l2_norms_.data + dst * n, tail_l2_norms_.data + left * n, tail_l2_norms_.data + other * n);
                if (projection_boxes_.owner) {
                    const bool left_leaf = left < d, other_leaf = other < d;
                    const float* x = left_leaf ? leaf_boxes_.data + leaf_planes * left * ps : projection_boxes_.data + box_planes * (left - d) * ps;
                    const float* y = other_leaf ? leaf_boxes_.data + leaf_planes * other * ps : projection_boxes_.data + box_planes * (other - d) * ps;
                    float* box = projection_boxes_.data + box_planes * (dst - d) * ps;
                    for (size_t p = 0; p < projection_panels; ++p) {
                        const float* xm_p = x + (left_leaf ? p : 2 * p) * ps, *xw_p = left_leaf ? nullptr : x + (2 * p + 1) * ps;
                        const float* ym_p = y + (other_leaf ? p : 2 * p) * ps, *yw_p = other_leaf ? nullptr : y + (2 * p + 1) * ps;
                        float* out_m = box + 2 * p * ps, *out_w = out_m + ps;
                        size_t i = begin;
                        for (; i + dlanes <= end; i += dlanes) {
                            const auto xm = hn::PromoteTo(dtag, hn::LoadU(dftag, xm_p + i));
                            const auto xw = xw_p ? hn::PromoteTo(dtag, hn::LoadU(dftag, xw_p + i)) : hn::Zero(dtag);
                            const auto ym = hn::PromoteTo(dtag, hn::LoadU(dftag, ym_p + i));
                            const auto yw = yw_p ? hn::PromoteTo(dtag, hn::LoadU(dftag, yw_p + i)) : hn::Zero(dtag);
                            const auto lo = hn::Min(hn::Sub(xm, xw), hn::Sub(ym, yw));
                            const auto hi = hn::Max(hn::Add(xm, xw), hn::Add(ym, yw));
                            const auto mid_f = hn::DemoteTo(dftag, hn::Mul(hn::Add(lo, hi), vhalf));
                            const auto mid_d = hn::PromoteTo(dtag, mid_f);
                            hn::StoreU(mid_f, dftag, out_m + i);
                            hn::StoreU(to_up_f(hn::Max(hn::Sub(hi, mid_d), hn::Sub(mid_d, lo))), dftag, out_w + i);
                        }
                        for (; i < end; ++i) {
                            const double xm = double(xm_p[i]), xw = xw_p ? double(xw_p[i]) : 0.;
                            const double ym = double(ym_p[i]), yw = yw_p ? double(yw_p[i]) : 0.;
                            const double lo = std::min(xm - xw, ym - yw), hi = std::max(xm + xw, ym + yw);
                            const float mid = static_cast<float>(std::midpoint(lo, hi));
                            out_m[i] = mid;
                            out_w[i] = upper_float(std::max(hi - double(mid), double(mid) - lo));
                        }
                    }
                    vmax_merge(box + (box_planes - 1) * ps,
                               x + (left_leaf ? projection_panels : box_planes - 1) * ps,
                               y + (other_leaf ? projection_panels : box_planes - 1) * ps);
                }
            }
        });
        for (size_t block = alphabet.size(); block-- > 0;) {
            const auto [lo, hi] = alphabet[block];
            if (hi - lo == 1) continue;
            auto* out = channel_group_norms_.data + norm_index(block) * sample_groups;
            const auto* left = channel_group_norms_.data + norm_index(block + 1) * sample_groups;
            const auto* right = channel_group_norms_.data + norm_index(block + 2 * ((lo + hi) / 2 - lo)) * sample_groups;
            for (size_t g = 0; g < sample_groups; ++g) out[g] = std::max(left[g], right[g]);
        }
        if (terminal_only_) return;
        if (l) prepare_compact_panels();
        prepare_tt();
    }

    size_t suffix_plane(size_t q, size_t a) const {
        const size_t m = options.degree;
        return (q - 1) * (2 * m - q) / 2 + a - 1;
    }

    void prepare_tt() {
        const size_t n = options.samples, l = options.length - 1, d = options.dimension, m = options.degree;
        if (!l || m <= 1) return;
        const size_t planes = m * (m - 1) / 2;
        tt_suffix_ = alloc_float(siglasso::multiply(planes, siglasso::multiply(n, l)));
        std::fill_n(tt_suffix_.data, tt_suffix_.size, 0.f);
        const double eps1 = 16. * static_cast<double>(l + 2) * std::numeric_limits<double>::epsilon();
        const hn::ScalableTag<double> tag;
        const hn::Rebind<float, decltype(tag)> ftag;
        const size_t lanes = hn::Lanes(tag);
        const auto vup_mul = hn::Set(tag, 1.0 + 1.5e-7), vup_add = hn::Set(tag, 1e-37), veps1 = hn::Set(tag, eps1);
        const auto to_up_f = [&](auto v) { return hn::DemoteTo(ftag, hn::MulAdd(v, vup_mul, vup_add)); };

        constexpr size_t tile_b = 32;
        const bool use_local_suf = planes * l * tile_b * sizeof(float) <= 65536;
        const size_t n_tiles = (n + tile_b - 1) / tile_b;
        batch(n_tiles, [&](uint64_t t_begin, uint64_t t_end) {
            std::vector<double> st_v(tile_b), at_v(tile_b);
            std::vector<float> local_suf(use_local_suf ? planes * l * tile_b : 0);
            for (size_t tid = t_begin; tid < t_end; ++tid) {
                const size_t i0 = tid * tile_b, B = std::min(tile_b, n - i0);
                if (use_local_suf) std::fill_n(local_suf.data(), planes * l * B, 0.f);
                const auto suf_ptr = [&](size_t q, size_t a, size_t j) -> float* {
                    return use_local_suf ? local_suf.data() + (suffix_plane(q, a) * l + j) * B
                                         : tt_suffix_.data + (suffix_plane(q, a) * l + j) * n + i0;
                };
                for (size_t c = 0; c < d; ++c) {
                    const auto steps = channel(c);
                    std::fill_n(st_v.data(), B, 0.); std::fill_n(at_v.data(), B, 0.);
                    for (size_t j = l; j-- > 0;) {
                        const double* dxp = steps.values.data + j * n + i0;
                        for (size_t a = 1; a + 1 <= m; ++a) {
                            float* out = suf_ptr(1, a, j);
                            const double inv_a1 = 1. / weights[a + 1], inv_a = 1. / weights[a];
                            const auto via1 = hn::Set(tag, inv_a1), via = hn::Set(tag, inv_a);
                            size_t kk = 0;
                            for (; kk + lanes <= B; kk += lanes) {
                                const auto dx = hn::LoadU(tag, dxp + kk), adx = hn::Abs(dx);
                                const auto val = hn::MulAdd(dx, via1, hn::Mul(hn::LoadU(tag, st_v.data() + kk), via));
                                const auto err = hn::Mul(veps1, hn::MulAdd(adx, via1, hn::Mul(hn::LoadU(tag, at_v.data() + kk), via)));
                                hn::StoreU(hn::Max(hn::LoadU(ftag, out + kk), to_up_f(hn::Add(hn::Abs(val), err))), ftag, out + kk);
                            }
                            for (; kk < B; ++kk) {
                                const double dx = dxp[kk];
                                const double val = dx * inv_a1 + st_v[kk] * inv_a;
                                const double err = eps1 * (std::abs(dx) * inv_a1 + at_v[kk] * inv_a);
                                out[kk] = std::max(out[kk], upper_float(siglasso::finite(std::abs(val) + err)));
                            }
                        }
                        size_t kk = 0;
                        for (; kk + lanes <= B; kk += lanes) {
                            const auto dx = hn::LoadU(tag, dxp + kk);
                            hn::StoreU(hn::Add(hn::LoadU(tag, st_v.data() + kk), dx), tag, st_v.data() + kk);
                            hn::StoreU(hn::Add(hn::LoadU(tag, at_v.data() + kk), hn::Abs(dx)), tag, at_v.data() + kk);
                        }
                        for (; kk < B; ++kk) { st_v[kk] += dxp[kk]; at_v[kk] += std::abs(dxp[kk]); }
                    }
                }
                for (size_t q = 2; q < m; ++q) {
                    for (size_t c = 0; c < d; ++c) {
                        const auto steps = channel(c);
                        std::fill_n(st_v.data(), B, 0.);
                        for (size_t j = l; j-- > 0;) {
                            const double* dxp = steps.values.data + j * n + i0;
                            for (size_t a = 1; a + q <= m; ++a) {
                                float* out = suf_ptr(q, a, j);
                                const float* nextp = suf_ptr(q - 1, a + 1, j);
                                const double inv_a = 1. / weights[a];
                                const auto via = hn::Set(tag, inv_a);
                                size_t kk = 0;
                                for (; kk + lanes <= B; kk += lanes) {
                                    const auto inc = hn::Abs(hn::LoadU(tag, dxp + kk));
                                    const auto cand = to_up_f(hn::MulAdd(inc, hn::PromoteTo(tag, hn::LoadU(ftag, nextp + kk)),
                                        hn::Mul(hn::LoadU(tag, st_v.data() + kk), via)));
                                    hn::StoreU(hn::Max(hn::LoadU(ftag, out + kk), cand), ftag, out + kk);
                                }
                                for (; kk < B; ++kk)
                                    out[kk] = std::max(out[kk], upper_float(siglasso::finite(std::abs(dxp[kk]) * double(nextp[kk]) + st_v[kk] * inv_a)));
                            }
                            const float* p1 = suf_ptr(q - 1, 1, j);
                            size_t kk = 0;
                            for (; kk + lanes <= B; kk += lanes) {
                                const auto inc = hn::Abs(hn::LoadU(tag, dxp + kk));
                                hn::StoreU(hn::MulAdd(inc, hn::PromoteTo(tag, hn::LoadU(ftag, p1 + kk)), hn::LoadU(tag, st_v.data() + kk)), tag, st_v.data() + kk);
                            }
                            for (; kk < B; ++kk) st_v[kk] += std::abs(dxp[kk]) * double(p1[kk]);
                        }
                    }
                }
                if (use_local_suf)
                    for (size_t pl = 0; pl < planes; ++pl)
                        for (size_t j = 0; j < l; ++j)
                            std::memcpy(tt_suffix_.data + (pl * l + j) * n + i0, local_suf.data() + (pl * l + j) * B, B * sizeof(float));
            }
        });
    }

    const double* prefix_start(const siglasso::Node& node, size_t j) const {
        return node.coefficients.data ? node.coefficients.data + j * options.samples : nullptr;
    }

    // tt_state layout is [j][a-1][n]: computes integrals (and optional linear_integrals & q=1 moments).
    void compute_integrals_only(siglasso::Node& node, bool need_linear, float* q1_moments = nullptr, float* q1_l2 = nullptr) {
        const size_t n = options.samples, l = options.length - 1, k = node.word.size();
        if (!k) return;
        node.integrals = alloc(n * l);
        if (need_linear) node.linear_integrals = alloc(n * l);
        const hn::ScalableTag<double> tag;
        const hn::Rebind<float, decltype(tag)> ftag;
        const size_t lanes = hn::Lanes(tag);
        const auto vhalf = hn::Set(tag, 0.5), vup_mul = hn::Set(tag, 1.0 + 1.5e-7), vup_add = hn::Set(tag, 1e-37);
        const auto to_up_f = [&](auto v) { return hn::DemoteTo(ftag, hn::MulAdd(v, vup_mul, vup_add)); };
        const double scale = weights[k + 1] / n;
        const double eps_k = 16. * static_cast<double>(k + 2) * std::numeric_limits<double>::epsilon();
        const auto vscale = hn::Set(tag, scale), vepsk = hn::Set(tag, eps_k);

        auto process_step = [&](size_t j, double* pacc, double* lacc) {
            double* integral = node.integrals.data + j * n;
            double* linear = need_linear ? node.linear_integrals.data + j * n : nullptr;
            const double* start = prefix_start(node, j), *ttj = node.tt_state.data + j * k * n;
            size_t i = 0;
            for (; i + lanes <= n; i += lanes) {
                const auto s0 = hn::LoadU(tag, start + i);
                auto iv = s0, lv = hn::Mul(vhalf, s0), av = hn::Abs(s0);
                for (size_t a = 1; a <= k; ++a) {
                    const auto pv = hn::LoadU(tag, ttj + (a - 1) * n + i), ci = hn::Set(tag, 1. / weights[a + 1]);
                    iv = hn::MulAdd(ci, pv, iv);
                    if (pacc) av = hn::MulAdd(ci, hn::Abs(pv), av);
                    if (linear) lv = hn::MulAdd(hn::Set(tag, 1. / weights[a] / (a + 2)), pv, lv);
                }
                hn::StoreU(iv, tag, integral + i);
                if (linear) hn::StoreU(lv, tag, linear + i);
                if (pacc) {
                    const auto sc = hn::Mul(hn::MulAdd(vepsk, av, hn::Abs(iv)), vscale);
                    hn::StoreU(hn::Add(hn::LoadU(tag, pacc + i), sc), tag, pacc + i);
                    hn::StoreU(hn::MulAdd(sc, sc, hn::LoadU(tag, lacc + i)), tag, lacc + i);
                }
            }
            for (; i < n; ++i) {
                double iv = start[i], lv = linear ? .5 * start[i] : 0., av = std::abs(start[i]);
                for (size_t a = 1; a <= k; ++a) {
                    const double pv = ttj[(a - 1) * n + i], ci = 1. / weights[a + 1];
                    iv += ci * pv;
                    if (pacc) av += ci * std::abs(pv);
                    if (linear) lv += pv / weights[a] / (a + 2);
                }
                integral[i] = iv;
                if (linear) linear[i] = lv;
                if (pacc) {
                    const double sc = siglasso::finite((std::abs(iv) + eps_k * av) * scale);
                    pacc[i] += sc; lacc[i] += sc * sc;
                }
            }
        };

        if (!q1_moments) {
            batch(l, [&](uint64_t begin, uint64_t end) { for (size_t j = begin; j < end; ++j) process_step(j, nullptr, nullptr); });
            return;
        }
        const size_t count = panels(), pw = panel_width();
        const double l2_pad = 1. + 16. * static_cast<double>(l + 1) * std::numeric_limits<double>::epsilon();
        const double tiny = 32. * (n + 1) * (l + 1) * std::numeric_limits<double>::min();
        if (tt_panel_acc_.size() < n) { tt_panel_acc_.resize(n); tt_l2_acc_.resize(n); }
        std::fill_n(tt_l2_acc_.data(), n, 0.);
        for (size_t g = 0; g < count; ++g) {
            std::fill_n(tt_panel_acc_.data(), n, 0.);
            for (size_t j = g * pw; j < std::min(l, (g + 1) * pw); ++j) process_step(j, tt_panel_acc_.data(), tt_l2_acc_.data());
            float* out = q1_moments + g * n;
            size_t i = 0;
            for (; i + lanes <= n; i += lanes) hn::StoreU(to_up_f(hn::LoadU(tag, tt_panel_acc_.data() + i)), ftag, out + i);
            for (; i < n; ++i) out[i] = upper_float(siglasso::finite(tt_panel_acc_[i]));
        }
        const auto vpad = hn::Set(tag, l2_pad), vtiny = hn::Set(tag, tiny);
        size_t i = 0;
        for (; i + lanes <= n; i += lanes)
            hn::StoreU(to_up_f(hn::Mul(hn::Sqrt(hn::Add(hn::LoadU(tag, tt_l2_acc_.data() + i), vtiny)), vpad)), ftag, q1_l2 + i);
        for (; i < n; ++i) q1_l2[i] = upper_float(std::sqrt(tt_l2_acc_[i] + tiny) * l2_pad);
    }

    void tt_moments(siglasso::Node& node, bool skip_q1) {
        const size_t n = options.samples, l = options.length - 1, k = node.word.size(), m = options.degree;
        const size_t count = panels(), pw = panel_width();
        const size_t q_begin = highest_degree_only ? m - k : 1;
        const size_t n_planes = highest_degree_only ? 1 : (m - k);
        const size_t p_start = (skip_q1 && q_begin == 1) ? 1 : 0;
        if (p_start >= n_planes) return;
        const hn::ScalableTag<double> tag;
        const hn::Rebind<float, decltype(tag)> ftag;
        const size_t lanes = hn::Lanes(tag);
        const double l2_pad = 1. + 16. * static_cast<double>(l + 1) * std::numeric_limits<double>::epsilon();
        const double tiny = 32. * (n + 1) * (l + 1) * std::numeric_limits<double>::min();
        const auto vup_mul = hn::Set(tag, 1.0 + 1.5e-7), vup_add = hn::Set(tag, 1e-37);
        const auto to_up_f = [&](auto v) { return hn::DemoteTo(ftag, hn::MulAdd(v, vup_mul, vup_add)); };

        auto compute_plane = [&](size_t plane, double* panel_acc, double* l2_acc) {
            const size_t q = q_begin + plane;
            const double scale = weights[k + q] / n;
            const auto vscale = hn::Set(tag, scale);
            std::fill_n(l2_acc, n, 0.);
            for (size_t g = 0; g < count; ++g) {
                std::fill_n(panel_acc, n, 0.);
                for (size_t j = g * pw; j < std::min(l, (g + 1) * pw); ++j) {
                    const double* pstart = prefix_start(node, j), *ttj = k ? node.tt_state.data + j * k * n : nullptr;
                    const float* suf1 = q > 1 ? tt_suffix_.data + (suffix_plane(q - 1, 1) * l + j) * n : nullptr;
                    size_t i = 0;
                    for (; i + lanes <= n; i += lanes) {
                        auto value = suf1 ? hn::PromoteTo(tag, hn::LoadU(ftag, suf1 + i)) : hn::Set(tag, 1.);
                        if (pstart) value = hn::Mul(hn::Abs(hn::LoadU(tag, pstart + i)), value);
                        for (size_t a = 1; a <= k; ++a) {
                            const auto mult = suf1 ? hn::PromoteTo(tag, hn::LoadU(ftag, tt_suffix_.data + (suffix_plane(q - 1, a + 1) * l + j) * n + i))
                                                   : hn::Set(tag, 1. / weights[a + 1]);
                            value = hn::MulAdd(hn::Abs(hn::LoadU(tag, ttj + (a - 1) * n + i)), mult, value);
                        }
                        const auto sc = hn::Mul(value, vscale);
                        hn::StoreU(hn::Add(hn::LoadU(tag, panel_acc + i), sc), tag, panel_acc + i);
                        hn::StoreU(hn::MulAdd(sc, sc, hn::LoadU(tag, l2_acc + i)), tag, l2_acc + i);
                    }
                    for (; i < n; ++i) {
                        double value = (pstart ? std::abs(pstart[i]) : 1.) * (suf1 ? double(suf1[i]) : 1.);
                        for (size_t a = 1; a <= k; ++a)
                            value += std::abs(ttj[(a - 1) * n + i]) * (suf1 ? double(tt_suffix_.data[(suffix_plane(q - 1, a + 1) * l + j) * n + i]) : (1. / weights[a + 1]));
                        const double sc = siglasso::finite(value * scale);
                        panel_acc[i] += sc; l2_acc[i] += sc * sc;
                    }
                }
                float* out = node.moments.data + (plane * count + g) * n;
                size_t i = 0;
                for (; i + lanes <= n; i += lanes) hn::StoreU(to_up_f(hn::LoadU(tag, panel_acc + i)), ftag, out + i);
                for (; i < n; ++i) out[i] = upper_float(siglasso::finite(panel_acc[i]));
            }
            float* l2_out = node.moment_l2.data + plane * n;
            const auto vpad = hn::Set(tag, l2_pad), vtiny = hn::Set(tag, tiny);
            size_t i = 0;
            for (; i + lanes <= n; i += lanes)
                hn::StoreU(to_up_f(hn::Mul(hn::Sqrt(hn::Add(hn::LoadU(tag, l2_acc + i), vtiny)), vpad)), ftag, l2_out + i);
            for (; i < n; ++i) l2_out[i] = upper_float(std::sqrt(l2_acc[i] + tiny) * l2_pad);
        };

        const size_t todo = n_planes - p_start;
        if (options.n_jobs == 1 || todo <= 1) {
            if (tt_panel_acc_.size() < n) { tt_panel_acc_.resize(n); tt_l2_acc_.resize(n); }
            for (size_t pl = p_start; pl < n_planes; ++pl) compute_plane(pl, tt_panel_acc_.data(), tt_l2_acc_.data());
        } else {
            batch(todo, [&](uint64_t b0, uint64_t b1) {
                std::vector<double> pacc(n), lacc(n);
                for (size_t idx = b0; idx < b1; ++idx) compute_plane(p_start + idx, pacc.data(), lacc.data());
            });
        }
    }

    void moments(siglasso::Node& node) override {
        if (options.length <= 1) return;
        const size_t n = options.samples, k = node.word.size(), levels = options.degree - k;
        const bool need_q1 = !terminal_only_ && !highest_degree_only && k > 0;
        if (!terminal_only_) {
            const size_t n_planes = highest_degree_only ? 1 : levels;
            node.moments = alloc_float(siglasso::multiply(n_planes, siglasso::multiply(n, panels())));
            node.moment_l2 = alloc_float(siglasso::multiply(n_planes, n));
        }
        if (k) compute_integrals_only(node, levels == 2, need_q1 ? node.moments.data : nullptr, need_q1 ? node.moment_l2.data : nullptr);
        if (!terminal_only_) tt_moments(node, need_q1);
        if (k && levels == 1) { node.coefficients = {}; node.tt_state = {}; }
    }

    template<size_t K, bool Log, typename D>
    void selected_block(D tag, const std::array<siglasso::Channel, 4>& channels, size_t i, double* output) {
        using V = decltype(hn::Zero(tag));
        constexpr size_t starts = Log ? K : 1;
        V signature[starts][K + 1];
        for (size_t start = 0; start < starts; ++start) {
            signature[start][start] = hn::Set(tag, 1.);
            for (size_t end = start + 1; end <= K; ++end) signature[start][end] = hn::Zero(tag);
        }
        const size_t n = options.samples;
        constexpr double inverse_factorial[] = {1., 1., .5, 1. / 6, 1. / 24};
        for (size_t j = 0; j + 1 < options.length; ++j) {
            V steps[K];
            for (size_t a = 0; a < K; ++a) steps[a] = hn::LoadU(tag, channels[a].values.data + j * n + i);
            for (size_t start = 0; start < starts; ++start) for (size_t end = K; end > start; --end) {
                auto product = hn::Set(tag, 1.);
                auto value = signature[start][end];
                for (size_t cut = end; cut-- > start;) {
                    product = hn::Mul(product, steps[cut]);
                    value = hn::MulAdd(hn::Mul(product, hn::Set(tag, inverse_factorial[end - cut])), signature[start][cut], value);
                }
                signature[start][end] = value;
            }
        }
        auto value = signature[0][K];
        if constexpr (Log) for (size_t mask = 1; mask < (size_t{1} << (K - 1)); ++mask) {
            size_t start = 0, parts = 1;
            auto product = hn::Set(tag, 1.);
            for (size_t cut = 1; cut < K; ++cut) if (mask & (size_t{1} << (cut - 1))) {
                product = hn::Mul(product, signature[start][cut]); start = cut; ++parts;
            }
            product = hn::Mul(product, signature[start][K]);
            value = hn::MulAdd(product, hn::Set(tag, (parts % 2 ? 1. : -1.) / parts), value);
        }
        hn::StoreU(value, tag, output + i);
    }

    template<size_t K, bool Log>
    void selected_values(const std::array<siglasso::Channel, 4>& channels, double* output) {
        const hn::ScalableTag<double> tag;
        const size_t width = hn::Lanes(tag), n = options.samples;
        size_t i = 0;
        for (; i + width <= n; i += width) selected_block<K, Log>(tag, channels, i, output);
        for (; i < n; ++i) selected_block<K, Log>(hn::CappedTag<double, 1>(), channels, i, output);
    }

    template<bool Log> siglasso::NodePtr selected_word(const siglasso::Word& word) {
        std::array<siglasso::Channel, 4> channels;
        if (word.empty() || word.size() > channels.size()) throw std::logic_error("Unexpected selected word degree");
        auto node = std::make_shared<siglasso::Node>();
        node->word = word; node->values = alloc(options.samples);
        for (size_t a = 0; a < word.size(); ++a) channels[a] = channel(word[a]);
        switch (word.size()) {
        case 1: selected_values<1, Log>(channels, node->values.data); break;
        case 2: selected_values<2, Log>(channels, node->values.data); break;
        case 3: selected_values<3, Log>(channels, node->values.data); break;
        case 4: selected_values<4, Log>(channels, node->values.data); break;
        }
        return node;
    }

    std::unique_ptr<siglasso::FeatureSearch> product_tree(size_t degree) {
        return siglasso::make_product_search(*this, degree,
            [this](const siglasso::Word& word) { return selected_word<true>(word); });
    }

    class BatchedSearch final : public siglasso::FeatureSearch {
        LassoCPU& b_;
        std::unique_ptr<siglasso::FeatureSearch> tree_;
        bool lower_degree_;
        void complete_dictionary() {
            if (!lower_degree_) return;
            if (b_.options.lyndon_products) tree_->upgrade_degree(b_.options.degree);
            b_.proposal_degree = 0;
            lower_degree_ = false;
        }
        void clear_batch() {
            b_.visit_column = {}; b_.batch_absolute.clear(); b_.batch_ratios.clear(); b_.batch_signed.clear();
            b_.batch_signed_f_.clear(); b_.batch_abs_f_.clear(); b_.proj_r_scale_ = 0.;
            b_.batch_leaf_count_ = 0; b_.target_scaled_cut_ = nullptr; b_.target_raw_cut_ = nullptr;
            b_.shared_cutoff = nullptr; b_.max_global_mode_ = false;
        }
        siglasso::Array build_envelope(const double* const* res_ptrs, const double* muls, size_t n_q) {
            const size_t n = b_.options.samples;
            auto envelope = b_.alloc(n); b_.fill(envelope, 0.);
            for (size_t u = 0; u < n_q; ++u) {
                auto magnitude = b_.alloc(n), signed_weights = b_.alloc(n);
                const double mul = muls[u];
                const double* r = res_ptrs[u];
                for (size_t i = 0; i < n; ++i) {
                    signed_weights.data[i] = r[i] * mul;
                    magnitude.data[i] = std::abs(signed_weights.data[i]);
                    envelope.data[i] = std::max(envelope.data[i], magnitude.data[i]);
                }
                b_.batch_absolute.push_back(std::move(magnitude));
                b_.batch_signed.push_back(std::move(signed_weights));
            }
            for (const auto& r : b_.batch_absolute) {
                auto ratio = b_.alloc(n);
                for (size_t i = 0; i < n; ++i) ratio.data[i] = envelope.data[i] ? r.data[i] / envelope.data[i] : 0.;
                b_.batch_ratios.push_back(std::move(ratio));
            }
            if (b_.leaf_boxes_.owner) {
                double rmax = 0.;
                for (size_t i = 0; i < n; ++i) rmax = std::max(rmax, envelope.data[i]);
                b_.proj_r_scale_ = rmax;
                const double inv = rmax > 0. ? 1. / rmax : 0.;
                b_.batch_signed_f_.reserve(n_q);
                b_.batch_abs_f_.reserve(n_q);
                for (size_t u = 0; u < n_q; ++u) {
                    auto sf = b_.alloc_float(n), af = b_.alloc_float(n);
                    const double* sw = b_.batch_signed[u].data;
                    const double* ab = b_.batch_absolute[u].data;
                    for (size_t i = 0; i < n; ++i) {
                        sf.data[i] = static_cast<float>(sw[i] * inv);
                        af.data[i] = upper_float(ab[i] * inv);
                    }
                    b_.batch_signed_f_.push_back(std::move(sf));
                    b_.batch_abs_f_.push_back(std::move(af));
                }
            }
            return envelope;
        }
    public:
        BatchedSearch(LassoCPU& b, std::unique_ptr<siglasso::FeatureSearch> tree, bool lower) : b_(b), tree_(std::move(tree)), lower_degree_(lower) {}
        size_t response_batch() const override { return b_.options.response_batch_size; }
        bool lower_degree_active() const override { return lower_degree_; }
        void query_batch(const std::vector<siglasso::Separation*>& queries) override {
            if (!lower_degree_ || std::any_of(queries.begin(), queries.end(),
                    [](const auto* q) { return !q->allow_lower_degree; })) {
                flush_lower_degree(queries); return;
            }
            separate(queries);
            for (auto* q : queries) {
                q->deferred_lower = q->found.candidates.empty();
                if (q->deferred_lower) q->lower_omitted = q->found.omitted;
            }
        }
        void flush_lower_degree(const std::vector<siglasso::Separation*>& queries) override {
            if (!lower_degree_) {
                for (auto* q : queries) q->deferred_lower = false;
                separate(queries); return;
            }
            const bool all_deferred = std::all_of(queries.begin(), queries.end(), [](const auto* q) { return q->deferred_lower; });
            std::vector<double> prev_omitted(queries.size(), 0.);
            for (size_t i = 0; i < queries.size(); ++i) {
                if (queries[i]->deferred_lower) prev_omitted[i] = queries[i]->lower_omitted;
                queries[i]->deferred_lower = false;
            }
            complete_dictionary();
            if (all_deferred) {
                const bool saved = b_.highest_degree_only;
                b_.highest_degree_only = true;
                try { separate(queries); } catch (...) { b_.highest_degree_only = saved; throw; }
                b_.highest_degree_only = saved;
            } else separate(queries);
            for (size_t i = 0; i < queries.size(); ++i)
                queries[i]->found.omitted = std::max(queries[i]->found.omitted, prev_omitted[i]);
        }
        void separate(const std::vector<siglasso::Separation*>& queries) {
            const size_t n = b_.options.samples, n_q = queries.size();
            double threshold = queries.front()->penalty;
            for (const auto* q : queries) threshold = std::min(threshold, q->penalty);
            if (std::any_of(queries.begin(), queries.end(), [&](const auto* q) {
                return !std::isfinite(q->penalty) || threshold < 1e-12 * q->penalty || q->penalty < 1e-240;
            })) { tree_->query_batch(queries); return; }
            double muls[siglasso::max_response_batch];
            const double* res_ptrs[siglasso::max_response_batch];
            const double cap = b_.options.lyndon_products ? tree_->feature_cap() : 2.;
            for (size_t t = 0; t < n_q; ++t) {
                res_ptrs[t] = queries[t]->residual.data;
                muls[t] = threshold / queries[t]->penalty * (1. + 1e-12);
                queries[t]->found.omitted = queries[t]->penalty;
                b_.batch_leaf_res_[t] = res_ptrs[t];
                b_.batch_leaf_allow_[t] = (64. * (n + 1) * std::numeric_limits<double>::epsilon()) *
                    cap * (b_.absolute_sum(queries[t]->residual) / n) + std::numeric_limits<double>::min();
                b_.batch_leaf_pen_[t] = queries[t]->penalty;
            }
            auto envelope = build_envelope(res_ptrs, muls, n_q);
            b_.batch_leaf_count_ = n_q;
            std::mutex mutex;
            b_.visit_column = [&](const siglasso::Word& word, const double* values) {
                if (b_.highest_degree_only && word.size() < b_.options.degree) return false;
                const double factor = b_.column_scale(word.size()) / n;
                double fast_dots[siglasso::max_response_batch];
                b_.bound_dots_multi(values, b_.batch_leaf_res_, n_q, n, fast_dots);
                siglasso::Array shared_values;
                bool found = false;
                for (size_t target = 0; target < n_q; ++target) {
                    auto* q = queries[target];
                    if (std::abs(fast_dots[target]) * factor + b_.batch_leaf_allow_[target] < q->penalty ||
                        (!q->active.empty() && q->active.count(word))) continue;
                    const double score = siglasso::finite(std::abs(b_.dot(values, b_.batch_leaf_res_[target], n)) * factor);
                    if (score <= q->penalty) continue;
                    found = true;
                    std::lock_guard lock(mutex);
                    q->found.omitted = std::max(q->found.omitted, siglasso::guard(score));
                    if (score <= q->threshold) continue;
                    siglasso::shortlist(q->found.candidates, q->capacity, word, score, [&] {
                        if (!shared_values.owner) { shared_values = b_.alloc(n); b_.copy(values, shared_values.data, n); }
                        return shared_values;
                    });
                }
                return found;
            };
            try { tree_->query(envelope, threshold, {}, 0); }
            catch (...) { clear_batch(); throw; }
            clear_batch();
            for (auto* q : queries) std::sort(q->found.candidates.begin(), q->found.candidates.end(), siglasso::better);
        }
        double feature_cap() const override { return tree_->feature_cap(); }
        siglasso::NodePtr selected(const siglasso::Word& word, bool keep) override {
            if (lower_degree_ && word.size() >= b_.options.degree) complete_dictionary();
            if (keep || b_.options.lyndon_products || word.size() > 4) return tree_->selected(word, keep);
            return b_.selected_word<false>(word);
        }
        siglasso::SearchResult query(const siglasso::Array& r, double alpha,
                const siglasso::ActiveWords& active, size_t capacity) override {
            complete_dictionary();
            return tree_->query(r, alpha, active, capacity);
        }
        bool query_max_batch(const std::vector<siglasso::Array>& residuals, bool per_target,
                             std::vector<double>& scales, size_t& best_degree) override {
            if (b_.options.lyndon_products || residuals.size() < 2) return false;
            complete_dictionary();
            const size_t n = b_.options.samples, n_t = residuals.size();
            std::vector<size_t> active_t;
            for (size_t t = 0; t < n_t; ++t) if (b_.absolute_sum(residuals[t]) > 0.) active_t.push_back(t);
            if (active_t.size() < 2) return false;
            for (size_t t : active_t) if (!(scales[t] > 0.) || !std::isfinite(scales[t])) return false;
            const size_t chunk = response_batch();
            double global_best = 0.;
            if (!per_target) for (size_t t : active_t) global_best = std::max(global_best, scales[t]);
            for (size_t c0 = 0; c0 < active_t.size(); c0 += chunk) {
                const size_t n_q = std::min(chunk, active_t.size() - c0);
                double min_lb = std::numeric_limits<double>::infinity(), max_lb = 0.;
                for (size_t u = 0; u < n_q; ++u) {
                    const double lb = scales[active_t[c0 + u]];
                    min_lb = std::min(min_lb, lb); max_lb = std::max(max_lb, lb);
                }
                if (per_target && (min_lb < 1e-12 * max_lb || min_lb < 1e-240)) return false;
                const double threshold = (per_target ? min_lb : global_best) * (1. - 1e-5);
                if (!(threshold > 0.) || !std::isfinite(threshold)) return false;
                double raw_scales[siglasso::max_response_batch]{}, muls[siglasso::max_response_batch]{};
                const double* res_ptrs[siglasso::max_response_batch]{};
                std::atomic<double> raw_cuts[siglasso::max_response_batch], scaled_cuts[siglasso::max_response_batch];
                double best_scores[siglasso::max_response_batch]{};
                size_t best_degs[siglasso::max_response_batch]{};
                std::atomic<double> shared_cut{threshold};
                for (size_t u = 0; u < n_q; ++u) {
                    const size_t t = active_t[c0 + u];
                    const double lb_u = scales[t] * (1. - 1e-5);
                    raw_scales[u] = per_target ? (threshold / lb_u) : 1.;
                    muls[u] = per_target ? (raw_scales[u] * (1. + 1e-12)) : 1.;
                    res_ptrs[u] = residuals[t].data;
                    b_.batch_leaf_res_[u] = res_ptrs[u];
                    b_.batch_leaf_allow_[u] = (64. * (n + 1) * std::numeric_limits<double>::epsilon()) *
                        2. * (b_.absolute_sum(residuals[t]) / n) + std::numeric_limits<double>::min();
                    b_.batch_leaf_pen_[u] = per_target ? lb_u : threshold;
                    best_scores[u] = scales[t]; best_degs[u] = best_degree;
                    raw_cuts[u].store(lb_u, std::memory_order_relaxed);
                    scaled_cuts[u].store(threshold, std::memory_order_relaxed);
                }
                auto envelope = build_envelope(res_ptrs, muls, n_q);
                b_.batch_leaf_count_ = n_q;
                b_.shared_cutoff = &shared_cut;
                b_.target_raw_cut_ = per_target ? raw_cuts : nullptr;
                b_.target_scaled_cut_ = per_target ? scaled_cuts : nullptr;
                b_.max_global_mode_ = !per_target;
                std::mutex mutex;
                b_.visit_column = [&](const siglasso::Word& word, const double* values) {
                    if (b_.highest_degree_only && word.size() < b_.options.degree) return false;
                    const double factor = b_.column_scale(word.size()) / n;
                    double fast_dots[siglasso::max_response_batch];
                    b_.bound_dots_multi(values, b_.batch_leaf_res_, n_q, n, fast_dots);
                    bool improved = false;
                    for (size_t u = 0; u < n_q; ++u) {
                        const double cur_pen = per_target ? raw_cuts[u].load(std::memory_order_relaxed) : shared_cut.load(std::memory_order_relaxed);
                        if (std::abs(fast_dots[u]) * factor + b_.batch_leaf_allow_[u] < cur_pen) continue;
                        const double score = siglasso::finite(std::abs(b_.dot(values, b_.batch_leaf_res_[u], n)) * factor);
                        if (score <= cur_pen) continue;
                        std::lock_guard lock(mutex);
                        if (per_target) {
                            if (score > best_scores[u]) {
                                best_scores[u] = score; best_degs[u] = word.size();
                                const double nr = score * (1. - 1e-11), ns = score * raw_scales[u] * (1. - 1e-11);
                                if (nr > raw_cuts[u].load(std::memory_order_relaxed)) raw_cuts[u].store(nr, std::memory_order_relaxed);
                                if (ns > scaled_cuts[u].load(std::memory_order_relaxed)) scaled_cuts[u].store(ns, std::memory_order_relaxed);
                                double min_sc = scaled_cuts[0].load(std::memory_order_relaxed);
                                for (size_t v = 1; v < n_q; ++v) min_sc = std::min(min_sc, scaled_cuts[v].load(std::memory_order_relaxed));
                                if (min_sc > shared_cut.load(std::memory_order_relaxed)) shared_cut.store(min_sc, std::memory_order_relaxed);
                                improved = true;
                            }
                        } else if (score > global_best) {
                            global_best = score; best_degree = word.size();
                            const double nc = score * (1. - 1e-11);
                            if (nc > shared_cut.load(std::memory_order_relaxed)) shared_cut.store(nc, std::memory_order_relaxed);
                            improved = true;
                        }
                    }
                    return improved;
                };
                try { tree_->query(envelope, threshold, {}, 0); }
                catch (...) { clear_batch(); throw; }
                clear_batch();
                if (per_target) for (size_t u = 0; u < n_q; ++u) {
                    scales[active_t[c0 + u]] = best_scores[u];
                    if (best_scores[u] > global_best) { global_best = best_scores[u]; best_degree = best_degs[u]; }
                }
            }
            if (!per_target) for (size_t t = 0; t < n_t; ++t) scales[t] = global_best;
            return true;
        }
    };

    std::unique_ptr<siglasso::FeatureSearch> make_search() override {
        const bool joint = joint_search_enabled();
        const bool lower = !options.exact_degree && joint && ((options.degree >= 4 && (options.lyndon_products || options.dimension >= 24)) ||
            (!options.lyndon_products && options.degree == 3 && options.dimension >= 96));
        if (lower && !options.lyndon_products) proposal_degree = options.degree - 1;
        auto tree = options.lyndon_products ? product_tree(options.degree - size_t(lower)) : Backend::make_search();
        if (joint) return std::make_unique<BatchedSearch>(*this, std::move(tree), lower);
        return tree;
    }

    void begin_query(const siglasso::Array& residual) override {
        residual_mass_ = absolute_sum(residual);
        const size_t n = options.samples, m = options.degree;
        terminal_caps_ = {};
        if (options.length > 1 && total_variation.owner) for (size_t i = 0; i < n; ++i) {
            const double r = std::abs(residual.data[i]), v = total_variation.data[i];
            const double vm1 = m > 1 ? ipow(v, m - 1) : 1.;
            if (m > 1) terminal_caps_[0] += r * vm1;
            terminal_caps_[1] += r * (vm1 * v);
        }
        if (batch_signed.empty() && leaf_boxes_.owner) {
            double rmax = 0.;
            for (size_t i = 0; i < n; ++i) rmax = std::max(rmax, std::abs(residual.data[i]));
            proj_r_scale_ = rmax;
            const double inv = rmax > 0. ? 1. / rmax : 0.;
            if (single_signed_f_.size < n) { single_signed_f_ = alloc_float(n); single_abs_f_ = alloc_float(n); }
            for (size_t i = 0; i < n; ++i) {
                const double rv = residual.data[i] * inv;
                single_signed_f_.data[i] = static_cast<float>(rv);
                single_abs_f_.data[i] = upper_float(std::abs(rv));
            }
        }
    }

    size_t search_degree() const override { return proposal_degree ? proposal_degree : options.degree; }

    void contract_terminal(const siglasso::Channel& ch, const double* factors, double* values) const {
        const size_t n = options.samples, l = options.length - 1;
        const double* p = ch.values.data;
        std::fill_n(values, n, 0.);
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        for (size_t j = 0; j < l; ++j) {
            const double* pj = p + j * n, *fj = factors ? factors + j * n : nullptr;
            size_t i = 0;
            for (; i + lanes <= n; i += lanes) {
                const auto xv = hn::LoadU(tag, pj + i);
                hn::StoreU(fj ? hn::MulAdd(xv, hn::LoadU(tag, fj + i), hn::LoadU(tag, values + i))
                              : hn::Add(hn::LoadU(tag, values + i), xv), tag, values + i);
            }
            for (; i < n; ++i) values[i] += fj ? pj[i] * fj[i] : pj[i];
        }
    }

    // Single-channel terminal contraction on tiled [t4][l][tw] + tail layout (called on rare candidate hits).
    void contract_terminal_tiled(size_t a_idx, const double* factors, double* values) {
        const size_t n = options.samples, l = options.length - 1, d = options.dimension;
        const hn::ScalableTag<double> tag;
        const size_t tw = hn::Lanes(tag), n_tiles = n / tw, n_vec = n_tiles * tw;
        const double* inc_base = inc_tiled_.data;
        const size_t tile_stride = d * l * tw;
        for (size_t t4 = 0; t4 < n_tiles; ++t4) {
            const double* c = inc_base + t4 * tile_stride + a_idx * l * tw;
            auto v = hn::Zero(tag);
            if (factors) {
                const double* f = factors + t4 * l * tw;
                for (size_t j = 0; j < l; ++j) v = hn::MulAdd(hn::LoadU(tag, c + j * tw), hn::LoadU(tag, f + j * tw), v);
            } else {
                for (size_t j = 0; j < l; ++j) v = hn::Add(v, hn::LoadU(tag, c + j * tw));
            }
            hn::StoreU(v, tag, values + t4 * tw);
        }
        if (n_vec < n) {
            const auto ch = channel(a_idx);
            for (size_t i = n_vec; i < n; ++i) {
                double s = 0.;
                if (factors) {
                    const double* f = factors + n_vec * l + (i - n_vec) * l;
                    for (size_t j = 0; j < l; ++j) s += ch.values.data[j * n + i] * f[j];
                } else {
                    for (size_t j = 0; j < l; ++j) s += ch.values.data[j * n + i];
                }
                values[i] = s;
            }
        }
    }

    // L1-resident tiled NB-by-cnt (cnt <= 8) contraction + multi/single-target dot product.
    // Uses 2 b x 4 a (11 YMM regs, zero spills, zero 4KB aliasing, zero shared_ptr ops).
    template<size_t NB, bool SingleTarget>
    void contract_tiled_batch(const size_t* a_ids, size_t cnt, const double* const fac[NB],
                              const double* const* res_ptrs, size_t n_t,
                              double* dots_out) {
        const size_t n = options.samples, l = options.length - 1, d = options.dimension;
        const hn::ScalableTag<double> tag;
        const size_t tw = hn::Lanes(tag), n_tiles = n / tw, n_vec = n_tiles * tw;
        const double* inc_base = inc_tiled_.data;
        const size_t tile_stride = d * l * tw;
        const size_t n_sub = (cnt + 3) / 4;
        size_t ch_off[8];
        for (size_t u = 0; u < cnt; ++u) ch_off[u] = a_ids[u] * l * tw;
        for (size_t u = cnt; u < n_sub * 4; ++u) ch_off[u] = ch_off[0];
        const size_t acc_len = n_sub * n_t * NB * 4 * tw;
        alignas(64) double acc_small[2 * NB * 4 * 8];
        double* acc_buf = acc_small;
        if constexpr (!SingleTarget) {
            if (contract_acc_.size() < acc_len) contract_acc_.resize(acc_len);
            acc_buf = contract_acc_.data();
        }
        std::fill_n(acc_buf, acc_len, 0.);
        const double* r0 = res_ptrs[0];

        for (size_t t4 = 0; t4 < n_tiles; ++t4) {
            const size_t i0 = t4 * tw;
            const double* tile_c = inc_base + t4 * tile_stride;
            const size_t f_off = t4 * l * tw;
            const double* f_t[NB];
            for (size_t r = 0; r < NB; ++r) f_t[r] = fac[r] ? fac[r] + f_off : nullptr;
            for (size_t s = 0; s < n_sub; ++s) {
                const double* c0 = tile_c + ch_off[s * 4 + 0];
                const double* c1 = tile_c + ch_off[s * 4 + 1];
                const double* c2 = tile_c + ch_off[s * 4 + 2];
                const double* c3 = tile_c + ch_off[s * 4 + 3];
                for (size_t r = 0; r + 2 <= NB; r += 2) {
                    const double* f0 = f_t[r], *f1 = f_t[r + 1];
                    auto v00 = hn::Zero(tag), v01 = v00, v02 = v00, v03 = v00;
                    auto v10 = v00, v11 = v00, v12 = v00, v13 = v00;
                    for (size_t j = 0; j < l; ++j) {
                        const size_t off = j * tw;
                        const auto h0 = hn::LoadU(tag, f0 + off);
                        const auto h1 = hn::LoadU(tag, f1 + off);
                        const auto x0 = hn::LoadU(tag, c0 + off);
                        v00 = hn::MulAdd(x0, h0, v00); v10 = hn::MulAdd(x0, h1, v10);
                        const auto x1 = hn::LoadU(tag, c1 + off);
                        v01 = hn::MulAdd(x1, h0, v01); v11 = hn::MulAdd(x1, h1, v11);
                        const auto x2 = hn::LoadU(tag, c2 + off);
                        v02 = hn::MulAdd(x2, h0, v02); v12 = hn::MulAdd(x2, h1, v12);
                        const auto x3 = hn::LoadU(tag, c3 + off);
                        v03 = hn::MulAdd(x3, h0, v03); v13 = hn::MulAdd(x3, h1, v13);
                    }
                    auto accum2 = [&](size_t t, const auto& rv) {
                        double* ap = acc_buf + ((s * n_t + t) * NB + r) * 4 * tw;
                        hn::StoreU(hn::MulAdd(v00, rv, hn::LoadU(tag, ap + 0 * tw)), tag, ap + 0 * tw);
                        hn::StoreU(hn::MulAdd(v01, rv, hn::LoadU(tag, ap + 1 * tw)), tag, ap + 1 * tw);
                        hn::StoreU(hn::MulAdd(v02, rv, hn::LoadU(tag, ap + 2 * tw)), tag, ap + 2 * tw);
                        hn::StoreU(hn::MulAdd(v03, rv, hn::LoadU(tag, ap + 3 * tw)), tag, ap + 3 * tw);
                        hn::StoreU(hn::MulAdd(v10, rv, hn::LoadU(tag, ap + 4 * tw)), tag, ap + 4 * tw);
                        hn::StoreU(hn::MulAdd(v11, rv, hn::LoadU(tag, ap + 5 * tw)), tag, ap + 5 * tw);
                        hn::StoreU(hn::MulAdd(v12, rv, hn::LoadU(tag, ap + 6 * tw)), tag, ap + 6 * tw);
                        hn::StoreU(hn::MulAdd(v13, rv, hn::LoadU(tag, ap + 7 * tw)), tag, ap + 7 * tw);
                    };
                    if constexpr (SingleTarget) accum2(0, hn::LoadU(tag, r0 + i0));
                    else for (size_t t = 0; t < n_t; ++t) accum2(t, hn::LoadU(tag, res_ptrs[t] + i0));
                }
                if constexpr (NB & 1) {
                    constexpr size_t r = NB - 1;
                    const double* f0 = f_t[r];
                    auto v0 = hn::Zero(tag), v1 = v0, v2 = v0, v3 = v0;
                    if (f0) {
                        for (size_t j = 0; j < l; ++j) {
                            const size_t off = j * tw;
                            const auto h0 = hn::LoadU(tag, f0 + off);
                            v0 = hn::MulAdd(hn::LoadU(tag, c0 + off), h0, v0);
                            v1 = hn::MulAdd(hn::LoadU(tag, c1 + off), h0, v1);
                            v2 = hn::MulAdd(hn::LoadU(tag, c2 + off), h0, v2);
                            v3 = hn::MulAdd(hn::LoadU(tag, c3 + off), h0, v3);
                        }
                    } else {
                        for (size_t j = 0; j < l; ++j) {
                            const size_t off = j * tw;
                            v0 = hn::Add(v0, hn::LoadU(tag, c0 + off));
                            v1 = hn::Add(v1, hn::LoadU(tag, c1 + off));
                            v2 = hn::Add(v2, hn::LoadU(tag, c2 + off));
                            v3 = hn::Add(v3, hn::LoadU(tag, c3 + off));
                        }
                    }
                    auto accum1 = [&](size_t t, const auto& rv) {
                        double* ap = acc_buf + ((s * n_t + t) * NB + r) * 4 * tw;
                        hn::StoreU(hn::MulAdd(v0, rv, hn::LoadU(tag, ap + 0 * tw)), tag, ap + 0 * tw);
                        hn::StoreU(hn::MulAdd(v1, rv, hn::LoadU(tag, ap + 1 * tw)), tag, ap + 1 * tw);
                        hn::StoreU(hn::MulAdd(v2, rv, hn::LoadU(tag, ap + 2 * tw)), tag, ap + 2 * tw);
                        hn::StoreU(hn::MulAdd(v3, rv, hn::LoadU(tag, ap + 3 * tw)), tag, ap + 3 * tw);
                    };
                    if constexpr (SingleTarget) accum1(0, hn::LoadU(tag, r0 + i0));
                    else for (size_t t = 0; t < n_t; ++t) accum1(t, hn::LoadU(tag, res_ptrs[t] + i0));
                }
            }
        }
        for (size_t r = 0; r < NB; ++r) {
            for (size_t u = 0; u < cnt; ++u) {
                const size_t s = u / 4, u4 = u & 3;
                if constexpr (SingleTarget) {
                    const double* ap = acc_buf + ((s * NB + r) * 4 + u4) * tw;
                    dots_out[r * cnt + u] = hn::ReduceSum(tag, hn::LoadU(tag, ap));
                } else {
                    for (size_t t = 0; t < n_t; ++t) {
                        const double* ap = acc_buf + (((s * n_t + t) * NB + r) * 4 + u4) * tw;
                        dots_out[(r * cnt + u) * n_t + t] = hn::ReduceSum(tag, hn::LoadU(tag, ap));
                    }
                }
            }
        }
        if (n_vec < n) {
            for (size_t u = 0; u < cnt; ++u) {
                const auto ch = channel(a_ids[u]);
                for (size_t i = n_vec; i < n; ++i) {
                    const size_t tail_off = n_vec * l + (i - n_vec) * l;
                    double v[NB]{};
                    if (fac[0]) {
                        for (size_t j = 0; j < l; ++j) {
                            const double xv = ch.values.data[j * n + i];
                            for (size_t r = 0; r < NB; ++r) v[r] += xv * fac[r][tail_off + j];
                        }
                    } else {
                        for (size_t j = 0; j < l; ++j) v[0] += ch.values.data[j * n + i];
                    }
                    if constexpr (SingleTarget) {
                        const double rv = r0[i];
                        for (size_t r = 0; r < NB; ++r) dots_out[r * cnt + u] += v[r] * rv;
                    } else {
                        for (size_t t = 0; t < n_t; ++t) {
                            const double rv = res_ptrs[t][i];
                            for (size_t r = 0; r < NB; ++r) dots_out[(r * cnt + u) * n_t + t] += v[r] * rv;
                        }
                    }
                }
            }
        }
    }

    void project_terminal(const double* factors, bool tiled, double rounding, double tiny, float* out_sum) {
        const size_t n = options.samples, l = options.length - 1, ps = proj_stride();
        float* sum = out_sum;
        float* perpendicular = sum + projection_panels * ps;
        const hn::ScalableTag<double> tag;
        const hn::Rebind<float, decltype(tag)> ftag;
        const size_t lanes = hn::Lanes(tag);
        const auto vup_mul = hn::Set(tag, 1.0 + 1.5e-7), vup_add = hn::Set(tag, 1e-37);
        const auto to_up_f = [&](auto v) { return hn::DemoteTo(ftag, hn::MulAdd(v, vup_mul, vup_add)); };
        std::array<double, projection_panels> inverse_length;
        for (size_t p = 0; p < projection_panels; ++p) {
            const size_t first = p * l / projection_panels, end = (p + 1) * l / projection_panels;
            inverse_length[p] = end > first ? 1. / (end - first) : 0.;
        }
        if (!factors) {
            for (size_t p = 0; p < projection_panels; ++p) {
                const size_t first = p * l / projection_panels, end = (p + 1) * l / projection_panels;
                std::fill_n(sum + p * ps, n, static_cast<float>(end - first));
            }
            std::fill_n(perpendicular, n, upper_float(std::sqrt(rounding * static_cast<double>(l) + tiny)));
            return;
        }
        const auto vround = hn::Set(tag, rounding), vtiny = hn::Set(tag, tiny), vzero = hn::Zero(tag);
        if (tiled) {
            const size_t tw = lanes, n_tiles = n / tw, n_vec = n_tiles * tw;
            for (size_t t4 = 0; t4 < n_tiles; ++t4) {
                const size_t i0 = t4 * tw;
                const double* f = factors + t4 * l * tw;
                auto nv = hn::Zero(tag), proj = hn::Zero(tag);
                for (size_t p = 0; p < projection_panels; ++p) {
                    const size_t first = p * l / projection_panels, end = (p + 1) * l / projection_panels;
                    auto sp = hn::Zero(tag);
                    for (size_t j = first; j < end; ++j) {
                        const auto hv = hn::LoadU(tag, f + j * tw);
                        sp = hn::Add(sp, hv);
                        nv = hn::MulAdd(hv, hv, nv);
                    }
                    hn::StoreU(hn::DemoteTo(ftag, sp), ftag, sum + p * ps + i0);
                    proj = hn::MulAdd(hn::Mul(sp, sp), hn::Set(tag, inverse_length[p]), proj);
                }
                const auto perp = hn::Sqrt(hn::Add(hn::Add(hn::Max(vzero, hn::Sub(nv, proj)), hn::Mul(vround, nv)), vtiny));
                hn::StoreU(to_up_f(perp), ftag, perpendicular + i0);
            }
            for (size_t i = n_vec; i < n; ++i) {
                const double* f = factors + n_vec * l + (i - n_vec) * l;
                double nv = 0., proj = 0.;
                for (size_t p = 0; p < projection_panels; ++p) {
                    const size_t first = p * l / projection_panels, end = (p + 1) * l / projection_panels;
                    double sp = 0.;
                    for (size_t j = first; j < end; ++j) { sp += f[j]; nv += f[j] * f[j]; }
                    sum[p * ps + i] = static_cast<float>(sp);
                    proj += sp * sp * inverse_length[p];
                }
                perpendicular[i] = upper_float(std::sqrt(std::max(0., nv - proj) + rounding * nv + tiny));
            }
            return;
        }
        for (size_t i = 0; i < n; ++i) {
            double nv = 0., proj = 0.;
            for (size_t p = 0; p < projection_panels; ++p) {
                const size_t first = p * l / projection_panels, end = (p + 1) * l / projection_panels;
                double sp = 0.;
                for (size_t j = first; j < end; ++j) { const double h = factors[j * n + i]; sp += h; nv += h * h; }
                sum[p * ps + i] = static_cast<float>(sp);
                proj += sp * sp * inverse_length[p];
            }
            perpendicular[i] = upper_float(std::sqrt(std::max(0., nv - proj) + rounding * nv + tiny));
        }
    }

    template<bool IsLeaf, bool StoreMW>
    std::pair<double, double> projected_eval_f(const float* box, const float* sum, const float* rf, const float* arf,
                                               float* m_buf, float* w_buf) const {
        const size_t n = options.samples, ps = proj_stride();
        const float* bm0 = box;
        const float* bm1 = IsLeaf ? box + ps : box + 2 * ps;
        const float* bm2 = IsLeaf ? box + 2 * ps : box + 4 * ps;
        const float* bm3 = IsLeaf ? box + 3 * ps : box + 6 * ps;
        const float* rem = IsLeaf ? box + 4 * ps : box + 8 * ps;
        const float* bw0 = box + ps, *bw1 = box + 3 * ps, *bw2 = box + 5 * ps, *bw3 = box + 7 * ps;
        const float* sp0 = sum, *sp1 = sum + ps, *sp2 = sum + 2 * ps, *sp3 = sum + 3 * ps, *perp = sum + 4 * ps;
        const hn::ScalableTag<float> ftag;
        const size_t lanes = hn::Lanes(ftag);
        auto c0 = hn::Zero(ftag), w0 = c0;
        size_t i = 0;
        for (; i + lanes <= n; i += lanes) {
            const auto s0 = hn::LoadU(ftag, sp0 + i), s1 = hn::LoadU(ftag, sp1 + i);
            const auto s2 = hn::LoadU(ftag, sp2 + i), s3 = hn::LoadU(ftag, sp3 + i);
            auto M = hn::Mul(s0, hn::LoadU(ftag, bm0 + i));
            M = hn::MulAdd(s1, hn::LoadU(ftag, bm1 + i), M);
            M = hn::MulAdd(s2, hn::LoadU(ftag, bm2 + i), M);
            M = hn::MulAdd(s3, hn::LoadU(ftag, bm3 + i), M);
            auto W = hn::Mul(hn::LoadU(ftag, perp + i), hn::LoadU(ftag, rem + i));
            if constexpr (!IsLeaf) {
                W = hn::MulAdd(hn::Abs(s0), hn::LoadU(ftag, bw0 + i), W);
                W = hn::MulAdd(hn::Abs(s1), hn::LoadU(ftag, bw1 + i), W);
                W = hn::MulAdd(hn::Abs(s2), hn::LoadU(ftag, bw2 + i), W);
                W = hn::MulAdd(hn::Abs(s3), hn::LoadU(ftag, bw3 + i), W);
            }
            if constexpr (StoreMW) { hn::StoreU(M, ftag, m_buf + i); hn::StoreU(W, ftag, w_buf + i); }
            c0 = hn::MulAdd(hn::LoadU(ftag, rf + i), M, c0);
            w0 = hn::MulAdd(hn::LoadU(ftag, arf + i), W, w0);
        }
        double cs = static_cast<double>(hn::ReduceSum(ftag, c0));
        double ws = static_cast<double>(hn::ReduceSum(ftag, w0));
        for (; i < n; ++i) {
            const float M = sp0[i] * bm0[i] + sp1[i] * bm1[i] + sp2[i] * bm2[i] + sp3[i] * bm3[i];
            float W = perp[i] * rem[i];
            if constexpr (!IsLeaf)
                W += std::abs(sp0[i]) * bw0[i] + std::abs(sp1[i]) * bw1[i]
                   + std::abs(sp2[i]) * bw2[i] + std::abs(sp3[i]) * bw3[i];
            if constexpr (StoreMW) { m_buf[i] = M; w_buf[i] = W; }
            cs += double(rf[i]) * double(M); ws += double(arf[i]) * double(W);
        }
        return {cs, ws};
    }

    template<size_t K>
    bool check_proj_rem_f(const size_t* ts, const float* m_buf, const float* w_buf,
                          double r_scale, double float_pad, double c_err,
                          double scale_q, double slack, double tiny, double cut_now,
                          double& max_radius, size_t& hot_target) const {
        const size_t n = options.samples;
        const hn::ScalableTag<float> ftag;
        const size_t lanes = hn::Lanes(ftag);
        using VF = decltype(hn::Zero(ftag));
        const float* rf[K], *arf[K];
        VF cv[K], wv[K];
        for (size_t u = 0; u < K; ++u) {
            rf[u] = batch_signed_f_[ts[u]].data;
            arf[u] = batch_abs_f_[ts[u]].data;
            cv[u] = hn::Zero(ftag); wv[u] = hn::Zero(ftag);
        }
        size_t j = 0;
        for (; j + lanes <= n; j += lanes) {
            const auto mv = hn::LoadU(ftag, m_buf + j), wvec = hn::LoadU(ftag, w_buf + j);
            for (size_t u = 0; u < K; ++u) {
                cv[u] = hn::MulAdd(hn::LoadU(ftag, rf[u] + j), mv, cv[u]);
                wv[u] = hn::MulAdd(hn::LoadU(ftag, arf[u] + j), wvec, wv[u]);
            }
        }
        double cs[K], ws[K];
        for (size_t u = 0; u < K; ++u) {
            cs[u] = static_cast<double>(hn::ReduceSum(ftag, cv[u]));
            ws[u] = static_cast<double>(hn::ReduceSum(ftag, wv[u]));
        }
        for (; j < n; ++j) {
            const double mv = m_buf[j], wvec = w_buf[j];
            for (size_t u = 0; u < K; ++u) { cs[u] += double(rf[u][j]) * mv; ws[u] += double(arf[u][j]) * wvec; }
        }
        for (size_t u = 0; u < K; ++u) {
            const double val = (std::abs(cs[u]) + ws[u] * (1. + float_pad)) * r_scale + c_err;
            if (!std::isfinite(val) || !((val + tiny) * scale_q + slack < target_cut(ts[u], cut_now))) { hot_target = ts[u]; return false; }
            max_radius = std::max(max_radius, val);
        }
        return true;
    }

    bool projected_radii_check(size_t index, const float* proj_sum, double coarse_bound, size_t targets,
                               double scale_q, double slack, double tiny, double cut_now,
                               double& max_radius, size_t& hot_target) {
        const size_t n = options.samples, l = options.length - 1, d = options.dimension, ps = proj_stride();
        const double r_scale = proj_r_scale_;
        if (!(r_scale > 0.)) { max_radius = 0.; return true; }
        const double flt_eps = static_cast<double>(std::numeric_limits<float>::epsilon());
        const double flt_min = static_cast<double>(std::numeric_limits<float>::min());
        const double float_pad = (2. * static_cast<double>(n) + 64.) * flt_eps;
        const double c_err = float_pad * coarse_bound + 64. * static_cast<double>(n + 1) * static_cast<double>(l + 1) * r_scale * flt_min;
        const bool is_leaf = index < d;
        const float* box = is_leaf ? (leaf_boxes_.data + leaf_planes * index * ps)
                                   : (projection_boxes_.data + box_planes * (index - d) * ps);
        max_radius = 0.;
        if (targets == 1) {
            const float* rf = batch_signed_f_.empty() ? single_signed_f_.data : batch_signed_f_[0].data;
            const float* arf = batch_abs_f_.empty() ? single_abs_f_.data : batch_abs_f_[0].data;
            const auto [cs, ws] = is_leaf ? projected_eval_f<true, false>(box, proj_sum, rf, arf, nullptr, nullptr)
                                          : projected_eval_f<false, false>(box, proj_sum, rf, arf, nullptr, nullptr);
            const double val = (std::abs(cs) + ws * (1. + float_pad)) * r_scale + c_err;
            if (!std::isfinite(val) || !((val + tiny) * scale_q + slack < target_cut(0, cut_now))) return false;
            max_radius = val;
            return true;
        }
        if (hot_target >= targets) hot_target = 0;
        float* m_buf = projection_workspace_f_.data;
        float* w_buf = projection_workspace_f_.data + ps;
        const auto [cs_h, ws_h] = is_leaf
            ? projected_eval_f<true, true>(box, proj_sum, batch_signed_f_[hot_target].data, batch_abs_f_[hot_target].data, m_buf, w_buf)
            : projected_eval_f<false, true>(box, proj_sum, batch_signed_f_[hot_target].data, batch_abs_f_[hot_target].data, m_buf, w_buf);
        {
            const double val = (std::abs(cs_h) + ws_h * (1. + float_pad)) * r_scale + c_err;
            if (!std::isfinite(val) || !((val + tiny) * scale_q + slack < target_cut(hot_target, cut_now))) return false;
            max_radius = val;
        }
        size_t rem_t[siglasso::max_response_batch], n_rem = 0;
        for (size_t t = 0; t < targets; ++t) if (t != hot_target) rem_t[n_rem++] = t;
        size_t idx = 0;
        while (idx < n_rem) {
            const size_t left = n_rem - idx;
            bool ok = true;
            if (left >= 5) { ok = check_proj_rem_f<5>(rem_t + idx, m_buf, w_buf, r_scale, float_pad, c_err, scale_q, slack, tiny, cut_now, max_radius, hot_target); idx += 5; }
            else if (left == 4) { ok = check_proj_rem_f<4>(rem_t + idx, m_buf, w_buf, r_scale, float_pad, c_err, scale_q, slack, tiny, cut_now, max_radius, hot_target); idx += 4; }
            else if (left == 3) { ok = check_proj_rem_f<3>(rem_t + idx, m_buf, w_buf, r_scale, float_pad, c_err, scale_q, slack, tiny, cut_now, max_radius, hot_target); idx += 3; }
            else if (left == 2) { ok = check_proj_rem_f<2>(rem_t + idx, m_buf, w_buf, r_scale, float_pad, c_err, scale_q, slack, tiny, cut_now, max_radius, hot_target); idx += 2; }
            else { ok = check_proj_rem_f<1>(rem_t + idx, m_buf, w_buf, r_scale, float_pad, c_err, scale_q, slack, tiny, cut_now, max_radius, hot_target); idx += 1; }
            if (!ok) return false;
        }
        return true;
    }

    void terminal_query(const siglasso::Probe& task, const siglasso::Array& residual, double alpha,
        const siglasso::ActiveWords& active, size_t capacity, siglasso::SearchResult& result) override {
        const auto& node = *task.node;
        const size_t n = options.samples, l = options.length - 1, d = options.dimension;
        const size_t k = node.word.size(), levels = (proposal_degree ? proposal_degree : options.degree) - k;
        ++stats.terminal_queries; ++stats.block_queries;
        const auto correlations_before = stats.terminal_correlations;
        if (!l) { ++stats.terminal_pruned; return; }
        const double rounding = siglasso::terminal_roundoff(options.degree, n, l);
        const double slack = rounding * std::max(terminal_caps_[0], terminal_caps_[1]) / n + 1e-15;
        const double tiny = 32. * (n + 1) * (l + 1) * std::numeric_limits<double>::min();
        const bool root_node = (k == 0);
        const bool use_tiled = inc_tiled_.owner && (root_node || node.tiled_integrals);
        const size_t ps = proj_stride();
        const size_t extra_proj_bytes = leaf_boxes_.owner ? (4 * (projection_panels + 1) * ps * sizeof(float)) : 0;
        const size_t max_b_batch = (levels == 2 && d >= 4 && use_tiled && l * n <= 16384 &&
            (!options.memory_limit || (4 * l * n * sizeof(double) + extra_proj_bytes) <= budget->available() / 8)) ? 4 : 1;
        const size_t size = (levels == 2 ? max_b_batch * (l + 1) + 5 : 3) * n;
        if (terminal_workspace_.size < size) terminal_workspace_ = alloc(size);
        float* proj_slots_base = nullptr;
        if (leaf_boxes_.owner) {
            const size_t mw_planes = batch_signed.size() > 1 ? 2 : 0;
            const size_t proj_slots = levels == 2 ? max_b_batch : 1;
            const size_t proj_size = (mw_planes + proj_slots * (projection_panels + 1)) * ps;
            if (projection_workspace_f_.size < proj_size) projection_workspace_f_ = alloc_float(proj_size);
            proj_slots_base = projection_workspace_f_.data + mw_planes * ps;
        }
        double* values = terminal_workspace_.data;
        double* norms = values + n;
        double* operators = norms + n;
        double* maxI_buf = levels == 2 ? operators + n : nullptr;
        double* maxJ_buf = levels == 2 ? maxI_buf + n : nullptr;
        double* batch_norms_buf = levels == 2 ? maxJ_buf + n : nullptr;
        double* products_buf = levels == 2 ? batch_norms_buf + max_b_batch * n : nullptr;

        const auto cutoff = [&] {
            double c = capacity && result.candidates.size() == capacity ? std::max(alpha, result.candidates.front().score) : alpha;
            if (shared_cutoff) {
                const double s = shared_cutoff->load(std::memory_order_relaxed);
                if (s > c) c = s;
            }
            return c;
        };
        const auto raw_limit = [&](size_t q) {
            const double cut = cutoff();
            const double denom = (1 + rounding) * weights[k + q] / n;
            return (cut - slack) / denom - tiny;
        };
        const auto excluded = [&](double estimate, size_t q) {
            const double bound = (estimate + tiny) * (1 + rounding) * weights[k + q] / n + slack;
            if (!(bound < cutoff())) return false;
            result.omitted = std::max(result.omitted, bound);
            return true;
        };
        const bool need_deg1 = !highest_degree_only || k + 1 == options.degree;
        const bool implicit_lin = node.implicit_linear;
        const siglasso::Channel dx0_ch = implicit_lin ? channel(node.word[0]) : siglasso::Channel{};
        const double* max_I_ptr = nullptr, *max_J_ptr = nullptr;
        const hn::ScalableTag<double> tag;
        const hn::Rebind<float, decltype(tag)> ftag;
        const size_t lanes = hn::Lanes(tag);

        if (root_node) {
            const double root_n = std::sqrt(double(l) + tiny);
            const double root_op = std::sqrt(0.25 * double(l) + 0.5 * double(l) * double(l - 1) + tiny);
            for (size_t i = 0; i < n; ++i) {
                const double r = std::abs(residual.data[i]);
                if (need_deg1) norms[i] = r * root_n;
                if (levels == 2) { operators[i] = root_op; maxI_buf[i] = 1.; maxJ_buf[i] = 0.5; }
            }
            if (levels == 2) { max_I_ptr = maxI_buf; max_J_ptr = maxJ_buf; }
        } else if (node.term_stats.owner) {
            const double* nsq = node.term_stats.data;
            const double* osq = levels == 2 ? nsq + n : nullptr;
            if (levels == 2) { max_I_ptr = nsq + 2 * n; max_J_ptr = nsq + 3 * n; }
            const auto vtiny = hn::Set(tag, tiny);
            size_t i = 0;
            for (; i + lanes <= n; i += lanes) {
                const auto rv = hn::Abs(hn::LoadU(tag, residual.data + i));
                if (need_deg1) hn::StoreU(hn::Mul(rv, hn::Sqrt(hn::Add(hn::LoadU(tag, nsq + i), vtiny))), tag, norms + i);
                if (levels == 2) hn::StoreU(hn::Sqrt(hn::Add(hn::LoadU(tag, osq + i), vtiny)), tag, operators + i);
            }
            for (; i < n; ++i) {
                if (need_deg1) norms[i] = std::abs(residual.data[i]) * std::sqrt(nsq[i] + tiny);
                if (levels == 2) operators[i] = std::sqrt(osq[i] + tiny);
            }
        } else {
            if (need_deg1) std::fill_n(norms, n, 0.);
            if (levels == 2) { std::fill_n(operators, n, 0.); std::fill_n(maxI_buf, n, 0.); std::fill_n(maxJ_buf, n, 0.); max_I_ptr = maxI_buf; max_J_ptr = maxJ_buf; }
            for (size_t j = 0; j < l; ++j) {
                const double* integral = node.integrals.data + j * n;
                const double* linear = levels == 2 ? node.linear_integrals.data + j * n : nullptr;
                const double rem = static_cast<double>(l - j - 1);
                for (size_t i = 0; i < n; ++i) {
                    const double iv = integral[i];
                    if (need_deg1) norms[i] += iv * iv;
                    if (levels == 2) {
                        const double lv = linear[i], diag = iv - lv;
                        operators[i] += diag * diag + rem * iv * iv;
                        maxI_buf[i] = std::max(maxI_buf[i], std::abs(iv));
                        maxJ_buf[i] = std::max(maxJ_buf[i], std::abs(lv));
                    }
                }
            }
            for (size_t i = 0; i < n; ++i) {
                if (need_deg1) norms[i] = std::abs(residual.data[i]) * std::sqrt(norms[i] + tiny);
                if (levels == 2) operators[i] = std::sqrt(operators[i] + tiny);
            }
        }

        const float* first_norm = terminal_sample_norms_.data + norm_index(task.block) * n;
        const float* root_norm = terminal_sample_norms_.data + norm_index(0) * n;
        const float* root_tail = tail_l2_norms_.owner ? tail_l2_norms_.data + norm_index(0) * n : nullptr;
        if (levels == 2) {
            size_t i = 0;
            for (; i + lanes <= n; i += lanes)
                hn::StoreU(hn::Mul(hn::Mul(hn::Abs(hn::LoadU(tag, residual.data + i)), hn::LoadU(tag, operators + i)),
                    hn::PromoteTo(tag, hn::LoadU(ftag, first_norm + i))), tag, operators + i);
            for (; i < n; ++i) operators[i] = std::abs(residual.data[i]) * operators[i] * double(first_norm[i]);
        }

        const size_t n_ratios = batch_ratios.size();
        const double* ratio_ptrs[siglasso::max_response_batch];
        for (size_t t = 0; t < n_ratios; ++t) ratio_ptrs[t] = batch_ratios[t].data;
        const auto check_ratios_vec = [&](const double* vec, size_t q) {
            if (n_ratios < 2) return false;
            double dots[siglasso::max_response_batch];
            bound_dots_multi(vec, ratio_ptrs, n_ratios, n, dots);
            double maximum = 0.;
            const double cut = cutoff(), scale_q = (1 + rounding) * weights[k + q] / n;
            for (size_t t = 0; t < n_ratios; ++t) {
                const double cand = (dots[t] + tiny) * scale_q + slack;
                if (!std::isfinite(cand) || !(cand < target_cut(t, cut))) return false;
                maximum = std::max(maximum, dots[t]);
            }
            return target_scaled_cut_ ? true : excluded(maximum, q);
        };
        const auto individual = [&](const double* v, const float* channel_norm, size_t q) {
            if (n_ratios < 2) return false;
            mul_float_array(channel_norm, v, values, n);
            return check_ratios_vec(values, q);
        };
        const auto tail_pair_excluded = [&](const float* b_norm, const float* b_tail, size_t q) {
            if (!b_tail) return false;
            const double lim = raw_limit(q);
            double sum = 0.;
            auto acc = hn::Zero(tag);
            size_t i = 0;
            for (; i + lanes <= n; i += lanes) {
                const auto rv = hn::Abs(hn::LoadU(tag, residual.data + i));
                const auto fnrm = hn::PromoteTo(tag, hn::LoadU(ftag, first_norm + i));
                const auto bnrm = hn::PromoteTo(tag, hn::LoadU(ftag, b_norm + i));
                const auto btl = hn::PromoteTo(tag, hn::LoadU(ftag, b_tail + i));
                const auto frob = hn::Mul(hn::LoadU(tag, operators + i), bnrm);
                const auto tb = hn::Mul(hn::Mul(rv, fnrm),
                    hn::MulAdd(hn::LoadU(tag, max_I_ptr + i), btl, hn::Mul(hn::LoadU(tag, max_J_ptr + i), bnrm)));
                const auto mv = hn::Min(frob, tb);
                if (n_ratios >= 2) hn::StoreU(mv, tag, values + i);
                acc = hn::Add(acc, mv);
            }
            sum = hn::ReduceSum(tag, acc);
            for (; i < n; ++i) {
                const double bnrm = double(b_norm[i]);
                const double frob = operators[i] * bnrm;
                const double tb = std::abs(residual.data[i]) * double(first_norm[i]) * (max_I_ptr[i] * double(b_tail[i]) + max_J_ptr[i] * bnrm);
                const double mv = std::min(frob, tb);
                if (n_ratios >= 2) values[i] = mv;
                sum += mv;
            }
            if (sum < lim && excluded(sum, q)) return true;
            return n_ratios >= 2 ? check_ratios_vec(values, q) : false;
        };

        bool skip_pairs = false;
        if (levels == 2) {
            const bool has_tail = root_tail != nullptr;
            if (excluded(bound_dot_cutoff(root_norm, operators, n, raw_limit(2)), 2) ||
                (!has_tail && individual(operators, root_norm, 2)) ||
                (has_tail && tail_pair_excluded(root_norm, root_tail, 2))) {
                if (!need_deg1) { ++stats.terminal_pruned; return; }
                skip_pairs = true;
            }
        }

        const auto grouped_norm = [&](const double* v) {
            std::array<double, sample_groups> gn{};
            for (size_t g = 0; g < sample_groups; ++g) {
                const size_t first = n * g / sample_groups, end = n * (g + 1) / sample_groups;
                gn[g] = std::sqrt(bound_dot(v + first, v + first, end - first) + tiny);
            }
            return gn;
        };
        const auto coarse = [&](const auto& group, size_t a) {
            double sum = 0.;
            for (size_t g = 0; g < sample_groups; ++g) sum += group[g] * channel_group_norms_.data[a * sample_groups + g];
            return sum;
        };

        siglasso::Word word = node.word; word.push_back(0);
        const double single_err_pad = !visit_column
            ? ((64. * (n + 1) * std::numeric_limits<double>::epsilon()) * 2. * (residual_mass_ / n) + std::numeric_limits<double>::min())
            : 0.;

        const auto screened_channels = [&](size_t first, size_t end, size_t block, const auto& group,
                size_t q, auto&& refine, auto&& visit_range) {
            if (end <= first + 3) { visit_range(first, end); return; }
            while (block < alphabet.size()) {
                const auto [lo, hi] = alphabet[block];
                if (lo >= end) break;
                const size_t span = hi - lo;
                if (hi <= first) { block += 2 * span - 1; continue; }
                if (span >= 4) {
                    const auto index = norm_index(block);
                    const double cval = coarse(group, index);
                    if (excluded(cval, q) || refine(index, cval)) {
                        block += 2 * span - 1; continue;
                    }
                }
                if (span <= 3) { visit_range(std::max(first, lo), std::min(end, hi)); block += 2 * span - 1; }
                else ++block;
            }
        };

        const bool leaf_has_proj = leaf_boxes_.owner && l >= 6;
        const auto materialize_col = [&](size_t a_idx, const double* factors) -> const double* {
            if (!factors && endpoints_cache_.owner) return endpoints_cache_.data + a_idx * n;
            if (use_tiled) contract_terminal_tiled(a_idx, factors, values);
            else contract_terminal(channel(a_idx), factors, values);
            return values;
        };
        const auto check_single_hit = [&](size_t a_idx, const double* factors, double fast_dot, size_t q) {
            const double score_factor = weights[k + q] / n;
            word[k] = a_idx;
            const double upper = siglasso::guard(std::abs(fast_dot) * score_factor + single_err_pad);
            const double cut_now = capacity ? cutoff() : alpha;
            if (std::isfinite(upper) && (capacity ? (upper < cut_now) : (upper <= alpha))) {
                result.omitted = std::max(result.omitted, upper);
                return;
            }
            const double* col_ptr = materialize_col(a_idx, factors);
            const double score = siglasso::finite(std::abs(dot(col_ptr, residual.data, n)) * score_factor);
            result.omitted = std::max(result.omitted, siglasso::guard(score));
            if (score > alpha && siglasso::shortlist(result.candidates, capacity, word, score, [&] {
                auto column = alloc(n); copy(col_ptr, column.data, n); return column;
            })) {
                ++stats.constructed;
                if (shared_cutoff && capacity && result.candidates.size() == capacity) {
                    const double fl = result.candidates.front().score;
                    double cur = shared_cutoff->load(std::memory_order_relaxed);
                    while (fl > cur && !shared_cutoff->compare_exchange_weak(cur, fl, std::memory_order_relaxed)) {}
                }
            }
        };

        const auto check_multi_hit = [&](size_t a_idx, const double* factors, const double* dots_t, size_t q) {
            const double score_factor = weights[k + q] / n;
            for (size_t t = 0; t < batch_leaf_count_; ++t) {
                const double dval = dots_t[t];
                if (!std::isfinite(dval) || std::abs(dval) * score_factor + batch_leaf_allow_[t] >= leaf_pen(t)) {
                    word[k] = a_idx;
                    visit_column(word, materialize_col(a_idx, factors));
                    return;
                }
            }
        };

        const auto screen_a = [&](size_t q, const double* factors, const double* norm_vec, const float* pre_proj, auto&& on_survive) {
            if (excluded(bound_dot_cutoff(first_norm, norm_vec, n, raw_limit(q)), q) || individual(norm_vec, first_norm, q)) return;
            const auto group = grouped_norm(norm_vec);
            const float* proj_ptr = pre_proj;
            size_t hot_target = 0;
            const auto projection = [&](size_t index, double coarse_val) {
                if (!leaf_boxes_.owner || (index < d && l < 6)) return false;
                if (!proj_ptr) { project_terminal(factors, use_tiled, rounding, tiny, proj_slots_base); proj_ptr = proj_slots_base; }
                const double cut_now = cutoff(), scale_q = (1 + rounding) * weights[k + q] / n;
                double maximum = 0.;
                if (!projected_radii_check(index, proj_ptr, coarse_val, std::max<size_t>(1, batch_signed.size()), scale_q, slack, tiny, cut_now, maximum, hot_target))
                    return false;
                return target_scaled_cut_ ? true : excluded(maximum, q);
            };
            screened_channels(task.low, task.high, task.block, group, q, projection, [&](size_t low, size_t high) {
                for (size_t a = low; a < high; ++a) {
                    word[k] = a;
                    const double cval = coarse(group, a);
                    if (excluded(cval, q) || (!active.empty() && active.count(word)) ||
                        excluded(bound_dot_cutoff(terminal_sample_norms_.data + a * n, norm_vec, n, raw_limit(q)), q) ||
                        (!leaf_has_proj && individual(norm_vec, terminal_sample_norms_.data + a * n, q)) ||
                        projection(a, cval)) continue;
                    on_survive(a);
                }
            });
        };

        // Evaluate NB factors (NB in {1, 2, 3, 4}) against a list of surviving a-channels.
        const auto eval_batch = [&]<size_t NB>(size_t q, const size_t* b_ids_p, const double* const* fac_p, const std::vector<size_t>& a_list) {
            if (a_list.empty()) return;
            const size_t cnt_total = a_list.size();
            stats.terminal_correlations += NB * cnt_total;
            stats.evaluated += NB * cnt_total;
            if (NB == 1 && !fac_p[0] && endpoints_cache_.owner) {
                for (size_t a : a_list) {
                    const double* ep = endpoints_cache_.data + a * n;
                    if (!visit_column) check_single_hit(a, nullptr, bound_dot(ep, residual.data, n), q);
                    else if (batch_leaf_count_ > 0) {
                        double d1[siglasso::max_response_batch];
                        bound_dots_multi(ep, batch_leaf_res_, batch_leaf_count_, n, d1);
                        check_multi_hit(a, nullptr, d1, q);
                    } else { word[k] = a; visit_column(word, ep); }
                }
                return;
            }
            if (use_tiled) {
                const double* f_arr[NB];
                for (size_t r = 0; r < NB; ++r) f_arr[r] = fac_p[r];
                const double* r1[1]{residual.data};
                const bool single_mode = !visit_column;
                const bool multi_mode = visit_column && batch_leaf_count_ > 0;
                const double* const* rptrs = single_mode ? r1 : batch_leaf_res_;
                const size_t nt = single_mode ? 1 : batch_leaf_count_;
                if (single_mode || multi_mode) {
                    double dots[NB * 8 * siglasso::max_response_batch];
                    for (size_t u0 = 0; u0 < cnt_total; u0 += 8) {
                        const size_t cnt = std::min<size_t>(8, cnt_total - u0);
                        if (single_mode) contract_tiled_batch<NB, true>(a_list.data() + u0, cnt, f_arr, rptrs, 1, dots);
                        else contract_tiled_batch<NB, false>(a_list.data() + u0, cnt, f_arr, rptrs, nt, dots);
                        for (size_t r = 0; r < NB; ++r) {
                            if (b_ids_p) word[k + 1] = b_ids_p[r];
                            for (size_t u = 0; u < cnt; ++u) {
                                const size_t a = a_list[u0 + u];
                                if (single_mode) check_single_hit(a, f_arr[r], dots[r * cnt + u], q);
                                else check_multi_hit(a, f_arr[r], dots + (r * cnt + u) * nt, q);
                            }
                        }
                    }
                    return;
                }
                for (size_t r = 0; r < NB; ++r) {
                    if (b_ids_p) word[k + 1] = b_ids_p[r];
                    for (size_t a : a_list) {
                        word[k] = a;
                        contract_terminal_tiled(a, f_arr[r], values);
                        visit_column(word, values);
                    }
                }
                return;
            }
            // Fallback when inc_tiled_ is unavailable (cold channels / tight memory_limit / n < lanes).
            for (size_t r = 0; r < NB; ++r) {
                if (b_ids_p) word[k + 1] = b_ids_p[r];
                for (size_t a : a_list) {
                    contract_terminal(channel(a), fac_p[r], values);
                    if (!visit_column) check_single_hit(a, fac_p[r], bound_dot(values, residual.data, n), q);
                    else if (batch_leaf_count_ > 0) {
                        double d1[siglasso::max_response_batch];
                        bound_dots_multi(values, batch_leaf_res_, batch_leaf_count_, n, d1);
                        check_multi_hit(a, fac_p[r], d1, q);
                    } else { word[k] = a; visit_column(word, values); }
                }
            }
        };

        if (need_deg1) {
            common_a_.clear();
            const double* f1 = root_node ? nullptr : node.integrals.data;
            screen_a(1, f1, norms, nullptr, [&](size_t a) { common_a_.push_back(a); });
            eval_batch.template operator()<1>(1, nullptr, &f1, common_a_);
        }

        if (levels == 2 && !skip_pairs) {
            word.push_back(0);
            const auto group = grouped_norm(operators);
            const bool use_tail = tail_l2_norms_.owner != nullptr;
            const auto block_tail_refine = [&](size_t index, double) {
                return use_tail && tail_pair_excluded(terminal_sample_norms_.data + index * n, tail_l2_norms_.data + index * n, 2);
            };
            size_t b_ids[4];
            const double* b_prods[4];
            const double* b_norms[4];
            const float* b_projs[4]{};
            size_t nb = 0;

            const auto flush_b_batch = [&] {
                if (!nb) return;
                if (nb == 1) {
                    word[k + 1] = b_ids[0];
                    common_a_.clear();
                    screen_a(2, b_prods[0], b_norms[0], b_projs[0], [&](size_t a) { common_a_.push_back(a); });
                    eval_batch.template operator()<1>(2, b_ids, b_prods, common_a_);
                    nb = 0;
                    return;
                }
                if (a_mask_.size() < d) a_mask_.resize(d);
                std::fill_n(a_mask_.data() + task.low, task.high - task.low, uint8_t{0});
                for (size_t r = 0; r < nb; ++r) {
                    word[k + 1] = b_ids[r];
                    const uint8_t bit = static_cast<uint8_t>(1u << r);
                    screen_a(2, b_prods[r], b_norms[r], b_projs[r], [&](size_t a) { a_mask_[a] |= bit; });
                }
                const uint8_t full = static_cast<uint8_t>((1u << nb) - 1);
                common_a_.clear(); pair01_a_.clear(); pair23_a_.clear();
                for (size_t r = 0; r < nb; ++r) extra_a_[r].clear();
                for (size_t a = task.low; a < task.high; ++a) {
                    const uint8_t msk = a_mask_[a];
                    if (!msk) continue;
                    if (msk == full) common_a_.push_back(a);
                    else if (nb >= 3 && (msk & 3u) == 3u) {
                        pair01_a_.push_back(a);
                        if (msk & 4u) extra_a_[2].push_back(a);
                        if (msk & 8u) extra_a_[3].push_back(a);
                    } else if (nb == 4 && (msk & 12u) == 12u) {
                        pair23_a_.push_back(a);
                        if (msk & 1u) extra_a_[0].push_back(a);
                        if (msk & 2u) extra_a_[1].push_back(a);
                    } else {
                        for (size_t r = 0; r < nb; ++r) if (msk & (1u << r)) extra_a_[r].push_back(a);
                    }
                }
                if (!common_a_.empty()) {
                    if (nb == 2) eval_batch.template operator()<2>(2, b_ids, b_prods, common_a_);
                    else if (nb == 3) eval_batch.template operator()<3>(2, b_ids, b_prods, common_a_);
                    else eval_batch.template operator()<4>(2, b_ids, b_prods, common_a_);
                }
                if (!pair01_a_.empty()) eval_batch.template operator()<2>(2, b_ids, b_prods, pair01_a_);
                if (!pair23_a_.empty()) eval_batch.template operator()<2>(2, b_ids + 2, b_prods + 2, pair23_a_);
                for (size_t r = 0; r < nb; ++r)
                    if (!extra_a_[r].empty()) eval_batch.template operator()<1>(2, b_ids + r, b_prods + r, extra_a_[r]);
                nb = 0;
            };

            size_t p_first[projection_panels], p_end[projection_panels];
            double p_inv[projection_panels];
            for (size_t p = 0; p < projection_panels; ++p) {
                p_first[p] = p * l / projection_panels;
                p_end[p] = (p + 1) * l / projection_panels;
                p_inv[p] = p_end[p] > p_first[p] ? 1. / static_cast<double>(p_end[p] - p_first[p]) : 0.;
            }
            const auto second_letters = [&](size_t low, size_t high) {
                const auto vhalf = hn::Set(tag, 0.5), v12th = hn::Set(tag, 1. / 12.), vtiny = hn::Set(tag, tiny);
                const auto vround = hn::Set(tag, rounding), vzero = hn::Zero(tag), vone = hn::Set(tag, 1.);
                const auto vup_mul = hn::Set(tag, 1.0 + 1.5e-7), vup_add = hn::Set(tag, 1e-37);
                const auto to_up_f = [&](auto v) { return hn::DemoteTo(ftag, hn::MulAdd(v, vup_mul, vup_add)); };
                const size_t tw = lanes, n_tiles = n / tw, n_vec = n_tiles * tw;
                const size_t tile_stride = d * l * tw;
                const size_t dx0_ch_off = implicit_lin ? node.word[0] * l * tw : 0;
                const bool fuse_proj = use_tiled && leaf_boxes_.owner != nullptr;
                for (size_t b = low; b < high; ++b) {
                    if (excluded(coarse(group, b), 2)) continue;
                    if (excluded(bound_dot_cutoff(terminal_sample_norms_.data + b * n, operators, n, raw_limit(2)), 2)) continue;
                    if (use_tail) {
                        if (tail_pair_excluded(terminal_sample_norms_.data + b * n, tail_l2_norms_.data + b * n, 2)) continue;
                    } else if (individual(operators, terminal_sample_norms_.data + b * n, 2)) continue;
                    double* prod_b = products_buf + nb * l * n;
                    double* norm_b = batch_norms_buf + nb * n;
                    float* proj_b = fuse_proj ? (proj_slots_base + nb * (projection_panels + 1) * ps) : nullptr;
                    if (use_tiled) {
                        const double* inc_base = inc_tiled_.data;
                        const auto run_tiled = [&](auto do_proj_tag) {
                            constexpr bool do_proj = decltype(do_proj_tag)::value;
                            for (size_t t4 = 0; t4 < n_tiles; ++t4) {
                                const size_t i0 = t4 * tw;
                                const double* step_t = inc_base + t4 * tile_stride + b * l * tw;
                                const double* iv_t = root_node ? nullptr : node.integrals.data + t4 * l * tw;
                                const double* d0_t = implicit_lin ? (inc_base + t4 * tile_stride + dx0_ch_off) : nullptr;
                                const double* lv_t = (!root_node && !implicit_lin) ? (node.linear_integrals.data + t4 * l * tw) : nullptr;
                                double* prod_t = prod_b + t4 * l * tw;
                                auto tv = hn::Zero(tag), nv = hn::Zero(tag), proj_v = hn::Zero(tag);
                                for (size_t p = projection_panels; p-- > 0;) {
                                    auto sp = hn::Zero(tag);
                                    if (!root_node && !implicit_lin) {
                                        for (size_t j = p_end[p]; j-- > p_first[p];) {
                                            const size_t off = j * tw;
                                            const auto st = hn::LoadU(tag, step_t + off);
                                            const auto iv = hn::LoadU(tag, iv_t + off);
                                            const auto lv = hn::LoadU(tag, lv_t + off);
                                            tv = hn::Add(tv, st);
                                            const auto hv = hn::NegMulAdd(lv, st, hn::Mul(iv, tv));
                                            hn::StoreU(hv, tag, prod_t + off);
                                            nv = hn::MulAdd(hv, hv, nv);
                                            if constexpr (do_proj) sp = hn::Add(sp, hv);
                                        }
                                    } else {
                                        for (size_t j = p_end[p]; j-- > p_first[p];) {
                                            const size_t off = j * tw;
                                            const auto st = hn::LoadU(tag, step_t + off);
                                            const auto iv = root_node ? vone : hn::LoadU(tag, iv_t + off);
                                            const auto lv = root_node ? vhalf : hn::MulAdd(v12th, hn::LoadU(tag, d0_t + off), hn::Mul(vhalf, iv));
                                            tv = hn::Add(tv, st);
                                            const auto hv = hn::NegMulAdd(lv, st, hn::Mul(iv, tv));
                                            hn::StoreU(hv, tag, prod_t + off);
                                            nv = hn::MulAdd(hv, hv, nv);
                                            if constexpr (do_proj) sp = hn::Add(sp, hv);
                                        }
                                    }
                                    if constexpr (do_proj) {
                                        hn::StoreU(hn::DemoteTo(ftag, sp), ftag, proj_b + p * ps + i0);
                                        proj_v = hn::MulAdd(hn::Mul(sp, sp), hn::Set(tag, p_inv[p]), proj_v);
                                    }
                                }
                                hn::StoreU(hn::Mul(hn::Abs(hn::LoadU(tag, residual.data + i0)), hn::Sqrt(hn::Add(nv, vtiny))), tag, norm_b + i0);
                                if constexpr (do_proj) {
                                    const auto perp = hn::Sqrt(hn::Add(hn::Add(hn::Max(vzero, hn::Sub(nv, proj_v)), hn::Mul(vround, nv)), vtiny));
                                    hn::StoreU(to_up_f(perp), ftag, proj_b + projection_panels * ps + i0);
                                }
                            }
                        };
                        if (fuse_proj) run_tiled(std::true_type{});
                        else run_tiled(std::false_type{});
                        if (n_vec < n) {
                            const auto dx = channel(b);
                            for (size_t i = n_vec; i < n; ++i) {
                                const size_t tail_off = n_vec * l + (i - n_vec) * l;
                                double tv = 0., nv = 0., proj_s = 0.;
                                for (size_t p = projection_panels; p-- > 0;) {
                                    double sp = 0.;
                                    for (size_t j = p_end[p]; j-- > p_first[p];) {
                                        const double st = dx.values.data[j * n + i];
                                        const double iv = root_node ? 1. : node.integrals.data[tail_off + j];
                                        const double lv = root_node ? 0.5
                                            : (implicit_lin ? (0.5 * iv + (1. / 12.) * dx0_ch.values.data[j * n + i])
                                                            : node.linear_integrals.data[tail_off + j]);
                                        tv += st;
                                        const double hv = iv * tv - lv * st;
                                        prod_b[tail_off + j] = hv;
                                        nv += hv * hv;
                                        if (fuse_proj) sp += hv;
                                    }
                                    if (fuse_proj) { proj_b[p * ps + i] = static_cast<float>(sp); proj_s += sp * sp * p_inv[p]; }
                                }
                                norm_b[i] = std::abs(residual.data[i]) * std::sqrt(nv + tiny);
                                if (fuse_proj)
                                    proj_b[projection_panels * ps + i] = upper_float(std::sqrt(std::max(0., nv - proj_s) + rounding * nv + tiny));
                            }
                        }
                    } else {
                        const auto dx = channel(b);
                        for (size_t i = 0; i < n; ++i) {
                            double tv = 0., nv = 0.;
                            for (size_t j = l; j-- > 0;) {
                                const double st = dx.values.data[j * n + i];
                                const double iv = root_node ? 1. : node.integrals.data[j * n + i];
                                const double lv = root_node ? 0.5
                                    : (implicit_lin ? (0.5 * iv + (1. / 12.) * dx0_ch.values.data[j * n + i])
                                                    : node.linear_integrals.data[j * n + i]);
                                tv += st;
                                const double hv = iv * tv - lv * st;
                                prod_b[j * n + i] = hv;
                                nv += hv * hv;
                            }
                            norm_b[i] = std::abs(residual.data[i]) * std::sqrt(nv + tiny);
                        }
                    }
                    if (excluded(bound_dot_cutoff(first_norm, norm_b, n, raw_limit(2)), 2) || individual(norm_b, first_norm, 2)) continue;
                    b_ids[nb] = b; b_prods[nb] = prod_b; b_norms[nb] = norm_b; b_projs[nb] = proj_b;
                    if (++nb == max_b_batch) flush_b_batch();
                }
            };
            screened_channels(0, d, 0, group, 2, block_tail_refine, second_letters);
            flush_b_batch();
        }
        if (correlations_before == stats.terminal_correlations) ++stats.terminal_pruned;
    }

    double bound(const siglasso::Probe& task, const siglasso::Array& residual, double threshold) override {
        if (options.length <= 1) return 0.;
        const size_t n = options.samples, k = task.node->word.size();
        const size_t first = highest_degree_only ? options.degree - k - 1 : 0;
        const size_t levels = (proposal_degree ? proposal_degree : options.degree) - k;
        const size_t n_panels = panels();
        const size_t n_planes = n_panels ? task.node->moments.size / (n_panels * n) : 0;
        const double slack = siglasso::terminal_roundoff(options.degree, n, options.length - 1) * residual_mass_ / n;
        double best = 0.;
        for (size_t q = first; q < levels; ++q) {
            const size_t plane = (n_planes == 1) ? 0 : q;
            const float* ml2 = task.node->moment_l2.owner ? task.node->moment_l2.at(plane * n) : nullptr;
            const double raw = compact_bound(task.block, task.node->moments.at(plane * n_panels * n), ml2, residual, slack, threshold);
            const double total = raw < 0. ? 0. : raw + slack;
            best = std::max(best, siglasso::finite(total));
            if (best >= threshold) break;
        }
        return best;
    }

    void child_basis(const siglasso::Node& parent, size_t j, double* integral, double* linear) {
        const size_t n = options.samples, k = parent.word.size();
        const double* start = prefix_start(parent, j);
        const double* ttj = parent.tt_state.data + j * k * n;
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        const auto vhalf = hn::Set(tag, 0.5), vthird = hn::Set(tag, 1. / 3.);
        size_t i = 0;
        for (; i + lanes <= n; i += lanes) {
            const auto s0 = hn::LoadU(tag, start + i);
            auto iv = hn::Mul(s0, vhalf), lv = hn::Mul(s0, vthird);
            for (size_t a = 1; a <= k; ++a) {
                const double scale = 1. / weights[a + 1];
                const auto fv = hn::LoadU(tag, ttj + (a - 1) * n + i);
                iv = hn::MulAdd(hn::Set(tag, scale / (a + 2)), fv, iv);
                if (linear) lv = hn::MulAdd(hn::Set(tag, scale / (a + 3)), fv, lv);
            }
            hn::StoreU(iv, tag, integral + i);
            if (linear) hn::StoreU(lv, tag, linear + i);
        }
        for (; i < n; ++i) {
            double iv = start[i] * .5, lv = linear ? start[i] / 3. : 0.;
            for (size_t a = 1; a <= k; ++a) {
                const double scale = 1. / weights[a + 1], fv = ttj[(a - 1) * n + i];
                iv += (scale / (a + 2)) * fv;
                if (linear) lv += (scale / (a + 3)) * fv;
            }
            integral[i] = iv;
            if (linear) linear[i] = lv;
        }
    }

    siglasso::NodePtr terminal_child(const siglasso::Probe& task) override {
        const size_t n = options.samples, l = options.length - 1, d = options.dimension;
        const auto& parent = *task.node;
        const size_t k = parent.word.size(), letter = task.low;
        if (!terminal_node_ || terminal_node_.use_count() != 1) terminal_node_ = std::make_shared<siglasso::Node>();
        auto child = terminal_node_;
        child->word = parent.word; child->word.push_back(letter);
        child->coefficients = {}; child->tt_state = {}; child->moments = {}; child->moment_l2 = {};
        if (!child->metadata) child->metadata = account(512 + options.degree * 64);
        const bool two = (proposal_degree ? proposal_degree : options.degree) - k - 1 == 2;
        const bool implicit_lin = two && k == 0;
        child->implicit_linear = implicit_lin;
        child->tiled_integrals = false;
        const size_t stats_n = two ? 4 * n : n;
        const size_t lin_n = (two && !implicit_lin) ? n * l : 0;
        const size_t slab_size = n + n * l + lin_n + stats_n;
        if (terminal_child_storage_.size < slab_size || terminal_child_storage_.owner.use_count() != 1)
            terminal_child_storage_ = alloc(slab_size);
        auto& slab = terminal_child_storage_;
        child->values = {slab.data, n, slab.owner};
        child->integrals = {slab.data + n, n * l, slab.owner};
        child->linear_integrals = lin_n ? siglasso::Array{slab.data + n + n * l, n * l, slab.owner} : siglasso::Array{};
        child->term_stats = {slab.data + n + n * l + lin_n, stats_n, slab.owner};
        double* nsq = child->term_stats.data;
        double* osq = two ? nsq + n : nullptr;
        double* maxI = two ? nsq + 2 * n : nullptr;
        double* maxJ = two ? nsq + 3 * n : nullptr;
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        const auto vhalf = hn::Set(tag, 0.5), vthird = hn::Set(tag, 1. / 3.);
        const bool parent_root = (k == 0);
        const size_t basis_planes = (two ? 2 : 1) + (inc_tiled_.owner ? 1 : 0);
        const size_t basis_size = basis_planes * n * l;
        const bool reuse_basis = !parent_root && l > 0 &&
            (!options.memory_limit || (options.degree >= 4 && basis_size * sizeof(double) <= budget->available() / 8));
        if (reuse_basis && (terminal_parent_.lock() != task.node || terminal_basis_.size != basis_size)) {
            if (terminal_basis_.size != basis_size) terminal_basis_ = alloc(basis_size);
            if (inc_tiled_.owner) {
                const size_t tw = lanes, n_tiles = n / tw, n_vec = n_tiles * tw;
                std::vector<double> tmp_row((two ? 2 : 1) * n);
                double* bI_tiled = terminal_basis_.data;
                double* pI_tiled = bI_tiled + n * l;
                double* bJ_tiled = two ? pI_tiled + n * l : nullptr;
                for (size_t j = 0; j < l; ++j) {
                    child_basis(parent, j, tmp_row.data(), two ? tmp_row.data() + n : nullptr);
                    const double* bI_src = tmp_row.data();
                    const double* pI_src = parent.integrals.data + j * n;
                    const double* bJ_src = two ? tmp_row.data() + n : nullptr;
                    for (size_t t4 = 0; t4 < n_tiles; ++t4) {
                        std::memcpy(bI_tiled + (t4 * l + j) * tw, bI_src + t4 * tw, tw * sizeof(double));
                        std::memcpy(pI_tiled + (t4 * l + j) * tw, pI_src + t4 * tw, tw * sizeof(double));
                        if (bJ_tiled) std::memcpy(bJ_tiled + (t4 * l + j) * tw, bJ_src + t4 * tw, tw * sizeof(double));
                    }
                    for (size_t i = n_vec; i < n; ++i) {
                        const size_t toff = n_vec * l + (i - n_vec) * l + j;
                        bI_tiled[toff] = bI_src[i]; pI_tiled[toff] = pI_src[i];
                        if (bJ_tiled) bJ_tiled[toff] = bJ_src[i];
                    }
                }
            } else {
                for (size_t j = 0; j < l; ++j) {
                    double* bI = terminal_basis_.data + j * n;
                    child_basis(parent, j, bI, two ? bI + n * l : nullptr);
                }
            }
            terminal_parent_ = task.node;
        }
        // Fast tiled path: [t4][j][tw] layout keeps all 5 accumulators in YMM registers with zero 4KB aliasing.
        if (inc_tiled_.owner && (reuse_basis || parent_root)) {
            child->tiled_integrals = true;
            const size_t tw = lanes, n_tiles = n / tw, n_vec = n_tiles * tw;
            const double* inc_base = inc_tiled_.data;
            const size_t tile_stride = d * l * tw;
            const double* bI_base = reuse_basis ? terminal_basis_.data : nullptr;
            const double* pI_base = reuse_basis ? (terminal_basis_.data + n * l) : nullptr;
            const double* bJ_base = (reuse_basis && two) ? (terminal_basis_.data + 2 * n * l) : nullptr;
            for (size_t t4 = 0; t4 < n_tiles; ++t4) {
                const size_t i0 = t4 * tw;
                const double* dx_t = inc_base + t4 * tile_stride + letter * l * tw;
                const double* bI_t = bI_base ? bI_base + t4 * l * tw : nullptr;
                const double* pI_t = pI_base ? pI_base + t4 * l * tw : nullptr;
                const double* bJ_t = bJ_base ? bJ_base + t4 * l * tw : nullptr;
                double* I_t = child->integrals.data + t4 * l * tw;
                double* J_t = lin_n ? child->linear_integrals.data + t4 * l * tw : nullptr;
                auto cv = hn::Zero(tag), ns = cv, os = cv, mI = cv, mJ = cv;
                for (size_t j = 0; j < l; ++j) {
                    const size_t off = j * tw;
                    const auto dv = hn::LoadU(tag, dx_t + off);
                    const auto i_out = hn::MulAdd(dv, bI_t ? hn::LoadU(tag, bI_t + off) : vhalf, cv);
                    hn::StoreU(i_out, tag, I_t + off);
                    const auto i2 = hn::Mul(i_out, i_out);
                    ns = hn::Add(ns, i2);
                    if (two) {
                        const auto j_out = hn::MulAdd(dv, bJ_t ? hn::LoadU(tag, bJ_t + off) : vthird, hn::Mul(vhalf, cv));
                        if (J_t) hn::StoreU(j_out, tag, J_t + off);
                        const auto diag = hn::Sub(i_out, j_out);
                        os = hn::Add(os, hn::MulAdd(hn::Set(tag, static_cast<double>(l - j - 1)), i2, hn::Mul(diag, diag)));
                        mI = hn::Max(mI, hn::Abs(i_out));
                        mJ = hn::Max(mJ, hn::Abs(j_out));
                    }
                    cv = pI_t ? hn::MulAdd(dv, hn::LoadU(tag, pI_t + off), cv) : hn::Add(cv, dv);
                }
                hn::StoreU(cv, tag, child->values.data + i0);
                hn::StoreU(ns, tag, nsq + i0);
                if (two) { hn::StoreU(os, tag, osq + i0); hn::StoreU(mI, tag, maxI + i0); hn::StoreU(mJ, tag, maxJ + i0); }
            }
            if (n_vec < n) {
                const auto steps = channel(letter);
                for (size_t i = n_vec; i < n; ++i) {
                    const size_t tail_off = n_vec * l + (i - n_vec) * l;
                    double cv = 0., ns = 0., os = 0., mI = 0., mJ = 0.;
                    for (size_t j = 0; j < l; ++j) {
                        const double dv = steps.values.data[j * n + i];
                        const double i_out = cv + dv * (bI_base ? bI_base[tail_off + j] : 0.5);
                        child->integrals.data[tail_off + j] = i_out;
                        const double i2 = i_out * i_out;
                        ns += i2;
                        if (two) {
                            const double j_out = 0.5 * cv + dv * (bJ_base ? bJ_base[tail_off + j] : 1. / 3.);
                            if (lin_n) child->linear_integrals.data[tail_off + j] = j_out;
                            const double diag = i_out - j_out;
                            os += diag * diag + static_cast<double>(l - j - 1) * i2;
                            mI = std::max(mI, std::abs(i_out));
                            mJ = std::max(mJ, std::abs(j_out));
                        }
                        cv += pI_base ? dv * pI_base[tail_off + j] : dv;
                    }
                    child->values.data[i] = cv; nsq[i] = ns;
                    if (two) { osq[i] = os; maxI[i] = mI; maxJ[i] = mJ; }
                }
            }
            return child;
        }
        // Untiled fallback (only for n < lanes, d == 1, or tight memory_limit).
        fill(child->values, 0.);
        std::fill_n(nsq, stats_n, 0.);
        const auto steps = channel(letter);
        siglasso::Array tmp_basis;
        if (!reuse_basis && !parent_root) tmp_basis = alloc((two ? 2 : 1) * n);
        for (size_t j = 0; j < l; ++j) {
            if (!reuse_basis && !parent_root) child_basis(parent, j, tmp_basis.data, two ? tmp_basis.data + n : nullptr);
            const double* dx = steps.values.data + j * n;
            const double* bI = parent_root ? nullptr : (reuse_basis ? terminal_basis_.data + j * n : tmp_basis.data);
            const double* bJ = (!parent_root && two) ? (reuse_basis ? terminal_basis_.data + (l + j) * n : tmp_basis.data + n) : nullptr;
            const double* pint = parent_root ? nullptr : parent.integrals.data + j * n;
            double* I = child->integrals.data + j * n;
            double* J = lin_n ? child->linear_integrals.data + j * n : nullptr;
            const double rem = static_cast<double>(l - j - 1);
            for (size_t m = 0; m < n; ++m) {
                const double dv = dx[m], cv = child->values.data[m];
                const double i_out = cv + dv * (bI ? bI[m] : 0.5);
                I[m] = i_out;
                child->values.data[m] = cv + (pint ? dv * pint[m] : dv);
                const double i2 = i_out * i_out;
                nsq[m] += i2;
                if (two) {
                    const double j_out = 0.5 * cv + dv * (bJ ? bJ[m] : 1. / 3.);
                    if (J) J[m] = j_out;
                    const double diag = i_out - j_out;
                    osq[m] += diag * diag + rem * i2;
                    maxI[m] = std::max(maxI[m], std::abs(i_out));
                    maxJ[m] = std::max(maxJ[m], std::abs(j_out));
                }
            }
        }
        return child;
    }

    // Sequential j-outer / i-inner prediction_child (zero 4KB aliasing, val kept in YMM across a=0..h-1).
    siglasso::NodePtr prediction_child(const siglasso::NodePtr& parent, size_t letter, bool extendible) override {
        const size_t n = options.samples, l = options.length - 1, h = parent->word.size() + 1;
        auto node = std::make_shared<siglasso::Node>();
        node->word = parent->word; node->word.push_back(letter);
        node->metadata = account(512 + h * 64);
        node->values = alloc(n); fill(node->values, 0.);
        if (extendible) node->coefficients = alloc(siglasso::multiply(h + 1, l * n));
        const auto steps = channel(letter);
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        const double inv_h = 1. / static_cast<double>(h);
        const auto vinv = hn::Set(tag, inv_h);
        const double* pcoef = parent->coefficients.data;
        double* out_val = node->values.data;
        double* out_coef = extendible ? node->coefficients.data : nullptr;
        const auto run_step = [&](auto ext_tag, auto has_p_tag) {
            constexpr bool ext = decltype(ext_tag)::value;
            constexpr bool has_p = decltype(has_p_tag)::value;
            for (size_t j = 0; j < l; ++j) {
                const double* dx = steps.values.data + j * n;
                const double* pbase = has_p ? pcoef + j * h * n : nullptr;
                double* obase = ext ? out_coef + j * (h + 1) * n : nullptr;
                size_t i = 0;
                for (; i + lanes <= n; i += lanes) {
                    auto val = hn::LoadU(tag, out_val + i);
                    const auto step = hn::Mul(hn::LoadU(tag, dx + i), vinv);
                    if constexpr (ext) hn::StoreU(val, tag, obase + i);
                    for (size_t a = 0; a < h; ++a) {
                        val = has_p ? hn::MulAdd(step, hn::LoadU(tag, pbase + a * n + i), val) : hn::Add(val, step);
                        if constexpr (ext) hn::StoreU(val, tag, obase + (a + 1) * n + i);
                    }
                    hn::StoreU(val, tag, out_val + i);
                }
                for (; i < n; ++i) {
                    double val = out_val[i];
                    const double step = dx[i] * inv_h;
                    if constexpr (ext) obase[i] = val;
                    for (size_t a = 0; a < h; ++a) {
                        val += has_p ? step * pbase[a * n + i] : step;
                        if constexpr (ext) obase[(a + 1) * n + i] = val;
                    }
                    out_val[i] = val;
                }
            }
        };
        if (extendible) {
            if (pcoef) run_step(std::true_type{}, std::true_type{});
            else run_step(std::true_type{}, std::false_type{});
        } else {
            if (pcoef) run_step(std::false_type{}, std::true_type{});
            else run_step(std::false_type{}, std::false_type{});
        }
        return node;
    }

    // Fused j-outer child() building values, coefficients, and [j][a][n] tt_state in one pass over dx.
    siglasso::NodePtr child(const siglasso::NodePtr& parent, size_t letter) override {
        const size_t n = options.samples, l = options.length - 1, k = parent->word.size();
        auto node = std::make_shared<siglasso::Node>();
        node->word = parent->word; node->word.push_back(letter);
        node->metadata = account(512 + node->word.size() * 64);
        node->values = alloc(n); fill(node->values, 0.);
        const bool keep_state = k + 1 < options.degree;
        if (keep_state) {
            node->coefficients = alloc(n * l);
            node->tt_state = alloc((k + 1) * n * l);
        }
        const auto steps = channel(letter);
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        const bool p_root = (k == 0);
        for (size_t j = 0; j < l; ++j) {
            if (keep_state) copy(node->values.data, node->coefficients.data + j * n, n);
            const double* step = steps.values.data + j * n;
            const double* integral = p_root ? nullptr : parent->integrals.data + j * n;
            double* val = node->values.data;
            size_t i = 0;
            if (integral) {
                for (; i + lanes <= n; i += lanes)
                    hn::StoreU(hn::MulAdd(hn::LoadU(tag, step + i), hn::LoadU(tag, integral + i), hn::LoadU(tag, val + i)), tag, val + i);
                for (; i < n; ++i) val[i] += step[i] * integral[i];
            } else {
                for (; i + lanes <= n; i += lanes)
                    hn::StoreU(hn::Add(hn::LoadU(tag, val + i), hn::LoadU(tag, step + i)), tag, val + i);
                for (; i < n; ++i) val[i] += step[i];
            }
            if (keep_state) {
                double* dst_base = node->tt_state.data + j * (k + 1) * n;
                if (p_root) {
                    copy(step, dst_base, n);
                } else {
                    const double* pstart = prefix_start(*parent, j);
                    const double* ptt = parent->tt_state.data + j * k * n;
                    for (size_t a = 0; a <= k; ++a) {
                        const double* src = a ? ptt + (a - 1) * n : pstart;
                        double* dst = dst_base + a * n;
                        size_t m = 0;
                        for (; m + lanes <= n; m += lanes)
                            hn::StoreU(hn::Mul(hn::LoadU(tag, src + m), hn::LoadU(tag, step + m)), tag, dst + m);
                        for (; m < n; ++m) dst[m] = src[m] * step[m];
                    }
                }
            }
        }
        return node;
    }

    siglasso::Array response(size_t target) override {
        auto result = alloc(options.samples);
        for (size_t i = 0; i < options.samples; ++i) result.data[i] = responses_.data[i * options.targets + target];
        return result;
    }

    template<typename T> void export_typed(const siglasso::Result& result, const SigLassoOutput& output) {
        const auto convert = [](double value) { return static_cast<T>(siglasso::finite(static_cast<T>(value))); };
        const std::vector<double>* inputs[] = {&result.coefficients, &result.intercepts, &result.objectives, &result.gaps, &result.kkt};
        void* outputs[] = {output.coefficients, output.intercepts, output.objectives, output.gaps, output.kkt};
        for (size_t j = 0; j < 5; ++j) {
            std::transform(inputs[j]->begin(), inputs[j]->end(), static_cast<T*>(outputs[j]), [&](double value) {
                T out = convert(value);
                if (j >= 3 && out < value) out = std::nextafter(out, std::numeric_limits<T>::infinity());
                return out;
            });
        }
        const size_t p = result.words.size();
        auto* signatures = static_cast<T*>(output.signatures);
        batch(options.samples, [&](uint64_t begin, uint64_t end) {
            for (size_t i = begin; i < end; ++i) for (size_t j = 0; j < p; ++j)
                signatures[i * p + j] = convert(result.selected_columns[j].values.data[i] + result.selected_columns[j].mean);
        });
    }

    void export_result(const siglasso::Result& result, const SigLassoOutput& output) override {
        if (options.single_precision) export_typed<float>(result, output);
        else export_typed<double>(result, output);
    }

    void release_fit_workspace() {
        searches_.clear(); search_workers_.clear();
        increments = {}; total_variation = {}; compact_panels_.reset(); tt_suffix_ = {};
        responses_ = {}; endpoints_cache_ = {};
        terminal_workspace_ = {}; terminal_child_storage_ = {}; inc_tiled_ = {};
        terminal_node_.reset(); terminal_basis_ = {}; terminal_parent_.reset();
        terminal_sample_norms_ = {}; tail_l2_norms_ = {}; channel_group_norms_ = {};
        projection_boxes_ = {}; leaf_boxes_ = {}; projection_workspace_f_ = {};
        single_signed_f_ = {}; single_abs_f_ = {}; batch_signed_f_.clear(); batch_abs_f_.clear();
    }

    std::unique_ptr<siglasso::Backend> terminal_worker() override {
        auto single = options;
        single.n_jobs = 1;
        single.subtree_workers = 1;
        auto worker = std::make_unique<LassoCPU>(*this, single);
        worker->channel_source_ = this;
        return worker;
    }

    bool parallel_search(const siglasso::NodePtr& root, const siglasso::Array& residual, double alpha,
        const siglasso::ActiveWords& active, size_t capacity, siglasso::SearchResult& result) override {
        if (options.subtree_workers <= 1 || options.dimension == 1) return false;
        const size_t threads = options.subtree_workers;
        if (searches_.empty()) {
            const size_t parts = threads > 1 ? 4 * threads : threads;
            frontier_.push_back(0);
            while (frontier_.size() < std::min(parts, static_cast<size_t>(options.dimension))) {
                auto largest = std::max_element(frontier_.begin(), frontier_.end(), [&](size_t a, size_t b) {
                    const size_t x = alphabet[a].second - alphabet[a].first, y = alphabet[b].second - alphabet[b].first;
                    if (root_work_.empty() || x == 1 || y == 1 || root_work_[a] == root_work_[b]) return x < y;
                    return root_work_[a] < root_work_[b];
                });
                const auto [low, high] = alphabet[*largest];
                const size_t block = *largest;
                *largest = block + 1; frontier_.push_back(block + 2 * ((low + high) / 2 - low));
            }
            if (root_work_.empty()) std::sort(frontier_.begin(), frontier_.end());
            else std::sort(frontier_.begin(), frontier_.end(), [&](size_t a, size_t b) {
                return root_work_[a] == root_work_[b] ? a < b : root_work_[a] > root_work_[b];
            });
            auto single = options;
            single.n_jobs = 1;
            single.subtree_workers = 1;
            const size_t count = std::min(frontier_.size(), threads);
            for (size_t j = 0; j < count; ++j) {
                auto worker = std::make_unique<LassoCPU>(*this, single);
                worker->increments = increments;
                worker->alphabet = alphabet;
                worker->channel_source_ = this;
                searches_.push_back(std::make_unique<siglasso::Search>(*worker, root));
                search_workers_.push_back(std::move(worker));
            }
        }
        std::vector<siglasso::Probe> probes;
        probes.reserve(frontier_.size() + 32);
        // Split top heaviest root channels at depth 1 so heavy channels never bottleneck tail threads.
        const bool split_depth1 = !options.memory_limit && !terminal_only_ && search_degree() >= 4 && options.dimension >= 2;
        const size_t max_split = std::min({size_t(options.dimension), threads, size_t{6}});
        if (split_depth1) begin_query(residual);
        size_t split_done = 0;
        for (size_t blk : frontier_) {
            const auto [low, high] = alphabet[blk];
            if (split_depth1 && split_done < max_split && high - low == 1) {
                ++split_done;
                double thresh = alpha;
                if (shared_cutoff) thresh = std::max(thresh, shared_cutoff->load(std::memory_order_relaxed));
                const siglasso::Probe rprobe{root, low, high, blk};
                const double est = bound(rprobe, residual, thresh) * (1. + 1e-10);
                const double bnd = est >= 0 && std::isfinite(est) ? siglasso::guard(est) : std::numeric_limits<double>::infinity();
                ++stats.block_queries;
                if (bnd < thresh) { result.omitted = std::max(result.omitted, bnd); ++stats.pruned; continue; }
                auto node = child(root, low);
                moments(*node);
                ++stats.cache_misses; ++stats.constructed; ++stats.evaluated;
                if ((!highest_degree_only || node->word.size() == options.degree) &&
                    (active.empty() || !active.count(node->word))) {
                    if (visit_column) visit_column(node->word, node->values.data);
                    else {
                        const double score = siglasso::finite(std::abs(dot(node->values.data, residual.data, residual.size) / residual.size) * weights[node->word.size()]);
                        result.omitted = std::max(result.omitted, siglasso::guard(score));
                        if (score > alpha) siglasso::shortlist(result.candidates, capacity, node->word, score, [&] { return node->values; });
                    }
                }
                const auto push_split = [&](size_t sub_blk) {
                    const auto [slo, shi] = alphabet[sub_blk];
                    if (shi - slo >= 4) {
                        const size_t smid = slo + (shi - slo) / 2;
                        probes.push_back({node, slo, smid, sub_blk + 1});
                        probes.push_back({node, smid, shi, sub_blk + 2 * (smid - slo)});
                    } else probes.push_back({node, slo, shi, sub_blk});
                };
                const size_t mid0 = options.dimension / 2;
                push_split(1);
                push_split(2 * mid0);
            } else probes.push_back({root, low, high, blk});
        }
        const size_t heap_bytes = siglasso::multiply(capacity, 3 * sizeof(siglasso::Candidate) + options.degree * sizeof(uint64_t));
        auto frontier_storage = account(siglasso::multiply(probes.size(), sizeof(siglasso::SearchResult) + heap_bytes));
        std::vector<siglasso::SearchResult> found(probes.size());
        std::atomic<size_t> next{0};
        std::atomic<double> local_cut{alpha};
        std::atomic<double>* cut_ptr = shared_cutoff ? shared_cutoff : (capacity ? &local_cut : nullptr);
        if (cut_ptr && capacity && result.candidates.size() == capacity) {
            const double fl = result.candidates.front().score;
            double cur = cut_ptr->load(std::memory_order_relaxed);
            while (fl > cur && !cut_ptr->compare_exchange_weak(cur, fl, std::memory_order_relaxed)) {}
        }
        const size_t active_workers = std::min({searches_.size(), threads, std::max<size_t>(1, probes.size())});
        spawn_batch_threads(active_workers, static_cast<int>(active_workers), [&](size_t begin, size_t end) {
            for (size_t worker_id = begin; worker_id < end; ++worker_id) {
                auto& worker = *search_workers_[worker_id];
                worker.stats = {};
                worker.proposal_degree = proposal_degree;
                worker.highest_degree_only = highest_degree_only;
                worker.shared_cutoff = cut_ptr;
                worker.visit_column = visit_column;
                worker.batch_absolute = batch_absolute;
                worker.batch_ratios = batch_ratios;
                worker.batch_signed = batch_signed;
                worker.batch_signed_f_ = batch_signed_f_;
                worker.batch_abs_f_ = batch_abs_f_;
                worker.proj_r_scale_ = proj_r_scale_;
                worker.batch_leaf_count_ = batch_leaf_count_;
                for (size_t t = 0; t < batch_leaf_count_; ++t) {
                    worker.batch_leaf_res_[t] = batch_leaf_res_[t];
                    worker.batch_leaf_allow_[t] = batch_leaf_allow_[t];
                    worker.batch_leaf_pen_[t] = batch_leaf_pen_[t];
                }
                worker.target_scaled_cut_ = target_scaled_cut_;
                worker.target_raw_cut_ = target_raw_cut_;
                worker.max_global_mode_ = max_global_mode_;
                for (size_t j = next.fetch_add(1); j < probes.size(); j = next.fetch_add(1))
                    found[j] = searches_[worker_id]->query_probe(residual, alpha, active, capacity, probes[j]);
                worker.shared_cutoff = nullptr;
                worker.batch_leaf_count_ = 0; worker.target_scaled_cut_ = nullptr; worker.target_raw_cut_ = nullptr; worker.max_global_mode_ = false;
                worker.visit_column = {}; worker.batch_absolute.clear(); worker.batch_ratios.clear(); worker.batch_signed.clear();
                worker.batch_signed_f_.clear(); worker.batch_abs_f_.clear(); worker.proj_r_scale_ = 0.;
                if (options.memory_limit) {
                    worker.terminal_workspace_ = {}; worker.terminal_child_storage_ = {};
                    worker.projection_workspace_f_ = {}; worker.single_signed_f_ = {}; worker.single_abs_f_ = {};
                    worker.terminal_basis_ = {}; worker.terminal_parent_.reset(); worker.terminal_node_.reset();
                }
            }
        });
        for (size_t j = 0; j < active_workers; ++j) {
            const auto& worker = *search_workers_[j];
            stats.constructed += worker.stats.constructed;
            stats.evaluated += worker.stats.evaluated; stats.pruned += worker.stats.pruned; stats.block_queries += worker.stats.block_queries;
            stats.cache_hits += worker.stats.cache_hits; stats.cache_misses += worker.stats.cache_misses;
            stats.terminal_queries += worker.stats.terminal_queries; stats.terminal_pruned += worker.stats.terminal_pruned;
            stats.terminal_correlations += worker.stats.terminal_correlations;
        }
        for (auto& block : found) {
            result.omitted = std::max(result.omitted, block.omitted);
            for (auto& candidate : block.candidates) {
                if (capacity && result.candidates.size() == capacity)
                    result.omitted = std::max(result.omitted, siglasso::guard(std::min(result.candidates.front().score, candidate.score)));
                siglasso::shortlist(result.candidates, capacity, candidate.word, candidate.score,
                    [&] { return std::move(candidate.values); });
            }
        }
        std::sort(result.candidates.begin(), result.candidates.end(), siglasso::better);
        return true;
    }

    void probe_max_lower_bounds(const std::vector<siglasso::Array>& residuals, bool exact_deg,
                                std::vector<double>& lbs, std::vector<size_t>& best_degs) {
        if (options.lyndon_products || options.length <= 1) return;
        const size_t n = options.samples, d = options.dimension, m = options.degree, n_t = residuals.size();
        const double* rptrs[siglasso::max_response_batch];
        auto score_col = [&](const double* vals, size_t deg) {
            const double sc = weights[deg] / n;
            for (size_t t0 = 0; t0 < n_t; t0 += siglasso::max_response_batch) {
                const size_t cnt = std::min<size_t>(siglasso::max_response_batch, n_t - t0);
                for (size_t u = 0; u < cnt; ++u) rptrs[u] = residuals[t0 + u].data;
                double dots[siglasso::max_response_batch];
                bound_dots_multi(vals, rptrs, cnt, n, dots);
                for (size_t u = 0; u < cnt; ++u) {
                    const double approx = std::abs(dots[u]) * sc;
                    if (!std::isfinite(approx) || approx <= lbs[t0 + u] * (1. - 1e-4)) continue;
                    const double exact = siglasso::finite(std::abs(dot(vals, rptrs[u], n)) * sc);
                    if (exact > lbs[t0 + u]) { lbs[t0 + u] = exact; best_degs[t0 + u] = deg; }
                }
            }
        };
        auto col = alloc(n);
        const size_t probe_d = std::min<size_t>(d, 64);
        for (size_t a = 0; a < probe_d; ++a) {
            const double* ep = channel_endpoints(a);
            if (!ep) { contract_terminal(channel(a), nullptr, col.data); ep = col.data; }
            if (!exact_deg || m == 1) score_col(ep, 1);
            if (m > 1) {
                const double inv_fact = 1. / weights[m];
                for (size_t i = 0; i < n; ++i) col.data[i] = ipow(ep[i], m) * inv_fact;
                score_col(col.data, m);
            }
        }
    }
};

static siglasso::SearchOptions search_options(const SigLassoOptions* options, uint32_t feature_type,
        const uint64_t* letters, const uint64_t* offsets, uint64_t words, bool predict) {
    const bool exact_deg = !predict && (feature_type & 0x100u) != 0;
    feature_type &= ~0x100u;
    if (!options || !options->samples || !options->length || !options->dimension || !options->targets ||
        !options->degree || options->degree > 170 || (feature_type != 0 && feature_type != 5))
        throw std::invalid_argument("Invalid Lasso dimensions, degree or feature type");
    if (words && (!letters || !offsets || offsets[0] != 0))
        throw std::invalid_argument("Invalid packed Lasso words");
    for (size_t j = 0; j < words; ++j) {
        if (offsets[j + 1] <= offsets[j] || offsets[j + 1] - offsets[j] > options->degree ||
            (exact_deg && offsets[j + 1] - offsets[j] != options->degree))
            throw std::invalid_argument("Invalid Lasso word length");
        for (size_t k = offsets[j]; k < offsets[j + 1]; ++k)
            if (letters[k] >= options->dimension) throw std::invalid_argument("Invalid Lasso word letter");
    }
    siglasso::SearchOptions result(*options, predict);
    result.lyndon_products = feature_type == 5;
    if (exact_deg && result.lyndon_products)
        throw std::invalid_argument("exact_degree is only supported for ordinary signatures");
    result.exact_degree = exact_deg;
    const int64_t jobs = options->n_jobs < 0 ? int64_t(get_max_threads()) + 1 + options->n_jobs : options->n_jobs;
    if (jobs < 1 || jobs > std::numeric_limits<int>::max()) throw std::invalid_argument("Invalid n_jobs");
    result.n_jobs = static_cast<int>(jobs);
    if (!predict && result.degree > 1) result.subtree_workers = std::min<size_t>(jobs, result.dimension);
    const size_t joint_degree = result.lyndon_products ? 4 : 8;
    if (!predict && !result.loss && !result.single_precision && result.dimension >= 2 && result.degree >= 2 && result.degree <= joint_degree) {
        size_t batch = siglasso::max_response_batch;
        if (result.degree == 2 && result.dimension < 96) batch = result.lyndon_products ? 6 : 5;
        if (!result.lyndon_products && result.degree == 3 && result.dimension < 96) batch = 5;
        result.response_batch_size = std::min<size_t>(batch, result.targets);
    }
    return result;
}

static std::vector<siglasso::Word> initial_words(const uint64_t* letters, const uint64_t* offsets, uint64_t words) {
    std::vector<siglasso::Word> initial;
    initial.reserve(words);
    for (size_t j = 0; j < words; ++j) initial.emplace_back(letters + offsets[j], letters + offsets[j + 1]);
    return initial;
}

static std::pair<double, size_t> grid_scales(LassoCPU& backend, siglasso::FeatureSearch& search,
        bool per_target, std::vector<double>& scales) {
    const auto& settings = backend.options;
    const size_t targets = settings.targets;
    scales.assign(targets, 1.);
    std::vector<siglasso::Array> null_res;
    null_res.reserve(targets);
    for (size_t t = 0; t < targets; ++t) null_res.push_back(siglasso::null_residual(backend, t));
    std::vector<double> lbs(targets, 0.);
    std::vector<size_t> lb_degs(targets, settings.exact_degree ? settings.degree : 1);
    backend.probe_max_lower_bounds(null_res, settings.exact_degree, lbs, lb_degs);
    std::vector<double> batch_scales = lbs;
    size_t batch_deg = settings.exact_degree ? settings.degree : 1;
    double best_lb = 0.;
    for (size_t t = 0; t < targets; ++t) if (lbs[t] > best_lb) { best_lb = lbs[t]; batch_deg = lb_degs[t]; }
    double scale = 1.;
    size_t scale_degree = 1;
    if (search.query_max_batch(null_res, per_target, batch_scales, batch_deg)) {
        double highest = 0.;
        for (size_t t = 0; t < targets; ++t) if (batch_scales[t] > 0.) {
            scales[t] = batch_scales[t];
            highest = std::max(highest, batch_scales[t]);
        }
        if (highest > 0.) {
            scale = highest; scale_degree = batch_deg;
            if (!per_target) std::fill(scales.begin(), scales.end(), scale);
        }
        return {scale, scale_degree};
    }
    if (!per_target) {
        double highest = 0., seed_max = 0.;
        for (double v : lbs) seed_max = std::max(seed_max, v);
        for (size_t t = 0; t < targets; ++t) {
            if (!backend.absolute_sum(null_res[t])) continue;
            const double seed = highest > 0. ? highest : (seed_max > 0. ? seed_max * (1. - 1e-5) : 0.);
            const auto found = search.query(null_res[t], seed, {}, 1);
            if (!found.candidates.empty() && found.candidates.front().score > highest) {
                highest = found.candidates.front().score;
                scale_degree = found.candidates.front().word.size();
            }
        }
        if (highest > 0.) { scale = highest; std::fill(scales.begin(), scales.end(), scale); }
        return {scale, scale_degree};
    }
    double highest = 0.;
    std::vector<std::pair<siglasso::Array, double>> seen_cols;
    for (size_t t = 0; t < targets; ++t) {
        if (!backend.absolute_sum(null_res[t])) continue;
        double lb = lbs[t];
        for (const auto& [col, wgt] : seen_cols)
            lb = std::max(lb, std::abs(backend.dot(col.data, null_res[t].data, null_res[t].size)) / null_res[t].size * wgt);
        const double seed_alpha = lb > 0. ? lb * (1. - 1e-5) : 0.;
        const auto found = search.query(null_res[t], seed_alpha, {}, 1);
        if (!found.candidates.empty() && found.candidates.front().score > 0.) {
            const auto& top = found.candidates.front();
            scales[t] = top.score;
            if (top.values.owner) seen_cols.emplace_back(top.values, backend.column_scale(top.word.size()));
            if (top.score > highest) { highest = top.score; scale_degree = top.word.size(); }
        }
    }
    if (highest > 0.) scale = highest;
    return {scale, scale_degree};
}

template<typename T>
static void fit_penalties(const T* path, const T* y, const double* grid, size_t steps, uint32_t relative,
        const std::vector<siglasso::Word>& initial, siglasso::SearchOptions settings,
        SigLassoAllocator allocate, SigLassoGridVisitor visit, void* context) {
    auto budget = std::make_shared<siglasso::Budget>(settings.memory_limit);
    std::unique_ptr<LassoCPU> backend;
    std::unique_ptr<siglasso::FeatureSearch> search;
    siglasso::Result previous;
    std::vector<double> penalties(settings.targets), scales(settings.targets, 1.);
    double scale = 1.;
    size_t scale_degree = 1;
    for (size_t j = 0; j < steps; ++j) {
        const auto started = siglasso::Clock::now();
        if (backend) backend->stats = {};
        for (;;) {
            try {
                if (!backend) {
                    backend = std::make_unique<LassoCPU>(settings, path, y, budget);
                    backend->prepare();
                    search = backend->make_search();
                    if (relative == 1 || relative == 2) {
                        std::tie(scale, scale_degree) = grid_scales(*backend, *search, relative == 2, scales);
                        relative = 0;
                    }
                    backend->stats.preparation_seconds = siglasso::elapsed(backend->started);
                }
                backend->started = started;
                for (size_t t = 0; t < penalties.size(); ++t) {
                    penalties[t] = siglasso::finite(grid[j * penalties.size() + t] * scales[t]);
                    if (penalties[t] == 0.) throw std::underflow_error("Scaled Lasso penalty underflowed");
                }
                previous = siglasso::fit(*backend, penalties, initial, search.get(), j ? &previous : nullptr);
                break;
            } catch (const siglasso::BudgetExceeded&) {
                if (settings.response_batch_size == 1 && settings.subtree_workers == 1) throw;
                search.reset(); backend.reset();
                settings.response_batch_size = (settings.response_batch_size + 1) / 2;
                settings.subtree_workers = (settings.subtree_workers + 1) / 2;
            }
        }
        if (j + 1 == steps || (settings.memory_limit && budget->available() < budget->peak())) {
            search.reset(); backend->release_fit_workspace();
        }
        if (siglasso::export_result(*backend, previous, allocate, context, visit, j, scale, scale_degree)) {
            search.reset(); backend->release_fit_workspace(); break;
        }
        if (!search) backend.reset();
    }
}

template<typename T>
void sig_working_set_(const T* path, const T* y, const double* alphas, const uint64_t* letters,
    const uint64_t* offsets, uint64_t words, uint32_t feature_type, const SigLassoOptions* options, SigLassoAllocator allocate, void* context) {
    if (!path || !y || !alphas || !allocate) throw std::invalid_argument("Missing working-set input or output allocator");
    const auto settings = search_options(options, feature_type, letters, offsets, words, false);
    if (!options->max_iter || !std::isfinite(options->tolerance) || options->tolerance <= 0 || options->loss > 3)
        throw std::invalid_argument("Invalid working-set size, loss or tolerance");
    for (size_t t = 0; t < options->targets; ++t)
        if (!std::isfinite(alphas[t]) || alphas[t] <= 0) throw std::invalid_argument("Expected a positive finite penalty");
    fit_penalties(path, y, alphas, 1, 0, initial_words(letters, offsets, words), settings, allocate, nullptr, context);
}

template<typename T>
void sig_working_set_grid_(const T* path, const T* y, const double* grid, uint64_t steps, uint32_t relative,
        const uint64_t* letters, const uint64_t* offsets, uint64_t words, uint32_t feature_type,
        const SigLassoOptions* options, SigLassoAllocator allocate, SigLassoGridVisitor visit, void* context) {
    const auto settings = search_options(options, feature_type, letters, offsets, words, false);
    if (!path || !y || !grid || !steps || !allocate || !visit || relative > 2 || options->loss > 3 ||
        !options->max_iter || !std::isfinite(options->tolerance) || options->tolerance <= 0)
        throw std::invalid_argument("Invalid Lasso penalty grid or fitting options");
    const size_t count = siglasso::multiply(steps, options->targets);
    for (size_t j = 0; j < count; ++j)
        if (!std::isfinite(grid[j]) || grid[j] <= 0) throw std::invalid_argument("Expected positive finite penalties");
    fit_penalties(path, y, grid, steps, relative, initial_words(letters, offsets, words), settings, allocate, visit, context);
}

template<typename T>
void sig_working_set_predict_(const T* path, const T* coefficients, const T* intercept, T* output,
    const uint64_t* letters, const uint64_t* offsets, uint64_t words, uint32_t feature_type, const SigLassoOptions* options) {
    if (!path || !intercept || !output || (words && !coefficients))
        throw std::invalid_argument("Missing Lasso prediction input or output");
    const auto settings = search_options(options, feature_type, letters, offsets, words, true);
    const size_t n = options->samples, targets = options->targets, stride = siglasso::multiply(options->length, options->dimension);
    for (size_t t = 0; t < targets; ++t) siglasso::finite(intercept[t]);
    for (size_t j = 0; j < siglasso::multiply(words, targets); ++j) siglasso::finite(coefficients[j]);
    if (!words) {
        for (size_t i = 0; i < n; ++i)
            for (size_t t = 0; t < targets; ++t) output[i * targets + t] = intercept[t];
        return;
    }
    auto budget = std::make_shared<siglasso::Budget>(options->memory_limit);
    std::vector<size_t> order;
    std::shared_ptr<void> indices;
    if (options->degree > 1 && words * sizeof(size_t) <= budget->available() / 4) {
        indices = budget->reserve(siglasso::multiply(words, sizeof(size_t)), budget);
        order.resize(words); std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return std::lexicographical_compare(letters + offsets[a], letters + offsets[a + 1], letters + offsets[b], letters + offsets[b + 1]);
        });
    }
    std::vector<size_t> used_map(options->dimension, SIZE_MAX);
    size_t n_used = 0;
    for (size_t k = 0; k < offsets[words]; ++k) {
        const size_t a = letters[k];
        if (used_map[a] == SIZE_MAX) used_map[a] = n_used++;
    }
    const bool compact_channels = (options->degree > 1 && n_used < options->dimension);
    const size_t eff_stride = std::max<size_t>(1, siglasso::multiply(options->length, compact_channels ? n_used : size_t(options->dimension)));
    size_t tile = std::clamp<size_t>((2u << 20) / sizeof(double) / eff_stride, 1, 252);

    auto run_tile = [&](size_t start, size_t count, int tile_jobs, const std::shared_ptr<siglasso::Budget>& bdg) {
        auto opt = settings;
        opt.samples = count;
        opt.n_jobs = tile_jobs;
        LassoCPU backend(opt, path + start * stride, static_cast<const T*>(nullptr), bdg,
                         compact_channels ? &used_map : nullptr, n_used);
        backend.prepare(); auto search = backend.make_search();
        auto prediction = backend.alloc(siglasso::multiply(count, targets));
        for (size_t t = 0; t < targets; ++t) std::fill_n(prediction.data + t * count, count, static_cast<double>(intercept[t]));
        for (size_t k = 0; k < words; ++k) {
            const size_t j = order.empty() ? k : order[k];
            const siglasso::Word word(letters + offsets[j], letters + offsets[j + 1]);
            const size_t next = k + 1 < words ? (order.empty() ? k + 1 : order[k + 1]) : j;
            const bool extendible = k + 1 < words && offsets[next + 1] - offsets[next] > word.size() &&
                std::equal(word.begin(), word.end(), letters + offsets[next]);
            const auto node = search->selected(word, extendible);
            const double weight = backend.column_scale(word.size());
            const double* vals = node->values.data;
            size_t t = 0;
            for (; t + 4 <= targets; t += 4) {
                const double b0 = weight * coefficients[j * targets + t];
                const double b1 = weight * coefficients[j * targets + t + 1];
                const double b2 = weight * coefficients[j * targets + t + 2];
                const double b3 = weight * coefficients[j * targets + t + 3];
                if (b0 || b1 || b2 || b3)
                    backend.axpy4(b0, b1, b2, b3, vals,
                        prediction.data + t * count, prediction.data + (t + 1) * count,
                        prediction.data + (t + 2) * count, prediction.data + (t + 3) * count, count);
            }
            for (; t < targets; ++t) {
                const double beta = coefficients[j * targets + t];
                if (beta) backend.axpy(weight * beta, vals, prediction.data + t * count, count);
            }
        }
        if (targets == 1) {
            for (size_t i = 0; i < count; ++i) output[start + i] = static_cast<T>(siglasso::finite(static_cast<T>(prediction.data[i])));
        } else {
            for (size_t i = 0; i < count; ++i)
                for (size_t t = 0; t < targets; ++t)
                    output[(start + i) * targets + t] = static_cast<T>(siglasso::finite(static_cast<T>(prediction.data[t * count + i])));
        }
    };

    const size_t n_tiles = (n + tile - 1) / tile;
    if (settings.n_jobs > 1 && n_tiles > 1 && !options->memory_limit) {
        spawn_batch_threads(n_tiles, settings.n_jobs, [&](size_t t_begin, size_t t_end) {
            for (size_t tid = t_begin; tid < t_end; ++tid) {
                const size_t start = tid * tile;
                run_tile(start, std::min(tile, n - start), 1, budget);
            }
        });
        return;
    }
    for (size_t start = 0; start < n;) {
        const size_t count = std::min(tile, n - start);
        try { run_tile(start, count, settings.n_jobs, budget); }
        catch (const std::bad_alloc&) {
            if (!options->memory_limit || count == 1) throw;
            tile = (count + 1) / 2; continue;
        }
        start += count;
    }
}

template void sig_working_set_<float>(const float*, const float*, const double*, const uint64_t*, const uint64_t*, uint64_t, uint32_t, const SigLassoOptions*, SigLassoAllocator, void*);
template void sig_working_set_<double>(const double*, const double*, const double*, const uint64_t*, const uint64_t*, uint64_t, uint32_t, const SigLassoOptions*, SigLassoAllocator, void*);
template void sig_working_set_grid_<float>(const float*, const float*, const double*, uint64_t, uint32_t, const uint64_t*, const uint64_t*, uint64_t, uint32_t, const SigLassoOptions*, SigLassoAllocator, SigLassoGridVisitor, void*);
template void sig_working_set_grid_<double>(const double*, const double*, const double*, uint64_t, uint32_t, const uint64_t*, const uint64_t*, uint64_t, uint32_t, const SigLassoOptions*, SigLassoAllocator, SigLassoGridVisitor, void*);
template void sig_working_set_predict_<float>(const float*, const float*, const float*, float*, const uint64_t*, const uint64_t*, uint64_t, uint32_t, const SigLassoOptions*);
template void sig_working_set_predict_<double>(const double*, const double*, const double*, double*, const uint64_t*, const uint64_t*, uint64_t, uint32_t, const SigLassoOptions*);

} } // namespace cpsig::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();
