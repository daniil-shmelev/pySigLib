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
using siglasso::SignatureOrder;
using siglasso::TerminalBound;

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
    siglasso::Array responses_, endpoint_variation_;
    const void* endpoint_input_ = nullptr;
    bool endpoint_float_ = false;
    const void* original_paths_ = nullptr;
    bool input_float_ = false;
    siglasso::Array normalization_;
    std::vector<size_t> channel_map_;
    bool joint_search_enabled() const {
        return options.response_batch_size > 1;
    }
    bool channels_ready_ = false;
    std::vector<siglasso::Array> channels_;
    std::vector<size_t> ordered_letters_, rank_of_letter_;
    std::vector<bool> pinned_;
    bool is_channel_pinned(size_t a) const {
        if (channel_source_) return channel_source_->is_channel_pinned(a);
        return !channels_ready_ || pinned_[a];
    }
    struct ColdChannels {
        std::mutex mutex;
        size_t first = SIZE_MAX;
        std::array<siglasso::Array, 2> values;
    };
    std::array<ColdChannels, 8> cold_;
    size_t cold_shards_ = 1;
    siglasso::Array terminal_workspace_, terminal_child_storage_;
    FloatBuf tail_bounds_;
    siglasso::Array tail_workspace_;
    std::weak_ptr<siglasso::Node> terminal_parent_;
    siglasso::Array terminal_basis_;
    static double normalized_position(double delta, double total, double reciprocal) {
        // A subnormal variation can have an infinite reciprocal.
        return siglasso::finite(std::isfinite(reciprocal) ? delta * reciprocal : delta / total);
    }
    template<bool adjacent, bool reverse, size_t width, class T>
    void load_channels(const T* paths, const std::array<size_t, width>& letters, const std::array<double*, width>& output) const {
        const size_t n = options.samples, l = options.length - 1, d = options.dimension;
        for (size_t i = 0; i < n; ++i) {
            const T* x = paths + i * (l + 1) * d + (adjacent ? letters[0] : 0);
            const double total = normalization_.data[i];
            const double reciprocal = total ? 1. / total : 0.;
            std::array<double, width> previous{};
            for (size_t j = 0; j < l; ++j) for (size_t c = 0; c < width; ++c) {
                const size_t a = adjacent ? c : letters[c];
                const double delta = double(x[(j + 1) * d + a]) - x[a];
                const double position = normalized_position(delta, total, reciprocal);
                const size_t segment = reverse ? l - 1 - j : j;
                output[c][segment * n + i] = position - previous[c];
                previous[c] = position;
            }
        }
    }
    template<size_t width, bool adjacent = true>
    void read_channels(const std::array<size_t, width>& letters, const std::array<double*, width>& output) const {
        const auto read = [&](const auto* paths) {
            if (options.order == SignatureOrder::suffix) load_channels<adjacent, true>(paths, letters, output);
            else load_channels<adjacent, false>(paths, letters, output);
        };
        if (input_float_) read(static_cast<const float*>(original_paths_));
        else read(static_cast<const double*>(original_paths_));
    }
    template<class T>
    static double step_variation(const T* previous, const T* next, size_t dimension) {
        double maximum = 0.;
        size_t a = 0;
        if constexpr (std::is_same_v<T, double>) {
            const hn::ScalableTag<double> tag;
            const size_t lanes = hn::Lanes(tag);
            auto largest = hn::Zero(tag);
            auto valid = hn::Eq(largest, largest);
            for (; a + lanes <= dimension; a += lanes) {
                const auto delta = hn::Sub(hn::LoadU(tag, next + a), hn::LoadU(tag, previous + a));
                valid = hn::And(valid, hn::IsFinite(delta));
                largest = hn::Max(largest, hn::Abs(delta));
            }
            if (hn::AllTrue(tag, valid)) maximum = hn::ReduceMax(tag, largest);
            else a = 0; // Distinguish a nonfinite input from finite inputs whose difference overflows.
        } else if constexpr (std::is_same_v<T, float>) {
            const hn::ScalableTag<float> tag;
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
        }
        for (; a < dimension; ++a) {
            if (!std::isfinite(next[a])) throw std::invalid_argument("Paths must be finite");
            maximum = std::max(maximum, std::abs(siglasso::finite(double(next[a]) - previous[a])));
        }
        return maximum;
    }
    siglasso::Channel channel(size_t a) override {
        if (channel_source_) return channel_source_->channel(a);
        if (!channel_map_.empty())
            return {{increments.data + channel_map_[a] * (options.length - 1) * options.samples, 0, increments.owner}, 1};
        if (!channels_ready_) return Backend::channel(a);
        if (pinned_[a]) return {channels_[a], 1};
        return rank_of_letter_.empty() ? cold_channel<false>(a) : cold_channel<true>(a);
    }
    template<bool permuted>
    siglasso::Channel cold_channel(size_t a) {
        // Terminal loops visit neighbouring letters. Decode the pair in one
        // pass through the caller's sample-major data and recycle idle buffers.
        const size_t rank = permuted ? rank_of_letter_[a] : a, first = rank - rank % 2;
        auto& shard = cold_[(first / 2) % cold_shards_];
        std::lock_guard lock(shard.mutex);
        if (shard.first != first) {
            const size_t count = std::min<size_t>(2, options.dimension - first);
            const auto source = [&](size_t j) { return permuted ? ordered_letters_[first + j] : first + j; };
            for (size_t j = 0; j < count; ++j) if (!pinned_[source(j)]) {
                auto& buffer = shard.values[j];
                if (buffer.owner.use_count() != 1) buffer = alloc(options.samples * (options.length - 1));
            }
            if (count == 2 && !pinned_[source(0)] && !pinned_[source(1)])
                read_channels<2, !permuted>({source(0), source(1)}, {shard.values[0].data, shard.values[1].data});
            else read_channels<1>({a}, {shard.values[rank - first].data});
            shard.first = first;
        }
        return {shard.values[rank - first], 1};
    }
    template<class T>
    void channel_geometry(const T* paths, double* energy, double* previous, size_t begin, size_t end) {
        const size_t n = options.samples, l = options.length - 1, d = options.dimension;
        std::fill_n(energy, d, 0.);
        for (size_t i = begin; i < end; ++i) {
            const T* origin = paths + i * (l + 1) * d;
            const double total = normalization_.data[i], reciprocal = total ? 1. / total : 0.;
            std::fill_n(previous, d, 0.);
            for (size_t j = 0; j < l; ++j) {
                const T* next = origin + (j + 1) * d;
                double maximum = 0.;
                for (size_t a = 0; a < d; ++a) {
                    const double delta = double(next[a]) - origin[a];
                    const double position = normalized_position(delta, total, reciprocal);
                    const double step = position - previous[a];
                    previous[a] = position;
                    maximum = std::max(maximum, std::abs(step));
                    energy[a] += step * step;
                }
                const size_t segment = options.order == SignatureOrder::suffix ? l - 1 - j : j;
                if (variation.owner) variation.data[segment * n + i] = maximum;
                total_variation.data[i] += maximum;
            }
            if (after.owner) {
                double tail = 0.;
                for (size_t j = l; j-- > 0;) {
                    after.data[j * n + i] = tail;
                    tail += variation.data[j * n + i];
                }
            }
        }
    }
    void prepare_channels() {
        if (!original_paths_ || channels_ready_) return;
        const size_t n = options.samples, l = options.length - 1, d = options.dimension;
        const size_t workers = std::min({n, static_cast<size_t>(options.n_jobs), size_t{8}});
        std::vector<std::pair<double, size_t>> rank(d);
        total_variation = alloc(n);
        fill(total_variation, 0.);
        const bool need_var_after = !options.lyndon_products && options.order == SignatureOrder::outside && options.degree >= 3 && l;
        if (need_var_after) {
            variation = alloc(n * l);
            after = alloc(n * l);
        }
        // Read successive frames contiguously. Each worker retains one frame
        // and one energy per input channel, then reduces its disjoint samples.
        auto scratch = alloc(siglasso::multiply(2 * workers, d));
        batch(workers, [&](size_t begin, size_t end) {
            for (size_t t = begin; t < end; ++t) {
                double* energy = scratch.data + 2 * t * d;
                const size_t first = n * t / workers, last = n * (t + 1) / workers;
                if (input_float_) channel_geometry(static_cast<const float*>(original_paths_), energy, energy + d, first, last);
                else channel_geometry(static_cast<const double*>(original_paths_), energy, energy + d, first, last);
            }
        });
        for (size_t a = 0; a < d; ++a) {
            double energy = 0.;
            for (size_t t = 0; t < workers; ++t) energy += scratch.data[2 * t * d + a];
            rank[a] = {-energy, a};
        }
        scratch = {};
        std::sort(rank.begin(), rank.end());
        channels_.resize(d);
        pinned_.resize(d);
        cold_shards_ = std::clamp<size_t>(d / 16, 1, cold_.size());
        const size_t ch_bytes = std::max<size_t>(1, siglasso::multiply(n, l) * sizeof(double));
        const bool keep_all_high_deg = !options.memory_limit && !options.lyndon_products && options.degree > 4;
        const size_t mem_cap = std::min<size_t>(keep_all_high_deg ? (64u << 20) : (16u << 20), budget->available() / 4);
        const size_t max_pin = mem_cap / ch_bytes;
        const size_t default_hot = keep_all_high_deg ? d : (options.lyndon_products ? std::min<size_t>(16, d / 2) : std::min<size_t>(64, d));
        const size_t keep = std::clamp<size_t>(std::min(max_pin, default_hot), 1, d);
        auto bank = alloc(siglasso::multiply(keep, n * l));
        for (size_t pos = 0; pos < keep; ++pos) {
            const size_t a = rank[pos].second;
            pinned_[a] = true;
            channels_[a] = {bank.data + pos * n * l, n * l, bank.owner};
        }
        batch(keep, [&](size_t begin, size_t end) {
            for (size_t pos = begin; pos < end; ++pos) {
                const size_t a = rank[pos].second;
                read_channels<1>({a}, {channels_[a].data});
            }
        });
        channels_ready_ = true;
    }
    class EndpointSearch final : public siglasso::FeatureSearch {
        LassoCPU& b_;
        template<class T> void column(const T* paths, size_t a, double* out) const {
            const auto& o = b_.options;
            for (size_t i = 0; i < o.samples; ++i) {
                const T* x = paths + i * o.length * o.dimension + a;
                const double v = b_.endpoint_variation_.data[i];
                out[i] = v ? (double(x[(o.length - 1) * o.dimension]) - x[0]) / v : 0.;
            }
        }
        void column(size_t a, double* out) const {
            if (b_.endpoint_float_) column(static_cast<const float*>(b_.endpoint_input_), a, out);
            else column(static_cast<const double*>(b_.endpoint_input_), a, out);
        }
    public:
        explicit EndpointSearch(LassoCPU& b) : b_(b) {}
        siglasso::NodePtr selected(const siglasso::Word& word, bool) override {
            if (word.size() != 1 || word.front() >= b_.options.dimension) throw std::invalid_argument("Invalid endpoint word");
            auto node = std::make_shared<siglasso::Node>();
            node->word = word; node->values = b_.alloc(b_.options.samples);
            column(word.front(), node->values.data);
            return node;
        }
        siglasso::SearchResult query(const siglasso::Array& residual, double alpha,
            const siglasso::ActiveWords& active, size_t capacity) override {
            siglasso::SearchResult result;
            auto values = b_.alloc(residual.size);
            for (size_t a = 0; a < b_.options.dimension; ++a) {
                siglasso::Word word{a};
                if (active.count(word)) continue;
                column(a, values.data);
                const double score = std::abs(b_.dot(values.data, residual.data, residual.size)) / residual.size;
                result.omitted = std::max(result.omitted, siglasso::guard(score));
                ++b_.stats.block_queries; ++b_.stats.evaluated;
                if (!capacity || score <= alpha) { ++b_.stats.pruned; continue; }
                if (siglasso::shortlist(result.candidates, capacity, word, score, [&] { return b_.clone(values); }))
                    ++b_.stats.constructed;
            }
            ++b_.stats.search_passes;
            std::sort(result.candidates.begin(), result.candidates.end(), siglasso::better);
            return result;
        }
    };
    std::vector<std::unique_ptr<LassoCPU>> search_workers_;
    std::vector<std::unique_ptr<siglasso::Search>> searches_;
    std::vector<size_t> frontier_;
    LassoCPU* channel_source_ = nullptr;
    FloatBuf terminal_sample_norms_, tail_l2_norms_;
    siglasso::Array panel_scratch_, panel_response_norms_;
    siglasso::Array channel_group_norms_;
    FloatBuf primitive_norms_;
    siglasso::Array difference_norms_;
    FloatBuf projection_boxes_, leaf_boxes_;
    siglasso::Array projection_workspace_;
    static constexpr size_t projection_panels = 4;
    static constexpr size_t leaf_planes = projection_panels + 1;
    static constexpr size_t box_planes = 2 * projection_panels + 1;
    static constexpr size_t sample_groups = 8;
    struct EndpointGeometry {
        size_t first_degree;
        std::vector<float> left, right;
        siglasso::Array groups;
        std::shared_ptr<void> storage;
    };
    struct EndpointMask {
        size_t anchor = SIZE_MAX;
        double threshold = 0., omitted = 0.;
        std::vector<size_t> counts;
        std::shared_ptr<void> storage;
        bool any(size_t low, size_t high) const { return counts[high] != counts[low]; }
    };
    std::shared_ptr<EndpointGeometry> endpoints_;
    std::array<EndpointMask, 3> endpoint_masks_;
    siglasso::Array endpoint_weights_;
    std::vector<double> root_work_;
    std::array<double, 2> terminal_caps_{};
    double residual_mass_ = 0.;
    // Independent SIMD accumulators shorten the dependency chain. Terminal
    // bounds include their reduction error. Exact correlations still use dot().
    template<bool square = false, class T> double reduction(const T* a, const double* b, size_t n) {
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
            s0 = add(s0, i);
            s1 = add(s1, i + lanes);
            s2 = add(s2, i + 2 * lanes);
            s3 = add(s3, i + 3 * lanes);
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
    double bound_dot(const double* a, const double* b, size_t n) override { return reduction(a, b, n); }
    double bound_dot(const float* a, const double* b, size_t n) override { return reduction(a, b, n); }
    double weighted_square(const double* a, const double* b, size_t n) override { return reduction<true>(a, b, n); }
    template<typename Function> void batch(size_t count, Function action) {
        if (options.n_jobs == 1 || count <= 1) action(0, count);
        else spawn_batch_threads(count, options.n_jobs, action);
    }
    double energy_bound(const siglasso::Probe& task, const siglasso::Array& residual) {
        const size_t n = options.samples, l = options.length - 1;
        const hn::ScalableTag<double> tag; const size_t lanes = hn::Lanes(tag);
        const double* integ = task.node->integrals.data;
        auto total = hn::Zero(tag); size_t i = 0;
        for (; i + lanes <= n; i += lanes) {
            auto squared = hn::Zero(tag), magnitude = hn::Zero(tag);
            for (size_t a = task.low; a < task.high; ++a) {
                const size_t c = letter(a);
                const double* ch_base = increments.data + c * l * n + i;
                auto value = hn::Zero(tag), absolute = hn::Zero(tag);
                if (integ) {
                    for (size_t j = 0; j < l; ++j) {
                        const auto term = hn::Mul(hn::LoadU(tag, integ + j * n + i), hn::LoadU(tag, ch_base + j * n));
                        value = hn::Add(value, term); absolute = hn::Add(absolute, hn::Abs(term));
                    }
                } else {
                    for (size_t j = 0; j < l; ++j) {
                        const auto term = hn::LoadU(tag, ch_base + j * n);
                        value = hn::Add(value, term); absolute = hn::Add(absolute, hn::Abs(term));
                    }
                }
                squared = hn::MulAdd(value, value, squared); magnitude = hn::MulAdd(absolute, absolute, magnitude);
            }
            const auto norm = hn::Sqrt(hn::Add(hn::Add(hn::Max(hn::Zero(tag), squared), hn::Mul(hn::Set(tag, 1e-11), magnitude)), hn::Set(tag, 1e-300)));
            total = hn::MulAdd(hn::Abs(hn::LoadU(tag, residual.data + i)), norm, total);
        }
        double result = hn::ReduceSum(tag, total);
        for (; i < n; ++i) result += std::abs(residual.data[i]) * siglasso::energy_sample(integ,
            increments.data, task.low, task.high, i, n, l, options.dimension, letter_order);
        return siglasso::finite(result);
    }
public:
    LassoCPU(const LassoCPU& source, const siglasso::SearchOptions& options) : Backend(options, source.budget, true), responses_(source.responses_) {
        weights = source.weights;
        tt_suffix_ = source.tt_suffix_;
        terminal_only_ = source.terminal_only_;
        channel_group_norms_ = source.channel_group_norms_;
        primitive_norms_ = source.primitive_norms_;
        letter_order = source.letter_order;
        endpoints_ = source.endpoints_;
        projection_boxes_ = source.projection_boxes_;
        leaf_boxes_ = source.leaf_boxes_;
        terminal_sample_norms_ = source.terminal_sample_norms_;
        tail_l2_norms_ = source.tail_l2_norms_;
        tail_bounds_ = source.tail_bounds_;
        compact_panels_ = source.compact_panels_;
        total_variation = source.total_variation;
        channel_map_ = source.channel_map_;
    }
    template<typename T>
    LassoCPU(const siglasso::SearchOptions& o, const T* paths, const T* y,
             std::shared_ptr<siglasso::Budget> budget = {},
             const std::vector<size_t>* used_channel_map = nullptr, size_t n_used_channels = 0)
        : Backend(o, std::move(budget)) {
        terminal_only_ = y && !o.lyndon_products && o.degree == 2;
        const size_t segments = o.length - 1;
        const size_t eff_d = used_channel_map ? n_used_channels : size_t(o.dimension);
        if (used_channel_map) channel_map_ = *used_channel_map;
        const size_t full_inc_bytes = siglasso::multiply(siglasso::multiply(o.samples, segments), eff_d) * sizeof(double);
        const size_t pin_limit = std::min<size_t>(16u << 20, this->budget->available() / 4);
        if (y && !used_channel_map && o.length > 1 && o.dimension >= (o.lyndon_products ? 8u : 24u) &&
            full_inc_bytes > pin_limit && joint_search_enabled()) {
            original_paths_ = paths; input_float_ = std::is_same_v<T, float>; normalization_ = alloc(o.samples);
        }
        if (o.degree == 1 && (y || o.selected_only)) {
            endpoint_input_ = paths;
            endpoint_float_ = std::is_same_v<T, float>;
            endpoint_variation_ = alloc(o.samples);
        } else if (!original_paths_) {
            increments = alloc(siglasso::multiply(siglasso::multiply(o.samples, segments), eff_d));
        }
        if (y) responses_ = alloc(siglasso::multiply(o.samples, o.targets));
        for (size_t j = 0; j < responses_.size; ++j) {
            const double v = y[j];
            if (!std::isfinite(v)) throw std::invalid_argument("Targets must be finite");
            if (o.loss == 1 && v != 0 && v != 1) throw std::invalid_argument("Logistic targets must be binary");
            if (o.loss == 2 && (v < 0 || std::floor(v) != v)) throw std::invalid_argument("Poisson targets must be nonnegative counts");
            responses_.data[j] = v;
        }
        const bool need_var_after = !o.selected_only && increments.owner && !o.lyndon_products &&
            o.order == SignatureOrder::outside && o.degree >= 3 && segments > 0;
        if (!o.selected_only && increments.owner) {
            total_variation = alloc(o.samples);
            if (need_var_after) {
                variation = alloc(siglasso::multiply(o.samples, segments));
                after = alloc(siglasso::multiply(o.samples, segments));
            }
        }
        std::vector<size_t> active_letters(used_channel_map ? n_used_channels : 0);
        if (used_channel_map) {
            for (size_t a = 0; a < o.dimension; ++a)
                if ((*used_channel_map)[a] != SIZE_MAX) active_letters[(*used_channel_map)[a]] = a;
        }
        batch(o.samples, [&](uint64_t begin, uint64_t end) {
            std::vector<double> prev_buf(increments.owner ? eff_d : 0);
            for (size_t i = begin; i < end; ++i) {
                const T* sample = paths + i * o.length * o.dimension;
                for (size_t a = 0; a < o.dimension; ++a)
                    if (!std::isfinite(sample[a])) throw std::invalid_argument("Paths must be finite");
                double total = 0;
                for (size_t j = 0; j < segments; ++j) {
                    const T* previous = sample + j * o.dimension;
                    const double step = step_variation(previous, previous + o.dimension, o.dimension);
                    total = siglasso::finite(total + step);
                }
                if (normalization_.owner) normalization_.data[i] = total;
                if (endpoint_input_) { endpoint_variation_.data[i] = total; continue; }
                if (!increments.owner) continue;
                const double reciprocal = total ? 1. / total : 0.;
                std::fill(prev_buf.begin(), prev_buf.end(), 0.);
                double norm_total = 0.;
                for (size_t j = 0; j < segments; ++j) {
                    const T* next = sample + (j + 1) * o.dimension;
                    const size_t segment = o.order == SignatureOrder::suffix ? segments - 1 - j : j;
                    double seg_max = 0.;
                    if (used_channel_map) {
                        for (size_t slot = 0; slot < active_letters.size(); ++slot) {
                            const size_t a = active_letters[slot];
                            const double delta = double(next[a]) - sample[a];
                            const double position = total ? normalized_position(delta, total, reciprocal) : 0.;
                            const double step = position - prev_buf[slot];
                            prev_buf[slot] = position;
                            increments.data[(slot * segments + segment) * o.samples + i] = step;
                        }
                    } else {
                        for (size_t a = 0; a < o.dimension; ++a) {
                            const double delta = double(next[a]) - sample[a];
                            const double position = total ? normalized_position(delta, total, reciprocal) : 0.;
                            const double step = position - prev_buf[a];
                            prev_buf[a] = position;
                            increments.data[(a * segments + segment) * o.samples + i] = step;
                            seg_max = std::max(seg_max, std::abs(step));
                        }
                    }
                    if (need_var_after) variation.data[segment * o.samples + i] = seg_max;
                    norm_total += seg_max;
                }
                if (total_variation.owner) total_variation.data[i] = norm_total;
                if (need_var_after) {
                    double tail = 0.;
                    for (size_t j = segments; j-- > 0;) {
                        after.data[j * o.samples + i] = tail;
                        tail += variation.data[j * o.samples + i];
                    }
                }
            }
        });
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
        // Compensate the combination of the four long partial sums as well.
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
    double quantized_dot(const int16_t* a, const double* b, size_t n) override {
        const hn::ScalableTag<double> tag;
        const hn::Rebind<int32_t, decltype(tag)> i32tag;
        const hn::Rebind<int16_t, decltype(tag)> i16tag;
        const size_t lanes = hn::Lanes(tag);
        auto s0 = hn::Zero(tag), s1 = s0, s2 = s0, s3 = s0;
        const auto step = [&](auto acc, size_t i) {
            const auto x = hn::PromoteTo(tag, hn::ConvertTo(hn::Rebind<float, decltype(tag)>(), hn::PromoteTo(i32tag, hn::LoadU(i16tag, a + i))));
            return hn::MulAdd(x, hn::LoadU(tag, b + i), acc);
        };
        size_t i = 0;
        for (; i + 4 * lanes <= n; i += 4 * lanes) {
            s0 = step(s0, i); s1 = step(s1, i + lanes);
            s2 = step(s2, i + 2 * lanes); s3 = step(s3, i + 3 * lanes);
        }
        auto sum = hn::Add(hn::Add(s0, s1), hn::Add(s2, s3));
        for (; i + lanes <= n; i += lanes) sum = step(sum, i);
        double out = hn::ReduceSum(tag, sum);
        for (; i < n; ++i) out += a[i] * b[i];
        return out;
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
    void parallel_for(size_t count, const std::function<void(size_t, size_t)>& fn) override {
        batch(count, fn);
    }
    void bound_dots_multi(const double* a, const double* const* bs, size_t m, size_t n, double* out) const {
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
        for (; t < m; ++t) {
            const double* bt = bs[t];
            auto s0 = hn::Zero(tag), s1 = s0;
            size_t i = 0;
            for (; i + 2 * lanes <= n; i += 2 * lanes) {
                s0 = hn::MulAdd(hn::LoadU(tag, a + i), hn::LoadU(tag, bt + i), s0);
                s1 = hn::MulAdd(hn::LoadU(tag, a + i + lanes), hn::LoadU(tag, bt + i + lanes), s1);
            }
            auto sum = hn::Add(s0, s1);
            for (; i + lanes <= n; i += lanes) sum = hn::MulAdd(hn::LoadU(tag, a + i), hn::LoadU(tag, bt + i), sum);
            double r = hn::ReduceSum(tag, sum);
            for (; i < n; ++i) r += a[i] * bt[i];
            out[t] = r;
        }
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
        auto compute = [&](uint64_t begin, uint64_t end) {
            for (size_t j = begin; j < end; ++j) {
                const auto& column = columns[j].values;
                out[j] = dot(column.data, v.data, v.size) / v.size;
            }
        };
        if (options.n_jobs == 1 || out.size() <= 1) compute(0, out.size());
        else spawn_batch_threads(out.size(), options.n_jobs, compute);
    }
    size_t panel_width() const {
        const size_t l = options.length - 1;
        if (!options.memory_limit && options.degree >= 3 && options.dimension <= 128 && l <= 32) return 4;
        return 6;
    }
    size_t panels() const {
        const size_t pw = panel_width();
        return (options.length - 1 + pw - 1) / pw;
    }
    size_t norm_index(size_t block) const {
        const auto [low, high] = alphabet[block];
        return high - low == 1 ? letter(low) : options.dimension + block - low;
    }
    // Nonnegative bfloat16 values are ordered by their unsigned encoding.
    // Round each leaf upward once. Every internal maximum then stays exact
    // in the encoded representation without accumulating quantisation error,
    // and Highway SIMD decodes uint16 -> float -> double at 2 bytes/element.
    struct PanelEnvelopes {
        std::vector<uint16_t> codes;
        std::shared_ptr<void> storage;
    };
    std::shared_ptr<PanelEnvelopes> compact_panels_;
    static double panel_value(uint16_t bits) {
        return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
    }
    static uint16_t upper_panel(double value) {
        const auto code = static_cast<uint16_t>(std::bit_cast<uint32_t>(static_cast<float>(value)) >> 16);
        return code + (panel_value(code) < value);
    }
    double compact_bound(size_t block, const float* moments, const float* moment_l2, const siglasso::Array& residual, double* majorant, double slack, double threshold) {
        const size_t n = options.samples, n_panels = panels();
        const hn::ScalableTag<double> tag;
        const hn::Rebind<float, decltype(tag)> ftag;
        const hn::Rebind<uint32_t, decltype(tag)> u32tag;
        const hn::Rebind<uint16_t, decltype(tag)> u16tag;
        const size_t lanes = hn::Lanes(tag);
        // Sum the nonnegative panel majorants once per sample using AVX2 float/bf16 decode.
        for (size_t j = 0; j < n_panels; ++j) {
            const float* moment = moments + j * n;
            const uint16_t* step = compact_panels_->codes.data() + (block * n_panels + j) * n;
            size_t i = 0;
            if (!j) {
                for (; i + lanes <= n; i += lanes) {
                    const auto m = hn::PromoteTo(tag, hn::LoadU(ftag, moment + i));
                    const auto s = hn::PromoteTo(tag, hn::BitCast(ftag, hn::ShiftLeft<16>(hn::PromoteTo(u32tag, hn::LoadU(u16tag, step + i)))));
                    hn::StoreU(hn::Mul(m, s), tag, majorant + i);
                }
                for (; i < n; ++i) majorant[i] = double(moment[i]) * panel_value(step[i]);
            } else {
                for (; i + lanes <= n; i += lanes) {
                    const auto m = hn::PromoteTo(tag, hn::LoadU(ftag, moment + i));
                    const auto s = hn::PromoteTo(tag, hn::BitCast(ftag, hn::ShiftLeft<16>(hn::PromoteTo(u32tag, hn::LoadU(u16tag, step + i)))));
                    hn::StoreU(hn::MulAdd(m, s, hn::LoadU(tag, majorant + i)), tag, majorant + i);
                }
                for (; i < n; ++i) majorant[i] += double(moment[i]) * panel_value(step[i]);
            }
        }
        // Tighten per-sample with Cauchy-Schwarz L2 moment bound: ||M||_2 * ||dx||_2.
        if (moment_l2 && terminal_sample_norms_.owner) {
            const float* bnorm = terminal_sample_norms_.data + norm_index(block) * n;
            size_t i = 0;
            for (; i + lanes <= n; i += lanes) {
                const auto cs = hn::Mul(hn::PromoteTo(tag, hn::LoadU(ftag, moment_l2 + i)),
                                        hn::PromoteTo(tag, hn::LoadU(ftag, bnorm + i)));
                hn::StoreU(hn::Min(hn::LoadU(tag, majorant + i), cs), tag, majorant + i);
            }
            for (; i < n; ++i) majorant[i] = std::min(majorant[i], double(moment_l2[i]) * double(bnorm[i]));
        }
        if (batch_absolute.empty()) {
            auto s0 = hn::Zero(tag), s1 = s0;
            size_t i = 0;
            for (; i + 2 * lanes <= n; i += 2 * lanes) {
                s0 = hn::MulAdd(hn::Abs(hn::LoadU(tag, residual.data + i)), hn::LoadU(tag, majorant + i), s0);
                s1 = hn::MulAdd(hn::Abs(hn::LoadU(tag, residual.data + i + lanes)), hn::LoadU(tag, majorant + i + lanes), s1);
            }
            auto sum = hn::Add(s0, s1);
            for (; i + lanes <= n; i += lanes)
                sum = hn::MulAdd(hn::Abs(hn::LoadU(tag, residual.data + i)), hn::LoadU(tag, majorant + i), sum);
            double maximum = hn::ReduceSum(tag, sum);
            for (; i < n; ++i) maximum += std::abs(residual.data[i]) * majorant[i];
            return maximum;
        }
        const size_t nr = batch_absolute.size();
        const double* ptrs[siglasso::max_response_batch];
        double dots[siglasso::max_response_batch];
        for (size_t t = 0; t < nr; ++t) ptrs[t] = batch_absolute[t].data;
        bound_dots_multi(majorant, ptrs, nr, n, dots);
        if (target_scaled_cut_) {
            bool all_below = true;
            double maximum = 0.;
            for (size_t t = 0; t < nr; ++t) {
                maximum = std::max(maximum, dots[t]);
                const double cand = (dots[t] + slack) * (1. + 1e-9) + 1e-14;
                if (!std::isfinite(cand) || !(cand < target_scaled_cut_[t].load(std::memory_order_relaxed)))
                    all_below = false;
            }
            if (all_below) return -1.;
            return std::max(threshold, maximum);
        }
        double maximum = 0.;
        for (size_t t = 0; t < nr; ++t) maximum = std::max(maximum, dots[t]);
        return maximum;
    }
    bool grouped_panels() const {
        return compact_panels_ && !options.memory_limit && options.degree > 4 && options.samples >= 64;
    }
    void prepare_panel_response_norms() {
        if (!grouped_panels() || batch_absolute.empty()) return;
        const size_t n = options.samples, count = panels(), targets = batch_absolute.size();
        const size_t stride = siglasso::multiply(targets, count * sample_groups);
        panel_response_norms_ = alloc(siglasso::multiply(alphabet.size(), stride));
        const double tiny = 32. * (n + 1) * std::numeric_limits<double>::min();
        batch(alphabet.size(), [&](size_t begin, size_t end) {
            auto step = alloc(n);
            const hn::ScalableTag<double> tag;
            const hn::Rebind<float, decltype(tag)> ftag;
            const hn::Rebind<uint32_t, decltype(tag)> u32tag;
            const hn::Rebind<uint16_t, decltype(tag)> u16tag;
            const size_t lanes = hn::Lanes(tag);
            for (size_t block = begin; block < end; ++block) {
                if (alphabet[block].second != alphabet[block].first + 1) continue;
                for (size_t p = 0; p < count; ++p) {
                    const auto* codes = compact_panels_->codes.data() + (block * count + p) * n;
                    size_t i = 0;
                    for (; i + lanes <= n; i += lanes)
                        hn::StoreU(hn::PromoteTo(tag, hn::BitCast(ftag, hn::ShiftLeft<16>(hn::PromoteTo(u32tag, hn::LoadU(u16tag, codes + i))))), tag, step.data + i);
                    for (; i < n; ++i) step.data[i] = panel_value(codes[i]);
                    for (size_t t = 0; t < targets; ++t) for (size_t g = 0; g < sample_groups; ++g) {
                        const size_t first = n * g / sample_groups, last = n * (g + 1) / sample_groups;
                        auto& out = panel_response_norms_.data[block * stride + (t * count + p) * sample_groups + g];
                        out = std::sqrt(weighted_square(step.data + first, batch_absolute[t].data + first, last - first) + tiny);
                    }
                }
            }
        });
        for (size_t block = alphabet.size(); block-- > 0;) {
            const auto [lo, hi] = alphabet[block];
            if (hi - lo == 1) continue;
            const auto* left = panel_response_norms_.data + (block + 1) * stride;
            const auto* right = panel_response_norms_.data + (block + 2 * ((hi - lo) / 2)) * stride;
            auto* out = panel_response_norms_.data + block * stride;
            for (size_t i = 0; i < stride; ++i) out[i] = std::max(left[i], right[i]);
        }
    }
    void prepare_compact_panels() {
        const size_t n = options.samples, l = options.length - 1, count = panels(), pw = panel_width();
        const size_t stride = siglasso::multiply(count, n);
        compact_panels_ = std::make_shared<PanelEnvelopes>();
        auto& table = *compact_panels_;
        const size_t size = siglasso::multiply(alphabet.size(), stride);
        table.storage = account(siglasso::multiply(size, sizeof(uint16_t)));
        table.codes.resize(size, 0);
        batch(alphabet.size(), [&](size_t begin, size_t end) {
            for (size_t block = begin; block < end; ++block) {
                const auto [low, high] = alphabet[block];
                if (high - low != 1) continue;
                const auto steps = channel(letter(low));
                for (size_t g = 0; g < count; ++g) {
                    auto* out = table.codes.data() + (block * count + g) * n;
                    for (size_t j = g * pw; j < std::min(l, (g + 1) * pw); ++j) {
                        const double* x = steps.values.data + j * steps.dimension * n;
                        for (size_t i = 0; i < n; ++i) out[i] = std::max(out[i], upper_panel(std::abs(x[i])));
                    }
                }
            }
        });
        for (size_t block = alphabet.size(); block-- > 0;) {
            const auto [low, high] = alphabet[block];
            if (high - low == 1) continue;
            const size_t right = block + 2 * ((low + high) / 2 - low);
            const auto* left_child = table.codes.data() + (block + 1) * stride;
            const auto* right_child = table.codes.data() + right * stride;
            auto* out = table.codes.data() + block * stride;
            for (size_t i = 0; i < stride; ++i) out[i] = std::max(left_child[i], right_child[i]);
        }
    }
    void order_channel_groups() {
        const size_t d = options.dimension;
        const bool adaptive = options.order == SignatureOrder::adaptive;
        const bool permuted = adaptive || options.order == SignatureOrder::energy || options.order == SignatureOrder::profile;
        if (permuted) {
            ordered_letters_.resize(d);
            std::iota(ordered_letters_.begin(), ordered_letters_.end(), 0);
            letter_order = ordered_letters_.data();
        }
        const auto* profile = channel_group_norms_.data;
        auto energy = alloc(d);
        for (size_t a = 0; a < d; ++a)
            energy.data[a] = bound_dot(profile + a * sample_groups, profile + a * sample_groups, sample_groups);
        std::vector<size_t> best_order;
        double best_cost = std::numeric_limits<double>::infinity();
        const auto test_order = [&] {
            double cost = 0.;
            for (const auto& [lo, hi] : alphabet) {
                if (hi - lo == 1) continue;
                std::array<double, sample_groups> largest{};
                double total = 0.;
                for (size_t p = lo; p < hi; ++p) {
                    const auto* v = profile + ordered_letters_[p] * sample_groups;
                    for (size_t g = 0; g < sample_groups; ++g) {
                        largest[g] = std::max(largest[g], v[g]); total += v[g];
                    }
                }
                cost += (hi - lo) * std::accumulate(largest.begin(), largest.end(), 0.) - total;
            }
            if (best_order.empty() || cost < best_cost) { best_cost = cost; best_order = ordered_letters_; }
        };
        if (adaptive) test_order();
        if (adaptive || options.order == SignatureOrder::energy) {
            std::sort(ordered_letters_.begin(), ordered_letters_.end(), [&](size_t a, size_t b) {
                return energy.data[a] == energy.data[b] ? a < b : energy.data[a] > energy.data[b];
            });
            if (adaptive) test_order();
        }
        if (adaptive || options.order == SignatureOrder::profile) {
            // Partition the channel norm profiles at the median on their widest axis.
            for (const auto& [low, high] : alphabet) {
                if (high - low <= 1) continue;
                size_t axis = 0;
                double widest = -1.;
                for (size_t g = 0; g < sample_groups; ++g) {
                    double lower = std::numeric_limits<double>::infinity(), upper = 0.;
                    for (size_t p = low; p < high; ++p) {
                        const double value = profile[ordered_letters_[p] * sample_groups + g];
                        lower = std::min(lower, value); upper = std::max(upper, value);
                    }
                    if (upper - lower > widest) { widest = upper - lower; axis = g; }
                }
                auto first = ordered_letters_.begin();
                std::nth_element(first + low, first + low + (high - low) / 2, first + high, [&](size_t a, size_t b) {
                    const double x = profile[a * sample_groups + axis], y = profile[b * sample_groups + axis];
                    return x == y ? a < b : x > y;
                });
            }
            if (adaptive) {
                test_order();
                ordered_letters_.swap(best_order);
                letter_order = ordered_letters_.data();
            }
        }
        if (permuted && channels_ready_) {
            rank_of_letter_.resize(d);
            for (size_t rank = 0; rank < d; ++rank) rank_of_letter_[letter(rank)] = rank;
            for (auto& shard : cold_) shard.first = SIZE_MAX;
        }
        root_work_.resize(alphabet.size());
        for (size_t block = alphabet.size(); block-- > 0;) {
            const auto [lo, hi] = alphabet[block];
            root_work_[block] = hi - lo == 1 ? energy.data[letter(lo)]
                : root_work_[block + 1] + root_work_[block + 2 * ((hi - lo) / 2)];
        }
    }
    // First and last order-statistic marginals on the variation simplex.
    void prepare_endpoint_geometry() {
        const size_t n = options.samples, l = options.length - 1, d = options.dimension, m = options.degree;
        endpoints_ = std::make_shared<EndpointGeometry>();
        auto& e = *endpoints_;
        e.first_degree = std::max<size_t>(3, m - 2);
        const size_t levels = m - e.first_degree + 1;
        const size_t size = siglasso::multiply(levels, siglasso::multiply(d, n));
        e.storage = account(siglasso::multiply(2 * sizeof(float), size));
        e.left.resize(size); e.right.resize(size);
        e.groups = alloc(siglasso::multiply(levels * sample_groups, alphabet.size()));
        const double error = siglasso::terminal_roundoff(m, n, l);
        const auto upward = [](double x) {
            const auto v = static_cast<float>(x);
            return v < x ? std::nextafter(v, std::numeric_limits<float>::infinity()) : v;
        };
        batch(d, [&](size_t low, size_t high) {
            for (size_t c = low; c < high; ++c) {
                const auto dx = channel(c);
                for (size_t i = 0; i < n; ++i) {
                    double end = 0.;
                    for (size_t j = 0; j < l; ++j) end += dx.values.data[j * dx.dimension * n + i];
                    double x = 0., v = 0.;
                    std::array<double, 3> left{}, right{};
                    for (size_t j = 0; j < l; ++j) {
                        const double next = x + dx.values.data[j * dx.dimension * n + i];
                        const double y = end - x, y1 = end - next;
                        const double dv = variation.data[j * n + i], tail = after.data[j * n + i];
                        const double sx = (x + next) * (x + next), sy = (y + y1) * (y + y1);
                        // Integrals of (1-t) and t against the squared linear excursion.
                        const double x0 = dv / 12 * (sx + 2 * x * x), x1 = dv / 12 * (sx + 2 * next * next);
                        const double y0 = dv / 12 * (sy + 2 * y * y), yr = dv / 12 * (sy + 2 * y1 * y1);
                        const size_t power = e.first_degree - 3;
                        double wl = power ? std::pow(tail + dv, power) : 1., wr = power ? std::pow(tail, power) : 1.;
                        double vl = power ? std::pow(v, power) : 1., vr = power ? std::pow(v + dv, power) : 1.;
                        for (size_t s = 0; s < levels; ++s) {
                            left[s] += wl * x0 + wr * x1; right[s] += vl * y0 + vr * yr;
                            wl *= tail + dv; wr *= tail; vl *= v; vr *= v + dv;
                        }
                        x = next; v += dv;
                    }
                    for (size_t s = 0; s < levels; ++s) {
                        const size_t k = e.first_degree + s - 2, at = (s * d + c) * n + i;
                        const double pad = error * std::pow(v, 1. + .5 * k);
                        e.left[at] = upward(std::sqrt(k * left[s]) * (1 + error) + pad);
                        e.right[at] = upward(std::sqrt(k * right[s]) * (1 + error) + pad);
                    }
                }
            }
        });
        for (size_t s = 0; s < levels; ++s) for (size_t block = alphabet.size(); block-- > 0;) {
            const auto [lo, hi] = alphabet[block];
            auto* dst = e.groups.data + (s * alphabet.size() + block) * sample_groups;
            if (hi - lo == 1) {
                const float* right = e.right.data() + (s * d + lo) * n;
                for (size_t g = 0; g < sample_groups; ++g) {
                    double v = 0.;
                    for (size_t i = n * g / sample_groups; i < n * (g + 1) / sample_groups; ++i)
                        v += double(right[i]) * right[i];
                    dst[g] = std::sqrt(v);
                }
            } else {
                const size_t offset = 2 * ((hi - lo) / 2) * sample_groups;
                for (size_t g = 0; g < sample_groups; ++g) dst[g] = std::max(dst[g + sample_groups], dst[g + offset]);
            }
        }
    }
    const EndpointMask* endpoint_mask(size_t a, size_t degree, const siglasso::Array& r, double threshold) {
        if (!endpoints_ || degree < endpoints_->first_degree) return nullptr;
        const auto& e = *endpoints_;
        const size_t n = options.samples, d = options.dimension, s = degree - e.first_degree;
        auto& mask = endpoint_masks_[s];
        if (mask.anchor == a && mask.threshold <= threshold) return &mask;
        mask.anchor = a; mask.threshold = threshold; mask.omitted = 0.;
        if (!mask.storage) mask.storage = account(siglasso::multiply(d + 1, sizeof(size_t)));
        mask.counts.assign(d + 1, 0);
        const size_t targets = std::max<size_t>(1, batch_absolute.size());
        if (endpoint_weights_.size < targets * n) endpoint_weights_ = alloc(targets * n);
        const float* left = e.left.data() + (s * d + a) * n;
        std::array<std::array<double, sample_groups>, siglasso::max_response_batch> groups{};
        for (size_t t = 0; t < targets; ++t) {
            const auto* residual = batch_absolute.empty() ? r.data : batch_absolute[t].data;
            double* out = endpoint_weights_.data + t * n;
            for (size_t i = 0; i < n; ++i) out[i] = std::abs(residual[i]) * left[i];
            for (size_t g = 0; g < sample_groups; ++g) {
                const size_t first = n * g / sample_groups, end = n * (g + 1) / sample_groups;
                groups[t][g] = std::sqrt(bound_dot(out + first, out + first, end - first));
            }
        }
        const double error = siglasso::terminal_roundoff(degree, n, options.length - 1);
        const double scale = double(degree * (degree - 1)) / n * (1. + error);
        const double slack = error * residual_mass_ / n + 1e-15;
        if (!std::isfinite(scale) || !std::isfinite(slack)) { mask.anchor = SIZE_MAX; return nullptr; }
        for (size_t block = 0; block < alphabet.size();) {
            const auto [lo, hi] = alphabet[block];
            const auto* radii = e.groups.data + (s * alphabet.size() + block) * sample_groups;
            double bound = 0.;
            for (size_t t = 0; t < targets; ++t) {
                bound = std::max(bound, bound_dot(groups[t].data(), radii, sample_groups) * scale + slack);
                if (bound >= threshold) break;
            }
            if (bound < threshold) {
                mask.omitted = std::max(mask.omitted, bound);
                block += 2 * (hi - lo) - 1;
                continue;
            }
            if (hi - lo == 1) {
                const float* right = e.right.data() + (s * d + lo) * n;
                bound = 0.;
                for (size_t t = 0; t < targets; ++t) {
                    bound = std::max(bound, bound_dot(right, endpoint_weights_.data + t * n, n) * scale + slack);
                    if (bound >= threshold) break;
                }
                if (bound < threshold) mask.omitted = std::max(mask.omitted, bound);
                else mask.counts[hi] = 1;
            }
            ++block;
        }
        std::partial_sum(mask.counts.begin(), mask.counts.end(), mask.counts.begin());
        return &mask;
    }
    void prepare() override {
        if (endpoint_input_) return;
        const size_t n = options.samples, l = options.length - 1, d = options.dimension;
        prepare_channels();
        if (options.lyndon_products || options.selected_only) return;
        prepare_alphabet();
        if (options.order == SignatureOrder::outside && options.degree >= 3 && l) {
            prepare_endpoint_geometry();
            variation = {}; after = {};
        }
        terminal_sample_norms_ = alloc_float(siglasso::multiply(n, alphabet.size()));
        if (l && (!options.memory_limit || siglasso::multiply(n, alphabet.size()) * sizeof(float) <= budget->available() / 8))
            tail_l2_norms_ = alloc_float(siglasso::multiply(n, alphabet.size()));
        if (joint_search_enabled() && options.order == SignatureOrder::outside && options.degree > 4 &&
            d >= 24 && !options.memory_limit && l)
            tail_bounds_ = alloc_float(siglasso::multiply(2 * d, n));
        if (options.terminal == TerminalBound::projected && l) {
            leaf_boxes_ = alloc_float(siglasso::multiply(leaf_planes * d, n));
            if (alphabet.size() > d)
                projection_boxes_ = alloc_float(siglasso::multiply(box_planes * (alphabet.size() - d), n));
        }
        if (options.terminal == TerminalBound::primitive && l)
            primitive_norms_ = alloc_float(siglasso::multiply(2, terminal_sample_norms_.size));
        const double error = siglasso::terminal_roundoff(0, n * l, l);
        const double sqrt_l = std::sqrt(static_cast<double>(l));
        const bool need_tail_pass = l && (tail_l2_norms_.owner || primitive_norms_.owner || tail_bounds_.owner);
        batch(n, [&](uint64_t begin, uint64_t end) {
            const size_t count = end - begin;
            std::vector<double> tmp_norm(count), tmp_tail(need_tail_pass ? count : 0), tmp_end(need_tail_pass ? count : 0);
            std::vector<double> tmp_max_tail(tail_bounds_.owner ? count : 0), tmp_max_step(tail_bounds_.owner ? count : 0);
            std::vector<double> tmp_rem(leaf_boxes_.owner ? count : 0);
            std::vector<double> tmp_mean(leaf_boxes_.owner ? count : 0);
            for (size_t a = 0; a < d; ++a) {
                const auto steps = channel(a);
                float* norms_out = terminal_sample_norms_.data + a * n;
                std::fill(tmp_norm.begin(), tmp_norm.end(), 0.);
                for (size_t j = 0; j < l; ++j) {
                    const double* dx = steps.values.data + j * steps.dimension * n;
                    for (size_t k = 0; k < count; ++k) {
                        const double v = dx[begin + k];
                        tmp_norm[k] += v * v;
                    }
                }
                for (size_t k = 0; k < count; ++k) {
                    tmp_norm[k] = std::sqrt(tmp_norm[k] + 32. * (l + 1) * std::numeric_limits<double>::min()) * (1 + error);
                    norms_out[begin + k] = upper_float(tmp_norm[k]);
                }
                if (need_tail_pass) {
                    std::fill(tmp_end.begin(), tmp_end.end(), 0.);
                    std::fill(tmp_tail.begin(), tmp_tail.end(), 0.);
                    if (tail_bounds_.owner) {
                        std::fill(tmp_max_tail.begin(), tmp_max_tail.end(), 0.);
                        std::fill(tmp_max_step.begin(), tmp_max_step.end(), 0.);
                    }
                    for (size_t j = l; j-- > 0;) {
                        const double* dx = steps.values.data + j * steps.dimension * n;
                        if (tail_bounds_.owner) {
                            for (size_t k = 0; k < count; ++k) {
                                const double v = dx[begin + k];
                                tmp_max_tail[k] = std::max(tmp_max_tail[k], std::abs(tmp_end[k]));
                                tmp_max_step[k] = std::max(tmp_max_step[k], std::abs(v));
                                tmp_end[k] += v;
                                if (j) tmp_tail[k] += tmp_end[k] * tmp_end[k];
                            }
                        } else {
                            for (size_t k = 0; k < count; ++k) {
                                tmp_end[k] += dx[begin + k];
                                if (j) tmp_tail[k] += tmp_end[k] * tmp_end[k];
                            }
                        }
                    }
                    float* tail_out = tail_l2_norms_.owner ? tail_l2_norms_.data + a * n : nullptr;
                    float* prim_end = primitive_norms_.owner ? primitive_norms_.data + 2 * a * n : nullptr;
                    float* prim_norm = prim_end ? prim_end + n : nullptr;
                    float* tb_out = tail_bounds_.owner ? tail_bounds_.data + 2 * a * n : nullptr;
                    float* sb_out = tb_out ? tb_out + n : nullptr;
                    for (size_t k = 0; k < count; ++k) {
                        const double pad = error * sqrt_l * tmp_norm[k];
                        if (tail_out) {
                            const double t0_sq = tmp_end[k] * tmp_end[k];
                            const double full_tail = std::sqrt(tmp_tail[k] + t0_sq) * (1 + error) + sqrt_l * pad;
                            tail_out[begin + k] = upper_float(full_tail);
                        }
                        if (prim_end) {
                            prim_end[begin + k] = upper_float(std::abs(tmp_end[k]) + pad);
                            prim_norm[begin + k] = upper_float(std::sqrt(tmp_tail[k]) * (1 + error) + sqrt_l * pad);
                        }
                        if (tb_out) {
                            tb_out[begin + k] = upper_float(tmp_max_tail[k] + pad);
                            sb_out[begin + k] = upper_float(tmp_max_step[k]);
                        }
                    }
                }
                if (leaf_boxes_.owner) {
                    float* box = leaf_boxes_.data + leaf_planes * a * n;
                    float* remainder = box + projection_panels * n;
                    std::fill(tmp_rem.begin(), tmp_rem.end(), 0.);
                    for (size_t p = 0; p < projection_panels; ++p) {
                        const auto first = p * l / projection_panels, stop = (p + 1) * l / projection_panels;
                        const size_t plen = std::max<size_t>(1, stop - first);
                        float* mean_out = box + p * n;
                        std::fill(tmp_mean.begin(), tmp_mean.end(), 0.);
                        for (size_t j = first; j < stop; ++j) {
                            const auto* dx = steps.values.data + j * steps.dimension * n;
                            for (size_t k = 0; k < count; ++k) tmp_mean[k] += dx[begin + k];
                        }
                        for (size_t k = 0; k < count; ++k) {
                            tmp_mean[k] /= static_cast<double>(plen);
                            const float mf = static_cast<float>(tmp_mean[k]);
                            mean_out[begin + k] = mf;
                            // Exact Pythagorean identity accounts for rounding mean to float32.
                            const double diff = tmp_mean[k] - double(mf);
                            tmp_rem[k] += static_cast<double>(plen) * diff * diff;
                        }
                        for (size_t j = first; j < stop; ++j) {
                            const auto* dx = steps.values.data + j * steps.dimension * n;
                            for (size_t k = 0; k < count; ++k) {
                                const double delta = dx[begin + k] - tmp_mean[k];
                                tmp_rem[k] += delta * delta;
                            }
                        }
                    }
                    for (size_t k = 0; k < count; ++k)
                        remainder[begin + k] = upper_float(std::sqrt(tmp_rem[k] + std::numeric_limits<double>::min()) * (1 + error));
                }
            }
        });
        const bool grouped = options.grouped_terminals();
        channel_group_norms_ = alloc((grouped ? alphabet.size() : d) * sample_groups);
        for (size_t a = 0; a < d; ++a) for (size_t g = 0; g < sample_groups; ++g) {
            double sum = 0;
            for (size_t i = n * g / sample_groups; i < n * (g + 1) / sample_groups; ++i) {
                const double value = terminal_sample_norms_.data[a * n + i];
                sum += value * value;
            }
            channel_group_norms_.data[a * sample_groups + g] = std::sqrt(sum + 32. * (n + 1) * std::numeric_limits<double>::min());
        }
        if (options.order == SignatureOrder::energy || options.order == SignatureOrder::profile ||
            options.order == SignatureOrder::balanced || options.order == SignatureOrder::outside ||
            options.order == SignatureOrder::adaptive) order_channel_groups();
        batch(n, [&](uint64_t begin, uint64_t end) {
            for (size_t block = alphabet.size(); block-- > 0;) {
                const auto [low, high] = alphabet[block];
                const size_t right = block + 2 * ((low + high) / 2 - low);
                if (high - low == 1) continue;
                const size_t dst = norm_index(block), left = norm_index(block + 1), other = norm_index(right);
                for (size_t i = begin; i < end; ++i) terminal_sample_norms_.data[dst * n + i] = std::max(
                    terminal_sample_norms_.data[left * n + i], terminal_sample_norms_.data[other * n + i]);
                if (tail_l2_norms_.owner) {
                    for (size_t i = begin; i < end; ++i) tail_l2_norms_.data[dst * n + i] = std::max(
                        tail_l2_norms_.data[left * n + i], tail_l2_norms_.data[other * n + i]);
                }
                if (primitive_norms_.owner) for (size_t p = 0; p < 2; ++p) {
                    auto* table = primitive_norms_.data + p * n;
                    for (size_t i = begin; i < end; ++i)
                        table[2 * dst * n + i] = std::max(table[2 * left * n + i], table[2 * other * n + i]);
                }
                if (projection_boxes_.owner) {
                    const bool left_leaf = left < d, other_leaf = other < d;
                    const float* x = left_leaf ? leaf_boxes_.data + leaf_planes * left * n
                                               : projection_boxes_.data + box_planes * (left - d) * n;
                    const float* y = other_leaf ? leaf_boxes_.data + leaf_planes * other * n
                                                : projection_boxes_.data + box_planes * (other - d) * n;
                    float* box = projection_boxes_.data + box_planes * (dst - d) * n;
                    for (size_t p = 0; p < projection_panels; ++p) for (size_t i = begin; i < end; ++i) {
                        const double xm = left_leaf ? double(x[p * n + i]) : double(x[2 * p * n + i]);
                        const double xw = left_leaf ? 0. : double(x[(2 * p + 1) * n + i]);
                        const double ym = other_leaf ? double(y[p * n + i]) : double(y[2 * p * n + i]);
                        const double yw = other_leaf ? 0. : double(y[(2 * p + 1) * n + i]);
                        const double lower = std::min(xm - xw, ym - yw);
                        const double upper = std::max(xm + xw, ym + yw);
                        const float mid = static_cast<float>(std::midpoint(lower, upper));
                        const size_t j = 2 * p * n + i;
                        box[j] = mid;
                        box[n + j] = upper_float(std::max(upper - double(mid), double(mid) - lower));
                    }
                    const float* xrem = x + (left_leaf ? projection_panels : box_planes - 1) * n;
                    const float* yrem = y + (other_leaf ? projection_panels : box_planes - 1) * n;
                    float* brem = box + (box_planes - 1) * n;
                    for (size_t i = begin; i < end; ++i) brem[i] = std::max(xrem[i], yrem[i]);
                }
            }
        });
        if (grouped) for (size_t block = alphabet.size(); block-- > 0;) {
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
    // Only q = 1..m-1 are stored; q = 0 is the exact scalar constant 1 / weights[a].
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
        const double eps = std::numeric_limits<double>::epsilon();
        const double eps1 = 16. * static_cast<double>(l + 2) * eps;
        const double eps2 = 32. * static_cast<double>(l + 2) * static_cast<double>(l + 2) * eps;
        const double eps3 = 64. * static_cast<double>(l + 2) * static_cast<double>(l + 2) * eps;
        const uint64_t work2 = uint64_t(n) * d * d * l;
        const uint64_t work3 = work2 * d;
        const bool exact2 = !options.memory_limit && (m >= 4 || (m == 3 && options.exact_degree)) && d <= 64 && work2 <= 20000000ULL;
        const bool exact3 = exact2 && (m >= 5 || (m == 4 && options.exact_degree)) && d <= 20 && work3 <= 15000000ULL;
        const size_t q_exact = exact3 ? 3 : (exact2 ? 2 : 1);
        const hn::ScalableTag<double> tag;
        const hn::Rebind<float, decltype(tag)> ftag;
        const size_t lanes = hn::Lanes(tag);
        const auto vup_mul = hn::Set(tag, 1.0 + 1.5e-7);
        const auto vup_add = hn::Set(tag, 1e-37);
        const auto to_up_f = [&](auto v) { return hn::DemoteTo(ftag, hn::MulAdd(v, vup_mul, vup_add)); };

        // Tile samples in L1-friendly blocks (B <= 32) so AVX2 runs innermost over samples.
        const size_t tile_b = 32;
        const size_t n_tiles = (n + tile_b - 1) / tile_b;
        batch(n_tiles, [&](uint64_t t_begin, uint64_t t_end) {
            std::vector<double> dx_tile(exact2 ? d * l * tile_b : 0);
            std::vector<double> stail1(exact2 ? l * tile_b : 0), atail1(exact2 ? l * tile_b : 0);
            std::vector<double> T1_1(exact2 ? l * tile_b : 0), A1_1(exact2 ? l * tile_b : 0);
            std::vector<double> T2_all(exact3 ? (m - 2) * l * tile_b : 0), A2_all(exact3 ? (m - 2) * l * tile_b : 0);
            std::vector<double> st_v(tile_b), at_v(tile_b);
            for (size_t tid = t_begin; tid < t_end; ++tid) {
                const size_t i0 = tid * tile_b;
                const size_t B = std::min(tile_b, n - i0);
                if (exact2) {
                    for (size_t c = 0; c < d; ++c) {
                        const auto steps = channel(c);
                        double* dst = dx_tile.data() + c * l * B;
                        for (size_t j = 0; j < l; ++j)
                            std::memcpy(dst + j * B, steps.values.data + j * steps.dimension * n + i0, B * sizeof(double));
                    }
                    const auto veps1 = hn::Set(tag, eps1), veps2 = hn::Set(tag, eps2), veps3 = hn::Set(tag, eps3);
                    const auto vhalf = hn::Set(tag, 0.5);
                    for (size_t c2 = 0; c2 < d; ++c2) {
                        const double* x2 = dx_tile.data() + c2 * l * B;
                        std::fill_n(st_v.data(), B, 0.);
                        std::fill_n(at_v.data(), B, 0.);
                        for (size_t j = l; j-- > 0;) {
                            const double* dx2p = x2 + j * B;
                            double* st1p = stail1.data() + j * B;
                            double* at1p = atail1.data() + j * B;
                            double* t1p = T1_1.data() + j * B;
                            double* a1p = A1_1.data() + j * B;
                            std::memcpy(st1p, st_v.data(), B * sizeof(double));
                            std::memcpy(at1p, at_v.data(), B * sizeof(double));
                            size_t k = 0;
                            for (; k + lanes <= B; k += lanes) {
                                const auto dx2 = hn::LoadU(tag, dx2p + k), adx2 = hn::Abs(dx2);
                                const auto st = hn::LoadU(tag, st_v.data() + k), at = hn::LoadU(tag, at_v.data() + k);
                                hn::StoreU(hn::MulAdd(dx2, vhalf, st), tag, t1p + k);
                                hn::StoreU(hn::MulAdd(adx2, vhalf, at), tag, a1p + k);
                                hn::StoreU(hn::Add(st, dx2), tag, st_v.data() + k);
                                hn::StoreU(hn::Add(at, adx2), tag, at_v.data() + k);
                            }
                            for (; k < B; ++k) {
                                const double dx2 = dx2p[k], adx2 = std::abs(dx2);
                                t1p[k] = dx2 * 0.5 + st_v[k]; a1p[k] = adx2 * 0.5 + at_v[k];
                                st_v[k] += dx2; at_v[k] += adx2;
                            }
                            for (size_t a = 1; a + 1 <= m; ++a) {
                                float* out = tt_suffix_.data + (suffix_plane(1, a) * l + j) * n + i0;
                                const double inv_a1 = 1. / weights[a + 1], inv_a = 1. / weights[a];
                                const auto via1 = hn::Set(tag, inv_a1), via = hn::Set(tag, inv_a);
                                size_t kk = 0;
                                for (; kk + lanes <= B; kk += lanes) {
                                    const auto dx2 = hn::LoadU(tag, dx2p + kk), adx2 = hn::Abs(dx2);
                                    const auto st = hn::LoadU(tag, st1p + kk), at = hn::LoadU(tag, at1p + kk);
                                    const auto val = hn::MulAdd(dx2, via1, hn::Mul(st, via));
                                    const auto err = hn::Mul(veps1, hn::MulAdd(adx2, via1, hn::Mul(at, via)));
                                    const auto cand = to_up_f(hn::Add(hn::Abs(val), err));
                                    hn::StoreU(hn::Max(hn::LoadU(ftag, out + kk), cand), ftag, out + kk);
                                }
                                for (; kk < B; ++kk) {
                                    const double dx2 = dx2p[kk], adx2 = std::abs(dx2);
                                    const double val = dx2 * inv_a1 + st1p[kk] * inv_a;
                                    const double err = eps1 * (adx2 * inv_a1 + at1p[kk] * inv_a);
                                    out[kk] = std::max(out[kk], upper_float(siglasso::finite(std::abs(val) + err)));
                                }
                            }
                        }
                        for (size_t c1 = 0; c1 < d; ++c1) {
                            const double* x1 = dx_tile.data() + c1 * l * B;
                            std::fill_n(st_v.data(), B, 0.);
                            std::fill_n(at_v.data(), B, 0.);
                            for (size_t j = l; j-- > 0;) {
                                const double* dx1p = x1 + j * B;
                                const double* dx2p = x2 + j * B;
                                const double* st1p = stail1.data() + j * B;
                                const double* at1p = atail1.data() + j * B;
                                for (size_t a = 1; a + 2 <= m; ++a) {
                                    float* out = tt_suffix_.data + (suffix_plane(2, a) * l + j) * n + i0;
                                    const double inv_a2 = 1. / weights[a + 2], inv_a1 = 1. / weights[a + 1], inv_a = 1. / weights[a];
                                    const auto via2 = hn::Set(tag, inv_a2), via1 = hn::Set(tag, inv_a1), via = hn::Set(tag, inv_a);
                                    double* t2p = exact3 ? T2_all.data() + ((a - 1) * l + j) * B : nullptr;
                                    double* a2p = exact3 ? A2_all.data() + ((a - 1) * l + j) * B : nullptr;
                                    size_t kk = 0;
                                    for (; kk + lanes <= B; kk += lanes) {
                                        const auto dx1 = hn::LoadU(tag, dx1p + kk), adx1 = hn::Abs(dx1);
                                        const auto dx2 = hn::LoadU(tag, dx2p + kk), adx2 = hn::Abs(dx2);
                                        const auto t1n = hn::MulAdd(dx2, via2, hn::Mul(hn::LoadU(tag, st1p + kk), via1));
                                        const auto a1n = hn::MulAdd(adx2, via2, hn::Mul(hn::LoadU(tag, at1p + kk), via1));
                                        const auto val = hn::MulAdd(dx1, t1n, hn::Mul(hn::LoadU(tag, st_v.data() + kk), via));
                                        const auto asum = hn::MulAdd(adx1, a1n, hn::Mul(hn::LoadU(tag, at_v.data() + kk), via));
                                        const auto cand = to_up_f(hn::MulAdd(veps2, asum, hn::Abs(val)));
                                        hn::StoreU(hn::Max(hn::LoadU(ftag, out + kk), cand), ftag, out + kk);
                                        if (t2p) { hn::StoreU(val, tag, t2p + kk); hn::StoreU(asum, tag, a2p + kk); }
                                    }
                                    for (; kk < B; ++kk) {
                                        const double dx1 = dx1p[kk], adx1 = std::abs(dx1);
                                        const double dx2 = dx2p[kk], adx2 = std::abs(dx2);
                                        const double val = dx1 * (dx2 * inv_a2 + st1p[kk] * inv_a1) + st_v[kk] * inv_a;
                                        const double asum = adx1 * (adx2 * inv_a2 + at1p[kk] * inv_a1) + at_v[kk] * inv_a;
                                        out[kk] = std::max(out[kk], upper_float(siglasso::finite(std::abs(val) + eps2 * asum)));
                                        if (t2p) { t2p[kk] = val; a2p[kk] = asum; }
                                    }
                                }
                                const double* t1p = T1_1.data() + j * B;
                                const double* a1p = A1_1.data() + j * B;
                                size_t kk = 0;
                                for (; kk + lanes <= B; kk += lanes) {
                                    const auto dx1 = hn::LoadU(tag, dx1p + kk), adx1 = hn::Abs(dx1);
                                    hn::StoreU(hn::MulAdd(dx1, hn::LoadU(tag, t1p + kk), hn::LoadU(tag, st_v.data() + kk)), tag, st_v.data() + kk);
                                    hn::StoreU(hn::MulAdd(adx1, hn::LoadU(tag, a1p + kk), hn::LoadU(tag, at_v.data() + kk)), tag, at_v.data() + kk);
                                }
                                for (; kk < B; ++kk) {
                                    st_v[kk] += dx1p[kk] * t1p[kk];
                                    at_v[kk] += std::abs(dx1p[kk]) * a1p[kk];
                                }
                            }
                            if (exact3) {
                                for (size_t c0 = 0; c0 < d; ++c0) {
                                    const double* x0 = dx_tile.data() + c0 * l * B;
                                    std::fill_n(st_v.data(), B, 0.);
                                    std::fill_n(at_v.data(), B, 0.);
                                    for (size_t j = l; j-- > 0;) {
                                        const double* dx0p = x0 + j * B;
                                        for (size_t a = 1; a + 3 <= m; ++a) {
                                            float* out = tt_suffix_.data + (suffix_plane(3, a) * l + j) * n + i0;
                                            const double* t2p = T2_all.data() + (a * l + j) * B;
                                            const double* a2p = A2_all.data() + (a * l + j) * B;
                                            const double inv_a = 1. / weights[a];
                                            const auto via = hn::Set(tag, inv_a);
                                            size_t kk = 0;
                                            for (; kk + lanes <= B; kk += lanes) {
                                                const auto dx0 = hn::LoadU(tag, dx0p + kk), adx0 = hn::Abs(dx0);
                                                const auto val = hn::MulAdd(dx0, hn::LoadU(tag, t2p + kk), hn::Mul(hn::LoadU(tag, st_v.data() + kk), via));
                                                const auto asum = hn::MulAdd(adx0, hn::LoadU(tag, a2p + kk), hn::Mul(hn::LoadU(tag, at_v.data() + kk), via));
                                                const auto cand = to_up_f(hn::MulAdd(veps3, asum, hn::Abs(val)));
                                                hn::StoreU(hn::Max(hn::LoadU(ftag, out + kk), cand), ftag, out + kk);
                                            }
                                            for (; kk < B; ++kk) {
                                                const double dx0 = dx0p[kk], adx0 = std::abs(dx0);
                                                const double val = dx0 * t2p[kk] + st_v[kk] * inv_a;
                                                const double asum = adx0 * a2p[kk] + at_v[kk] * inv_a;
                                                out[kk] = std::max(out[kk], upper_float(siglasso::finite(std::abs(val) + eps3 * asum)));
                                            }
                                        }
                                        const double* t20 = T2_all.data() + j * B;
                                        const double* a20 = A2_all.data() + j * B;
                                        size_t kk = 0;
                                        for (; kk + lanes <= B; kk += lanes) {
                                            const auto dx0 = hn::LoadU(tag, dx0p + kk), adx0 = hn::Abs(dx0);
                                            hn::StoreU(hn::MulAdd(dx0, hn::LoadU(tag, t20 + kk), hn::LoadU(tag, st_v.data() + kk)), tag, st_v.data() + kk);
                                            hn::StoreU(hn::MulAdd(adx0, hn::LoadU(tag, a20 + kk), hn::LoadU(tag, at_v.data() + kk)), tag, at_v.data() + kk);
                                        }
                                        for (; kk < B; ++kk) {
                                            st_v[kk] += dx0p[kk] * t20[kk];
                                            at_v[kk] += std::abs(dx0p[kk]) * a20[kk];
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    const auto veps1 = hn::Set(tag, eps1);
                    for (size_t c = 0; c < d; ++c) {
                        const auto steps = channel(letter(c));
                        std::fill_n(st_v.data(), B, 0.);
                        std::fill_n(at_v.data(), B, 0.);
                        for (size_t j = l; j-- > 0;) {
                            const double* dxp = steps.values.data + j * steps.dimension * n + i0;
                            for (size_t a = 1; a + 1 <= m; ++a) {
                                float* out = tt_suffix_.data + (suffix_plane(1, a) * l + j) * n + i0;
                                const double inv_a1 = 1. / weights[a + 1], inv_a = 1. / weights[a];
                                const auto via1 = hn::Set(tag, inv_a1), via = hn::Set(tag, inv_a);
                                size_t kk = 0;
                                for (; kk + lanes <= B; kk += lanes) {
                                    const auto dx = hn::LoadU(tag, dxp + kk), adx = hn::Abs(dx);
                                    const auto st = hn::LoadU(tag, st_v.data() + kk), at = hn::LoadU(tag, at_v.data() + kk);
                                    const auto val = hn::MulAdd(dx, via1, hn::Mul(st, via));
                                    const auto err = hn::Mul(veps1, hn::MulAdd(adx, via1, hn::Mul(at, via)));
                                    const auto cand = to_up_f(hn::Add(hn::Abs(val), err));
                                    hn::StoreU(hn::Max(hn::LoadU(ftag, out + kk), cand), ftag, out + kk);
                                }
                                for (; kk < B; ++kk) {
                                    const double dx = dxp[kk], adx = std::abs(dx);
                                    const double val = dx * inv_a1 + st_v[kk] * inv_a;
                                    const double err = eps1 * (adx * inv_a1 + at_v[kk] * inv_a);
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
                }
                for (size_t q = q_exact + 1; q < m; ++q) {
                    for (size_t c = 0; c < d; ++c) {
                        const auto steps = channel(letter(c));
                        std::fill_n(st_v.data(), B, 0.);
                        for (size_t j = l; j-- > 0;) {
                            const double* dxp = steps.values.data + j * steps.dimension * n + i0;
                            for (size_t a = 1; a + q <= m; ++a) {
                                float* out = tt_suffix_.data + (suffix_plane(q, a) * l + j) * n + i0;
                                const float* nextp = tt_suffix_.data + (suffix_plane(q - 1, a + 1) * l + j) * n + i0;
                                const double inv_a = 1. / weights[a];
                                const auto via = hn::Set(tag, inv_a);
                                size_t kk = 0;
                                for (; kk + lanes <= B; kk += lanes) {
                                    const auto inc = hn::Abs(hn::LoadU(tag, dxp + kk));
                                    const auto nxt = hn::PromoteTo(tag, hn::LoadU(ftag, nextp + kk));
                                    const auto cand = to_up_f(hn::MulAdd(inc, nxt, hn::Mul(hn::LoadU(tag, st_v.data() + kk), via)));
                                    hn::StoreU(hn::Max(hn::LoadU(ftag, out + kk), cand), ftag, out + kk);
                                }
                                for (; kk < B; ++kk) {
                                    const double inc = std::abs(dxp[kk]);
                                    out[kk] = std::max(out[kk], upper_float(siglasso::finite(inc * double(nextp[kk]) + st_v[kk] * inv_a)));
                                }
                            }
                            const float* p1 = tt_suffix_.data + (suffix_plane(q - 1, 1) * l + j) * n + i0;
                            size_t kk = 0;
                            for (; kk + lanes <= B; kk += lanes) {
                                const auto inc = hn::Abs(hn::LoadU(tag, dxp + kk));
                                hn::StoreU(hn::MulAdd(inc, hn::PromoteTo(tag, hn::LoadU(ftag, p1 + kk)), hn::LoadU(tag, st_v.data() + kk)), tag, st_v.data() + kk);
                            }
                            for (; kk < B; ++kk) st_v[kk] += std::abs(dxp[kk]) * double(p1[kk]);
                        }
                    }
                }
            }
        });
    }
    const double* prefix_start(const siglasso::Node& node, size_t j) const {
        return node.coefficients.data ? node.coefficients.data + j * options.samples : nullptr;
    }
    void tt_moments(siglasso::Node& node) {
        const size_t n = options.samples, l = options.length - 1, k = node.word.size(), m = options.degree;
        const size_t count = panels(), pw = panel_width();
        const size_t q_begin = highest_degree_only ? m - k : 1;
        const size_t n_planes = highest_degree_only ? 1 : (m - k);
        node.moments = alloc_float(siglasso::multiply(n_planes, siglasso::multiply(n, count)));
        node.moment_l2 = alloc_float(siglasso::multiply(n_planes, n));
        const hn::ScalableTag<double> tag;
        const hn::Rebind<float, decltype(tag)> ftag;
        const size_t lanes = hn::Lanes(tag);
        const double l2_pad = 1. + 16. * static_cast<double>(l + 1) * std::numeric_limits<double>::epsilon();
        const double tiny = 32. * (n + 1) * (l + 1) * std::numeric_limits<double>::min();
        const auto vup_mul = hn::Set(tag, 1.0 + 1.5e-7);
        const auto vup_add = hn::Set(tag, 1e-37);
        const auto to_up_f = [&](auto v) { return hn::DemoteTo(ftag, hn::MulAdd(v, vup_mul, vup_add)); };
        batch(n_planes, [&](uint64_t p_begin, uint64_t p_end) {
            std::vector<double> panel_acc(n), l2_acc(n);
            for (size_t plane = p_begin; plane < p_end; ++plane) {
                const size_t q = q_begin + plane;
                const double scale = weights[k + q] / n;
                const auto vscale = hn::Set(tag, scale);
                std::fill_n(l2_acc.data(), n, 0.);
                for (size_t g = 0; g < count; ++g) {
                    std::fill_n(panel_acc.data(), n, 0.);
                    for (size_t j = g * pw; j < std::min(l, (g + 1) * pw); ++j) {
                        const double* pstart = prefix_start(node, j);
                        if (q == 1) {
                            size_t i = 0;
                            for (; i + lanes <= n; i += lanes) {
                                auto value = pstart ? hn::Abs(hn::LoadU(tag, pstart + i)) : hn::Set(tag, 1.);
                                for (size_t a = 1; a <= k; ++a)
                                    value = hn::MulAdd(hn::Abs(hn::LoadU(tag, node.tt_state.data + ((a - 1) * l + j) * n + i)),
                                        hn::Set(tag, 1. / weights[a + 1]), value);
                                const auto scaled = hn::Mul(value, vscale);
                                hn::StoreU(hn::Add(hn::LoadU(tag, panel_acc.data() + i), scaled), tag, panel_acc.data() + i);
                                hn::StoreU(hn::MulAdd(scaled, scaled, hn::LoadU(tag, l2_acc.data() + i)), tag, l2_acc.data() + i);
                            }
                            for (; i < n; ++i) {
                                double value = pstart ? std::abs(pstart[i]) : 1.;
                                for (size_t a = 1; a <= k; ++a)
                                    value += std::abs(node.tt_state.data[((a - 1) * l + j) * n + i]) / weights[a + 1];
                                const double scaled = siglasso::finite(value * scale);
                                panel_acc[i] += scaled;
                                l2_acc[i] += scaled * scaled;
                            }
                        } else {
                            const float* suf1 = tt_suffix_.data + (suffix_plane(q - 1, 1) * l + j) * n;
                            size_t i = 0;
                            for (; i + lanes <= n; i += lanes) {
                                auto value = hn::PromoteTo(tag, hn::LoadU(ftag, suf1 + i));
                                if (pstart) value = hn::Mul(hn::Abs(hn::LoadU(tag, pstart + i)), value);
                                for (size_t a = 1; a <= k; ++a) {
                                    const float* sufa = tt_suffix_.data + (suffix_plane(q - 1, a + 1) * l + j) * n;
                                    value = hn::MulAdd(
                                        hn::Abs(hn::LoadU(tag, node.tt_state.data + ((a - 1) * l + j) * n + i)),
                                        hn::PromoteTo(tag, hn::LoadU(ftag, sufa + i)), value);
                                }
                                const auto scaled = hn::Mul(value, vscale);
                                hn::StoreU(hn::Add(hn::LoadU(tag, panel_acc.data() + i), scaled), tag, panel_acc.data() + i);
                                hn::StoreU(hn::MulAdd(scaled, scaled, hn::LoadU(tag, l2_acc.data() + i)), tag, l2_acc.data() + i);
                            }
                            for (; i < n; ++i) {
                                double value = (pstart ? std::abs(pstart[i]) : 1.) * double(suf1[i]);
                                for (size_t a = 1; a <= k; ++a)
                                    value += std::abs(node.tt_state.data[((a - 1) * l + j) * n + i])
                                        * double(tt_suffix_.data[(suffix_plane(q - 1, a + 1) * l + j) * n + i]);
                                const double scaled = siglasso::finite(value * scale);
                                panel_acc[i] += scaled;
                                l2_acc[i] += scaled * scaled;
                            }
                        }
                    }
                    float* out = node.moments.data + (plane * count + g) * n;
                    size_t i = 0;
                    for (; i + lanes <= n; i += lanes) hn::StoreU(to_up_f(hn::LoadU(tag, panel_acc.data() + i)), ftag, out + i);
                    for (; i < n; ++i) out[i] = upper_float(siglasso::finite(panel_acc[i]));
                }
                float* l2_out = node.moment_l2.data + plane * n;
                size_t i = 0;
                const auto vpad = hn::Set(tag, l2_pad), vtiny = hn::Set(tag, tiny);
                for (; i + lanes <= n; i += lanes)
                    hn::StoreU(to_up_f(hn::Mul(hn::Sqrt(hn::Add(hn::LoadU(tag, l2_acc.data() + i), vtiny)), vpad)), ftag, l2_out + i);
                for (; i < n; ++i) l2_out[i] = upper_float(std::sqrt(l2_acc[i] + tiny) * l2_pad);
            }
        });
    }
    // Chen's identity on a segment updates each prefix from shorter prefixes
    // at the previous endpoint. Tensor log additionally needs contiguous
    // subwords of this one selected word for the finite logarithm series.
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
            for (size_t a = 0; a < K; ++a)
                steps[a] = hn::LoadU(tag, channels[a].values.data + j * channels[a].dimension * n + i);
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
        if (word.empty() || word.size() > channels.size())
            throw std::logic_error("Unexpected selected word degree");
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
            if (b_.options.lyndon_products) {
                tree_.reset();
                tree_ = b_.product_tree(b_.options.degree);
            }
            b_.proposal_degree = 0;
            lower_degree_ = false;
        }
        std::shared_ptr<const siglasso::QuantizedColumn> pack(const double* values, size_t n) const {
            auto packed = std::make_shared<siglasso::QuantizedColumn>();
            packed->storage = b_.account(128 + n * sizeof(int16_t));
            packed->samples.resize(n);
            const auto [lo, hi] = std::minmax_element(values, values + n);
            packed->offset = std::midpoint(*lo, *hi);
            const double radius = std::max(*hi - packed->offset, packed->offset - *lo);
            packed->unit = radius / 32767.;
            if (packed->unit) for (size_t i = 0; i < n; ++i) {
                const auto code = static_cast<int16_t>(std::clamp(std::nearbyint((values[i] - packed->offset) / packed->unit), -32767., 32767.));
                packed->samples[i] = code;
                packed->error = std::max(packed->error, std::abs((values[i] - packed->offset) - code * packed->unit));
            }
            else packed->error = radius;
            return packed;
        }
    public:
        BatchedSearch(LassoCPU& b, std::unique_ptr<siglasso::FeatureSearch> tree, bool lower) : b_(b), tree_(std::move(tree)), lower_degree_(lower) {}
        size_t response_batch() const override {
            return b_.options.response_batch_size;
        }
        bool lower_degree_active() const override { return lower_degree_; }
        // A lower-degree violation gives a valid descent direction for the full
        // problem. Defer exhausted targets until the batch completes lower degree
        // so all targets share one full-degree traversal.
        void query_batch(const std::vector<siglasso::Separation*>& queries) override {
            if (!lower_degree_ || std::any_of(queries.begin(), queries.end(),
                    [](const auto* q) { return !q->allow_lower_degree; })) {
                flush_lower_degree(queries);
                return;
            }
            separate(queries);
            for (auto* q : queries) {
                if (q->found.candidates.empty()) {
                    q->deferred_lower = true;
                    q->lower_omitted = q->found.omitted;
                } else {
                    q->deferred_lower = false;
                }
            }
        }
        void flush_lower_degree(const std::vector<siglasso::Separation*>& queries) override {
            if (!lower_degree_) {
                for (auto* q : queries) q->deferred_lower = false;
                separate(queries);
                return;
            }
            const bool all_deferred = std::all_of(queries.begin(), queries.end(),
                [](const auto* q) { return q->deferred_lower; });
            std::vector<double> prev_omitted(queries.size(), 0.);
            for (size_t i = 0; i < queries.size(); ++i) {
                if (queries[i]->deferred_lower) prev_omitted[i] = queries[i]->lower_omitted;
                queries[i]->deferred_lower = false;
            }
            complete_dictionary();
            if (all_deferred) {
                const bool saved = b_.highest_degree_only;
                b_.highest_degree_only = true;
                try { separate(queries); }
                catch (...) { b_.highest_degree_only = saved; throw; }
                b_.highest_degree_only = saved;
            } else {
                separate(queries);
            }
            for (size_t i = 0; i < queries.size(); ++i)
                queries[i]->found.omitted = std::max(queries[i]->found.omitted, prev_omitted[i]);
        }
        // With s_t = min(alpha)/alpha_t, the common envelope dominates every
        // |s_t r_t|. Exact signed scores decide inclusion in each target's heap.
        void separate(const std::vector<siglasso::Separation*>& queries) {
            const size_t n = b_.options.samples;
            auto envelope = b_.alloc(n); b_.fill(envelope, 0.);
            const auto clear_batch = [&] {
                b_.visit_column = {}; b_.batch_absolute.clear(); b_.batch_ratios.clear(); b_.batch_signed.clear();
                b_.panel_response_norms_ = {};
                b_.batch_leaf_count_ = 0; b_.target_scaled_cut_ = nullptr; b_.target_raw_cut_ = nullptr; b_.max_global_mode_ = false;
            };
            // The dual residual needs the maximum above alpha, even for a word
            // inside the stationarity tolerance that will not enter the fit.
            double threshold = queries.front()->penalty;
            for (const auto* q : queries) threshold = std::min(threshold, q->penalty);
            if (std::any_of(queries.begin(), queries.end(), [&](const auto* q) {
                return !std::isfinite(q->penalty) || threshold < 1e-12 * q->penalty || q->penalty < 1e-240;
            })) { tree_->query_batch(queries); return; }
            std::vector<const double*> res_ptrs;
            res_ptrs.reserve(queries.size());
            for (auto* q : queries) {
                auto magnitude = b_.alloc(n), signed_weights = b_.alloc(n);
                const double scale = threshold / q->penalty * (1. + 1e-12);
                for (size_t i = 0; i < n; ++i) {
                    signed_weights.data[i] = q->residual.data[i] * scale;
                    magnitude.data[i] = std::abs(signed_weights.data[i]);
                    envelope.data[i] = std::max(envelope.data[i], magnitude.data[i]);
                }
                res_ptrs.push_back(q->residual.data);
                b_.batch_absolute.push_back(std::move(magnitude)); b_.batch_signed.push_back(std::move(signed_weights));
                q->found.omitted = q->penalty;
            }
            // Ratios let terminal bounds test each response against its own
            // absolute residual after computing a shared geometric majorant.
            for (const auto& r : b_.batch_absolute) {
                auto ratio = b_.alloc(n);
                for (size_t i = 0; i < n; ++i) ratio.data[i] = envelope.data[i] ? r.data[i] / envelope.data[i] : 0.;
                b_.batch_ratios.push_back(std::move(ratio));
            }
            std::vector<double> allowance;
            const double cap = b_.options.lyndon_products ? tree_->feature_cap() : 2.;
            for (const auto* q : queries) allowance.push_back((64. * (n + 1) * std::numeric_limits<double>::epsilon()) *
                cap * (b_.absolute_sum(q->residual) / n) + std::numeric_limits<double>::min());
            const size_t n_q = queries.size();
            b_.batch_leaf_count_ = n_q;
            for (size_t target = 0; target < n_q; ++target) {
                b_.batch_leaf_res_[target] = res_ptrs[target];
                b_.batch_leaf_allow_[target] = allowance[target];
                b_.batch_leaf_pen_[target] = queries[target]->penalty;
            }
            std::mutex mutex;
            b_.visit_column = [&](const siglasso::Word& word, const double* values) {
                if (b_.highest_degree_only && word.size() < b_.options.degree) return false;
                const double factor = b_.column_scale(word.size()) / n;
                double fast_dots[siglasso::max_response_batch];
                b_.bound_dots_multi(values, res_ptrs.data(), n_q, n, fast_dots);
                std::shared_ptr<const siglasso::QuantizedColumn> shared_values;
                bool found = false;
                for (size_t target = 0; target < n_q; ++target) {
                    auto* q = queries[target];
                    if (std::abs(fast_dots[target]) * factor + allowance[target] < q->penalty ||
                        (!q->active.empty() && q->active.count(word))) continue;
                    const double score = siglasso::finite(std::abs(b_.dot(values, res_ptrs[target], n)) * factor);
                    if (score <= q->penalty) continue;
                    found = true;
                    std::lock_guard lock(mutex);
                    q->found.omitted = std::max(q->found.omitted, siglasso::guard(score));
                    if (score <= q->threshold) continue;
                    siglasso::retain_candidate(q->found.candidates, q->capacity, word, score, [&](siglasso::Candidate& candidate) {
                        if (!shared_values) shared_values = pack(values, n);
                        candidate.proposal = shared_values;
                    });
                }
                return found;
            };
            try {
                b_.prepare_panel_response_norms();
                tree_->query(envelope, threshold, {}, 0);
            }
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
            for (size_t t = 0; t < n_t; ++t)
                if (b_.absolute_sum(residuals[t]) > 0.) active_t.push_back(t);
            if (active_t.size() < 2) return false;
            // Require strictly positive seed lower bounds on every active target.
            for (size_t t : active_t) if (!(scales[t] > 0.) || !std::isfinite(scales[t])) return false;
            const size_t chunk = response_batch();
            const auto clear_batch = [&] {
                b_.visit_column = {}; b_.batch_absolute.clear(); b_.batch_ratios.clear(); b_.batch_signed.clear();
                b_.panel_response_norms_ = {};
                b_.batch_leaf_count_ = 0; b_.target_scaled_cut_ = nullptr; b_.target_raw_cut_ = nullptr;
                b_.shared_cutoff = nullptr; b_.max_global_mode_ = false;
            };
            double global_best = 0.;
            if (!per_target) {
                for (size_t t : active_t) global_best = std::max(global_best, scales[t]);
            }
            for (size_t c0 = 0; c0 < active_t.size(); c0 += chunk) {
                const size_t n_q = std::min(chunk, active_t.size() - c0);
                double min_lb = std::numeric_limits<double>::infinity(), max_lb = 0.;
                for (size_t u = 0; u < n_q; ++u) {
                    const double lb = scales[active_t[c0 + u]];
                    min_lb = std::min(min_lb, lb);
                    max_lb = std::max(max_lb, lb);
                }
                if (per_target && (min_lb < 1e-12 * max_lb || min_lb < 1e-240)) return false;
                auto envelope = b_.alloc(n); b_.fill(envelope, 0.);
                const double threshold = (per_target ? min_lb : global_best) * (1. - 1e-5);
                if (!(threshold > 0.) || !std::isfinite(threshold)) return false;
                double raw_scales[siglasso::max_response_batch]{};
                std::atomic<double> raw_cuts[siglasso::max_response_batch];
                std::atomic<double> scaled_cuts[siglasso::max_response_batch];
                double best_scores[siglasso::max_response_batch]{};
                size_t best_degs[siglasso::max_response_batch]{};
                std::atomic<double> shared_cut{threshold};
                for (size_t u = 0; u < n_q; ++u) {
                    const size_t t = active_t[c0 + u];
                    const double lb_u = scales[t] * (1. - 1e-5);
                    raw_scales[u] = per_target ? (threshold / lb_u) : 1.;
                    const double mul = per_target ? (raw_scales[u] * (1. + 1e-12)) : 1.;
                    auto magnitude = b_.alloc(n), signed_weights = b_.alloc(n);
                    for (size_t i = 0; i < n; ++i) {
                        signed_weights.data[i] = residuals[t].data[i] * mul;
                        magnitude.data[i] = std::abs(signed_weights.data[i]);
                        envelope.data[i] = std::max(envelope.data[i], magnitude.data[i]);
                    }
                    b_.batch_absolute.push_back(std::move(magnitude));
                    b_.batch_signed.push_back(std::move(signed_weights));
                    b_.batch_leaf_res_[u] = residuals[t].data;
                    b_.batch_leaf_allow_[u] = (64. * (n + 1) * std::numeric_limits<double>::epsilon()) *
                        2. * (b_.absolute_sum(residuals[t]) / n) + std::numeric_limits<double>::min();
                    b_.batch_leaf_pen_[u] = per_target ? lb_u : threshold;
                    best_scores[u] = scales[t];
                    best_degs[u] = best_degree;
                    raw_cuts[u].store(lb_u, std::memory_order_relaxed);
                    scaled_cuts[u].store(threshold, std::memory_order_relaxed);
                }
                for (const auto& r : b_.batch_absolute) {
                    auto ratio = b_.alloc(n);
                    for (size_t i = 0; i < n; ++i) ratio.data[i] = envelope.data[i] ? r.data[i] / envelope.data[i] : 0.;
                    b_.batch_ratios.push_back(std::move(ratio));
                }
                b_.batch_leaf_count_ = n_q;
                b_.shared_cutoff = &shared_cut;
                if (per_target) {
                    b_.target_raw_cut_ = raw_cuts;
                    b_.target_scaled_cut_ = scaled_cuts;
                    b_.max_global_mode_ = false;
                } else {
                    b_.target_raw_cut_ = nullptr;
                    b_.target_scaled_cut_ = nullptr;
                    b_.max_global_mode_ = true;
                }
                std::mutex mutex;
                b_.visit_column = [&](const siglasso::Word& word, const double* values) {
                    if (b_.highest_degree_only && word.size() < b_.options.degree) return false;
                    const double factor = b_.column_scale(word.size()) / n;
                    double fast_dots[siglasso::max_response_batch];
                    b_.bound_dots_multi(values, b_.batch_leaf_res_, n_q, n, fast_dots);
                    bool improved = false;
                    for (size_t u = 0; u < n_q; ++u) {
                        const double cur_pen = per_target ? raw_cuts[u].load(std::memory_order_relaxed)
                                                          : shared_cut.load(std::memory_order_relaxed);
                        if (std::abs(fast_dots[u]) * factor + b_.batch_leaf_allow_[u] < cur_pen) continue;
                        const double score = siglasso::finite(std::abs(b_.dot(values, b_.batch_leaf_res_[u], n)) * factor);
                        if (score <= cur_pen) continue;
                        std::lock_guard lock(mutex);
                        if (per_target) {
                            if (score > best_scores[u]) {
                                best_scores[u] = score;
                                best_degs[u] = word.size();
                                const double new_raw = score * (1. - 1e-11);
                                const double new_scaled = score * raw_scales[u] * (1. - 1e-11);
                                if (new_raw > raw_cuts[u].load(std::memory_order_relaxed))
                                    raw_cuts[u].store(new_raw, std::memory_order_relaxed);
                                if (new_scaled > scaled_cuts[u].load(std::memory_order_relaxed))
                                    scaled_cuts[u].store(new_scaled, std::memory_order_relaxed);
                                double min_sc = scaled_cuts[0].load(std::memory_order_relaxed);
                                for (size_t v = 1; v < n_q; ++v)
                                    min_sc = std::min(min_sc, scaled_cuts[v].load(std::memory_order_relaxed));
                                if (min_sc > shared_cut.load(std::memory_order_relaxed))
                                    shared_cut.store(min_sc, std::memory_order_relaxed);
                                improved = true;
                            }
                        } else {
                            if (score > global_best) {
                                global_best = score;
                                best_degree = word.size();
                                const double new_cut = score * (1. - 1e-11);
                                if (new_cut > shared_cut.load(std::memory_order_relaxed))
                                    shared_cut.store(new_cut, std::memory_order_relaxed);
                                improved = true;
                            }
                        }
                    }
                    return improved;
                };
                try {
                    b_.prepare_panel_response_norms();
                    tree_->query(envelope, threshold, {}, 0);
                }
                catch (...) { clear_batch(); throw; }
                clear_batch();
                if (per_target) {
                    for (size_t u = 0; u < n_q; ++u) {
                        const size_t t = active_t[c0 + u];
                        scales[t] = best_scores[u];
                        if (best_scores[u] > global_best) {
                            global_best = best_scores[u];
                            best_degree = best_degs[u];
                        }
                    }
                }
            }
            if (!per_target) {
                for (size_t t = 0; t < n_t; ++t) scales[t] = global_best;
            }
            return true;
        }
    };
    std::unique_ptr<siglasso::FeatureSearch> make_search() override {
        if (endpoint_input_) return std::make_unique<EndpointSearch>(*this);
        const bool joint = joint_search_enabled();
        const bool lower = !options.exact_degree && joint && ((options.degree >= 4 && (options.lyndon_products || options.dimension >= 24)) ||
            (!options.lyndon_products && options.degree == 3 && options.dimension >= 96));
        if (lower && !options.lyndon_products) proposal_degree = options.degree - 1;
        auto tree = options.lyndon_products ? product_tree(options.degree - size_t(lower)) : Backend::make_search();
        if (joint) return std::make_unique<BatchedSearch>(*this, std::move(tree), lower);
        return tree;
    }
    void compute_integrals_only(siglasso::Node& node, bool need_linear) {
        const size_t n = options.samples, l = options.length - 1, k = node.word.size();
        if (!k) return;
        node.integrals = alloc(n * l);
        if (need_linear) node.linear_integrals = alloc(n * l);
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        const auto vhalf = hn::Set(tag, 0.5);
        batch(l, [&](uint64_t begin, uint64_t end) {
            for (size_t j = begin; j < end; ++j) {
                double* integral = node.integrals.data + j * n;
                const double* start = prefix_start(node, j);
                double* linear = node.linear_integrals.owner ? node.linear_integrals.data + j * n : nullptr;
                size_t i = 0;
                if (linear) {
                    for (; i + lanes <= n; i += lanes) {
                        const auto s0 = hn::LoadU(tag, start + i);
                        auto iv = s0, lv = hn::Mul(vhalf, s0);
                        for (size_t a = 1; a <= k; ++a) {
                            const auto pv = hn::LoadU(tag, node.tt_state.data + ((a - 1) * l + j) * n + i);
                            iv = hn::MulAdd(hn::Set(tag, 1. / weights[a] / (a + 1)), pv, iv);
                            lv = hn::MulAdd(hn::Set(tag, 1. / weights[a] / (a + 2)), pv, lv);
                        }
                        hn::StoreU(iv, tag, integral + i);
                        hn::StoreU(lv, tag, linear + i);
                    }
                } else {
                    for (; i + lanes <= n; i += lanes) {
                        auto iv = hn::LoadU(tag, start + i);
                        for (size_t a = 1; a <= k; ++a) {
                            const auto pv = hn::LoadU(tag, node.tt_state.data + ((a - 1) * l + j) * n + i);
                            iv = hn::MulAdd(hn::Set(tag, 1. / weights[a] / (a + 1)), pv, iv);
                        }
                        hn::StoreU(iv, tag, integral + i);
                    }
                }
                for (; i < n; ++i) {
                    double iv = start[i], lv = linear ? .5 * start[i] : 0.;
                    for (size_t a = 1; a <= k; ++a) {
                        const double pv = node.tt_state.data[((a - 1) * l + j) * n + i];
                        iv += pv / weights[a] / (a + 1);
                        if (linear) lv += pv / weights[a] / (a + 2);
                    }
                    integral[i] = iv;
                    if (linear) linear[i] = lv;
                }
            }
        });
    }
    void moments(siglasso::Node& node) override {
        const size_t n = options.samples, l = options.length - 1, k = node.word.size(), levels = options.degree - k;
        if (!terminal_only_) tt_moments(node);
        if (grouped_panels() && levels >= 3 && l && node.moments.owner) {
            const size_t n_panels = panels();
            const size_t n_planes = n_panels ? node.moments.size / (n_panels * n) : 0;
            const size_t planes = n_planes * n_panels;
            node.moment_norms = alloc(planes * sample_groups);
            const double tiny = 32. * (n + 1) * std::numeric_limits<double>::min();
            const hn::ScalableTag<double> tag;
            const hn::Rebind<float, decltype(tag)> ftag;
            const size_t lanes = hn::Lanes(tag);
            for (size_t p = 0; p < planes; ++p) for (size_t g = 0; g < sample_groups; ++g) {
                const size_t first = n * g / sample_groups, last = n * (g + 1) / sample_groups;
                const float* v = node.moments.data + p * n + first;
                auto acc = hn::Zero(tag);
                size_t i = 0, len = last - first;
                for (; i + lanes <= len; i += lanes) {
                    const auto x = hn::PromoteTo(tag, hn::LoadU(ftag, v + i));
                    acc = hn::MulAdd(x, x, acc);
                }
                double sum = hn::ReduceSum(tag, acc);
                for (; i < len; ++i) { const double x = v[i]; sum += x * x; }
                node.moment_norms.data[p * sample_groups + g] = std::sqrt(sum + tiny);
            }
        }
        // For the empty word (k == 0), P = 1, I = 1, J = 0.5 are implicit constants.
        if (!k) return;
        compute_integrals_only(node, levels == 2);
        if (levels == 1) { node.coefficients = {}; node.tt_state = {}; }
    }
    void begin_query(const siglasso::Array& residual) override {
        residual_mass_ = absolute_sum(residual);
        if (endpoints_) for (auto& mask : endpoint_masks_) mask.anchor = SIZE_MAX;
        const size_t n = options.samples, m = options.degree;
        terminal_caps_ = {};
        if (options.length > 1 && total_variation.owner) for (size_t i = 0; i < n; ++i) {
            const double r = std::abs(residual.data[i]), v = total_variation.data[i];
            if (m > 1) terminal_caps_[0] += r * std::pow(v, static_cast<double>(m - 1));
            terminal_caps_[1] += r * std::pow(v, static_cast<double>(m));
        }
    }
    size_t search_degree() const override { return proposal_degree ? proposal_degree : options.degree; }
    void contract_terminal(const siglasso::Channel& channel, const double* factors, double* values) const {
        const size_t n = options.samples, l = options.length - 1, stride = channel.dimension * n;
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        constexpr size_t B = 64;
        // Tile samples in 64-double bursts (8 cache lines) with j outer to eliminate 4KB/2KB L1D aliasing.
        for (size_t i0 = 0; i0 < n; i0 += B) {
            const size_t len = std::min(B, n - i0);
            double* out = values + i0;
            std::fill_n(out, len, 0.);
            if (!factors) {
                for (size_t j = 0; j < l; ++j) {
                    const double* d = channel.values.data + j * stride + i0;
                    size_t k = 0;
                    for (; k + lanes <= len; k += lanes)
                        hn::StoreU(hn::Add(hn::LoadU(tag, out + k), hn::LoadU(tag, d + k)), tag, out + k);
                    for (; k < len; ++k) out[k] += d[k];
                }
            } else {
                for (size_t j = 0; j < l; ++j) {
                    const double* d = channel.values.data + j * stride + i0;
                    const double* h = factors + j * n + i0;
                    size_t k = 0;
                    for (; k + lanes <= len; k += lanes)
                        hn::StoreU(hn::MulAdd(hn::LoadU(tag, d + k), hn::LoadU(tag, h + k), hn::LoadU(tag, out + k)), tag, out + k);
                    for (; k < len; ++k) out[k] += d[k] * h[k];
                }
            }
        }
    }
    // Helper: accumulate 4 channels over L1 tile [i0, i0+len) with j outer, k inner (5 streams, zero 4KB aliasing).
    HWY_INLINE void contract_tile_4(const siglasso::Channel ch[4], const double* factors,
                                    size_t i0, size_t len, double* buf0, double* buf1, double* buf2, double* buf3) const {
        const size_t n = options.samples, l = options.length - 1;
        const size_t s0 = ch[0].dimension * n, s1 = ch[1].dimension * n;
        const size_t s2 = ch[2].dimension * n, s3 = ch[3].dimension * n;
        const double* p0 = ch[0].values.data + i0, *p1 = ch[1].values.data + i0;
        const double* p2 = ch[2].values.data + i0, *p3 = ch[3].values.data + i0;
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        std::fill_n(buf0, len, 0.); std::fill_n(buf1, len, 0.);
        std::fill_n(buf2, len, 0.); std::fill_n(buf3, len, 0.);
        if (factors) {
            for (size_t j = 0; j < l; ++j) {
                const double* h = factors + j * n + i0;
                const double* q0 = p0 + j * s0, *q1 = p1 + j * s1, *q2 = p2 + j * s2, *q3 = p3 + j * s3;
                size_t k = 0;
                for (; k + lanes <= len; k += lanes) {
                    const auto hv = hn::LoadU(tag, h + k);
                    hn::StoreU(hn::MulAdd(hn::LoadU(tag, q0 + k), hv, hn::LoadU(tag, buf0 + k)), tag, buf0 + k);
                    hn::StoreU(hn::MulAdd(hn::LoadU(tag, q1 + k), hv, hn::LoadU(tag, buf1 + k)), tag, buf1 + k);
                    hn::StoreU(hn::MulAdd(hn::LoadU(tag, q2 + k), hv, hn::LoadU(tag, buf2 + k)), tag, buf2 + k);
                    hn::StoreU(hn::MulAdd(hn::LoadU(tag, q3 + k), hv, hn::LoadU(tag, buf3 + k)), tag, buf3 + k);
                }
                for (; k < len; ++k) {
                    const double hv = h[k];
                    buf0[k] += q0[k] * hv; buf1[k] += q1[k] * hv; buf2[k] += q2[k] * hv; buf3[k] += q3[k] * hv;
                }
            }
        } else {
            for (size_t j = 0; j < l; ++j) {
                const double* q0 = p0 + j * s0, *q1 = p1 + j * s1, *q2 = p2 + j * s2, *q3 = p3 + j * s3;
                size_t k = 0;
                for (; k + lanes <= len; k += lanes) {
                    hn::StoreU(hn::Add(hn::LoadU(tag, buf0 + k), hn::LoadU(tag, q0 + k)), tag, buf0 + k);
                    hn::StoreU(hn::Add(hn::LoadU(tag, buf1 + k), hn::LoadU(tag, q1 + k)), tag, buf1 + k);
                    hn::StoreU(hn::Add(hn::LoadU(tag, buf2 + k), hn::LoadU(tag, q2 + k)), tag, buf2 + k);
                    hn::StoreU(hn::Add(hn::LoadU(tag, buf3 + k), hn::LoadU(tag, q3 + k)), tag, buf3 + k);
                }
                for (; k < len; ++k) { buf0[k] += q0[k]; buf1[k] += q1[k]; buf2[k] += q2[k]; buf3[k] += q3[k]; }
            }
        }
    }
    void contract_and_dot_4(const siglasso::Channel ch[4], const double* factors,
                            const double* res, double dots[4]) const {
        const size_t n = options.samples;
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        auto d0 = hn::Zero(tag), d1 = d0, d2 = d0, d3 = d0;
        double tail_out[4] = {0., 0., 0., 0.};
        constexpr size_t B = 64;
        alignas(32) double buf0[B], buf1[B], buf2[B], buf3[B];
        for (size_t i0 = 0; i0 < n; i0 += B) {
            const size_t len = std::min(B, n - i0);
            contract_tile_4(ch, factors, i0, len, buf0, buf1, buf2, buf3);
            const double* r = res + i0;
            size_t k = 0;
            for (; k + lanes <= len; k += lanes) {
                const auto rv = hn::LoadU(tag, r + k);
                d0 = hn::MulAdd(hn::LoadU(tag, buf0 + k), rv, d0);
                d1 = hn::MulAdd(hn::LoadU(tag, buf1 + k), rv, d1);
                d2 = hn::MulAdd(hn::LoadU(tag, buf2 + k), rv, d2);
                d3 = hn::MulAdd(hn::LoadU(tag, buf3 + k), rv, d3);
            }
            for (; k < len; ++k) {
                const double rv = r[k];
                tail_out[0] += buf0[k] * rv; tail_out[1] += buf1[k] * rv;
                tail_out[2] += buf2[k] * rv; tail_out[3] += buf3[k] * rv;
            }
        }
        dots[0] = hn::ReduceSum(tag, d0) + tail_out[0];
        dots[1] = hn::ReduceSum(tag, d1) + tail_out[1];
        dots[2] = hn::ReduceSum(tag, d2) + tail_out[2];
        dots[3] = hn::ReduceSum(tag, d3) + tail_out[3];
    }
    void contract_and_dots_4_multi(const siglasso::Channel ch[4], const double* factors,
                                   const double* const* res_ptrs, size_t n_t,
                                   double dots[4][siglasso::max_response_batch]) const {
        const size_t n = options.samples;
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        for (int u = 0; u < 4; ++u) for (size_t t = 0; t < n_t; ++t) dots[u][t] = 0.;
        constexpr size_t B = 64;
        alignas(32) double buf0[B], buf1[B], buf2[B], buf3[B];
        for (size_t i0 = 0; i0 < n; i0 += B) {
            const size_t len = std::min(B, n - i0);
            contract_tile_4(ch, factors, i0, len, buf0, buf1, buf2, buf3);
            for (size_t t = 0; t < n_t; ++t) {
                const double* rt = res_ptrs[t] + i0;
                auto d0 = hn::Zero(tag), d1 = d0, d2 = d0, d3 = d0;
                size_t m = 0;
                for (; m + lanes <= len; m += lanes) {
                    const auto rv = hn::LoadU(tag, rt + m);
                    d0 = hn::MulAdd(hn::LoadU(tag, buf0 + m), rv, d0);
                    d1 = hn::MulAdd(hn::LoadU(tag, buf1 + m), rv, d1);
                    d2 = hn::MulAdd(hn::LoadU(tag, buf2 + m), rv, d2);
                    d3 = hn::MulAdd(hn::LoadU(tag, buf3 + m), rv, d3);
                }
                double s0t = hn::ReduceSum(tag, d0), s1t = hn::ReduceSum(tag, d1);
                double s2t = hn::ReduceSum(tag, d2), s3t = hn::ReduceSum(tag, d3);
                for (; m < len; ++m) {
                    const double rv = rt[m];
                    s0t += buf0[m] * rv; s1t += buf1[m] * rv; s2t += buf2[m] * rv; s3t += buf3[m] * rv;
                }
                dots[0][t] += s0t; dots[1][t] += s1t; dots[2][t] += s2t; dots[3][t] += s3t;
            }
        }
    }
    void project_terminal(const double* factors, double rounding, double tiny) {
        const size_t n = options.samples, l = options.length - 1;
        constexpr size_t stride = projection_panels + 1;
        const size_t size = (batch_signed.size() > 1 ? stride + 2 : stride) * n;
        if (projection_workspace_.size < size) projection_workspace_ = alloc(size);
        auto* sum = projection_workspace_.data;
        auto* perpendicular = sum + projection_panels * n;
        std::fill_n(sum, stride * n, 0.);
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        std::array<double, projection_panels> inverse_length;
        if (!factors) {
            for (size_t p = 0; p < projection_panels; ++p) {
                const size_t first = p * l / projection_panels, end = (p + 1) * l / projection_panels;
                std::fill_n(sum + p * n, n, static_cast<double>(end - first));
            }
            const double perp_c = std::sqrt(rounding * static_cast<double>(l) + tiny);
            std::fill_n(perpendicular, n, perp_c);
            return;
        }
        for (size_t p = 0; p < projection_panels; ++p) {
            const size_t first = p * l / projection_panels, end = (p + 1) * l / projection_panels;
            inverse_length[p] = end > first ? 1. / (end - first) : 0.;
            auto* part = sum + p * n;
            for (size_t j = first; j < end; ++j) {
                const auto* h = factors + j * n;
                size_t i = 0;
                for (; i + lanes <= n; i += lanes) {
                    const auto hv = hn::LoadU(tag, h + i);
                    hn::StoreU(hn::Add(hn::LoadU(tag, part + i), hv), tag, part + i);
                    hn::StoreU(hn::MulAdd(hv, hv, hn::LoadU(tag, perpendicular + i)), tag, perpendicular + i);
                }
                for (; i < n; ++i) { part[i] += h[i]; perpendicular[i] += h[i] * h[i]; }
            }
        }
        const auto vround = hn::Set(tag, rounding), vtiny = hn::Set(tag, tiny), vzero = hn::Zero(tag);
        const auto il0 = hn::Set(tag, inverse_length[0]), il1 = hn::Set(tag, inverse_length[1]);
        const auto il2 = hn::Set(tag, inverse_length[2]), il3 = hn::Set(tag, inverse_length[3]);
        size_t i = 0;
        for (; i + lanes <= n; i += lanes) {
            const auto sq = hn::LoadU(tag, perpendicular + i);
            const auto p0 = hn::LoadU(tag, sum + i), p1 = hn::LoadU(tag, sum + n + i);
            const auto p2 = hn::LoadU(tag, sum + 2 * n + i), p3 = hn::LoadU(tag, sum + 3 * n + i);
            auto proj = hn::Mul(hn::Mul(p0, p0), il0);
            proj = hn::MulAdd(hn::Mul(p1, p1), il1, proj);
            proj = hn::MulAdd(hn::Mul(p2, p2), il2, proj);
            proj = hn::MulAdd(hn::Mul(p3, p3), il3, proj);
            const auto rem = hn::Add(hn::Add(hn::Max(vzero, hn::Sub(sq, proj)), hn::Mul(vround, sq)), vtiny);
            hn::StoreU(hn::Sqrt(rem), tag, perpendicular + i);
        }
        for (; i < n; ++i) {
            const double squared = perpendicular[i];
            double project = 0.;
            for (size_t p = 0; p < projection_panels; ++p)
                project += sum[p * n + i] * sum[p * n + i] * inverse_length[p];
            perpendicular[i] = std::sqrt(std::max(0., squared - project) + rounding * squared + tiny);
        }
    }
    // Witness-cached single-pass M[i]/W[i] projected bound with compact 5-plane leaf_boxes_.
    bool projected_radii_check(size_t index, size_t targets, const siglasso::Array& residual,
                               double scale_q, double slack, double tiny, double cut_now,
                               double& max_radius, size_t& hot_target) {
        const size_t n = options.samples, d = options.dimension;
        const bool is_leaf = index < d;
        const float* box = is_leaf ? (leaf_boxes_.data + leaf_planes * index * n)
                                   : (projection_boxes_.data + box_planes * (index - d) * n);
        const float* bm0 = box;
        const float* bm1 = is_leaf ? box + n : box + 2 * n;
        const float* bm2 = is_leaf ? box + 2 * n : box + 4 * n;
        const float* bm3 = is_leaf ? box + 3 * n : box + 6 * n;
        const float* remainder = is_leaf ? box + 4 * n : box + 8 * n;
        const float* bw0 = box + n, *bw1 = box + 3 * n, *bw2 = box + 5 * n, *bw3 = box + 7 * n;
        double* sum = projection_workspace_.data;
        const double* sp0 = sum, *sp1 = sum + n, *sp2 = sum + 2 * n, *sp3 = sum + 3 * n;
        const double* perp = sum + 4 * n;
        const hn::ScalableTag<double> tag;
        const hn::Rebind<float, decltype(tag)> ftag;
        const size_t lanes = hn::Lanes(tag);
        max_radius = 0.;
        if (targets == 1) {
            const double* r = batch_signed.empty() ? residual.data : batch_signed[0].data;
            auto c0 = hn::Zero(tag), w0 = c0;
            size_t i = 0;
            if (is_leaf) {
                for (; i + lanes <= n; i += lanes) {
                    auto M = hn::Mul(hn::LoadU(tag, sp0 + i), hn::PromoteTo(tag, hn::LoadU(ftag, bm0 + i)));
                    M = hn::MulAdd(hn::LoadU(tag, sp1 + i), hn::PromoteTo(tag, hn::LoadU(ftag, bm1 + i)), M);
                    M = hn::MulAdd(hn::LoadU(tag, sp2 + i), hn::PromoteTo(tag, hn::LoadU(ftag, bm2 + i)), M);
                    M = hn::MulAdd(hn::LoadU(tag, sp3 + i), hn::PromoteTo(tag, hn::LoadU(ftag, bm3 + i)), M);
                    const auto W = hn::Mul(hn::LoadU(tag, perp + i), hn::PromoteTo(tag, hn::LoadU(ftag, remainder + i)));
                    const auto rv = hn::LoadU(tag, r + i);
                    c0 = hn::MulAdd(rv, M, c0);
                    w0 = hn::MulAdd(hn::Abs(rv), W, w0);
                }
            } else {
                for (; i + lanes <= n; i += lanes) {
                    const auto s0 = hn::LoadU(tag, sp0 + i), s1 = hn::LoadU(tag, sp1 + i);
                    const auto s2 = hn::LoadU(tag, sp2 + i), s3 = hn::LoadU(tag, sp3 + i);
                    auto M = hn::Mul(s0, hn::PromoteTo(tag, hn::LoadU(ftag, bm0 + i)));
                    M = hn::MulAdd(s1, hn::PromoteTo(tag, hn::LoadU(ftag, bm1 + i)), M);
                    M = hn::MulAdd(s2, hn::PromoteTo(tag, hn::LoadU(ftag, bm2 + i)), M);
                    M = hn::MulAdd(s3, hn::PromoteTo(tag, hn::LoadU(ftag, bm3 + i)), M);
                    auto W = hn::Mul(hn::LoadU(tag, perp + i), hn::PromoteTo(tag, hn::LoadU(ftag, remainder + i)));
                    W = hn::MulAdd(hn::Abs(s0), hn::PromoteTo(tag, hn::LoadU(ftag, bw0 + i)), W);
                    W = hn::MulAdd(hn::Abs(s1), hn::PromoteTo(tag, hn::LoadU(ftag, bw1 + i)), W);
                    W = hn::MulAdd(hn::Abs(s2), hn::PromoteTo(tag, hn::LoadU(ftag, bw2 + i)), W);
                    W = hn::MulAdd(hn::Abs(s3), hn::PromoteTo(tag, hn::LoadU(ftag, bw3 + i)), W);
                    const auto rv = hn::LoadU(tag, r + i);
                    c0 = hn::MulAdd(rv, M, c0);
                    w0 = hn::MulAdd(hn::Abs(rv), W, w0);
                }
            }
            double cs = hn::ReduceSum(tag, c0), ws = hn::ReduceSum(tag, w0);
            for (; i < n; ++i) {
                const double M = sp0[i] * double(bm0[i]) + sp1[i] * double(bm1[i]) + sp2[i] * double(bm2[i]) + sp3[i] * double(bm3[i]);
                double W = perp[i] * double(remainder[i]);
                if (!is_leaf)
                    W += std::abs(sp0[i]) * double(bw0[i]) + std::abs(sp1[i]) * double(bw1[i])
                       + std::abs(sp2[i]) * double(bw2[i]) + std::abs(sp3[i]) * double(bw3[i]);
                cs += r[i] * M;
                ws += std::abs(r[i]) * W;
            }
            const double val = std::abs(cs) + ws;
            if (!std::isfinite(val) || !((val + tiny) * scale_q + slack < target_cut(0, cut_now))) return false;
            max_radius = val;
            return true;
        }
        if (hot_target >= targets) hot_target = 0;
        double* m_buf = sum + 5 * n;
        double* w_buf = sum + 6 * n;
        const double* r_hot = batch_signed[hot_target].data;
        auto ch0 = hn::Zero(tag), wh0 = ch0;
        size_t i = 0;
        if (is_leaf) {
            for (; i + lanes <= n; i += lanes) {
                auto M = hn::Mul(hn::LoadU(tag, sp0 + i), hn::PromoteTo(tag, hn::LoadU(ftag, bm0 + i)));
                M = hn::MulAdd(hn::LoadU(tag, sp1 + i), hn::PromoteTo(tag, hn::LoadU(ftag, bm1 + i)), M);
                M = hn::MulAdd(hn::LoadU(tag, sp2 + i), hn::PromoteTo(tag, hn::LoadU(ftag, bm2 + i)), M);
                M = hn::MulAdd(hn::LoadU(tag, sp3 + i), hn::PromoteTo(tag, hn::LoadU(ftag, bm3 + i)), M);
                const auto W = hn::Mul(hn::LoadU(tag, perp + i), hn::PromoteTo(tag, hn::LoadU(ftag, remainder + i)));
                hn::StoreU(M, tag, m_buf + i);
                hn::StoreU(W, tag, w_buf + i);
                const auto rv = hn::LoadU(tag, r_hot + i);
                ch0 = hn::MulAdd(rv, M, ch0);
                wh0 = hn::MulAdd(hn::Abs(rv), W, wh0);
            }
        } else {
            for (; i + lanes <= n; i += lanes) {
                const auto s0 = hn::LoadU(tag, sp0 + i), s1 = hn::LoadU(tag, sp1 + i);
                const auto s2 = hn::LoadU(tag, sp2 + i), s3 = hn::LoadU(tag, sp3 + i);
                auto M = hn::Mul(s0, hn::PromoteTo(tag, hn::LoadU(ftag, bm0 + i)));
                M = hn::MulAdd(s1, hn::PromoteTo(tag, hn::LoadU(ftag, bm1 + i)), M);
                M = hn::MulAdd(s2, hn::PromoteTo(tag, hn::LoadU(ftag, bm2 + i)), M);
                M = hn::MulAdd(s3, hn::PromoteTo(tag, hn::LoadU(ftag, bm3 + i)), M);
                auto W = hn::Mul(hn::LoadU(tag, perp + i), hn::PromoteTo(tag, hn::LoadU(ftag, remainder + i)));
                W = hn::MulAdd(hn::Abs(s0), hn::PromoteTo(tag, hn::LoadU(ftag, bw0 + i)), W);
                W = hn::MulAdd(hn::Abs(s1), hn::PromoteTo(tag, hn::LoadU(ftag, bw1 + i)), W);
                W = hn::MulAdd(hn::Abs(s2), hn::PromoteTo(tag, hn::LoadU(ftag, bw2 + i)), W);
                W = hn::MulAdd(hn::Abs(s3), hn::PromoteTo(tag, hn::LoadU(ftag, bw3 + i)), W);
                hn::StoreU(M, tag, m_buf + i);
                hn::StoreU(W, tag, w_buf + i);
                const auto rv = hn::LoadU(tag, r_hot + i);
                ch0 = hn::MulAdd(rv, M, ch0);
                wh0 = hn::MulAdd(hn::Abs(rv), W, wh0);
            }
        }
        double cs_h = hn::ReduceSum(tag, ch0), ws_h = hn::ReduceSum(tag, wh0);
        for (; i < n; ++i) {
            const double M = sp0[i] * double(bm0[i]) + sp1[i] * double(bm1[i]) + sp2[i] * double(bm2[i]) + sp3[i] * double(bm3[i]);
            double W = perp[i] * double(remainder[i]);
            if (!is_leaf)
                W += std::abs(sp0[i]) * double(bw0[i]) + std::abs(sp1[i]) * double(bw1[i])
                   + std::abs(sp2[i]) * double(bw2[i]) + std::abs(sp3[i]) * double(bw3[i]);
            m_buf[i] = M; w_buf[i] = W;
            cs_h += r_hot[i] * M;
            ws_h += std::abs(r_hot[i]) * W;
        }
        {
            const double val = std::abs(cs_h) + ws_h;
            if (!std::isfinite(val) || !((val + tiny) * scale_q + slack < target_cut(hot_target, cut_now))) return false;
            max_radius = val;
        }
        size_t rem_t[siglasso::max_response_batch];
        size_t n_rem = 0;
        for (size_t t = 0; t < targets; ++t) if (t != hot_target) rem_t[n_rem++] = t;
        for (size_t idx = 0; idx < n_rem; idx += 2) {
            const size_t t0 = rem_t[idx];
            const bool has1 = idx + 1 < n_rem;
            const size_t t1 = has1 ? rem_t[idx + 1] : t0;
            const double* ra = batch_signed[t0].data;
            const double* rb = batch_signed[t1].data;
            auto ca = hn::Zero(tag), wa = ca, cb = ca, wb = ca;
            size_t j = 0;
            if (has1) {
                for (; j + lanes <= n; j += lanes) {
                    const auto mv = hn::LoadU(tag, m_buf + j), wv = hn::LoadU(tag, w_buf + j);
                    const auto rva = hn::LoadU(tag, ra + j), rvb = hn::LoadU(tag, rb + j);
                    ca = hn::MulAdd(rva, mv, ca); wa = hn::MulAdd(hn::Abs(rva), wv, wa);
                    cb = hn::MulAdd(rvb, mv, cb); wb = hn::MulAdd(hn::Abs(rvb), wv, wb);
                }
            } else {
                for (; j + lanes <= n; j += lanes) {
                    const auto mv = hn::LoadU(tag, m_buf + j), wv = hn::LoadU(tag, w_buf + j);
                    const auto rva = hn::LoadU(tag, ra + j);
                    ca = hn::MulAdd(rva, mv, ca); wa = hn::MulAdd(hn::Abs(rva), wv, wa);
                }
            }
            double csa = hn::ReduceSum(tag, ca), wsa = hn::ReduceSum(tag, wa);
            double csb = has1 ? hn::ReduceSum(tag, cb) : 0., wsb = has1 ? hn::ReduceSum(tag, wb) : 0.;
            for (; j < n; ++j) {
                const double mv = m_buf[j], wv = w_buf[j];
                csa += ra[j] * mv; wsa += std::abs(ra[j]) * wv;
                if (has1) { csb += rb[j] * mv; wsb += std::abs(rb[j]) * wv; }
            }
            const double vala = std::abs(csa) + wsa;
            if (!std::isfinite(vala) || !((vala + tiny) * scale_q + slack < target_cut(t0, cut_now))) {
                hot_target = t0;
                return false;
            }
            max_radius = std::max(max_radius, vala);
            if (has1) {
                const double valb = std::abs(csb) + wsb;
                if (!std::isfinite(valb) || !((valb + tiny) * scale_q + slack < target_cut(t1, cut_now))) {
                    hot_target = t1;
                    return false;
                }
                max_radius = std::max(max_radius, valb);
            }
        }
        return true;
    }
    void terminal_query(const siglasso::Probe& task, const siglasso::Array& residual, double alpha,
        const siglasso::ActiveWords& active,
        size_t capacity, siglasso::SearchResult& result) override {
        const bool restricted_pair = (options.order == SignatureOrder::adaptive || options.order == SignatureOrder::outside) &&
            task.high - task.low < options.dimension;
        if (options.order == SignatureOrder::forward || restricted_pair)
            terminal_search<true, true>(task, residual, alpha, active, capacity, result);
        else if (options.grouped_terminals())
            terminal_search<true>(task, residual, alpha, active, capacity, result);
        else terminal_search<false>(task, residual, alpha, active, capacity, result);
    }
    template<bool Grouped, bool ForwardPair = false>
    void terminal_search(const siglasso::Probe& task, const siglasso::Array& residual, double alpha,
        const siglasso::ActiveWords& active, size_t capacity, siglasso::SearchResult& result) {
        const auto& node = *task.node;
        const size_t n = options.samples, l = options.length - 1, d = options.dimension;
        const size_t k = node.word.size(), levels = (proposal_degree ? proposal_degree : options.degree) - k;
        ++stats.terminal_queries; ++stats.block_queries;
        const auto correlations_before = stats.terminal_correlations;
        if (!l) { ++stats.terminal_pruned; return; }
        const double rounding = siglasso::terminal_roundoff(options.degree, n, l);
        const double slack = rounding * std::max(terminal_caps_[0], terminal_caps_[1]) / n + 1e-15;
        const double tiny = 32. * (n + 1) * (l + 1) * std::numeric_limits<double>::min();
        const size_t size = (levels == 2 ? l + 6 : 3) * n;
        if (terminal_workspace_.size < size) terminal_workspace_ = alloc(size);
        double* values = terminal_workspace_.data;
        double* norms = values + n;
        double* operators = norms + n;
        double* maxI_buf = levels == 2 ? operators + n : nullptr;
        double* maxJ_buf = levels == 2 ? maxI_buf + n : nullptr;
        double* products = levels == 2 ? maxJ_buf + n : nullptr;
        const auto cutoff = [&] {
            double c = capacity && result.candidates.size() == capacity ? std::max(alpha, result.candidates.front().score) : alpha;
            if (shared_cutoff) {
                const double s = shared_cutoff->load(std::memory_order_relaxed);
                if (s > c) c = s;
            }
            return c;
        };
        const auto excluded = [&](double estimate, size_t q) {
            const double bound = (estimate + tiny) * (1 + rounding) * weights[k + q] / n + slack;
            if (!(bound < cutoff())) return false;
            result.omitted = std::max(result.omitted, bound);
            return true;
        };
        const bool need_deg1 = !highest_degree_only || k + 1 == options.degree;
        const bool root_node = (k == 0);
        const bool implicit_lin = node.implicit_linear;
        const siglasso::Channel dx0_ch = implicit_lin ? channel(node.word[0]) : siglasso::Channel{};
        const double* max_I_ptr = nullptr;
        const double* max_J_ptr = nullptr;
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
                const double r = std::abs(residual.data[i]);
                if (need_deg1) norms[i] = r * std::sqrt(nsq[i] + tiny);
                if (levels == 2) operators[i] = std::sqrt(osq[i] + tiny);
            }
        } else {
            if (need_deg1) std::fill_n(norms, n, 0.);
            if (levels == 2) {
                std::fill_n(operators, n, 0.);
                std::fill_n(maxI_buf, n, 0.);
                std::fill_n(maxJ_buf, n, 0.);
                max_I_ptr = maxI_buf; max_J_ptr = maxJ_buf;
            }
            for (size_t j = 0; j < l; ++j) {
                const double* integral = node.integrals.data + j * n;
                if (need_deg1) {
                    size_t i = 0;
                    for (; i + lanes <= n; i += lanes) {
                        const auto iv = hn::LoadU(tag, integral + i);
                        hn::StoreU(hn::MulAdd(iv, iv, hn::LoadU(tag, norms + i)), tag, norms + i);
                    }
                    for (; i < n; ++i) norms[i] += integral[i] * integral[i];
                }
                if (levels == 2) {
                    const double* linear = node.linear_integrals.data + j * n;
                    const double rem = static_cast<double>(l - j - 1);
                    const auto vrem = hn::Set(tag, rem);
                    size_t i = 0;
                    for (; i + lanes <= n; i += lanes) {
                        const auto iv = hn::LoadU(tag, integral + i);
                        const auto lv = hn::LoadU(tag, linear + i);
                        const auto diag = hn::Sub(iv, lv);
                        const auto acc = hn::MulAdd(diag, diag, hn::Mul(vrem, hn::Mul(iv, iv)));
                        hn::StoreU(hn::Add(hn::LoadU(tag, operators + i), acc), tag, operators + i);
                        hn::StoreU(hn::Max(hn::LoadU(tag, maxI_buf + i), hn::Abs(iv)), tag, maxI_buf + i);
                        hn::StoreU(hn::Max(hn::LoadU(tag, maxJ_buf + i), hn::Abs(lv)), tag, maxJ_buf + i);
                    }
                    for (; i < n; ++i) {
                        const double diag = integral[i] - linear[i];
                        operators[i] += diag * diag + rem * integral[i] * integral[i];
                        maxI_buf[i] = std::max(maxI_buf[i], std::abs(integral[i]));
                        maxJ_buf[i] = std::max(maxJ_buf[i], std::abs(linear[i]));
                    }
                }
            }
            const auto vtiny = hn::Set(tag, tiny);
            size_t i = 0;
            for (; i + lanes <= n; i += lanes) {
                const auto rv = hn::Abs(hn::LoadU(tag, residual.data + i));
                if (need_deg1) hn::StoreU(hn::Mul(rv, hn::Sqrt(hn::Add(hn::LoadU(tag, norms + i), vtiny))), tag, norms + i);
                if (levels == 2) hn::StoreU(hn::Sqrt(hn::Add(hn::LoadU(tag, operators + i), vtiny)), tag, operators + i);
            }
            for (; i < n; ++i) {
                const double r = std::abs(residual.data[i]);
                if (need_deg1) norms[i] = r * std::sqrt(norms[i] + tiny);
                if (levels == 2) operators[i] = std::sqrt(operators[i] + tiny);
            }
        }
        const float* first_norm = terminal_sample_norms_.data + norm_index(task.block) * n;
        const float* root_norm = terminal_sample_norms_.data + norm_index(0) * n;
        const float* root_tail = tail_l2_norms_.owner ? tail_l2_norms_.data + norm_index(0) * n : nullptr;
        const float* inner_norm = ForwardPair ? root_norm : first_norm;
        if (levels == 2) {
            size_t i = 0;
            if constexpr (ForwardPair) {
                // Tighten ForwardPair operator per-sample with min(frob * ||dx_root||, maxI * ||T_root|| + maxJ * ||dx_root||).
                for (; i + lanes <= n; i += lanes) {
                    const auto rv = hn::Abs(hn::LoadU(tag, residual.data + i));
                    const auto inrm = hn::PromoteTo(tag, hn::LoadU(ftag, root_norm + i));
                    auto op = hn::Mul(hn::LoadU(tag, operators + i), inrm);
                    if (root_tail) {
                        const auto itail = hn::PromoteTo(tag, hn::LoadU(ftag, root_tail + i));
                        const auto tb = hn::MulAdd(hn::LoadU(tag, max_I_ptr + i), itail, hn::Mul(hn::LoadU(tag, max_J_ptr + i), inrm));
                        op = hn::Min(op, tb);
                    }
                    hn::StoreU(hn::Mul(rv, op), tag, operators + i);
                }
                for (; i < n; ++i) {
                    const double inrm = double(root_norm[i]);
                    double op = operators[i] * inrm;
                    if (root_tail) op = std::min(op, max_I_ptr[i] * double(root_tail[i]) + max_J_ptr[i] * inrm);
                    operators[i] = std::abs(residual.data[i]) * op;
                }
            } else {
                for (; i + lanes <= n; i += lanes) {
                    const auto rv = hn::Abs(hn::LoadU(tag, residual.data + i));
                    const auto fnrm = hn::PromoteTo(tag, hn::LoadU(ftag, first_norm + i));
                    hn::StoreU(hn::Mul(hn::Mul(rv, hn::LoadU(tag, operators + i)), fnrm), tag, operators + i);
                }
                for (; i < n; ++i) operators[i] = std::abs(residual.data[i]) * operators[i] * double(first_norm[i]);
            }
        }
        const size_t n_ratios = batch_ratios.size();
        const double* ratio_ptrs[siglasso::max_response_batch];
        for (size_t t = 0; t < n_ratios; ++t) ratio_ptrs[t] = batch_ratios[t].data;
        const auto check_ratios_vec = [&](const double* vec, size_t q) {
            if (n_ratios < 2) return false;
            double dots[siglasso::max_response_batch];
            bound_dots_multi(vec, ratio_ptrs, n_ratios, n, dots);
            double maximum = 0.;
            const double cut = cutoff();
            const double scale_q = (1 + rounding) * weights[k + q] / n;
            for (size_t t = 0; t < n_ratios; ++t) {
                const double cand = (dots[t] + tiny) * scale_q + slack;
                if (!std::isfinite(cand) || !(cand < target_cut(t, cut))) return false;
                maximum = std::max(maximum, dots[t]);
            }
            return target_scaled_cut_ ? true : excluded(maximum, q);
        };
        auto individual = [&](const double* v, const float* channel_norm, size_t q) {
            if (n_ratios < 2) return false;
            mul_float_array(channel_norm, v, values, n);
            return check_ratios_vec(values, q);
        };
        // Check tighter tail-L2 pair bound for a given b-channel (or root block) in non-ForwardPair mode.
        const auto tail_pair_excluded = [&](const float* b_norm, const float* b_tail, size_t q) {
            if (!b_tail) return false;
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
                const double tb = std::abs(residual.data[i]) * double(first_norm[i]) *
                    (max_I_ptr[i] * double(b_tail[i]) + max_J_ptr[i] * bnrm);
                const double mv = std::min(frob, tb);
                if (n_ratios >= 2) values[i] = mv;
                sum += mv;
            }
            if (excluded(sum, q)) return true;
            return n_ratios >= 2 ? check_ratios_vec(values, q) : false;
        };
        bool skip_pairs = false;
        if (levels == 2) {
            const float* pair_norm = ForwardPair ? first_norm : root_norm;
            const bool has_tail = !ForwardPair && root_tail != nullptr;
            if (excluded(bound_dot(pair_norm, operators, n), 2) ||
                (!has_tail && individual(operators, pair_norm, 2)) ||
                (has_tail && tail_pair_excluded(root_norm, root_tail, 2))) {
                if (!need_deg1) { ++stats.terminal_pruned; return; }
                skip_pairs = true;
            }
        }
        const auto grouped_norm = [&](const double* v) {
            std::array<double, sample_groups> gn{};
            for (size_t g = 0; g < sample_groups; ++g) {
                const size_t first = n * g / sample_groups, end = n * (g + 1) / sample_groups;
                const double sum = bound_dot(v + first, v + first, end - first);
                gn[g] = std::sqrt(sum + tiny);
            }
            return gn;
        };
        struct ResponseGroups {
            const double* values;
            std::array<std::array<double, sample_groups>, siglasso::max_response_batch> norms;
            size_t ready = 0;
        };
        const auto coarse = [&](const auto& group, size_t a) {
            double sum = 0;
            for (size_t g = 0; g < sample_groups; ++g) sum += group[g] * channel_group_norms_.data[a * sample_groups + g];
            return sum;
        };
        const auto separated = [&](ResponseGroups& groups, size_t a, size_t q) {
            if (n_ratios < 2) return false;
            double largest = 0.;
            const double cut = cutoff();
            const double scale_q = (1 + rounding) * weights[k + q] / n;
            for (size_t t = 0; t < n_ratios; ++t) {
                if (t == groups.ready) {
                    for (size_t g = 0; g < sample_groups; ++g) {
                        const size_t first = n * g / sample_groups, end = n * (g + 1) / sample_groups;
                        const double squared = weighted_square(groups.values + first, ratio_ptrs[t] + first, end - first);
                        groups.norms[t][g] = std::sqrt(squared + tiny);
                    }
                    ++groups.ready;
                }
                const double val = coarse(groups.norms[t], a);
                const double cand = (val + tiny) * scale_q + slack;
                if (!std::isfinite(cand) || !(cand < target_cut(t, cut))) return false;
                largest = std::max(largest, val);
            }
            return target_scaled_cut_ ? true : excluded(largest, q);
        };
        siglasso::Word word = node.word; word.push_back(0);
        const auto& floor = task.range.floor;
        const auto& ceiling = task.range.ceiling;
        const size_t floor_a = Grouped && floor.length ? floor.letter(node.word) : 0;
        const size_t ceiling_a = Grouped && ceiling.length ? ceiling.letter(node.word) : d;
        const size_t floor_b = Grouped && floor.length ? floor.letter(node.word, 1) : 0;
        const size_t ceiling_b = Grouped && ceiling.length ? ceiling.letter(node.word, 1) : d;
        const auto cut = Grouped && options.order == SignatureOrder::lyndon && k && !floor.length ? siglasso::last_factor(node.word) : siglasso::PeriodicWord{};
        const EndpointMask* last[2]{};
        if (Grouped && endpoints_ && k) for (size_t q = 1; q <= levels; ++q) {
            last[q - 1] = endpoint_mask(node.word.front(), k + q, residual, alpha);
            if (last[q - 1]) result.omitted = std::max(result.omitted, last[q - 1]->omitted);
        }
        const double single_err_pad = !visit_column
            ? ((64. * (n + 1) * std::numeric_limits<double>::epsilon()) * 2. * (residual_mass_ / n) + std::numeric_limits<double>::min())
            : 0.;
        // Test a dyadic alphabet block using the largest channel norm in each
        // sample group. Leaves share the exact signed contraction below.
        const auto screened_channels = [&](size_t first, size_t end, size_t block, const auto& group,
                ResponseGroups& separate, size_t q, auto&& refine, auto&& visit_range) {
            if (!Grouped || end <= first + 3) {
                visit_range(first, end);
                return;
            }
            while (block < alphabet.size()) {
                const auto [lo, hi] = alphabet[block];
                if (lo >= end) break;
                const size_t span = hi - lo;
                if (hi <= first) { block += 2 * span - 1; continue; }
                if (span >= 4) {
                    const auto index = norm_index(block);
                    if (excluded(coarse(group, index), q) || separated(separate, index, q) || refine(index)) {
                        block += 2 * span - 1; continue;
                    }
                }
                if (span <= 3) {
                    visit_range(std::max(first, lo), std::min(end, hi));
                    block += 2 * span - 1;
                } else ++block;
            }
        };
        const auto visit = [&](size_t q, const double* factors) {
            const bool pair = q == 2;
            const size_t group_block = ForwardPair && pair ? 0 : task.block;
            size_t first = ForwardPair && pair ? 0 : task.low, end = ForwardPair && pair ? d : task.high;
            if (Grouped && floor.length && (!pair || word[k + 1] <= floor_b)) first = std::max(first, floor_a + 1);
            if (Grouped && ceiling.length && pair && word[k + 1] > ceiling_b) end = std::min(end, ceiling_a);
            if (first >= end) return;
            const auto* inner_mask = Grouped && (ForwardPair || !pair) ? last[q - 1] : nullptr;
            if (inner_mask && !inner_mask->any(first, end)) return;
            const float* block_n = ForwardPair && pair ? inner_norm : first_norm;
            if (excluded(bound_dot(block_n, norms, n), q) || individual(norms, block_n, q)) return;
            const auto group = grouped_norm(norms);
            ResponseGroups separate{norms, {}};
            bool projected = false;
            size_t hot_target = 0;
            const auto projection = [&](size_t index) {
                if (primitive_norms_.owner) {
                    if (!projected) {
                        if (!difference_norms_.owner) difference_norms_ = alloc(2 * n);
                        double* diff = difference_norms_.data + n;
                        std::fill_n(diff, n, 0.);
                        if (factors) {
                            for (size_t j = 1; j < l; ++j) {
                                const double* fcur = factors + j * n;
                                const double* fprv = factors + (j - 1) * n;
                                size_t i = 0;
                                for (; i + lanes <= n; i += lanes) {
                                    const auto dv = hn::Sub(hn::LoadU(tag, fcur + i), hn::LoadU(tag, fprv + i));
                                    hn::StoreU(hn::MulAdd(dv, dv, hn::LoadU(tag, diff + i)), tag, diff + i);
                                }
                                for (; i < n; ++i) {
                                    const double delta = fcur[i] - fprv[i];
                                    diff[i] += delta * delta;
                                }
                            }
                            for (size_t i = 0; i < n; ++i) {
                                difference_norms_.data[i] = std::abs(residual.data[i] * factors[i]);
                                diff[i] = std::abs(residual.data[i]) * std::sqrt(diff[i] + tiny);
                            }
                        } else {
                            for (size_t i = 0; i < n; ++i) {
                                difference_norms_.data[i] = std::abs(residual.data[i]);
                                diff[i] = std::abs(residual.data[i]) * std::sqrt(tiny);
                            }
                        }
                        projected = true;
                    }
                    const float* endpoint = primitive_norms_.data + 2 * index * n;
                    const float* direct = terminal_sample_norms_.data + index * n;
                    size_t i = 0;
                    for (; i + lanes <= n; i += lanes) {
                        const auto prim = hn::MulAdd(hn::LoadU(tag, difference_norms_.data + i),
                            hn::PromoteTo(tag, hn::LoadU(ftag, endpoint + i)),
                            hn::Mul(hn::LoadU(tag, difference_norms_.data + n + i),
                                hn::PromoteTo(tag, hn::LoadU(ftag, endpoint + n + i))));
                        const auto dir = hn::Mul(hn::LoadU(tag, norms + i), hn::PromoteTo(tag, hn::LoadU(ftag, direct + i)));
                        hn::StoreU(hn::Min(dir, prim), tag, values + i);
                    }
                    for (; i < n; ++i) {
                        const double primitive = difference_norms_.data[i] * double(endpoint[i])
                            + difference_norms_.data[n + i] * double(endpoint[n + i]);
                        values[i] = std::min(norms[i] * double(direct[i]), primitive);
                    }
                    if (n_ratios == 0) return excluded(absolute_sum({values, n, {}}), q);
                    return check_ratios_vec(values, q);
                }
                if (!leaf_boxes_.owner) return false;
                const size_t targets = std::max<size_t>(1, batch_signed.size());
                if (index < d && l < 6) return false;
                if (!projected) {
                    project_terminal(factors, rounding, tiny);
                    projected = true;
                }
                const double cut_now = cutoff();
                const double scale_q = (1 + rounding) * weights[k + q] / n;
                double maximum = 0.;
                if (!projected_radii_check(index, targets, residual, scale_q, slack, tiny, cut_now, maximum, hot_target))
                    return false;
                return target_scaled_cut_ ? true : excluded(maximum, q);
            };
            const double score_factor = weights[k + q] / n;
            const auto eval_single_leaf = [&](size_t a_idx, const siglasso::Channel& ch, double fast_dot) {
                word[k + (ForwardPair && pair)] = a_idx;
                const double upper = siglasso::guard(std::abs(fast_dot) * score_factor + single_err_pad);
                const double cut_now = capacity ? cutoff() : alpha;
                if (std::isfinite(upper) && (capacity ? (upper < cut_now) : (upper <= alpha))) {
                    result.omitted = std::max(result.omitted, upper);
                    return;
                }
                contract_terminal(ch, factors, values);
                const double score = siglasso::finite(std::abs(dot(values, residual.data, n)) * score_factor);
                result.omitted = std::max(result.omitted, siglasso::guard(score));
                if (score > alpha && siglasso::shortlist(result.candidates, capacity, word, score, [&] {
                    auto column = alloc(n); copy(values, column.data, n); return column;
                })) {
                    ++stats.constructed;
                    if (shared_cutoff && capacity && result.candidates.size() == capacity) {
                        const double fl = result.candidates.front().score;
                        double cur = shared_cutoff->load(std::memory_order_relaxed);
                        while (fl > cur && !shared_cutoff->compare_exchange_weak(cur, fl, std::memory_order_relaxed)) {}
                    }
                }
            };
            // Hoist 4-channel batch buffer across all dyadic blocks visited by screened_channels.
            size_t batch_a[4];
            siglasso::Channel batch_ch[4];
            int cnt = 0;
            const bool leaf_has_proj = Grouped && leaf_boxes_.owner && l >= 6;
            const auto flush = [&] {
                if (!cnt) return;
                stats.terminal_correlations += cnt;
                stats.evaluated += cnt;
                if (cnt >= 2) {
                    for (int u = cnt; u < 4; ++u) batch_ch[u] = batch_ch[0];
                    if (!visit_column) {
                        double dots4[4];
                        contract_and_dot_4(batch_ch, factors, residual.data, dots4);
                        for (int u = 0; u < cnt; ++u) eval_single_leaf(batch_a[u], batch_ch[u], dots4[u]);
                    } else if (batch_leaf_count_ > 0) {
                        double dots4m[4][siglasso::max_response_batch];
                        contract_and_dots_4_multi(batch_ch, factors, batch_leaf_res_, batch_leaf_count_, dots4m);
                        for (int u = 0; u < cnt; ++u) {
                            bool any_hit = false;
                            for (size_t t = 0; t < batch_leaf_count_; ++t) {
                                const double dval = dots4m[u][t];
                                if (!std::isfinite(dval) || std::abs(dval) * score_factor + batch_leaf_allow_[t] >= leaf_pen(t)) {
                                    any_hit = true;
                                    break;
                                }
                            }
                            if (any_hit) {
                                word[k + (ForwardPair && pair)] = batch_a[u];
                                contract_terminal(batch_ch[u], factors, values);
                                visit_column(word, values);
                            }
                        }
                    } else {
                        for (int u = 0; u < cnt; ++u) {
                            word[k + (ForwardPair && pair)] = batch_a[u];
                            contract_terminal(batch_ch[u], factors, values);
                            visit_column(word, values);
                        }
                    }
                } else {
                    contract_terminal(batch_ch[0], factors, values);
                    if (!visit_column) {
                        word[k + (ForwardPair && pair)] = batch_a[0];
                        const double fast = std::abs(bound_dot(values, residual.data, n)) * score_factor;
                        const double upper = siglasso::guard(fast + single_err_pad);
                        const double cut_now = capacity ? cutoff() : alpha;
                        if (std::isfinite(upper) && (capacity ? (upper < cut_now) : (upper <= alpha))) {
                            result.omitted = std::max(result.omitted, upper);
                        } else {
                            const double score = siglasso::finite(std::abs(dot(values, residual.data, n)) * score_factor);
                            result.omitted = std::max(result.omitted, siglasso::guard(score));
                            if (score > alpha && siglasso::shortlist(result.candidates, capacity, word, score, [&] {
                                auto column = alloc(n); copy(values, column.data, n); return column;
                            })) {
                                ++stats.constructed;
                                if (shared_cutoff && capacity && result.candidates.size() == capacity) {
                                    const double fl = result.candidates.front().score;
                                    double cur = shared_cutoff->load(std::memory_order_relaxed);
                                    while (fl > cur && !shared_cutoff->compare_exchange_weak(cur, fl, std::memory_order_relaxed)) {}
                                }
                            }
                        }
                    } else if (batch_leaf_count_ > 0) {
                        double dots1m[siglasso::max_response_batch];
                        bound_dots_multi(values, batch_leaf_res_, batch_leaf_count_, n, dots1m);
                        bool any_hit = false;
                        for (size_t t = 0; t < batch_leaf_count_; ++t) {
                            const double dval = dots1m[t];
                            if (!std::isfinite(dval) || std::abs(dval) * score_factor + batch_leaf_allow_[t] >= leaf_pen(t)) {
                                any_hit = true;
                                break;
                            }
                        }
                        if (any_hit) {
                            word[k + (ForwardPair && pair)] = batch_a[0];
                            visit_column(word, values);
                        }
                    } else {
                        word[k + (ForwardPair && pair)] = batch_a[0];
                        visit_column(word, values);
                    }
                }
                cnt = 0;
            };
            const auto visit_range = [&](size_t low, size_t high) {
                for (size_t rank = low; rank < high; ++rank) {
                    const size_t a = Grouped ? letter(rank) : rank;
                    if (inner_mask && !inner_mask->any(rank, rank + 1)) continue;
                    word[k + (ForwardPair && pair)] = a;
                    if (excluded(coarse(group, a), q) || separated(separate, a, q) ||
                        (!active.empty() && active.count(word)) ||
                        excluded(bound_dot(terminal_sample_norms_.data + a * n, norms, n), q) ||
                        (!leaf_has_proj && individual(norms, terminal_sample_norms_.data + a * n, q)) ||
                        (Grouped && projection(a))) continue;
                    batch_a[cnt] = a;
                    batch_ch[cnt] = channel(a);
                    if (++cnt == 4) flush();
                }
            };
            if constexpr (!Grouped) {
                visit_range(first, end);
            } else if (cut.length) {
                const auto split = std::clamp<size_t>(cut.letter(node.word) +
                    (!pair || word[k + 1] <= cut.letter(node.word, 1)), first, end);
                if (!cut.start) screened_channels(split, end, task.block, group, separate, q, projection, visit_range);
                screened_channels(first, split, task.block, group, separate, q, projection, visit_range);
                if (cut.start) screened_channels(split, end, task.block, group, separate, q, projection, visit_range);
            } else screened_channels(first, end, group_block, group, separate, q, projection, visit_range);
            flush();
        };
        if (need_deg1) visit(1, root_node ? nullptr : node.integrals.data);
        if (levels == 2 && !skip_pairs && (!Grouped || !last[1] || last[1]->any(0, d))) {
            word.push_back(0);
            const auto group = grouped_norm(operators);
            ResponseGroups separate{operators, {}};
            const size_t first_b = Grouped && floor.length && task.high == floor_a + 1 ? floor_b + 1 : 0;
            const size_t end_b = Grouped && ceiling.length && task.low == ceiling_a ? ceiling_b + 1 : d;
            bool tail_ready = false;
            const auto exclude_tail = [&](size_t b) {
                if (ForwardPair || !tail_bounds_.owner || !node.term_stats.owner || node.term_stats.size < 5 * n || n_ratios < 2)
                    return false;
                if (tail_workspace_.size < 2 * n) tail_workspace_ = alloc(2 * n);
                double* left = tail_workspace_.data;
                double* diagonal = left + n;
                if (!tail_ready) {
                    const double* nsq_ptr = node.term_stats.data;
                    const double* dsq_ptr = nsq_ptr + 4 * n;
                    const auto vtiny = hn::Set(tag, tiny);
                    size_t i = 0;
                    for (; i + lanes <= n; i += lanes) {
                        const auto weight = hn::Mul(hn::Abs(hn::LoadU(tag, residual.data + i)),
                                                    hn::PromoteTo(tag, hn::LoadU(ftag, first_norm + i)));
                        hn::StoreU(hn::Mul(weight, hn::Sqrt(hn::Add(hn::LoadU(tag, nsq_ptr + i), vtiny))), tag, left + i);
                        hn::StoreU(hn::Mul(weight, hn::Sqrt(hn::Add(hn::LoadU(tag, dsq_ptr + i), vtiny))), tag, diagonal + i);
                    }
                    for (; i < n; ++i) {
                        const double weight = std::abs(residual.data[i]) * double(first_norm[i]);
                        left[i] = weight * std::sqrt(nsq_ptr[i] + tiny);
                        diagonal[i] = weight * std::sqrt(dsq_ptr[i] + tiny);
                    }
                    tail_ready = true;
                }
                // h_j = I_j * tail_{j+1} + (I_j - J_j) * step_j.
                const float* bounds = tail_bounds_.data + 2 * b * n;
                const float* sbounds = bounds + n;
                size_t i = 0;
                for (; i + lanes <= n; i += lanes) {
                    const auto v = hn::MulAdd(hn::LoadU(tag, left + i), hn::PromoteTo(tag, hn::LoadU(ftag, bounds + i)),
                                              hn::Mul(hn::LoadU(tag, diagonal + i), hn::PromoteTo(tag, hn::LoadU(ftag, sbounds + i))));
                    hn::StoreU(v, tag, values + i);
                }
                for (; i < n; ++i) values[i] = left[i] * double(bounds[i]) + diagonal[i] * double(sbounds[i]);
                return check_ratios_vec(values, 2);
            };
            const auto block_tail_refine = [&](size_t index) {
                if constexpr (ForwardPair) return false;
                else return tail_l2_norms_.owner && tail_pair_excluded(terminal_sample_norms_.data + index * n, tail_l2_norms_.data + index * n, 2);
            };
            const auto second_letters = [&](size_t low, size_t high) {
                const auto vhalf = hn::Set(tag, 0.5);
                const auto v12th = hn::Set(tag, 1. / 12.);
                const auto vtiny = hn::Set(tag, tiny);
                const bool use_tail = !ForwardPair && tail_l2_norms_.owner;
                constexpr size_t B = 64;
                alignas(32) double tv_buf[B], nv_buf[B];
                for (size_t rank = low; rank < high; ++rank) {
                    const size_t b = Grouped ? letter(rank) : rank;
                    if (Grouped && !ForwardPair && last[1] && !last[1]->any(rank, rank + 1)) continue;
                    if (excluded(coarse(group, b), 2) || separated(separate, b, 2)) continue;
                    if (excluded(bound_dot(terminal_sample_norms_.data + b * n, operators, n), 2)) continue;
                    if (use_tail) {
                        if (tail_pair_excluded(terminal_sample_norms_.data + b * n, tail_l2_norms_.data + b * n, 2)) continue;
                    } else if (individual(operators, terminal_sample_norms_.data + b * n, 2)) continue;
                    if (exclude_tail(b)) continue;
                    word[k + (ForwardPair ? 0 : 1)] = b;
                    const auto dx = channel(b);
                    const size_t dx_stride = dx.dimension * n;
                    const size_t dx0_stride = implicit_lin ? dx0_ch.dimension * n : 0;
                    // L1-tiled unit-stride loop (B=64 doubles, j middle, k inner) avoids 4KB/2KB L1D aliasing.
                    for (size_t i0 = 0; i0 < n; i0 += B) {
                        const size_t len = std::min(B, n - i0);
                        std::fill_n(tv_buf, len, 0.);
                        std::fill_n(nv_buf, len, 0.);
                        for (size_t s = 0; s < l; ++s) {
                            const size_t j = ForwardPair ? s : l - 1 - s;
                            const double* step = dx.values.data + j * dx_stride + i0;
                            const double* iv_ptr = root_node ? nullptr : node.integrals.data + j * n + i0;
                            const double* d0_ptr = implicit_lin ? dx0_ch.values.data + j * dx0_stride + i0 : nullptr;
                            const double* lv_ptr = (!root_node && !implicit_lin) ? node.linear_integrals.data + j * n + i0 : nullptr;
                            double* prod_out = products + j * n + i0;
                            size_t m = 0;
                            for (; m + lanes <= len; m += lanes) {
                                const auto st = hn::LoadU(tag, step + m);
                                const auto iv = root_node ? hn::Set(tag, 1.) : hn::LoadU(tag, iv_ptr + m);
                                const auto lv = root_node ? vhalf : (implicit_lin ? hn::MulAdd(v12th, hn::LoadU(tag, d0_ptr + m), hn::Mul(vhalf, iv))
                                                                                  : hn::LoadU(tag, lv_ptr + m));
                                auto tv = hn::LoadU(tag, tv_buf + m);
                                decltype(tv) hv;
                                if constexpr (ForwardPair) {
                                    hv = hn::MulAdd(hn::Sub(iv, lv), st, tv);
                                    tv = hn::MulAdd(iv, st, tv);
                                } else {
                                    tv = hn::Add(tv, st);
                                    hv = hn::NegMulAdd(lv, st, hn::Mul(iv, tv));
                                }
                                hn::StoreU(tv, tag, tv_buf + m);
                                hn::StoreU(hv, tag, prod_out + m);
                                hn::StoreU(hn::MulAdd(hv, hv, hn::LoadU(tag, nv_buf + m)), tag, nv_buf + m);
                            }
                            for (; m < len; ++m) {
                                const double st = step[m];
                                const double iv = root_node ? 1. : iv_ptr[m];
                                const double lv = root_node ? 0.5 : (implicit_lin ? (0.5 * iv + (1. / 12.) * d0_ptr[m]) : lv_ptr[m]);
                                double hv;
                                if constexpr (ForwardPair) {
                                    hv = tv_buf[m] + (iv - lv) * st;
                                    tv_buf[m] += iv * st;
                                } else {
                                    tv_buf[m] += st;
                                    hv = iv * tv_buf[m] - lv * st;
                                }
                                prod_out[m] = hv;
                                nv_buf[m] += hv * hv;
                            }
                        }
                        size_t m = 0;
                        for (; m + lanes <= len; m += lanes) {
                            const auto nv = hn::Sqrt(hn::Add(hn::LoadU(tag, nv_buf + m), vtiny));
                            hn::StoreU(hn::Mul(hn::Abs(hn::LoadU(tag, residual.data + i0 + m)), nv), tag, norms + i0 + m);
                        }
                        for (; m < len; ++m) norms[i0 + m] = std::abs(residual.data[i0 + m]) * std::sqrt(nv_buf[m] + tiny);
                    }
                    visit(2, products);
                }
            };
            if constexpr (!Grouped) {
                second_letters(0, d);
            } else if constexpr (ForwardPair) {
                screened_channels(task.low, task.high, task.block, group, separate, 2, [](size_t) { return false; }, second_letters);
            } else screened_channels(first_b, end_b, 0, group, separate, 2, block_tail_refine, second_letters);
        }
        if (correlations_before == stats.terminal_correlations) ++stats.terminal_pruned;
    }
    // Contract the nonnegative suffix envelope with the residual over each time panel.
    double panel_bound(const siglasso::Probe& task, const float* moments, const float* moment_l2, const siglasso::Array& residual, double slack, double threshold) {
        const size_t n = options.samples;
        if (!panel_scratch_.owner) panel_scratch_ = alloc(n);
        return compact_bound(task.block, moments, moment_l2, residual, panel_scratch_.data, slack, threshold);
    }

    double bound(const siglasso::Probe& task, const siglasso::Array& residual, double threshold) override {
        const size_t n = options.samples, k = task.node->word.size();
        const size_t first = highest_degree_only ? options.degree - k - 1 : 0;
        const size_t levels = (proposal_degree ? proposal_degree : options.degree) - k;
        const size_t n_panels = panels();
        const size_t n_planes = n_panels ? task.node->moments.size / (n_panels * n) : 0;
        const double err_factor = 1. + siglasso::terminal_roundoff(options.degree, n, options.length - 1);
        const double slack = siglasso::terminal_roundoff(options.degree, n, options.length - 1) * residual_mass_ / n;
        double best = 0.;
        // Check lowest degree first (largest and cheapest bound) for instant early exit on non-pruned subtrees.
        for (size_t q = first; q < levels; ++q) {
            if (endpoints_ && k) {
                const auto* mask = endpoint_mask(task.node->word.front(), k + q + 1, residual, threshold);
                if (mask && !mask->any(q ? 0 : task.low, q ? options.dimension : task.high)) {
                    best = std::max(best, mask->omitted);
                    continue;
                }
            }
            const size_t plane = (n_planes == 1) ? 0 : q;
            // On each sample group, use Cauchy-Schwarz for a fixed channel,
            // then take the maximum channel norm within the alphabet block.
            if (panel_response_norms_.owner && task.node->moment_norms.owner) {
                const size_t stride = n_panels * sample_groups, targets = batch_absolute.size();
                const auto* norms = task.node->moment_norms.data + plane * stride;
                const auto* block = panel_response_norms_.data + task.block * targets * stride;
                double upper = 0.;
                bool pruned_all = true;
                for (size_t t = 0; t < targets; ++t) {
                    const double u = bound_dot(norms, block + t * stride, stride) * err_factor + slack;
                    if (!std::isfinite(u) || !(u < target_cut(t, threshold))) { pruned_all = false; break; }
                    upper = std::max(upper, u);
                }
                if (pruned_all) { best = std::max(best, upper); continue; }
            }
            const float* ml2 = task.node->moment_l2.owner ? task.node->moment_l2.at(plane * n) : nullptr;
            const double raw = panel_bound(task, task.node->moments.at(plane * n_panels * n), ml2, residual, slack, threshold);
            double total = raw < 0. ? 0. : raw + slack;
            if (q == 0 && total >= threshold && task.high - task.low > 1 && increments.owner)
                total = std::min(total, siglasso::finite(energy_bound(task, residual) * weights[k + 1] / n));
            best = std::max(best, siglasso::finite(total));
            if (best >= threshold) break;
        }
        return best;
    }
    void child_basis(const siglasso::Node& parent, size_t j, double* integral, double* linear) {
        const size_t n = options.samples, l = options.length - 1, k = parent.word.size();
        const auto* start = prefix_start(parent, j);
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        const auto vhalf = hn::Set(tag, 0.5), vthird = hn::Set(tag, 1. / 3.);
        size_t i = 0;
        if (linear) {
            for (; i + lanes <= n; i += lanes) {
                const auto s0 = hn::LoadU(tag, start + i);
                auto iv = hn::Mul(s0, vhalf), lv = hn::Mul(s0, vthird);
                for (size_t a = 1; a <= k; ++a) {
                    const double scale = 1. / weights[a + 1];
                    const auto fv = hn::LoadU(tag, parent.tt_state.data + ((a - 1) * l + j) * n + i);
                    iv = hn::MulAdd(hn::Set(tag, scale / (a + 2)), fv, iv);
                    lv = hn::MulAdd(hn::Set(tag, scale / (a + 3)), fv, lv);
                }
                hn::StoreU(iv, tag, integral + i);
                hn::StoreU(lv, tag, linear + i);
            }
        } else {
            for (; i + lanes <= n; i += lanes) {
                auto iv = hn::Mul(hn::LoadU(tag, start + i), vhalf);
                for (size_t a = 1; a <= k; ++a) {
                    const double scale = 1. / weights[a + 1];
                    const auto fv = hn::LoadU(tag, parent.tt_state.data + ((a - 1) * l + j) * n + i);
                    iv = hn::MulAdd(hn::Set(tag, scale / (a + 2)), fv, iv);
                }
                hn::StoreU(iv, tag, integral + i);
            }
        }
        for (; i < n; ++i) {
            double iv = start[i] * .5, lv = linear ? start[i] / 3. : 0.;
            for (size_t a = 1; a <= k; ++a) {
                const double scale = 1. / weights[a + 1];
                const double fv = parent.tt_state.data[((a - 1) * l + j) * n + i];
                iv += (scale / (a + 2)) * fv;
                if (linear) lv += (scale / (a + 3)) * fv;
            }
            integral[i] = iv;
            if (linear) linear[i] = lv;
        }
    }
    // Only I=integral(P) and J=integral(sP) are consumed by a terminal query.
    // Cache the parent's polynomial basis across siblings and pre-accumulate
    // norms_sq, operators_sq, max_I, max_J (and diagonal_sq) on the fly.
    siglasso::NodePtr terminal_child(const siglasso::Probe& task) override {
        const size_t n = options.samples, l = options.length - 1;
        const auto& parent = *task.node;
        const size_t k = parent.word.size(), letter = this->letter(task.low);
        auto child = std::make_shared<siglasso::Node>();
        child->word = parent.word; child->word.push_back(letter);
        child->metadata = account(512 + child->word.size() * 64);
        const bool two = (proposal_degree ? proposal_degree : options.degree) - k - 1 == 2;
        const bool has_diag = two && tail_bounds_.owner;
        const bool implicit_lin = two && k == 0 && is_channel_pinned(letter);
        child->implicit_linear = implicit_lin;
        const size_t stats_n = two ? (4 + size_t(has_diag)) * n : n;
        const size_t lin_n = (two && !implicit_lin) ? n * l : 0;
        const size_t slab_size = n + n * l + lin_n + stats_n;
        if (terminal_child_storage_.size < slab_size || terminal_child_storage_.owner.use_count() != 1)
            terminal_child_storage_ = alloc(slab_size);
        auto& slab = terminal_child_storage_;
        child->values = {slab.data, n, slab.owner};
        child->integrals = {slab.data + n, n * l, slab.owner};
        if (lin_n) child->linear_integrals = {slab.data + n + n * l, n * l, slab.owner};
        child->term_stats = {slab.data + n + n * l + lin_n, stats_n, slab.owner};
        fill(child->values, 0.);
        double* nsq = child->term_stats.data;
        double* osq = two ? nsq + n : nullptr;
        double* maxI = two ? nsq + 2 * n : nullptr;
        double* maxJ = two ? nsq + 3 * n : nullptr;
        double* dsq = has_diag ? nsq + 4 * n : nullptr;
        std::fill_n(nsq, stats_n, 0.);
        const auto steps = channel(letter);
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        const auto vhalf = hn::Set(tag, 0.5);
        const auto vthird = hn::Set(tag, 1. / 3.);
        const bool parent_root = (k == 0);
        const size_t basis_size = (two ? 2 : 1) * n * l;
        const bool reuse_basis = !parent_root && l > 0 &&
            (!options.memory_limit || (options.degree >= 4 && basis_size * sizeof(double) <= budget->available() / 8));
        if (reuse_basis) {
            if (terminal_parent_.lock() != task.node || terminal_basis_.size != basis_size) {
                if (terminal_basis_.size != basis_size) terminal_basis_ = alloc(basis_size);
                for (size_t j = 0; j < l; ++j) {
                    auto* bI = terminal_basis_.data + j * n;
                    child_basis(parent, j, bI, two ? bI + n * l : nullptr);
                }
                terminal_parent_ = task.node;
            }
            constexpr size_t B = 128;
            const size_t dx_stride = steps.dimension * n;
            for (size_t i0 = 0; i0 < n; i0 += B) {
                const size_t len = std::min(B, n - i0);
                double* cval = child->values.data + i0;
                double* ns = nsq + i0;
                double* os = two ? osq + i0 : nullptr;
                double* mI = two ? maxI + i0 : nullptr;
                double* mJ = two ? maxJ + i0 : nullptr;
                double* ds = has_diag ? dsq + i0 : nullptr;
                for (size_t j = 0; j < l; ++j) {
                    const double* dx = steps.values.data + j * dx_stride + i0;
                    const double* bI = terminal_basis_.data + j * n + i0;
                    const double* bJ = two ? terminal_basis_.data + (l + j) * n + i0 : nullptr;
                    const double* pint = parent.integrals.data + j * n + i0;
                    double* I = child->integrals.data + j * n + i0;
                    double* J = lin_n ? child->linear_integrals.data + j * n + i0 : nullptr;
                    const double rem = static_cast<double>(l - j - 1);
                    const auto vrem = hn::Set(tag, rem);
                    size_t m = 0;
                    if (two) {
                        for (; m + lanes <= len; m += lanes) {
                            const auto dv = hn::LoadU(tag, dx + m);
                            const auto cv = hn::LoadU(tag, cval + m);
                            const auto i_out = hn::MulAdd(dv, hn::LoadU(tag, bI + m), cv);
                            const auto j_out = hn::MulAdd(dv, hn::LoadU(tag, bJ + m), hn::Mul(vhalf, cv));
                            const auto c_out = hn::MulAdd(dv, hn::LoadU(tag, pint + m), cv);
                            hn::StoreU(i_out, tag, I + m);
                            if (J) hn::StoreU(j_out, tag, J + m);
                            hn::StoreU(c_out, tag, cval + m);
                            const auto i2 = hn::Mul(i_out, i_out);
                            hn::StoreU(hn::Add(hn::LoadU(tag, ns + m), i2), tag, ns + m);
                            const auto diag = hn::Sub(i_out, j_out);
                            const auto d2 = hn::Mul(diag, diag);
                            if (ds) hn::StoreU(hn::Add(hn::LoadU(tag, ds + m), d2), tag, ds + m);
                            hn::StoreU(hn::Add(hn::LoadU(tag, os + m), hn::MulAdd(vrem, i2, d2)), tag, os + m);
                            hn::StoreU(hn::Max(hn::LoadU(tag, mI + m), hn::Abs(i_out)), tag, mI + m);
                            hn::StoreU(hn::Max(hn::LoadU(tag, mJ + m), hn::Abs(j_out)), tag, mJ + m);
                        }
                        for (; m < len; ++m) {
                            const double dv = dx[m], cv = cval[m];
                            const double i_out = cv + dv * bI[m];
                            const double j_out = 0.5 * cv + dv * bJ[m];
                            I[m] = i_out;
                            if (J) J[m] = j_out;
                            cval[m] = cv + dv * pint[m];
                            const double i2 = i_out * i_out;
                            ns[m] += i2;
                            const double diag = i_out - j_out;
                            const double d2 = diag * diag;
                            if (ds) ds[m] += d2;
                            os[m] += d2 + rem * i2;
                            mI[m] = std::max(mI[m], std::abs(i_out));
                            mJ[m] = std::max(mJ[m], std::abs(j_out));
                        }
                    } else {
                        for (; m + lanes <= len; m += lanes) {
                            const auto dv = hn::LoadU(tag, dx + m);
                            const auto cv = hn::LoadU(tag, cval + m);
                            const auto i_out = hn::MulAdd(dv, hn::LoadU(tag, bI + m), cv);
                            const auto c_out = hn::MulAdd(dv, hn::LoadU(tag, pint + m), cv);
                            hn::StoreU(i_out, tag, I + m);
                            hn::StoreU(c_out, tag, cval + m);
                            hn::StoreU(hn::MulAdd(i_out, i_out, hn::LoadU(tag, ns + m)), tag, ns + m);
                        }
                        for (; m < len; ++m) {
                            const double dv = dx[m], cv = cval[m];
                            const double i_out = cv + dv * bI[m];
                            I[m] = i_out;
                            cval[m] = cv + dv * pint[m];
                            ns[m] += i_out * i_out;
                        }
                    }
                }
            }
            return child;
        }
        for (size_t j = 0; j < l; ++j) {
            const double* dx = steps.values.data + j * steps.dimension * n;
            double* I = child->integrals.data + j * n;
            double* J = lin_n ? child->linear_integrals.data + j * n : nullptr;
            const double* start = parent_root ? nullptr : prefix_start(parent, j);
            const double* pint = parent_root ? nullptr : parent.integrals.data + j * n;
            double* cval = child->values.data;
            const double rem = static_cast<double>(l - j - 1);
            const auto vrem = hn::Set(tag, rem);
            size_t i = 0;
            if (two) {
                for (; i + lanes <= n; i += lanes) {
                    const auto s0 = parent_root ? hn::Set(tag, 1.) : hn::LoadU(tag, start + i);
                    auto iv = hn::Mul(s0, vhalf);
                    auto jv = hn::Mul(s0, vthird);
                    for (size_t a = 1; a <= k; ++a) {
                        const double* F = parent.tt_state.data + ((a - 1) * l + j) * n;
                        const double scale = 1. / weights[a + 1];
                        const auto fv = hn::LoadU(tag, F + i);
                        iv = hn::MulAdd(hn::Set(tag, scale / (a + 2)), fv, iv);
                        jv = hn::MulAdd(hn::Set(tag, scale / (a + 3)), fv, jv);
                    }
                    const auto dv = hn::LoadU(tag, dx + i);
                    const auto cv = hn::LoadU(tag, cval + i);
                    const auto j_out = hn::MulAdd(dv, jv, hn::Mul(vhalf, cv));
                    const auto i_out = hn::MulAdd(dv, iv, cv);
                    const auto c_out = parent_root ? hn::Add(cv, dv) : hn::MulAdd(dv, hn::LoadU(tag, pint + i), cv);
                    if (J) hn::StoreU(j_out, tag, J + i);
                    hn::StoreU(i_out, tag, I + i);
                    hn::StoreU(c_out, tag, cval + i);
                    const auto i2 = hn::Mul(i_out, i_out);
                    hn::StoreU(hn::Add(hn::LoadU(tag, nsq + i), i2), tag, nsq + i);
                    const auto diag = hn::Sub(i_out, j_out);
                    const auto d2 = hn::Mul(diag, diag);
                    if (dsq) hn::StoreU(hn::Add(hn::LoadU(tag, dsq + i), d2), tag, dsq + i);
                    hn::StoreU(hn::Add(hn::LoadU(tag, osq + i), hn::MulAdd(vrem, i2, d2)), tag, osq + i);
                    hn::StoreU(hn::Max(hn::LoadU(tag, maxI + i), hn::Abs(i_out)), tag, maxI + i);
                    hn::StoreU(hn::Max(hn::LoadU(tag, maxJ + i), hn::Abs(j_out)), tag, maxJ + i);
                }
            } else {
                for (; i + lanes <= n; i += lanes) {
                    const auto s0 = parent_root ? hn::Set(tag, 1.) : hn::LoadU(tag, start + i);
                    auto iv = hn::Mul(s0, vhalf);
                    for (size_t a = 1; a <= k; ++a) {
                        const double* F = parent.tt_state.data + ((a - 1) * l + j) * n;
                        const double scale = 1. / weights[a + 1];
                        iv = hn::MulAdd(hn::Set(tag, scale / (a + 2)), hn::LoadU(tag, F + i), iv);
                    }
                    const auto dv = hn::LoadU(tag, dx + i);
                    const auto cv = hn::LoadU(tag, cval + i);
                    const auto i_out = hn::MulAdd(dv, iv, cv);
                    const auto c_out = parent_root ? hn::Add(cv, dv) : hn::MulAdd(dv, hn::LoadU(tag, pint + i), cv);
                    hn::StoreU(i_out, tag, I + i);
                    hn::StoreU(c_out, tag, cval + i);
                    hn::StoreU(hn::MulAdd(i_out, i_out, hn::LoadU(tag, nsq + i)), tag, nsq + i);
                }
            }
            for (; i < n; ++i) {
                const double s0 = parent_root ? 1. : start[i];
                double iv = s0 * .5;
                double jv = two ? s0 / 3. : 0.;
                for (size_t a = 1; a <= k; ++a) {
                    const double f = parent.tt_state.data[((a - 1) * l + j) * n + i];
                    const double scale = 1. / weights[a + 1];
                    iv += (scale / (a + 2)) * f;
                    if (two) jv += (scale / (a + 3)) * f;
                }
                const double i_out = cval[i] + dx[i] * iv;
                I[i] = i_out;
                nsq[i] += i_out * i_out;
                if (two) {
                    const double j_out = .5 * cval[i] + dx[i] * jv;
                    if (J) J[i] = j_out;
                    const double diag = i_out - j_out;
                    const double d2 = diag * diag;
                    if (dsq) dsq[i] += d2;
                    osq[i] += d2 + rem * i_out * i_out;
                    maxI[i] = std::max(maxI[i], std::abs(i_out));
                    maxJ[i] = std::max(maxJ[i], std::abs(j_out));
                }
                cval[i] += parent_root ? dx[i] : dx[i] * pint[i];
            }
        }
        return child;
    }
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
        const bool p_root = !parent->coefficients.data;
        for (size_t j = 0; j < l; ++j) {
            const double* dx = steps.values.data + j * steps.dimension * n;
            double* val = node->values.data;
            if (extendible) copy(val, node->coefficients.data + j * (h + 1) * n, n);
            for (size_t a = 0; a < h; ++a) {
                const double* plane = p_root ? nullptr : parent->coefficients.data + (j * h + a) * n;
                size_t i = 0;
                if (plane) {
                    for (; i + lanes <= n; i += lanes)
                        hn::StoreU(hn::MulAdd(hn::Mul(hn::LoadU(tag, dx + i), vinv), hn::LoadU(tag, plane + i), hn::LoadU(tag, val + i)), tag, val + i);
                    for (; i < n; ++i) val[i] += (dx[i] * inv_h) * plane[i];
                } else {
                    for (; i + lanes <= n; i += lanes)
                        hn::StoreU(hn::MulAdd(hn::LoadU(tag, dx + i), vinv, hn::LoadU(tag, val + i)), tag, val + i);
                    for (; i < n; ++i) val[i] += dx[i] * inv_h;
                }
                if (extendible) copy(val, node->coefficients.data + (j * (h + 1) + a + 1) * n, n);
            }
        }
        return node;
    }
    siglasso::NodePtr child(const siglasso::NodePtr& parent, size_t letter) override {
        const size_t n = options.samples, l = options.length - 1, k = parent->word.size();
        auto node = std::make_shared<siglasso::Node>();
        node->word = parent->word;
        node->word.push_back(letter);
        node->metadata = account(512 + node->word.size() * 64);
        node->values = alloc(n);
        fill(node->values, 0.);
        if (k + 1 < options.degree) {
            node->coefficients = alloc(n * l);
            node->tt_state = alloc((k + 1) * n * l);
        }
        const auto steps = channel(letter);
        const hn::ScalableTag<double> tag;
        const size_t lanes = hn::Lanes(tag);
        const bool p_root = (k == 0);
        for (size_t j = 0; j < l; ++j) {
            if (node->coefficients.owner) copy(node->values.data, node->coefficients.data + j * n, n);
            const double* step = steps.values.data + j * steps.dimension * n;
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
        }
        if (node->tt_state.owner) {
            for (size_t a = 0; a <= k; ++a) for (size_t j = 0; j < l; ++j) {
                const double* source = a ? parent->tt_state.data + ((a - 1) * l + j) * n : (p_root ? nullptr : prefix_start(*parent, j));
                const double* increment = steps.values.data + j * steps.dimension * n;
                double* target = node->tt_state.data + (a * l + j) * n;
                if (!source) {
                    copy(increment, target, n);
                } else {
                    size_t i = 0;
                    for (; i + lanes <= n; i += lanes) hn::StoreU(hn::Mul(hn::LoadU(tag, source + i), hn::LoadU(tag, increment + i)), tag, target + i);
                    for (; i < n; ++i) target[i] = source[i] * increment[i];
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
                T output = convert(value);
                if (j >= 3 && output < value) output = std::nextafter(output, std::numeric_limits<T>::infinity());
                return output;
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
        searches_.clear(); search_workers_.clear(); channels_.clear();
        for (auto& shard : cold_) shard.values = {};
        increments = {}; variation = {}; after = {}; total_variation = {}; alphabet_ratios = {}; compact_panels_.reset(); tt_suffix_ = {};
        responses_ = {}; normalization_ = {}; endpoint_variation_ = {}; terminal_workspace_ = {}; terminal_child_storage_ = {};
        terminal_sample_norms_ = {}; tail_l2_norms_ = {}; channel_group_norms_ = {};
        panel_scratch_ = {}; panel_response_norms_ = {};
        terminal_basis_ = {}; terminal_parent_.reset(); tail_bounds_ = {}; tail_workspace_ = {};
        projection_boxes_ = {}; leaf_boxes_ = {}; projection_workspace_ = {};
        primitive_norms_ = {}; difference_norms_ = {};
        endpoints_.reset(); endpoint_weights_ = {}; endpoint_masks_ = {};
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
                worker->increments = increments; worker->variation = variation; worker->after = after;
                worker->alphabet = alphabet; worker->alphabet_ratios = alphabet_ratios;
                worker->channel_source_ = this;
                searches_.push_back(std::make_unique<siglasso::Search>(*worker, root));
                search_workers_.push_back(std::move(worker));
            }
        }
        std::vector<siglasso::Probe> probes;
        probes.reserve(frontier_.size() + 16);
        const bool split_depth1 = !options.memory_limit && !terminal_only_ && search_degree() >= 4 &&
            options.order != SignatureOrder::lyndon && options.dimension >= 2 && options.dimension < threads;
        if (split_depth1) begin_query(residual);
        size_t split_done = 0;
        for (size_t blk : frontier_) {
            const auto [low, high] = alphabet[blk];
            if (split_depth1 && split_done < 4 && high - low == 1) {
                ++split_done;
                double thresh = alpha;
                if (shared_cutoff) thresh = std::max(thresh, shared_cutoff->load(std::memory_order_relaxed));
                const siglasso::Probe rprobe{root, low, high, blk};
                const double est = bound(rprobe, residual, thresh) * (1. + 1e-10);
                const double bnd = est >= 0 && std::isfinite(est) ? siglasso::guard(est) : std::numeric_limits<double>::infinity();
                ++stats.block_queries;
                if (bnd < thresh) {
                    result.omitted = std::max(result.omitted, bnd);
                    ++stats.pruned;
                    continue;
                }
                auto node = child(root, letter(low));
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
                    } else {
                        probes.push_back({node, slo, shi, sub_blk});
                    }
                };
                const size_t mid0 = options.dimension / 2;
                push_split(1);
                push_split(2 * mid0);
            } else {
                probes.push_back({root, low, high, blk});
            }
        }
        // Each frontier block owns a candidate heap until the workers join.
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
                worker.visit_column = visit_column; worker.batch_absolute = batch_absolute; worker.batch_ratios = batch_ratios; worker.batch_signed = batch_signed;
                worker.panel_response_norms_ = panel_response_norms_;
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
                worker.panel_response_norms_ = {};
                if (options.memory_limit) {
                    worker.terminal_workspace_ = {}; worker.terminal_child_storage_ = {};
                    worker.projection_workspace_ = {}; worker.panel_scratch_ = {};
                    worker.terminal_basis_ = {}; worker.terminal_parent_.reset(); worker.tail_workspace_ = {};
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
                siglasso::retain_candidate(result.candidates, capacity, candidate.word, candidate.score,
                    [&](siglasso::Candidate& kept) {
                        kept.values = std::move(candidate.values);
                        kept.proposal = std::move(candidate.proposal);
                    });
            }
        }
        std::sort(result.candidates.begin(), result.candidates.end(), siglasso::better);
        return true;
    }
    // Fast sub-ms lower-bound seeder for relative=1 and relative=2 max-correlation queries:
    // 1. Exact diagonal pure-power probe: m! * S_{(a,...,a)} = (end_a)^m (Chen identity).
    // 2. Greedy high-energy beam up to degree m probing cross-channel words.
    void probe_max_lower_bounds(const std::vector<siglasso::Array>& residuals, bool exact_deg,
                                std::vector<double>& lbs, std::vector<size_t>& best_degs) {
        if (options.lyndon_products || options.length <= 1 || endpoint_input_) return;
        const size_t n = options.samples, l = options.length - 1, d = options.dimension, m = options.degree;
        const size_t n_t = residuals.size();
        const double* rptrs[siglasso::max_response_batch];
        auto score_col = [&](const double* vals, size_t deg) {
            const double scale = weights[deg] / n;
            for (size_t t0 = 0; t0 < n_t; t0 += siglasso::max_response_batch) {
                const size_t cnt = std::min<size_t>(siglasso::max_response_batch, n_t - t0);
                for (size_t u = 0; u < cnt; ++u) rptrs[u] = residuals[t0 + u].data;
                double dots[siglasso::max_response_batch];
                bound_dots_multi(vals, rptrs, cnt, n, dots);
                for (size_t u = 0; u < cnt; ++u) {
                    const double approx = std::abs(dots[u]) * scale;
                    if (!std::isfinite(approx) || approx <= lbs[t0 + u] * (1. - 1e-4)) continue;
                    const double exact = siglasso::finite(std::abs(dot(vals, rptrs[u], n)) * scale);
                    if (exact > lbs[t0 + u]) {
                        lbs[t0 + u] = exact;
                        best_degs[t0 + u] = deg;
                    }
                }
            }
        };
        auto col = alloc(n);
        const size_t probe_d = std::min<size_t>(d, 64);
        for (size_t rank = 0; rank < probe_d; ++rank) {
            const size_t a = letter(rank);
            if (!is_channel_pinned(a)) continue;
            const auto ch = channel(a);
            contract_terminal(ch, nullptr, col.data);
            if (!exact_deg || m == 1) score_col(col.data, 1);
            if (m > 1) {
                const int mi = static_cast<int>(m);
                const double inv_fact = 1. / weights[m];
                for (size_t i = 0; i < n; ++i) col.data[i] = std::pow(col.data[i], mi) * inv_fact;
                score_col(col.data, m);
            }
        }
        // Greedy top-energy beam probe for degree >= 2 cross-channel words (< 1 ms).
        if (m < 2 || d < 2) return;
        constexpr size_t beam_w = 6;
        const size_t est_bytes = siglasso::multiply(beam_w * (m + 3), siglasso::multiply(n, l)) * sizeof(double);
        if (options.memory_limit && est_bytes > budget->available() / 4) return;
        auto root = std::make_shared<siglasso::Node>();
        std::vector<siglasso::NodePtr> beam{root};
        for (size_t lvl = 1; lvl < m; ++lvl) {
            const size_t fan = std::min<size_t>(d, lvl == 1 ? beam_w : 4);
            std::vector<std::pair<double, siglasso::NodePtr>> next_beam;
            next_beam.reserve(beam.size() * fan);
            for (const auto& parent : beam) {
                for (size_t rank = 0; rank < fan; ++rank) {
                    const size_t a = letter(rank);
                    if (!is_channel_pinned(a)) continue;
                    auto node = child(parent, a);
                    if (!exact_deg) score_col(node->values.data, lvl);
                    const double n2 = bound_dot(node->values.data, node->values.data, n);
                    next_beam.emplace_back(std::isfinite(n2) ? n2 : 0., std::move(node));
                }
            }
            if (next_beam.empty()) return;
            std::sort(next_beam.begin(), next_beam.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
            if (next_beam.size() > beam_w) next_beam.resize(beam_w);
            beam.clear();
            for (auto& [_, node] : next_beam) {
                compute_integrals_only(*node, false);
                beam.push_back(std::move(node));
            }
        }
        const size_t leaf_fan = std::min<size_t>(d, 16);
        for (const auto& parent : beam) {
            for (size_t rank = 0; rank < leaf_fan; ++rank) {
                const size_t a = letter(rank);
                if (!is_channel_pinned(a)) continue;
                contract_terminal(channel(a), parent->integrals.data, col.data);
                score_col(col.data, m);
            }
        }
    }
};

// Fit and prediction share the packed word representation and worker convention.
static siglasso::SearchOptions search_options(const SigLassoOptions* options, uint32_t feature_type,
        const uint64_t* letters, const uint64_t* offsets, uint64_t words, bool predict) {
    const bool exact_deg = !predict && (feature_type & 0x100u) != 0;
    feature_type &= ~0x100u;
    if (!options || !options->samples || !options->length || !options->dimension || !options->targets ||
        !options->degree || options->degree > 170 || feature_type == 1 ||
        (predict && feature_type != 0 && feature_type != 5))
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
    if (feature_type <= 5) {
        if (feature_type == 2 || feature_type == 4) result.order = SignatureOrder::lyndon;
        if (feature_type == 2 || feature_type == 3) result.terminal = TerminalBound::projected;
    } else {
        if (feature_type < 16 || (feature_type - 16) / 4 > static_cast<uint32_t>(SignatureOrder::adaptive) ||
            feature_type % 4 > static_cast<uint32_t>(TerminalBound::primitive))
            throw std::invalid_argument("Invalid signature search mode");
        result.order = static_cast<SignatureOrder>((feature_type - 16) / 4);
        result.terminal = static_cast<TerminalBound>(feature_type % 4);
    }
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

static std::vector<siglasso::Word> initial_words(const uint64_t* letters, const uint64_t* offsets,
        uint64_t words, SignatureOrder order) {
    std::vector<siglasso::Word> initial;
    initial.reserve(words);
    for (size_t j = 0; j < words; ++j) {
        auto& word = initial.emplace_back(letters + offsets[j], letters + offsets[j + 1]);
        if (order == SignatureOrder::suffix) std::reverse(word.begin(), word.end());
    }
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
    for (size_t t = 0; t < targets; ++t) {
        if (lbs[t] > best_lb) { best_lb = lbs[t]; batch_deg = lb_degs[t]; }
    }
    double scale = 1.;
    size_t scale_degree = 1;
    if (search.query_max_batch(null_res, per_target, batch_scales, batch_deg)) {
        double highest = 0.;
        for (size_t t = 0; t < targets; ++t) {
            if (batch_scales[t] > 0.) {
                scales[t] = batch_scales[t];
                if (batch_scales[t] > highest) highest = batch_scales[t];
            }
        }
        if (highest > 0.) {
            scale = highest;
            scale_degree = batch_deg;
            if (!per_target) std::fill(scales.begin(), scales.end(), scale);
        }
        return {scale, scale_degree};
    }
    if (!per_target) {
        double highest = 0.;
        double seed_max = 0.;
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
        if (highest > 0.) {
            scale = highest;
            std::fill(scales.begin(), scales.end(), scale);
        }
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
            if (top.score > highest) {
                highest = top.score;
                scale_degree = top.word.size();
            }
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
    std::vector<double> penalties(settings.targets);
    std::vector<double> scales(settings.targets, 1.);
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
                // Discard the unfinished fit. The preceding penalty's columns remain charged to the same budget.
                search.reset();
                backend.reset();
                settings.response_batch_size = (settings.response_batch_size + 1) / 2;
                settings.subtree_workers = (settings.subtree_workers + 1) / 2;
            }
        }
        // Leave room for the grid visitor's prediction when search workspace is using most of the budget.
        if (j + 1 == steps || (settings.memory_limit && budget->available() < budget->peak())) {
            search.reset();
            backend->release_fit_workspace();
        }
        if (siglasso::export_result(*backend, previous, allocate, context, visit, j, scale, scale_degree)) {
            search.reset();
            backend->release_fit_workspace();
            break;
        }
        if (!search) backend.reset();
    }
}

template<typename T>
void sig_working_set_(const T* path, const T* y, const double* alphas, const uint64_t* letters,
    const uint64_t* offsets, uint64_t words, uint32_t feature_type, const SigLassoOptions* options, SigLassoAllocator allocate, void* context) {
    if (!path || !y || !alphas || !allocate)
        throw std::invalid_argument("Missing working-set input or output allocator");
    const auto settings = search_options(options, feature_type, letters, offsets, words, false);
    if (!options->max_iter || !std::isfinite(options->tolerance) || options->tolerance <= 0 || options->loss > 3)
        throw std::invalid_argument("Invalid working-set size, loss or tolerance");
    for (size_t t = 0; t < options->targets; ++t)
        if (!std::isfinite(alphas[t]) || alphas[t] <= 0) throw std::invalid_argument("Expected a positive finite penalty");
    const auto initial = initial_words(letters, offsets, words, settings.order);
    fit_penalties(path, y, alphas, 1, 0, initial, settings, allocate, nullptr, context);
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
    const auto initial = initial_words(letters, offsets, words, settings.order);
    fit_penalties(path, y, grid, steps, relative, initial, settings, allocate, visit, context);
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
    // Map only the channels referenced by selected words into a compact increment buffer.
    std::vector<size_t> used_map(options->dimension, SIZE_MAX);
    size_t n_used = 0;
    for (size_t k = 0; k < offsets[words]; ++k) {
        const size_t a = letters[k];
        if (used_map[a] == SIZE_MAX) used_map[a] = n_used++;
    }
    const bool compact_channels = (options->degree > 1 && n_used < options->dimension);
    const size_t eff_stride = std::max<size_t>(1, siglasso::multiply(options->length, compact_channels ? n_used : size_t(options->dimension)));
    size_t tile = std::clamp<size_t>((2u << 20) / sizeof(double) / eff_stride, 1, 256);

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
            for (size_t t = 0; t < targets; ++t) {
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
                const size_t count = std::min(tile, n - start);
                run_tile(start, count, 1, budget);
            }
        });
        return;
    }
    for (size_t start = 0; start < n;) {
        const size_t count = std::min(tile, n - start);
        try {
            run_tile(start, count, settings.n_jobs, budget);
        } catch (const std::bad_alloc&) {
            if (!options->memory_limit || count == 1) throw;
            tile = (count + 1) / 2;
            continue;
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
