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
#include "lasso/cp_lasso_features.h"
#include "preparation/log_sig/lyndon_words.h"
#include "sig_lasso_math.h"
#include "common/cp_dispatch.h"
#include "common/multithreading.h"

namespace cpsig {
HWY_EXPORT(log_polynomial_);
HWY_EXPORT(log_child_integrals_);
HWY_EXPORT(log_terminal_products_);
HWY_EXPORT(log_terminal_values_);

void log_polynomial(const double* parent, const double* increments, double* out, double* values,
    uint64_t n, uint64_t l, uint64_t degree, uint64_t levels, uint64_t begin, uint64_t end) {
    HWY_DYNAMIC_DISPATCH(log_polynomial_)(parent, increments, out, values, n, l, degree, levels, begin, end);
}
void log_child_integrals(const double* parent, const double* dx, double* out, double* values, double* stats,
                         size_t n, size_t l, size_t degree, size_t begin, size_t end) {
    HWY_DYNAMIC_DISPATCH(log_child_integrals_)(parent, dx, out, values, stats, n, l, degree, begin, end);
}
void log_terminal_products(const double* integrals, const double* increments, const double* endpoints, const double* residual,
    double* out, uint64_t n, uint64_t l, uint64_t begin, uint64_t end) {
    HWY_DYNAMIC_DISPATCH(log_terminal_products_)(integrals, increments, endpoints, residual, out, n, l, begin, end);
}
void log_terminal_values(const double* products, const double* increments, double* out,
    uint64_t n, uint64_t l, uint64_t begin, uint64_t end) {
    HWY_DYNAMIC_DISPATCH(log_terminal_values_)(products, increments, out, n, l, begin, end);
}
}

namespace siglasso {
namespace {
struct State {
    Word word;
    Array polynomial, values, terminal_integrals, terminal_stats, variation_product;
    std::shared_ptr<void> metadata;
};
using StatePtr = std::shared_ptr<State>;

class LogSearch final : public FeatureSearch {
    Backend& b_;
    const size_t n_, l_, d_, m_;
    std::vector<double> caps_;
    StatePtr root_;
    std::vector<StatePtr> prediction_path_;
    std::shared_ptr<void> tables_metadata_;
    std::shared_ptr<float[]> log_channel_norms_;
    std::shared_ptr<void> log_norm_storage_;
    Array log_fourth_norms_;
    static constexpr size_t sample_groups = 8;
    Array channel_variations_, suffix_maxima_, suffix_factors_;
    size_t suffix_first_ = SIZE_MAX;
    bool suffix_exact_ = false;
    double residual_mass_ = 0.;
    double feature_cap_ = std::numeric_limits<double>::infinity();
    Array scaled_atom_;
    Array scratch_pair_products_, scratch_single_stats_, scratch_probe_vals_, scratch_sample_bounds_, scratch_pair_weights_, scratch_pair_scale_;
    bool zero_path_ = false;

    double padded(double value, double allowance) const {
        value *= 1 + allowance;
        return std::isfinite(value) ? value * (1 + 64 * std::numeric_limits<double>::epsilon()) + 1e-15 : std::numeric_limits<double>::infinity();
    }

    template<typename Function> void samples(Function action) {
        if (b_.options.n_jobs == 1 || n_ < 512) action(0, n_);
        else spawn_batch_threads(n_, b_.options.n_jobs, action);
    }

    StatePtr state(const Word& word, size_t count) {
        auto s = std::make_shared<State>(); s->word = word;
        s->metadata = b_.account(512 + word.size() * 32);
        s->polynomial = b_.alloc(multiply(multiply(count, l_), n_));
        s->values = b_.alloc(n_); b_.fill(s->values, 0);
        ++b_.stats.evaluated;
        return s;
    }

    StatePtr log_child(const StatePtr& parent, size_t letter, bool extendible = true) {
        Word w = parent->word; w.push_back(letter);
        ++b_.stats.cache_misses;
        const size_t h = w.size(), levels = extendible ? m_ - h : 0;
        auto out = state(w, levels * (h + 1));
        const auto steps = b_.channel(letter);
        samples([&](uint64_t begin, uint64_t end) {
            cpsig::log_polynomial(parent->polynomial.size ? parent->polynomial.data : nullptr, steps.values.data,
                out->polynomial.data, out->values.data, n_, l_, h, levels, begin, end);
        });
        if (is_lyndon(w)) ++b_.stats.constructed;
        return out;
    }

    void prepare_channel_variations() {
        const size_t count = multiply(d_, n_);
        channel_variations_ = b_.alloc(count);
        suffix_maxima_ = b_.alloc(count);
        suffix_factors_ = b_.alloc(multiply(m_ - 2, n_));
        b_.parallel_for(d_, [&](size_t low, size_t high) {
            for (size_t a = low; a < high; ++a) {
                double* tv = channel_variations_.data + a * n_;
                const auto steps = b_.channel(a);
                std::fill_n(tv, n_, 0.);
                for (size_t j = 0; j < l_; ++j) {
                    const double* dx = steps.values.data + j * n_;
                    for (size_t i = 0; i < n_; ++i) tv[i] += std::abs(dx[i]);
                }
            }
        });
        for (size_t a = d_; a-- > 0;) {
            const double* tv = channel_variations_.data + a * n_;
            double* maxima = suffix_maxima_.data + a * n_;
            for (size_t i = 0; i < n_; ++i)
                maxima[i] = a + 1 == d_ ? tv[i] : std::max(tv[i], maxima[n_ + i]);
        }
    }

    double variation_bound(const StatePtr& u, size_t letter, const Array& residual) {
        const size_t h = u->word.size() + 1, first = h == 1 ? letter : u->word.front();
        const double scale = b_.weights[m_ - 1];
        const bool exact_only = b_.highest_degree_only && b_.visit_column;
        if (suffix_first_ != first || suffix_exact_ != exact_only) {
            const double* maxima = suffix_maxima_.data + first * n_;
            for (size_t depth = m_ - 2; depth > 0; --depth) {
                double* factors = suffix_factors_.data + (depth - 1) * n_;
                for (size_t i = 0; i < n_; ++i)
                    factors[i] = depth == m_ - 2 ? maxima[i] * maxima[i] : maxima[i] * factors[n_ + i];
            }
            if (!exact_only) {
                for (size_t depth = 1; depth <= m_ - 2; ++depth) {
                    double* factors = suffix_factors_.data + (depth - 1) * n_;
                    const double lower = b_.weights[depth - 1] / scale;
                    for (size_t i = 0; i < n_; ++i) factors[i] = std::max(lower, factors[i]);
                }
            }
            suffix_first_ = first;
            suffix_exact_ = exact_only;
        }
        if (!u->variation_product.owner) {
            u->variation_product = b_.alloc(n_);
            b_.fill(u->variation_product, scale);
            for (auto a : u->word) {
                const double* tv = channel_variations_.data + a * n_;
                b_.mul_arrays(u->variation_product.data, tv, u->variation_product.data, n_);
            }
        }
        const double* factors = suffix_factors_.data + (h - 1) * n_;
        const double* next = channel_variations_.data + letter * n_;
        double sum = 0.;
        for (size_t i = 0; i < n_; ++i)
            sum += std::abs(residual.data[i]) * ((u->variation_product.data[i] * next[i]) * factors[i]);
        const double slack = terminal_roundoff(m_, n_, l_) * feature_cap_ * residual_mass_;
        return padded(sum / n_ + slack, 1e-11 * m_ * m_ * (l_ + n_ + 1));
    }

    StatePtr search_child(const StatePtr& parent, size_t letter) {
        const size_t h = parent->word.size() + 1;
        if (m_ - h != 2) return log_child(parent, letter);
        Word word = parent->word; word.push_back(letter);
        auto child = state(word, 0);
        child->terminal_integrals = b_.alloc(multiply(3 * l_, n_));
        child->terminal_stats = b_.alloc(3 * n_);
        const auto steps = b_.channel(letter);
        samples([&](size_t begin, size_t end) {
            cpsig::log_child_integrals(parent->polynomial.size ? parent->polynomial.data : nullptr, steps.values.data,
                child->terminal_integrals.data, child->values.data, child->terminal_stats.data, n_, l_, h, begin, end);
        });
        ++b_.stats.cache_misses; ++b_.stats.constructed;
        return child;
    }

    double offer(const Word& word, const double* raw_values, const Array& residual, double alpha, size_t capacity,
        const ActiveWords& active, SearchResult& result) {
        if ((b_.highest_degree_only && b_.visit_column && word.size() < m_) || (!active.empty() && active.count(word))) return 0.;
        const double factor = b_.weights[word.size()];
        if (b_.visit_column) {
            if (!scaled_atom_.owner) scaled_atom_ = b_.alloc(n_);
            for (size_t i = 0; i < n_; ++i) scaled_atom_.data[i] = factor * raw_values[i];
            return b_.visit_column(word, scaled_atom_.data)
                ? std::nextafter(alpha, std::numeric_limits<double>::infinity()) : 0.;
        }
        const double score = finite(std::abs(b_.dot(raw_values, residual.data, n_)) * (factor / n_));
        result.omitted = std::max(result.omitted, guard(score));
        if (!capacity || score <= alpha) return score;
        if (shortlist(result.candidates, capacity, word, score, [&] {
            auto copy = b_.alloc(n_);
            for (size_t i = 0; i < n_; ++i) copy.data[i] = factor * raw_values[i];
            return copy;
        }) && b_.shared_cutoff && result.candidates.size() == capacity) {
            const double fl = result.candidates.front().score;
            double cur = b_.shared_cutoff->load(std::memory_order_relaxed);
            while (fl > cur && !b_.shared_cutoff->compare_exchange_weak(cur, fl, std::memory_order_relaxed)) {}
        }
        return score;
    }

    struct TerminalWorker {
        std::unique_ptr<Backend> backend;
        std::unique_ptr<LogSearch> search;
    };
    std::vector<TerminalWorker> terminal_workers_;

    LogSearch(Backend& b, const LogSearch& other)
        : b_(b), n_(other.n_), l_(other.l_), d_(other.d_), m_(other.m_),
          caps_(other.caps_), log_channel_norms_(other.log_channel_norms_), log_norm_storage_(other.log_norm_storage_),
          log_fourth_norms_(other.log_fourth_norms_), feature_cap_(other.feature_cap_) {}

    void terminal_geometry(double underflow) {
        if (!log_channel_norms_) {
            const size_t count = multiply(n_, d_);
            log_norm_storage_ = b_.account(multiply(count, sizeof(float)));
            log_channel_norms_.reset(new float[count]);
            const double inflate = 1 + terminal_roundoff(0, multiply(n_, l_), l_);
            b_.parallel_for(d_, [&](size_t low, size_t high) {
                std::vector<double> norms(n_);
                for (size_t a = low; a < high; ++a) {
                    const auto steps = b_.channel(a);
                    std::fill_n(norms.data(), n_, 0.);
                    for (size_t j = 0; j < l_; ++j) {
                        const double* dx = steps.values.data + j * n_;
                        for (size_t i = 0; i < n_; ++i) norms[i] += dx[i] * dx[i];
                    }
                    float* dst = log_channel_norms_.get() + a * n_;
                    for (size_t i = 0; i < n_; ++i) {
                        const double upper = std::sqrt(norms[i] + underflow) * inflate;
                        const float value = static_cast<float>(upper);
                        dst[i] = value < upper ? std::nextafter(value, std::numeric_limits<float>::infinity()) : value;
                    }
                }
            });
        }
        if (!log_fourth_norms_.owner) {
            log_fourth_norms_ = b_.alloc(multiply(2 * d_, sample_groups));
            for (size_t a = d_; a-- > 0;) for (size_t g = 0; g < sample_groups; ++g) {
                double fourth = 0.;
                for (size_t i = n_ * g / sample_groups; i < n_ * (g + 1) / sample_groups; ++i) {
                    const double sq = double(log_channel_norms_[a * n_ + i]) * double(log_channel_norms_[a * n_ + i]);
                    fourth += sq * sq;
                }
                const double norm = std::sqrt(std::sqrt(fourth + underflow));
                log_fourth_norms_.data[a * sample_groups + g] = norm;
                log_fourth_norms_.data[(d_ + a) * sample_groups + g] = a + 1 == d_ ? norm
                    : std::max(norm, log_fourth_norms_.data[(d_ + a + 1) * sample_groups + g]);
            }
        }
    }

    void visit_terminal_children(const StatePtr& u, size_t period, const std::vector<size_t>& letters,
                                 const Array& residual, double alpha, size_t capacity, const ActiveWords& active, SearchResult& result) {
        const size_t limit = d_ >= 64 ? 8 : (d_ >= 24 ? 6 : 4);
        const size_t workers = std::min({limit, b_.options.subtree_workers, letters.size()});
        terminal_geometry(32. * (n_ + 1) * (l_ + 1) * std::numeric_limits<double>::min());
        while (terminal_workers_.size() < workers) {
            auto backend = b_.terminal_worker();
            auto search = std::unique_ptr<LogSearch>(new LogSearch(*backend, *this));
            terminal_workers_.push_back({std::move(backend), std::move(search)});
        }
        const size_t h = u->word.size();
        std::atomic<size_t> next{0};
        std::atomic<double> local_cut{capacity && result.candidates.size() == capacity
            ? std::max(alpha, result.candidates.front().score) : alpha};
        std::atomic<double>* cut_ptr = b_.shared_cutoff ? b_.shared_cutoff : (capacity ? &local_cut : nullptr);
        std::vector<SearchResult> local(workers);
        spawn_batch_threads(workers, static_cast<int>(workers), [&](size_t begin, size_t end) {
            for (size_t t = begin; t < end; ++t) {
                auto& search = *terminal_workers_[t].search;
                auto& host = *terminal_workers_[t].backend;
                host.stats = {};
                host.highest_degree_only = b_.highest_degree_only;
                host.shared_cutoff = cut_ptr;
                host.visit_column = b_.visit_column;
                host.batch_ratios = b_.batch_ratios;
                host.batch_signed = b_.batch_signed;
                search.residual_mass_ = residual_mass_;
                for (size_t slot = next.fetch_add(1); slot < letters.size(); slot = next.fetch_add(1)) {
                    const size_t a = letters[slot];
                    auto child = search.search_child(u, a);
                    const size_t child_period = h && a == u->word[h - period] ? period : h + 1;
                    if (child_period == h + 1) search.offer(child->word, child->values.data, residual, alpha, capacity, active, local[t]);
                    search.log_terminal_search(child, child_period, residual, alpha, capacity, active, local[t]);
                }
                host.shared_cutoff = nullptr;
                host.visit_column = {};
                host.batch_ratios.clear();
                host.batch_signed.clear();
            }
        });
        for (size_t t = 0; t < workers; ++t) {
            const auto& stats = terminal_workers_[t].backend->stats;
            result.omitted = std::max(result.omitted, local[t].omitted);
            for (auto& c : local[t].candidates)
                shortlist(result.candidates, capacity, c.word, c.score, [&] { return std::move(c.values); });
            b_.stats.evaluated += stats.evaluated;
            b_.stats.constructed += stats.constructed;
            b_.stats.cache_misses += stats.cache_misses;
            b_.stats.block_queries += stats.block_queries;
            b_.stats.terminal_queries += stats.terminal_queries;
            b_.stats.pruned += stats.pruned;
            b_.stats.terminal_pruned += stats.terminal_pruned;
            b_.stats.terminal_correlations += stats.terminal_correlations;
            b_.stats.numerical_failures += stats.numerical_failures;
        }
    }

    void log_terminal_search(const StatePtr& u, size_t period, const Array& residual, double alpha, size_t capacity,
        const ActiveWords& active, SearchResult& result) {
        ++b_.stats.terminal_queries;
        const size_t h = u->word.size(), levels = m_ - h;
        const double rounding = terminal_roundoff(h, multiply(n_, l_), l_);
        const double underflow = 32. * (n_ + 1) * (l_ + 1) * std::numeric_limits<double>::min();
        const double mass = residual_mass_;
        terminal_geometry(underflow);
        const bool root_constants = h == 0;
        const bool reuse_scratch = !b_.options.memory_limit;
        auto get_scratch = [&](Array& slot, size_t sz) -> Array {
            if (!reuse_scratch) return b_.alloc(sz);
            if (slot.size < sz || slot.owner.use_count() != 1) slot = b_.alloc(sz);
            return slot;
        };
        const auto& integrals = u->terminal_integrals;
        Array pair_products;
        auto single_stats = get_scratch(scratch_single_stats_, 2 * n_);
        auto probe_vals = get_scratch(scratch_probe_vals_, n_);
        const size_t count = b_.batch_ratios.size();
        auto sample_bounds = count ? get_scratch(scratch_sample_bounds_, n_) : Array{};
        const double* ratio_ptrs[max_response_batch];
        for (size_t t = 0; t < count; ++t) ratio_ptrs[t] = b_.batch_ratios[t].data;
        const bool screen_pairs = levels == 2;
        auto pair_weights = screen_pairs ? get_scratch(scratch_pair_weights_, n_) : Array{};
        if (screen_pairs) {
            if (root_constants) {
                const double c = std::sqrt(.25 * l_ * (l_ - 1.) + underflow);
                for (size_t i = 0; i < n_; ++i) pair_weights.data[i] = std::abs(residual.data[i]) * c;
            } else {
                const double* pw_sq = u->terminal_stats.data;
                for (size_t i = 0; i < n_; ++i)
                    pair_weights.data[i] = std::abs(residual.data[i]) * std::sqrt(pw_sq[i] + underflow);
            }
        }
        const auto pair_scale = screen_pairs ? get_scratch(scratch_pair_scale_, n_) : Array{};
        std::array<double, sample_groups> operator_norms{};
        if (screen_pairs) for (size_t g = 0; g < sample_groups; ++g) {
            const size_t first = n_ * g / sample_groups, end = n_ * (g + 1) / sample_groups;
            operator_norms[g] = std::sqrt(b_.bound_dot(pair_weights.data + first, pair_weights.data + first, end - first) + underflow);
        }
        std::array<std::array<double, sample_groups>, max_response_batch> group_bounds{};
        if (screen_pairs && count > 1) for (size_t t = 0; t < count; ++t) {
            for (size_t g = 0; g < sample_groups; ++g) {
                const size_t first = n_ * g / sample_groups, end = n_ * (g + 1) / sample_groups;
                group_bounds[t][g] = std::sqrt(b_.weighted_square(pair_weights.data + first, ratio_ptrs[t] + first, end - first) + underflow);
            }
        }
        const auto cutoff_now = [&] {
            double c = capacity && result.candidates.size() == capacity ? std::max(alpha, result.candidates.front().score) : alpha;
            if (b_.shared_cutoff) {
                const double s = b_.shared_cutoff->load(std::memory_order_relaxed);
                if (s > c) c = s;
            }
            return c;
        };
        const auto pair_bound = [&](size_t a, size_t c) {
            const double* left = log_fourth_norms_.data + a * sample_groups;
            const double* right = log_fourth_norms_.data + c * sample_groups;
            double total = 0;
            for (size_t g = 0; g < sample_groups; ++g) total += operator_norms[g] * left[g] * right[g];
            const double factor = b_.weights[h + 2] / n_, slack = rounding * caps_[h + 2] * mass + underflow * factor;
            if (count > 1 && (total * factor + slack) * (1 + rounding) + 1e-15 >= cutoff_now()) {
                total = 0.;
                for (size_t t = 0; t < count; ++t) {
                    double sum = 0.;
                    for (size_t g = 0; g < sample_groups; ++g) sum += group_bounds[t][g] * left[g] * right[g];
                    total = std::max(total, sum);
                }
            }
            return padded(total * factor + slack, rounding);
        };
        const size_t first = h ? u->word[h % period] : 0;
        bool omit_pairs = false;
        if (screen_pairs) {
            const size_t second = h ? u->word.front() + 1 : 0;
            if (second == d_) omit_pairs = true;
            else {
                const double bound = pair_bound(d_ + first, d_ + second);
                omit_pairs = bound < cutoff_now();
                if (omit_pairs) result.omitted = std::max(result.omitted, bound);
            }
        }
        double maximum = 0;
        for (size_t q = b_.highest_degree_only && b_.visit_column ? levels : 1; q <= (omit_pairs ? 1 : levels); ++q)
            for (size_t c = 0; c < (q == 2 ? d_ : 1); ++c) {
            size_t low = first, high = d_;
            if (q == 1) low += (h != 0);
            else if (!h) high = c;
            else {
                if (c <= u->word.front()) continue;
                low += c <= u->word[(h + 1) % period];
            }
            if (low >= high) continue;
            if (q == 2 && screen_pairs) {
                const double bound = pair_bound(d_ + low, c);
                if (bound < cutoff_now()) { result.omitted = std::max(result.omitted, bound); continue; }
            }
            bool prepared = false, scaled = false;
            double magnitude = 0.;
            const double* factors = integrals.data;
            double* weighted_norm = single_stats.data;
            Word word = u->word; word.push_back(low); if (q == 2) word.push_back(c);
            for (size_t a = low; a < high; ++a) {
                word[h] = a;
                if (!active.empty() && active.count(word)) continue;
                const double cutoff = cutoff_now();
                if (q == 2 && screen_pairs) {
                    const double coarse = pair_bound(a, c);
                    if (coarse < cutoff) { result.omitted = std::max(result.omitted, coarse); continue; }
                    if (!scaled) {
                        b_.mul_float_array(log_channel_norms_.get() + c * n_, pair_weights.data, pair_scale.data, n_);
                        scaled = true;
                    }
                    const double sum = b_.bound_dot(log_channel_norms_.get() + a * n_, pair_scale.data, n_);
                    const double upper = padded((sum + underflow) * b_.weights[h + q] / n_ + rounding * caps_[h + q] * mass, rounding);
                    if (upper < cutoff) {
                        result.omitted = std::max(result.omitted, upper); maximum = std::max(maximum, upper);
                        continue;
                    }
                }
                if (!prepared) {
                    if (q == 1) {
                        if (root_constants) {
                            const double rt_l = std::sqrt(double(l_) + underflow);
                            for (size_t i = 0; i < n_; ++i) {
                                const double weight = std::abs(residual.data[i]);
                                weighted_norm[i] = weight * rt_l;
                                magnitude += weight * double(l_);
                            }
                        } else {
                            const double* s_i2 = u->terminal_stats.data + n_, *s_abs = u->terminal_stats.data + 2 * n_;
                            for (size_t i = 0; i < n_; ++i) {
                                const double weight = std::abs(residual.data[i]);
                                weighted_norm[i] = weight * std::sqrt(s_i2[i] + underflow);
                                magnitude += weight * s_abs[i];
                            }
                        }
                    } else {
                        if (!pair_products.owner) pair_products = get_scratch(scratch_pair_products_, multiply(l_ + 2, n_));
                        const auto other = b_.channel(c);
                        samples([&](uint64_t begin, uint64_t end) {
                            cpsig::log_terminal_products(integrals.data, other.values.data, b_.channel_endpoints(c),
                                residual.data, pair_products.data, n_, l_, begin, end);
                        });
                        factors = pair_products.data;
                        weighted_norm = pair_products.data + l_ * n_;
                        magnitude = std::accumulate(weighted_norm + n_, weighted_norm + 2 * n_, 0.);
                    }
                    prepared = true;
                }
                double norm = std::numeric_limits<double>::infinity();
                try { norm = b_.bound_dot(log_channel_norms_.get() + a * n_, weighted_norm, n_); }
                catch (const NonfiniteError&) {}
                const double factor = b_.weights[h + q] / n_;
                const auto bounded = [&](double sum) {
                    return padded((sum + rounding * (magnitude + 4 * norm) + underflow) * factor + rounding * caps_[h + q] * mass, rounding);
                };
                const double bound = padded((norm + rounding * magnitude + underflow) * factor + rounding * caps_[h + q] * mass, rounding);
                if (std::isfinite(bound) && bound < cutoff) {
                    result.omitted = std::max(result.omitted, bound); maximum = std::max(maximum, bound);
                    continue;
                }
                std::array<double, max_response_batch> remaining{}, partial{};
                if (count && std::isfinite(norm)) {
                    b_.mul_float_array(log_channel_norms_.get() + a * n_, weighted_norm, sample_bounds.data, n_);
                    b_.bound_dots_multi(sample_bounds.data, ratio_ptrs, count, n_, remaining.data());
                    const double upper = bounded(*std::max_element(remaining.begin(), remaining.begin() + count));
                    if (upper < cutoff) { result.omitted = std::max(result.omitted, upper); continue; }
                }
                const auto steps = b_.channel(a);
                bool pruned = false;
                if ((count || !b_.visit_column) && std::isfinite(norm)) {
                    double part = 0., used = 0.;
                    for (size_t i0 = 0; i0 < n_; i0 += 64) {
                        const size_t i1 = std::min(n_, i0 + 64), len = i1 - i0;
                        cpsig::log_terminal_values(factors, steps.values.data, probe_vals.data, n_, l_, i0, i1);
                        double top = 0.;
                        if (count) {
                            for (size_t t = 0; t < count; ++t) {
                                partial[t] += b_.bound_dot(probe_vals.data + i0, b_.batch_signed[t].data + i0, len);
                                remaining[t] -= b_.bound_dot(sample_bounds.data + i0, ratio_ptrs[t] + i0, len);
                                top = std::max(top, std::abs(partial[t]) + std::max(0., remaining[t]));
                            }
                        } else {
                            part += b_.bound_dot(probe_vals.data + i0, residual.data + i0, len);
                            used += b_.bound_dot(log_channel_norms_.get() + a * n_ + i0, weighted_norm + i0, len);
                            top = std::abs(part) + std::max(0., norm - used) + rounding * (std::abs(norm) + std::abs(used));
                        }
                        const double upper = bounded(top);
                        if (std::isfinite(upper) && upper < cutoff) {
                            result.omitted = std::max(result.omitted, upper); maximum = std::max(maximum, upper);
                            pruned = true; break;
                        }
                    }
                } else samples([&](uint64_t i0, uint64_t i1) {
                    cpsig::log_terminal_values(factors, steps.values.data, probe_vals.data, n_, l_, i0, i1);
                });
                if (pruned) continue;
                ++b_.stats.terminal_correlations;
                const size_t previous = result.candidates.size();
                maximum = std::max(maximum, offer(word, probe_vals.data, residual, alpha, capacity, active, result));
                if (result.candidates.size() > previous) ++b_.stats.constructed;
            }
        }
        if (maximum <= alpha) ++b_.stats.terminal_pruned;
    }

public:
    LogSearch(Backend& b, size_t degree)
        : b_(b), n_(b.options.samples), l_(b.options.length - 1), d_(b.options.dimension),
          m_(b.options.dimension == 1 ? 1 : degree) {
        root_ = state({}, 0);
        if (b.options.selected_only) return;
        tables_metadata_ = b_.account(multiply(m_ + 1, 3 * sizeof(double)));
        caps_.assign(m_ + 1, 1.);
        std::vector<double> euler(m_, 0.), binomial(m_, 1.);
        euler[0] = 1.;
        for (size_t h = 1; h <= m_; ++h) {
            for (size_t k = h - 1; k > 0; --k) {
                euler[k] = (k + 1) * euler[k] + (h - k) * euler[k - 1];
                if (k < h - 1) binomial[k] += binomial[k - 1];
            }
            caps_[h] = 0.;
            for (size_t k = 0; k < h; ++k) caps_[h] += euler[k] / binomial[k] / h;
        }
        zero_path_ = !l_ || b_.absolute_sum(b_.total_variation) == 0;
        if (!zero_path_ && m_ > 2) prepare_channel_variations();
        double variation = 1.;
        if (l_) for (size_t i = 0; i < n_; ++i)
            variation = std::max(variation, b_.total_variation.data[i]);
        feature_cap_ = 1.;
        for (size_t h = 1; h <= m_; ++h)
            feature_cap_ = std::max(feature_cap_, padded(caps_[h] * std::pow(variation, int(h)), 1e-11 * (h + 1) * (l_ + 1)));
    }

    double feature_cap() const override { return feature_cap_; }

    NodePtr selected(const Word& word, bool extendible = true) override {
        if (word.empty() || word.size() > m_ || std::any_of(word.begin(), word.end(), [&](uint64_t a) { return a >= d_; }))
            throw std::invalid_argument("Invalid feature word");
        if (!is_lyndon(word)) throw std::invalid_argument("Log feature words must be Lyndon words");
        StatePtr s;
        if (b_.options.selected_only || !extendible) {
            s = selected_prefix(prediction_path_, root_, word, extendible,
                [&](const StatePtr& parent, size_t a, bool keep) { return log_child(parent, a, keep); });
        } else {
            s = root_; for (auto a : word) s = log_child(s, a);
        }
        auto node = std::make_shared<Node>(); node->word = word; node->values = s->values; return node;
    }

    SearchResult query(const Array& residual, double alpha, const ActiveWords& active, size_t capacity) override {
        SearchResult result;
        prediction_path_.clear();
        if (zero_path_ || !l_) return result;
        residual_mass_ = b_.absolute_sum(residual) / n_;
        const auto cur_cutoff = [&] {
            double c = capacity && result.candidates.size() == capacity ? std::max(alpha, result.candidates.front().score) : alpha;
            if (b_.shared_cutoff) {
                const double s = b_.shared_cutoff->load(std::memory_order_relaxed);
                if (s > c) c = s;
            }
            return c;
        };
        std::function<void(const StatePtr&)> visit_log;
        visit_log = [&](const StatePtr& u) {
            const size_t h = u->word.size();
            if (h) offer(u->word, u->values.data, residual, alpha, capacity, active, result);
            if (h == m_ || (h && u->word.front() == d_ - 1)) return;
            if (m_ - h <= 2) {
                log_terminal_search(u, h, residual, alpha, capacity, active, result); return;
            }
            StatePtr stem = u;
            const size_t last = h ? m_ - h - 3 : 0;
            for (size_t q = 0; q <= last; ++q) {
                const size_t next = h ? u->word[q % h] : 0;
                const bool terminal = m_ - h - q == 3;
                const bool parallel = terminal && b_.options.subtree_workers > 1 && d_ >= 12;
                std::vector<size_t> letters;
                const auto descend = [&](size_t a) {
                    auto child = search_child(stem, a);
                    if (h && a == next) log_terminal_search(child, h, residual, alpha, capacity, active, result);
                    else visit_log(child);
                };
                for (size_t a = h && !terminal ? next + 1 : next; a < d_; ++a) {
                    if (!h || a > next) {
                        const double cutoff = cur_cutoff();
                        ++b_.stats.block_queries;
                        const double bound = variation_bound(stem, a, residual);
                        if (bound < cutoff) { result.omitted = std::max(result.omitted, bound); ++b_.stats.pruned; continue; }
                    }
                    if (parallel) letters.push_back(a);
                    else descend(a);
                }
                if (letters.size() >= 4) visit_terminal_children(stem, h, letters, residual, alpha, capacity, active, result);
                else for (const size_t a : letters) descend(a);
                if (q < last) {
                    const double cutoff = cur_cutoff();
                    ++b_.stats.block_queries;
                    const double bound = variation_bound(stem, next, residual);
                    if (bound < cutoff) { result.omitted = std::max(result.omitted, bound); ++b_.stats.pruned; break; }
                    stem = log_child(stem, next);
                }
            }
        };
        visit_log(root_);
        std::sort(result.candidates.begin(), result.candidates.end(), better); ++b_.stats.search_passes; return result;
    }
};
}
std::unique_ptr<FeatureSearch> make_lyndon_atom_search(Backend& b, size_t degree) {
    return std::make_unique<LogSearch>(b, degree);
}
}
