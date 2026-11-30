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

#include "cppch.h"
#include "cp_lasso_features.h"
#include "sig_lasso_math.h"
#include "multithreading.h"
#include <bit>

namespace siglasso {
namespace {

// Duval factorisation of the external flat word. The search can visit the
// factors in degree order even though labels use decreasing lexical order.
std::vector<Word> factors_of(const Word& word) {
    std::vector<Word> result;
    for (size_t i = 0; i < word.size();) {
        size_t j = i + 1, k = i;
        while (j < word.size() && word[k] <= word[j]) {
            k = word[k] == word[j] ? k + 1 : i;
            ++j;
        }
        const size_t period = j - k;
        do {
            result.emplace_back(word.begin() + i, word.begin() + i + period);
            i += period;
        } while (i <= k);
    }
    return result;
}

class ProductSearch final : public FeatureSearch {
    Backend& b_;
    const size_t n_, d_, m_, l_;
    std::function<NodePtr(const Word&)> short_factor_;
    std::unique_ptr<FeatureSearch> primitive_;
    size_t leaves_ = 1, cache_left_;
    struct Cached { Array values; std::shared_ptr<void> metadata; };
    std::unordered_map<Word, Cached, WordHash> cache_;
    std::mutex cache_mutex_, long_factor_mutex_;
    Array endpoints_, max_variation_, continuation_;
    std::unique_ptr<float[]> endpoint_max_, variation_ratio_;
    std::shared_ptr<void> group_bytes_;
    static constexpr size_t panels = 8;
    using Norms = std::array<std::array<double, panels>, max_response_batch>;
    struct Workspace {
        Array products, partial;
        std::vector<Norms> factor_weights;
        std::shared_ptr<void> metadata;
    };
    std::vector<Workspace> work_;
    Array endpoint_norms_, variation_norms_;
    struct Summary { uint64_t key = 0; std::array<double, panels> norms{}; };
    std::vector<Summary> summaries_;
    std::shared_ptr<void> summary_bytes_;
    std::array<std::mutex, 32> summary_mutex_;

    uint64_t summary_key(const Word& word) const {
        uint64_t key = 0;
        for (auto a : word) {
            if (key > (UINT64_MAX - a - 1) / d_) return 0;
            key = key * d_ + a + 1;
        }
        return key;
    }

    Array atom(const Word& word) {
        if (word.size() == 1 && endpoints_.owner)
            return {endpoints_.data + word.front() * n_, n_, endpoints_.owner};
        {
            std::lock_guard lock(cache_mutex_);
            auto it = cache_.find(word);
            if (it != cache_.end()) { ++b_.stats.cache_hits; return it->second.values; }
        }
        Array values;
        if (word.size() <= 4) values = short_factor_(word)->values;
        else {
            std::lock_guard lock(long_factor_mutex_);
            values = b_.clone(primitive_->selected(word, false)->values);
        }
        b_.scale(b_.weights[word.size()], values.data, n_);
        const size_t overhead = 192 + word.size() * sizeof(uint64_t);
        const size_t bytes = overhead + n_ * sizeof(double);
        {
            std::lock_guard lock(cache_mutex_);
            if (bytes <= cache_left_ && bytes <= b_.budget->available() / 8 &&
                cache_.emplace(word, Cached{values, b_.account(overhead)}).second) cache_left_ -= bytes;
        }
        return values;
    }

    void prepare_groups() {
        if (endpoint_max_) return;
        while (leaves_ < d_) leaves_ = multiply(2, leaves_);
        const size_t count = multiply(multiply(2, leaves_), n_);
        const bool longer = m_ > 2 && d_ > 1;
        endpoints_ = b_.alloc(multiply(d_, n_));
        group_bytes_ = b_.account(multiply(count, (longer ? 2 : 1) * sizeof(float)));
        endpoint_max_ = std::make_unique<float[]>(count);
        if (longer) variation_ratio_ = std::make_unique<float[]>(count);
        auto tv = longer ? b_.alloc(n_) : Array{};
        const auto upper_float = [](double x) {
            const float f = static_cast<float>(x);
            return f < x ? std::nextafter(f, std::numeric_limits<float>::infinity()) : f;
        };
        for (size_t a = 0; a < d_; ++a) {
            const auto dx = b_.channel(a);
            double* value = endpoints_.at(a * n_);
            if (longer) b_.fill(tv, 0.);
            std::fill_n(value, n_, 0.);
            for (size_t j = 0; j < l_; ++j) {
                const double* row = dx.values.data + j * dx.dimension * n_;
                for (size_t i = 0; i < n_; ++i) value[i] += row[i];
                if (longer) for (size_t i = 0; i < n_; ++i) tv.data[i] += std::abs(row[i]);
            }
            for (size_t i = 0; i < n_; ++i) {
                endpoint_max_[(leaves_ + a) * n_ + i] = upper_float(std::abs(value[i]));
                if (longer) variation_ratio_[(leaves_ + a) * n_ + i] = upper_float(tv.data[i]);
            }
        }
        for (size_t g = leaves_; --g;) {
            for (auto* table : {endpoint_max_.get(), variation_ratio_.get()}) if (table)
                for (size_t i = 0; i < n_; ++i)
                    table[g * n_ + i] = std::max(table[(2 * g) * n_ + i], table[(2 * g + 1) * n_ + i]);
        }
        if (longer) {
            max_variation_ = std::move(tv);
            std::copy_n(variation_ratio_.get() + n_, n_, max_variation_.data);
            for (size_t g = 1; g < 2 * leaves_; ++g) for (size_t i = 0; i < n_; ++i) {
                const double v = max_variation_.data[i];
                variation_ratio_[g * n_ + i] = v ? upper_float(variation_ratio_[g * n_ + i] / v) : 0.f;
            }
        }
        if (d_ >= 16 && n_ >= panels) {
            const size_t entries = multiply(2 * leaves_, panels);
            endpoint_norms_ = b_.alloc(entries);
            if (longer) variation_norms_ = b_.alloc(entries);
            for (auto [rows, norms] : {std::pair{endpoint_max_.get(), endpoint_norms_.data},
                                       std::pair{variation_ratio_.get(), variation_norms_.data}}) if (rows) {
                for (size_t g = leaves_; g < 2 * leaves_; ++g) for (size_t j = 0; j < panels; ++j) {
                    const size_t first = j * n_ / panels, count = (j + 1) * n_ / panels - first;
                    const float* row = rows + g * n_ + first;
                    double sum = 0.;
                    for (size_t i = 0; i < count; ++i) sum += double(row[i]) * row[i];
                    norms[g * panels + j] = std::sqrt(sum + std::numeric_limits<double>::min());
                }
                for (size_t g = leaves_; --g;) for (size_t j = 0; j < panels; ++j)
                    norms[g * panels + j] = std::max(norms[2 * g * panels + j], norms[(2 * g + 1) * panels + j]);
            }
        }
        if (d_ >= 2 && m_ >= 3 && n_ >= 32) {
            const size_t limit = std::min<size_t>(2u << 20, b_.budget->available() / 32) / sizeof(Summary);
            size_t count = 1;
            for (size_t j = 1; j < m_ && count < limit; ++j)
                count = count > limit / d_ ? limit : count * d_;
            count = std::bit_floor(std::min(count, limit));
            if (count) {
                summary_bytes_ = b_.account(count * sizeof(Summary));
                summaries_.resize(count);
            }
        }
        const size_t workspace = multiply(m_ + 1, n_);
        if (longer) continuation_ = b_.alloc(workspace);
        const size_t workers = b_.options.memory_limit || n_ < 32 ? 1 :
            std::min({size_t(b_.options.n_jobs), d_, std::max<size_t>(1, d_ / 4)});
        for (size_t t = 0; t < workers; ++t) {
            auto& w = work_.emplace_back(Workspace{b_.alloc(workspace), b_.alloc(workspace)});
            w.metadata = b_.account(512 + m_ * (96 + (summaries_.empty() ? 0 : sizeof(Norms))));
            if (!summaries_.empty()) w.factor_weights.resize(m_);
            std::fill_n(w.products.data, n_, 1.);
        }
        // A nonempty suffix of weight k is bounded by (k-1)! times v^k.
        if (longer) for (size_t i = 0; i < n_; ++i) {
            double e = 0., cap = 1.;
            continuation_.data[i] = 0.;
            for (size_t k = 1; k <= m_; ++k) {
                cap *= max_variation_.data[i] * double(std::max<size_t>(1, k - 1));
                e = std::max(e, k == 1 ? endpoint_max_[n_ + i] : cap);
                continuation_.data[k * n_ + i] = e;
            }
        }
    }

    struct Traversal {
        ProductSearch& s;
        Workspace& work;
        const Array& residual;
        double alpha, rounding, slack;
        const ActiveWords& active;
        size_t capacity;
        SearchResult& result;
        std::vector<const Word*> factors, sorted;
        Word key;
        size_t root_h = 0, root_group = 1, root_first = 0, root_end = 0;
        size_t blocks = 0, pruned = 0, evaluated = 0;

        double cutoff() const {
            return capacity && result.candidates.size() == capacity
                ? std::max(alpha, result.candidates.front().score) : alpha;
        }

        void offer(const double* values, size_t degree) {
            if (s.b_.highest_degree_only && s.b_.visit_column && degree < s.b_.options.degree) return;
            double score = 0.;
            if (!s.b_.visit_column) {
                score = finite(std::abs(s.b_.dot(values, residual.data, s.n_)) / s.n_);
                if (score <= alpha && guard(score) <= result.omitted) return;
            }
            sorted = factors;
            std::sort(sorted.begin(), sorted.end(), [](const Word* a, const Word* b) { return *a > *b; });
            key.clear();
            for (const auto* f : sorted) key.insert(key.end(), f->begin(), f->end());
            if (active.count(key)) return;
            if (!s.b_.visit_column) {
                result.omitted = std::max(result.omitted, guard(score));
                if (!capacity || score <= alpha || score < cutoff()) return;
            }
            if (s.b_.visit_column) s.b_.visit_column(key, values);
            else shortlist(result.candidates, capacity, key, score, [&] {
                auto copy = s.b_.alloc(s.n_); s.b_.copy(values, copy.data, s.n_); return copy;
            });
        }

        // Complete factors in decreasing degree, then increasing lexical order.
        // The period rule generates exactly the Lyndon words of the given length.
        void weight_norms(const double* weight, Norms& norms) const {
            const size_t count = std::max<size_t>(1, s.b_.batch_ratios.size());
            for (size_t t = 0; t < count; ++t) for (size_t j = 0; j < panels; ++j) {
                const size_t begin = j * s.n_ / panels, size = (j + 1) * s.n_ / panels - begin;
                const double sum = s.b_.batch_ratios.empty()
                    ? s.b_.bound_dot(weight + begin, weight + begin, size)
                    : s.b_.weighted_square(weight + begin, s.b_.batch_ratios[t].data + begin, size);
                norms[t][j] = std::sqrt(sum + std::numeric_limits<double>::min());
            }
        }
        bool below_norm_bound(const Norms& norms, const double* columns) {
            double largest = 0.;
            const size_t count = std::max<size_t>(1, s.b_.batch_ratios.size());
            for (size_t t = 0; t < count; ++t) {
                double sum = 0.;
                for (size_t j = 0; j < panels; ++j) sum += norms[t][j] * columns[j];
                largest = std::max(largest, sum);
                if (!std::isfinite(sum) || largest >= cutoff() * s.n_) return false;
            }
            const double upper = largest / s.n_ * (1. + rounding) + slack;
            if (!std::isfinite(upper) || upper >= cutoff()) return false;
            result.omitted = std::max(result.omitted, upper);
            ++pruned;
            return true;
        }
        void next_letter(Word& word, size_t total, size_t h, size_t pos, size_t period, bool tied) {
            Norms norms;
            if (s.endpoint_norms_.owner) weight_norms(work.partial.at((total + pos) * s.n_), norms);
            if (!pos && !total && root_h)
                letters(word, total, h, pos, period, tied, norms, root_group, root_first, root_end);
            else letters(word, total, h, pos, period, tied, norms, 1, 0, s.leaves_);
        }

        void letters(Word& word, size_t total, size_t h, size_t pos, size_t period, bool tied,
                     const Norms& norms, size_t g, size_t first, size_t end) {
            const Word* previous = factors.empty() ? nullptr : factors.back();
            const size_t periodic = pos ? word[pos - period] : 0;
            size_t low = periodic + size_t(pos && pos + 1 == h);
            if (tied) low = std::max<size_t>(low, (*previous)[pos]);
            if (end <= low || first >= s.d_) return;
            const float* group = (h == 1 ? s.endpoint_max_ : s.variation_ratio_).get() + g * s.n_;
            const double* weight = work.partial.at((total + pos) * s.n_);
            ++blocks;
            if (s.endpoint_norms_.owner) {
                const double* group_norm = (h == 1 ? s.endpoint_norms_ : s.variation_norms_).at(g * panels);
                if (below_norm_bound(norms, group_norm)) return;
            }
            const double bound = s.b_.bound_dot(group, weight, s.n_) / s.n_ * (1. + rounding) + slack;
            if (std::isfinite(bound) && bound < cutoff()) {
                result.omitted = std::max(result.omitted, bound);
                ++pruned;
                return;
            }
            if (end - first > 1) {
                const size_t mid = (first + end) / 2;
                letters(word, total, h, pos, period, tied, norms, g * 2, first, mid);
                letters(word, total, h, pos, period, tied, norms, g * 2 + 1, mid, end);
                return;
            }
            word[pos] = first;
            if (pos + 1 < h) {
                double* next = work.partial.at((total + pos + 1) * s.n_);
                for (size_t i = 0; i < s.n_; ++i) next[i] = weight[i] * group[i];
                next_letter(word, total, h, pos + 1, !pos || first > periodic ? pos + 1 : period,
                            tied && first == (*previous)[pos]);
                return;
            }
            const uint64_t id = h > 1 && !s.summaries_.empty() ? s.summary_key(word) : 0;
            const size_t slot = id ? ((id ^ (id >> 32)) * UINT64_C(11400714819323198485)) & (s.summaries_.size() - 1) : 0;
            bool known = false;
            if (id) {
                std::lock_guard lock(s.summary_mutex_[slot % s.summary_mutex_.size()]);
                const auto& entry = s.summaries_[slot];
                known = entry.key == id;
                if (known && below_norm_bound(work.factor_weights[total], entry.norms.data())) return;
            }
            const auto factor = s.atom(word);
            if (id && !known) {
                Summary entry{id};
                for (size_t j = 0; j < panels; ++j) {
                    const size_t first = j * s.n_ / panels, size = (j + 1) * s.n_ / panels - first;
                    const auto* z = factor.data + first;
                    entry.norms[j] = std::sqrt(s.b_.bound_dot(z, z, size) + std::numeric_limits<double>::min());
                }
                {
                    std::lock_guard lock(s.summary_mutex_[slot % s.summary_mutex_.size()]);
                    s.summaries_[slot] = entry;
                }
                if (below_norm_bound(work.factor_weights[total], entry.norms.data())) return;
            }
            const size_t degree = total + h;
            double* product = work.products.at(degree * s.n_);
            const double* prefix = work.products.at(total * s.n_);
            for (size_t i = 0; i < s.n_; ++i) product[i] = prefix[i] * factor.data[i];
            factors.push_back(&word);
            ++evaluated;
            if (total) offer(product, degree);
            extend(degree, h);
            factors.pop_back();
        }

        void extend(size_t total, size_t max_factor) {
            const size_t left = s.m_ - total;
            const size_t limit = std::min(max_factor, left);
            const double* product = work.products.at(total * s.n_);
            const size_t fixed = total ? 0 : root_h;
            for (size_t h = fixed ? fixed : 1; h <= (fixed ? fixed : limit); ++h) {
                if (!total && h == left) break;
                if (h > 1 && s.d_ == 1) break;
                const size_t rest = left - h;
                const double* suffix = h == 1 ? nullptr : s.continuation_.at(rest * s.n_);
                double* weight = work.partial.at(total * s.n_);
                for (size_t i = 0; i < s.n_; ++i) {
                    double tail = suffix ? suffix[i] : 0.;
                    if (!suffix && rest) {
                        const double endpoint = s.endpoint_max_[s.n_ + i];
                        tail = endpoint <= 1. ? endpoint : std::pow(endpoint, double(rest));
                    }
                    if (total) tail = std::max(1., tail);
                    weight[i] = std::abs(residual.data[i]) * std::abs(product[i]) * tail;
                }
                if (h > 1) {
                    if (!s.summaries_.empty()) weight_norms(weight, work.factor_weights[total]);
                    for (size_t i = 0; i < s.n_; ++i) {
                        double value = weight[i] * s.b_.weights[h - 1];
                        for (size_t j = 0; j < h; ++j) value *= s.max_variation_.data[i];
                        weight[i] = value;
                    }
                }
                Word word(h);
                next_letter(word, total, h, 0, 0, total && h == max_factor);
            }
        }
    };

public:
    ProductSearch(Backend& b, size_t degree, std::function<NodePtr(const Word&)> short_factor)
        : b_(b), n_(b.options.samples), d_(b.options.dimension), m_(degree), l_(b.options.length - 1),
          short_factor_(std::move(short_factor)), primitive_(make_lyndon_atom_search(b, degree)),
          cache_left_(std::min<size_t>(8u << 20, b.budget->available() / 16)) {}

    double feature_cap() const override {
        return std::max(primitive_->feature_cap(), (d_ == 1 ? 1. : b_.weights[m_ - 1]) *
            (1. + terminal_roundoff(m_, n_, l_)));
    }

    NodePtr selected(const Word& word, bool) override {
        if (word.empty() || word.size() > m_ ||
            std::any_of(word.begin(), word.end(), [&](uint64_t a) { return a >= d_; }))
            throw std::invalid_argument("Invalid Lyndon product label");
        auto out = std::make_shared<Node>();
        out->word = word;
        const auto factors = factors_of(word);
        if (factors.size() == 1) { out->values = atom(word); return out; }
        out->values = b_.clone(atom(factors.front()));
        for (size_t j = 1; j < factors.size(); ++j) {
            const auto a = atom(factors[j]);
            for (size_t i = 0; i < n_; ++i) out->values.data[i] *= a.data[i];
        }
        return out;
    }

    SearchResult query(const Array& residual, double alpha, const ActiveWords& active, size_t capacity) override {
        const double mass = b_.absolute_sum(residual) / n_;
        const double rounding = terminal_roundoff(m_, n_, l_);
        const double slack = rounding * feature_cap() * mass + 32. * std::numeric_limits<double>::min();
        const double root_bound = feature_cap() * mass + slack;
        if (std::isfinite(root_bound) && root_bound < alpha) return {{}, root_bound};
        auto result = primitive_->query(residual, alpha, active, capacity);
        if (m_ < 2 || !l_) return result;
        prepare_groups();
        std::make_heap(result.candidates.begin(), result.candidates.end(), better);
        const size_t workers = work_.size();
        const size_t groups = std::min(leaves_, std::bit_ceil(4 * workers)), width = leaves_ / groups;
        std::atomic<size_t> next{0};
        std::mutex merge;
        const auto run = [&](size_t first, size_t end) {
            for (size_t t = first; t < end; ++t) {
                SearchResult local;
                Traversal pass{*this, work_[t], residual, alpha, rounding, slack, active, capacity,
                               workers == 1 ? result : local};
                if (workers == 1) pass.extend(0, m_);
                else for (;;) {
                    const size_t job = next.fetch_add(1, std::memory_order_relaxed);
                    const size_t max_h = m_ - 1;
                    if (job / groups >= max_h) break;
                    pass.root_h = max_h - job / groups;
                    pass.root_group = groups + job % groups;
                    pass.root_first = (job % groups) * width;
                    pass.root_end = pass.root_first + width;
                    if (pass.root_first < d_) pass.extend(0, m_);
                }
                std::lock_guard lock(merge);
                b_.stats.block_queries += pass.blocks;
                b_.stats.pruned += pass.pruned;
                b_.stats.evaluated += pass.evaluated;
                result.omitted = std::max(result.omitted, local.omitted);
                for (auto& candidate : local.candidates)
                    shortlist(result.candidates, capacity, candidate.word, candidate.score, [&] { return candidate.values; });
            }
        };
        if (workers == 1) run(0, 1);
        else spawn_batch_threads(workers, static_cast<int>(workers), run);
        std::sort(result.candidates.begin(), result.candidates.end(), better);
        return result;
    }
};
}

std::unique_ptr<FeatureSearch> make_product_search(Backend& b, size_t degree,
        std::function<NodePtr(const Word&)> short_factor) {
    return std::make_unique<ProductSearch>(b, degree, std::move(short_factor));
}
}
