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
#include "sig_lasso_math.h"
#include "common/multithreading.h"
#include <bit>

namespace siglasso {
namespace {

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
    const size_t n_, d_, l_;
    size_t m_;
    std::function<NodePtr(const Word&)> short_factor_;
    std::unique_ptr<FeatureSearch> primitive_;
    size_t leaves_ = 1;
    std::atomic<size_t> cache_left_;
    struct Cached { Array values; std::shared_ptr<void> metadata; };
    struct CacheShard {
        std::mutex mutex;
        std::unordered_map<Word, Cached, WordHash> map;
    };
    std::array<CacheShard, 32> cache_shards_;
    std::mutex long_factor_mutex_;
    Array endpoints_, max_variation_, continuation_, endpoint_continuation_, variation_power_;
    std::unique_ptr<float[]> endpoint_max_, variation_ratio_;
    std::shared_ptr<void> group_bytes_;
    struct Workspace {
        Array products, partial;
        std::shared_ptr<void> metadata;
    };
    std::vector<Workspace> work_;
    size_t prepared_degree_ = 0;

    Array atom(const Word& word) {
        if (word.size() == 1 && endpoints_.owner)
            return {endpoints_.data + word.front() * n_, n_, endpoints_.owner};
        auto& shard = cache_shards_[WordHash{}(word) & (cache_shards_.size() - 1)];
        {
            std::lock_guard lock(shard.mutex);
            auto it = shard.map.find(word);
            if (it != shard.map.end()) { ++b_.stats.cache_hits; return it->second.values; }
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
        size_t avail = cache_left_.load(std::memory_order_relaxed);
        if (bytes <= avail && bytes <= b_.budget->available() / 8) {
            std::lock_guard lock(shard.mutex);
            avail = cache_left_.load(std::memory_order_relaxed);
            if (bytes <= avail && shard.map.emplace(word, Cached{values, b_.account(overhead)}).second)
                cache_left_.fetch_sub(bytes, std::memory_order_relaxed);
        }
        return values;
    }

    void prepare_degree_tables() {
        const bool longer = m_ > 2 && d_ > 1;
        const size_t workspace = multiply(m_ + 1, n_);
        endpoint_continuation_ = b_.alloc(workspace);
        for (size_t i = 0; i < n_; ++i) {
            const double ep = endpoint_max_[n_ + i];
            endpoint_continuation_.data[i] = 0.;
            double p = 1.;
            for (size_t k = 1; k <= m_; ++k) {
                p *= ep;
                endpoint_continuation_.data[k * n_ + i] = ep <= 1. ? ep : p;
            }
        }
        if (longer) {
            continuation_ = b_.alloc(workspace);
            variation_power_ = b_.alloc(workspace);
            for (size_t i = 0; i < n_; ++i) {
                const double mv = max_variation_.data[i];
                double e = 0., cap = 1., vp = mv;
                continuation_.data[i] = 0.;
                variation_power_.data[i] = 1.;
                for (size_t k = 1; k <= m_; ++k) {
                    cap *= mv * double(std::max<size_t>(1, k - 1));
                    e = std::max(e, k == 1 ? double(endpoint_max_[n_ + i]) : cap);
                    continuation_.data[k * n_ + i] = e;
                    variation_power_.data[k * n_ + i] = vp * b_.weights[k - 1];
                    vp *= mv;
                }
            }
        }
        work_.clear();
        const size_t workers = b_.options.memory_limit || n_ < 32 ? 1 :
            std::min({b_.options.subtree_workers, d_, std::max<size_t>(2, d_ / 2)});
        for (size_t t = 0; t < workers; ++t) {
            auto& w = work_.emplace_back(Workspace{b_.alloc(workspace), b_.alloc(workspace)});
            w.metadata = b_.account(512 + m_ * 96);
            std::fill_n(w.products.data, n_, 1.);
        }
        prepared_degree_ = m_;
    }

    void prepare_groups() {
        if (endpoint_max_) {
            if (prepared_degree_ != m_) prepare_degree_tables();
            return;
        }
        while (leaves_ < d_) leaves_ = multiply(2, leaves_);
        const size_t count = multiply(multiply(2, leaves_), n_);
        const bool longer = b_.options.degree > 2 && d_ > 1;
        endpoints_ = b_.alloc(multiply(d_, n_));
        group_bytes_ = b_.account(multiply(count, (longer ? 2 : 1) * sizeof(float)));
        endpoint_max_ = std::make_unique<float[]>(count);
        if (longer) variation_ratio_ = std::make_unique<float[]>(count);
        const auto upper_float = [](double x) {
            const float f = static_cast<float>(x);
            return f < x ? std::nextafter(f, std::numeric_limits<float>::infinity()) : f;
        };
        b_.parallel_for(d_, [&](size_t low, size_t high) {
            std::vector<double> tv(longer ? n_ : 0);
            for (size_t a = low; a < high; ++a) {
                const auto dx = b_.channel(a);
                double* value = endpoints_.at(a * n_);
                const double* pre_ep = b_.channel_endpoints(a);
                if (pre_ep) b_.copy(pre_ep, value, n_);
                else std::fill_n(value, n_, 0.);
                if (longer) std::fill_n(tv.data(), n_, 0.);
                if (!pre_ep || longer) {
                    for (size_t j = 0; j < l_; ++j) {
                        const double* row = dx.values.data + j * dx.dimension * n_;
                        if (!pre_ep) for (size_t i = 0; i < n_; ++i) value[i] += row[i];
                        if (longer) for (size_t i = 0; i < n_; ++i) tv[i] += std::abs(row[i]);
                    }
                }
                for (size_t i = 0; i < n_; ++i) {
                    endpoint_max_[(leaves_ + a) * n_ + i] = upper_float(std::abs(value[i]));
                    if (longer) variation_ratio_[(leaves_ + a) * n_ + i] = upper_float(tv[i]);
                }
            }
        });
        for (size_t g = leaves_; --g;) {
            for (auto* table : {endpoint_max_.get(), variation_ratio_.get()}) if (table)
                for (size_t i = 0; i < n_; ++i)
                    table[g * n_ + i] = std::max(table[(2 * g) * n_ + i], table[(2 * g + 1) * n_ + i]);
        }
        if (longer) {
            max_variation_ = b_.alloc(n_);
            std::copy_n(variation_ratio_.get() + n_, n_, max_variation_.data);
            for (size_t g = 1; g < 2 * leaves_; ++g) for (size_t i = 0; i < n_; ++i) {
                const double v = max_variation_.data[i];
                variation_ratio_[g * n_ + i] = v ? upper_float(variation_ratio_[g * n_ + i] / v) : 0.f;
            }
        }
        prepare_degree_tables();
    }

    struct Traversal {
        ProductSearch& s;
        Workspace& work;
        const Array& residual;
        double alpha, rounding, slack;
        const ActiveWords& active;
        size_t capacity;
        std::atomic<double>* cut_ptr;
        SearchResult& result;
        std::vector<const Word*> factors, sorted;
        Word key;
        size_t root_h = 0, root_group = 1, root_first = 0, root_end = 0;
        size_t blocks = 0, pruned = 0, evaluated = 0;

        double cutoff() const {
            double c = capacity && result.candidates.size() == capacity
                ? std::max(alpha, result.candidates.front().score) : alpha;
            if (cut_ptr) {
                const double sh = cut_ptr->load(std::memory_order_relaxed);
                if (sh > c) c = sh;
            }
            return c;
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
            if (!active.empty() && active.count(key)) return;
            if (!s.b_.visit_column) {
                result.omitted = std::max(result.omitted, guard(score));
                if (!capacity || score <= alpha || score < cutoff()) return;
            }
            if (s.b_.visit_column) s.b_.visit_column(key, values);
            else if (shortlist(result.candidates, capacity, key, score, [&] {
                auto copy = s.b_.alloc(s.n_); s.b_.copy(values, copy.data, s.n_); return copy;
            }) && cut_ptr && result.candidates.size() == capacity) {
                const double fl = result.candidates.front().score;
                double cur = cut_ptr->load(std::memory_order_relaxed);
                while (fl > cur && !cut_ptr->compare_exchange_weak(cur, fl, std::memory_order_relaxed)) {}
            }
        }

        void next_letter(Word& word, size_t total, size_t h, size_t pos, size_t period, bool tied) {
            if (!pos && !total && root_h)
                letters(word, total, h, pos, period, tied, root_group, root_first, root_end);
            else letters(word, total, h, pos, period, tied, 1, 0, s.leaves_);
        }

        void letters(Word& word, size_t total, size_t h, size_t pos, size_t period, bool tied,
                     size_t g, size_t first, size_t end) {
            const Word* previous = factors.empty() ? nullptr : factors.back();
            const size_t periodic = pos ? word[pos - period] : 0;
            size_t low = periodic + size_t(pos && pos + 1 == h);
            if (tied) low = std::max<size_t>(low, (*previous)[pos]);
            if (end <= low || first >= s.d_) return;
            const float* group = (h == 1 ? s.endpoint_max_ : s.variation_ratio_).get() + g * s.n_;
            const double* weight = work.partial.at((total + pos) * s.n_);
            ++blocks;
            const double bound = s.b_.bound_dot(group, weight, s.n_) / s.n_ * (1. + rounding) + slack;
            if (std::isfinite(bound) && bound < cutoff()) {
                result.omitted = std::max(result.omitted, bound);
                ++pruned;
                return;
            }
            if (end - first > 1) {
                const size_t mid = (first + end) / 2;
                letters(word, total, h, pos, period, tied, g * 2, first, mid);
                letters(word, total, h, pos, period, tied, g * 2 + 1, mid, end);
                return;
            }
            word[pos] = first;
            if (pos + 1 < h) {
                double* next = work.partial.at((total + pos + 1) * s.n_);
                s.b_.mul_float_array(group, weight, next, s.n_);
                next_letter(word, total, h, pos + 1, !pos || first > periodic ? pos + 1 : period,
                            tied && first == (*previous)[pos]);
                return;
            }
            const auto factor = s.atom(word);
            const size_t degree = total + h;
            double* product = work.products.at(degree * s.n_);
            const double* prefix = work.products.at(total * s.n_);
            s.b_.mul_arrays(prefix, factor.data, product, s.n_);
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
                const double* tail_arr = h == 1 ? s.endpoint_continuation_.at(rest * s.n_) : s.continuation_.at(rest * s.n_);
                double* weight = work.partial.at(total * s.n_);
                if (total) {
                    for (size_t i = 0; i < s.n_; ++i)
                        weight[i] = std::abs(residual.data[i]) * std::abs(product[i]) * std::max(1., tail_arr[i]);
                } else {
                    for (size_t i = 0; i < s.n_; ++i)
                        weight[i] = std::abs(residual.data[i]) * tail_arr[i];
                }
                if (h > 1) s.b_.mul_arrays(weight, s.variation_power_.at(h * s.n_), weight, s.n_);
                Word word(h);
                next_letter(word, total, h, 0, 0, total && h == max_factor);
            }
        }
    };

public:
    ProductSearch(Backend& b, size_t degree, std::function<NodePtr(const Word&)> short_factor)
        : b_(b), n_(b.options.samples), d_(b.options.dimension), l_(b.options.length - 1), m_(degree),
          short_factor_(std::move(short_factor)), primitive_(make_lyndon_atom_search(b, degree)),
          cache_left_(std::min<size_t>(8u << 20, b.budget->available() / 16)) {}

    void upgrade_degree(size_t new_degree) override {
        if (new_degree == m_) return;
        m_ = new_degree;
        primitive_ = make_lyndon_atom_search(b_, m_);
        if (endpoint_max_) prepare_degree_tables();
    }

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
            b_.mul_arrays(out->values.data, a.data, out->values.data, n_);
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
        std::atomic<double> local_cut{capacity && result.candidates.size() == capacity
            ? std::max(alpha, result.candidates.front().score) : alpha};
        std::atomic<double>* cut_ptr = b_.shared_cutoff ? b_.shared_cutoff : (capacity ? &local_cut : nullptr);
        std::mutex merge;
        const auto run = [&](size_t first, size_t end) {
            for (size_t t = first; t < end; ++t) {
                SearchResult local;
                Traversal pass{*this, work_[t], residual, alpha, rounding, slack, active, capacity, cut_ptr,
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
                    shortlist(result.candidates, capacity, candidate.word, candidate.score, [&] { return std::move(candidate.values); });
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
