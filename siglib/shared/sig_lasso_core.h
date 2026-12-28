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
#include "sig_lasso_types.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace siglasso {

struct Result;

inline constexpr size_t max_response_batch = 10;

using Word = std::vector<uint64_t>;
using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
inline size_t multiply(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max() / b) throw std::out_of_range("sig_lasso allocation size overflow");
    return a * b;
}
class NonfiniteError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};
inline double finite(double x) {
    if (!std::isfinite(x)) throw NonfiniteError("Nonfinite value in sig_lasso; reduce path scale or degree");
    return x;
}
inline double guard(double x) { return finite(x) * (1.0 + 64 * std::numeric_limits<double>::epsilon()) + 1e-15; }

struct WordHash {
    size_t operator()(const Word& word) const noexcept {
        size_t h = 0xcbf29ce484222325ULL;
        for (auto a : word) h = (h ^ a) * 0x100000001b3ULL;
        return h;
    }
};
inline bool word_less(const Word& a, const Word& b) { return a.size() == b.size() ? a < b : a.size() < b.size(); }

class BudgetExceeded : public std::bad_alloc {};

class Budget {
    std::atomic<size_t> used_{0}, peak_{0};
    size_t limit_;
    mutable std::mutex mutex_;
public:
    explicit Budget(size_t limit) : limit_(limit) {}
    void acquire(size_t bytes) {
        if (!limit_) {
            const size_t prev = used_.fetch_add(bytes, std::memory_order_relaxed);
            if (bytes > std::numeric_limits<size_t>::max() - prev) {
                used_.fetch_sub(bytes, std::memory_order_relaxed);
                throw std::bad_alloc();
            }
            const size_t cur = prev + bytes;
            size_t p = peak_.load(std::memory_order_relaxed);
            while (cur > p && !peak_.compare_exchange_weak(p, cur, std::memory_order_relaxed)) {}
            return;
        }
        std::lock_guard lock(mutex_);
        const size_t u = used_.load(std::memory_order_relaxed);
        if (bytes > limit_ - u) throw BudgetExceeded();
        if (bytes > std::numeric_limits<size_t>::max() - u) throw std::bad_alloc();
        const size_t cur = u + bytes;
        used_.store(cur, std::memory_order_relaxed);
        if (cur > peak_.load(std::memory_order_relaxed)) peak_.store(cur, std::memory_order_relaxed);
    }
    void release(size_t bytes) {
        if (!limit_) {
            used_.fetch_sub(bytes, std::memory_order_relaxed);
            return;
        }
        std::lock_guard lock(mutex_);
        used_.store(used_.load(std::memory_order_relaxed) - bytes, std::memory_order_relaxed);
    }
    size_t peak() const {
        if (!limit_) return peak_.load(std::memory_order_relaxed);
        std::lock_guard lock(mutex_);
        return peak_.load(std::memory_order_relaxed);
    }
    size_t available() const {
        if (!limit_) return std::numeric_limits<size_t>::max() - used_.load(std::memory_order_relaxed);
        std::lock_guard lock(mutex_);
        return limit_ - used_.load(std::memory_order_relaxed);
    }
    std::shared_ptr<void> reserve(size_t bytes, const std::shared_ptr<Budget>& owner) {
        acquire(bytes);
        return std::shared_ptr<void>(this, [owner, bytes](void*) { owner->release(bytes); });
    }
};

struct Array {
    double* data = nullptr;
    size_t size = 0;
    std::shared_ptr<void> owner;
    double* at(size_t offset) const { return data + offset; }
};

struct FloatArray {
    float* data = nullptr;
    size_t size = 0;
    std::shared_ptr<void> owner;
    float* at(size_t offset) const { return data + offset; }
};

struct Channel {
    Array values;
    size_t dimension; // Stride between successive time slices, in sample vectors.
};
struct Column {
    Word word;
    Array values;
    double mean = 0, norm2 = 0;
    std::shared_ptr<void> metadata;
    uint64_t id = 0;
};

struct Node {
    Word word;
    Array coefficients, moment_norms, integrals, values, linear_integrals, tt_state, term_stats;
    FloatArray moments, moment_l2;
    std::shared_ptr<void> metadata;
    bool implicit_linear = false;
};
using NodePtr = std::shared_ptr<Node>;
// A finite suffix tied with a periodic ceiling is admitted. At a floor
// it must already have exceeded the periodic word at some letter.
struct PeriodicWord {
    size_t start = 0, length = 0;
    uint64_t letter(const Word& prefix, size_t offset = 0) const {
        return prefix[start + (prefix.size() - start + offset) % length];
    }
};
struct FactorRange {
    PeriodicWord floor, ceiling;
    FactorRange after(const Word& prefix, uint64_t a) const {
        return {floor.length && a == floor.letter(prefix) ? floor : PeriodicWord{},
                ceiling.length && a == ceiling.letter(prefix) ? ceiling : PeriodicWord{}};
    }
};
struct Probe { NodePtr node; uint64_t low, high; size_t block = 0; FactorRange range{}; };

// Duval's last factor. For a non-Lyndon word its factor-tree descendants
// append a decreasing list of factors bounded above by this factor.
inline PeriodicWord last_factor(const Word& w) {
    size_t i = 0, start = 0;
    while (i < w.size()) {
        size_t j = i + 1, k = i;
        while (j < w.size() && w[k] <= w[j]) {
            k = w[k] == w[j] ? k + 1 : i;
            ++j;
        }
        const size_t period = j - k;
        do { start = i; i += period; } while (i <= k);
    }
    return {start, w.size() - start};
}
// Depth-first evaluation of selected words retains just the common prefix.
// A leaf needs its endpoint only; its segment polynomial can be discarded.
template<class Ptr, class Child>
Ptr selected_prefix(std::vector<Ptr>& path, const Ptr& root, const Word& word, bool extendible, Child child) {
    size_t common = 0;
    while (common < path.size() && common < word.size() && path[common]->word.back() == word[common]) ++common;
    path.resize(common);
    Ptr node = common ? path.back() : root;
    for (size_t j = common; j < word.size(); ++j) {
        const bool keep = j + 1 < word.size() || extendible;
        node = child(node, word[j], keep);
        if (keep) path.push_back(node);
    }
    return node;
}
struct QuantizedColumn {
    std::vector<int16_t> samples;
    std::shared_ptr<void> storage;
    double offset = 0., unit = 0., error = 0.;
};
struct Candidate {
    Word word;
    Array values;
    double score;
    std::shared_ptr<const QuantizedColumn> proposal;
};
inline bool better(const Candidate& a, const Candidate& b) {
    return a.score == b.score ? word_less(a.word, b.word) : a.score > b.score;
}
// Keep a bounded heap. A borrowed scratch column only needs copying if it qualifies.
template<class Store>
inline bool retain_candidate(std::vector<Candidate>& heap, size_t capacity, const Word& word, double score, Store store) {
    if (!capacity) return false;
    if (heap.size() == capacity) {
        const auto& last = heap.front();
        if (score < last.score || (score == last.score && !word_less(word, last.word))) return false;
        std::pop_heap(heap.begin(), heap.end(), better);
        heap.pop_back();
    }
    heap.push_back({word, {}, score, {}});
    store(heap.back());
    std::push_heap(heap.begin(), heap.end(), better);
    return true;
}
template<class Values>
inline bool shortlist(std::vector<Candidate>& heap, size_t capacity, const Word& word, double score, Values values) {
    return retain_candidate(heap, capacity, word, score, [&](Candidate& candidate) { candidate.values = values(); });
}
struct SearchResult { std::vector<Candidate> candidates; double omitted = 0; };

using ActiveWords = std::unordered_map<Word, size_t, WordHash>;
// The restricted solvers suspend only at an inactive-coordinate search. The
// referenced residual and active set stay alive in the suspended target.
struct Separation {
    const Array& residual;
    double penalty, threshold;
    const ActiveWords& active;
    size_t capacity;
    SearchResult found;
    double seconds = 0.;
    // A nonempty shortlist can advance this fit. A final or iteration-limited
    // request instead needs a bound over the entire requested dictionary.
    bool allow_lower_degree = false;
    bool deferred_lower = false;
    double lower_omitted = 0.;
};

class FeatureSearch {
public:
    virtual ~FeatureSearch() = default;
    virtual double feature_cap() const { return std::numeric_limits<double>::infinity(); }
    virtual size_t response_batch() const { return 1; }
    virtual bool lower_degree_active() const { return false; }
    virtual void flush_lower_degree(const std::vector<Separation*>& queries) { query_batch(queries); }
    virtual void query_batch(const std::vector<Separation*>& queries) {
        for (auto* q : queries) q->found = query(q->residual, q->threshold, q->active, q->capacity);
    }
    virtual bool query_max_batch(const std::vector<Array>& residuals, bool per_target,
                                 std::vector<double>& scales, size_t& best_degree) {
        (void)residuals; (void)per_target; (void)scales; (void)best_degree;
        return false;
    }
    virtual NodePtr selected(const Word&, bool extendible = true) = 0;
    virtual SearchResult query(const Array&, double threshold, const ActiveWords&, size_t capacity) = 0;
};

enum class SignatureOrder : uint32_t { prefix, lyndon, suffix, energy, profile, forward, grouped, outside, balanced, adaptive };
enum class TerminalBound : uint32_t { norm, projected, primitive };

struct SearchOptions : SigLassoOptions {
    bool selected_only;
    bool accelerate_solver;
    bool lyndon_products = false;
    bool exact_degree = false;
    size_t response_batch_size = 1;
    size_t subtree_workers = 1;
    SignatureOrder order = SignatureOrder::prefix;
    TerminalBound terminal = TerminalBound::norm;
    bool grouped_terminals() const {
        return terminal != TerminalBound::norm || (order != SignatureOrder::prefix && order != SignatureOrder::suffix);
    }

    explicit SearchOptions(const SigLassoOptions& o, bool predict = false)
        : SigLassoOptions(o), selected_only(predict),
          accelerate_solver(!predict && !(o.degree == 1 && o.memory_limit)) {}
};

class Backend {
public:
    const SearchOptions options;
    Clock::time_point started = Clock::now();
    std::shared_ptr<Budget> budget;
    SigLassoStats stats{};
    bool highest_degree_only = false;
    std::atomic<double>* shared_cutoff = nullptr;
    std::function<bool(const Word&, const double*)> visit_column;
    std::vector<Array> batch_absolute, batch_ratios, batch_signed;
    Array increments, variation, after, total_variation, alphabet_ratios;
    std::vector<std::pair<size_t, size_t>> alphabet;
    const size_t* letter_order = nullptr;
    size_t letter(size_t rank) const { return letter_order ? letter_order[rank] : rank; }
    std::shared_ptr<void> metadata;
    std::vector<double> weights;
    double column_scale(size_t degree) const { return options.lyndon_products ? 1. : weights[degree]; }
    explicit Backend(const SearchOptions& o, std::shared_ptr<Budget> shared_budget = {}, bool is_worker = false)
        : options(o), budget(shared_budget ? std::move(shared_budget) : std::make_shared<Budget>(o.memory_limit)),
          highest_degree_only(o.exact_degree) {
        if (o.degree > 170) throw std::out_of_range("sig_lasso degree exceeds the finite factorial range");
        weights.resize(o.degree + 1, 1.0);
        for (size_t k = 1; k <= o.degree; ++k) weights[k] = weights[k - 1] * static_cast<double>(k);
        if (!is_worker)
            metadata = budget->reserve(multiply(o.samples, 64) + multiply(o.degree + o.dimension + o.targets, 256) + 4096, budget);
    }
    virtual ~Backend() = default;
    virtual Array alloc(size_t size) = 0;
    virtual void fill(const Array&, double) = 0;
    virtual void copy(const double*, double*, size_t) = 0;
    virtual double dot(const double*, const double*, size_t) = 0;
    virtual double gram_dot(const double*, const double*, size_t) = 0;
    virtual double quantized_dot(const int16_t* a, const double* b, size_t n) {
        double s = 0.; for (size_t i = 0; i < n; ++i) s += a[i] * b[i]; return s;
    }
    virtual void mul_arrays(const double* a, const double* b, double* out, size_t n) {
        for (size_t i = 0; i < n; ++i) out[i] = a[i] * b[i];
    }
    virtual void mul_float_array(const float* a, const double* b, double* out, size_t n) {
        for (size_t i = 0; i < n; ++i) out[i] = double(a[i]) * b[i];
    }
    virtual void parallel_for(size_t count, const std::function<void(size_t, size_t)>& fn) { fn(0, count); }
    virtual double absolute_sum(const Array&) = 0;
    virtual void axpy(double, const double*, double*, size_t) = 0;
    virtual void scale(double, double*, size_t) = 0;
    virtual double center(double*, size_t, bool) = 0;
    virtual void correlations(const std::vector<Column>&, const Array&, std::vector<double>&) = 0;
    virtual Channel channel(size_t a) {
        return {{increments.size ? increments.data + a * (options.length - 1) * options.samples : increments.data, 0, increments.owner}, 1};
    }
    virtual std::unique_ptr<Backend> terminal_worker() = 0;
    virtual double bound_dot(const double*, const double*, size_t) = 0;
    virtual double bound_dot(const float*, const double*, size_t) = 0;
    virtual double weighted_square(const double*, const double*, size_t) = 0;
    virtual void prepare() = 0;
    virtual std::unique_ptr<FeatureSearch> make_search();
    virtual size_t search_degree() const { return options.degree; }
    virtual void moments(Node&) = 0;
    virtual void begin_query(const Array&) = 0;
    virtual double bound(const Probe&, const Array&, double threshold) = 0;
    virtual void terminal_query(const Probe&, const Array&, double, const ActiveWords&, size_t, SearchResult&) = 0;
    virtual NodePtr terminal_child(const Probe&) = 0;
    virtual NodePtr child(const NodePtr&, size_t letter) = 0;
    virtual NodePtr prediction_child(const NodePtr&, size_t letter, bool extendible) = 0;
    virtual Array response(size_t target) = 0;
    virtual void export_result(const Result&, const SigLassoOutput&) = 0;
    virtual bool parallel_search(const NodePtr&, const Array&, double, const ActiveWords&, size_t, SearchResult&) = 0;
    std::shared_ptr<void> account(size_t bytes) {
        return budget->reserve(bytes, budget);
    }
    Array clone(const Array& source) { auto out = alloc(source.size); copy(source.data, out.data, source.size); return out; }
    void prepare_alphabet() {
        std::vector<std::pair<size_t, size_t>> pending{{0, options.dimension}};
        while (!pending.empty()) {
            auto interval = pending.back(); pending.pop_back(); alphabet.push_back(interval);
            if (interval.second - interval.first > 1) {
                const auto mid = (interval.first + interval.second) / 2;
                pending.emplace_back(mid, interval.second); pending.emplace_back(interval.first, mid);
            }
        }
    }
};

struct Result {
    std::vector<Word> words;
    std::vector<double> coefficients, intercepts, objectives, gaps, kkt;
    std::vector<uint64_t> converged, iterations;
    std::vector<Column> selected_columns;
    std::vector<std::shared_ptr<void>> storage;
    SigLassoStats stats{};
    size_t targets = 0;
};

inline SigLassoOutput allocate_output(const Result& result, SigLassoAllocator allocate, void* context) {
    SigLassoShape shape{result.words.size(), 0, result.targets, result.stats};
    for (const auto& word : result.words) shape.letters += word.size();
    SigLassoOutput output{};
    if (!allocate) throw std::invalid_argument("sig_lasso requires an output allocator");
    if (allocate(context, &shape, &output)) throw std::runtime_error("sig_lasso output allocation failed");
    if ((shape.letters && !output.letters) || !output.offsets || !output.converged || !output.iterations ||
        (shape.words && (!output.coefficients || !output.signatures)) || !output.intercepts || !output.objectives || !output.gaps || !output.kkt || !output.stats)
        throw std::invalid_argument("sig_lasso output allocator returned a null buffer");
    size_t count = 0; output.offsets[0] = 0;
    for (size_t j = 0; j < result.words.size(); ++j) {
        for (auto a : result.words[j]) output.letters[count++] = a;
        output.offsets[j + 1] = count;
    }
    std::copy(result.converged.begin(), result.converged.end(), output.converged);
    std::copy(result.iterations.begin(), result.iterations.end(), output.iterations);
    return output;
}

inline bool export_result(Backend& backend, Result& result, SigLassoAllocator allocate, void* context,
                          SigLassoGridVisitor visit = nullptr, uint64_t step = 0, double scale = 1., uint64_t scale_degree = 1) {
    const auto started = Clock::now();
    size_t letters = 0;
    for (const auto& word : result.words) letters += word.size();
    const size_t scalars = multiply(result.words.size(), backend.options.samples + result.targets) + 4 * result.targets;
    backend.stats.output_bytes = multiply(scalars, backend.options.single_precision ? sizeof(float) : sizeof(double))
        + multiply(letters + result.words.size() + 1 + 2 * result.targets, sizeof(uint64_t));
    auto output_storage = backend.account(backend.stats.output_bytes);
    result.stats = backend.stats;
    const auto output = allocate_output(result, allocate, context);
    backend.export_result(result, output);
    backend.stats.output_seconds = elapsed(started);
    backend.stats.peak_bytes = backend.budget->peak();
    backend.stats.total_seconds = elapsed(backend.started);
    *output.stats = backend.stats;
    if (visit) {
        const int status = visit(context, step, scale, scale_degree, backend.budget->available());
        if (status == 2) return true;
        if (status) throw std::runtime_error("Lasso grid visitor failed");
    }
    return false;
}

class Search final : public FeatureSearch {
    Backend& b_;
    NodePtr root_;
    std::vector<NodePtr> prediction_path_;
public:
    explicit Search(Backend& b, NodePtr root = {}) : b_(b), root_(std::move(root)) {
        if (root_) return;
        root_ = std::make_shared<Node>();
        if (!b.options.selected_only) b_.moments(*root_);
    }

    NodePtr selected(const Word& word, bool extendible = true) override {
        if (b_.options.selected_only || !extendible)
            return selected_prefix(prediction_path_, root_, word, extendible,
                [&](const NodePtr& parent, size_t a, bool keep) { return b_.prediction_child(parent, a, keep); });
        auto node = root_;
        for (auto letter : word) {
            node = b_.child(node, letter);
            if (node->word.size() < b_.options.degree) b_.moments(*node);
            ++b_.stats.cache_misses;
            ++b_.stats.constructed;
            ++b_.stats.evaluated;
        }
        return node;
    }

    SearchResult query(const Array& residual, double alpha, const ActiveWords& active, size_t capacity) override {
        prediction_path_.clear();
        SearchResult result;
        if (!b_.parallel_search(root_, residual, alpha, active, capacity, result))
            result = query_block(residual, alpha, active, capacity, 0);
        ++b_.stats.search_passes;
        return result;
    }

    SearchResult query_block(const Array& residual, double alpha, const ActiveWords& active, size_t capacity, size_t block) {
        const auto [low, high] = b_.alphabet[block];
        return query_probe(residual, alpha, active, capacity, {root_, low, high, block});
    }

    SearchResult query_probe(const Array& residual, double alpha, const ActiveWords& active, size_t capacity, Probe initial) {
        if (b_.options.order == SignatureOrder::lyndon) return traverse<true>(residual, alpha, active, capacity, std::move(initial));
        return traverse<false>(residual, alpha, active, capacity, std::move(initial));
    }
private:
    void factor_groups(std::vector<Probe>& stack, const NodePtr& node, FactorRange range, size_t remaining) {
        const auto& w = node->word;
        const auto dimension = b_.options.dimension;
        const auto push = [&](FactorRange part) { stack.push_back({node, 0, dimension, 0, part}); };
        if (range.floor.length) { push(range); return; }
        const auto cut = last_factor(w);
        // Compare the two ceilings only through the truncation degree.
        for (size_t j = 0; j < remaining; ++j) {
            const auto a = cut.letter(w, j);
            const auto b = range.ceiling.length ? range.ceiling.letter(w, j) : dimension - 1;
            if (a > b) break;
            if (a < b) {
                const FactorRange inside{{}, cut}, outside{cut, range.ceiling};
                if (cut.start) { push(outside); push(inside); }
                else { push(inside); push(outside); }
                return;
            }
        }
        push(range);
    }
    template<bool Factor>
    SearchResult traverse(const Array& residual, double alpha, const ActiveWords& active, size_t capacity, Probe initial) {
        SearchResult result;
        b_.begin_query(residual);
        std::vector<Probe> stack;
        stack.push_back(std::move(initial));
        while (!stack.empty()) {
            Probe task = std::move(stack.back());
            stack.pop_back();
            const size_t levels = b_.search_degree() - task.node->word.size();
            if constexpr (Factor) {
                const auto& w = task.node->word;
                const auto& range = task.range;
                const auto lo = range.floor.length ? range.floor.letter(w) : 0;
                const auto hi = range.ceiling.length ? range.ceiling.letter(w) + 1 : b_.options.dimension;
                if (task.high <= lo || task.low >= hi) continue;
                if (levels <= 2) {
                    task.low = std::max(task.low, lo);
                    task.high = std::min(task.high, hi);
                    b_.terminal_query(task, residual, alpha, active, capacity, result);
                    continue;
                }
                // Use the smallest dyadic blocks covering the admissible first
                // letters, so their precomputed panel and norm maxima apply.
                if (task.low < lo || task.high > hi) {
                    const auto mid = task.low + (task.high - task.low) / 2;
                    if (mid < hi) stack.push_back({task.node, mid, task.high, task.block + 2 * (mid - task.low), range});
                    if (mid > lo) stack.push_back({task.node, task.low, mid, task.block + 1, range});
                    continue;
                }
            }
            if (levels <= 2) {
                b_.terminal_query(task, residual, alpha, active, capacity, result);
                continue;
            }

            double threshold = alpha;
            if (capacity && result.candidates.size() == capacity)
                threshold = std::max(alpha, result.candidates.front().score);
            if (b_.shared_cutoff) {
                const double shared = b_.shared_cutoff->load(std::memory_order_relaxed);
                if (shared > threshold) threshold = shared;
            }
            const double estimate = b_.bound(task, residual, threshold) * (1. + 1e-10);
            const double bound = estimate >= 0 && std::isfinite(estimate) ? guard(estimate) : std::numeric_limits<double>::infinity();
            ++b_.stats.block_queries;
            if (bound < threshold) {
                result.omitted = std::max(result.omitted, bound);
                ++b_.stats.pruned;
                continue;
            }
            if (task.high - task.low > 1) {
                const size_t mid = task.low + (task.high - task.low) / 2;
                stack.push_back({task.node, mid, task.high, task.block + 2 * (mid - task.low), task.range});
                stack.push_back({task.node, task.low, mid, task.block + 1, task.range});
                continue;
            }
            NodePtr node;
            if (levels == 3) node = b_.terminal_child(task);
            else {
                node = b_.child(task.node, b_.letter(task.low));
                b_.moments(*node);
            }
            ++b_.stats.cache_misses;
            ++b_.stats.constructed;
            ++b_.stats.evaluated;
            FactorRange range;
            if constexpr (Factor) range = task.range.after(task.node->word, task.low);
            if ((!Factor || !range.floor.length) && (!b_.highest_degree_only || node->word.size() == b_.options.degree) &&
                (active.empty() || !active.count(node->word))) {
                if (b_.visit_column) b_.visit_column(node->word, node->values.data);
                else {
                    const double score = finite(std::abs(b_.dot(node->values.data, residual.data, residual.size) / residual.size) * b_.weights[node->word.size()]);
                    result.omitted = std::max(result.omitted, guard(score));
                    if (score > alpha) {
                        if (shortlist(result.candidates, capacity, node->word, score, [&] { return node->values; }) &&
                            b_.shared_cutoff && capacity && result.candidates.size() == capacity) {
                            const double floor_score = result.candidates.front().score;
                            double cur = b_.shared_cutoff->load(std::memory_order_relaxed);
                            while (floor_score > cur && !b_.shared_cutoff->compare_exchange_weak(cur, floor_score, std::memory_order_relaxed)) {}
                        }
                    }
                }
            }
            if constexpr (Factor) {
                const size_t remaining = b_.search_degree() - node->word.size();
                if (levels == 3 && remaining) stack.push_back({node, 0, b_.options.dimension, 0, range});
                else if (remaining) factor_groups(stack, node, range, remaining);
            } else stack.push_back({node, 0, b_.options.dimension, 0});
        }
        std::sort(result.candidates.begin(), result.candidates.end(), better);
        return result;
    }
};

inline std::unique_ptr<FeatureSearch> Backend::make_search() { return std::make_unique<Search>(*this); }

Array null_residual(Backend&, size_t target);
Result fit(Backend&, const std::vector<double>& alphas, const std::vector<Word>& initial,
           FeatureSearch* prepared = nullptr, const Result* previous = nullptr);

} // namespace siglasso
