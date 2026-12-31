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
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

namespace siglasso {

inline constexpr size_t max_response_batch = 10;

using Clock = std::chrono::steady_clock;
using Word = std::vector<uint64_t>;

struct WordHash {
    size_t operator()(const Word& w) const noexcept {
        size_t h = w.size();
        for (uint64_t a : w) h ^= std::hash<uint64_t>{}(a) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

inline bool word_less(const Word& a, const Word& b) {
    return a.size() != b.size() ? a.size() < b.size() : a < b;
}

inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct NonfiniteError : std::runtime_error { using std::runtime_error::runtime_error; };

inline double finite(double x) {
    if (!std::isfinite(x)) throw NonfiniteError("Nonfinite value in sig_lasso");
    return x;
}

inline double guard(double x) {
    return std::isfinite(x) ? std::nextafter(x, std::numeric_limits<double>::infinity()) : std::numeric_limits<double>::infinity();
}

inline size_t multiply(size_t a, size_t b) {
    if (a && b > SIZE_MAX / a) throw std::bad_alloc();
    return a * b;
}

struct BudgetExceeded : std::bad_alloc {
    const char* what() const noexcept override { return "sig_lasso memory_limit exceeded"; }
};

class Budget {
    const size_t limit_;
    mutable std::mutex mutex_;
    std::atomic<size_t> used_{0}, peak_{0};
    std::atomic<size_t> phase_peak_{0};
    bool tracking_phase_ = false;
    // CUDA allocations and releases are issued on the solver thread.
    size_t device_used_ = 0, device_peak_ = 0, host_peak_ = 0;

    void record(size_t next, size_t device_bytes) noexcept {
        if (device_bytes || device_peak_) {
            if (!device_peak_) host_peak_ = peak_.load(std::memory_order_relaxed);
            device_used_ += device_bytes;
            device_peak_ = std::max(device_peak_, device_used_);
            host_peak_ = std::max(host_peak_, next - device_used_);
        }
        if (tracking_phase_) {
            size_t current = phase_peak_.load(std::memory_order_relaxed);
            while (next > current && !phase_peak_.compare_exchange_weak(current, next, std::memory_order_relaxed)) {}
        }
    }
public:
    explicit Budget(size_t limit) : limit_(limit) {}
    void begin_phase() noexcept {
        phase_peak_.store(used_.load(std::memory_order_relaxed), std::memory_order_relaxed);
        tracking_phase_ = true;
    }
    void end_phase(uint64_t& high) noexcept {
        tracking_phase_ = false;
        high = std::max<uint64_t>(high, phase_peak_.load(std::memory_order_relaxed));
    }
    size_t device_peak() const noexcept { return device_peak_; }
    size_t host_peak() const noexcept { return device_peak_ ? host_peak_ : peak(); }
    void acquire(size_t bytes, size_t device_bytes = 0) {
        if (!limit_) {
            const size_t next = used_.fetch_add(bytes, std::memory_order_relaxed) + bytes;
            record(next, device_bytes);
            size_t current = peak_.load(std::memory_order_relaxed);
            while (next > current && !peak_.compare_exchange_weak(current, next, std::memory_order_relaxed)) {}
            return;
        }
        std::lock_guard lock(mutex_);
        const size_t u = used_.load(std::memory_order_relaxed);
        if (bytes > limit_ - u) throw BudgetExceeded();
        const size_t next = u + bytes;
        record(next, device_bytes);
        used_.store(next, std::memory_order_relaxed);
        if (next > peak_.load(std::memory_order_relaxed)) peak_.store(next, std::memory_order_relaxed);
    }
    void release(size_t bytes, size_t device_bytes = 0) noexcept {
        if (device_bytes) device_used_ -= device_bytes;
        if (!limit_) { used_.fetch_sub(bytes, std::memory_order_relaxed); return; }
        std::lock_guard lock(mutex_);
        used_.store(used_.load(std::memory_order_relaxed) - bytes, std::memory_order_relaxed);
    }
    size_t peak() const noexcept {
        if (!limit_) return peak_.load(std::memory_order_relaxed);
        std::lock_guard lock(mutex_);
        return peak_.load(std::memory_order_relaxed);
    }
    size_t available() const noexcept {
        if (!limit_) return SIZE_MAX;
        std::lock_guard lock(mutex_);
        const size_t u = used_.load(std::memory_order_relaxed);
        return u >= limit_ ? 0 : limit_ - u;
    }
    std::shared_ptr<void> reserve(size_t bytes, const std::shared_ptr<Budget>& self, size_t device_bytes = 0) {
        acquire(bytes, device_bytes);
        return std::shared_ptr<void>(nullptr, [self, bytes, device_bytes](void*) { self->release(bytes, device_bytes); });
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
    size_t dimension = 1;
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
    Array coefficients, integrals, values, linear_integrals, tt_state, term_stats;
    FloatArray moments, moment_l2;
    std::shared_ptr<void> metadata;
    bool implicit_linear = false;
    bool tiled_integrals = false;
};

using NodePtr = std::shared_ptr<Node>;

struct Probe {
    NodePtr node;
    size_t low = 0, high = 0, block = 0;
};

template<class StatePtr, class Extend>
inline StatePtr selected_prefix(std::vector<StatePtr>& path, const StatePtr& root,
                                const Word& word, bool extendible, Extend extend) {
    size_t common = 0;
    while (common < path.size() && common < word.size() && path[common]->word[common] == word[common]) ++common;
    path.resize(common);
    StatePtr state = common ? path.back() : root;
    for (size_t j = common; j < word.size(); ++j) {
        const bool keep = extendible || j + 1 < word.size();
        state = extend(state, word[j], keep);
        if (keep) path.push_back(state);
    }
    return state;
}

struct Candidate {
    Word word;
    double score = 0;
    Array values;
};

inline bool better(const Candidate& a, const Candidate& b) {
    return a.score != b.score ? a.score > b.score : word_less(a.word, b.word);
}

template<class Values>
inline bool shortlist(std::vector<Candidate>& heap, size_t capacity, const Word& word, double score, Values values) {
    if (!capacity) return false;
    if (heap.size() == capacity) {
        if (!better(Candidate{word, score, {}}, heap.front())) return false;
        std::pop_heap(heap.begin(), heap.end(), better);
        auto& slot = heap.back();
        slot.word = word;
        slot.score = score;
        slot.values = values();
        std::push_heap(heap.begin(), heap.end(), better);
        return true;
    }
    heap.push_back({word, score, values()});
    std::push_heap(heap.begin(), heap.end(), better);
    return true;
}

struct SearchResult { std::vector<Candidate> candidates; double omitted = 0; };

using ActiveWords = std::unordered_set<Word, WordHash>;

// The restricted solvers suspend only at an inactive-coordinate search. The
// referenced residual and active set stay alive in the suspended target.
struct Separation {
    const Array& residual;
    double penalty, threshold;
    const ActiveWords& active;
    size_t capacity;
    SearchResult found;
    double seconds = 0.;
    bool allow_lower_degree = false;
    bool deferred_lower = false;
    double lower_omitted = 0.;
};

class FeatureSearch {
public:
    virtual ~FeatureSearch() = default;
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

struct SearchOptions : SigLassoOptions {
    bool selected_only;
    bool accelerate_solver;
    bool exact_degree = false;
    bool report = false, history = false, count_bounds = false, cuda = false;
    size_t response_batch_size = 1;
    size_t subtree_workers = 1;

    explicit SearchOptions(const SigLassoOptions& o, bool predict = false)
        : SigLassoOptions(o), selected_only(predict),
          accelerate_solver(!predict && !(o.degree == 1 && o.memory_limit)) {}
};

struct Result;

struct BoundCounts {
    uint64_t groups = 0, singletons = 0, whole = 0, pruned = 0;
    uint64_t total() const { return groups + singletons + whole; }
    void merge(const BoundCounts& rhs) {
        groups += rhs.groups;
        singletons += rhs.singletons;
        whole += rhs.whole;
        pruned += rhs.pruned;
    }
};

class Backend {
public:
    const SearchOptions options;
    Clock::time_point started = Clock::now();
    std::shared_ptr<Budget> budget;
    SigLassoStats stats{};
    SigLassoMetrics metrics{};
    std::vector<BoundCounts> bounds;
    std::vector<uint64_t> checks_per_search;
    std::vector<SigLassoCertificate> certificates;
    std::vector<SigLassoIteration> history;
    uint64_t checks = 0;

    void reset_stats() {
        stats = {};
        metrics = {};
        checks = 0;
        checks_per_search.clear();
        history.clear();
        std::fill(bounds.begin(), bounds.end(), BoundCounts{});
    }

    struct SearchPass {
        Backend& backend;
        explicit SearchPass(Backend& b) : backend(b) {
            ++b.stats.search_passes;
            if (b.options.count_bounds) b.checks_per_search.push_back(0);
            if (b.options.history) b.budget->begin_phase();
        }
        ~SearchPass() {
            auto& b = backend;
            if (b.options.history) b.budget->end_phase(b.metrics.peak_search_bytes);
            if (!b.options.count_bounds) return;
            uint64_t total = 0;
            for (const auto& level : b.bounds) total += level.total();
            b.checks_per_search.back() = total - b.checks;
            b.checks = total;
        }
    };
    bool highest_degree_only = false;
    std::atomic<double>* shared_cutoff = nullptr;
    std::function<bool(const Word&, const double*)> visit_column;
    std::vector<Array> batch_absolute, batch_ratios, batch_signed;
    Array increments, total_variation;
    std::vector<std::pair<size_t, size_t>> alphabet;
    std::shared_ptr<void> metadata;
    std::vector<double> weights;

    double column_scale(size_t degree) const { return weights[degree]; }

    explicit Backend(const SearchOptions& o, std::shared_ptr<Budget> shared_budget = {}, bool is_worker = false)
        : options(o), budget(shared_budget ? std::move(shared_budget) : std::make_shared<Budget>(o.memory_limit)),
          highest_degree_only(o.exact_degree) {
        if (o.degree > 170) throw std::out_of_range("sig_lasso degree exceeds the finite factorial range");
        if (o.count_bounds) bounds.resize(o.degree);
        if (o.report && !is_worker && !o.selected_only) certificates.resize(o.targets);
        weights.resize(o.degree + 1, 1.0);
        for (size_t k = 1; k <= o.degree; ++k) weights[k] = weights[k - 1] * static_cast<double>(k);
        if (!is_worker)
            metadata = budget->reserve(multiply(o.samples, 64) + multiply(o.degree + o.dimension + o.targets, 256) + 4096, budget);
    }
    virtual ~Backend() = default;
    virtual Array alloc(size_t size) {
        const size_t bytes = multiply(size, sizeof(double));
        budget->acquire(bytes);
        double* data = nullptr;
        try { data = new double[size]; } catch (...) { budget->release(bytes); throw; }
        return {data, size, std::shared_ptr<void>(data, [account = budget, bytes](void* p) {
            delete[] static_cast<double*>(p);
            account->release(bytes);
        })};
    }
    virtual void fill(const Array& a, double value) { std::fill_n(a.data, a.size, value); }
    virtual void copy(const double* from, double* to, size_t n) { if (n) std::copy_n(from, n, to); }
    virtual double dot(const double* a, const double* b, size_t n) {
        double sum = 0.0, err = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double val = a[i] * b[i], next = sum + val;
            err += std::abs(sum) >= std::abs(val) ? (sum - next) + val : (val - next) + sum;
            sum = next;
        }
        return finite(sum + err);
    }
    virtual double bound_dot(const double* a, const double* b, size_t n) {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        size_t i = 0;
        for (; i + 4 <= n; i += 4) { s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1]; s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3]; }
        double total = (s0 + s1) + (s2 + s3);
        for (; i < n; ++i) total += a[i] * b[i];
        return std::isfinite(total) ? total : std::numeric_limits<double>::infinity();
    }
    virtual double gram_dot(const double* a, const double* b, size_t n) {
        return options.tolerance >= 1e-10 && n <= 65536 ? bound_dot(a, b, n) : dot(a, b, n);
    }
    virtual void bound_dots_multi(const double* a, const double* const* bs, size_t k, size_t n, double* out) {
        for (size_t t = 0; t < k; ++t) out[t] = bound_dot(a, bs[t], n);
    }
    virtual void mul_arrays(const double* a, const double* b, double* out, size_t n) {
        for (size_t i = 0; i < n; ++i) out[i] = a[i] * b[i];
    }
    virtual void parallel_for(size_t count, const std::function<void(size_t, size_t)>& fn) { fn(0, count); }
    virtual double absolute_sum(const Array& values) {
        double total = 0.0;
        for (size_t i = 0; i < values.size; ++i) total += std::abs(values.data[i]);
        return finite(total);
    }
    virtual void axpy(double alpha, const double* a, double* b, size_t n) { for (size_t i = 0; i < n; ++i) b[i] += alpha * a[i]; }
    virtual void scale(double value, double* data, size_t n) { for (size_t i = 0; i < n; ++i) data[i] *= value; }
    virtual double center(double* data, size_t n, bool enabled) {
        if (!enabled || !n) return 0.0;
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) sum += data[i];
        const double mean = finite(sum / static_cast<double>(n));
        for (size_t i = 0; i < n; ++i) data[i] -= mean;
        return mean;
    }
    virtual void correlations(const std::vector<Column>& columns, const Array& v, std::vector<double>& out) {
        out.resize(columns.size());
        const double inv = 1.0 / static_cast<double>(v.size);
        for (size_t j = 0; j < columns.size(); ++j) out[j] = dot(columns[j].values.data, v.data, v.size) * inv;
    }
    virtual Channel channel(size_t a) {
        return {{increments.size ? increments.data + a * (options.length - 1) * options.samples : increments.data, 0, increments.owner}, 1};
    }
    virtual void prepare() = 0;
    virtual std::unique_ptr<FeatureSearch> make_search();
    virtual size_t search_degree() const { return options.degree; }
    virtual void moments(Node&) {}
    virtual void begin_query(const Array&) {}
    virtual double bound(const Probe&, const Array&, double) { return 0.0; }
    virtual void terminal_query(const Probe&, const Array&, double, const ActiveWords&, size_t, SearchResult&) {}
    virtual NodePtr terminal_child(const Probe&) { return {}; }
    virtual NodePtr child(const NodePtr&, size_t) { return {}; }
    virtual NodePtr prediction_child(const NodePtr&, size_t, bool) { return {}; }
    virtual Array response(size_t target) = 0;
    virtual void export_result(const Result&, const SigLassoOutput&) = 0;
    virtual bool parallel_search(const NodePtr&, const Array&, double, const ActiveWords&, size_t, SearchResult&) { return false; }
    virtual Word to_external_word(const Word& w) const { return w; }
    virtual Word to_internal_word(const Word& w) const { return w; }
    virtual bool has_channel_permutation() const { return false; }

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

inline SigLassoOutput allocate_output(const Backend& backend, const Result& result, SigLassoAllocator allocate, void* context) {
    SigLassoReport report{};
    auto& shape = report.shape;
    shape = {result.words.size(), 0, result.targets, result.stats};
    std::array<uint64_t, 170> by_degree;
    if (backend.options.report) {
        auto& metrics = report.metrics;
        metrics = backend.metrics;
        metrics.peak_host_bytes = backend.budget->host_peak();
        metrics.peak_device_bytes = backend.budget->device_peak();
        report.degree = backend.bounds.size();
        for (size_t j = 0; j < report.degree; ++j) {
            const auto& level = backend.bounds[j];
            by_degree[j] = level.total();
            metrics.group_checks += level.groups;
            metrics.singleton_checks += level.singletons;
            metrics.whole_checks += level.whole;
            metrics.bounds_pruned += level.pruned;
        }
        if (report.degree) report.checks_by_degree = by_degree.data();
        report.checks_per_search = backend.checks_per_search.data();
        report.certificates = backend.certificates.data();
        report.history_size = backend.history.size();
        report.history = backend.history.data();
    }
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
    const size_t device_bytes = backend.options.cuda ? multiply(scalars, backend.options.single_precision ? sizeof(float) : sizeof(double)) : 0;
    auto output_storage = backend.budget->reserve(backend.stats.output_bytes, backend.budget, device_bytes);
    result.stats = backend.stats;
    const auto output = allocate_output(backend, result, allocate, context);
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
        Backend::SearchPass pass(b_);
        prediction_path_.clear();
        SearchResult result;
        if (!b_.parallel_search(root_, residual, alpha, active, capacity, result))
            result = query_block(residual, alpha, active, capacity, 0, b_.options.dimension, 0);
        return result;
    }

    SearchResult query_block(const Array& residual, double alpha, const ActiveWords& active,
                             size_t capacity, size_t low, size_t high, size_t block) {
        return query_probe(residual, alpha, active, capacity, {root_, low, high, block});
    }

    SearchResult query_probe(const Array& residual, double alpha, const ActiveWords& active,
                             size_t capacity, Probe initial) {
        b_.begin_query(residual);
        SearchResult result;
        std::vector<Probe> stack;
        stack.reserve(64);
        stack.push_back(std::move(initial));
        while (!stack.empty()) {
            Probe task = std::move(stack.back());
            stack.pop_back();
            const size_t levels = b_.search_degree() - task.node->word.size();
            if (levels <= 2) {
                b_.terminal_query(task, residual, alpha, active, capacity, result);
                continue;
            }
            double threshold = capacity && result.candidates.size() == capacity
                ? std::max(alpha, result.candidates.front().score) : alpha;
            if (b_.shared_cutoff) {
                const double shared = b_.shared_cutoff->load(std::memory_order_relaxed);
                if (shared > threshold) threshold = shared;
            }
            const double estimate = b_.bound(task, residual, threshold) * (1. + 1e-10);
            const double bound = estimate >= 0 && std::isfinite(estimate) ? guard(estimate) : std::numeric_limits<double>::infinity();
            ++b_.stats.block_queries;
            if (b_.options.count_bounds) {
                auto& level = b_.bounds[task.node->word.size()];
                if (task.high - task.low == 1) ++level.singletons;
                else ++level.groups;
            }
            if (bound < threshold) {
                if (b_.options.count_bounds) ++b_.bounds[task.node->word.size()].pruned;
                result.omitted = std::max(result.omitted, bound);
                ++b_.stats.pruned;
                continue;
            }
            if (task.high - task.low > 1) {
                const size_t mid = task.low + (task.high - task.low) / 2;
                stack.push_back({task.node, mid, task.high, task.block + 2 * (mid - task.low)});
                stack.push_back({task.node, task.low, mid, task.block + 1});
                continue;
            }
            NodePtr node;
            if (levels == 3) node = b_.terminal_child(task);
            else {
                node = b_.child(task.node, task.low);
                b_.moments(*node);
            }
            ++b_.stats.cache_misses;
            ++b_.stats.constructed;
            ++b_.stats.evaluated;
            if ((!b_.highest_degree_only || node->word.size() == b_.options.degree) &&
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
            stack.push_back({std::move(node), 0, b_.options.dimension, 0});
        }
        std::sort(result.candidates.begin(), result.candidates.end(), better);
        return result;
    }
};

inline std::unique_ptr<FeatureSearch> Backend::make_search() { return std::make_unique<Search>(*this); }

Array null_residual(Backend&, size_t target);
Result fit(Backend&, const std::vector<double>& alphas, const std::vector<Word>& initial,
           FeatureSearch* prepared = nullptr, const Result* previous = nullptr);

inline SearchOptions parse_search_options(const SigLassoOptions* options, uint32_t flags,
                                          const uint64_t* letters, const uint64_t* offsets, uint64_t words, bool predict) {
    const bool exact_deg = !predict && (flags & 0x100u) != 0;
    if ((flags & ~(0x100u | SIG_LASSO_REPORT | SIG_LASSO_HISTORY | SIG_LASSO_COUNT_BOUNDS)) != 0 || (predict && flags != 0))
        throw std::invalid_argument("Invalid Lasso flags");
    if (!options || !options->samples || !options->length || !options->dimension || !options->targets || !options->degree || options->degree > 170)
        throw std::invalid_argument("Invalid Lasso dimensions or degree");
    if (words && (!letters || !offsets || offsets[0] != 0))
        throw std::invalid_argument("Invalid packed Lasso words");
    for (size_t j = 0; j < words; ++j) {
        if (offsets[j + 1] <= offsets[j] || offsets[j + 1] - offsets[j] > options->degree ||
            (exact_deg && offsets[j + 1] - offsets[j] != options->degree))
            throw std::invalid_argument("Invalid Lasso word length");
        for (size_t k = offsets[j]; k < offsets[j + 1]; ++k)
            if (letters[k] >= options->dimension) throw std::invalid_argument("Invalid Lasso word letter");
    }
    SearchOptions result(*options, predict);
    result.exact_degree = exact_deg;
    result.report = flags & SIG_LASSO_REPORT;
    result.history = flags & SIG_LASSO_HISTORY;
    result.count_bounds = flags & (SIG_LASSO_COUNT_BOUNDS | SIG_LASSO_HISTORY);
    if (!predict && !result.loss && !result.single_precision && result.dimension >= 2 && result.degree >= 2 && result.degree <= 8) {
        const size_t batch = ((result.degree == 2 || result.degree == 3) && result.dimension < 96) ? 5 : max_response_batch;
        result.response_batch_size = std::min<size_t>(batch, result.targets);
    }
    return result;
}

inline std::vector<Word> unpack_initial_words(const uint64_t* letters, const uint64_t* offsets, uint64_t words) {
    std::vector<Word> initial;
    initial.reserve(words);
    for (size_t j = 0; j < words; ++j) initial.emplace_back(letters + offsets[j], letters + offsets[j + 1]);
    return initial;
}

template<typename BackendType>
std::pair<double, size_t> compute_grid_scales(BackendType& backend, FeatureSearch& search, bool per_target, std::vector<double>& scales) {
    const auto& settings = backend.options;
    const size_t targets = settings.targets;
    scales.assign(targets, 1.0);
    std::vector<Array> null_res;
    null_res.reserve(targets);
    for (size_t t = 0; t < targets; ++t) null_res.push_back(null_residual(backend, t));
    std::vector<double> lbs(targets, 0.0);
    std::vector<size_t> lb_degs(targets, settings.exact_degree ? settings.degree : 1);
    backend.probe_max_lower_bounds(null_res, settings.exact_degree, lbs, lb_degs);
    std::vector<double> batch_scales = lbs;
    size_t batch_deg = settings.exact_degree ? settings.degree : 1, scale_degree = 1;
    double best_lb = 0.0, scale = 1.0;
    for (size_t t = 0; t < targets; ++t) if (lbs[t] > best_lb) { best_lb = lbs[t]; batch_deg = lb_degs[t]; }
    if (search.query_max_batch(null_res, per_target, batch_scales, batch_deg)) {
        double highest = 0.0;
        for (size_t t = 0; t < targets; ++t) if (batch_scales[t] > 0.0) { scales[t] = batch_scales[t]; highest = std::max(highest, batch_scales[t]); }
        if (highest > 0.0) { scale = highest; scale_degree = batch_deg; if (!per_target) std::fill(scales.begin(), scales.end(), scale); }
        return {scale, scale_degree};
    }
    double highest = 0.0;
    if (!per_target) {
        const double seed_max = *std::max_element(lbs.begin(), lbs.end());
        for (size_t t = 0; t < targets; ++t) {
            if (!backend.absolute_sum(null_res[t])) continue;
            const double seed = highest > 0.0 ? highest : (seed_max > 0.0 ? seed_max * (1.0 - 1e-5) : 0.0);
            const auto found = search.query(null_res[t], seed, {}, 1);
            if (!found.candidates.empty() && found.candidates.front().score > highest) {
                highest = found.candidates.front().score; scale_degree = found.candidates.front().word.size();
            }
        }
        if (highest > 0.0) { scale = highest; std::fill(scales.begin(), scales.end(), scale); }
        return {scale, scale_degree};
    }
    std::vector<std::pair<Array, double>> seen_cols;
    for (size_t t = 0; t < targets; ++t) {
        if (!backend.absolute_sum(null_res[t])) continue;
        double lb = lbs[t];
        for (const auto& [col, wgt] : seen_cols)
            lb = std::max(lb, std::abs(backend.dot(col.data, null_res[t].data, null_res[t].size)) / null_res[t].size * wgt);
        const auto found = search.query(null_res[t], lb > 0.0 ? lb * (1.0 - 1e-5) : 0.0, {}, 1);
        if (!found.candidates.empty() && found.candidates.front().score > 0.0) {
            const auto& top = found.candidates.front();
            scales[t] = top.score;
            if (top.values.owner) seen_cols.emplace_back(top.values, backend.column_scale(top.word.size()));
            if (top.score > highest) { highest = top.score; scale_degree = top.word.size(); }
        }
    }
    if (highest > 0.0) scale = highest;
    return {scale, scale_degree};
}

template<typename BackendType, typename T>
void fit_penalties_driver(const T* path, const T* y, const double* grid, size_t steps, uint32_t relative,
                          const std::vector<Word>& initial, SearchOptions settings,
                          SigLassoAllocator allocate, SigLassoGridVisitor visit, void* context) {
    auto budget = std::make_shared<Budget>(settings.memory_limit);
    std::unique_ptr<BackendType> backend;
    std::unique_ptr<FeatureSearch> search;
    Result previous;
    std::vector<double> penalties(settings.targets), scales(settings.targets, 1.0);
    double scale = 1.0;
    size_t scale_degree = 1;
    for (size_t j = 0; j < steps; ++j) {
        const auto started = Clock::now();
        if (backend) backend->reset_stats();
        for (;;) {
            try {
                if (!backend) {
                    backend = std::make_unique<BackendType>(settings, path, y, budget);
                    backend->prepare();
                    search = backend->make_search();
                    if (relative == 1 || relative == 2) { std::tie(scale, scale_degree) = compute_grid_scales(*backend, *search, relative == 2, scales); relative = 0; }
                    backend->stats.preparation_seconds = elapsed(backend->started);
                }
                backend->started = started;
                for (size_t t = 0; t < penalties.size(); ++t) {
                    penalties[t] = finite(grid[j * penalties.size() + t] * scales[t]);
                    if (penalties[t] == 0.0) throw std::underflow_error("Scaled Lasso penalty underflowed");
                }
                previous = fit(*backend, penalties, initial, search.get(), j ? &previous : nullptr);
                break;
            } catch (const BudgetExceeded&) {
                if (settings.response_batch_size <= 1 && settings.subtree_workers <= 1) throw;
                search.reset(); backend.reset();
                settings.response_batch_size = (settings.response_batch_size + 1) / 2;
                settings.subtree_workers = (settings.subtree_workers + 1) / 2;
            }
        }
        if (j + 1 == steps || (settings.memory_limit && budget->available() < budget->peak())) { search.reset(); backend->release_fit_workspace(); }
        if (export_result(*backend, previous, allocate, context, visit, j, scale, scale_degree)) {
            search.reset(); backend->release_fit_workspace(); break;
        }
        if (!search) backend.reset();
    }
}

template<typename BackendType, typename T, typename MakeOpts>
void run_working_set_fit(const T* path, const T* y, const double* alphas, const uint64_t* letters, const uint64_t* offsets,
                         uint64_t words, uint32_t flags, const SigLassoOptions* options, SigLassoAllocator allocate,
                         void* context, MakeOpts&& make_opts) {
    if (!path || !y || !alphas || !allocate) throw std::invalid_argument("Missing working-set input or output allocator");
    const auto settings = make_opts(options, flags, letters, offsets, words, false);
    if (!options->max_iter || !std::isfinite(options->tolerance) || options->tolerance <= 0 || options->loss > 3)
        throw std::invalid_argument("Invalid working-set size, loss or tolerance");
    for (size_t t = 0; t < options->targets; ++t)
        if (!std::isfinite(alphas[t]) || alphas[t] <= 0) throw std::invalid_argument("Expected a positive finite penalty");
    fit_penalties_driver<BackendType>(path, y, alphas, 1, 0, unpack_initial_words(letters, offsets, words), settings, allocate, nullptr, context);
}

template<typename BackendType, typename T, typename MakeOpts>
void run_working_set_grid(const T* path, const T* y, const double* grid, uint64_t steps, uint32_t relative,
                          const uint64_t* letters, const uint64_t* offsets, uint64_t words, uint32_t flags,
                          const SigLassoOptions* options, SigLassoAllocator allocate, SigLassoGridVisitor visit,
                          void* context, MakeOpts&& make_opts) {
    const auto settings = make_opts(options, flags, letters, offsets, words, false);
    if (!path || !y || !grid || !steps || !allocate || !visit || relative > 2 || options->loss > 3 ||
        !options->max_iter || !std::isfinite(options->tolerance) || options->tolerance <= 0)
        throw std::invalid_argument("Invalid Lasso penalty grid or fitting options");
    const size_t count = multiply(steps, options->targets);
    for (size_t j = 0; j < count; ++j)
        if (!std::isfinite(grid[j]) || grid[j] <= 0) throw std::invalid_argument("Expected positive finite penalties");
    fit_penalties_driver<BackendType>(path, y, grid, steps, relative, unpack_initial_words(letters, offsets, words), settings, allocate, visit, context);
}

} // namespace siglasso
