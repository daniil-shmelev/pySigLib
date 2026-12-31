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

#include "sig_lasso_core.h"
#include "sig_lasso_math.h"
#include <map>
#include <coroutine>

namespace siglasso {
namespace {
struct TargetFit {
    struct promise_type {
        Separation* request = nullptr;
        std::exception_ptr error;
        TargetFit get_return_object() { return TargetFit(std::coroutine_handle<promise_type>::from_promise(*this)); }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_void() noexcept {}
        void unhandled_exception() noexcept { error = std::current_exception(); }
    };
    std::coroutine_handle<promise_type> handle;
    explicit TargetFit(std::coroutine_handle<promise_type> h) : handle(h) {}
    TargetFit(TargetFit&& other) noexcept : handle(std::exchange(other.handle, {})) {}
    ~TargetFit() { if (handle) handle.destroy(); }
};
struct AwaitSeparation : Separation {
    bool await_ready() const noexcept { return false; }
    void await_suspend(std::coroutine_handle<TargetFit::promise_type> target) noexcept { target.promise().request = this; }
    SearchResult await_resume() { return std::move(found); }
};
struct Term {
    Column column;
    double beta, max_abs;
    size_t gram_index = SIZE_MAX;
    double gradient_correlation = 0.;
};

double null_prediction(const SearchOptions& o, const Array& y) {
    if (!o.intercept) {
        if (o.loss == 1) return .5;
        if (o.loss == 2) return 1.;
        return 0.;
    }
    if (o.loss != 3) {
        const double mean = finite(std::accumulate(y.data, y.data + y.size, 0.) / y.size);
        if (o.loss == 1 && (mean == 0. || mean == 1.))
            throw std::invalid_argument("Binary logistic loss has no finite intercept for a constant class");
        if (o.loss == 2 && mean == 0.)
            throw std::invalid_argument("Poisson loss has no finite intercept for all-zero counts");
        return mean;
    }
    auto ends = std::minmax_element(y.data, y.data + y.size);
    double lo = *ends.first, hi = *ends.second;
    for (;;) {
        const double mid = std::midpoint(lo, hi);
        if (mid == lo || mid == hi) return mid;
        double sum = 0.;
        for (size_t i = 0; i < y.size; ++i) sum += std::clamp(mid - y.data[i], -1., 1.);
        if (sum == 0.) return mid;
        if (sum < 0.) lo = mid;
        else hi = mid;
    }
}

struct Restricted {
    Backend& b;
    Array y, eta, gradient, residual;
    std::vector<Term> terms;
    double alpha, intercept = 0, value = 0, intercept_error = 0, active_error = 0;
    Array previous_gram;
    size_t previous_order = 0;
    bool packed_gram = false;
    std::vector<size_t> polish_ids;
    std::vector<std::pair<double, size_t>> polish_crossings;
    Array polish_mat, polish_dir, polish_chg;
    Array pn_gram, pn_corr, pn_before, pn_trial, pn_weighted, pn_huber_w;

    bool has_intercept() const { return b.options.intercept != 0; }

    Array get_scratch(Array& slot, size_t size) {
        if (b.options.memory_limit) return b.alloc(size);
        if (slot.size < size) slot = b.alloc(size);
        return slot;
    }

    void add(const Word& word, const Array& raw) {
        auto values = b.alloc(y.size);
        b.copy(raw.data, values.data, y.size);
        b.scale(b.column_scale(word.size()), values.data, y.size);
        const double mean = b.center(values.data, y.size, has_intercept());
        const double norm2 = finite(b.dot(values.data, values.data, y.size));
        if (norm2 > 0) add_column({word, values, mean, norm2, b.account(192 + 16 * word.size()), 0});
    }
    void add_column(const Column& column) {
        double max_abs = 0;
        if (b.options.loss == 1 || b.options.loss == 2)
            for (size_t i = 0; i < y.size; ++i)
                max_abs = std::max(max_abs, std::abs(column.values.data[i]));
        terms.push_back({column, 0, max_abs});
    }
    double update_gradient(const Array& curvature, bool objective) {
        double total = 0;
        const double inv = 1. / y.size;
        for (size_t i = 0; i < y.size; ++i) {
            const double z = eta.data[i], target = y.data[i], e = z - target;
            double g;
            switch (b.options.loss) {
            case 0:
                g = e;
                if (objective) total += .5 * e * e;
                break;
            case 1: {
                const double t = std::exp(-std::abs(z));
                g = target == 0 ? (z >= 0 ? 1. : t) / (1 + t) : -(z >= 0 ? t : 1.) / (1 + t);
                if (curvature.data) curvature.data[i] = t / ((1 + t) * (1 + t));
                if (objective) total += std::max(z, 0.) - target * z + std::log1p(t);
                break;
            }
            case 2: {
                const double mu = std::exp(z);
                g = mu - target;
                if (curvature.data) curvature.data[i] = mu;
                if (objective) total += mu - target * z;
                break;
            }
            default:
                g = std::clamp(e, -1., 1.);
                if (objective) total += g * (e - .5 * g);
                break;
            }
            gradient.data[i] = g * inv;
        }
        return total * inv;
    }
    double evaluate_objective() {
        double raw_intercept = intercept;
        for (const auto& t : terms) raw_intercept -= t.beta * t.column.mean;
        b.fill(eta, raw_intercept);
        double shift = 0., penalty = 0.;
        for (const auto& t : terms) {
            if (!t.beta) continue;
            shift += t.beta * t.column.mean;
            penalty += std::abs(t.beta);
            b.axpy(t.beta, t.column.values.data, eta.data, y.size);
        }
        for (size_t i = 0; i < y.size; ++i) eta.data[i] += shift;
        double total = 0.;
        const double inv = 1. / y.size;
        for (size_t i = 0; i < y.size; ++i) {
            const double z = eta.data[i], target = y.data[i], e = z - target;
            switch (b.options.loss) {
            case 0: total += .5 * e * e; break;
            case 1: total += std::max(z, 0.) - target * z + std::log1p(std::exp(-std::abs(z))); break;
            case 2: total += std::exp(z) - target * z; break;
            default: { const double g = std::clamp(e, -1., 1.); total += g * (e - .5 * g); break; }
            }
        }
        return finite(total * inv + alpha * penalty);
    }
    void refresh(bool rounded, const Array& curvature = {}) {
        double raw_intercept = intercept;
        for (const auto& t : terms)
            raw_intercept -= t.beta * t.column.mean;
        if (rounded) raw_intercept = static_cast<float>(raw_intercept);
        b.fill(eta, raw_intercept);
        double shift = 0, penalty = 0;
        for (auto& t : terms) {
            if (rounded) t.beta = static_cast<float>(t.beta);
            if (!t.beta) continue;
            shift += t.beta * t.column.mean;
            penalty += std::abs(t.beta);
            b.axpy(t.beta, t.column.values.data, eta.data, y.size);
        }
        for (size_t i = 0; i < y.size; ++i) eta.data[i] += shift;
        intercept = raw_intercept + shift;
        value = finite(update_gradient(curvature, true) + alpha * penalty);
        double sum = std::accumulate(gradient.data, gradient.data + y.size, 0.);
        intercept_error = has_intercept() ? std::abs(sum) : 0;
        active_error = 0;
        for (auto& t : terms) {
            const double c = b.dot(t.column.values.data, gradient.data, y.size);
            t.gradient_correlation = c;
            active_error =
                std::max(active_error, t.beta ? std::abs(c + std::copysign(alpha, t.beta)) : std::max(0., std::abs(c) - alpha));
        }
        for (size_t i = 0; i < y.size; ++i)
            residual.data[i] = -(gradient.data[i] - (has_intercept() ? sum / y.size : 0)) * y.size;
    }
    void coordinate(double& coef, const Column* column, double max_abs, const Array& curvature) {
        const double* x = column ? column->values.data : nullptr;
        const double penalty = column ? alpha : 0.;
        const double g = x ? b.dot(x, gradient.data, y.size) : std::accumulate(gradient.data, gradient.data + y.size, 0.);
        if (coef == 0 && std::abs(g) <= penalty) return;
        double h = x ? column->norm2 / y.size : 1.;
        if (curvature.data) {
            double sum = 0;
            for (size_t i = 0; i < y.size; ++i)
                sum += curvature.data[i] * (x ? x[i] * x[i] : 1.);
            h = finite(sum / y.size);
        }
        const double limit = curvature.data ? .75 / max_abs : std::numeric_limits<double>::infinity();
        double next;
        if (h > 0) {
            const double u = h * coef - g;
            next = std::copysign(std::max(0., std::abs(u) - penalty), u) / h;
        } else {
            next = std::abs(g) <= penalty ? 0. : coef - std::copysign(limit, g);
        }
        double delta = next - coef;
        if (std::abs(delta) > limit) {
            next = coef + std::copysign(limit, delta);
            delta = next - coef;
        }
        finite(delta);
        if (!delta) return;
        coef = next;
        if (b.options.loss == 0) {
            if (x) b.axpy(delta / y.size, x, gradient.data, y.size);
            else for (size_t i = 0; i < y.size; ++i) gradient.data[i] += delta / y.size;
        } else {
            if (x) b.axpy(delta, x, eta.data, y.size);
            else for (size_t i = 0; i < y.size; ++i) eta.data[i] += delta;
            update_gradient(curvature, false);
        }
    }
    void save_iterate(double* out) const {
        if (has_intercept()) *out++ = intercept;
        for (const auto& t : terms) *out++ = t.beta;
    }
    void restore_iterate(const double* in) {
        if (has_intercept()) intercept = *in++;
        for (auto& t : terms) t.beta = *in++;
    }
    // In the quadratic subproblem, each sign crossing increases the
    // one-dimensional penalty derivative by 2 alpha |d_i|.
    bool polish(const Array& gram, const Array& corr, size_t k) {
        const size_t offset = has_intercept();
        const size_t count = offset + std::count_if(terms.begin(), terms.end(), [](const Term& t) { return t.beta != 0; });
        if (!count || count > 512) return false;
        const size_t index_bytes = count * (sizeof(size_t) + sizeof(std::pair<double, size_t>));
        if (b.options.memory_limit && (count * count + count + k) * sizeof(double) + index_bytes > b.budget->available()) return false;
        auto index_memory = b.options.memory_limit ? b.account(index_bytes) : std::shared_ptr<void>{};
        polish_ids.clear();
        if (polish_ids.capacity() < count) polish_ids.reserve(count);
        if (offset) polish_ids.push_back(0);
        for (size_t j = offset; j < k; ++j) if (terms[j - offset].beta) polish_ids.push_back(j);
        auto matrix = get_scratch(polish_mat, count * count);
        auto direction = get_scratch(polish_dir, count);
        for (size_t i = 0; i < count; ++i) {
            const size_t row = polish_ids[i];
            direction.data[i] = -corr.data[row] - (row < offset ? 0. : std::copysign(alpha, terms[row - offset].beta));
            for (size_t j = i; j < count; ++j) matrix.data[i * count + j] = gram.data[row * k + polish_ids[j]];
        }
        if (!solve_positive_definite(matrix.data, direction.data, count)) return false;
        double step = 1.;
        size_t hit = count;
        polish_crossings.clear();
        double curvature = 0.;
        for (size_t i = 0; i < count; ++i) {
            const size_t j = polish_ids[i];
            const double penalty = i < offset ? 0. : std::copysign(alpha, terms[j - offset].beta);
            curvature -= direction.data[i] * (corr.data[j] + penalty);
            if (i < offset) continue;
            const double beta = terms[j - offset].beta, delta = direction.data[i];
            if (std::signbit(beta) != std::signbit(delta) && std::abs(delta) >= std::abs(beta))
                polish_crossings.emplace_back(-beta / delta, i);
        }
        if (!(curvature > 0.) || !std::isfinite(curvature)) return false;
        std::sort(polish_crossings.begin(), polish_crossings.end());
        for (const auto& [time, i] : polish_crossings) {
            if (step < time) break;
            step -= 2 * alpha * std::abs(direction.data[i]) / curvature;
            if (step <= time) { step = time; hit = i; break; }
        }
        auto change = get_scratch(polish_chg, k);
        std::fill_n(change.data, k, 0.);
        double linear = 0.;
        for (size_t i = 0; i < count; ++i) {
            const size_t j = polish_ids[i];
            const double beta = j < offset ? intercept : terms[j - offset].beta;
            const double next = i == hit ? 0. : beta + step * direction.data[i];
            const double delta = next - beta;
            direction.data[i] = delta;
            linear += delta * corr.data[j] + (j < offset ? 0. : alpha * (std::abs(next) - std::abs(beta)));
            const double* row = gram.data + j * k;
            double* chg = change.data;
            for (size_t m = 0; m < k; ++m) chg[m] += delta * row[m];
        }
        double quadratic = 0;
        for (size_t i = 0; i < count; ++i) quadratic += direction.data[i] * change.data[polish_ids[i]];
        const double difference = linear + .5 * quadratic;
        if (!std::isfinite(difference) || difference >= 0) return false;
        for (size_t i = 0; i < count; ++i) {
            double& beta = polish_ids[i] < offset ? intercept : terms[polish_ids[i] - offset].beta;
            beta += direction.data[i];
        }
        for (size_t m = 0; m < k; ++m) corr.data[m] += change.data[m];
        return true;
    }
    void remember_gram(const Array& gram, size_t k) {
        if (!b.options.accelerate_solver) return;
        const size_t offset = has_intercept();
        const size_t live = offset + std::count_if(terms.begin(), terms.end(), [](const Term& t) { return t.beta != 0.; });
        const size_t entries = multiply(live, live + 1) / 2;
        packed_gram = k >= 16 && entries <= b.budget->available() / sizeof(double);
        if (!packed_gram) {
            previous_gram = gram;
            previous_order = k;
            for (size_t j = offset; j < k; ++j) terms[j - offset].gram_index = j;
            return;
        }
        previous_order = live;
        previous_gram = b.alloc(entries);
        if (offset) previous_gram.data[0] = gram.data[0];
        size_t row = offset;
        for (size_t j = offset; j < k; ++j) {
            auto& term = terms[j - offset];
            term.gram_index = term.beta ? row : SIZE_MAX;
            if (!term.beta) continue;
            double* out = previous_gram.data + row * (row + 1) / 2;
            if (offset) *out++ = gram.data[j * k];
            for (size_t l = offset; l <= j; ++l)
                if (terms[l - offset].beta) *out++ = gram.data[j * k + l];
            ++row;
        }
    }
    size_t quadratic_sweeps(const Array& gram, const Array& corr, size_t k,
                            size_t limit, double feature_tol, double intercept_tol) {
        const size_t offset = has_intercept();
        if (offset) corr.data[0] = std::accumulate(gradient.data, gradient.data + y.size, 0.);
        for (size_t j = offset; j < k; ++j) corr.data[j] = terms[j - offset].gradient_correlation;
        double* c = corr.data;
        for (size_t sweep = 0; sweep < limit; ++sweep) {
            bool stable_signs = true;
            for (size_t j = 0; j < k; ++j) {
                double& coef = j < offset ? intercept : terms[j - offset].beta;
                const double penalty = j < offset ? 0. : alpha;
                if (coef == 0 && std::abs(c[j]) <= penalty) continue;
                const double h = gram.data[j * k + j];
                if (h == 0.) continue;
                const double u = h * coef - c[j];
                const double next = std::copysign(std::max(0., std::abs(u) - penalty), u) / h;
                const double delta = finite(next - coef);
                if (delta) {
                    stable_signs &= (next > 0.) == (coef > 0.) && (next < 0.) == (coef < 0.);
                    coef = next;
                    const double* row = gram.data + j * k;
                    for (size_t m = 0; m < k; ++m) c[m] += delta * row[m];
                }
            }
            if (b.options.accelerate_solver && ((stable_signs && sweep < 3) || sweep % 8 == 3))
                polish(gram, corr, k);
            bool done = !offset || std::abs(c[0]) <= intercept_tol;
            for (size_t j = offset; done && j < k; ++j) {
                const double coef = terms[j - offset].beta, g = c[j];
                done = (coef ? std::abs(g + std::copysign(alpha, coef)) : std::abs(g) - alpha) <= feature_tol;
            }
            if (done) return sweep + 1;
        }
        return limit;
    }
    bool covariance_sweeps(size_t k, double feature_tol, double intercept_tol) {
        auto gram = b.alloc(multiply(k, k));
        auto corr = b.alloc(k);
        const size_t offset = has_intercept();
        const double inv = 1. / y.size;
        const bool use_parallel = b.options.n_jobs > 1 && k >= 32 && y.size >= 256;
        auto fill_row = [&](size_t j) {
            const size_t row = j < offset ? 0 : terms[j - offset].gram_index;
            for (size_t l = 0; l <= j; ++l) {
                const size_t col = l < offset ? 0 : terms[l - offset].gram_index;
                double entry;
                if (previous_gram.owner && row < previous_order && col < previous_order) {
                    const size_t index = packed_gram ? row * (row + 1) / 2 + col : row * previous_order + col;
                    entry = previous_gram.data[index];
                } else if (l < offset)
                    entry = j < offset ? 1. : inv * std::accumulate(terms[j - offset].column.values.data,
                                                                    terms[j - offset].column.values.data + y.size, 0.);
                else if (j == l) entry = inv * terms[j - offset].column.norm2;
                else entry = inv * b.gram_dot(terms[j - offset].column.values.data, terms[l - offset].column.values.data, y.size);
                gram.data[j * k + l] = entry;
            }
        };
        if (use_parallel) {
            b.parallel_for(k, [&](size_t begin, size_t end) {
                for (size_t j = begin; j < end; ++j) fill_row(j);
            });
            for (size_t j = 0; j < k; ++j)
                for (size_t l = 0; l < j; ++l) gram.data[l * k + j] = gram.data[j * k + l];
        } else {
            for (size_t j = 0; j < k; ++j) {
                fill_row(j);
                for (size_t l = 0; l < j; ++l) gram.data[l * k + j] = gram.data[j * k + l];
            }
        }
        previous_gram = {};
        previous_order = 0;
        for (size_t sweep = 0; sweep < 250000;) {
            const auto count = quadratic_sweeps(gram, corr, k, std::min<size_t>(256, 250000 - sweep), feature_tol, intercept_tol);
            b.metrics.coordinate_sweeps += count;
            sweep += count;
            refresh(false);
            if (intercept_error <= intercept_tol && active_error <= feature_tol) {
                remember_gram(gram, k);
                return true;
            }
        }
        return false;
    }
    bool proximal_newton(size_t k, const Array& curvature, double feature_tol, double intercept_tol) {
        const size_t n = y.size, offset = has_intercept();
        if (k > 512 || k > n) return false;
        if (b.options.memory_limit && (k * k + 3 * k + 2 * n) > b.budget->available() / sizeof(double)) return false;
        auto gram = get_scratch(pn_gram, k * k);
        auto corr = get_scratch(pn_corr, k);
        auto before = get_scratch(pn_before, k);
        auto trial = get_scratch(pn_trial, k);
        auto weighted = get_scratch(pn_weighted, n);
        const double* w_ptr = curvature.data;
        Array huber_w;
        if (!w_ptr) {
            huber_w = get_scratch(pn_huber_w, n);
            for (size_t i = 0; i < n; ++i) huber_w.data[i] = double(std::abs(eta.data[i] - y.data[i]) < 1.);
            w_ptr = huber_w.data;
        }
        const double inv = 1. / n;
        for (size_t j = 0; j < k; ++j) {
            const double* x = j < offset ? nullptr : terms[j - offset].column.values.data;
            if (x) b.mul_arrays(w_ptr, x, weighted.data, n);
            else b.copy(w_ptr, weighted.data, n);
            for (size_t l = 0; l <= j; ++l) {
                const double sum = l < offset ? std::accumulate(weighted.data, weighted.data + n, 0.) :
                    b.gram_dot(weighted.data, terms[l - offset].column.values.data, n);
                gram.data[j * k + l] = gram.data[l * k + j] = sum * inv;
            }
            if (!(gram.data[j * k + j] > 0.) || !std::isfinite(gram.data[j * k + j])) return false;
        }
        save_iterate(before.data);
        const double old_value = value, old_error = std::max(active_error, intercept_error);
        const double inner_tol = std::max(feature_tol, .025 * old_error);
        const double tol_val = old_value + 8 * std::numeric_limits<double>::epsilon() * std::max(1., std::abs(old_value));
        try {
            b.metrics.coordinate_sweeps += quadratic_sweeps(gram, corr, k, 32, inner_tol, std::max(intercept_tol, inner_tol));
            save_iterate(trial.data);
            for (double step = 1.; step >= 1. / 128; step *= .5) {
                if (step < 1.) {
                    if (offset) intercept = std::lerp(before.data[0], trial.data[0], step);
                    for (size_t j = offset; j < k; ++j) terms[j - offset].beta = std::lerp(before.data[j], trial.data[j], step);
                }
                try {
                    const double trial_obj = evaluate_objective();
                    if (trial_obj < old_value) {
                        refresh(false, curvature);
                        return true;
                    }
                    if (trial_obj <= tol_val) {
                        refresh(false, curvature);
                        if (std::max(active_error, intercept_error) < .5 * old_error) return true;
                    }
                } catch (const NonfiniteError&) {}
            }
        } catch (const NonfiniteError&) {}
        restore_iterate(before.data);
        refresh(false, curvature);
        return false;
    }
    bool solve(double tau, double intercept_tol) {
        const auto curvature = b.options.loss == 1 || b.options.loss == 2 ? b.alloc(y.size) : Array{};
        const double fraction = b.options.single_precision ? .1 : .5;
        size_t newton_fails = 0;
        const bool allow_newton = b.options.accelerate_solver && b.options.loss != 0;
        refresh(false, curvature);
        for (size_t sweeps = 0;;) {
            if (intercept_error <= intercept_tol * fraction && active_error <= tau * fraction)
                return true;
            const size_t k = terms.size() + has_intercept();
            const bool switch_gram = sweeps >= (b.options.accelerate_solver ? 1u : 65u);
            if ((switch_gram || (previous_gram.owner && b.options.accelerate_solver)) && b.options.loss == 0 && k > 0 && k <= y.size &&
                k + 1 <= b.budget->available() / sizeof(double) / k) {
                return covariance_sweeps(k, tau * fraction, intercept_tol * fraction);
            }
            if (sweeps == 250000) return false;
            if (allow_newton && newton_fails < 3 && sweeps && sweeps < 128 && k >= 3) {
                if (proximal_newton(k, curvature, tau * fraction, intercept_tol * fraction)) {
                    ++b.metrics.newton_steps;
                    newton_fails = 0;
                    ++sweeps;
                    continue;
                }
                ++newton_fails;
            }
            const size_t count = sweeps ? std::min<size_t>(4, 250000 - sweeps) : 1;
            for (size_t pass = 0; pass < count; ++pass) {
                if (has_intercept()) coordinate(intercept, nullptr, 1., curvature);
                for (auto& t : terms) coordinate(t.beta, &t.column, t.max_abs, curvature);
            }
            sweeps += count;
            b.metrics.coordinate_sweeps += count;
            refresh(false, curvature);
        }
    }
    double initial_intercept() const {
        if (!has_intercept()) return 0;
        const double prediction = null_prediction(b.options, y);
        if (b.options.loss == 1) return std::log(prediction) - std::log1p(-prediction);
        if (b.options.loss == 2) return std::log(prediction);
        return prediction;
    }
};
} // namespace

Array null_residual(Backend& b, size_t target) {
    auto residual = b.response(target);
    const double prediction = null_prediction(b.options, residual);
    for (size_t i = 0; i < residual.size; ++i) {
        const double error = residual.data[i] - prediction;
        residual.data[i] = b.options.loss == 3 ? std::clamp(error, -1., 1.) : error;
    }
    return residual;
}

Result fit(Backend& b, const std::vector<double>& alphas, const std::vector<Word>& initial,
           FeatureSearch* prepared, const Result* previous) {
    const auto& o = b.options;
    if (o.loss > 3 || !o.samples || !o.length || !o.dimension || !o.degree)
        throw std::invalid_argument("Invalid working-set options");
    const size_t degree = o.degree;
    std::unique_ptr<FeatureSearch> owned_search;
    if (!prepared) {
        b.prepare();
        owned_search = b.make_search();
        b.stats.preparation_seconds = elapsed(b.started);
    }
    auto* search = prepared ? prepared : owned_search.get();
    b.stats.engine = 3;
    Result result;
    result.targets = o.targets;
    std::map<Word, Column, decltype(&word_less)> support(&word_less);
    struct SharedColumn {
        std::weak_ptr<void> data, metadata;
        double* values;
        double mean, norm2;
        std::shared_ptr<void> storage;
        Column acquire(const Word& word, size_t n) const {
            auto owner = data.lock();
            if (!owner) return {};
            return {word, {values, n, std::move(owner)}, mean, norm2, metadata.lock(), 0};
        }
    };
    std::map<Word, SharedColumn, decltype(&word_less)> live(&word_less);
    const bool share = search->response_batch() > 1;
    const bool share_initial = share && !o.memory_limit && !previous && !initial.empty();
    const bool permuted = b.has_channel_permutation();
    std::vector<Column> initial_columns;
    auto initial_metadata = share_initial ? b.account(multiply(initial.size(), 192 + 16 * degree)) : nullptr;
    std::vector<std::vector<std::pair<Word, double>>> coefs(o.targets);
    result.kkt.resize(o.targets); result.gaps.resize(o.targets); result.intercepts.resize(o.targets);
    result.objectives.resize(o.targets); result.converged.resize(o.targets); result.iterations.resize(o.targets);
    auto fit_target = [&](size_t target) -> TargetFit {
        const auto failures = b.stats.numerical_failures;
        Restricted s{b, b.response(target), b.alloc(o.samples), b.alloc(o.samples), b.alloc(o.samples), {}, alphas[target]};
        const double certificate_tol = std::min(o.tolerance, 1e-4 * s.alpha);
        const double tau = share ? std::min(certificate_tol, 1e-6 * s.alpha) : certificate_tol;
        if (previous) {
            s.intercept = previous->intercepts[target];
            for (size_t j = 0; j < previous->words.size(); ++j) {
                const double beta = previous->coefficients[j * o.targets + target];
                if (!beta) continue;
                auto column = previous->selected_columns[j];
                if (permuted) column.word = b.to_internal_word(column.word);
                s.add_column(column);
                s.terms.back().beta = beta;
                s.intercept += beta * column.mean;
            }
        } else {
            s.intercept = s.initial_intercept();
            if (share_initial && target) {
                for (const auto& column : initial_columns) s.add_column(column);
            } else {
                for (const auto& ext_w : initial) {
                    const Word w = permuted ? b.to_internal_word(ext_w) : ext_w;
                    s.add(w, search->selected(w, !share_initial)->values);
                }
                if (share_initial) for (const auto& term : s.terms) initial_columns.push_back(term.column);
            }
        }
        uint64_t updates = 0;
        constexpr size_t admission_limit = 16;
        const size_t candidate_bytes = multiply(o.samples, sizeof(double)) + 256 + 32 * degree;
        size_t pool_capacity = std::min<size_t>(256, b.budget->available() / candidate_bytes / 4);
        if (degree == 1) pool_capacity = std::min<size_t>(pool_capacity, std::max<size_t>(admission_limit, o.dimension));
        if (share && o.dimension < 24) pool_capacity = std::min<size_t>(pool_capacity, degree == 2 ? 96 : 160);
        if (pool_capacity < admission_limit) pool_capacity = 0;
        std::vector<Candidate> pool;
        auto pool_metadata = pool_capacity ? b.account(multiply(pool_capacity, 256 + 32 * degree)) : std::shared_ptr<void>{};
        bool converged = false;
        double inactive = 0, raw_inactive = 0;
        for (;;) {
            auto& metrics = b.metrics;
            const auto sweep_start = metrics.coordinate_sweeps;
            const auto check_start = b.checks;
            if (o.history) b.budget->begin_phase();
            auto start = Clock::now();
            const double inner_tol = updates >= o.max_iter ? certificate_tol : tau;
            bool solved = s.solve(inner_tol, std::max(o.tolerance, inner_tol));
            const double solve_seconds = elapsed(start);
            b.stats.solve_seconds += solve_seconds;
            if (o.history) b.budget->end_phase(metrics.peak_working_set_bytes);
            size_t before = s.terms.size();
            const auto sweeps = metrics.coordinate_sweeps - sweep_start;
            ++metrics.restricted_solves;
            metrics.max_coordinate_sweeps = std::max(metrics.max_coordinate_sweeps, sweeps);
            metrics.peak_working_set_size = std::max<uint64_t>(metrics.peak_working_set_size, before);
            std::erase_if(s.terms, [](const Term& t) { return !t.beta; });
            b.stats.drops += before - s.terms.size();
            ActiveWords active;
            active.reserve(s.terms.size());
            for (const auto& t : s.terms) active.insert(t.column.word);
            bool last = !solved || updates >= o.max_iter;
            start = Clock::now();
            SearchResult found;
            double separation_seconds = 0.;
            if (pool_capacity && !last && !pool.empty()) {
                std::vector<Column> columns;
                columns.reserve(pool.size());
                for (const auto& c : pool) columns.push_back({{}, c.values, 0, 0});
                std::vector<double> scores;
                b.correlations(columns, s.residual, scores);
                for (size_t idx = 0; idx < pool.size(); ++idx) {
                    auto& c = pool[idx];
                    c.score = finite(std::abs(scores[idx]) * b.column_scale(c.word.size()));
                    if (!active.count(c.word) && c.score > s.alpha + tau * .9) found.candidates.push_back(c);
                }
                std::sort(found.candidates.begin(), found.candidates.end(), better);
            }
            if (found.candidates.empty() && !last && pool_capacity && !support.empty()) {
                for (const auto& [word, column] : support) {
                    if (active.count(word)) continue;
                    const double score = std::abs(b.dot(column.values.data, s.residual.data, o.samples)) / o.samples;
                    if (score > s.alpha + tau * .9)
                        shortlist(found.candidates, admission_limit, word, score, [] { return Array{}; });
                }
                std::sort(found.candidates.begin(), found.candidates.end(), better);
            }
            if (share && found.candidates.empty() && !last && pool_capacity) {
                for (auto it = live.begin(); it != live.end();) {
                    const auto& [word, entry] = *it;
                    if (entry.data.expired()) { it = live.erase(it); continue; }
                    ++it;
                    if (active.count(word) || support.count(word)) continue;
                    const double score = std::abs(b.dot(entry.values, s.residual.data, o.samples)) / o.samples;
                    if (score > s.alpha + tau * .9)
                        shortlist(found.candidates, admission_limit, word, score, [] { return Array{}; });
                }
                std::sort(found.candidates.begin(), found.candidates.end(), better);
            }
            if (found.candidates.empty()) {
                pool.clear();
                AwaitSeparation request{{s.residual, s.alpha, s.alpha + tau * .9, active, pool_capacity ? pool_capacity : admission_limit, {}}};
                request.allow_lower_degree = !last;
                const double local_seconds = elapsed(start);
                found = co_await request;
                separation_seconds = local_seconds + request.seconds;
                start = Clock::now();
                if (pool_capacity) pool = found.candidates;
            }
            double query_seconds = separation_seconds + elapsed(start);
            const auto record_iteration = [&](double seconds) {
                if (o.history)
                    b.history.push_back({target, updates, before, s.terms.size(), sweeps, b.checks - check_start,
                                         s.value, solve_seconds, seconds});
            };
            if (last || found.candidates.empty()) {
                if (o.single_precision) {
                    s.refresh(true);
                    found = search->query(s.residual, s.alpha + tau * .9, active, admission_limit);
                }
                inactive = found.omitted;
                for (auto& c : found.candidates)
                    inactive = std::max(inactive, guard(c.score));
                if (!std::isfinite(inactive))
                    inactive = search->query(s.residual, s.alpha + tau * .9, active, 0).omitted;
                raw_inactive = inactive;
                if (o.intercept && s.intercept_error > 0)
                    raw_inactive += s.intercept_error;
                if (o.intercept && s.intercept_error > 0 && raw_inactive > s.alpha + tau) {
                    auto raw = b.alloc(o.samples);
                    for (size_t i = 0; i < o.samples; ++i)
                        raw.data[i] = -s.gradient.data[i] * o.samples;
                    raw_inactive = search->query(raw, s.alpha + tau * .9, active, 0).omitted;
                }
                const double sum = std::accumulate(s.gradient.data, s.gradient.data + o.samples, 0.);
                for (const auto& t : s.terms) {
                    const double corr = t.gradient_correlation + t.column.mean * sum;
                    s.active_error = std::max(s.active_error, t.beta ? std::abs(corr + std::copysign(s.alpha, t.beta))
                                                                     : std::max(0., std::abs(corr) - s.alpha));
                }
                converged = solved && (share || b.stats.numerical_failures == failures) &&
                            s.intercept_error <= o.tolerance && s.active_error <= certificate_tol && raw_inactive <= s.alpha + certificate_tol;
                if (!solved) ++b.stats.numerical_failures;
                const double certification_seconds = separation_seconds + elapsed(start);
                b.stats.certification_seconds += certification_seconds;
                ++b.stats.certificate_passes;
                if (o.report) {
                    const auto reason = converged ? SigLassoStop::converged :
                        !solved ? SigLassoStop::restricted_solve_failed :
                        updates >= o.max_iter ? SigLassoStop::max_iter : SigLassoStop::certificate_failed;
                    b.certificates[target] = {s.intercept_error, s.active_error, std::max(0., raw_inactive - s.alpha), reason};
                }
                record_iteration(certification_seconds);
                break;
            }
            b.stats.search_seconds += query_seconds;
            record_iteration(query_seconds);
            start = Clock::now();
            const size_t count = std::min(admission_limit, found.candidates.size());
            for (size_t j = 0; j < count; ++j) {
                auto& c = found.candidates[j];
                const auto known = support.find(c.word);
                if (known != support.end()) s.add_column(known->second);
                else {
                    const auto it = live.find(c.word);
                    Column shared = it == live.end() ? Column{} : it->second.acquire(c.word, o.samples);
                    if (shared.values.owner) s.add_column(shared);
                    else {
                        const size_t before_add = s.terms.size();
                        s.add(c.word, c.values.owner ? c.values : search->selected(c.word, false)->values);
                        if (share && before_add < s.terms.size()) {
                            const auto& col = s.terms.back().column;
                            auto& entry = live[c.word];
                            if (!entry.storage) entry.storage = b.account(sizeof(SharedColumn) + 96 + c.word.size() * sizeof(uint64_t));
                            entry = {col.values.owner, col.metadata, col.values.data, col.mean, col.norm2, std::move(entry.storage)};
                        }
                    }
                }
                ++b.stats.activations;
            }
            ++updates;
            b.stats.insertion_seconds += elapsed(start);
        }
        result.storage.push_back(b.account(multiply(s.terms.size(), 256 + 32 * degree)));
        coefs[target].reserve(s.terms.size());
        double intercept = s.intercept, max_score = inactive;
        for (auto& t : s.terms) {
            if (!t.beta) continue;
            intercept -= t.beta * t.column.mean;
            coefs[target].emplace_back(t.column.word, t.beta);
            support.try_emplace(t.column.word, t.column);
            max_score = std::max(max_score, guard(std::abs(b.dot(t.column.values.data, s.residual.data, o.samples)) / o.samples));
        }
        result.kkt[target] = std::max({s.intercept_error, s.active_error, raw_inactive - s.alpha, 0.});
        double gap = 0;
        if (o.loss == 0) {
            double scale = 1. / o.samples;
            if (max_score > s.alpha) scale *= s.alpha / max_score;
            double dual = 0;
            for (size_t i = 0; i < o.samples; ++i) {
                double theta = s.residual.data[i] * scale;
                dual += theta * (s.y.data[i] - .5 * o.samples * theta);
            }
            gap = guard(std::max(0., s.value - dual));
        }
        result.gaps[target] = gap;
        result.intercepts[target] = intercept;
        result.objectives[target] = s.value;
        result.converged[target] = converged;
        result.iterations[target] = updates;
    };
    const size_t batch = search->response_batch();
    for (size_t first = 0; first < o.targets; first += batch) {
        std::vector<TargetFit> fits;
        for (size_t t = first; t < std::min<size_t>(o.targets, first + batch); ++t) fits.push_back(fit_target(t));
        std::vector<bool> held(fits.size(), false);
        for (;;) {
            std::vector<Separation*> pending;
            std::vector<size_t> pending_idx;
            for (size_t idx = 0; idx < fits.size(); ++idx) {
                auto& fit = fits[idx];
                if (fit.handle.done() || held[idx]) continue;
                fit.handle.resume();
                if (fit.handle.promise().error) std::rethrow_exception(fit.handle.promise().error);
                if (!fit.handle.done()) {
                    pending.push_back(fit.handle.promise().request);
                    pending_idx.push_back(idx);
                }
            }
            const bool any_held = std::any_of(held.begin(), held.end(), [](bool h) { return h; });
            if (pending.empty() && !any_held) break;
            if (pending.empty() || !search->lower_degree_active() ||
                std::any_of(pending.begin(), pending.end(), [](const auto* q) { return !q->allow_lower_degree; })) {
                if (any_held) {
                    for (size_t idx = 0; idx < fits.size(); ++idx) if (held[idx]) {
                        held[idx] = false;
                        pending.push_back(fits[idx].handle.promise().request);
                    }
                }
                const auto start = Clock::now();
                search->flush_lower_degree(pending);
                const double seconds = elapsed(start) / pending.size();
                for (auto* request : pending) request->seconds += seconds;
                continue;
            }
            const auto start = Clock::now();
            search->query_batch(pending);
            const double seconds = elapsed(start) / pending.size();
            size_t n_deferred = 0;
            for (size_t k = 0; k < pending.size(); ++k) {
                pending[k]->seconds += seconds;
                if (pending[k]->deferred_lower) {
                    held[pending_idx[k]] = true;
                    ++n_deferred;
                }
            }
            if (n_deferred == pending.size()) {
                std::vector<Separation*> all_waiting;
                for (size_t idx = 0; idx < fits.size(); ++idx) if (held[idx]) {
                    held[idx] = false;
                    all_waiting.push_back(fits[idx].handle.promise().request);
                }
                const auto start2 = Clock::now();
                search->flush_lower_degree(all_waiting);
                const double seconds2 = elapsed(start2) / all_waiting.size();
                for (auto* request : all_waiting) request->seconds += seconds2;
            }
        }
    }
    owned_search.reset();
    if (permuted) {
        decltype(support) restored(&word_less);
        while (!support.empty()) {
            auto entry = support.extract(support.begin());
            entry.key() = b.to_external_word(entry.key());
            entry.mapped().word = entry.key();
            restored.insert(std::move(entry));
        }
        support.swap(restored);
        for (auto& target : coefs)
            for (auto& term : target) term.first = b.to_external_word(term.first);
    }
    std::map<Word, size_t, decltype(&word_less)> index(&word_less);
    for (auto& [w, col] : support) {
        index.emplace(w, result.words.size());
        result.words.push_back(w);
        result.selected_columns.push_back(std::move(col));
    }
    const size_t coefficients = multiply(index.size(), o.targets);
    result.storage.push_back(b.account(multiply(coefficients, sizeof(double))));
    result.coefficients.resize(coefficients);
    for (size_t t = 0; t < o.targets; ++t)
        for (auto& [w, beta] : coefs[t])
            result.coefficients[index.at(w) * o.targets + t] = beta;
    b.stats.columns = index.size();
    return result;
}
} // namespace siglasso
