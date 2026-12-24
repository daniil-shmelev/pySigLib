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
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "prefix_suffix/cp_prefix_suffix_impl.cpp"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "cpsig.h"
#include "prefix_suffix/cp_prefix_suffix_detail.h"
#include "signature/cp_sig_combine.h"
#include "signature/cp_signature_horner_step.h"
#include "common/cp_path_transforms.h"
#include "prefix_suffix/cp_prefix_suffix_gemm.h"
#include "prefix_suffix.h"
#include "prefix_suffix_legendre.h"
#include <cmath>
#include <atomic>
#include <bit>
#include <climits>
#include <optional>
#include <variant>
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/parallel_for.h>

HWY_BEFORE_NAMESPACE();
namespace cpsig {
namespace HWY_NAMESPACE {
using namespace prefix_suffix;
namespace {
constexpr uint64_t parallel_threshold = 262144;

struct CpuPlan {
    uint64_t n, plen, qlen, maxp, rows, psize, qsize, count, workspace_count, powers;
    CpuPlan(const Layout& l, uint64_t segments, int jobs, uint64_t itemsize)
        : n(segments) {
        plen = l.offset[l.prefix_degree + 1]; qlen = l.offset[l.scan_degree + 1];
        maxp = l.power[l.left_degree(l.m)];
        const uint64_t maxq = l.power[l.right_degree(l.m)];
        const uint64_t factor_bytes = option("PYSIGLIB_PS_FACTOR_BYTES", 64ULL << 20);
        rows = std::max<uint64_t>(1, std::min(mul(n, l.left_degree(l.m)),
            factor_bytes / mul(add(maxp, maxq), itemsize)));
        psize = mul(add(n, 1), plen); qsize = mul(add(n, 1), qlen);
        powers = l.offset[l.left_degree(l.m) + 1];
        count = add(add(psize, qsize), add(mul(n, l.d), mul(rows, add(maxp, maxq))));
        workspace_count = add(count, add(add(qlen, l.power[l.scan_degree]), mul(jobs, powers)));
    }
};

template<typename F> void parallel_range(uint64_t count, int jobs, F work) {
    if (jobs == 1 || count < 2) work(0, count);
    else {
        const uint64_t owners = std::min<uint64_t>(count, jobs), chunk = count / owners, remainder = count % owners;
        oneapi::tbb::parallel_for(oneapi::tbb::blocked_range<uint64_t>(0, owners, 1), [&](const auto& range) {
            for (uint64_t i = range.begin(); i < range.end(); ++i) {
                const uint64_t first = i * chunk + std::min(i, remainder);
                work(first, first + chunk + (i < remainder));
            }
        });
    }
}

int available_threads(int requested) {
    using oneapi::tbb::global_control;
    return static_cast<int>(std::min<size_t>({static_cast<size_t>(requested),
        static_cast<size_t>(oneapi::tbb::this_task_arena::max_concurrency()),
        global_control::active_value(global_control::max_allowed_parallelism)}));
}

template<typename T> struct PathBuffer {
    std::unique_ptr<T[]> data;
    uint64_t capacity = 0;
};

thread_local std::variant<std::monostate, PathBuffer<float>, PathBuffer<double>> path_workspace;

template<typename T, typename Work>
void for_paths(uint64_t batch, int jobs, uint64_t elements, const char* name, Work work, bool balance = true) {
    const uint64_t bytes = mul(elements, sizeof(T));
    const uint64_t budget = option("PYSIGLIB_PS_WORKSPACE_BYTES", 2ULL << 30);
    if (bytes > budget) throw std::runtime_error(std::string(name) + " requires " + std::to_string(bytes)
        + " workspace bytes for one path; configured limit is " + std::to_string(budget));
    const uint64_t owners = std::min({batch, uint64_t(jobs), bytes ? budget / bytes : uint64_t(jobs)});
    const uint64_t cache_limit = std::min<uint64_t>(128ULL << 20, budget);
    const bool reuse = bytes && bytes <= cache_limit / owners;
    PathBuffer<T> pooled;
    // Borrow the buffer for the whole call. A nested TBB call gets its own storage.
    if (auto* saved = std::get_if<PathBuffer<T>>(&path_workspace); reuse && saved)
        pooled = std::move(*saved);
    path_workspace.emplace<std::monostate>();
    if (reuse && (pooled.capacity < owners * elements || pooled.capacity > cache_limit / sizeof(T))) {
        pooled.data.reset();
        pooled.capacity = owners * elements;
        try { pooled.data.reset(new T[pooled.capacity]); }
        catch (const std::bad_alloc&) { throw std::runtime_error(std::string(name) + " requires "
            + std::to_string(pooled.capacity * sizeof(T)) + " workspace bytes for the batch"); }
    }
    std::atomic<uint64_t> next{owners};
    get_tbb_arena(jobs).execute([&] { parallel_range(owners, jobs, [&](uint64_t first, uint64_t end) {
        std::unique_ptr<T[]> storage;
        try { if (!reuse) storage.reset(new T[elements]); }
        catch (const std::bad_alloc&) { throw std::runtime_error(std::string(name) + " requires "
            + std::to_string(bytes) + " workspace bytes for one path-processing task"); }
        T* memory = reuse ? pooled.data.get() + first * elements : storage.get();
        if (!balance) {
            const auto cut = [batch, owners](uint64_t t) { return (batch / owners) * t + (batch % owners) * t / owners; };
            const uint64_t stop = cut(end);
            for (uint64_t i = cut(first); i < stop; ++i) work(i, memory);
            return;
        }
        for (uint64_t owner = first; owner < end; ++owner) {
            work(owner, memory);
            if (batch > owners)
                for (uint64_t i = next.fetch_add(1, std::memory_order_relaxed); i < batch;
                    i = next.fetch_add(1, std::memory_order_relaxed))
                    work(i, memory);
        }
    }); });
    if (reuse) path_workspace = std::move(pooled);
}

template<typename T> struct CpuMatrices {
    int jobs;
    void gemm(Matrix<T> a, Matrix<T> b, Matrix<T> c, bool first) const {
        constexpr uint64_t grain = 16;
        const uint64_t row_block = jobs == 1 ? a.rows
            : std::max(grain, ((a.rows + jobs - 1) / jobs + grain - 1) / grain * grain);
        const uint64_t blocks = (a.rows + row_block - 1) / row_block;
        parallel_range(blocks, jobs, [&](uint64_t begin, uint64_t end) {
            for (uint64_t block = begin; block < end; ++block) {
                const uint64_t i = block * row_block, nr = std::min(row_block, a.rows - i);
                factor_gemm(Matrix<T>{a.data + i * a.rs, nr, a.cols, a.rs, a.cs}, b,
                    Matrix<T>{c.data + i * c.rs, nr, c.cols, c.rs, 1}, first);
            }
        });
    }
};

#include "prefix_suffix/cp_prefix_suffix_correction.h"
#include "prefix_suffix/cp_prefix_suffix_midpoint.h"
#include "prefix_suffix/cp_prefix_suffix_legendre.h"

template<typename T>
void prefix_scan(const Path<T>& path, uint64_t n, uint64_t d, const Layout& l, uint64_t plen,
    T* increments, T* prefixes, T* state, T* work) {
    std::fill_n(state, l.offset[l.scan_degree + 1], T(0)); state[0] = 1;
    for (uint64_t i = 0; i < n; ++i) {
        const auto current = path[i], following = path[i + 1];
        T* v = increments + i * d;
        for (uint64_t channel = 0; channel < d; ++channel) v[channel] = following[channel] - current[channel];
        std::copy_n(state, plen, prefixes + i * plen);
        if (l.prefix_degree)
            signature_horner_step_(state, v, d, l.prefix_degree, l.offset.data(), work);
    }
    std::copy_n(state, plen, prefixes + n * plen);
}

template<typename T>
void suffix_scan(uint64_t n, const Layout& l, uint64_t qlen, const T* increments,
    T* suffixes, T* state, T* work) {
    std::fill_n(state, qlen, T(0)); state[0] = 1;
    for (uint64_t i = n; i-- > 0;) {
        std::copy_n(state, qlen, suffixes + (i + 1) * qlen);
        cpu_detail::prepend(state, increments + i * l.d, l, work);
    }
    std::copy_n(state, qlen, suffixes);
}

template<typename T>
void one_path(const T* input, T* output, uint64_t dimension, uint64_t length, bool time_aug,
    bool lead_lag, T end_time, bool scalar, int jobs, const Layout& l, const CpuPlan& plan, T* storage) {
    Path<T> path(input, dimension, length, time_aug, lead_lag, end_time);
    const uint64_t n = plan.n, plen = plan.plen, qlen = plan.qlen, maxp = plan.maxp;
    const uint64_t row_count = plan.rows, psize = plan.psize, qsize = plan.qsize;
    const uint64_t count = plan.count;
    T* prefixes = storage; T* suffixes = prefixes + psize; T* increments = suffixes + qsize;
    T* left = increments + n * l.d; T* right = left + row_count * maxp;
    T* state = storage + count;
    T* work = state + qlen;
    T* factor_work = work + l.power[l.scan_degree];
    if (l.scan_degree == 1) {
        const auto first = path[0], last = path[n];
        for (uint64_t i = 0; i <= n; ++i) {
            const auto current = path[i];
            const auto following = path[i < n ? i + 1 : i];
            prefixes[i * plen] = suffixes[i * qlen] = 1;
            for (uint64_t x = 0; x < l.d; ++x) {
                if (plen > 1) prefixes[i * plen + 1 + x] = current[x] - first[x];
                suffixes[i * qlen + 1 + x] = last[x] - current[x];
                if (i < n) increments[i * l.d + x] = following[x] - current[x];
            }
        }
        if (scalar) output[0] = 1;
        for (uint64_t x = 0; x < l.d; ++x) output[(scalar ? 1 : 0) + x] = last[x] - first[x];
    } else {
        prefix_scan(path, n, l.d, l, plen, increments, prefixes, state, work);
        suffix_scan(n, l, qlen, increments, suffixes, state, work);
        std::copy(state + !scalar, state + qlen, output);
    }
    CpuMatrices<T> matrices{jobs};
    for (uint64_t k = l.scan_degree + 1; k <= l.m; ++k) {
        const uint64_t a = l.left_degree(k), b = l.right_degree(k), p = l.power[a], q = l.power[b], total = mul(n, a);
        for (uint64_t base = 0; base < total; base += row_count) {
            const uint64_t count_rows = std::min(row_count, total - base);
            parallel_range(jobs, jobs, [&](uint64_t first_owner, uint64_t end_owner) {
                for (uint64_t owner = first_owner; owner < end_owner; ++owner) {
                    const uint64_t first = count_rows * owner / jobs, end = count_rows * (owner + 1) / jobs;
                    T* powers = factor_work + owner * plan.powers;
                    uint64_t previous_segment = n;
                    for (uint64_t t = first; t < end; ++t) {
                        const uint64_t i = (base + t) / a, j = (base + t) % a;
                        const T* v = increments + i * l.d;
                        if (i != previous_segment) {
                            cpu_detail::tensor_powers(v, powers, a, l);
                            previous_segment = i;
                        }
                        const uint64_t tail = l.power[j + 1];
                        const T* prefix = prefixes + i * plen + l.offset[a - 1 - j];
                        for (uint64_t x = 0; x < l.power[a - 1 - j]; ++x)
                            vec_mult_assign(left + t * p + x * tail, powers + l.offset[j + 1], prefix[x], tail);
                        cpu_detail::right_factor(right + t * q, suffixes + (i + 1) * qlen, v, j, b, l);
                    }
                }
            });
            T* result = output + l.offset[k] - !scalar;
            matrices.gemm({left, p, count_rows, 1, p}, {right, count_rows, q, q, 1},
                {result, p, q, q, 1}, base == 0);
        }
    }
}

struct CpuReversalPlan {
    uint64_t block, qlen, temporary, rows, maxp, maxq, count;
    CpuReversalPlan(const Layout& l, uint64_t n, uint64_t requested, int jobs, uint64_t itemsize) {
        block = std::min(n, requested);
        qlen = l.offset[l.scan_degree + 1];
        temporary = l.offset[std::max(l.scan_degree, l.left_degree(l.m)) + 1];
        maxp = l.power[l.left_degree(l.m)]; maxq = l.power[l.right_degree(l.m)];
        const uint64_t factor_row = mul(l.left_degree(l.m), add(maxp, maxq));
        block = std::min(block, std::max<uint64_t>(1, option("PYSIGLIB_PS_FACTOR_BYTES", 64ULL << 20) / mul(factor_row, itemsize)));
        rows = mul(block, l.left_degree(l.m));
        count = add(mul(add(mul(3, block), 3), qlen), mul(add(mul(2, block), 1), l.d));
        count = add(count, add(mul(rows, add(maxp, maxq)), mul(mul(4, temporary), jobs)));
    }
};

template<typename T>
void backprop_reversal_path(const T* input, const T* final, const T* deriv, T* out, uint64_t dimension, uint64_t length,
    bool time_aug, bool lead_lag, T end_time, uint64_t n, bool scalar, int jobs, const Layout& l, const CpuReversalPlan& plan,
    T* memory) {
    const uint64_t h = l.scan_degree, qlen = plan.qlen, block = plan.block;
    T* prefixes = memory; T* suffixes = prefixes + block * qlen;
    T* sources = suffixes + block * qlen; T* inc = sources + block * qlen;
    T* dinc = inc + block * l.d; T* negative = dinc + block * l.d;
    T* prefix = negative + l.d; T* suffix = prefix + qlen; T* adjoint = suffix + qlen;
    T* left = adjoint + qlen; T* right = left + plan.rows * plan.maxp;
    T* temporary = right + plan.rows * plan.maxq;
    Path<T> path(input, dimension, length, time_aug, lead_lag, end_time);
    std::fill_n(out, length * dimension, T(0));
    CpuMatrices<T> matrices{jobs};
    for (bool reverse : {true, false}) {
        const bool prefix_output = l.prefix_degree == h;
        const uint64_t qdegree = prefix_output ? l.right_degree(l.m) : h;
        const uint64_t pwords = l.offset[l.prefix_degree + 1], qwords = l.offset[qdegree + 1];
        const uint64_t active = reverse ? pwords : qwords;
        std::fill_n(prefix, 3 * qlen, T(0)); prefix[0] = suffix[0] = 1;
        std::copy_n(final + scalar, active - 1, (reverse ? prefix : suffix) + 1);
        if (reverse == prefix_output) std::copy_n(deriv + scalar, active - 1, adjoint + 1);
        for (uint64_t position = 0; position < n; position += block) {
            const uint64_t size = std::min(block, n - position);
            const uint64_t first = reverse ? n - position - size : position;
            std::fill_n(sources, size * qlen, T(0));
            std::fill_n(dinc, size * l.d, T(0));
            for (uint64_t step = 0; step < size; ++step) {
                const uint64_t slot = reverse ? size - 1 - step : step, i = first + slot;
                T* v = inc + slot * l.d;
                const auto current = path[i], next = path[i + 1];
                for (uint64_t c = 0; c < l.d; ++c) negative[c] = -(v[c] = next[c] - current[c]);
                if (reverse && l.prefix_degree) signature_horner_step_(prefix, negative, l.d, l.prefix_degree, l.offset.data(), temporary);
                if (!reverse && qdegree) cpu_detail::prepend_generic(suffix, negative, l, temporary, qdegree);
                std::copy_n(prefix, pwords, prefixes + slot * qlen);
                std::copy_n(suffix, qwords, suffixes + slot * qlen);
                if (reverse && qdegree) cpu_detail::prepend_generic(suffix, v, l, temporary, qdegree);
                if (!reverse && l.prefix_degree) signature_horner_step_(prefix, v, l.d, l.prefix_degree, l.offset.data(), temporary);
            }
            for (uint64_t k = h + 1; k <= l.m; ++k) {
                const uint64_t a = l.left_degree(k), b = l.right_degree(k), p = l.power[a], q = l.power[b], rows = size * a;
                const uint64_t owners = std::min<uint64_t>(size, jobs);
                auto ranges = [&](auto process) {
                    parallel_range(owners, jobs, [&](uint64_t begin, uint64_t end) {
                        for (uint64_t owner = begin; owner < end; ++owner)
                            for (uint64_t i = size * owner / owners; i < size * (owner + 1) / owners; ++i)
                                process(i, temporary + owner * 4 * plan.temporary);
                    });
                };
                ranges([&](uint64_t i, T* powers) {
                    const T* v = inc + i * l.d;
                    if (!reverse) cpu_detail::tensor_powers(v, powers, a, l);
                    for (uint64_t j = 0; j < a; ++j) {
                        const uint64_t row = i * a + j, tail = l.power[j + 1];
                        if (reverse) cpu_detail::right_factor(right + row * q, suffixes + i * qlen, v, j, b, l);
                        else for (uint64_t x = 0; x < l.power[a - 1 - j]; ++x)
                            vec_mult_assign(left + row * p + x * tail, powers + l.offset[j + 1],
                                prefixes[i * qlen + l.offset[a - 1 - j] + x], tail);
                    }
                });
                T* g = const_cast<T*>(deriv + l.offset[k] - !scalar);
                if (reverse) matrices.gemm(Matrix<T>{right, rows, q, q, 1}, Matrix<T>{g, q, p, 1, q}, Matrix<T>{left, rows, p, p, 1}, true);
                else matrices.gemm(Matrix<T>{left, rows, p, p, 1}, Matrix<T>{g, p, q, q, 1}, Matrix<T>{right, rows, q, q, 1}, true);
                ranges([&](uint64_t i, T* powers) {
                    const T* v = inc + i * l.d; T* dv = dinc + i * l.d;
                    T* ds = sources + i * qlen; T* dpowers = powers + plan.temporary;
                    if (reverse) {
                        cpu_detail::tensor_powers(v, powers, a, l);
                        std::fill_n(dpowers, l.offset[a + 1], T(0));
                    }
                    for (uint64_t j = 0; j < a; ++j) {
                        const uint64_t row = i * a + j, tail = l.power[j + 1], level = l.offset[a - 1 - j];
                        if (reverse) {
                            if (j + 1 == a) {
                                vec_mult_add(dpowers + l.offset[j + 1], left + row * p, T(1), tail);
                                continue;
                            }
                            for (uint64_t x = 0; x < l.power[a - 1 - j]; ++x)
                                ds[level + x] += dot_product_mult_add(powers + l.offset[j + 1], left + row * p + x * tail,
                                    dpowers + l.offset[j + 1], prefixes[i * qlen + level + x], tail);
                        } else cpu_detail::right_factor_backprop(suffixes + i * qlen, v, right + row * q, ds, dv, j, b, l, powers, dpowers);
                    }
                    if (reverse) cpu_detail::tensor_powers_backprop(v, powers, dpowers, dv, a, l);
                });
            }
            for (uint64_t step = 0; step < size; ++step) {
                const uint64_t slot = reverse ? size - 1 - step : step, i = first + slot;
                T* dv = dinc + slot * l.d;
                if (reverse && l.prefix_degree) cpu_detail::horner_backprop<false>(prefixes + slot * qlen, inc + slot * l.d, adjoint, dv, l.prefix_degree, l, temporary, temporary + plan.temporary);
                if (!reverse && qdegree) cpu_detail::horner_backprop<true>(suffixes + slot * qlen, inc + slot * l.d, adjoint, dv, qdegree, l, temporary, temporary + plan.temporary);
                vec_mult_add(adjoint + 1, sources + slot * qlen + 1, T(1), active - 1);
                for (uint64_t c = 0; c < dimension * (lead_lag ? 2 : 1); ++c) {
                    const uint64_t before = lead_lag ? i / 2 + (i % 2 && c >= dimension) : i;
                    const uint64_t after = lead_lag ? (i + 1) / 2 + ((i + 1) % 2 && c >= dimension) : i + 1;
                    out[before * dimension + c % dimension] -= dv[c];
                    out[after * dimension + c % dimension] += dv[c];
                }
            }
        }
    }
}

} // namespace

template<bool Backward, std::floating_point T>
void signature_prefix_suffix_correction_(const T* path, T* out, const T* deriv, uint64_t batch,
    uint64_t dimension, uint64_t length, uint64_t degree, bool time_aug, T end_time, bool scalar,
    int n_jobs, uint64_t ps_split, const T* correction, uint64_t correction_len,
    uint64_t batch_stride, uint64_t segment_stride) {
    corrected::compute<Backward>(path, out, deriv, batch, dimension, length, degree, time_aug,
        end_time, scalar, n_jobs, ps_split, correction, correction_len, batch_stride, segment_stride);
}

template void signature_prefix_suffix_correction_<false, float>(const float*, float*, const float*, uint64_t, uint64_t, uint64_t, uint64_t, bool, float, bool, int, uint64_t, const float*, uint64_t, uint64_t, uint64_t);
template void signature_prefix_suffix_correction_<true, float>(const float*, float*, const float*, uint64_t, uint64_t, uint64_t, uint64_t, bool, float, bool, int, uint64_t, const float*, uint64_t, uint64_t, uint64_t);
template void signature_prefix_suffix_correction_<false, double>(const double*, double*, const double*, uint64_t, uint64_t, uint64_t, uint64_t, bool, double, bool, int, uint64_t, const double*, uint64_t, uint64_t, uint64_t);
template void signature_prefix_suffix_correction_<true, double>(const double*, double*, const double*, uint64_t, uint64_t, uint64_t, uint64_t, bool, double, bool, int, uint64_t, const double*, uint64_t, uint64_t, uint64_t);

template<std::floating_point T>
void signature_prefix_suffix_backprop_(const T* path, T* out, const T* deriv, const T* final, uint64_t batch,
    uint64_t dimension, uint64_t length, uint64_t degree, bool time_aug, bool lead_lag,
    T end_time, bool scalar, int n_jobs, uint64_t ps_split) {
    if (!dimension) throw std::invalid_argument("path has zero channels");
    const uint64_t d = add(mul(dimension, lead_lag ? 2 : 1), time_aug ? 1 : 0);
    const uint64_t points = lead_lag && length ? add(length, length - 1) : length;
    const Layout l(d, degree, ps_split);
    const uint64_t stride = l.offset[degree + 1] - (scalar ? 0 : 1), path_stride = mul(length, dimension);
    mul(mul(batch, stride), sizeof(T)); mul(mul(batch, path_stride), sizeof(T));
    const int jobs = n_jobs > 0 ? n_jobs : static_cast<int>(get_max_threads()) + 1 + n_jobs;
    if (!n_jobs || jobs < 1) throw std::invalid_argument("invalid n_jobs");
    if (!batch || !path_stride) return;
    if (points < 2 || !degree) { std::fill_n(out, mul(batch, path_stride), T(0)); return; }
    if (degree == 1 || d == 1) {
        get_tbb_arena(jobs).execute([&] { parallel_range(batch, jobs, [&](uint64_t first, uint64_t end) {
            for (uint64_t i = first; i < end; ++i) {
                const T* input = path + i * path_stride;
                const T* g = deriv + i * stride + (scalar ? 1 : 0);
                T* output = out + i * path_stride;
                std::fill_n(output, path_stride, T(0));
                for (uint64_t c = 0; c < dimension; ++c) {
                    T value = g[c];
                    if (lead_lag) value += g[dimension + c];
                    if (d == 1) {
                        T power = 1;
                        const T v = input[length - 1] - input[0];
                        for (uint64_t k = 2; k <= degree; ++k) {
                            power *= v / T(k - 1);
                            value += g[k - 1] * power;
                        }
                    }
                    output[c] = -value;
                    output[(length - 1) * dimension + c] = value;
                }
            }
        }); });
        return;
    }
    if (openblas_get_parallel() != 0)
        throw std::runtime_error("prefix-suffix requires sequential OpenBLAS built with USE_THREAD=0 and USE_LOCKING=1");
    if (!final) throw std::invalid_argument("prefix-suffix backprop requires the final signature");
    if (degree >= 4 && legendre_batch<true>(path, deriv, out, batch, points - 1, scalar, jobs,
        l, stride, dimension, time_aug, lead_lag, end_time, unsigned(ps_split))) return;
    if (degree <= 3 && !time_aug && !lead_lag
        && (!ps_split || ps_split == 2 || (degree == 2 && ps_split == 1))
        && allow_automatic()
        && !option("PYSIGLIB_PS_FACTOR_BYTES", 0) && l.power[degree] <= (16ULL << 20) / sizeof(T)) {
        midpoint_batch<true>(path, deriv, out, batch, points - 1, d, degree, scalar, jobs, stride);
        return;
    }
    const int path_jobs = mul(points - 1, l.power[degree]) >= parallel_threshold
        ? std::max(1, jobs / static_cast<int>(std::min<uint64_t>(batch, jobs))) : 1;
    CpuReversalPlan plan(l, points - 1, 128, path_jobs, sizeof(T));
    const uint64_t budget = option("PYSIGLIB_PS_WORKSPACE_BYTES", 2ULL << 30);
    while (plan.block > 1 && mul(plan.count, sizeof(T)) > budget)
        plan = CpuReversalPlan(l, points - 1, plan.block / 2, path_jobs, sizeof(T));
    for_paths<T>(batch, jobs, plan.count, "CPU prefix-suffix backprop", [&](uint64_t i, T* storage) {
        backprop_reversal_path(path + i * path_stride, final + i * stride, deriv + i * stride, out + i * path_stride,
            dimension, length, time_aug, lead_lag, end_time, points - 1, scalar, path_jobs, l, plan, storage);
    });
}

template<std::floating_point T>
void signature_prefix_suffix_(const T* path, T* out, uint64_t batch, uint64_t dimension, uint64_t length,
    uint64_t degree, bool time_aug, bool lead_lag, T end_time, bool scalar, int n_jobs, uint64_t ps_split) {
    if (!dimension) throw std::invalid_argument("path has zero channels");
    const uint64_t d = add(mul(dimension, lead_lag ? 2 : 1), time_aug ? 1 : 0);
    const uint64_t points = lead_lag && length ? add(length, length - 1) : length;
    const Layout l(d, degree, ps_split);
    const uint64_t stride = l.offset[degree + 1] - (scalar ? 0 : 1), path_stride = mul(length, dimension);
    mul(mul(batch, stride), sizeof(T)); mul(mul(batch, path_stride), sizeof(T));
    const int jobs = n_jobs > 0 ? n_jobs : static_cast<int>(get_max_threads()) + 1 + n_jobs;
    if (!n_jobs || jobs < 1) throw std::invalid_argument("invalid n_jobs");
    if (!batch || !stride) return;
    if (points < 2 || degree < 2 || points == 2 || d == 1) {
        get_tbb_arena(jobs).execute([&] { parallel_range(batch, jobs, [&](uint64_t first, uint64_t end) {
            for (uint64_t i = first; i < end; ++i) {
                T* result = out + i * stride;
                if (points < 2 || !degree) {
                    std::fill_n(result, stride, T(0));
                    if (scalar) result[0] = 1;
                    continue;
                }
                Path<T> p(path + i * path_stride, dimension, length, time_aug, lead_lag, end_time);
                linear_signature_(p[0], p[points - 1], result, d, degree, l.offset.data(), scalar);
            }
        }); });
        return;
    }
    if (openblas_get_parallel() != 0)
        throw std::runtime_error("prefix-suffix requires sequential OpenBLAS built with USE_THREAD=0 and USE_LOCKING=1");
    if (degree >= 4 && legendre_batch<false>(path, static_cast<const T*>(nullptr), out, batch, points - 1,
        scalar, jobs, l, stride, dimension, time_aug, lead_lag, end_time, unsigned(ps_split))) return;
    if (degree <= 3 && !time_aug && !lead_lag
        && (!ps_split || ps_split == 2 || (degree == 2 && ps_split == 1))
        && allow_automatic()
        && !option("PYSIGLIB_PS_FACTOR_BYTES", 0) && l.power[degree] <= (16ULL << 20) / sizeof(T)) {
        midpoint_batch<false>(path, static_cast<const T*>(nullptr), out, batch, points - 1, d, degree, scalar, jobs, stride);
        return;
    }
    const int available_path_jobs = std::max(1, jobs / static_cast<int>(std::min<uint64_t>(batch, jobs)));
    const int path_jobs = mul(points - 1, l.power[degree]) >= parallel_threshold ? available_path_jobs : 1;
    const CpuPlan plan(l, points - 1, path_jobs, sizeof(T));
    for_paths<T>(batch, jobs, plan.workspace_count, "CPU prefix-suffix", [&](uint64_t i, T* storage) {
        one_path(path + i * path_stride, out + i * stride, dimension, length, time_aug, lead_lag,
            end_time, scalar, path_jobs, l, plan, storage);
    }, points > 33);
}

template void signature_prefix_suffix_<float>(const float*, float*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, float, bool, int, uint64_t);
template void signature_prefix_suffix_<double>(const double*, double*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, double, bool, int, uint64_t);
template void signature_prefix_suffix_backprop_<float>(const float*, float*, const float*, const float*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, float, bool, int, uint64_t);
template void signature_prefix_suffix_backprop_<double>(const double*, double*, const double*, const double*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, double, bool, int, uint64_t);

}
}
HWY_AFTER_NAMESPACE();
