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
#include <cstdint>

struct SigLassoOptions {
    uint64_t samples, length, dimension, degree, targets;
    uint64_t max_iter, memory_limit;
    double tolerance;
    int n_jobs;
    uint32_t intercept, single_precision, loss;
};

struct SigLassoStats {
    uint64_t columns, evaluated, pruned, block_queries, cache_hits, cache_misses;
    uint64_t peak_bytes, search_passes;
    uint64_t constructed;
    uint64_t activations, drops, certificate_passes;
    double preparation_seconds, search_seconds, insertion_seconds, solve_seconds, total_seconds;
    double certification_seconds;
    uint64_t engine;
    uint64_t numerical_failures, full_transform_calls;
    uint64_t terminal_queries, terminal_pruned, terminal_correlations;
    uint64_t output_bytes;
    double output_seconds;
};

struct SigLassoShape {
    uint64_t words, letters, targets;
    SigLassoStats stats;
};

// Optional extended allocator payload. The original shape and output ABI are unchanged.
inline constexpr uint32_t SIG_LASSO_REPORT = 0x200u;
inline constexpr uint32_t SIG_LASSO_HISTORY = 0x400u;
inline constexpr uint32_t SIG_LASSO_COUNT_BOUNDS = 0x800u;

struct SigLassoMetrics {
    uint64_t group_checks, singleton_checks, whole_checks, bounds_pruned;
    uint64_t peak_working_set_size, restricted_solves, coordinate_sweeps, max_coordinate_sweeps, newton_steps;
    uint64_t peak_host_bytes, peak_device_bytes, peak_search_bytes, peak_working_set_bytes;
};

enum class SigLassoStop : uint32_t { converged, max_iter, restricted_solve_failed, certificate_failed };

struct SigLassoCertificate {
    double intercept, active, inactive;
    SigLassoStop reason;
};

struct SigLassoIteration {
    uint64_t target, iteration, working_set_size, support_size, coordinate_sweeps, bound_checks;
    double objective, solve_seconds, search_seconds;
};

// With SIG_LASSO_REPORT the shape points to the first member of this structure.
// All arrays are host views valid only during the allocator callback.
struct SigLassoReport {
    SigLassoShape shape;
    SigLassoMetrics metrics;
    uint64_t degree, history_size;
    const uint64_t *checks_by_degree, *checks_per_search;
    const SigLassoCertificate* certificates;
    const SigLassoIteration* history;
};

struct SigLassoOutput {
    uint64_t *letters, *offsets, *converged, *iterations;
    void *coefficients, *intercepts, *objectives, *gaps, *kkt;
    void* signatures;
    SigLassoStats* stats;
};

// Called once after fitting. The caller owns all output buffers.
// Integer buffers are on the host; scalar buffers use the input dtype and device.
// Return zero on success. The callback must not throw across the C boundary.
using SigLassoAllocator = int (*)(void*, const SigLassoShape*, SigLassoOutput*);

// Grid index, penalty scale, degree attaining that scale, and free workspace.
using SigLassoGridVisitor = int (*)(void*, uint64_t, double, uint64_t, uint64_t);
