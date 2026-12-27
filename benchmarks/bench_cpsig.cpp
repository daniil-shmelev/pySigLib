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

#include <benchmark/benchmark.h>
#include "cpsig.h"
#include "signature_method.h"

#include <cstdint>
#include <random>
#include <type_traits>
#include <vector>

// Suppress [[nodiscard]] warnings - we ignore status codes in hot loops.
#ifdef _MSC_VER
#pragma warning(disable: 4834)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic ignored "-Wunused-result"
#endif

static void check(int rc, const char* fn) {
    if (rc != 0) {
        fprintf(stderr, "FATAL: %s returned %d\n", fn, rc);
        exit(1);
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
template<typename T = double>
static std::vector<T> random_data(uint64_t n, unsigned seed = 42) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<T> dist(-1, 1);
    std::vector<T> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

static std::vector<uint64_t> branched_coef_tree_data() {
    constexpr uint64_t num_trees = 32;
    constexpr uint64_t dimension = 3;
    constexpr uint64_t degree = 4;
    std::vector<uint64_t> tree_data{num_trees};
    for (uint64_t tree = 0; tree < num_trees; ++tree) {
        uint64_t word = tree;
        tree_data.push_back(1);
        for (uint64_t node = 0; node < degree; ++node) {
            tree_data.push_back(word % dimension);
            word /= dimension;
            tree_data.push_back(node + 1 < degree ? 1 : 0);
        }
    }
    return tree_data;
}

static void clear_caches_outside_timing(benchmark::State& state) {
    state.PauseTiming();
    check(::clear_cache(false), "clear_cache");
    state.ResumeTiming();
}

// =========================================================================
// Cache construction
// =========================================================================

static void BM_prepare_log_sig_lyndon_words(benchmark::State& state) {
    for (auto _ : state) {
        clear_caches_outside_timing(state);
        check(::prepare_log_sig(3, 4, 1, false), "prepare_log_sig");
    }
}
BENCHMARK(BM_prepare_log_sig_lyndon_words)->Unit(benchmark::kMicrosecond);

static void BM_prepare_log_sig_lyndon_basis(benchmark::State& state) {
    for (auto _ : state) {
        clear_caches_outside_timing(state);
        check(::prepare_log_sig(3, 4, 2, false), "prepare_log_sig");
    }
}
BENCHMARK(BM_prepare_log_sig_lyndon_basis)->Unit(benchmark::kMicrosecond);

static void BM_prepare_log_sig_bch(benchmark::State& state) {
    for (auto _ : state) {
        clear_caches_outside_timing(state);
        check(::prepare_log_sig(3, 4, 3, false), "prepare_log_sig");
    }
}
BENCHMARK(BM_prepare_log_sig_bch)->Unit(benchmark::kMicrosecond);

static void BM_prepare_branched_sig_nonplanar(benchmark::State& state) {
    for (auto _ : state) {
        clear_caches_outside_timing(state);
        check(::prepare_branched_sig(4, 5, false, false), "prepare_branched_sig");
    }
}
BENCHMARK(BM_prepare_branched_sig_nonplanar)->Unit(benchmark::kMicrosecond);

static void BM_prepare_branched_sig_planar(benchmark::State& state) {
    for (auto _ : state) {
        clear_caches_outside_timing(state);
        check(::prepare_branched_sig(3, 4, true, false), "prepare_branched_sig");
    }
}
BENCHMARK(BM_prepare_branched_sig_planar)->Unit(benchmark::kMicrosecond);

static void BM_prepare_branched_log_sig(benchmark::State& state) {
    for (auto _ : state) {
        clear_caches_outside_timing(state);
        check(::prepare_branched_log_sig(3, 4, 0, false, false),
              "prepare_branched_log_sig");
    }
}
BENCHMARK(BM_prepare_branched_log_sig)->Unit(benchmark::kMicrosecond);

static void BM_prepare_branched_log_sig_planar(benchmark::State& state) {
    const int method = static_cast<int>(state.range(0));
    for (auto _ : state) {
        clear_caches_outside_timing(state);
        check(::prepare_branched_log_sig(3, 4, method, true, false),
              "prepare_branched_log_sig");
    }
}
BENCHMARK(BM_prepare_branched_log_sig_planar)
    ->Arg(0)->Arg(1)->Arg(2)->Arg(3)->Unit(benchmark::kMicrosecond);

// =========================================================================
// Path transforms
// =========================================================================

static void BM_transform_path_no_lead_lag(benchmark::State& state) {
    auto path = random_data(16 * 8 * 512, 1);
    std::vector<double> out(16 * 8 * 512);
    for (auto _ : state) {
        ::transform_path_d(path.data(), out.data(), 16, 8, 512, false, false, 1.0);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_transform_path_no_lead_lag)->Unit(benchmark::kMicrosecond);

// =========================================================================
// Signature forward / backward
// =========================================================================

static void BM_sig(benchmark::State& state) {
    const uint64_t slen = ::sig_length(4, 5);
    auto path = random_data(4 * 4 * 32);
    std::vector<double> out(4 * slen);
    for (auto _ : state) {
        ::signature_d(path.data(), out.data(), 4, 4, 32, 5);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_sig)->Unit(benchmark::kMicrosecond);

static void BM_sig_correction(benchmark::State& state) {
    const uint64_t slen = ::sig_length(4, 5);
    auto path = random_data(4 * 4 * 32, 1);
    auto correction = random_data(4 * 4, 2);
    std::vector<double> out(4 * slen);
    check(::signature_d(
        path.data(), out.data(), 4, 4, 32, 5, false, false, 1.,
        true, 1, correction.data(), correction.size()), "signature_d");
    for (auto _ : state) {
        ::signature_d(
            path.data(), out.data(), 4, 4, 32, 5, false, false, 1.,
            true, 1, correction.data(), correction.size());
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_sig_correction)->Unit(benchmark::kMicrosecond);

static void BM_sig_backprop(benchmark::State& state) {
    const uint64_t slen = ::sig_length(4, 5);
    auto path = random_data(4 * 4 * 32, 1);
    auto sig = random_data(4 * slen, 2);
    auto sig_deriv = random_data(4 * slen, 3);
    std::vector<double> out(4 * 4 * 32);
    for (auto _ : state) {
        ::sig_backprop_d(path.data(), out.data(), sig_deriv.data(), sig.data(), 4, 4, 32, 5);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_sig_backprop)->Unit(benchmark::kMicrosecond);

static void signature_method_shapes(benchmark::internal::Benchmark* bench) {
    bench->ArgNames({"dim", "degree", "segments"})
        ->Args({12, 3, 256})->Args({4, 6, 32})->Args({3, 11, 16})
        ->Unit(benchmark::kMicrosecond);
}

static void BM_sig_method(benchmark::State& state, int method) {
    const uint64_t d = state.range(0), degree = state.range(1), points = state.range(2) + 1;
    auto path = random_data<float>(points * d);
    std::vector<float> sig(::sig_length(d, degree));
    for (auto _ : state) {
        check(::signature_f(path.data(), sig.data(), 1, d, points, degree, false, false, 1.f,
            true, 1, nullptr, 0, 0, 0, method), "signature_f");
        benchmark::DoNotOptimize(sig.data());
    }
}
BENCHMARK_CAPTURE(BM_sig_method, horner, signature_method::standard)->Apply(signature_method_shapes);
BENCHMARK_CAPTURE(BM_sig_method, ps, signature_method::prefix_suffix)->Apply(signature_method_shapes);
BENCHMARK_CAPTURE(BM_sig_method, auto, signature_method::automatic)->Apply(signature_method_shapes);

static void BM_sig_backprop_method(benchmark::State& state, int method) {
    const uint64_t d = state.range(0), degree = state.range(1), points = state.range(2) + 1;
    auto path = random_data<float>(points * d);
    std::vector<float> sig(::sig_length(d, degree)), grad(path.size());
    auto deriv = random_data<float>(sig.size(), 43);
    check(::signature_f(path.data(), sig.data(), 1, d, points, degree), "signature_f");
    for (auto _ : state) {
        check(::sig_backprop_f(path.data(), grad.data(), deriv.data(), sig.data(), 1, d, points,
            degree, false, false, 1.f, true, 1, nullptr, 0, 0, 0, method), "sig_backprop_f");
        benchmark::DoNotOptimize(grad.data());
    }
}
BENCHMARK_CAPTURE(BM_sig_backprop_method, horner, signature_method::standard)->Apply(signature_method_shapes);
BENCHMARK_CAPTURE(BM_sig_backprop_method, ps, signature_method::prefix_suffix)->Apply(signature_method_shapes);
BENCHMARK_CAPTURE(BM_sig_backprop_method, auto, signature_method::automatic)->Apply(signature_method_shapes);

static void BM_sig_backprop_correction(benchmark::State& state) {
    const uint64_t slen = ::sig_length(4, 5);
    auto path = random_data(4 * 4 * 32, 1);
    auto sig = random_data(4 * slen, 2);
    auto sig_deriv = random_data(4 * slen, 3);
    auto correction = random_data(4 * 4, 4);
    std::vector<double> out(4 * 4 * 32);
    check(::sig_backprop_d(
        path.data(), out.data(), sig_deriv.data(), sig.data(), 4, 4, 32, 5,
        false, false, 1., true, 1, correction.data(), correction.size()), "sig_backprop_d");
    for (auto _ : state) {
        ::sig_backprop_d(
            path.data(), out.data(), sig_deriv.data(), sig.data(), 4, 4, 32, 5,
            false, false, 1., true, 1, correction.data(), correction.size());
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_sig_backprop_correction)->Unit(benchmark::kMicrosecond);

// =========================================================================
// Sig combine / backprop
// =========================================================================

static void BM_sig_combine(benchmark::State& state) {
    const uint64_t slen = ::sig_length(4, 5);
    auto sig1 = random_data(8 * slen, 1);
    auto sig2 = random_data(8 * slen, 2);
    std::vector<double> out(8 * slen);
    for (auto _ : state) {
        ::sig_combine_d(sig1.data(), sig2.data(), out.data(), 8, 4, 5);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_sig_combine)->Unit(benchmark::kMicrosecond);

static void BM_sig_combine_backprop(benchmark::State& state) {
    const uint64_t slen = ::sig_length(4, 5);
    auto sig1 = random_data(8 * slen, 1);
    auto sig2 = random_data(8 * slen, 2);
    auto combo_deriv = random_data(8 * slen, 3);
    std::vector<double> d_sig1(8 * slen);
    std::vector<double> d_sig2(8 * slen);
    for (auto _ : state) {
        ::sig_combine_backprop_d(combo_deriv.data(), d_sig1.data(), d_sig2.data(),
                                 sig1.data(), sig2.data(), 8, 4, 5);
        benchmark::DoNotOptimize(d_sig1.data());
    }
}
BENCHMARK(BM_sig_combine_backprop)->Unit(benchmark::kMicrosecond);

// =========================================================================
// Linear sig / sig_join / sig_join_backprop
// =========================================================================

static void BM_linear_sig(benchmark::State& state) {
    const uint64_t slen = ::sig_length(4, 5);
    auto displacement = random_data(16 * 4, 1);
    std::vector<double> out(16 * slen);
    for (auto _ : state) {
        ::linear_sig_d(displacement.data(), out.data(), 16, 4, 5);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_linear_sig)->Unit(benchmark::kMicrosecond);

static void BM_sig_join(benchmark::State& state) {
    const uint64_t slen = ::sig_length(4, 5);
    auto sig = random_data(8 * slen, 1);
    auto displacement = random_data(8 * 4, 2);
    std::vector<double> out(8 * slen);
    for (auto _ : state) {
        ::sig_join_d(sig.data(), displacement.data(), out.data(), 8, 4, 5);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_sig_join)->Unit(benchmark::kMicrosecond);

static void BM_sig_join_backprop(benchmark::State& state) {
    const uint64_t slen = ::sig_length(4, 5);
    auto sig = random_data(8 * slen, 1);
    auto displacement = random_data(8 * 4, 2);
    auto d_out_data = random_data(8 * slen, 3);
    std::vector<double> d_sig(8 * slen);
    std::vector<double> d_disp(8 * 4);
    for (auto _ : state) {
        ::sig_join_backprop_d(d_out_data.data(), d_sig.data(), d_disp.data(),
                              sig.data(), displacement.data(), 8, 4, 5);
        benchmark::DoNotOptimize(d_sig.data());
    }
}
BENCHMARK(BM_sig_join_backprop)->Unit(benchmark::kMicrosecond);

// =========================================================================
// Sig coef / backprop
// =========================================================================

static std::vector<uint64_t> benchmark_words() {
    std::mt19937_64 rng(1729);
    std::uniform_int_distribution<uint64_t> letter(0, 2);
    std::vector<uint64_t> words(32 * 4);
    for (auto& x : words) x = letter(rng);
    return words;
}

static void BM_sig_coef_method(benchmark::State& state, int method) {
    auto path = random_data(8 * 3 * 32, 1);
    std::vector<uint64_t> degrees(32, 4);
    const auto multi_idx = benchmark_words();
    std::vector<double> out(8 * 32);
    for (auto _ : state) {
        check(::sig_coef_d(path.data(), out.data(), multi_idx.data(),
                     32, degrees.data(), 8, 3, 32,
                     false, false, 1.0, false, 1, method), "sig_coef_d");
        benchmark::DoNotOptimize(out.data());
    }
}
static void BM_sig_coef(benchmark::State& state) {
    BM_sig_coef_method(state, 0);
}
BENCHMARK(BM_sig_coef)->Unit(benchmark::kMicrosecond);

static void BM_sig_coef_prefix_suffix(benchmark::State& state) {
    BM_sig_coef_method(state, 1);
}
BENCHMARK(BM_sig_coef_prefix_suffix)->Unit(benchmark::kMicrosecond);

static void BM_sig_coef_backprop_method(benchmark::State& state, int method) {
    auto path = random_data(8 * 3 * 32, 1);
    std::vector<uint64_t> degrees(32, 4);
    const auto multi_idx = benchmark_words();
    const auto weights = random_data(8 * 32, 3);
    std::vector<double> coefs, prefix_derivs;
    if (method == 0) {
        coefs.resize(weights.size() * 4);
        prefix_derivs.resize(coefs.size());
        for (size_t i = 0; i < weights.size(); ++i) prefix_derivs[4 * i + 3] = weights[i];
        check(::sig_coef_d(path.data(), coefs.data(), multi_idx.data(), 32, degrees.data(), 8, 3, 32,
                          false, false, 1.0, true, 1, method), "sig_coef_d");
    }
    std::vector<double> out(8 * 3 * 32);
    for (auto _ : state) {
        check(::sig_coef_backprop_d(path.data(), out.data(), method == 0 ? coefs.data() : nullptr,
                              method == 0 ? prefix_derivs.data() : weights.data(), multi_idx.data(),
                              32, degrees.data(), 8, 3, 32,
                              false, false, 1.0, 1, method), "sig_coef_backprop_d");
        benchmark::DoNotOptimize(out.data());
    }
}
static void BM_sig_coef_backprop(benchmark::State& state) {
    BM_sig_coef_backprop_method(state, 0);
}
BENCHMARK(BM_sig_coef_backprop)->Unit(benchmark::kMicrosecond);

static void BM_sig_coef_backprop_prefix_suffix(benchmark::State& state) {
    BM_sig_coef_backprop_method(state, 1);
}
BENCHMARK(BM_sig_coef_backprop_prefix_suffix)->Unit(benchmark::kMicrosecond);

// =========================================================================
// Sig to log sig / backprop (method 0 = expanded)
// =========================================================================

static void BM_sig_to_log_sig(benchmark::State& state) {
    const uint64_t slen = ::sig_length(4, 5);
    auto sig = random_data(8 * slen, 1);
    std::vector<double> out(8 * slen);
    check(::prepare_log_sig(4, 5, 0, false), "prepare_log_sig");
    for (auto _ : state) {
        ::sig_to_log_sig_d(sig.data(), out.data(), 8, 4, 5, false, false, 0);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_sig_to_log_sig)->Unit(benchmark::kMicrosecond);

static void BM_sig_to_log_sig_lyndon(benchmark::State& state) {
    const uint64_t slen = ::sig_length(4, 5);
    const uint64_t ls_len = ::log_sig_length(4, 5);
    auto sig = random_data(8 * slen, 1);
    std::vector<double> out(8 * ls_len);
    check(::prepare_log_sig(4, 5, 1, false), "prepare_log_sig");
    for (auto _ : state) {
        ::sig_to_log_sig_d(sig.data(), out.data(), 8, 4, 5, false, false, 1);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_sig_to_log_sig_lyndon)->Unit(benchmark::kMicrosecond);

static void BM_sig_to_log_sig_brackets(benchmark::State& state) {
    const uint64_t slen = ::sig_length(4, 5);
    const uint64_t ls_len = ::log_sig_length(4, 5);
    auto sig = random_data(8 * slen, 1);
    std::vector<double> out(8 * ls_len);
    check(::prepare_log_sig(4, 5, 2, false), "prepare_log_sig");
    for (auto _ : state) {
        ::sig_to_log_sig_d(sig.data(), out.data(), 8, 4, 5, false, false, 2);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_sig_to_log_sig_brackets)->Unit(benchmark::kMicrosecond);

static void BM_sig_to_log_sig_backprop(benchmark::State& state) {
    const uint64_t slen = ::sig_length(4, 5);
    auto sig = random_data(8 * slen, 1);
    auto ls_derivs = random_data(8 * slen, 2);
    std::vector<double> out(8 * slen);
    check(::prepare_log_sig(4, 5, 0, false), "prepare_log_sig");
    for (auto _ : state) {
        ::sig_to_log_sig_backprop_d(sig.data(), out.data(), ls_derivs.data(),
                                    8, 4, 5, false, false, 0, true, 1);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_sig_to_log_sig_backprop)->Unit(benchmark::kMicrosecond);

// =========================================================================
// logsig_to_sig (tensor exp) / backprop
// =========================================================================

static void BM_logsig_to_sig(benchmark::State& state) {
    const uint64_t slen = ::sig_length(4, 5);
    auto log_sig = random_data(8 * slen, 1);
    std::vector<double> out(8 * slen);
    check(::prepare_log_sig(4, 5, 0, false), "prepare_log_sig");
    for (auto _ : state) {
        ::logsig_to_sig_d(log_sig.data(), out.data(), 8, 4, 5, false, false, 0);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_logsig_to_sig)->Unit(benchmark::kMicrosecond);

static void BM_logsig_to_sig_lyndon(benchmark::State& state) {
    const uint64_t slen = ::sig_length(4, 5);
    const uint64_t ls_len = ::log_sig_length(4, 5);
    auto log_sig = random_data(8 * ls_len, 1);
    std::vector<double> out(8 * slen);
    check(::prepare_log_sig(4, 5, 1, false), "prepare_log_sig");
    for (auto _ : state) {
        ::logsig_to_sig_d(log_sig.data(), out.data(), 8, 4, 5, false, false, 1);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_logsig_to_sig_lyndon)->Unit(benchmark::kMicrosecond);

static void BM_logsig_to_sig_brackets(benchmark::State& state) {
    const uint64_t slen = ::sig_length(4, 5);
    const uint64_t ls_len = ::log_sig_length(4, 5);
    auto log_sig = random_data(8 * ls_len, 1);
    std::vector<double> out(8 * slen);
    check(::prepare_log_sig(4, 5, 2, false), "prepare_log_sig");
    for (auto _ : state) {
        ::logsig_to_sig_d(log_sig.data(), out.data(), 8, 4, 5, false, false, 2);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_logsig_to_sig_brackets)->Unit(benchmark::kMicrosecond);

static void BM_logsig_to_sig_backprop(benchmark::State& state) {
    const uint64_t slen = ::sig_length(4, 5);
    auto log_sig = random_data(8 * slen, 1);
    auto sig_derivs = random_data(8 * slen, 2);
    std::vector<double> out(8 * slen);
    check(::prepare_log_sig(4, 5, 0, false), "prepare_log_sig");
    for (auto _ : state) {
        ::logsig_to_sig_backprop_d(log_sig.data(), out.data(),
                                   sig_derivs.data(), 8, 4, 5, false, false, 0);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_logsig_to_sig_backprop)->Unit(benchmark::kMicrosecond);

// =========================================================================
// Log sig from path (BCH method) / backprop
// =========================================================================

static void BM_log_sig_from_path(benchmark::State& state) {
    const uint64_t degree = state.range(0);
    const uint64_t ls_len = ::log_sig_length(3, degree);
    auto path = random_data(4 * 3 * 32, 1);
    std::vector<double> out(4 * ls_len);
    check(::prepare_log_sig(3, degree, 3, false), "prepare_log_sig");
    for (auto _ : state) {
        ::log_sig_from_path_d(path.data(), out.data(), 4, 32, 3, degree);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_log_sig_from_path)
    ->Arg(4)->Arg(5)->ArgName("degree")->Unit(benchmark::kMicrosecond);

static void BM_log_sig_from_path_backprop(benchmark::State& state) {
    const uint64_t degree = state.range(0);
    const uint64_t ls_len = ::log_sig_length(3, degree);
    auto path = random_data(4 * 3 * 32, 1);
    auto d_out_data = random_data(4 * ls_len, 2);
    std::vector<double> d_path(4 * 3 * 32);
    check(::prepare_log_sig(3, degree, 3, false), "prepare_log_sig");
    for (auto _ : state) {
        ::log_sig_from_path_backprop_d(d_out_data.data(), d_path.data(),
                                       path.data(), 4, 32, 3, degree);
        benchmark::DoNotOptimize(d_path.data());
    }
}
BENCHMARK(BM_log_sig_from_path_backprop)
    ->Arg(4)->Arg(5)->ArgName("degree")->Unit(benchmark::kMicrosecond);

static void BM_log_sig_from_path_float32_simd(benchmark::State& state) {
    const uint64_t batch = state.range(0);
    const uint64_t degree = state.range(1);
    const uint64_t ls_len = ::log_sig_length(2, degree);
    auto data = random_data(batch * 129 * 2, 1);
    std::vector<float> path(data.size()), out(batch * ls_len);
    for (uint64_t i = 0; i < data.size(); ++i) path[i] = static_cast<float>(0.1 * data[i]);
    check(::prepare_log_sig(2, degree, 3, false), "prepare_log_sig");
    check(::log_sig_from_path_f(path.data(), out.data(), batch, 129, 2, degree, 1), "log_sig_from_path_f");
    for (auto _ : state) {
        ::log_sig_from_path_f(path.data(), out.data(), batch, 129, 2, degree, 1);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_log_sig_from_path_float32_simd)
    ->Args({32, 6})
    ->ArgNames({"batch", "degree"})->Unit(benchmark::kMicrosecond);

static void BM_log_sig_from_path_backprop_float32_simd(benchmark::State& state) {
    const uint64_t batch = state.range(0);
    const uint64_t degree = state.range(1);
    const uint64_t ls_len = ::log_sig_length(2, degree);
    auto data = random_data(batch * 129 * 2, 1);
    auto derivs = random_data(batch * ls_len, 2);
    std::vector<float> path(data.size()), d_path(data.size()), d_out(derivs.size());
    for (uint64_t i = 0; i < data.size(); ++i) path[i] = static_cast<float>(0.1 * data[i]);
    for (uint64_t i = 0; i < derivs.size(); ++i) d_out[i] = static_cast<float>(derivs[i]);
    check(::prepare_log_sig(2, degree, 3, false), "prepare_log_sig");
    check(::log_sig_from_path_backprop_f(d_out.data(), d_path.data(), path.data(), batch, 129, 2, degree, 1),
          "log_sig_from_path_backprop_f");
    for (auto _ : state) {
        ::log_sig_from_path_backprop_f(d_out.data(), d_path.data(), path.data(), batch, 129, 2, degree, 1);
        benchmark::DoNotOptimize(d_path.data());
    }
}
BENCHMARK(BM_log_sig_from_path_backprop_float32_simd)
    ->Args({32, 6})
    ->ArgNames({"batch", "degree"})->Unit(benchmark::kMicrosecond);

static void BM_log_sig_from_path_float64_scalar(benchmark::State& state) {
    const uint64_t degree = state.range(0);
    const uint64_t ls_len = ::log_sig_length(2, degree);
    auto path = random_data(129 * 2, 1);
    for (auto& value : path) value *= 0.1;
    std::vector<double> out(ls_len);
    check(::prepare_log_sig(2, degree, 3, false), "prepare_log_sig");
    check(::log_sig_from_path_d(path.data(), out.data(), 1, 129, 2, degree, 1), "log_sig_from_path_d");
    for (auto _ : state) {
        ::log_sig_from_path_d(path.data(), out.data(), 1, 129, 2, degree, 1);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_log_sig_from_path_float64_scalar)
    ->Arg(8)->ArgName("degree")->Unit(benchmark::kMicrosecond);

static void BM_log_sig_from_path_backprop_float64_scalar(benchmark::State& state) {
    const uint64_t degree = state.range(0);
    const uint64_t ls_len = ::log_sig_length(2, degree);
    auto path = random_data(129 * 2, 1);
    for (auto& value : path) value *= 0.1;
    auto d_out = random_data(ls_len, 2);
    std::vector<double> d_path(path.size());
    check(::prepare_log_sig(2, degree, 3, false), "prepare_log_sig");
    check(::log_sig_from_path_backprop_d(d_out.data(), d_path.data(), path.data(), 1, 129, 2, degree, 1),
          "log_sig_from_path_backprop_d");
    for (auto _ : state) {
        ::log_sig_from_path_backprop_d(d_out.data(), d_path.data(), path.data(), 1, 129, 2, degree, 1);
        benchmark::DoNotOptimize(d_path.data());
    }
}
BENCHMARK(BM_log_sig_from_path_backprop_float64_scalar)
    ->Arg(8)->ArgName("degree")->Unit(benchmark::kMicrosecond);

// =========================================================================
// Log sig combine / backprop
// =========================================================================

static void BM_log_sig_combine(benchmark::State& state) {
    const uint64_t ls_len = ::log_sig_length(3, 5);
    auto ls1 = random_data(64 * ls_len, 1);
    auto ls2 = random_data(64 * ls_len, 2);
    std::vector<double> out(64 * ls_len);
    check(::prepare_log_sig(3, 5, 3, false), "prepare_log_sig");
    for (auto _ : state) {
        ::log_sig_combine_d(ls1.data(), ls2.data(), out.data(), 64, 3, 5);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_log_sig_combine)->Unit(benchmark::kMicrosecond);

static void BM_log_sig_combine_backprop(benchmark::State& state) {
    const uint64_t ls_len = ::log_sig_length(3, 5);
    auto ls1 = random_data(64 * ls_len, 1);
    auto ls2 = random_data(64 * ls_len, 2);
    auto d_out_data = random_data(64 * ls_len, 3);
    std::vector<double> d_ls1(64 * ls_len);
    std::vector<double> d_ls2(64 * ls_len);
    check(::prepare_log_sig(3, 5, 3, false), "prepare_log_sig");
    for (auto _ : state) {
        ::log_sig_combine_backprop_d(d_out_data.data(), d_ls1.data(),
                                     d_ls2.data(), ls1.data(), ls2.data(),
                                     64, 3, 5);
        benchmark::DoNotOptimize(d_ls1.data());
    }
}
BENCHMARK(BM_log_sig_combine_backprop)->Unit(benchmark::kMicrosecond);

// =========================================================================
// Log sig join / backprop
// =========================================================================

static void BM_log_sig_join(benchmark::State& state) {
    const uint64_t ls_len = ::log_sig_length(3, 5);
    auto log_sig = random_data(64 * ls_len, 1);
    auto displacement = random_data(64 * 3, 2);
    std::vector<double> out(64 * ls_len);
    check(::prepare_log_sig(3, 5, 3, false), "prepare_log_sig");
    for (auto _ : state) {
        ::log_sig_join_d(log_sig.data(), displacement.data(), out.data(), 64, 3, 5);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_log_sig_join)->Unit(benchmark::kMicrosecond);

static void BM_log_sig_join_backprop(benchmark::State& state) {
    const uint64_t ls_len = ::log_sig_length(3, 5);
    auto log_sig = random_data(64 * ls_len, 1);
    auto displacement = random_data(64 * 3, 2);
    auto d_out_data = random_data(64 * ls_len, 3);
    std::vector<double> d_ls(64 * ls_len);
    std::vector<double> d_disp(64 * 3);
    check(::prepare_log_sig(3, 5, 3, false), "prepare_log_sig");
    for (auto _ : state) {
        ::log_sig_join_backprop_d(d_out_data.data(), d_ls.data(),
                                  d_disp.data(), log_sig.data(),
                                  displacement.data(), 64, 3, 5);
        benchmark::DoNotOptimize(d_ls.data());
    }
}
BENCHMARK(BM_log_sig_join_backprop)->Unit(benchmark::kMicrosecond);

// =========================================================================
// Sig kernel / backprop
// =========================================================================

static void BM_sig_kernel(benchmark::State& state) {
    auto gram = random_data(32 * 63 * 63, 1);
    std::vector<double> out(32);
    for (auto _ : state) {
        ::sig_kernel_d(gram.data(), out.data(), 32, 3, 64, 64, 0, 0, false);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_sig_kernel)->Unit(benchmark::kMicrosecond);

static void BM_sig_kernel_poly(benchmark::State& state) {
    auto gram = random_data(767 * 767, 1);
    for (auto& x : gram) x *= 0.01;
    std::vector<double> out(1);
    for (auto _ : state) {
        ::sig_kernel_poly_d(gram.data(), out.data(), nullptr, 1, 3, 768, 768, 7);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_sig_kernel_poly)->Unit(benchmark::kMillisecond);

static void BM_sig_kernel_poly_float32(benchmark::State& state) {
    auto gram_d = random_data(767 * 767, 1);
    std::vector<float> gram(gram_d.size());
    for (size_t i = 0; i < gram.size(); ++i)
        gram[i] = static_cast<float>(gram_d[i]);
    for (auto& x : gram) x *= 0.01f;
    std::vector<float> out(1);
    for (auto _ : state) {
        ::sig_kernel_poly_f(gram.data(), out.data(), nullptr, 1, 3, 768, 768, 7);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_sig_kernel_poly_float32)->Unit(benchmark::kMillisecond);

static void BM_sig_kernel_poly_backprop(benchmark::State& state) {
    auto gram = random_data(511 * 511, 1);
    for (auto& x : gram) x *= 0.01;
    std::vector<double> forward(1);
    std::vector<double> tape(2 * 511 * 511 * 8);
    std::vector<double> out(511 * 511);
    const double deriv = 1.0;
    ::sig_kernel_poly_d(gram.data(), forward.data(), tape.data(), 1, 3, 512, 512, 7);
    for (auto _ : state) {
        ::sig_kernel_poly_backprop_d(gram.data(), out.data(), &deriv,
                                    tape.data(), 1, 3, 512, 512, 7);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_sig_kernel_poly_backprop)->Unit(benchmark::kMillisecond);

static void BM_sig_kernel_poly_backprop_float32(benchmark::State& state) {
    auto gram_d = random_data(511 * 511, 1);
    std::vector<float> gram(gram_d.size());
    for (size_t i = 0; i < gram.size(); ++i)
        gram[i] = static_cast<float>(0.01 * gram_d[i]);
    std::vector<float> forward(1);
    std::vector<float> tape(2 * 511 * 511 * 8);
    std::vector<float> out(511 * 511);
    const float deriv = 1.0f;
    ::sig_kernel_poly_f(gram.data(), forward.data(), tape.data(), 1, 3, 512, 512, 7);
    for (auto _ : state) {
        ::sig_kernel_poly_backprop_f(gram.data(), out.data(), &deriv,
                                    tape.data(), 1, 3, 512, 512, 7);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_sig_kernel_poly_backprop_float32)->Unit(benchmark::kMillisecond);

static void BM_sig_kernel_backprop(benchmark::State& state) {
    auto gram = random_data(32 * 63 * 63, 1);
    auto deriv = random_data(32, 2);
    auto k_grid = random_data(32 * 64 * 64, 3);
    std::vector<double> out(32 * 63 * 63);
    for (auto _ : state) {
        ::sig_kernel_backprop_d(gram.data(), out.data(), deriv.data(),
                                k_grid.data(), 32, 3, 64, 64, 0, 0, false);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_sig_kernel_backprop)->Unit(benchmark::kMicrosecond);

static void BM_branched_sig_kernel(benchmark::State& state) {
    auto gram = random_data(16 * 31 * 31, 1);
    for (auto& x : gram) x *= 0.01;
    std::vector<double> out(16);
    check(::branched_sig_kernel_d(
        gram.data(), out.data(), 16, 3, 32, 32, 3, 0, 0, false),
        "branched_sig_kernel_d");
    for (auto _ : state) {
        ::branched_sig_kernel_d(
            gram.data(), out.data(), 16, 3, 32, 32, 3, 0, 0, false);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_branched_sig_kernel)->Unit(benchmark::kMicrosecond);

static void BM_branched_sig_kernel_backprop(benchmark::State& state) {
    auto gram = random_data(16 * 31 * 31, 1);
    for (auto& x : gram) x *= 0.01;
    auto deriv = random_data(16, 2);
    std::vector<double> out(16 * 31 * 31);
    check(::branched_sig_kernel_backprop_d(
        gram.data(), out.data(), deriv.data(), nullptr,
        16, 3, 32, 32, 3, 0, 0, false),
        "branched_sig_kernel_backprop_d");
    for (auto _ : state) {
        ::branched_sig_kernel_backprop_d(
            gram.data(), out.data(), deriv.data(), nullptr,
            16, 3, 32, 32, 3, 0, 0, false);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_branched_sig_kernel_backprop)->Unit(benchmark::kMicrosecond);

// The infinite-depth benchmarks run the same steps as the Python functions on
// 16 pairs of paths with 31 segments in dimension 3: fit one scale per path,
// then solve the pairs. The backward passes reuse the scales and the state of
// the forward pass, and differentiate through the scales.
constexpr uint64_t POLY_BATCH = 16, POLY_DIM = 3, POLY_LENGTH = 32, POLY_SEGMENTS = POLY_LENGTH - 1;

template<typename T>
struct PolyPairs {
    std::vector<T> path[2], fit[2], gain, out, state;

    PolyPairs() : gain(POLY_BATCH), out(POLY_BATCH), state(POLY_BATCH * POLY_LENGTH * POLY_LENGTH) {
        for (int side = 0; side < 2; ++side) {
            const auto steps = random_data(POLY_BATCH * POLY_LENGTH * POLY_DIM, side + 1);
            path[side].assign(steps.size(), T(0));
            fit[side].resize(2 * POLY_BATCH);
            for (uint64_t k = 0; k < steps.size(); ++k)
                if (k / POLY_DIM % POLY_LENGTH) path[side][k] = path[side][k - POLY_DIM] + T(0.1 * steps[k]);
        }
    }

    void fit_scales(int side) {
        std::vector<T> gram(POLY_BATCH * POLY_SEGMENTS * POLY_SEGMENTS), dx(POLY_SEGMENTS * POLY_DIM);
        for (uint64_t b = 0; b < POLY_BATCH; ++b) {
            const T* x = path[side].data() + b * POLY_LENGTH * POLY_DIM;
            T* to = gram.data() + b * POLY_SEGMENTS * POLY_SEGMENTS;
            for (uint64_t k = 0; k < dx.size(); ++k) dx[k] = x[k + POLY_DIM] - x[k];
            for (uint64_t i = 0; i < POLY_SEGMENTS; ++i)
                for (uint64_t j = 0; j < POLY_SEGMENTS; ++j)
                    for (uint64_t c = 0; c < POLY_DIM; ++c)
                        to[i * POLY_SEGMENTS + j] += dx[i * POLY_DIM + c] * dx[j * POLY_DIM + c];
        }
        int rc;
        if constexpr (std::is_same_v<T, float>) rc = ::branched_sig_kernel_polynomial_scale_f(gram.data(), fit[side].data(), POLY_BATCH, POLY_SEGMENTS);
        else rc = ::branched_sig_kernel_polynomial_scale_d(gram.data(), fit[side].data(), POLY_BATCH, POLY_SEGMENTS);
        check(rc, "branched_sig_kernel_polynomial_scale");
    }

    void forward() {
        fit_scales(0);
        fit_scales(1);
        for (uint64_t b = 0; b < POLY_BATCH; ++b) gain[b] = fit[0][2 * b] * fit[1][2 * b];
        int rc;
        if constexpr (std::is_same_v<T, float>) rc = ::branched_sig_kernel_polynomial_paths_f(path[0].data(), path[1].data(), out.data(), state.data(),
            POLY_BATCH, POLY_DIM, POLY_LENGTH, POLY_LENGTH, false, 0, T(1), gain.data());
        else rc = ::branched_sig_kernel_polynomial_paths_d(path[0].data(), path[1].data(), out.data(), state.data(),
            POLY_BATCH, POLY_DIM, POLY_LENGTH, POLY_LENGTH, false, 0, T(1), gain.data());
        check(rc, "branched_sig_kernel_polynomial_paths");
    }
};

// dL/dpath = grad - pull / (self_pull + 6 a^2) self_grad, from 4 - 3 a^2 = K(a x, a x) at the active prefix.
static void add_scale_gradient(std::vector<double>& grad, const std::vector<double>& pull, const std::vector<double>& fit,
                               const std::vector<double>* self_grad, const std::vector<double>* self_pull) {
    const uint64_t size = grad.size() / POLY_BATCH;
    for (uint64_t b = 0; b < POLY_BATCH; ++b) {
        const double a = fit[2 * b], ratio = pull[b] / (self_pull[0][b] + self_pull[1][b] + 6. * a * a);
        for (uint64_t k = b * size; k < (b + 1) * size; ++k) grad[k] -= ratio * (self_grad[0][k] + self_grad[1][k]);
    }
}

// Seeds the self-kernel at the active prefix of every path.
static std::vector<double> active_seed(const std::vector<double>& fit) {
    std::vector<double> seed(POLY_BATCH * POLY_LENGTH * POLY_LENGTH);
    for (uint64_t b = 0; b < POLY_BATCH; ++b)
        seed[b * POLY_LENGTH * POLY_LENGTH + static_cast<uint64_t>(fit[2 * b + 1]) * (POLY_LENGTH + 1)] = 1.;
    return seed;
}

static void poly_backward(const PolyPairs<double>& p, const std::vector<double>& deriv, std::vector<double>* grad) {
    std::vector<double> pull(POLY_BATCH);
    check(::branched_sig_kernel_polynomial_paths_backprop_d(p.path[0].data(), p.path[1].data(), deriv.data(), p.state.data(),
        grad[0].data(), grad[1].data(), POLY_BATCH, POLY_DIM, POLY_LENGTH, POLY_LENGTH, false, 0, 1., p.gain.data(), pull.data()),
        "branched_sig_kernel_polynomial_paths_backprop_d");
    for (int side = 0; side < 2; ++side) {
        const auto& x = p.path[side];
        const auto seed = active_seed(p.fit[side]);
        std::vector<double> gain(POLY_BATCH), self_grad[2], self_pull[2];
        for (uint64_t b = 0; b < POLY_BATCH; ++b) gain[b] = p.fit[side][2 * b] * p.fit[side][2 * b];
        for (auto& g : self_grad) g.resize(x.size());
        for (auto& g : self_pull) g.resize(POLY_BATCH);
        check(::branched_sig_kernel_polynomial_paths_backprop_d(x.data(), x.data(), seed.data(), nullptr,
            self_grad[0].data(), self_grad[1].data(), POLY_BATCH, POLY_DIM, POLY_LENGTH, POLY_LENGTH, true, 0, 1., gain.data(), self_pull[0].data()),
            "branched_sig_kernel_polynomial_paths_backprop_d");
        self_pull[1] = self_pull[0];
        add_scale_gradient(grad[side], pull, p.fit[side], self_grad, self_pull);
    }
}

static void BM_branched_sig_kernel_poly(benchmark::State& state) {
    PolyPairs<double> pairs;
    pairs.forward();
    for (auto _ : state) {
        pairs.forward();
        benchmark::DoNotOptimize(pairs.out.data());
    }
}
BENCHMARK(BM_branched_sig_kernel_poly)->Unit(benchmark::kMicrosecond);

static void BM_branched_sig_kernel_poly_float32(benchmark::State& state) {
    PolyPairs<float> pairs;
    pairs.forward();
    for (auto _ : state) {
        pairs.forward();
        benchmark::DoNotOptimize(pairs.out.data());
    }
}
BENCHMARK(BM_branched_sig_kernel_poly_float32)->Unit(benchmark::kMicrosecond);

static void BM_branched_sig_kernel_poly_backprop(benchmark::State& state) {
    PolyPairs<double> pairs;
    pairs.forward();
    const auto deriv = random_data(POLY_BATCH, 3);
    std::vector<double> grad[2] = { pairs.path[0], pairs.path[1] };
    poly_backward(pairs, deriv, grad);
    for (auto _ : state) {
        poly_backward(pairs, deriv, grad);
        benchmark::DoNotOptimize(grad[0].data());
    }
}
BENCHMARK(BM_branched_sig_kernel_poly_backprop)->Unit(benchmark::kMicrosecond);

// The same paths with corrections of level 2, at the default order.
struct CorrectedPolyPairs {
    static constexpr uint64_t WIDTH = POLY_DIM + POLY_DIM * POLY_DIM, ORDER = 2;
    std::vector<double> gen[2], scaled[2], fit[2], out;

    CorrectedPolyPairs() : out(POLY_BATCH) {
        const PolyPairs<double> pairs;
        for (int side = 0; side < 2; ++side) {
            const auto correction = random_data(POLY_BATCH * POLY_SEGMENTS * WIDTH, side + 4);
            gen[side].resize(correction.size());
            fit[side].resize(2 * POLY_BATCH);
            for (uint64_t k = 0; k < correction.size(); ++k) {
                const uint64_t row = k / WIDTH, c = k % WIDTH, x = (row + row / POLY_SEGMENTS) * POLY_DIM + c;
                gen[side][k] = c < POLY_DIM ? pairs.path[side][x + POLY_DIM] - pairs.path[side][x] : 0.01 * correction[k];
            }
            scaled[side] = gen[side];
        }
    }

    void forward() {
        for (int side = 0; side < 2; ++side) {
            check(::branched_sig_kernel_polynomial_corrected_scale_d(gen[side].data(), fit[side].data(),
                POLY_BATCH, POLY_SEGMENTS, POLY_DIM, 2, ORDER), "branched_sig_kernel_polynomial_corrected_scale_d");
            for (uint64_t k = 0; k < gen[side].size(); ++k) {
                const double a = fit[side][k / (WIDTH * POLY_SEGMENTS) * 2];
                scaled[side][k] = gen[side][k] * (k % WIDTH < POLY_DIM ? a : a * a);
            }
        }
        check(::branched_sig_kernel_polynomial_corrected_d(scaled[0].data(), scaled[1].data(), out.data(),
            POLY_BATCH, POLY_DIM, 2, POLY_SEGMENTS, POLY_SEGMENTS, ORDER, false), "branched_sig_kernel_polynomial_corrected_d");
    }

    // Gradients with respect to the increments of the unscaled paths.
    void backward(const std::vector<double>& deriv, std::vector<double>* grad) const {
        std::vector<double> pull[2] = { deriv, deriv };
        check(::branched_sig_kernel_polynomial_corrected_backprop_d(scaled[0].data(), scaled[1].data(), deriv.data(),
            grad[0].data(), grad[1].data(), pull[0].data(), pull[1].data(),
            POLY_BATCH, POLY_DIM, 2, POLY_SEGMENTS, POLY_SEGMENTS, ORDER, false), "branched_sig_kernel_polynomial_corrected_backprop_d");
        for (int side = 0; side < 2; ++side) {
            const auto seed = active_seed(fit[side]);
            std::vector<double> self_grad[2] = { grad[side], grad[side] }, self_pull[2] = { deriv, deriv };
            check(::branched_sig_kernel_polynomial_corrected_backprop_d(scaled[side].data(), scaled[side].data(), seed.data(),
                self_grad[0].data(), self_grad[1].data(), self_pull[0].data(), self_pull[1].data(),
                POLY_BATCH, POLY_DIM, 2, POLY_SEGMENTS, POLY_SEGMENTS, ORDER, true), "branched_sig_kernel_polynomial_corrected_backprop_d");
            add_scale_gradient(grad[side], pull[side], fit[side], self_grad, self_pull);
            for (uint64_t k = 0; k < grad[side].size(); ++k) grad[side][k] *= fit[side][k / (POLY_SEGMENTS * POLY_DIM) * 2];
        }
    }
};

static void BM_branched_sig_kernel_poly_corrected(benchmark::State& state) {
    CorrectedPolyPairs pairs;
    pairs.forward();
    for (auto _ : state) {
        pairs.forward();
        benchmark::DoNotOptimize(pairs.out.data());
    }
}
BENCHMARK(BM_branched_sig_kernel_poly_corrected)->Unit(benchmark::kMicrosecond);

static void BM_branched_sig_kernel_poly_corrected_backprop(benchmark::State& state) {
    CorrectedPolyPairs pairs;
    pairs.forward();
    const auto deriv = random_data(POLY_BATCH, 3);
    std::vector<double> grad[2];
    for (auto& g : grad) g.resize(POLY_BATCH * POLY_SEGMENTS * POLY_DIM);
    pairs.backward(deriv, grad);
    for (auto _ : state) {
        pairs.backward(deriv, grad);
        benchmark::DoNotOptimize(grad[0].data());
    }
}
BENCHMARK(BM_branched_sig_kernel_poly_corrected_backprop)->Unit(benchmark::kMicrosecond);

// =========================================================================
// Branched sig / backprop / combine / combine_backprop
// =========================================================================

static void BM_branched_sig_length(benchmark::State& state) {
    uint64_t blen = 0;
    for (auto _ : state) {
        for (uint64_t i = 0; i < 16384; ++i) {
            blen ^= ::branched_sig_length(3, 8, false);
            blen ^= ::branched_sig_length(3, 8, true);
        }
        benchmark::DoNotOptimize(blen);
    }
}
BENCHMARK(BM_branched_sig_length)->Unit(benchmark::kMicrosecond);

static void BM_prepare_branched_sig_coef(benchmark::State& state) {
    const auto tree_data = branched_coef_tree_data();
    for (auto _ : state) {
        clear_caches_outside_timing(state);
        check(::prepare_branched_sig_coef(
            tree_data.data(), tree_data.size(), 3, 3, 4, false),
            "prepare_branched_sig_coef");
    }
}
BENCHMARK(BM_prepare_branched_sig_coef)->Unit(benchmark::kMillisecond);

static void BM_branched_sig_coef(benchmark::State& state) {
    auto path = random_data(8 * 3 * 32, 1);
    const auto tree_data = branched_coef_tree_data();
    check(::prepare_branched_sig_coef(
        tree_data.data(), tree_data.size(), 3, 3, 4, false),
        "prepare_branched_sig_coef");
    std::vector<double> out(8 * tree_data[0]);
    check(::branched_sig_coef_d(
        path.data(), out.data(), tree_data.data(), tree_data.size(),
        8, 3, 32, 4), "branched_sig_coef_d");
    for (auto _ : state) {
        ::branched_sig_coef_d(
            path.data(), out.data(), tree_data.data(), tree_data.size(),
            8, 3, 32, 4);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_branched_sig_coef)->Unit(benchmark::kMicrosecond);

static void BM_branched_sig_coef_backprop(benchmark::State& state) {
    auto path = random_data(8 * 3 * 32, 1);
    const auto tree_data = branched_coef_tree_data();
    check(::prepare_branched_sig_coef(
        tree_data.data(), tree_data.size(), 3, 3, 4, false),
        "prepare_branched_sig_coef");
    std::vector<double> coefs(8 * tree_data[0]);
    auto derivs = random_data(8 * tree_data[0], 2);
    std::vector<double> out(8 * 3 * 32);
    check(::branched_sig_coef_d(
        path.data(), coefs.data(), tree_data.data(), tree_data.size(),
        8, 3, 32, 4), "branched_sig_coef_d");
    check(::branched_sig_coef_backprop_d(
        path.data(), out.data(), coefs.data(), derivs.data(),
        tree_data.data(), tree_data.size(), 8, 3, 32, 4),
        "branched_sig_coef_backprop_d");
    for (auto _ : state) {
        ::branched_sig_coef_backprop_d(
            path.data(), out.data(), coefs.data(), derivs.data(),
            tree_data.data(), tree_data.size(), 8, 3, 32, 4);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_branched_sig_coef_backprop)->Unit(benchmark::kMicrosecond);

static void BM_branched_sig(benchmark::State& state) {
    check(::prepare_branched_sig(3, 4, false, false), "prepare_branched_sig");
    const uint64_t blen = ::branched_sig_length(3, 4, false);
    auto path = random_data(8 * 3 * 32, 1);
    std::vector<double> out(8 * blen);
    for (auto _ : state) {
        ::branched_sig_d(path.data(), out.data(), 8, 3, 32, 4);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_branched_sig)->Unit(benchmark::kMicrosecond);

static void BM_branched_sig_correction(benchmark::State& state) {
    check(::prepare_branched_sig(3, 4, false, false), "prepare_branched_sig");
    const uint64_t blen = ::branched_sig_length(3, 4, false);
    auto path = random_data(8 * 3 * 32, 1);
    auto correction = random_data(3 * 3, 2);
    std::vector<double> out(8 * blen);
    check(::branched_sig_d(
        path.data(), out.data(), 8, 3, 32, 4, 1, false, false, 1.,
        false, true, correction.data(), correction.size()), "branched_sig_d");
    for (auto _ : state) {
        ::branched_sig_d(
            path.data(), out.data(), 8, 3, 32, 4, 1, false, false, 1.,
            false, true, correction.data(), correction.size());
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_branched_sig_correction)->Unit(benchmark::kMicrosecond);

static void BM_branched_sig_planar(benchmark::State& state) {
    check(::prepare_branched_sig(3, 4, true, false), "prepare_branched_sig");
    const uint64_t blen = ::branched_sig_length(3, 4, true);
    auto path = random_data(8 * 3 * 32, 1);
    std::vector<double> out(8 * blen);
    for (auto _ : state) {
        ::branched_sig_d(path.data(), out.data(), 8, 3, 32, 4, 1, false, false, 1., true);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_branched_sig_planar)->Unit(benchmark::kMicrosecond);

static void BM_branched_sig_backprop(benchmark::State& state) {
    check(::prepare_branched_sig(3, 4, false, false), "prepare_branched_sig");
    const uint64_t blen = ::branched_sig_length(3, 4, false);
    auto path = random_data(8 * 3 * 32, 1);
    auto bsig = random_data(8 * blen, 2);
    auto bsig_derivs = random_data(8 * blen, 3);
    std::vector<double> out(8 * 3 * 32);
    for (auto _ : state) {
        ::branched_sig_backprop_d(path.data(), out.data(), bsig_derivs.data(),
                                  bsig.data(), 8, 3, 32, 4);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_branched_sig_backprop)->Unit(benchmark::kMicrosecond);

static void BM_branched_sig_backprop_planar(benchmark::State& state) {
    check(::prepare_branched_sig(3, 4, true, false), "prepare_branched_sig");
    const uint64_t blen = ::branched_sig_length(3, 4, true);
    auto path = random_data(8 * 3 * 32, 1);
    auto bsig = random_data(8 * blen, 2);
    auto bsig_derivs = random_data(8 * blen, 3);
    std::vector<double> out(8 * 3 * 32);
    for (auto _ : state) {
        ::branched_sig_backprop_d(
            path.data(), out.data(), bsig_derivs.data(), bsig.data(),
            8, 3, 32, 4, 1, false, false, 1., true);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_branched_sig_backprop_planar)
    ->Unit(benchmark::kMicrosecond);

static void BM_branched_sig_backprop_correction(benchmark::State& state) {
    check(::prepare_branched_sig(3, 4, false, false), "prepare_branched_sig");
    const uint64_t blen = ::branched_sig_length(3, 4, false);
    auto path = random_data(8 * 3 * 32, 1);
    auto bsig = random_data(8 * blen, 2);
    auto bsig_derivs = random_data(8 * blen, 3);
    auto correction = random_data(3 * 3, 4);
    std::vector<double> out(8 * 3 * 32);
    check(::branched_sig_backprop_d(
        path.data(), out.data(), bsig_derivs.data(), bsig.data(),
        8, 3, 32, 4, 1, false, false, 1., false, true,
        correction.data(), correction.size()), "branched_sig_backprop_d");
    for (auto _ : state) {
        ::branched_sig_backprop_d(
            path.data(), out.data(), bsig_derivs.data(), bsig.data(),
            8, 3, 32, 4, 1, false, false, 1., false, true,
            correction.data(), correction.size());
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_branched_sig_backprop_correction)->Unit(benchmark::kMicrosecond);

static void BM_branched_sig_to_log_sig(benchmark::State& state) {
    constexpr uint64_t batch_size = 256;
    check(::prepare_branched_log_sig(3, 5, 0, false, false),
          "prepare_branched_log_sig");
    const uint64_t blen = ::branched_sig_length(3, 5, false);
    auto bsig = random_data(batch_size * blen, 1);
    std::vector<double> out(batch_size * blen);
    check(::branched_sig_to_log_sig_d(
        bsig.data(), out.data(), batch_size, 3, 5, 0, 1, false, true),
        "branched_sig_to_log_sig_d");
    for (auto _ : state) {
        ::branched_sig_to_log_sig_d(
            bsig.data(), out.data(), batch_size, 3, 5, 0, 1, false, true);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_branched_sig_to_log_sig)
    ->Unit(benchmark::kMicrosecond);

static void BM_branched_sig_to_log_sig_planar(benchmark::State& state) {
    const int method = static_cast<int>(state.range(0));
    check(::prepare_branched_log_sig(3, 4, method, true, false),
          "prepare_branched_log_sig");
    const uint64_t blen = ::branched_sig_length(3, 4, true);
    const uint64_t out_len = method == 0
        ? blen
        : ::branched_log_sig_length(3, 4, true);
    auto bsig = random_data(64 * blen, 1);
    std::vector<double> out(64 * out_len);
    check(::branched_sig_to_log_sig_d(
        bsig.data(), out.data(), 64, 3, 4, method, 1, true, true),
        "branched_sig_to_log_sig_d");
    for (auto _ : state) {
        ::branched_sig_to_log_sig_d(
            bsig.data(), out.data(), 64, 3, 4, method, 1, true, true);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_branched_sig_to_log_sig_planar)
    ->Arg(0)->Arg(1)->Arg(2)->Unit(benchmark::kMicrosecond);

static void BM_branched_log_sig_from_path_planar_method_3(
        benchmark::State& state) {
    check(::prepare_branched_log_sig(3, 4, 3, true, false),
          "prepare_branched_log_sig");
    const uint64_t out_len = ::branched_log_sig_length(3, 4, true);
    auto path = random_data(64 * 32 * 3, 1);
    std::vector<double> out(64 * out_len);
    check(::branched_log_sig_from_path_d(
        path.data(), out.data(), 64, 32, 3, 4, 1),
        "branched_log_sig_from_path_d");
    for (auto _ : state) {
        ::branched_log_sig_from_path_d(
            path.data(), out.data(), 64, 32, 3, 4, 1);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_branched_log_sig_from_path_planar_method_3)
    ->Unit(benchmark::kMicrosecond);

static void BM_branched_sig_to_log_sig_backprop(benchmark::State& state) {
    constexpr uint64_t batch_size = 128;
    check(::prepare_branched_log_sig(3, 5, 0, false, false),
          "prepare_branched_log_sig");
    const uint64_t blen = ::branched_sig_length(3, 5, false);
    auto bsig = random_data(batch_size * blen, 1);
    auto derivs = random_data(batch_size * blen, 2);
    std::vector<double> out(batch_size * blen);
    check(::branched_sig_to_log_sig_backprop_d(
        bsig.data(), derivs.data(), out.data(), batch_size, 3, 5,
        0, 1, false, true),
        "branched_sig_to_log_sig_backprop_d");
    for (auto _ : state) {
        ::branched_sig_to_log_sig_backprop_d(
            bsig.data(), derivs.data(), out.data(), batch_size, 3, 5,
            0, 1, false, true);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_branched_sig_to_log_sig_backprop)
    ->Unit(benchmark::kMicrosecond);

static void BM_branched_sig_to_log_sig_backprop_planar(
        benchmark::State& state) {
    const int method = static_cast<int>(state.range(0));
    check(::prepare_branched_log_sig(3, 4, method, true, false),
          "prepare_branched_log_sig");
    const uint64_t blen = ::branched_sig_length(3, 4, true);
    const uint64_t out_len = method == 0
        ? blen
        : ::branched_log_sig_length(3, 4, true);
    auto bsig = random_data(64 * blen, 1);
    auto derivs = random_data(64 * out_len, 2);
    std::vector<double> out(64 * blen);
    check(::branched_sig_to_log_sig_backprop_d(
        bsig.data(), derivs.data(), out.data(), 64, 3, 4,
        method, 1, true, true),
        "branched_sig_to_log_sig_backprop_d");
    for (auto _ : state) {
        ::branched_sig_to_log_sig_backprop_d(
            bsig.data(), derivs.data(), out.data(), 64, 3, 4,
            method, 1, true, true);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_branched_sig_to_log_sig_backprop_planar)
    ->Arg(0)->Arg(1)->Arg(2)->Unit(benchmark::kMicrosecond);

static void BM_branched_log_sig_from_path_backprop_planar_method_3(
        benchmark::State& state) {
    check(::prepare_branched_log_sig(3, 4, 3, true, false),
          "prepare_branched_log_sig");
    const uint64_t out_len = ::branched_log_sig_length(3, 4, true);
    auto path = random_data(64 * 32 * 3, 1);
    auto derivs = random_data(64 * out_len, 2);
    std::vector<double> path_derivs(64 * 32 * 3);
    check(::branched_log_sig_from_path_backprop_d(
        derivs.data(), path_derivs.data(), path.data(),
        64, 32, 3, 4, 1),
        "branched_log_sig_from_path_backprop_d");
    for (auto _ : state) {
        ::branched_log_sig_from_path_backprop_d(
            derivs.data(), path_derivs.data(), path.data(),
            64, 32, 3, 4, 1);
        benchmark::DoNotOptimize(path_derivs.data());
    }
}
BENCHMARK(BM_branched_log_sig_from_path_backprop_planar_method_3)
    ->Unit(benchmark::kMicrosecond);

static void BM_branched_sig_combine(benchmark::State& state) {
    check(::prepare_branched_sig(3, 4, false, false), "prepare_branched_sig");
    const uint64_t blen = ::branched_sig_length(3, 4, false);
    auto bsig1 = random_data(64 * blen, 1);
    auto bsig2 = random_data(64 * blen, 2);
    std::vector<double> out(64 * blen);
    for (auto _ : state) {
        ::branched_sig_combine_d(bsig1.data(), bsig2.data(), out.data(), 64, 3, 4);
        benchmark::DoNotOptimize(out.data());
    }
}
BENCHMARK(BM_branched_sig_combine)->Unit(benchmark::kMicrosecond);

static void BM_branched_sig_combine_backprop(benchmark::State& state) {
    check(::prepare_branched_sig(3, 4, false, false), "prepare_branched_sig");
    const uint64_t blen = ::branched_sig_length(3, 4, false);
    auto bsig1 = random_data(64 * blen, 1);
    auto bsig2 = random_data(64 * blen, 2);
    auto derivs = random_data(64 * blen, 3);
    std::vector<double> out1(64 * blen);
    std::vector<double> out2(64 * blen);
    for (auto _ : state) {
        ::branched_sig_combine_backprop_d(bsig1.data(), bsig2.data(),
                                          derivs.data(), out1.data(),
                                          out2.data(), 64, 3, 4);
        benchmark::DoNotOptimize(out1.data());
    }
}
BENCHMARK(BM_branched_sig_combine_backprop)->Unit(benchmark::kMicrosecond);

BENCHMARK_MAIN();
