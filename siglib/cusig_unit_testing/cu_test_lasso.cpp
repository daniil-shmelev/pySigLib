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

#include "cu_test_helpers.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

template<typename T>
struct CudaLassoTestResult {
    SigLassoShape shape{};
    SigLassoStats stats{};
    std::vector<uint64_t> letters, offsets, converged, iterations;
    DeviceBuffer<T> d_coef, d_intercept, d_obj, d_gap, d_kkt, d_sig;
    uint64_t samples = 0;
};

template<typename T>
int test_cuda_allocator(void* raw_ctx, const SigLassoShape* shape, SigLassoOutput* out) noexcept {
    auto* ctx = static_cast<CudaLassoTestResult<T>*>(raw_ctx);
    try {
        ctx->shape = *shape;
        ctx->stats = shape->stats;
        ctx->letters.resize(shape->letters);
        ctx->offsets.resize(shape->words + 1);
        ctx->converged.resize(shape->targets);
        ctx->iterations.resize(shape->targets);
        ctx->d_coef = DeviceBuffer<T>(shape->words * shape->targets);
        ctx->d_intercept = DeviceBuffer<T>(shape->targets);
        ctx->d_obj = DeviceBuffer<T>(shape->targets);
        ctx->d_gap = DeviceBuffer<T>(shape->targets);
        ctx->d_kkt = DeviceBuffer<T>(shape->targets);
        ctx->d_sig = DeviceBuffer<T>(ctx->samples * shape->words);

        out->letters = ctx->letters.empty() ? nullptr : ctx->letters.data();
        out->offsets = ctx->offsets.data();
        out->converged = ctx->converged.data();
        out->iterations = ctx->iterations.data();
        out->coefficients = ctx->d_coef.empty() ? nullptr : ctx->d_coef.data();
        out->intercepts = ctx->d_intercept.data();
        out->objectives = ctx->d_obj.data();
        out->gaps = ctx->d_gap.data();
        out->kkt = ctx->d_kkt.data();
        out->signatures = ctx->d_sig.empty() ? nullptr : ctx->d_sig.data();
        out->stats = &ctx->stats;
        return 0;
    } catch (...) {
        return 1;
    }
}

template<typename T>
void run_cuda_lasso_basic_and_predict() {
    const uint64_t n = 48, length = 8, dim = 4, degree = 3, targets = 2;
    std::vector<T> paths(n * length * dim);
    for (uint64_t i = 0; i < n; ++i) {
        for (uint64_t t = 0; t < length; ++t) {
            for (uint64_t c = 0; c < dim; ++c) {
                double prev = t ? static_cast<double>(paths[(i * length + t - 1) * dim + c]) : 0.0;
                double inc = 0.25 * std::sin(static_cast<double>(i * 17 + t * 5 + c * 3 + 1));
                paths[(i * length + t) * dim + c] = static_cast<T>(prev + inc);
            }
        }
    }
    std::vector<T> y(n * targets);
    for (uint64_t i = 0; i < n; ++i) {
        double dx0 = static_cast<double>(paths[(i * length + length - 1) * dim + 0] - paths[i * length * dim + 0]);
        double dx1 = static_cast<double>(paths[(i * length + length - 1) * dim + 1] - paths[i * length * dim + 1]);
        y[i * targets + 0] = static_cast<T>(1.5 * dx0 - 0.5 * dx1 + 0.2);
        y[i * targets + 1] = static_cast<T>(-0.8 * dx1 + 0.3 * dx0 * dx0 - 0.1);
    }

    DeviceBuffer<T> d_path(paths), d_y(y);
    const double alphas[2] = {0.02, 0.02};
    const uint64_t offsets[1] = {0};
    SigLassoOptions opt{};
    opt.samples = n;
    opt.length = length;
    opt.dimension = dim;
    opt.degree = degree;
    opt.targets = targets;
    opt.max_iter = 500;
    opt.memory_limit = 0;
    opt.tolerance = std::is_same_v<T, float> ? 1e-5 : 1e-8;
    opt.n_jobs = 1;
    opt.intercept = 1;
    opt.single_precision = std::is_same_v<T, float> ? 1u : 0u;
    opt.loss = 0;

    CudaLassoTestResult<T> res;
    res.samples = n;
    int status = 0;
    if constexpr (std::is_same_v<T, float>) {
        status = sig_working_set_cuda_f(d_path.data(), d_y.data(), alphas, nullptr, offsets, 0, 0, &opt, &test_cuda_allocator<float>, &res);
    } else {
        status = sig_working_set_cuda_d(d_path.data(), d_y.data(), alphas, nullptr, offsets, 0, 0, &opt, &test_cuda_allocator<double>, &res);
    }
    ASSERT_EQ(0, status) << cusig_last_error_message();
    EXPECT_EQ(3u, res.stats.engine);
    EXPECT_EQ(0u, res.stats.full_transform_calls);
    ASSERT_GT(res.shape.words, 0u);
    for (uint64_t t = 0; t < targets; ++t) {
        EXPECT_EQ(1u, res.converged[t]);
    }
    auto kkt = res.d_kkt.download();
    for (uint64_t t = 0; t < targets; ++t) {
        EXPECT_LE(static_cast<double>(kkt[t]), opt.tolerance * 1.1);
    }

    // Predict on GPU and verify against signatures @ coef + intercept
    DeviceBuffer<T> d_pred(n * targets);
    if constexpr (std::is_same_v<T, float>) {
        status = sig_working_set_predict_cuda_f(
            d_path.data(), res.d_coef.data(), res.d_intercept.data(), d_pred.data(),
            res.letters.data(), res.offsets.data(), res.shape.words, &opt);
    } else {
        status = sig_working_set_predict_cuda_d(
            d_path.data(), res.d_coef.data(), res.d_intercept.data(), d_pred.data(),
            res.letters.data(), res.offsets.data(), res.shape.words, &opt);
    }
    ASSERT_EQ(0, status) << cusig_last_error_message();
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

    auto pred = d_pred.download();
    auto sigs = res.d_sig.download();
    auto coef = res.d_coef.download();
    auto intercept = res.d_intercept.download();
    const double tol = std::is_same_v<T, float> ? 1e-4 : 1e-10;
    for (uint64_t i = 0; i < n; ++i) {
        for (uint64_t t = 0; t < targets; ++t) {
            double expected = static_cast<double>(intercept[t]);
            for (uint64_t w = 0; w < res.shape.words; ++w)
                expected += static_cast<double>(sigs[i * res.shape.words + w]) * static_cast<double>(coef[w * targets + t]);
            EXPECT_NEAR(static_cast<double>(pred[i * targets + t]), expected, tol);
        }
    }
}

} // namespace

TEST(sigLassoCudaTest, VersionAndMask) {
    EXPECT_EQ(2, sig_working_set_version_cuda());
    EXPECT_EQ(0x0fu, sig_working_set_grid_loss_mask_cuda());
}

TEST(sigLassoCudaTest, FitAndPredictFloat) {
    run_cuda_lasso_basic_and_predict<float>();
}

TEST(sigLassoCudaTest, FitAndPredictDouble) {
    run_cuda_lasso_basic_and_predict<double>();
}

TEST(sigLassoCudaTest, ValidationErrors) {
    SigLassoOptions opt{};
    opt.samples = 4; opt.length = 3; opt.dimension = 2; opt.degree = 2; opt.targets = 1;
    opt.max_iter = 10; opt.tolerance = 1e-6; opt.n_jobs = 1; opt.intercept = 1;
    const double alpha = 0.1;
    const uint64_t offsets[1] = {0};
    EXPECT_EQ(2, sig_working_set_cuda_d(nullptr, nullptr, &alpha, nullptr, offsets, 0, 0, &opt, nullptr, nullptr));
    EXPECT_EQ(2, sig_working_set_predict_cuda_d(nullptr, nullptr, nullptr, nullptr, nullptr, offsets, 0, &opt));
}
