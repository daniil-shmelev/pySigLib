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

#include <gtest/gtest.h>
#include "cpsig.h"
#include <cmath>
#include <vector>

namespace {
struct LassoOutputBuf {
    std::vector<uint64_t> letters, offsets, converged, iterations;
    std::vector<double> coefficients, signatures, intercepts, objectives, gaps, kkt;
    SigLassoStats stats{};
};

int alloc_output_d(void* ctx, const SigLassoShape* shape, SigLassoOutput* out) {
    auto* b = static_cast<LassoOutputBuf*>(ctx);
    b->letters.resize(shape->letters);
    b->offsets.resize(shape->words + 1);
    b->coefficients.resize(shape->words * shape->targets);
    b->signatures.resize(shape->words * 16);
    b->intercepts.resize(shape->targets);
    b->objectives.resize(shape->targets);
    b->gaps.resize(shape->targets);
    b->kkt.resize(shape->targets);
    b->converged.resize(shape->targets);
    b->iterations.resize(shape->targets);
    out->letters = b->letters.data();
    out->offsets = b->offsets.data();
    out->coefficients = b->coefficients.data();
    out->signatures = b->signatures.data();
    out->intercepts = b->intercepts.data();
    out->objectives = b->objectives.data();
    out->gaps = b->gaps.data();
    out->kkt = b->kkt.data();
    out->converged = b->converged.data();
    out->iterations = b->iterations.data();
    out->stats = &b->stats;
    return 0;
}

TEST(SigLassoCABI, FitAndPredictRoundTrip) {
    constexpr uint64_t n = 16, l = 5, d = 3, m = 3;
    std::vector<double> path(n * l * d, 0.0);
    std::vector<double> y(n, 0.0);
    for (uint64_t i = 0; i < n; ++i) {
        for (uint64_t j = 0; j < l; ++j) {
            const double t = static_cast<double>(j) / (l - 1);
            const double s = static_cast<double>(i + 1) / n;
            path[(i * l + j) * d + 0] = s * t;
            path[(i * l + j) * d + 1] = std::sin(3.0 * s * t);
            path[(i * l + j) * d + 2] = s * s * t * t;
        }
        y[i] = 2.0 * path[(i * l + l - 1) * d + 0] - path[(i * l + l - 1) * d + 1];
    }
    SigLassoOptions opt{};
    opt.samples = n;
    opt.length = l;
    opt.dimension = d;
    opt.degree = m;
    opt.targets = 1;
    opt.max_iter = 200;
    opt.tolerance = 1e-8;
    opt.intercept = 1;
    opt.n_jobs = 2;

    double alpha = 0.05;
    LassoOutputBuf buf;
    ASSERT_EQ(sig_working_set_d(path.data(), y.data(), &alpha, nullptr, nullptr, 0, 0, &opt, alloc_output_d, &buf), 0);
    ASSERT_EQ(buf.converged[0], 1u);
    ASSERT_LE(buf.kkt[0], 1e-7);

    std::vector<double> pred(n, 0.0);
    const uint64_t n_words = buf.offsets.size() - 1;
    ASSERT_EQ(sig_working_set_predict_d(path.data(), buf.coefficients.data(), buf.intercepts.data(),
        pred.data(), buf.letters.data(), buf.offsets.data(), n_words, 0, &opt), 0);
    for (uint64_t i = 0; i < n; ++i) {
        double ref = buf.intercepts[0];
        for (uint64_t w = 0; w < n_words; ++w)
            ref += buf.signatures[i * n_words + w] * buf.coefficients[w];
        EXPECT_NEAR(pred[i], ref, 1e-12);
    }
}
} // namespace
