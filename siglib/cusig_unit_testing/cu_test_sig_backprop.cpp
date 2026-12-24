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

void check_per_word_horner_degree(uint64_t degree) {
    const uint64_t dimension = 2;
    const uint64_t length = 4;
    const uint64_t sig_len = sig_length_(dimension, degree);
    std::vector<double> path = {
        0.1, -0.2, 0.4, 0.3, -0.1, 0.7, 0.5, -0.4
    };
    std::vector<double> weights(sig_len);
    for (uint64_t i = 0; i < sig_len; ++i) {
        weights[i] = static_cast<double>(static_cast<int>(i % 17) - 8) * 0.001;
    }

    DeviceBuffer<double> d_path(path);
    DeviceBuffer<double> d_sig(sig_len);
    DeviceBuffer<double> d_weights(weights);
    DeviceBuffer<double> d_path_grad(path.size());

    EXPECT_EQ(0, signature_cuda_d(
        d_path.data(), d_sig.data(), 1, dimension, length, degree,
        false, false, 1., true));
    std::vector<double> horner_sig = d_sig.download();

    d_sig.upload(horner_sig);
    EXPECT_EQ(0, sig_backprop_cuda_d(
        d_path.data(), d_path_grad.data(), d_weights.data(), d_sig.data(), 1, dimension, length, degree));
    std::vector<double> path_grad = d_path_grad.download();

    const double eps = 1e-6;
    std::vector<double> shifted_sig(sig_len);
    for (uint64_t coord = 0; coord < path.size(); ++coord) {
        double losses[2] = { 0., 0. };
        for (int direction = -1; direction <= 1; direction += 2) {
            path[coord] += direction * eps;
            d_path.upload(path);
            EXPECT_EQ(0, signature_cuda_d(
                d_path.data(), d_sig.data(), 1, dimension, length, degree,
                false, false, 1.));
            d_sig.download(shifted_sig);
            for (uint64_t i = 0; i < sig_len; ++i) {
                losses[(direction + 1) / 2] += weights[i] * shifted_sig[i];
            }
            path[coord] -= direction * eps;
        }
        const double expected = (losses[1] - losses[0]) / (2 * eps);
        EXPECT_NEAR(expected, path_grad[coord], 2e-6);
    }
}

// Degree 0 or length <= 1: output should be all zeros
TEST(sigBackpropDoubleTest, TrivialDegree0) {
    auto f = sig_backprop_cuda_d;
    uint64_t dimension = 2, length = 3, degree = 0;
    std::vector<double> path = { 0., 0., 1., 1., 2., 2. };
    std::vector<double> sig = { 1. };
    std::vector<double> sig_derivs = { 1. };
    std::vector<double> expected_out(dimension * length, 0.);
    check_backprop_result(f, path, sig, sig_derivs, expected_out, dimension, length, degree, false, false, 1.);
}

TEST(sigBackpropDoubleTest, TrivialLength1) {
    auto f = sig_backprop_cuda_d;
    uint64_t dimension = 2, length = 1, degree = 3;
    std::vector<double> path = { 1., 2. };
    std::vector<double> sig = { 1., 0., 0. };
    std::vector<double> sig_derivs = { 1., 1., 1. };
    std::vector<double> expected_out(dimension * length, 0.);
    check_backprop_result(f, path, sig, sig_derivs, expected_out, dimension, length, degree, false, false, 1.);
}

TEST(sigBackpropDoubleTest, Degree1Dim1) {
    auto f = sig_backprop_cuda_d;
    uint64_t dimension = 1, length = 3, degree = 1;
    std::vector<double> path = { 0., 1., 3. };
    std::vector<double> sig = { 1., 3. };
    std::vector<double> sig_derivs = { 0., 2. };
    std::vector<double> expected_out = { -2., 0., 2. };
    check_backprop_result(f, path, sig, sig_derivs, expected_out, dimension, length, degree, false, false, 1.);
}

TEST(sigBackpropDoubleTest, Degree1Dim2) {
    auto f = sig_backprop_cuda_d;
    uint64_t dimension = 2, length = 3, degree = 1;
    std::vector<double> path = { 0., 0., 1., 2., 3., 5. };
    std::vector<double> sig = { 1., 3., 5. };
    std::vector<double> sig_derivs = { 0., 1., 1. };
    std::vector<double> expected_out = { -1., -1., 0., 0., 1., 1. };
    check_backprop_result(f, path, sig, sig_derivs, expected_out, dimension, length, degree, false, false, 1.);
}

TEST(sigBackpropDoubleTest, Degree2Dim1) {
    auto f = sig_backprop_cuda_d;
    uint64_t dimension = 1, length = 3, degree = 2;
    std::vector<double> path = { 0., 1., 2. };
    std::vector<double> sig = { 1., 2., 2. };
    std::vector<double> sig_derivs = { 0., 0., 1. };
    std::vector<double> expected_out = { -2., 0., 2. };
    check_backprop_result(f, path, sig, sig_derivs, expected_out, dimension, length, degree, false, false, 1.);
}

TEST(sigBackpropDoubleTest, Degree2Dim2) {
    auto f = sig_backprop_cuda_d;
    uint64_t dimension = 2, length = 2, degree = 2;
    std::vector<double> path = { 0., 0., 1., 2. };
    std::vector<double> sig = { 1., 1., 2., 0.5, 1., 1., 2. };
    std::vector<double> sig_derivs = { 0., 1., 0., 0., 0., 0., 0. };
    std::vector<double> expected_out = { -1., 0., 1., 0. };
    check_backprop_result(f, path, sig, sig_derivs, expected_out, dimension, length, degree, false, false, 1.);
}

TEST(sigBackpropDoubleTest, FixedDegreeHorner) {
    check_per_word_horner_degree(8);
}

TEST(sigBackpropDoubleTest, GenericDegreeHorner) {
    check_per_word_horner_degree(13);
}

TEST(sigBackpropDoubleTest, CorrectionSingleSegment) {
    uint64_t dimension = 1, length = 2, degree = 4;
    std::vector<double> path = { 0., 3. };
    std::vector<double> correction = { 2. };
    std::vector<double> sig = { 1., 3., 6.5, 10.5, 14.375 };
    std::vector<double> sig_derivs(sig.size(), 1.);
    std::vector<double> expected_out = { -21., 21. };
    std::vector<double> out(expected_out.size() + 1, 0.);
    out[expected_out.size()] = -1.;

    DeviceBuffer<double> d_path(path);
    DeviceBuffer<double> d_out(out);
    DeviceBuffer<double> d_sig(sig);
    DeviceBuffer<double> d_sig_derivs(sig_derivs);
    DeviceBuffer<double> d_correction(correction);

    int err = sig_backprop_cuda_d(d_path.data(), d_out.data(), d_sig_derivs.data(), d_sig.data(), (uint64_t)1, dimension, length, degree,
        false, false, 1., true, d_correction.data(), correction.size(), 0, 0);
    EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
    d_out.download(out);

    EXPECT_EQ(0, err);
    for (uint64_t i = 0; i < expected_out.size(); ++i)
        EXPECT_TRUE(std::abs(expected_out[i] - out[i]) < DOUBLE_EPSILON);
    EXPECT_TRUE(std::abs(-1. - out[expected_out.size()]) < DOUBLE_EPSILON);
}

TEST(sigBackpropDoubleTest, ErrorDimension0) {
    int err = sig_backprop_cuda_d(nullptr, nullptr, nullptr, nullptr, (uint64_t)1, 0, 3, 2, false, false, 1., true, nullptr, 0, 0, 0);
    EXPECT_NE(0, err);
}

TEST(sigBackpropFloatTest, Degree1Dim2Float) {
    auto f = sig_backprop_cuda_f;
    uint64_t dimension = 2, length = 3, degree = 1;
    std::vector<float> path = { 0.f, 0.f, 1.f, 2.f, 3.f, 5.f };
    std::vector<float> sig = { 1.f, 3.f, 5.f };
    std::vector<float> sig_derivs = { 0.f, 1.f, 1.f };
    std::vector<float> expected_out = { -1.f, -1.f, 0.f, 0.f, 1.f, 1.f };
    check_backprop_result(f, path, sig, sig_derivs, expected_out, dimension, length, degree, false, false, 1.f);
}

TEST(sigBackpropFloatTest, Degree2Dim1Float) {
    auto f = sig_backprop_cuda_f;
    uint64_t dimension = 1, length = 3, degree = 2;
    std::vector<float> path = { 0.f, 1.f, 2.f };
    std::vector<float> sig = { 1.f, 2.f, 2.f };
    std::vector<float> sig_derivs = { 0.f, 0.f, 1.f };
    std::vector<float> expected_out = { -2.f, 0.f, 2.f };
    check_backprop_result(f, path, sig, sig_derivs, expected_out, dimension, length, degree, false, false, 1.f);
}

TEST(batchSigBackpropTest, BatchDegree1) {
    auto f = sig_backprop_cuda_d;
    uint64_t dimension = 2, length = 3, degree = 1;
    // Two identical batch elements
    std::vector<double> path = {
        0., 0., 1., 2., 3., 5.,
        0., 0., 1., 2., 3., 5.
    };
    std::vector<double> sig = {
        1., 3., 5.,
        1., 3., 5.
    };
    std::vector<double> sig_derivs = {
        0., 1., 1.,
        0., 1., 1.
    };
    std::vector<double> expected_out = {
        -1., -1., 0., 0., 1., 1.,
        -1., -1., 0., 0., 1., 1.
    };
    check_batch_backprop_result(f, path, sig, sig_derivs, expected_out,
        (uint64_t)2, dimension, length, degree, false, false, 1.);
}
