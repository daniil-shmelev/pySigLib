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

template<typename T>
void check_polynomial_sig_kernel_backprop_cuda_(bool return_grid) {
    const uint64_t batch_size = 2;
    const uint64_t length1 = 3;
    const uint64_t length2 = 4;
    const uint64_t order = 5;
    const uint64_t gram_size = batch_size * (length1 - 1) * (length2 - 1);
    const uint64_t output_stride = return_grid ? length1 * length2 : 1;
    const uint64_t state_size = 2 * gram_size * (order + 1);
    std::vector<T> gram = {
        static_cast<T>(0.04), static_cast<T>(-0.115), static_cast<T>(0.03),
        static_cast<T>(0.02), static_cast<T>(0.055), static_cast<T>(-0.07),
        static_cast<T>(-0.025), static_cast<T>(0.08), static_cast<T>(0.015),
        static_cast<T>(0.06), static_cast<T>(-0.045), static_cast<T>(0.09)
    };
    std::vector<T> output_derivs(batch_size * output_stride);
    for (uint64_t i = 0; i < output_derivs.size(); ++i)
        output_derivs[i] = static_cast<T>((static_cast<int>(i % 7) - 3) * 0.125);
    std::vector<T> analytic(gram_size);
    std::vector<T> regenerated(gram_size);

    T* device_gram = nullptr;
    T* device_out = nullptr;
    T* device_state = nullptr;
    T* device_output_derivs = nullptr;
    T* device_analytic = nullptr;
    T* device_regenerated = nullptr;
    ASSERT_EQ(cudaMalloc(&device_gram, gram_size * sizeof(T)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_out, batch_size * output_stride * sizeof(T)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_state, state_size * sizeof(T)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_output_derivs,
        output_derivs.size() * sizeof(T)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_analytic, gram_size * sizeof(T)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_regenerated, gram_size * sizeof(T)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_gram, gram.data(), gram_size * sizeof(T),
        cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_output_derivs, output_derivs.data(),
        output_derivs.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);

    int err = 0;
    if constexpr (std::is_same_v<T, float>) {
        err = sig_kernel_poly_cuda_f(device_gram, device_out, device_state,
            batch_size, 2, length1, length2, order, return_grid);
        EXPECT_EQ(err, 0);
        err = sig_kernel_poly_backprop_cuda_f(
            device_gram, device_analytic, device_output_derivs, device_state,
            batch_size, 2, length1, length2, order, return_grid);
        EXPECT_EQ(err, 0);
        err = sig_kernel_poly_backprop_cuda_f(
            device_gram, device_regenerated, device_output_derivs, nullptr,
            batch_size, 2, length1, length2, order, return_grid);
    }
    else {
        err = sig_kernel_poly_cuda_d(device_gram, device_out, device_state,
            batch_size, 2, length1, length2, order, return_grid);
        EXPECT_EQ(err, 0);
        err = sig_kernel_poly_backprop_cuda_d(
            device_gram, device_analytic, device_output_derivs, device_state,
            batch_size, 2, length1, length2, order, return_grid);
        EXPECT_EQ(err, 0);
        err = sig_kernel_poly_backprop_cuda_d(
            device_gram, device_regenerated, device_output_derivs, nullptr,
            batch_size, 2, length1, length2, order, return_grid);
    }
    EXPECT_EQ(err, 0);
    ASSERT_EQ(cudaMemcpy(analytic.data(), device_analytic,
        gram_size * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(regenerated.data(), device_regenerated,
        gram_size * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);

    const T epsilon = std::is_same_v<T, float>
        ? static_cast<T>(1e-3) : static_cast<T>(1e-6);
    std::vector<T> plus_output(batch_size * output_stride);
    std::vector<T> minus_output(batch_size * output_stride);
    for (uint64_t index = 0; index < gram_size; ++index) {
        const T original = gram[index];
        gram[index] = original + epsilon;
        ASSERT_EQ(cudaMemcpy(device_gram, gram.data(), gram_size * sizeof(T),
            cudaMemcpyHostToDevice), cudaSuccess);
        if constexpr (std::is_same_v<T, float>)
            err = sig_kernel_poly_cuda_f(device_gram, device_out, nullptr,
                batch_size, 2, length1, length2, order, return_grid);
        else
            err = sig_kernel_poly_cuda_d(device_gram, device_out, nullptr,
                batch_size, 2, length1, length2, order, return_grid);
        EXPECT_EQ(err, 0);
        ASSERT_EQ(cudaMemcpy(plus_output.data(), device_out,
            plus_output.size() * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);

        gram[index] = original - epsilon;
        ASSERT_EQ(cudaMemcpy(device_gram, gram.data(), gram_size * sizeof(T),
            cudaMemcpyHostToDevice), cudaSuccess);
        if constexpr (std::is_same_v<T, float>)
            err = sig_kernel_poly_cuda_f(device_gram, device_out, nullptr,
                batch_size, 2, length1, length2, order, return_grid);
        else
            err = sig_kernel_poly_cuda_d(device_gram, device_out, nullptr,
                batch_size, 2, length1, length2, order, return_grid);
        EXPECT_EQ(err, 0);
        ASSERT_EQ(cudaMemcpy(minus_output.data(), device_out,
            minus_output.size() * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
        gram[index] = original;

        T finite_difference = static_cast<T>(0);
        for (uint64_t i = 0; i < output_derivs.size(); ++i) {
            finite_difference += output_derivs[i]
                * (plus_output[i] - minus_output[i])
                / (static_cast<T>(2) * epsilon);
        }
        const T tolerance = std::is_same_v<T, float>
            ? static_cast<T>(3e-4) : static_cast<T>(2e-9);
        EXPECT_NEAR(analytic[index], finite_difference, tolerance);
        EXPECT_NEAR(regenerated[index], analytic[index], tolerance);
    }

    cudaFree(device_gram);
    cudaFree(device_out);
    cudaFree(device_state);
    cudaFree(device_output_derivs);
    cudaFree(device_analytic);
    cudaFree(device_regenerated);
}

TEST(polynomialSigKernelCudaTest, PinnedGoldenValues) {
    std::vector<double> gram = {
        0.04, -0.115,
        0.02, 0.055,
        0.065, -0.08,
        -0.04, -0.01,
        -0.045, 0.1575,
        0.055, -0.0875
    };
    const uint64_t orders[] = { 2, 5, 7, 10 };
    const double expected[][2] = {
        { 0.9868383588452052, 1.0265309020995697 },
        { 0.9868046051227348, 1.026566588558175 },
        { 0.9868046051301949, 1.026566588567865 },
        { 0.9868046051301949, 1.026566588567865 }
    };
    for (uint64_t i = 0; i < 4; ++i) {
        std::vector<double> true_values = { expected[i][0], expected[i][1] };
        check_result_typed(sig_kernel_poly_cuda_d, gram, true_values,
			static_cast<double*>(nullptr),
            static_cast<uint64_t>(2), static_cast<uint64_t>(2),
            static_cast<uint64_t>(4), static_cast<uint64_t>(3),
            orders[i], false);
    }
}

TEST(polynomialSigKernelCudaTest, FullGrid) {
    std::vector<double> gram = {
        0.04, -0.115,
        0.02, 0.055,
        0.065, -0.08
    };
    std::vector<double> expected = {
        1.0, 1.0, 1.0,
        1.0, 1.0404017822293414, 0.92639458601718849,
        1.0, 1.0609060225540898, 1.0022860490961014,
        1.0, 1.1289609294541276, 0.98680460513019486
    };
    check_result_typed(sig_kernel_poly_cuda_d, gram, expected,
		static_cast<double*>(nullptr),
        static_cast<uint64_t>(1), static_cast<uint64_t>(2),
        static_cast<uint64_t>(4), static_cast<uint64_t>(3),
        static_cast<uint64_t>(7), true);
}

TEST(polynomialSigKernelCudaTest, FloatAndTrivialPaths) {
    std::vector<float> gram = {
        0.04f, -0.115f,
        0.02f, 0.055f,
        0.065f, -0.08f
    };
    std::vector<float> expected = { 0.9868046f };
    check_result_typed(sig_kernel_poly_cuda_f, gram, expected,
		static_cast<float*>(nullptr),
        static_cast<uint64_t>(1), static_cast<uint64_t>(2),
        static_cast<uint64_t>(4), static_cast<uint64_t>(3),
        static_cast<uint64_t>(7), false);

    std::vector<double> empty;
    std::vector<double> ones(5, 1.0);
    check_result_typed(sig_kernel_poly_cuda_d, empty, ones,
		static_cast<double*>(nullptr),
        static_cast<uint64_t>(5), static_cast<uint64_t>(1),
        static_cast<uint64_t>(1), static_cast<uint64_t>(6),
        static_cast<uint64_t>(7), false);
}

TEST(polynomialSigKernelCudaTest, RejectsInvalidOrder) {
    double* gram = nullptr;
    double* out = nullptr;
    ASSERT_EQ(cudaMalloc(&gram, sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&out, sizeof(double)), cudaSuccess);
    EXPECT_EQ(sig_kernel_poly_cuda_d(gram, out, nullptr, 1, 1, 2, 2, 1, false), 2);
    EXPECT_EQ(sig_kernel_poly_cuda_d(gram, out, nullptr, 1, 1, 2, 2, 65, false), 2);
    cudaFree(gram);
    cudaFree(out);
}

TEST(polynomialSigKernelCudaTest, BackpropScalarWithSavedState) {
    check_polynomial_sig_kernel_backprop_cuda_<double>(false);
}

TEST(polynomialSigKernelCudaTest, BackpropFullGridAndRegeneratedState) {
    check_polynomial_sig_kernel_backprop_cuda_<float>(true);
}

TEST(sigKernelTest, Trivial) {
    auto f = sig_kernel_cuda_d;
    uint64_t dimension = 1, length = 1, batch_size = 1;
    std::vector<double> path = { 0. };
    std::vector<double> true_sig = { 1. };
    std::vector<double> gram = {};
    check_result(f, gram, true_sig, (uint64_t)1, dimension, length, length, 0, 0, false);
}

TEST(sigKernelTest, TrivialBatch) {
    auto f = sig_kernel_cuda_d;
    uint64_t dimension = 1, length = 1, batch_size = 5;
    std::vector<double> path = { 0. };
    std::vector<double> true_sig = { 1., 1., 1., 1., 1. };
    std::vector<double> gram = {};
    check_result(f, gram, true_sig, batch_size, dimension, length, length, 0, 0, false);
}

TEST(sigKernelTest, LinearPathTest) {
    auto f = sig_kernel_cuda_d;
    uint64_t dimension = 2, length = 3;
    std::vector<double> path = { 0., 0., 0.5, 0.5, 1.,1. };
    std::vector<double> true_sig = { 4.256702149748847 };
    std::vector<double> gram(length * length);
    gram_(path.data(), path.data(), gram.data(), 1, dimension, length, length);
    check_result(f, gram, true_sig, (uint64_t)1, dimension, length, length, 2, 2, false);
}

TEST(sigKernelTest, ManualTest) {
    auto f = sig_kernel_cuda_d;
    uint64_t dimension = 3, length = 4;
    std::vector<double> path = { .9, .5, .8, .5, .3, .0, .0, .2, .6, .4, .0, .2 };
    std::vector<double> true_sig = { 2.1529809076880486 };
    std::vector<double> gram(length * length);
    gram_(path.data(), path.data(), gram.data(), 1, dimension, length, length);
    check_result(f, gram, true_sig, (uint64_t)1, dimension, length, length, 2, 2, false);
}

TEST(sigKernelTest, NonSquare1) {
    auto f = sig_kernel_cuda_d;
    uint64_t dimension = 1, length1 = 3, length2 = 2;
    std::vector<double> path1 = { 0., 1., 2. };
    std::vector<double> path2 = { 0., 2. };
    std::vector<double> true_sig = { 11. };
    std::vector<double> gram(length1 * length2);
    gram_(path1.data(), path2.data(), gram.data(), 1, dimension, length1, length2);
    check_result(f, gram, true_sig, (uint64_t)1, dimension, length1, length2, 0, 0, false);
}

TEST(sigKernelTest, NonSquare2) {
    auto f = sig_kernel_cuda_d;
    uint64_t dimension = 1, length1 = 2, length2 = 3;
    std::vector<double> path2 = { 0., 1., 2. };
    std::vector<double> path1 = { 0., 2. };
    std::vector<double> true_sig = { 11. };
    std::vector<double> gram(length1 * length2);
    gram_(path1.data(), path2.data(), gram.data(), 1, dimension, length1, length2);
    check_result(f, gram, true_sig, (uint64_t)1, dimension, length1, length2, 0, 0, false);
}

TEST(sigKernelTest, FullGrid) {
    auto f = sig_kernel_cuda_d;
    uint64_t dimension = 1, length1 = 3, length2 = 2;
    std::vector<double> path1 = { 0., 1., 2. };
    std::vector<double> path2 = { 0., 2. };
    std::vector<double> true_sig = { 1., 1.,
        1., 4.,
        1., 11. };
    std::vector<double> gram((length1 - 1) * (length2 - 1));
    gram_(path1.data(), path2.data(), gram.data(), 1, dimension, length1, length2);
    check_result(f, gram, true_sig, (uint64_t)1, dimension, length1, length2, 0, 0, true);
}

TEST(sigKernelTest, FullGrid2) {
    auto f = sig_kernel_cuda_d;
    uint64_t dimension = 1, length1 = 3, length2 = 2, batch_size = 2;
    std::vector<double> path1 = { 0., 1., 2., 0., 1., 2.};
    std::vector<double> path2 = { 0., 2., 0., 2. };
    std::vector<double> true_sig = { 1., 1.,
        1., 4.,
        1., 11.,
        1., 1.,
        1., 4.,
        1., 11.};
    std::vector<double> gram((length1 - 1) * (length2 - 1) * batch_size);
    gram_(path1.data(), path2.data(), gram.data(), batch_size, dimension, length1, length2);
    check_result(f, gram, true_sig, batch_size, dimension, length1, length2, 0, 0, true);
}

TEST(sigKernelTest, FullGridLarge) {
    auto f = sig_kernel_cuda_d;
    uint64_t dimension = 1, length1 = 410, length2 = 410, batch_size = 32;
    double* d_gram, * d_out;
    cudaMalloc(&d_gram, sizeof(double) * (length1 - 1) * (length2 - 2) * batch_size);
    cudaMalloc(&d_out, sizeof(double) * length1 * length2 * batch_size);
    f(d_gram, d_out, batch_size, dimension, length1, length2, 0, 0, true);
    cudaFree(d_gram);
    cudaFree(d_out);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        const int error_code = static_cast<int>(err);
        throw std::runtime_error("CUDA Error (" + std::to_string(error_code) + "): " + cudaGetErrorString(err));
    }
}

TEST(sigKernelBackpropTest, ManualTest1) {
    auto f = sig_kernel_backprop_cuda_d;
    uint64_t batch_size = 1, dimension = 1, length1 = 2, length2 = 3;
    std::vector<double> path1 = { 0., 2. };
    std::vector<double> path2 = { 0., 1., 2. };
    std::vector<double> deriv = { 1. };
    std::vector<double> true_ = { 4.5 + 1. / 6, 4.5 };
    std::vector<double> gram((length1 - 1) * (length2 - 1));
    std::vector<double> k_grid = { 1., 1., 1., 1., 4., 11. };
    gram_(path1.data(), path2.data(), gram.data(), 1, dimension, length1, length2);
    check_result_4(f, gram, true_, deriv, k_grid, batch_size, dimension, length1, length2, 0, 0, false);
}

TEST(sigKernelBackpropTest, ManualTest1Extended) {
    auto f = sig_kernel_backprop_cuda_d;
    uint64_t batch_size = 1, dimension = 1, length1 = 34, length2 = 35;
    std::vector<double> path1(length1, 0.);
    path1[length1 - 1] = 2.;
    std::vector<double> path2(length2, 0.);
    path2[length2 - 2] = 1.;
    path2[length2 - 1] = 2.;
    std::vector<double> deriv = { 1. };
    std::vector<double> true_((length1 - 1) * (length2 - 1), 11.);

    for (uint64_t i = 1; i < length1 - 1; ++i) {
        true_[(length2 - 1) * i - 2] = 7. + 1. / 9;
        true_[(length2 - 1) * i - 1] = 2. + 1. / 3;
    }
    for (uint64_t i = (length1 - 2) * (length2 - 1); i < (length1 - 1) * (length2 - 1) - 2; ++i) {
        true_[i] = 5. + 4. / 9;
    }

    true_[(length1 - 1) * (length2 - 1) - 2] = 4.5 + 1. / 6;
    true_[(length1 - 1) * (length2 - 1) - 1] = 4.5;
    std::vector<double> gram((length1 - 1) * (length2 - 1));
    std::vector<double> k_grid(length1 * length2, 1.);
    k_grid[length1 * length2 - 2] = 4.;
    k_grid[length1 * length2 - 1] = 11.;
    gram_(path1.data(), path2.data(), gram.data(), 1, dimension, length1, length2);
    check_result_4(f, gram, true_, deriv, k_grid, batch_size, dimension, length1, length2, 0, 0, false);
}

TEST(sigKernelBackpropTest, ManualTest1Rev) {
    auto f = sig_kernel_backprop_cuda_d;
    uint64_t batch_size = 1, dimension = 1, length2 = 2, length1 = 3;
    std::vector<double> path2 = { 0., 2. };
    std::vector<double> path1 = { 0., 1., 2. };
    std::vector<double> deriv = { 1. };
    std::vector<double> true_ = { 4.5 + 1. / 6, 4.5 };
    std::vector<double> gram((length1 - 1) * (length2 - 1));
    std::vector<double> k_grid = { 1., 1., 1., 4., 1., 11. };
    gram_(path1.data(), path2.data(), gram.data(), 1, dimension, length1, length2);
    check_result_4(f, gram, true_, deriv, k_grid, batch_size, dimension, length1, length2, 0, 0, false);
}

TEST(sigKernelBackpropTest, ManualTest2) {
    auto f = sig_kernel_backprop_cuda_d;
    uint64_t batch_size = 1, dimension = 1, length1 = 3, length2 = 3;
    std::vector<double> path1 = { 0., 2., 3. };
    std::vector<double> path2 = { 0., 1., 2. };
    std::vector<double> deriv = { 1. };
    std::vector<double> true_ = { 761. / 72, 7.125, 133. / 24, 12.5 + 1. / 6 };
    std::vector<double> gram((length1 - 1) * (length2 - 1));
    std::vector<double> k_grid = { 1., 1., 1., 1., 4., 11., 1., 7., 25. - 1. / 6 };
    gram_(path1.data(), path2.data(), gram.data(), 1, dimension, length1, length2);
    check_result_4(f, gram, true_, deriv, k_grid, batch_size, dimension, length1, length2, 0, 0, false);
}

TEST(sigKernelBackpropTest, ManualTest2Rev) {
    auto f = sig_kernel_backprop_cuda_d;
    uint64_t batch_size = 1, dimension = 1, length2 = 3, length1 = 3;
    std::vector<double> path2 = { 0., 2., 3. };
    std::vector<double> path1 = { 0., 1., 2. };
    std::vector<double> deriv = { 1. };
    std::vector<double> true_ = { 761. / 72, 133. / 24, 7.125, 12.5 + 1. / 6 };
    std::vector<double> gram((length1 - 1) * (length2 - 1));
    std::vector<double> k_grid = { 1., 1., 1., 1., 4., 7., 1., 11., 25. - 1. / 6 };
    gram_(path1.data(), path2.data(), gram.data(), 1, dimension, length1, length2);
    check_result_4(f, gram, true_, deriv, k_grid, batch_size, dimension, length1, length2, 0, 0, false);
}

TEST(sigKernelBackpropTest, ManualTest3) {
    auto f = sig_kernel_backprop_cuda_d;
    uint64_t batch_size = 1, dimension = 1, length1 = 2, length2 = 3;
    std::vector<double> path1 = { 0., 2. };
    std::vector<double> path2 = { 0., 1., 2. };
    std::vector<double> deriv = { 1. };
    std::vector<double> true_ = { 5.1602194279800226, 5.1185673607720270 };
    std::vector<double> gram((length1 - 1) * (length2 - 1));
    std::vector<double> k_grid = {
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.5625,
        2.27734375,
        3.1857910156249996,
        4.3402760823567705,
        1.0,
        2.27734375,
        4.25830078125,
        7.2303009033203125,
        11.584854549831814
    };
    gram_(path1.data(), path2.data(), gram.data(), 1, dimension, length1, length2);
    check_result_4(f, gram, true_, deriv, k_grid, batch_size, dimension, length1, length2, 1, 1, false);
}

TEST(sigKernelBackpropTest, ManualTest3Rev) {
    auto f = sig_kernel_backprop_cuda_d;
    uint64_t batch_size = 1, dimension = 1, length2 = 2, length1 = 3;
    std::vector<double> path2 = { 0., 2. };
    std::vector<double> path1 = { 0., 1., 2. };
    std::vector<double> deriv = { 1. };
    std::vector<double> true_ = { 5.1602194279800226, 5.1185673607720270 };
    std::vector<double> gram((length1 - 1) * (length2 - 1));
    std::vector<double> k_grid = {
        1.0,
        1.0,
        1.0,
        1.0,
        1.5625,
        2.27734375,
        1.0,
        2.27734375,
        4.25830078125,
        1.0,
        3.1857910156249996,
        7.2303009033203125,
        1.0,
        4.3402760823567705,
        11.584854549831814
    };
    gram_(path1.data(), path2.data(), gram.data(), 1, dimension, length1, length2);
    check_result_4(f, gram, true_, deriv, k_grid, batch_size, dimension, length1, length2, 1, 1, false);
}

TEST(sigKernelBackpropTest, ManualTest4) {
    auto f = sig_kernel_backprop_cuda_d;
    uint64_t batch_size = 1, dimension = 2, length1 = 3, length2 = 3;
    std::vector<double> path1 = { 0., 1., 2., 4., 5., 5. };
    std::vector<double> path2 = { 0., 2., 1., 3., 2., 1. };
    std::vector<double> deriv = { 1. };
    std::vector<double> true_ = { 1631. / 72, -437. / 96, 817. / 32, 1049. / 24 };
    std::vector<double> gram((length1 - 1) * (length2 - 1));
    std::vector<double> k_grid = {
        1.0,
        1.0,
        1.0,
        1.0,
        12.25,
        4.75,
        1.0,
        57.75,
        87.729 + 1. / 6000
    };
    gram_(path1.data(), path2.data(), gram.data(), 1, dimension, length1, length2);
    check_result_4(f, gram, true_, deriv, k_grid, batch_size, dimension, length1, length2, 0, 0, false);
}

TEST(sigKernelBackpropTest, ManualTest4Rev) {
    auto f = sig_kernel_backprop_cuda_d;
    uint64_t batch_size = 1, dimension = 2, length2 = 3, length1 = 3;
    std::vector<double> path2 = { 0., 1., 2., 4., 5., 5. };
    std::vector<double> path1 = { 0., 2., 1., 3., 2., 1. };
    std::vector<double> deriv = { 1. };
    std::vector<double> true_ = { 1631. / 72, 817. / 32 , -437. / 96, 1049. / 24 };
    std::vector<double> gram((length1 - 1) * (length2 - 1));
    std::vector<double> k_grid = {
        1.0,
        1.0,
        1.0,
        1.0,
        12.25,
        57.75,
        1.0,
        4.75,
        87.729 + 1. / 6000
    };
    gram_(path1.data(), path2.data(), gram.data(), 1, dimension, length1, length2);
    check_result_4(f, gram, true_, deriv, k_grid, batch_size, dimension, length1, length2, 0, 0, false);
}

/*TEST(sigKernelBackpropTest, ManualTest5) {
    auto f = sig_kernel_backprop_cuda_d;
    uint64_t batch_size = 1, dimension = 1, length1 = 10, length2 = 40;
    std::vector<double> path1(length1);
    for (int i = 0; i < length1; ++i)
        path1[i] = i / 10.;
    std::vector<double> path2(40);
    for (int i = 0; i < length2; ++i)
        path2[i] = i / 10.;
    std::vector<double> deriv = { 1. };
    std::vector<double> true_((length1 - 1) * (length2 - 1));
    std::vector<double> gram((length1 - 1) * (length2 - 1));
    std::vector<double> k_grid(length1 * length2);
    gram_(path1.data(), path2.data(), gram.data(), 1, dimension, length1, length2);
    sig_kernel_cuda_d(gram.data(), k_grid.data(), (uint64_t)1, dimension, length1, length2, 0, 0, true);
    check_result_4(f, gram, true_, deriv, k_grid, batch_size, dimension, length1, length2, 0, 0, false);
}*/

TEST(sigKernelBackpropTest, BatchManualTest1) {
    auto f = sig_kernel_backprop_cuda_d;
    uint64_t batch_size = 2, dimension = 1, length1 = 2, length2 = 3;
    std::vector<double> path1 = { 0., 2., 0., 2. };
    std::vector<double> path2 = { 0., 1., 2., 0., 1., 2. };
    std::vector<double> derivs = { 1., 1. };
    std::vector<double> true_ = { 4.5 + 1. / 6, 4.5, 4.5 + 1. / 6, 4.5 };
    std::vector<double> gram((length1 - 1) * (length2 - 1) * batch_size);
    std::vector<double> k_grid = { 1., 1., 1., 1., 4., 11., 1., 1., 1., 1., 4., 11. };
    gram_(path1.data(), path2.data(), gram.data(), 1, dimension, length1, length2);
    gram_(path1.data(), path2.data(), gram.data() + 2, 1, dimension, length1, length2);
    check_result_4(f, gram, true_, derivs, k_grid, batch_size, dimension, length1, length2, 0, 0, false);
}

TEST(sigKernelBackpropTest, BatchManualTest2) {
    auto f = sig_kernel_backprop_cuda_d;
    uint64_t batch_size = 2, dimension = 1, length1 = 3, length2 = 3;
    std::vector<double> path1 = { 0., 2., 3., 0., 2., 3. };
    std::vector<double> path2 = { 0., 1., 2., 0., 1., 2. };
    std::vector<double> derivs = { 1., 1. };
    std::vector<double> true_ = { 761. / 72, 7.125, 133. / 24, 12.5 + 1. / 6, 761. / 72, 7.125, 133. / 24, 12.5 + 1. / 6 };
    std::vector<double> gram((length1 - 1) * (length2 - 1) * batch_size);
    std::vector<double> k_grid = { 1., 1., 1., 1., 4., 11., 1., 7., 25. - 1. / 6, 1., 1., 1., 1., 4., 11., 1., 7., 25. - 1. / 6 };
    gram_(path1.data(), path2.data(), gram.data(), 1, dimension, length1, length2);
    gram_(path1.data(), path2.data(), gram.data() + 4, 1, dimension, length1, length2);
    check_result_4(f, gram, true_, derivs, k_grid, batch_size, dimension, length1, length2, 0, 0, false);
}

TEST(sigKernelBackpropGridTest, ConsistencyWithScalar) {
    auto f = sig_kernel_backprop_cuda_d;
    uint64_t batch_size = 1, dimension = 1, length1 = 2, length2 = 3;
    std::vector<double> path1 = { 0., 2. };
    std::vector<double> path2 = { 0., 1., 2. };
    std::vector<double> gram((length1 - 1) * (length2 - 1));
    std::vector<double> k_grid = { 1., 1., 1., 1., 4., 11. };
    gram_(path1.data(), path2.data(), gram.data(), 1, dimension, length1, length2);
    uint64_t out_size = (length1 - 1) * (length2 - 1);

    std::vector<double> deriv_scalar = { 1. };
    auto out_scalar = run_backprop_cuda(f, gram, out_size, deriv_scalar, k_grid, batch_size, dimension, length1, length2, 0, 0, false);

    uint64_t grid_length = length1 * length2;
    std::vector<double> derivs_grid(grid_length, 0.);
    derivs_grid[grid_length - 1] = 1.0;
    auto out_grid = run_backprop_cuda(f, gram, out_size, derivs_grid, k_grid, batch_size, dimension, length1, length2, 0, 0, true);

    for (uint64_t i = 0; i < out_size; ++i)
        EXPECT_TRUE(abs(out_scalar[i] - out_grid[i]) < EPSILON);
}

TEST(sigKernelBackpropGridTest, BatchConsistencyWithScalar) {
    auto f = sig_kernel_backprop_cuda_d;
    uint64_t batch_size = 2, dimension = 1, length1 = 2, length2 = 3;
    std::vector<double> path1 = { 0., 2., 0., 2. };
    std::vector<double> path2 = { 0., 1., 2., 0., 1., 2. };
    std::vector<double> gram((length1 - 1) * (length2 - 1) * batch_size);
    std::vector<double> k_grid = { 1., 1., 1., 1., 4., 11., 1., 1., 1., 1., 4., 11. };
    gram_(path1.data(), path2.data(), gram.data(), 1, dimension, length1, length2);
    gram_(path1.data(), path2.data(), gram.data() + 2, 1, dimension, length1, length2);
    uint64_t out_size = (length1 - 1) * (length2 - 1) * batch_size;

    std::vector<double> derivs_scalar = { 1., 1. };
    auto out_scalar = run_backprop_cuda(f, gram, out_size, derivs_scalar, k_grid, batch_size, dimension, length1, length2, 0, 0, false);

    uint64_t grid_length = length1 * length2;
    std::vector<double> derivs_grid(grid_length * batch_size, 0.);
    derivs_grid[grid_length - 1] = 1.0;
    derivs_grid[2 * grid_length - 1] = 1.0;
    auto out_grid = run_backprop_cuda(f, gram, out_size, derivs_grid, k_grid, batch_size, dimension, length1, length2, 0, 0, true);

    for (uint64_t i = 0; i < out_size; ++i)
        EXPECT_TRUE(abs(out_scalar[i] - out_grid[i]) < EPSILON);
}

TEST(sigKernelBackpropGridTest, ManualTest) {
    auto f = sig_kernel_backprop_cuda_d;
    uint64_t dimension = 2, length = 4;
    std::vector<double> path = { 0., 0., 1., .5, 4., 0., 0., 1. };
    std::vector<double> gram((length - 1) * (length - 1));
    std::vector<double> k_grid = { 1., 1., 1., 1., 1., 2.640625, 10.571045, 3.154658, 1., 10.571045, 285.859342, 2372.95239, 1., 3.154658, 2372.95239, 165981.889 };
    gram_(path.data(), path.data(), gram.data(), 1, dimension, length, length);
    uint64_t out_size = (length - 1) * (length - 1);

    std::vector<double> true_ = { 8.0338748831219071, 3.0207107002152322, -0.041744818181351222, 3.0207107002152322, 2.6526166180712516, -1.6587152651909718, -0.041744818181351222, -1.6587152651909718, 1.6629617402333334 };
    uint64_t grid_length = length * length;
    std::vector<double> derivs_grid(grid_length, 0.0001);
    auto out_grid = run_backprop_cuda(f, gram, out_size, derivs_grid, k_grid, (uint64_t)1, dimension, length, length, 0, 0, true);

    for (uint64_t i = 0; i < out_size; ++i)
        EXPECT_TRUE(abs(true_[i] - out_grid[i]) < EPSILON);
}

TEST(sigKernelPathsCudaTest, LinearAndRbfForwardAndFiniteDiffBackprop) {
    const uint64_t B1 = 3, B2 = 2, L1 = 6, L2 = 5, D = 3;
    std::vector<double> p1(B1 * L1 * D), p2(B2 * L2 * D);
    for (uint64_t i = 0; i < p1.size(); ++i) p1[i] = 0.15 * std::sin(0.37 * i + 0.5);
    for (uint64_t i = 0; i < p2.size(); ++i) p2[i] = 0.15 * std::cos(0.41 * i + 0.2);

    double *d_p1 = nullptr, *d_p2 = nullptr, *d_out = nullptr, *d_der = nullptr, *d_g1 = nullptr, *d_g2 = nullptr;
    ASSERT_EQ(cudaMalloc(&d_p1, p1.size() * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_p2, p2.size() * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_out, B1 * B1 * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_der, B1 * B1 * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_g1, p1.size() * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_g2, p1.size() * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_p1, p1.data(), p1.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_p2, p2.data(), p2.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

    std::vector<double> der_asym(B1 * B2), der_sym(B1 * B1);
    for (uint64_t i = 0; i < der_asym.size(); ++i) der_asym[i] = 0.25 * (static_cast<int>(i % 5) - 2);
    for (uint64_t i = 0; i < der_sym.size(); ++i) der_sym[i] = 0.2 * (static_cast<int>(i % 7) - 3);

    const double eps = 1e-6;
    for (int ktype : { 0, 1 }) {
        const double param = (ktype == 0) ? 0.64 : 1.25;
        for (uint64_t do1 : { uint64_t(0), uint64_t(1), uint64_t(2) }) {
            // Asymmetric Gram forward + backward finite-diff check
            ASSERT_EQ(cudaMemcpy(d_p1, p1.data(), p1.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(d_p2, p2.data(), p2.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(d_der, der_asym.data(), der_asym.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(sig_kernel_paths_backprop_cuda_d(
                d_p1, d_p2, d_der, d_g1, d_g2, B1, B2, true, false, D, L1, L2, do1, do1, ktype, param), 0);
            std::vector<double> g1(p1.size()), g2(p2.size());
            ASSERT_EQ(cudaMemcpy(g1.data(), d_g1, g1.size() * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(g2.data(), d_g2, g2.size() * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);

            auto eval_loss = [&](const std::vector<double>& x, const std::vector<double>& y, bool sym, const std::vector<double>& w) {
                const uint64_t b2 = sym ? B1 : B2, l2 = sym ? L1 : L2;
                EXPECT_EQ(cudaMemcpy(d_p1, x.data(), x.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
                if (!sym) EXPECT_EQ(cudaMemcpy(d_p2, y.data(), y.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
                EXPECT_EQ(sig_kernel_paths_cuda_d(
                    d_p1, sym ? d_p1 : d_p2, d_out, B1, b2, true, sym, D, L1, l2, do1, do1, ktype, param), 0);
                std::vector<double> out(B1 * b2);
                EXPECT_EQ(cudaMemcpy(out.data(), d_out, out.size() * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
                double s = 0.0;
                for (uint64_t i = 0; i < out.size(); ++i) s += out[i] * w[i];
                return s;
            };

            for (uint64_t idx : { uint64_t(0), uint64_t(7), uint64_t(p1.size() - 1) }) {
                auto xp = p1, xm = p1;
                xp[idx] += eps; xm[idx] -= eps;
                const double fd = (eval_loss(xp, p2, false, der_asym) - eval_loss(xm, p2, false, der_asym)) / (2.0 * eps);
                EXPECT_NEAR(g1[idx], fd, 1e-6);
            }
            for (uint64_t idx : { uint64_t(0), uint64_t(5), uint64_t(p2.size() - 1) }) {
                auto yp = p2, ym = p2;
                yp[idx] += eps; ym[idx] -= eps;
                const double fd = (eval_loss(p1, yp, false, der_asym) - eval_loss(p1, ym, false, der_asym)) / (2.0 * eps);
                EXPECT_NEAR(g2[idx], fd, 1e-6);
            }

            // Symmetric Gram forward + backward finite-diff check (asymmetric upstream derivs)
            ASSERT_EQ(cudaMemcpy(d_p1, p1.data(), p1.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(d_der, der_sym.data(), der_sym.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(sig_kernel_paths_backprop_cuda_d(
                d_p1, d_p1, d_der, d_g1, d_g2, B1, B1, true, true, D, L1, L1, do1, do1, ktype, param), 0);
            std::vector<double> sg1(p1.size()), sg2(p1.size());
            ASSERT_EQ(cudaMemcpy(sg1.data(), d_g1, sg1.size() * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(sg2.data(), d_g2, sg2.size() * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
            for (uint64_t idx : { uint64_t(0), uint64_t(11), uint64_t(p1.size() - 1) }) {
                auto xp = p1, xm = p1;
                xp[idx] += eps; xm[idx] -= eps;
                const double fd = (eval_loss(xp, xp, true, der_sym) - eval_loss(xm, xm, true, der_sym)) / (2.0 * eps);
                EXPECT_NEAR(sg1[idx] + sg2[idx], fd, 1e-6);
            }
        }
    }

    // Argument validation
    EXPECT_EQ(sig_kernel_paths_cuda_d(d_p1, d_p2, d_out, B1, B2, true, false, 0, L1, L2, 0, 0, 0, 1.0), 2);
    EXPECT_EQ(sig_kernel_paths_cuda_d(d_p1, d_p2, d_out, B1, B2, true, false, D, L1, L2, 0, 0, 2, 1.0), 2);
    EXPECT_EQ(sig_kernel_paths_cuda_d(d_p1, d_p2, d_out, B1, B2, true, false, D, L1, L2, 0, 0, 1, 0.0), 2);

    cudaFree(d_p1); cudaFree(d_p2); cudaFree(d_out); cudaFree(d_der); cudaFree(d_g1); cudaFree(d_g2);
}

TEST(transformPathForwardCudaTest, TimeAugTest) {
    auto f = transform_path_cuda_d;
    uint64_t dimension = 2, length = 3;
    std::vector<double> input = { 0., 0., 1., 2., 3., 4. };
    std::vector<double> true_ = { 0., 0., 0., 1., 2., 0.5, 3., 4., 1. };
    check_result_typed(f, input, true_, (uint64_t)1, (uint64_t)2, (uint64_t)3, true, false, 1.);
}

TEST(transformPathForwardCudaTest, TimeAugCustomEndTime) {
    auto f = transform_path_cuda_d;
    uint64_t dimension = 2, length = 3;
    std::vector<double> input = { 0., 0., 1., 2., 3., 4. };
    std::vector<double> true_ = { 0., 0., 0., 1., 2., 1., 3., 4., 2. };
    check_result_typed(f, input, true_, (uint64_t)1, (uint64_t)2, (uint64_t)3, true, false, 2.);
}

TEST(transformPathForwardCudaTest, LeadLagTest) {
    auto f = transform_path_cuda_d;
    uint64_t dimension = 2, length = 3;
    std::vector<double> input = { 1., 2., 3., 4., 5., 6. };
    std::vector<double> true_ = { 1., 2., 1., 2., 1., 2., 3., 4., 3., 4., 3., 4., 3., 4., 5., 6., 5., 6., 5., 6. };
    check_result_typed(f, input, true_, (uint64_t)1, (uint64_t)2, (uint64_t)3, false, true, 1.);
}

TEST(transformPathForwardCudaTest, TimeAugLeadLagTest) {
    auto f = transform_path_cuda_d;
    uint64_t dimension = 2, length = 3;
    std::vector<double> input = { 0., 0., 1., 2., 3., 4. };
    std::vector<double> true_ = {
        0., 0., 0., 0., 0.,
        0., 0., 1., 2., 0.25,
        1., 2., 1., 2., 0.5,
        1., 2., 3., 4., 0.75,
        3., 4., 3., 4., 1.
    };
    check_result_typed(f, input, true_, (uint64_t)1, (uint64_t)2, (uint64_t)3, true, true, 1.);
}

TEST(transformPathForwardCudaTest, BatchTimeAugTest) {
    auto f = transform_path_cuda_d;
    uint64_t dimension = 2, length = 3;
    std::vector<double> input = { 0., 0., 1., 2., 3., 4., 1., 1., 2., 3., 4., 5. };
    std::vector<double> true_ = { 0., 0., 0., 1., 2., 0.5, 3., 4., 1., 1., 1., 0., 2., 3., 0.5, 4., 5., 1. };
    check_result_typed(f, input, true_, (uint64_t)2, (uint64_t)2, (uint64_t)3, true, false, 1.);
}

TEST(transformPathBackprop, TimeAugTest) {
    auto f = transform_path_backprop_cuda_d;
    uint64_t dimension = 2, length = 3;
    std::vector<double> derivs((dimension + 1) * length, 1.);
    std::vector<double> true_ = { 1., 1., 1., 1., 1., 1. };
    check_result(f, derivs, true_, (uint64_t)1, dimension, length, true, false, 1.);
}

TEST(transformPathBackprop, LeadLagTest) {
    auto f = transform_path_backprop_cuda_d;
    uint64_t dimension = 2, length = 3;
    std::vector<double> derivs(2 * dimension * (2 * length - 1));
    for (int i = 0; i < derivs.size(); ++i)
        derivs[i] = i;
    std::vector<double> true_ = { 6., 9., 36., 40., 48., 51. };
    check_result(f, derivs, true_, (uint64_t)1, dimension, length, false, true, 1.);
}

TEST(transformPathBackprop, LeadLagTest2) {
    auto f = transform_path_backprop_cuda_d;
    uint64_t dimension = 5, length = 100;
    std::vector<double> derivs(2 * dimension * (2 * length - 1));
    for (int i = 0; i < derivs.size(); ++i)
        derivs[i] = 1.;
    std::vector<double> true_(dimension * length);
    for (uint64_t i = 0; i < dimension; ++i)
        true_[i] = 3.;
    for (uint64_t i = dimension; i < true_.size() - dimension; ++i)
        true_[i] = 4.;
    for (uint64_t i = true_.size() - dimension; i < true_.size(); ++i)
        true_[i] = 3.;
    check_result(f, derivs, true_, (uint64_t)1, dimension, length, false, true, 1.);
}

TEST(transformPathBackprop, TimeAugLeadLagTest) {
    auto f = transform_path_backprop_cuda_d;
    uint64_t dimension = 2, length = 3;
    std::vector<double> derivs((2 * dimension + 1) * (2 * length - 1), 1.);
    std::vector<double> true_ = { 3., 3., 4., 4., 3., 3. };
    check_result(f, derivs, true_, (uint64_t)1, dimension, length, true, true, 1.);
}

TEST(transformPathBackprop, BatchLeadLagTest) {
    auto f = transform_path_backprop_cuda_d;
    uint64_t dimension = 2, length = 3;
    uint64_t per_batch = 2 * dimension * (2 * length - 1);
    std::vector<double> derivs(2 * per_batch);
    for (int i = 0; i < derivs.size(); ++i)
        derivs[i] = i % per_batch;
    std::vector<double> true_ = { 6., 9., 36., 40., 48., 51., 6., 9., 36., 40., 48., 51. };
    check_result(f, derivs, true_, (uint64_t)2, dimension, length, false, true, 1.);
}
