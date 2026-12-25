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

namespace {
struct ScopedCudaStream {
    cudaStream_t handle = nullptr;
    ScopedCudaStream() { EXPECT_EQ(cudaStreamCreate(&handle), cudaSuccess); }
    ~ScopedCudaStream() { if (handle) cudaStreamDestroy(handle); }
    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;
};
} // namespace

TEST(PrefixSuffixCuda, NonDefaultStream) {
    const double path[] = {0, 0, 0.2, -0.1, 0.1, 0.3, -0.2, 0.1};
    ScopedCudaStream stream;
    DeviceBuffer<double> input(8), output(126), baseline(126);
    ASSERT_EQ(cudaMemcpyAsync(input.data(), path, sizeof(path), cudaMemcpyHostToDevice, stream.handle), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    ASSERT_EQ(signature_cuda_d(input.data(), output.data(), 1, 2, 4, 6, false, false, 1., false, nullptr, 0, 0, 0, 1), 0);
    ASSERT_EQ(signature_cuda_d(input.data(), baseline.data(), 1, 2, 4, 6, false, false, 1., false), 0);
    std::vector<double> actual = output.download();
    std::vector<double> expected = baseline.download();
    for (size_t i = 0; i < actual.size(); ++i) EXPECT_NEAR(actual[i], expected[i], 1e-12);
}

TEST(PrefixSuffixCuda, BackpropNonDefaultStream) {
    ScopedCudaStream stream;
    for (uint64_t degree : {2, 3, 5, 6}) for (bool time_aug : {false, true}) for (bool lead_lag : {false, true}) {
        const uint64_t batch = 3, dimension = 2, length = 10;
        const uint64_t d = dimension * (lead_lag ? 2 : 1) + time_aug;
        uint64_t size = 1, power = 1;
        for (uint64_t k = 1; k <= degree; ++k) { power *= d; size += power; }
        std::vector<double> path(batch * length * dimension), deriv(batch * size);
        for (uint64_t x = 0; x < path.size(); ++x) path[x] = double(int((x * 7) % 19) - 9) / 32;
        for (uint64_t x = 0; x < deriv.size(); ++x) deriv[x] = double(int(x % 13) - 6) / 16;
        DeviceBuffer<double> input(path.size()), sig(deriv.size()), cotangent(deriv.size()),
            output(path.size()), baseline(path.size());
        ASSERT_EQ(cudaMemcpyAsync(input.data(), path.data(), path.size() * sizeof(double), cudaMemcpyHostToDevice, stream.handle), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(cotangent.data(), deriv.data(), deriv.size() * sizeof(double), cudaMemcpyHostToDevice, stream.handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        ASSERT_EQ(sig_backprop_cuda_d(input.data(), output.data(), cotangent.data(), nullptr, batch, dimension, length,
            degree, time_aug, lead_lag, 0.7, true, nullptr, 0, 0, 0, 1), 0) << cusig_last_error_message();
        ASSERT_EQ(signature_cuda_d(input.data(), sig.data(), batch, dimension, length, degree, time_aug, lead_lag, 0.7, true), 0);
        ASSERT_EQ(sig_backprop_cuda_d(input.data(), baseline.data(), cotangent.data(), sig.data(), batch, dimension, length, degree,
            time_aug, lead_lag, 0.7, true), 0);
        std::vector<double> actual = output.download();
        std::vector<double> expected = baseline.download();
        for (uint64_t x = 0; x < actual.size(); ++x)
            EXPECT_NEAR(actual[x], expected[x], 1e-10) << degree << "," << time_aug << "," << lead_lag;
    }
}
