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

#include <gtest/gtest.h>
#include "cusig.h"
#include "cuda_runtime.h"
#include <vector>
#include <cmath>
#include <cstdint>
#include <string>
#include <type_traits>

#define EPSILON 1e-10
#define SINGLE_EPSILON 1e-4
#define DOUBLE_EPSILON 1e-10
#define TYPED_EPSILON(T) (std::is_same_v<T, float> ? SINGLE_EPSILON : DOUBLE_EPSILON)

template<typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(size_t count) : count_(count) {
        if (count_ > 0) {
            EXPECT_EQ(cudaSuccess, cudaMalloc(&ptr_, sizeof(T) * count_));
        }
    }

    explicit DeviceBuffer(const std::vector<T>& host) : DeviceBuffer(host.size()) {
        if (!host.empty()) {
            upload(host);
        }
    }

    ~DeviceBuffer() {
        if (ptr_) {
            cudaFree(ptr_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            if (ptr_) {
                cudaFree(ptr_);
            }
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return count_; }
    bool empty() const noexcept { return count_ == 0; }

    void upload(const std::vector<T>& host) {
        EXPECT_LE(host.size(), count_);
        if (!host.empty()) {
            EXPECT_EQ(cudaSuccess, cudaMemcpy(ptr_, host.data(), sizeof(T) * host.size(), cudaMemcpyHostToDevice));
        }
    }

    void upload(const T* src, size_t n) {
        EXPECT_LE(n, count_);
        if (n > 0) {
            EXPECT_EQ(cudaSuccess, cudaMemcpy(ptr_, src, sizeof(T) * n, cudaMemcpyHostToDevice));
        }
    }

    std::vector<T> download() const {
        std::vector<T> host(count_);
        if (count_ > 0) {
            EXPECT_EQ(cudaSuccess, cudaMemcpy(host.data(), ptr_, sizeof(T) * count_, cudaMemcpyDeviceToHost));
        }
        return host;
    }

    void download(std::vector<T>& host) const {
        EXPECT_GE(host.size(), count_);
        if (count_ > 0) {
            EXPECT_EQ(cudaSuccess, cudaMemcpy(host.data(), ptr_, sizeof(T) * count_, cudaMemcpyDeviceToHost));
        }
    }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

inline bool is_prime_(uint64_t n) {
    if (n < 2) return false;
    if (n < 4) return true;
    if (n % 2 == 0 || n % 3 == 0) return false;
    for (uint64_t i = 5; i * i <= n; i += 6)
        if (n % i == 0 || n % (i + 2) == 0) return false;
    return true;
}

inline int64_t mobius_(uint64_t N) {
    if (N == 1) return 1;
    uint64_t p = 0;
    for (uint64_t i = 2; i <= N; ++i) {
        if (N % i == 0 && is_prime_(i)) {
            if (N % (i * i) == 0) return 0;
            ++p;
        }
    }
    return (p % 2 == 0) ? 1 : -1;
}

inline uint64_t log_sig_length_(uint64_t dimension, uint64_t degree) {
    if (!dimension || !degree) return 0;
    uint64_t result = 0;
    for (uint64_t k = 1; k <= degree; ++k) {
        int64_t k_sum = 0;
        for (uint64_t d = 1; d <= k; ++d) {
            if (k % d != 0) continue;
            uint64_t p = 1;
            for (uint64_t j = 0; j < d; ++j) p *= dimension;
            int64_t m = mobius_(k / d);
            k_sum += m * static_cast<int64_t>(p);
        }
        result += static_cast<uint64_t>(k_sum / static_cast<int64_t>(k));
    }
    return result;
}

inline double dot_product(double* a, double* b, uint64_t N) {
    double out = 0;
    for (uint64_t i = 0; i < N; ++i)
        out += a[i] * b[i];
    return out;
}

inline void gram_(
    double* path1,
    double* path2,
    double* out,
    uint64_t batch_size,
    uint64_t dimension,
    uint64_t length1,
    uint64_t length2
) {
    double* out_ptr = out;

    uint64_t flat_path1_length = length1 * dimension;
    uint64_t flat_path2_length = length2 * dimension;

    double* path1_start = path1;
    double* path1_end = path1 + flat_path1_length;

    double* path2_start = path2;
    double* path2_end = path2 + flat_path2_length;

    for (uint64_t b = 0; b < batch_size; ++b) {

        for (double* path1_ptr = path1_start; path1_ptr < path1_end - dimension; path1_ptr += dimension) {
            for (double* path2_ptr = path2_start; path2_ptr < path2_end - dimension; path2_ptr += dimension) {
                *(out_ptr++) = dot_product(path1_ptr + dimension, path2_ptr + dimension, dimension)
                    - dot_product(path1_ptr + dimension, path2_ptr, dimension)
                    - dot_product(path1_ptr, path2_ptr + dimension, dimension)
                    + dot_product(path1_ptr, path2_ptr, dimension);
            }
        }

        path1_start += flat_path1_length;
        path1_end += flat_path1_length;
        path2_start += flat_path2_length;
        path2_end += flat_path2_length;
    }
}

inline std::vector<int> int_test_data(uint64_t dimension, uint64_t length) {
    std::vector<int> data;
    uint64_t data_size = dimension * length;
    data.reserve(data_size);

    for (uint64_t i = 0; i < data_size; i++) {
        data.push_back(static_cast<int>(i));
    }
    return data;
}

template<typename FN, typename T, typename... Args>
void check_result(FN f, std::vector<T>& path, std::vector<double>& true_, Args... args) {
    std::vector<double> out(true_.size() + 1); // +1 sentinel to detect buffer overrun
    out[true_.size()] = -1.;

    DeviceBuffer<T> d_a(path);
    DeviceBuffer<double> d_out(out);

    int err = f(d_a.data(), d_out.data(), args...);
    EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
    d_out.download(out);

    EXPECT_EQ(0, err) << "CUDA function returned non-zero error code";

    for (uint64_t i = 0; i < true_.size(); ++i)
        EXPECT_NEAR(true_[i], out[i], EPSILON);

    EXPECT_NEAR(-1., out[true_.size()], EPSILON) << "Sentinel value was overwritten";
}

template<typename FN, typename T, typename... Args>
void check_result_2(FN f, std::vector<T>& path1, std::vector<T>& path2, std::vector<double>& true_, Args... args) {
    std::vector<double> out(true_.size() + 1);
    out[true_.size()] = -1.;

    DeviceBuffer<T> d_a(path1);
    DeviceBuffer<T> d_b(path2);
    DeviceBuffer<double> d_out(out);

    int err = f(d_a.data(), d_b.data(), d_out.data(), args...);
    EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
    d_out.download(out);

    EXPECT_EQ(0, err) << "CUDA function returned non-zero error code";

    for (uint64_t i = 0; i < true_.size(); ++i)
        EXPECT_NEAR(true_[i], out[i], EPSILON);

    EXPECT_NEAR(-1., out[true_.size()], EPSILON) << "Sentinel value was overwritten";
}

template<typename FN, typename T, typename... Args>
void check_result_4(FN f, std::vector<T>& path, std::vector<double>& true_, std::vector<double>& deriv, std::vector<double>& k_grid, Args... args) {
    std::vector<double> out(true_.size() + 1);
    out[true_.size()] = -1.;

    DeviceBuffer<T> d_a(path);
    DeviceBuffer<double> d_out(out);
    DeviceBuffer<double> d_deriv(deriv);
    DeviceBuffer<double> d_k_grid(k_grid);

    int err = f(d_a.data(), d_out.data(), d_deriv.data(), d_k_grid.data(), args...);
    EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
    d_out.download(out);

    EXPECT_EQ(0, err) << "CUDA function returned non-zero error code";

    for (uint64_t i = 0; i < true_.size(); ++i)
        EXPECT_NEAR(true_[i], out[i], EPSILON);

    EXPECT_NEAR(-1., out[true_.size()], EPSILON) << "Sentinel value was overwritten";
}

template<typename FN, typename T, typename... Args>
std::vector<double> run_backprop_cuda(FN f, std::vector<T>& gram, uint64_t out_size, std::vector<double>& deriv, std::vector<double>& k_grid, Args... args) {
    std::vector<double> out(out_size, 0.);

    DeviceBuffer<T> d_gram(gram);
    DeviceBuffer<double> d_out(out_size);
    DeviceBuffer<double> d_deriv(deriv);
    DeviceBuffer<double> d_k_grid(k_grid);

    int err = f(d_gram.data(), d_out.data(), d_deriv.data(), d_k_grid.data(), args...);
    EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
    if (out_size > 0)
        d_out.download(out);

    EXPECT_EQ(0, err) << "CUDA backprop function returned non-zero error code";

    return out;
}

inline uint64_t sig_length_(uint64_t dimension, uint64_t degree) {
    if (dimension == 0) return 1;
    uint64_t result = 1;
    uint64_t power = 1;
    for (uint64_t i = 0; i < degree; ++i) {
        power *= dimension;
        result += power;
    }
    return result;
}

template<typename FN, typename T, typename... Args>
void check_result_typed(FN f, std::vector<T>& path, std::vector<T>& true_, Args... args) {
    std::vector<T> out(true_.size() + 1);
    out[true_.size()] = static_cast<T>(-1.);

    DeviceBuffer<T> d_path(path);
    DeviceBuffer<T> d_out(out);

    int err;
    if constexpr (std::is_invocable_v<FN, T*, T*, Args...>)
        err = f(d_path.data(), d_out.data(), args...);
    else if constexpr (std::is_invocable_v<FN, T*, T*, Args..., bool>)
        err = f(d_path.data(), d_out.data(), args..., false);
    else if constexpr (std::is_invocable_v<FN, T*, T*, Args..., const T*, uint64_t>)
        err = f(d_path.data(), d_out.data(), args..., nullptr, (uint64_t)0);
    else
        err = f(d_path.data(), d_out.data(), args..., nullptr, (uint64_t)0, (uint64_t)0, (uint64_t)0, 0, 0, false);
    EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
    d_out.download(out);

    EXPECT_EQ(0, err) << "Signature function returned non-zero error code";

    const double eps = TYPED_EPSILON(T);
    for (uint64_t i = 0; i < true_.size(); ++i) {
        EXPECT_NEAR(static_cast<double>(true_[i]), static_cast<double>(out[i]), eps)
            << "Mismatch at index " << i;
    }

    EXPECT_NEAR(-1., static_cast<double>(out[true_.size()]), eps) << "Sentinel value was overwritten";
}

template<typename FN, typename T, typename... Args>
void check_result_2_typed(FN f, std::vector<T>& input1, std::vector<T>& input2, std::vector<T>& true_, Args... args) {
    std::vector<T> out(true_.size() + 1);
    out[true_.size()] = static_cast<T>(-1.);

    DeviceBuffer<T> d_input1(input1);
    DeviceBuffer<T> d_input2(input2);
    DeviceBuffer<T> d_out(out);

    int err = f(d_input1.data(), d_input2.data(), d_out.data(), args...);
    EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
    d_out.download(out);

    EXPECT_EQ(0, err) << "sig_combine_cuda returned non-zero error code";

    const double eps = TYPED_EPSILON(T);
    for (uint64_t i = 0; i < true_.size(); ++i) {
        EXPECT_NEAR(static_cast<double>(true_[i]), static_cast<double>(out[i]), eps)
            << "Mismatch at index " << i;
    }

    EXPECT_NEAR(-1., static_cast<double>(out[true_.size()]), eps) << "Sentinel value was overwritten";
}

template<typename T>
std::vector<T> compute_sig_on_gpu(const std::vector<T>& path, uint64_t dimension, uint64_t length, uint64_t degree) {
    uint64_t sig_len = sig_length_(dimension, degree);
    DeviceBuffer<T> d_path(path);
    DeviceBuffer<T> d_out(sig_len);

    int err;
    if constexpr (std::is_same_v<T, float>)
        err = signature_cuda_f(d_path.data(), d_out.data(), (uint64_t)1, dimension, length, degree, false, false, 1.f, true);
    else
        err = signature_cuda_d(d_path.data(), d_out.data(), (uint64_t)1, dimension, length, degree, false, false, 1., true);
    EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());

    std::vector<T> sig = d_out.download();
    EXPECT_EQ(0, err) << "signature_cuda returned non-zero error code in helper";
    return sig;
}

template<typename FN, typename T>
void check_backprop_result(
    FN f,
    std::vector<T>& path,
    std::vector<T>& sig,
    std::vector<T>& sig_derivs,
    std::vector<T>& expected_out,
    uint64_t dimension, uint64_t length, uint64_t degree,
    bool time_aug, bool lead_lag, T end_time
) {
    std::vector<T> out(expected_out.size() + 1);
    out[expected_out.size()] = static_cast<T>(-1.);

    DeviceBuffer<T> d_path(path);
    DeviceBuffer<T> d_out(out);
    DeviceBuffer<T> d_sig(sig);
    DeviceBuffer<T> d_sig_derivs(sig_derivs);

    int err;
    if constexpr (std::is_invocable_v<FN, T*, T*, T*, T*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, T, bool>)
        err = f(d_path.data(), d_out.data(), d_sig_derivs.data(), d_sig.data(), (uint64_t)1, dimension, length, degree, time_aug, lead_lag, end_time, true);
    else if constexpr (std::is_invocable_v<FN, T*, T*, T*, T*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, T, bool, const T*, uint64_t>)
        err = f(d_path.data(), d_out.data(), d_sig_derivs.data(), d_sig.data(), (uint64_t)1, dimension, length, degree, time_aug, lead_lag, end_time, true, nullptr, (uint64_t)0);
    else
        err = f(d_path.data(), d_out.data(), d_sig_derivs.data(), d_sig.data(), (uint64_t)1, dimension, length, degree, time_aug, lead_lag, end_time, true, nullptr, (uint64_t)0, (uint64_t)0, (uint64_t)0, 0, 0, false);
    EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
    d_out.download(out);

    EXPECT_EQ(0, err) << "sig_backprop returned non-zero error code";

    const double eps = TYPED_EPSILON(T);
    for (uint64_t i = 0; i < expected_out.size(); ++i) {
        EXPECT_NEAR(static_cast<double>(expected_out[i]), static_cast<double>(out[i]), eps)
            << "Backprop mismatch at index " << i;
    }

    EXPECT_NEAR(-1., static_cast<double>(out[expected_out.size()]), eps) << "Sentinel value was overwritten";
}

template<typename FN, typename T>
void check_batch_backprop_result(
    FN f,
    std::vector<T>& path,
    std::vector<T>& sig,
    std::vector<T>& sig_derivs,
    std::vector<T>& expected_out,
    uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree,
    bool time_aug, bool lead_lag, T end_time
) {
    std::vector<T> out(expected_out.size() + 1);
    out[expected_out.size()] = static_cast<T>(-1.);

    DeviceBuffer<T> d_path(path);
    DeviceBuffer<T> d_out(out);
    DeviceBuffer<T> d_sig(sig);
    DeviceBuffer<T> d_sig_derivs(sig_derivs);

    int err;
    if constexpr (std::is_invocable_v<FN, T*, T*, T*, T*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, T, bool>)
        err = f(d_path.data(), d_out.data(), d_sig_derivs.data(), d_sig.data(), batch_size, dimension, length, degree, time_aug, lead_lag, end_time, true);
    else if constexpr (std::is_invocable_v<FN, T*, T*, T*, T*, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool, T, bool, const T*, uint64_t>)
        err = f(d_path.data(), d_out.data(), d_sig_derivs.data(), d_sig.data(), batch_size, dimension, length, degree, time_aug, lead_lag, end_time, true, nullptr, (uint64_t)0);
    else
        err = f(d_path.data(), d_out.data(), d_sig_derivs.data(), d_sig.data(), batch_size, dimension, length, degree, time_aug, lead_lag, end_time, true, nullptr, (uint64_t)0, (uint64_t)0, (uint64_t)0, 0, 0, false);
    EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
    d_out.download(out);

    EXPECT_EQ(0, err) << "sig_backprop returned non-zero error code";

    const double eps = TYPED_EPSILON(T);
    for (uint64_t i = 0; i < expected_out.size(); ++i) {
        EXPECT_NEAR(static_cast<double>(expected_out[i]), static_cast<double>(out[i]), eps)
            << "Batch backprop mismatch at index " << i;
    }

    EXPECT_NEAR(-1., static_cast<double>(out[expected_out.size()]), eps) << "Sentinel value was overwritten";
}

template<typename FN, typename T, typename... Args>
void check_result_backprop_typed(FN f, std::vector<T>& sig, std::vector<T>& true_, std::vector<T>& derivs, Args... args) {
    std::vector<T> out(true_.size() + 1);
    out[true_.size()] = static_cast<T>(-1.);

    DeviceBuffer<T> d_sig(sig);
    DeviceBuffer<T> d_out(out);
    DeviceBuffer<T> d_derivs(derivs);

    int err = f(d_sig.data(), d_out.data(), d_derivs.data(), args...);
    EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
    d_out.download(out);

    EXPECT_EQ(0, err) << "Backprop function returned non-zero error code";

    const double eps = TYPED_EPSILON(T);
    for (uint64_t i = 0; i < true_.size(); ++i) {
        EXPECT_NEAR(static_cast<double>(true_[i]), static_cast<double>(out[i]), eps)
            << "Mismatch at index " << i;
    }

    EXPECT_NEAR(-1., static_cast<double>(out[true_.size()]), eps) << "Sentinel value was overwritten";
}

template<typename FN, typename T, typename... Args>
void check_result_batch_backprop_typed(FN f, std::vector<T>& sig, std::vector<T>& true_, std::vector<T>& derivs, Args... args) {
    check_result_backprop_typed(f, sig, true_, derivs, args...);
}

template<typename T>
std::vector<T> compute_batch_sig_on_gpu(const std::vector<T>& path, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree) {
    uint64_t sig_len = sig_length_(dimension, degree) * batch_size;
    DeviceBuffer<T> d_path(path);
    DeviceBuffer<T> d_out(sig_len);

    int err;
    if constexpr (std::is_same_v<T, float>)
        err = signature_cuda_f(d_path.data(), d_out.data(), batch_size, dimension, length, degree, false, false, 1.f, true);
    else
        err = signature_cuda_d(d_path.data(), d_out.data(), batch_size, dimension, length, degree, false, false, 1., true);
    EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());

    std::vector<T> sig = d_out.download();
    EXPECT_EQ(0, err) << "signature_cuda returned non-zero error code in helper";
    return sig;
}
