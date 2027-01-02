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
#include "trees/basis_counts.h"

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

namespace {

template<typename T>
std::vector<T> make_gram(const std::vector<T>& p1, const std::vector<T>& p2, uint64_t dim, uint64_t len1, uint64_t len2) {
    std::vector<T> out((len1 - 1) * (len2 - 1));
    for (uint64_t i = 0; i + 1 < len1; ++i) {
        for (uint64_t j = 0; j + 1 < len2; ++j) {
            T sum = T(0);
            for (uint64_t c = 0; c < dim; ++c) {
                T dx = p1[(i + 1) * dim + c] - p1[i * dim + c];
                T dy = p2[(j + 1) * dim + c] - p2[j * dim + c];
                sum += dx * dy;
            }
            out[i * (len2 - 1) + j] = sum;
        }
    }
    return out;
}

// The combine of two transforms must be the transform of the concatenated path, for every split of the path, and
// its backward pass must match central differences.
template<typename T, typename Transform, typename Combine, typename Backprop>
void check_cuda_combine(uint64_t width, bool scalar_term, const Transform& transform, const Combine& combine, const Backprop& backprop) {
    const uint64_t dim = 2, len = 5;
    const double tol = std::is_same_v<T, float> ? 1e-5 : 1e-12;
    const std::vector<T> path = { T(0), T(0), T(0.2), T(-0.1), T(0.4), T(0.3), T(0.1), T(0.5), T(0.45), T(0.35) };
    const auto piece = [&](uint64_t first, uint64_t last) {
        DeviceBuffer<T> d_path(std::vector<T>(path.begin() + first * dim, path.begin() + (last + 1) * dim)), d_out(width);
        EXPECT_EQ(0, transform(d_path.data(), d_out.data(), last - first + 1));
        return d_out.download();
    };
    const auto combined = [&](const std::vector<T>& left, const std::vector<T>& right) {
        DeviceBuffer<T> d_left(left), d_right(right), d_out(width);
        EXPECT_EQ(0, combine(d_left.data(), d_right.data(), d_out.data()));
        return d_out.download();
    };
    std::vector<T> derivs(width);
    for (uint64_t i = 0; i < width; ++i) derivs[i] = T(0.1) * static_cast<T>(i % 7) - T(0.25);

    const auto whole = piece(0, len - 1);
    for (uint64_t split = 1; split + 1 < len; ++split) {
        const auto left = piece(0, split), right = piece(split, len - 1);
        const auto out = combined(left, right);
        for (uint64_t i = 0; i < width; ++i) EXPECT_NEAR(out[i], whole[i], tol);

        DeviceBuffer<T> d_derivs(derivs), d_left(left), d_right(right), d_left_grad(width), d_right_grad(width);
        ASSERT_EQ(0, backprop(d_derivs.data(), d_left_grad.data(), d_right_grad.data(), d_left.data(), d_right.data()));
        const auto left_grad = d_left_grad.download(), right_grad = d_right_grad.download();
        const double eps = std::is_same_v<T, float> ? 1e-2 : 1e-6;
        const double grad_tol = std::is_same_v<T, float> ? 1e-3 : 1e-8;
        const auto check_grad = [&](const auto& kernel, const std::vector<T>& point, const std::vector<T>& grad) {
            for (uint64_t k = scalar_term; k < width; ++k) {
                auto plus = point, minus = point;
                plus[k] += static_cast<T>(eps); minus[k] -= static_cast<T>(eps);
                const auto up = kernel(plus), down = kernel(minus);
                double expected = 0.;
                for (uint64_t i = 0; i < width; ++i) expected += derivs[i] * (static_cast<double>(up[i]) - down[i]) / (2. * eps);
                EXPECT_NEAR(grad[k], expected, grad_tol);
            }
        };
        check_grad([&](const auto& x) { return combined(x, right); }, left, left_grad);
        check_grad([&](const auto& x) { return combined(left, x); }, right, right_grad);
    }
}

template<typename T>
void check_cuda_sig_combine() {
    const uint64_t dim = 2, deg = 3;
    const auto signature = [] { if constexpr (std::is_same_v<T, float>) return &::signature_cuda_f; else return &::signature_cuda_d; }();
    const auto branched_sig = [] { if constexpr (std::is_same_v<T, float>) return &::branched_sig_cuda_f; else return &::branched_sig_cuda_d; }();
    const auto combine = [] { if constexpr (std::is_same_v<T, float>) return &::sig_combine_cuda_f; else return &::sig_combine_cuda_d; }();
    const auto backprop = [] { if constexpr (std::is_same_v<T, float>) return &::sig_combine_backprop_cuda_f; else return &::sig_combine_backprop_cuda_d; }();
    const auto branched_combine = [] { if constexpr (std::is_same_v<T, float>) return &::branched_sig_combine_cuda_f; else return &::branched_sig_combine_cuda_d; }();
    const auto branched_backprop = [] { if constexpr (std::is_same_v<T, float>) return &::branched_sig_combine_backprop_cuda_f; else return &::branched_sig_combine_backprop_cuda_d; }();
    for (const int kind : { 0, 1, 2 }) {  // words, trees, forests
        const bool words = kind == 0, planar = kind == 2;
        if (!words) { ASSERT_EQ(0, prepare_branched_sig_cuda(dim, deg, planar, false)); }
        const uint64_t full = words ? sig_length_(dim, deg) : compute_branched_sig_length(dim, deg, planar);
        for (const bool scalar_term : { true, false })
            check_cuda_combine<T>(scalar_term ? full : full - 1, scalar_term,
                [&](const T* path, T* out, uint64_t n) {
                    return words ? signature(path, out, 1, dim, n, deg, false, false, T(1), scalar_term, nullptr, 0, 0, 0, 2, 0, false)
                        : branched_sig(path, out, 1, dim, n, deg, false, false, T(1), planar, scalar_term, nullptr, 0, 0, 0, false);
                },
                [&](const T* left, const T* right, T* out) {
                    return words ? combine(left, right, out, 1, dim, deg, scalar_term)
                        : branched_combine(left, right, out, 1, dim, deg, planar, scalar_term);
                },
                [&](const T* derivs, T* left_grad, T* right_grad, const T* left, const T* right) {
                    return words ? backprop(derivs, left_grad, right_grad, left, right, 1, dim, deg, scalar_term)
                        : branched_backprop(left, right, derivs, left_grad, right_grad, 1, dim, deg, planar, scalar_term);
                });
    }
}

template<typename T>
void check_cuda_log_sig_combine() {
    const uint64_t dim = 2, deg = 4;
    ASSERT_EQ(0, prepare_log_sig_cuda(dim, deg, 3, false));
    ASSERT_EQ(0, prepare_branched_log_sig_cuda(dim, deg, 3, true, false));
    const auto log_sig = [] { if constexpr (std::is_same_v<T, float>) return &::log_sig_from_path_cuda_f; else return &::log_sig_from_path_cuda_d; }();
    const auto branched_log_sig = [] { if constexpr (std::is_same_v<T, float>) return &::branched_log_sig_from_path_cuda_f; else return &::branched_log_sig_from_path_cuda_d; }();
    const auto combine = [] { if constexpr (std::is_same_v<T, float>) return &::log_sig_combine_cuda_f; else return &::log_sig_combine_cuda_d; }();
    const auto backprop = [] { if constexpr (std::is_same_v<T, float>) return &::log_sig_combine_backprop_cuda_f; else return &::log_sig_combine_backprop_cuda_d; }();
    const auto branched_combine = [] { if constexpr (std::is_same_v<T, float>) return &::branched_log_sig_combine_cuda_f; else return &::branched_log_sig_combine_cuda_d; }();
    const auto branched_backprop = [] { if constexpr (std::is_same_v<T, float>) return &::branched_log_sig_combine_backprop_cuda_f; else return &::branched_log_sig_combine_backprop_cuda_d; }();
    for (const bool words : { true, false }) {
        check_cuda_combine<T>(words ? log_sig_length_(dim, deg) : compute_branched_log_sig_length(dim, deg, true), false,
            [&](const T* path, T* out, uint64_t n) { return (words ? log_sig : branched_log_sig)(path, out, 1, n, dim, deg, false); },
            [&](const T* left, const T* right, T* out) { return (words ? combine : branched_combine)(left, right, out, 1, dim, deg); },
            [&](const T* derivs, T* left_grad, T* right_grad, const T* left, const T* right) {
                return (words ? backprop : branched_backprop)(derivs, left_grad, right_grad, left, right, 1, dim, deg);
            });
    }
}

template<typename T>
void check_cuda_log_sig_ops() {
    const uint64_t dim = 2, deg = 3;
    ASSERT_EQ(0, prepare_log_sig_cuda(dim, deg, 2, false));
    ASSERT_EQ(0, prepare_log_sig_cuda(dim, deg, 3, false));
    const uint64_t lsl = log_sig_length_(dim, deg);
    const uint64_t sl = sig_length_(dim, deg);
    const double tol = std::is_same_v<T, float> ? 1e-3 : 1e-10;

    std::vector<T> path1 = { T(0), T(0), T(0.2), T(-0.15), T(0.35), T(0.25) };

    DeviceBuffer<T> d_p1(path1), d_ls1(lsl), d_sig_exp(sl), d_sig_ref(sl);
    if constexpr (std::is_same_v<T, float>) {
        ASSERT_EQ(0, log_sig_from_path_cuda_f(d_p1.data(), d_ls1.data(), 1, 3, dim, deg));
        ASSERT_EQ(0, logsig_to_sig_cuda_f(d_ls1.data(), d_sig_exp.data(), 1, dim, deg, 2, true));
        ASSERT_EQ(0, signature_cuda_f(d_p1.data(), d_sig_ref.data(), 1, dim, 3, deg, false, false, 1.f, true));
    } else {
        ASSERT_EQ(0, log_sig_from_path_cuda_d(d_p1.data(), d_ls1.data(), 1, 3, dim, deg));
        ASSERT_EQ(0, logsig_to_sig_cuda_d(d_ls1.data(), d_sig_exp.data(), 1, dim, deg, 2, true));
        ASSERT_EQ(0, signature_cuda_d(d_p1.data(), d_sig_ref.data(), 1, dim, 3, deg, false, false, 1., true));
    }
    EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
    auto sig_exp = d_sig_exp.download(), sig_ref = d_sig_ref.download();
    for (uint64_t i = 0; i < sl; ++i)
        EXPECT_NEAR(static_cast<double>(sig_exp[i]), static_cast<double>(sig_ref[i]), tol);

    std::vector<T> d_ls(lsl), d_sig(sl);
    for (uint64_t i = 0; i < lsl; ++i) d_ls[i] = static_cast<T>(0.15 * (i + 1));
    for (uint64_t i = 0; i < sl; ++i) d_sig[i] = static_cast<T>(0.1 * (i + 1));
    DeviceBuffer<T> d_ls_deriv(d_ls), d_sig_deriv(d_sig);
    DeviceBuffer<T> d_grad_path(path1.size()), d_grad_exp_ls(lsl);
    if constexpr (std::is_same_v<T, float>) {
        ASSERT_EQ(0, logsig_to_sig_backprop_cuda_f(d_ls1.data(), d_grad_exp_ls.data(), d_sig_deriv.data(), 1, dim, deg, 2, true));
        ASSERT_EQ(0, log_sig_from_path_backprop_cuda_f(d_ls_deriv.data(), d_grad_path.data(), d_p1.data(), 1, 3, dim, deg));
        DeviceBuffer<float> d_s2l_out(sl);
        ASSERT_EQ(0, sig_to_log_sig_backprop_cuda_f(d_sig_ref.data(), d_s2l_out.data(), d_ls_deriv.data(), 1, dim, deg, 2, true));
        EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
        for (float v : d_grad_path.download()) EXPECT_TRUE(std::isfinite(v));
        for (float v : d_grad_exp_ls.download()) EXPECT_TRUE(std::isfinite(v));
    } else {
        ASSERT_EQ(0, logsig_to_sig_backprop_cuda_d(d_ls1.data(), d_grad_exp_ls.data(), d_sig_deriv.data(), 1, dim, deg, 2, true));
        ASSERT_EQ(0, log_sig_from_path_backprop_cuda_d(d_ls_deriv.data(), d_grad_path.data(), d_p1.data(), 1, 3, dim, deg));
        EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
        auto grad_exp_ls = d_grad_exp_ls.download();
        auto grad_path = d_grad_path.download();
        auto ls1_host = d_ls1.download();
        const double eps = 1e-6;
        for (uint64_t k = 0; k < lsl; ++k) {
            std::vector<double> lp = ls1_host, lm = ls1_host;
            lp[k] += eps; lm[k] -= eps;
            DeviceBuffer<double> d_lp(lp), d_lm(lm), d_op(sl), d_om(sl);
            ASSERT_EQ(0, logsig_to_sig_cuda_d(d_lp.data(), d_op.data(), 1, dim, deg, 2, true));
            ASSERT_EQ(0, logsig_to_sig_cuda_d(d_lm.data(), d_om.data(), 1, dim, deg, 2, true));
            auto op = d_op.download(), om = d_om.download();
            double fd = 0.;
            for (uint64_t i = 0; i < sl; ++i) fd += d_sig[i] * (op[i] - om[i]) / (2. * eps);
            EXPECT_NEAR(grad_exp_ls[k], fd, 1e-6);
        }
        for (uint64_t idx = 0; idx < path1.size(); ++idx) {
            std::vector<double> pp = path1, pm = path1;
            pp[idx] += eps; pm[idx] -= eps;
            DeviceBuffer<double> d_pp(pp), d_pm(pm), d_op(lsl), d_om(lsl);
            ASSERT_EQ(0, log_sig_from_path_cuda_d(d_pp.data(), d_op.data(), 1, 3, dim, deg));
            ASSERT_EQ(0, log_sig_from_path_cuda_d(d_pm.data(), d_om.data(), 1, 3, dim, deg));
            auto op = d_op.download(), om = d_om.download();
            double fd = 0.;
            for (uint64_t i = 0; i < lsl; ++i) fd += d_ls[i] * (op[i] - om[i]) / (2. * eps);
            EXPECT_NEAR(grad_path[idx], fd, 1e-6);
        }
    }
}

template<typename T>
void check_cuda_kernels_and_branched() {
    const uint64_t dim = 2, len1 = 4, len2 = 3;
    std::vector<T> p1 = { T(0), T(0), T(0.15), T(-0.1), T(0.25), T(0.12), T(0.1), T(0.22) };
    std::vector<T> p2 = { T(0), T(0), T(-0.1), T(0.18), T(0.2), T(0.05) };
    std::vector<T> g = make_gram(p1, p2, dim, len1, len2);
    const uint64_t g_len = (len1 - 1) * (len2 - 1);
    const uint64_t depth = 2;

    DeviceBuffer<T> d_p1(p1), d_p2(p2), d_g(g), d_one(std::vector<T>{ T(1) });
    DeviceBuffer<T> d_bk_fd(1), d_bk_grad_fd(g_len);
    if constexpr (std::is_same_v<T, float>) {
        DeviceBuffer<float> d_kf(1), d_kpf(1), d_kgrid(len1 * len2), d_kg(g_len), d_g1(p1.size()), d_g2(p2.size());
        ASSERT_EQ(0, sig_kernel_cuda_f(d_g.data(), d_kf.data(), 1, dim, len1, len2, 0, 0, false));
        ASSERT_EQ(0, sig_kernel_cuda_f(d_g.data(), d_kgrid.data(), 1, dim, len1, len2, 0, 0, true));
        ASSERT_EQ(0, sig_kernel_backprop_cuda_f(d_g.data(), d_kg.data(), d_one.data(), d_kgrid.data(), 1, dim, len1, len2, 0, 0, false));
        ASSERT_EQ(0, sig_kernel_paths_cuda_f(d_p1.data(), d_p2.data(), d_kpf.data(), 1, 1, false, false, dim, len1, len2, 0, 0, 0, 1.f));
        ASSERT_EQ(0, sig_kernel_paths_backprop_cuda_f(d_p1.data(), d_p2.data(), d_one.data(), d_g1.data(), d_g2.data(), 1, 1, false, false, dim, len1, len2, 0, 0, 0, 1.f));
        EXPECT_NEAR(d_kf.download()[0], d_kpf.download()[0], 1e-4f);

        // transform_path_cuda_f + backprop_f
        DeviceBuffer<float> d_ta(len1 * (dim + 1)), d_ta_bp(p1.size());
        ASSERT_EQ(0, transform_path_cuda_f(d_p1.data(), d_ta.data(), 1, dim, len1, true, false, 1.f));
        ASSERT_EQ(0, transform_path_backprop_cuda_f(d_ta.data(), d_ta_bp.data(), 1, dim, len1, true, false, 1.f));
        EXPECT_EQ(2, transform_path_cuda_f(d_p1.data(), d_ta.data(), 1, 0, len1, false, false, 1.f));
        EXPECT_EQ(2, transform_path_cuda_f(d_p1.data(), d_ta.data(), 1, dim, 1, true, false, 1.f));
        EXPECT_EQ(2, transform_path_cuda_f(d_p1.data(), d_ta.data(), 1, dim, 0, false, true, 1.f));
        EXPECT_EQ(2, transform_path_backprop_cuda_f(d_ta.data(), d_ta_bp.data(), 1, dim, 0, false, true, 1.f));

        ASSERT_EQ(0, branched_sig_kernel_cuda_f(d_g.data(), d_bk_fd.data(), 1, dim, len1, len2, depth, 0, 0, false));
        ASSERT_EQ(0, branched_sig_kernel_backprop_cuda_f(d_g.data(), d_bk_grad_fd.data(), d_one.data(), nullptr, 1, dim, len1, len2, depth, 0, 0, false));
    } else {
        ASSERT_EQ(0, branched_sig_kernel_cuda_d(d_g.data(), d_bk_fd.data(), 1, dim, len1, len2, depth, 0, 0, false));
        ASSERT_EQ(0, branched_sig_kernel_backprop_cuda_d(d_g.data(), d_bk_grad_fd.data(), d_one.data(), nullptr, 1, dim, len1, len2, depth, 0, 0, false));
        EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
        auto grad_fd = d_bk_grad_fd.download();
        const double eps = 1e-6;
        for (uint64_t idx = 0; idx < g_len; ++idx) {
            std::vector<double> gp = g, gm = g;
            gp[idx] += eps; gm[idx] -= eps;
            DeviceBuffer<double> d_gp(gp), d_gm(gm), d_vp(1), d_vm(1);
            ASSERT_EQ(0, branched_sig_kernel_cuda_d(d_gp.data(), d_vp.data(), 1, dim, len1, len2, depth, 0, 0, false));
            ASSERT_EQ(0, branched_sig_kernel_cuda_d(d_gm.data(), d_vm.data(), 1, dim, len1, len2, depth, 0, 0, false));
            EXPECT_NEAR(grad_fd[idx], (d_vp.download()[0] - d_vm.download()[0]) / (2. * eps), 1e-6);
        }
    }
    EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
    EXPECT_GT(d_bk_fd.download()[0], T(0));

    if constexpr (std::is_same_v<T, float>) {
        std::vector<uint64_t> tree_data = { 1, 1, 0, 0 }; // 1 forest, 1 tree (root label 0, 0 children)
        ASSERT_EQ(0, prepare_branched_sig_coef_cuda(tree_data.data(), tree_data.size(), dim, dim, 1, false, false));
        DeviceBuffer<float> d_coefs(1), d_cderiv(std::vector<float>{ 1.f }), d_cgrad(p1.size());
        ASSERT_EQ(0, branched_sig_coef_cuda_f(d_p1.data(), d_coefs.data(), tree_data.data(), tree_data.size(), 1, dim, len1, 1, false, false, 1.f, false));
        ASSERT_EQ(0, branched_sig_coef_backprop_cuda_f(d_p1.data(), d_cgrad.data(), d_coefs.data(), d_cderiv.data(), tree_data.data(), tree_data.size(), 1, dim, len1, 1, false, false, 1.f, false));
        EXPECT_NEAR(d_coefs.download()[0], p1[(len1 - 1) * dim] - p1[0], 1e-5f);
    }
}

// Single-pair calls of the infinite-depth kernel functions in dimension 2. Corrected paths have levels 1 and 2.
template<typename T>
struct BranchedPoly {
    using Vec = std::vector<T>;

    static Vec scale(const Vec& gram, uint64_t segments) {
        DeviceBuffer<T> d_gram(gram), d_fit(2);
        if constexpr (std::is_same_v<T, float>) EXPECT_EQ(0, branched_sig_kernel_polynomial_scale_cuda_f(d_gram.data(), d_fit.data(), 1, segments));
        else EXPECT_EQ(0, branched_sig_kernel_polynomial_scale_cuda_d(d_gram.data(), d_fit.data(), 1, segments));
        return d_fit.download();
    }

    static Vec scale_linear(const Vec& increments) {
        DeviceBuffer<T> d_increments(increments), d_fit(2);
        if constexpr (std::is_same_v<T, float>) EXPECT_EQ(0, branched_sig_kernel_polynomial_scale_linear_cuda_f(d_increments.data(), d_fit.data(), 1, increments.size() / 2, 2));
        else EXPECT_EQ(0, branched_sig_kernel_polynomial_scale_linear_cuda_d(d_increments.data(), d_fit.data(), 1, increments.size() / 2, 2));
        return d_fit.download();
    }

    static Vec kernel(const Vec& gram, uint64_t len1, uint64_t len2, bool grid) {
        DeviceBuffer<T> d_gram(gram), d_out(grid ? len1 * len2 : 1);
        if constexpr (std::is_same_v<T, float>) EXPECT_EQ(0, branched_sig_kernel_polynomial_cuda_f(d_gram.data(), d_out.data(), nullptr, 1, 2, len1, len2, grid));
        else EXPECT_EQ(0, branched_sig_kernel_polynomial_cuda_d(d_gram.data(), d_out.data(), nullptr, 1, 2, len1, len2, grid));
        return d_out.download();
    }

    static Vec kernel_grad(const Vec& gram, uint64_t len1, uint64_t len2) {
        const Vec one = { T(1) };
        DeviceBuffer<T> d_gram(gram), d_one(one), d_grad(gram.size());
        if constexpr (std::is_same_v<T, float>) EXPECT_EQ(0, branched_sig_kernel_polynomial_backprop_cuda_f(d_gram.data(), d_grad.data(), d_one.data(), nullptr, 1, 2, len1, len2, false));
        else EXPECT_EQ(0, branched_sig_kernel_polynomial_backprop_cuda_d(d_gram.data(), d_grad.data(), d_one.data(), nullptr, 1, 2, len1, len2, false));
        return d_grad.download();
    }

    static Vec corrected_scale(const Vec& gen, uint64_t order) {
        DeviceBuffer<T> d_gen(gen), d_fit(2);
        if constexpr (std::is_same_v<T, float>) EXPECT_EQ(0, branched_sig_kernel_polynomial_corrected_scale_cuda_f(d_gen.data(), d_fit.data(), 1, gen.size() / 6, 2, 2, order));
        else EXPECT_EQ(0, branched_sig_kernel_polynomial_corrected_scale_cuda_d(d_gen.data(), d_fit.data(), 1, gen.size() / 6, 2, 2, order));
        return d_fit.download();
    }

    static Vec corrected(const Vec& gen1, const Vec& gen2, uint64_t order) {
        DeviceBuffer<T> d_gen1(gen1), d_gen2(gen2), d_out(1);
        if constexpr (std::is_same_v<T, float>) EXPECT_EQ(0, branched_sig_kernel_polynomial_corrected_cuda_f(d_gen1.data(), d_gen2.data(), d_out.data(), 1, 2, 2, gen1.size() / 6, gen2.size() / 6, order, false));
        else EXPECT_EQ(0, branched_sig_kernel_polynomial_corrected_cuda_d(d_gen1.data(), d_gen2.data(), d_out.data(), 1, 2, 2, gen1.size() / 6, gen2.size() / 6, order, false));
        return d_out.download();
    }

    static std::vector<Vec> corrected_grad(const Vec& gen1, const Vec& gen2, uint64_t order) {
        const Vec one = { T(1) };
        DeviceBuffer<T> d_gen1(gen1), d_gen2(gen2), d_one(one), d_grad1(gen1.size() / 3), d_grad2(gen2.size() / 3), d_pull1(1), d_pull2(1);
        if constexpr (std::is_same_v<T, float>) EXPECT_EQ(0, branched_sig_kernel_polynomial_corrected_backprop_cuda_f(d_gen1.data(), d_gen2.data(), d_one.data(), d_grad1.data(), d_grad2.data(), d_pull1.data(), d_pull2.data(), 1, 2, 2, gen1.size() / 6, gen2.size() / 6, order, false));
        else EXPECT_EQ(0, branched_sig_kernel_polynomial_corrected_backprop_cuda_d(d_gen1.data(), d_gen2.data(), d_one.data(), d_grad1.data(), d_grad2.data(), d_pull1.data(), d_pull2.data(), 1, 2, 2, gen1.size() / 6, gen2.size() / 6, order, false));
        return { d_grad1.download(), d_grad2.download(), d_pull1.download(), d_pull2.download() };
    }
};

template<typename T>
void check_cuda_branched_poly_kernels() {
    using K = BranchedPoly<T>;
    const uint64_t dim = 2, len1 = 4, len2 = 3;
    const std::vector<T> p1 = { T(0), T(0), T(0.9), T(-0.6), T(1.4), T(0.7), T(0.5), T(1.3) };
    const std::vector<T> p2 = { T(0), T(0), T(-0.7), T(1.1), T(1.2), T(0.4) };
    const double tol = std::is_same_v<T, float> ? 1e-4 : 1e-10;

    // The scale a solves max_s K(a x, a x)(s, s) = 4 - 3 a^2.
    auto self = make_gram(p1, p1, dim, len1, len1);
    const auto fit = K::scale(self, len1 - 1);
    const T a = fit[0];
    ASSERT_GT(a, T(0));
    ASSERT_LT(a, T(1));
    const auto linear_fit = K::scale_linear({ T(0.9), T(-0.6), T(0.5), T(1.3), T(-0.9), T(0.6) });
    EXPECT_NEAR(linear_fit[0], a, tol);
    for (T& v : self) v *= a * a;
    const auto grid = K::kernel(self, len1, len1, true);
    T largest = T(0);
    for (uint64_t i = 0; i < len1; ++i) largest = std::max(largest, grid[i * (len1 + 1)]);
    EXPECT_NEAR(largest, 4. - 3. * a * a, tol);
    EXPECT_NEAR(grid[static_cast<uint64_t>(fit[1]) * (len1 + 1)], largest, tol);

    // Both solvers agree without corrections.
    const T gain = T(0.3);
    auto gram = make_gram(p1, p2, dim, len1, len2);
    for (T& v : gram) v *= gain;
    const T value = K::kernel(gram, len1, len2, false)[0];
    const auto generators = [&](const std::vector<T>& path, T scale, T correction) {
        std::vector<T> gen;
        for (uint64_t i = 0; i + dim < path.size(); i += dim) {
            for (uint64_t c = 0; c < dim; ++c) gen.push_back(scale * (path[i + dim + c] - path[i + c]));
            for (uint64_t c = 0; c < dim * dim; ++c) gen.push_back(c % (dim + 1) ? T(0) : scale * scale * correction);
        }
        return gen;
    };
    EXPECT_NEAR(K::corrected(generators(p1, gain, T(0)), generators(p2, T(1), T(0)), 12)[0], value, tol);

    const uint64_t order = 4;
    const auto gen1 = generators(p1, T(0.5), T(-0.2)), gen2 = generators(p2, T(0.6), T(-0.3));
    const auto corrected_fit = K::corrected_scale(generators(p1, T(1), T(-0.2)), order);
    EXPECT_GT(corrected_fit[0], T(0));
    EXPECT_LT(corrected_fit[0], T(1));

    const auto gram_grad = K::kernel_grad(gram, len1, len2);
    const auto corrected_grads = K::corrected_grad(gen1, gen2, order);
    if constexpr (std::is_same_v<T, double>) {
        const double eps = 1e-6;
        const auto check = [&](const auto& kernel, const std::vector<double>& point, const std::vector<double>& grad, uint64_t width) {
            // Differentiate in the first dim entries of every row of the given width.
            for (uint64_t i = 0; i < grad.size(); ++i) {
                const uint64_t index = i / dim * width + i % dim;
                auto plus = point, minus = point;
                plus[index] += eps; minus[index] -= eps;
                EXPECT_NEAR(grad[i], (kernel(plus)[0] - kernel(minus)[0]) / (2. * eps), 1e-6);
            }
        };
        check([&](const auto& g) { return K::kernel(g, len1, len2, false); }, gram, gram_grad, dim);
        check([&](const auto& g) { return K::corrected(g, gen2, order); }, gen1, corrected_grads[0], 6);
        check([&](const auto& g) { return K::corrected(gen1, g, order); }, gen2, corrected_grads[1], 6);

        // Derivatives with respect to the logarithms of the scales.
        const double up = std::exp(eps), down = std::exp(-eps);
        EXPECT_NEAR(corrected_grads[2][0], (K::corrected(generators(p1, 0.5 * up, -0.2), gen2, order)[0]
            - K::corrected(generators(p1, 0.5 * down, -0.2), gen2, order)[0]) / (2. * eps), 1e-6);
        EXPECT_NEAR(corrected_grads[3][0], (K::corrected(gen1, generators(p2, 0.6 * up, -0.3), order)[0]
            - K::corrected(gen1, generators(p2, 0.6 * down, -0.3), order)[0]) / (2. * eps), 1e-6);
    }
}

// Every row must match the call on that prefix, and derivatives of the last row only must give the
// gradient of the plain call.
template<typename T>
void check_cuda_stream() {
    const uint64_t dim = 2, deg = 3, len = 4, steps = len - 1;
    const double tol = std::is_same_v<T, float> ? 1e-5 : 1e-12;
    std::vector<T> path = { T(0), T(0), T(0.2), T(-0.1), T(0.4), T(0.3), T(0.1), T(0.5) };
    std::vector<T> correction = { T(0.1), T(-0.2), T(0.05), T(0.3) };
    DeviceBuffer<T> d_path(path), d_correction(correction);
    ASSERT_EQ(0, prepare_log_sig_cuda(dim, deg, 3, false));
    ASSERT_EQ(0, prepare_branched_sig_cuda(dim, deg, false, false));
    ASSERT_EQ(0, prepare_branched_sig_cuda(dim, deg, true, false));
    ASSERT_EQ(0, prepare_branched_log_sig_cuda(dim, deg, 3, true, false));
    const auto signature = [] { if constexpr (std::is_same_v<T, float>) return &::signature_cuda_f; else return &::signature_cuda_d; }();
    const auto sig_backprop = [] { if constexpr (std::is_same_v<T, float>) return &::sig_backprop_cuda_f; else return &::sig_backprop_cuda_d; }();
    const auto branched_sig = [] { if constexpr (std::is_same_v<T, float>) return &::branched_sig_cuda_f; else return &::branched_sig_cuda_d; }();
    const auto branched_sig_backprop = [] { if constexpr (std::is_same_v<T, float>) return &::branched_sig_backprop_cuda_f; else return &::branched_sig_backprop_cuda_d; }();
    const auto log_sig_from_path = [] { if constexpr (std::is_same_v<T, float>) return &::log_sig_from_path_cuda_f; else return &::log_sig_from_path_cuda_d; }();
    const auto log_sig_from_path_backprop = [] { if constexpr (std::is_same_v<T, float>) return &::log_sig_from_path_backprop_cuda_f; else return &::log_sig_from_path_backprop_cuda_d; }();
    const auto branched_log_sig_from_path = [] { if constexpr (std::is_same_v<T, float>) return &::branched_log_sig_from_path_cuda_f; else return &::branched_log_sig_from_path_cuda_d; }();
    const auto branched_log_sig_from_path_backprop = [] { if constexpr (std::is_same_v<T, float>) return &::branched_log_sig_from_path_backprop_cuda_f; else return &::branched_log_sig_from_path_backprop_cuda_d; }();

    const auto check = [&](uint64_t width, const auto& forward, const auto& backward) {
        std::vector<T> last(width, T(0)), derivs(steps * width, T(0));
        for (uint64_t i = 1; i < width; ++i) last[i] = derivs[(steps - 1) * width + i] = T(0.1) * static_cast<T>(i);
        DeviceBuffer<T> rows(steps * width), row(width), grad(path.size()), expected(path.size());
        DeviceBuffer<T> d_last(last), d_derivs(derivs);
        ASSERT_EQ(0, forward(rows.data(), len, true));
        ASSERT_EQ(0, backward(d_derivs.data(), grad.data(), rows.data(), true));
        const auto h_rows = rows.download();
        for (uint64_t t = 0; t < steps; ++t) {
            ASSERT_EQ(0, forward(row.data(), t + 2, false));
            const auto h_row = row.download();
            for (uint64_t i = 0; i < width; ++i) EXPECT_NEAR(h_rows[t * width + i], h_row[i], tol);
        }
        ASSERT_EQ(0, backward(d_last.data(), expected.data(), row.data(), false));
        const auto h_grad = grad.download(), h_expected = expected.download();
        for (uint64_t i = 0; i < path.size(); ++i) EXPECT_NEAR(h_grad[i], h_expected[i], tol);
    };

    for (const uint64_t correction_len : { uint64_t(0), dim * dim }) {
        const T* const c = correction_len ? d_correction.data() : nullptr;
        check(sig_length_(dim, deg),
            [&](T* out, uint64_t n, bool stream) {
                return signature(d_path.data(), out, 1, dim, n, deg, false, false, T(1), true, c, correction_len, 0, 0, 2, 0, stream);
            },
            [&](const T* derivs, T* out, const T* sig, bool stream) {
                return sig_backprop(d_path.data(), out, derivs, sig, 1, dim, len, deg, false, false, T(1), true, c, correction_len, 0, 0, 2, 0, stream);
            });
        for (const bool planar : { false, true })
            check(compute_branched_sig_length(dim, deg, planar),
                [&](T* out, uint64_t n, bool stream) {
                    return branched_sig(d_path.data(), out, 1, dim, n, deg, false, false, T(1), planar, true, c, correction_len, 0, 0, stream);
                },
                [&](const T* derivs, T* out, const T* sig, bool stream) {
                    return branched_sig_backprop(d_path.data(), out, derivs, sig, 1, dim, len, deg, false, false, T(1), planar, true, c, correction_len, 0, 0, stream);
                });
    }
    check(log_sig_length_(dim, deg),
        [&](T* out, uint64_t n, bool stream) { return log_sig_from_path(d_path.data(), out, 1, n, dim, deg, stream); },
        [&](const T* derivs, T* out, const T*, bool stream) {
            return log_sig_from_path_backprop(derivs, out, d_path.data(), 1, len, dim, deg, stream);
        });
    check(compute_branched_log_sig_length(dim, deg, true),
        [&](T* out, uint64_t n, bool stream) { return branched_log_sig_from_path(d_path.data(), out, 1, n, dim, deg, stream); },
        [&](const T* derivs, T* out, const T*, bool stream) {
            return branched_log_sig_from_path_backprop(derivs, out, d_path.data(), 1, len, dim, deg, stream);
        });
}

} // namespace

TEST(cAbiCoverageCudaTest, SigCombineFloat) { check_cuda_sig_combine<float>(); }
TEST(cAbiCoverageCudaTest, SigCombineDouble) { check_cuda_sig_combine<double>(); }
TEST(cAbiCoverageCudaTest, LogSigCombineFloat) { check_cuda_log_sig_combine<float>(); }
TEST(cAbiCoverageCudaTest, LogSigCombineDouble) { check_cuda_log_sig_combine<double>(); }
TEST(cAbiCoverageCudaTest, LogSigOpsFloat) { check_cuda_log_sig_ops<float>(); }
TEST(cAbiCoverageCudaTest, LogSigOpsDouble) { check_cuda_log_sig_ops<double>(); }
TEST(cAbiCoverageCudaTest, KernelsAndBranchedFloat) { check_cuda_kernels_and_branched<float>(); }
TEST(cAbiCoverageCudaTest, KernelsAndBranchedDouble) { check_cuda_kernels_and_branched<double>(); }
TEST(cAbiCoverageCudaTest, BranchedPolyKernelsFloat) { check_cuda_branched_poly_kernels<float>(); }
TEST(cAbiCoverageCudaTest, BranchedPolyKernelsDouble) { check_cuda_branched_poly_kernels<double>(); }

TEST(cAbiCoverageCudaTest, StreamGetSetAndNonBlockingCrossStreamReuse) {
    struct ScopedStreamCleanup {
        cudaStream_t s1 = nullptr;
        cudaStream_t s2 = nullptr;
        ~ScopedStreamCleanup() {
            cusig_set_stream(nullptr);
            if (s1) (void)cudaStreamDestroy(s1);
            if (s2) (void)cudaStreamDestroy(s2);
        }
    } cleanup;

    EXPECT_EQ(nullptr, cusig_get_stream());
    ASSERT_EQ(cudaSuccess, cudaStreamCreateWithFlags(&cleanup.s1, cudaStreamNonBlocking));
    ASSERT_EQ(cudaSuccess, cudaStreamCreateWithFlags(&cleanup.s2, cudaStreamNonBlocking));

    cusig_set_stream(cleanup.s1);
    EXPECT_EQ(static_cast<void*>(cleanup.s1), cusig_get_stream());
    cusig_set_stream(nullptr);
    EXPECT_EQ(nullptr, cusig_get_stream());

    const uint64_t batch = 4, dim = 2, len = 6, deg = 3;
    const uint64_t sl = sig_length_(dim, deg);
    const uint64_t lsl = log_sig_length_(dim, deg);
    const uint64_t bsl = compute_branched_sig_length(dim, deg, false);
    ASSERT_EQ(0, prepare_log_sig_cuda(dim, deg, 3, false));
    ASSERT_EQ(0, prepare_branched_sig_cuda(dim, deg, false, false));

    std::vector<double> p1(batch * len * dim), p2(batch * len * dim);
    for (size_t i = 0; i < p1.size(); ++i) {
        p1[i] = 0.1 * std::sin(static_cast<double>(i + 1));
        p2[i] = 0.1 * std::cos(static_cast<double>(i + 2));
    }
    std::vector<double> g1, g2;
    for (uint64_t b = 0; b < batch; ++b) {
        std::vector<double> sub1(p1.begin() + b * len * dim, p1.begin() + (b + 1) * len * dim);
        std::vector<double> sub2(p2.begin() + b * len * dim, p2.begin() + (b + 1) * len * dim);
        auto gb1 = make_gram(sub1, sub2, dim, len, len);
        auto gb2 = make_gram(sub2, sub1, dim, len, len);
        g1.insert(g1.end(), gb1.begin(), gb1.end());
        g2.insert(g2.end(), gb2.begin(), gb2.end());
    }

    DeviceBuffer<double> d_p1(p1), d_p2(p2), d_g1(g1), d_g2(g2);
    DeviceBuffer<double> d_sig1_ref(batch * sl), d_sig2_ref(batch * sl);
    DeviceBuffer<double> d_k1_ref(batch), d_k2_ref(batch);
    DeviceBuffer<double> d_bpk1_ref(batch), d_bpk2_ref(batch);
    DeviceBuffer<double> d_ls1_ref(batch * lsl), d_ls2_ref(batch * lsl);
    DeviceBuffer<double> d_bs1_ref(batch * bsl), d_bs2_ref(batch * bsl);

    // Reference on default stream
    ASSERT_EQ(0, signature_cuda_d(d_p1.data(), d_sig1_ref.data(), batch, dim, len, deg, false, false, 1., true));
    ASSERT_EQ(0, signature_cuda_d(d_p2.data(), d_sig2_ref.data(), batch, dim, len, deg, false, false, 1., true));
    ASSERT_EQ(0, sig_kernel_cuda_d(d_g1.data(), d_k1_ref.data(), batch, dim, len, len, 1, 1, false));
    ASSERT_EQ(0, sig_kernel_cuda_d(d_g2.data(), d_k2_ref.data(), batch, dim, len, len, 1, 1, false));
    ASSERT_EQ(0, branched_sig_kernel_polynomial_cuda_d(d_g1.data(), d_bpk1_ref.data(), nullptr, batch, dim, len, len, false));
    ASSERT_EQ(0, branched_sig_kernel_polynomial_cuda_d(d_g2.data(), d_bpk2_ref.data(), nullptr, batch, dim, len, len, false));
    ASSERT_EQ(0, log_sig_from_path_cuda_d(d_p1.data(), d_ls1_ref.data(), batch, len, dim, deg));
    ASSERT_EQ(0, log_sig_from_path_cuda_d(d_p2.data(), d_ls2_ref.data(), batch, len, dim, deg));
    ASSERT_EQ(0, branched_sig_cuda_d(d_p1.data(), d_bs1_ref.data(), batch, dim, len, deg, false, false, 1., false, true));
    ASSERT_EQ(0, branched_sig_cuda_d(d_p2.data(), d_bs2_ref.data(), batch, dim, len, deg, false, false, 1., false, true));
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

    // Alternate launches across two non-blocking streams without host syncs in between
    DeviceBuffer<double> d_sig1(batch * sl), d_sig2(batch * sl);
    DeviceBuffer<double> d_k1(batch), d_k2(batch);
    DeviceBuffer<double> d_bpk1(batch), d_bpk2(batch);
    DeviceBuffer<double> d_ls1(batch * lsl), d_ls2(batch * lsl);
    DeviceBuffer<double> d_bs1(batch * bsl), d_bs2(batch * bsl);

    for (int iter = 0; iter < 3; ++iter) {
        cusig_set_stream(cleanup.s1);
        ASSERT_EQ(0, signature_cuda_d(d_p1.data(), d_sig1.data(), batch, dim, len, deg, false, false, 1., true));
        ASSERT_EQ(0, sig_kernel_cuda_d(d_g1.data(), d_k1.data(), batch, dim, len, len, 1, 1, false));
        ASSERT_EQ(0, branched_sig_kernel_polynomial_cuda_d(d_g1.data(), d_bpk1.data(), nullptr, batch, dim, len, len, false));
        ASSERT_EQ(0, log_sig_from_path_cuda_d(d_p1.data(), d_ls1.data(), batch, len, dim, deg));
        ASSERT_EQ(0, branched_sig_cuda_d(d_p1.data(), d_bs1.data(), batch, dim, len, deg, false, false, 1., false, true));

        cusig_set_stream(cleanup.s2);
        ASSERT_EQ(0, signature_cuda_d(d_p2.data(), d_sig2.data(), batch, dim, len, deg, false, false, 1., true));
        ASSERT_EQ(0, sig_kernel_cuda_d(d_g2.data(), d_k2.data(), batch, dim, len, len, 1, 1, false));
        ASSERT_EQ(0, branched_sig_kernel_polynomial_cuda_d(d_g2.data(), d_bpk2.data(), nullptr, batch, dim, len, len, false));
        ASSERT_EQ(0, log_sig_from_path_cuda_d(d_p2.data(), d_ls2.data(), batch, len, dim, deg));
        ASSERT_EQ(0, branched_sig_cuda_d(d_p2.data(), d_bs2.data(), batch, dim, len, deg, false, false, 1., false, true));
    }
    cusig_set_stream(nullptr);

    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(cleanup.s1));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(cleanup.s2));

    auto sig1 = d_sig1.download(), sig1_ref = d_sig1_ref.download();
    auto sig2 = d_sig2.download(), sig2_ref = d_sig2_ref.download();
    for (size_t i = 0; i < sig1.size(); ++i) {
        EXPECT_NEAR(sig1[i], sig1_ref[i], 1e-11);
        EXPECT_NEAR(sig2[i], sig2_ref[i], 1e-11);
    }
    auto k1 = d_k1.download(), k1_ref = d_k1_ref.download();
    auto k2 = d_k2.download(), k2_ref = d_k2_ref.download();
    for (size_t i = 0; i < k1.size(); ++i) {
        EXPECT_NEAR(k1[i], k1_ref[i], 1e-11);
        EXPECT_NEAR(k2[i], k2_ref[i], 1e-11);
    }
    auto bpk1 = d_bpk1.download(), bpk1_ref = d_bpk1_ref.download();
    auto bpk2 = d_bpk2.download(), bpk2_ref = d_bpk2_ref.download();
    for (size_t i = 0; i < bpk1.size(); ++i) {
        EXPECT_NEAR(bpk1[i], bpk1_ref[i], 1e-11);
        EXPECT_NEAR(bpk2[i], bpk2_ref[i], 1e-11);
    }
    auto ls1 = d_ls1.download(), ls1_ref = d_ls1_ref.download();
    auto ls2 = d_ls2.download(), ls2_ref = d_ls2_ref.download();
    for (size_t i = 0; i < ls1.size(); ++i) {
        EXPECT_NEAR(ls1[i], ls1_ref[i], 1e-11);
        EXPECT_NEAR(ls2[i], ls2_ref[i], 1e-11);
    }
    auto bs1 = d_bs1.download(), bs1_ref = d_bs1_ref.download();
    auto bs2 = d_bs2.download(), bs2_ref = d_bs2_ref.download();
    for (size_t i = 0; i < bs1.size(); ++i) {
        EXPECT_NEAR(bs1[i], bs1_ref[i], 1e-11);
        EXPECT_NEAR(bs2[i], bs2_ref[i], 1e-11);
    }
}

TEST(cAbiCoverageCudaTest, CudaGraphCaptureAndReplay) {
    struct ScopedGraphCleanup {
        cudaStream_t warmup_stream = nullptr;
        cudaStream_t stream = nullptr;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ~ScopedGraphCleanup() {
            cusig_set_stream(nullptr);
            if (exec) (void)cudaGraphExecDestroy(exec);
            if (graph) (void)cudaGraphDestroy(graph);
            if (stream) (void)cudaStreamDestroy(stream);
            if (warmup_stream) (void)cudaStreamDestroy(warmup_stream);
        }
    } cleanup;

    ASSERT_EQ(cudaSuccess, cudaStreamCreateWithFlags(&cleanup.warmup_stream, cudaStreamNonBlocking));
    ASSERT_EQ(cudaSuccess, cudaStreamCreateWithFlags(&cleanup.stream, cudaStreamNonBlocking));

    const uint64_t batch = 2, dim = 2, len = 5, deg = 3;
    const uint64_t sl = sig_length_(dim, deg);
    std::vector<double> p_warm(batch * len * dim, 0.1), p_run(batch * len * dim);
    for (size_t i = 0; i < p_run.size(); ++i)
        p_run[i] = 0.15 * std::sin(static_cast<double>(i + 3));

    std::vector<double> g_warm, g_run;
    for (uint64_t b = 0; b < batch; ++b) {
        std::vector<double> sw(p_warm.begin() + b * len * dim, p_warm.begin() + (b + 1) * len * dim);
        std::vector<double> sr(p_run.begin() + b * len * dim, p_run.begin() + (b + 1) * len * dim);
        auto gw = make_gram(sw, sw, dim, len, len);
        auto gr = make_gram(sr, sr, dim, len, len);
        g_warm.insert(g_warm.end(), gw.begin(), gw.end());
        g_run.insert(g_run.end(), gr.begin(), gr.end());
    }

    DeviceBuffer<double> d_path(p_warm), d_gram(g_warm);
    DeviceBuffer<double> d_sig(batch * sl), d_k(batch), d_bpk(batch);
    DeviceBuffer<double> d_sig_ref(batch * sl), d_k_ref(batch), d_bpk_ref(batch);

    // Warmup on a separate non-blocking stream to also exercise cross-stream fence during capture
    cusig_set_stream(cleanup.warmup_stream);
    ASSERT_EQ(0, signature_cuda_d(d_path.data(), d_sig.data(), batch, dim, len, deg, false, false, 1., true));
    ASSERT_EQ(0, sig_kernel_cuda_d(d_gram.data(), d_k.data(), batch, dim, len, len, 0, 0, false));
    ASSERT_EQ(0, branched_sig_kernel_polynomial_cuda_d(d_gram.data(), d_bpk.data(), nullptr, batch, dim, len, len, false));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(cleanup.warmup_stream));

    // Capture graph on a different non-blocking stream
    cusig_set_stream(cleanup.stream);
    ASSERT_EQ(cudaSuccess, cudaStreamBeginCapture(cleanup.stream, cudaStreamCaptureModeGlobal));
    ASSERT_EQ(0, signature_cuda_d(d_path.data(), d_sig.data(), batch, dim, len, deg, false, false, 1., true));
    ASSERT_EQ(0, sig_kernel_cuda_d(d_gram.data(), d_k.data(), batch, dim, len, len, 0, 0, false));
    ASSERT_EQ(0, branched_sig_kernel_polynomial_cuda_d(d_gram.data(), d_bpk.data(), nullptr, batch, dim, len, len, false));
    ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(cleanup.stream, &cleanup.graph));
    cusig_set_stream(nullptr);

    ASSERT_EQ(cudaSuccess, cudaGraphInstantiateWithFlags(&cleanup.exec, cleanup.graph, 0));

    // Upload new inputs, replay graph, and compare against eager execution
    ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(d_path.data(), p_run.data(), p_run.size() * sizeof(double), cudaMemcpyHostToDevice, cleanup.stream));
    ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(d_gram.data(), g_run.data(), g_run.size() * sizeof(double), cudaMemcpyHostToDevice, cleanup.stream));
    ASSERT_EQ(cudaSuccess, cudaGraphLaunch(cleanup.exec, cleanup.stream));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(cleanup.stream));

    ASSERT_EQ(0, signature_cuda_d(d_path.data(), d_sig_ref.data(), batch, dim, len, deg, false, false, 1., true));
    ASSERT_EQ(0, sig_kernel_cuda_d(d_gram.data(), d_k_ref.data(), batch, dim, len, len, 0, 0, false));
    ASSERT_EQ(0, branched_sig_kernel_polynomial_cuda_d(d_gram.data(), d_bpk_ref.data(), nullptr, batch, dim, len, len, false));
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

    auto sig_g = d_sig.download(), sig_r = d_sig_ref.download();
    for (size_t i = 0; i < sig_g.size(); ++i)
        EXPECT_NEAR(sig_g[i], sig_r[i], 1e-11);
    auto k_g = d_k.download(), k_r = d_k_ref.download();
    for (size_t i = 0; i < k_g.size(); ++i)
        EXPECT_NEAR(k_g[i], k_r[i], 1e-11);
    auto bpk_g = d_bpk.download(), bpk_r = d_bpk_ref.download();
    for (size_t i = 0; i < bpk_g.size(); ++i)
        EXPECT_NEAR(bpk_g[i], bpk_r[i], 1e-11);
}

TEST(cAbiCoverageCudaTest, StreamFloat) { check_cuda_stream<float>(); }
TEST(cAbiCoverageCudaTest, StreamDouble) { check_cuda_stream<double>(); }
