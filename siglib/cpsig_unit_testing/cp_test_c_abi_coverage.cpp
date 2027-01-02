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

#include "cp_test_helpers.h"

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

enum class Basis { Words, Trees, Forests };

// Expanded signatures, or method-3 logarithms when `log` is set.
template<typename T>
std::vector<T> path_features(const T* path, uint64_t length, uint64_t dim, uint64_t deg, Basis basis, bool log) {
    const bool planar = basis == Basis::Forests;
    std::vector<T> out(basis == Basis::Words
        ? (log ? log_sig_length(dim, deg) : sig_length(dim, deg))
        : (log ? branched_log_sig_length(dim, deg, planar) : branched_sig_length(dim, deg, planar)));
    int err;
    if constexpr (std::is_same_v<T, float>) {
        if (basis == Basis::Words)
            err = log ? log_sig_from_path_f(path, out.data(), 1, length, dim, deg)
                : signature_f(path, out.data(), 1, dim, length, deg);
        else
            err = log ? branched_log_sig_from_path_f(path, out.data(), 1, length, dim, deg)
                : branched_sig_f(path, out.data(), 1, dim, length, deg, 1, false, false, 1.f, planar);
    } else {
        if (basis == Basis::Words)
            err = log ? log_sig_from_path_d(path, out.data(), 1, length, dim, deg)
                : signature_d(path, out.data(), 1, dim, length, deg);
        else
            err = log ? branched_log_sig_from_path_d(path, out.data(), 1, length, dim, deg)
                : branched_sig_d(path, out.data(), 1, dim, length, deg, 1, false, false, 1., planar);
    }
    EXPECT_EQ(0, err);
    return out;
}

template<typename T>
int call_combine(const T* left, const T* right, T* out, uint64_t dim, uint64_t deg, Basis basis, bool log) {
    if constexpr (std::is_same_v<T, float>) {
        if (basis == Basis::Words)
            return log ? log_sig_combine_f(left, right, out, 1, dim, deg) : sig_combine_f(left, right, out, 1, dim, deg);
        return log ? branched_log_sig_combine_f(left, right, out, 1, dim, deg)
            : branched_sig_combine_f(left, right, out, 1, dim, deg, 1, basis == Basis::Forests);
    } else {
        if (basis == Basis::Words)
            return log ? log_sig_combine_d(left, right, out, 1, dim, deg) : sig_combine_d(left, right, out, 1, dim, deg);
        return log ? branched_log_sig_combine_d(left, right, out, 1, dim, deg)
            : branched_sig_combine_d(left, right, out, 1, dim, deg, 1, basis == Basis::Forests);
    }
}

template<typename T>
int call_combine_backprop(const T* derivs, T* d_left, T* d_right, const T* left, const T* right, uint64_t dim, uint64_t deg, Basis basis, bool log) {
    if constexpr (std::is_same_v<T, float>) {
        if (basis == Basis::Words)
            return log ? log_sig_combine_backprop_f(derivs, d_left, d_right, left, right, 1, dim, deg)
                : sig_combine_backprop_f(derivs, d_left, d_right, left, right, 1, dim, deg);
        return log ? branched_log_sig_combine_backprop_f(derivs, d_left, d_right, left, right, 1, dim, deg)
            : branched_sig_combine_backprop_f(left, right, derivs, d_left, d_right, 1, dim, deg, 1, basis == Basis::Forests);
    } else {
        if (basis == Basis::Words)
            return log ? log_sig_combine_backprop_d(derivs, d_left, d_right, left, right, 1, dim, deg)
                : sig_combine_backprop_d(derivs, d_left, d_right, left, right, 1, dim, deg);
        return log ? branched_log_sig_combine_backprop_d(derivs, d_left, d_right, left, right, 1, dim, deg)
            : branched_sig_combine_backprop_d(left, right, derivs, d_left, d_right, 1, dim, deg, 1, basis == Basis::Forests);
    }
}

template<typename T>
std::vector<T> combine(const std::vector<T>& left, const std::vector<T>& right, uint64_t dim, uint64_t deg, Basis basis, bool log) {
    std::vector<T> out(left.size());
    EXPECT_EQ(0, call_combine(left.data(), right.data(), out.data(), dim, deg, basis, log));
    return out;
}

// Splitting a path at any interior point, so that either factor can be a single segment.
template<typename T>
void check_combine(Basis basis, bool log) {
    const uint64_t dim = 2, length = 5;
    const double tol = std::is_same_v<T, float> ? 1e-5 : 1e-13;
    const double fd_tol = std::is_same_v<T, float> ? 1e-4 : 1e-8;
    const bool planar = basis == Basis::Forests;
    const std::vector<T> path = { T(0), T(0), T(0.2), T(-0.15), T(0.35), T(0.25), T(0.25), T(0.55), T(0.6), T(0.3) };
    for (uint64_t deg = 1; deg <= 4; ++deg) {
        if (basis == Basis::Words)
            ASSERT_EQ(0, prepare_log_sig(dim, deg, 3, false));
        else
            ASSERT_EQ(0, prepare_branched_log_sig(dim, deg, planar ? 3 : 0, planar, false));
        const auto whole = path_features(path.data(), length, dim, deg, basis, log);
        for (uint64_t split = 1; split + 1 < length; ++split) {
            SCOPED_TRACE(::testing::Message() << "degree " << deg << " split " << split);
            const auto left = path_features(path.data(), split + 1, dim, deg, basis, log);
            const auto right = path_features(path.data() + split * dim, length - split, dim, deg, basis, log);
            const auto out = combine(left, right, dim, deg, basis, log);
            for (uint64_t i = 0; i < whole.size(); ++i)
                EXPECT_NEAR(out[i], whole[i], tol);

            std::vector<T> derivs(whole.size()), d_left(whole.size()), d_right(whole.size());
            for (uint64_t i = 0; i < derivs.size(); ++i) derivs[i] = static_cast<T>(std::sin(0.7 * (i + 1)));
            ASSERT_EQ(0, call_combine_backprop(derivs.data(), d_left.data(), d_right.data(), left.data(), right.data(), dim, deg, basis, log));
            // The leading scalar of a signature is a constant.
            const double eps = 1e-5;
            for (uint64_t side = 0; side < 2; ++side)
                for (uint64_t k = log ? 0 : 1; k < whole.size(); ++k) {
                    std::vector<double> l(left.begin(), left.end()), r(right.begin(), right.end());
                    double& x = side ? r[k] : l[k];
                    x += eps;
                    const auto plus = combine(l, r, dim, deg, basis, log);
                    x -= 2. * eps;
                    const auto minus = combine(l, r, dim, deg, basis, log);
                    double fd = 0.;
                    for (uint64_t i = 0; i < plus.size(); ++i) fd += derivs[i] * (plus[i] - minus[i]) / (2. * eps);
                    EXPECT_NEAR(side ? d_right[k] : d_left[k], fd, fd_tol);
                }
        }
    }
}

template<typename T>
void check_combine_all() {
    for (Basis basis : { Basis::Words, Basis::Trees, Basis::Forests }) {
        SCOPED_TRACE(::testing::Message() << "basis " << static_cast<int>(basis));
        check_combine<T>(basis, false);
        if (basis != Basis::Trees) check_combine<T>(basis, true);
    }
}

template<typename T>
void check_logsig_to_sig() {
    const uint64_t dim = 2, deg = 3;
    ASSERT_EQ(0, prepare_log_sig(dim, deg, 2, false));
    ASSERT_EQ(0, prepare_log_sig(dim, deg, 3, false));
    const uint64_t lsl = log_sig_length(dim, deg);
    const uint64_t sl = sig_length(dim, deg);
    const double tol = std::is_same_v<T, float> ? 1e-3 : 1e-10;

    std::vector<T> path1 = { T(0), T(0), T(0.2), T(-0.15), T(0.35), T(0.25) };

    std::vector<T> ls1(lsl), sig_exp(sl), sig_ref(sl);
    if constexpr (std::is_same_v<T, float>) {
        ASSERT_EQ(0, log_sig_from_path_f(path1.data(), ls1.data(), 1, 3, dim, deg, 1));
        ASSERT_EQ(0, logsig_to_sig_f(ls1.data(), sig_exp.data(), 1, dim, deg, false, false, 2, true, 1));
        ASSERT_EQ(0, signature_f(path1.data(), sig_ref.data(), 1, dim, 3, deg, false, false, 1.f, true, 1));
    } else {
        ASSERT_EQ(0, log_sig_from_path_d(path1.data(), ls1.data(), 1, 3, dim, deg, 1));
        ASSERT_EQ(0, logsig_to_sig_d(ls1.data(), sig_exp.data(), 1, dim, deg, false, false, 2, true, 1));
        ASSERT_EQ(0, signature_d(path1.data(), sig_ref.data(), 1, dim, 3, deg, false, false, 1., true, 1));
    }
    for (uint64_t i = 0; i < sl; ++i)
        EXPECT_NEAR(static_cast<double>(sig_exp[i]), static_cast<double>(sig_ref[i]), tol);

    std::vector<T> d_ls(lsl);
    std::vector<T> d_sig(sl), d_ls_exp(lsl);
    for (uint64_t i = 0; i < lsl; ++i) d_ls[i] = static_cast<T>(0.15 * (i + 1));
    for (uint64_t i = 0; i < sl; ++i) d_sig[i] = static_cast<T>(0.1 * (i + 1));

    if constexpr (std::is_same_v<T, float>) {
        ASSERT_EQ(0, logsig_to_sig_backprop_f(ls1.data(), d_ls_exp.data(), d_sig.data(), 1, dim, deg, false, false, 2, true, 1));
        std::vector<T> d_path(path1.size()), d_sig_out(sl);
        ASSERT_EQ(0, log_sig_from_path_backprop_f(d_ls.data(), d_path.data(), path1.data(), 1, 3, dim, deg, 1));
        ASSERT_EQ(0, sig_to_log_sig_backprop_f(sig_ref.data(), d_sig_out.data(), d_ls.data(), 1, dim, deg, false, false, 2, true, 1));
        for (T v : d_ls_exp) EXPECT_TRUE(std::isfinite(v));
    } else {
        ASSERT_EQ(0, logsig_to_sig_backprop_d(ls1.data(), d_ls_exp.data(), d_sig.data(), 1, dim, deg, false, false, 2, true, 1));
        const double eps = 1e-6;
        for (uint64_t k = 0; k < lsl; ++k) {
            std::vector<double> lp = ls1, lm = ls1, op(sl), om(sl);
            lp[k] += eps; lm[k] -= eps;
            ASSERT_EQ(0, logsig_to_sig_d(lp.data(), op.data(), 1, dim, deg, false, false, 2, true, 1));
            ASSERT_EQ(0, logsig_to_sig_d(lm.data(), om.data(), 1, dim, deg, false, false, 2, true, 1));
            double fd = 0.;
            for (uint64_t i = 0; i < sl; ++i) fd += d_sig[i] * (op[i] - om[i]) / (2. * eps);
            EXPECT_NEAR(d_ls_exp[k], fd, 1e-6);
        }
    }
}

template<typename T>
void check_kernels_and_branched() {
    const uint64_t dim = 2, len1 = 4, len2 = 3;
    std::vector<T> p1 = { T(0), T(0), T(0.15), T(-0.1), T(0.25), T(0.12), T(0.1), T(0.22) };
    std::vector<T> p2 = { T(0), T(0), T(-0.1), T(0.18), T(0.2), T(0.05) };
    std::vector<T> g = make_gram(p1, p2, dim, len1, len2);
    const uint64_t g_len = (len1 - 1) * (len2 - 1);
    const double tol = std::is_same_v<T, float> ? 1e-4 : 1e-10;

    // sig_kernel_paths vs sig_kernel + backprop
    T kp_val = T(0), k_val = T(0);
    std::vector<T> g1(p1.size()), g2(p2.size()), g_grad(g_len);
    std::vector<T> one = { T(1) };
    if constexpr (std::is_same_v<T, float>) {
        ASSERT_EQ(0, sig_kernel_f(g.data(), &k_val, 1, dim, len1, len2, 0, 0, false, 1));
        ASSERT_EQ(0, sig_kernel_paths_f(p1.data(), p2.data(), &kp_val, 1, 1, false, false, dim, len1, len2, 0, 0, 0, 1.f, 1));
        std::vector<float> kgrid(len1 * len2);
        ASSERT_EQ(0, sig_kernel_f(g.data(), kgrid.data(), 1, dim, len1, len2, 0, 0, true, 1));
        ASSERT_EQ(0, sig_kernel_backprop_f(g.data(), g_grad.data(), one.data(), kgrid.data(), 1, dim, len1, len2, 0, 0, false, 1));
        ASSERT_EQ(0, sig_kernel_paths_backprop_f(p1.data(), p2.data(), one.data(), g1.data(), g2.data(), 1, 1, false, false, dim, len1, len2, 0, 0, 0, 1.f, 1));
        // sig_kernel_poly_backprop_f
        float pval = 0.f;
        std::vector<float> pgrad(g_len);
        ASSERT_EQ(0, sig_kernel_poly_f(g.data(), &pval, nullptr, 1, dim, len1, len2, 4, false, 1));
        ASSERT_EQ(0, sig_kernel_poly_backprop_f(g.data(), pgrad.data(), one.data(), nullptr, 1, dim, len1, len2, 4, false, 1));
        EXPECT_TRUE(std::isfinite(pval));
        for (float v : pgrad) EXPECT_TRUE(std::isfinite(v));
    } else {
        ASSERT_EQ(0, sig_kernel_d(g.data(), &k_val, 1, dim, len1, len2, 0, 0, false, 1));
        ASSERT_EQ(0, sig_kernel_paths_d(p1.data(), p2.data(), &kp_val, 1, 1, false, false, dim, len1, len2, 0, 0, 0, 1., 1));
        ASSERT_EQ(0, sig_kernel_paths_backprop_d(p1.data(), p2.data(), one.data(), g1.data(), g2.data(), 1, 1, false, false, dim, len1, len2, 0, 0, 0, 1., 1));
        const double eps = 1e-6;
        for (uint64_t idx = 0; idx < p1.size(); ++idx) {
            std::vector<double> pp = p1, pm = p1;
            pp[idx] += eps; pm[idx] -= eps;
            double vp = 0., vm = 0.;
            ASSERT_EQ(0, sig_kernel_paths_d(pp.data(), p2.data(), &vp, 1, 1, false, false, dim, len1, len2, 0, 0, 0, 1., 1));
            ASSERT_EQ(0, sig_kernel_paths_d(pm.data(), p2.data(), &vm, 1, 1, false, false, dim, len1, len2, 0, 0, 0, 1., 1));
            EXPECT_NEAR(g1[idx], (vp - vm) / (2. * eps), 1e-6);
        }
    }
    EXPECT_NEAR(static_cast<double>(k_val), static_cast<double>(kp_val), tol);

    // branched_sig_kernel (forward + backprop)
    const uint64_t depth = 2;
    T bk_fd = T(0);
    std::vector<T> bk_grad_fd(g_len);
    if constexpr (std::is_same_v<T, float>) {
        ASSERT_EQ(0, branched_sig_kernel_f(g.data(), &bk_fd, 1, dim, len1, len2, depth, 0, 0, false, 1));
        ASSERT_EQ(0, branched_sig_kernel_backprop_f(g.data(), bk_grad_fd.data(), one.data(), nullptr, 1, dim, len1, len2, depth, 0, 0, false, 1));
    } else {
        ASSERT_EQ(0, branched_sig_kernel_d(g.data(), &bk_fd, 1, dim, len1, len2, depth, 0, 0, false, 1));
        ASSERT_EQ(0, branched_sig_kernel_backprop_d(g.data(), bk_grad_fd.data(), one.data(), nullptr, 1, dim, len1, len2, depth, 0, 0, false, 1));
        const double eps = 1e-6;
        for (uint64_t idx = 0; idx < g_len; ++idx) {
            std::vector<double> gp = g, gm = g;
            gp[idx] += eps; gm[idx] -= eps;
            double vp = 0., vm = 0.;
            ASSERT_EQ(0, branched_sig_kernel_d(gp.data(), &vp, 1, dim, len1, len2, depth, 0, 0, false, 1));
            ASSERT_EQ(0, branched_sig_kernel_d(gm.data(), &vm, 1, dim, len1, len2, depth, 0, 0, false, 1));
            EXPECT_NEAR(bk_grad_fd[idx], (vp - vm) / (2. * eps), 1e-6);
        }
    }
    EXPECT_TRUE(std::isfinite(bk_fd) && bk_fd > T(0));

    // branched_sig_to_log_sig_backprop
    const uint64_t max_nodes = 2;
    ASSERT_EQ(0, prepare_branched_sig(dim, max_nodes, true, false));
    ASSERT_EQ(0, prepare_branched_log_sig(dim, max_nodes, 3, true, false));
    ASSERT_EQ(0, prepare_branched_log_sig(dim, max_nodes, 0, true, false));
    const uint64_t bls_len = branched_log_sig_length(dim, max_nodes, true);
    const uint64_t bs_len = branched_sig_length(dim, max_nodes, true);
    std::vector<T> d_bls(bls_len, T(1));
    std::vector<T> bsig(bs_len), bsig_ls(bs_len), d_bsig_out(bs_len);
    std::vector<T> d_bsig_ls(bs_len, T(0.5));
    if constexpr (std::is_same_v<T, float>) {
        std::vector<float> d_path(p1.size());
        ASSERT_EQ(0, branched_log_sig_from_path_backprop_f(d_bls.data(), d_path.data(), p1.data(), 1, len1, dim, max_nodes, 1));
        ASSERT_EQ(0, branched_sig_f(p1.data(), bsig.data(), 1, dim, len1, max_nodes, 1, false, false, 1.f, true, true));
        ASSERT_EQ(0, branched_sig_to_log_sig_f(bsig.data(), bsig_ls.data(), 1, dim, max_nodes, 0, 1, true, true));
        ASSERT_EQ(0, branched_sig_to_log_sig_backprop_f(bsig.data(), d_bsig_ls.data(), d_bsig_out.data(), 1, dim, max_nodes, 0, 1, true, true));
        std::vector<float> d_p_bsig(p1.size());
        ASSERT_EQ(0, branched_sig_backprop_f(p1.data(), d_p_bsig.data(), d_bsig_ls.data(), bsig.data(), 1, dim, len1, max_nodes, 1, false, false, 1.f, true, true));
        // Also cover sig_backprop_f and transform_path_backprop_f
        const uint64_t sl = sig_length(dim, 2);
        std::vector<float> s_f(sl), ds_f(sl, 1.f), dp_f(p1.size());
        ASSERT_EQ(0, signature_f(p1.data(), s_f.data(), 1, dim, len1, 2, false, false, 1.f, true, 1));
        ASSERT_EQ(0, sig_backprop_f(p1.data(), dp_f.data(), ds_f.data(), s_f.data(), 1, dim, len1, 2, false, false, 1.f, true, 1));
        std::vector<float> ta_deriv(len1 * (dim + 1), 1.f), ta_out(p1.size());
        ASSERT_EQ(0, transform_path_backprop_f(ta_deriv.data(), ta_out.data(), 1, dim, len1, true, false, 1.f, 1));
        // branched_sig_coef_f & backprop_f (single leaf tree [0])
        std::vector<uint64_t> tree_data = { 1, 1, 0, 0 }; // 1 forest, 1 tree (root label 0, 0 children)
        ASSERT_EQ(0, prepare_branched_sig_coef(tree_data.data(), tree_data.size(), dim, dim, 1, false, false));
        std::vector<float> coefs(1), c_derivs = { 1.f }, c_grad(p1.size());
        ASSERT_EQ(0, branched_sig_coef_f(p1.data(), coefs.data(), tree_data.data(), tree_data.size(), 1, dim, len1, 1, 1, false, false, 1.f, false));
        ASSERT_EQ(0, branched_sig_coef_backprop_f(p1.data(), c_grad.data(), coefs.data(), c_derivs.data(), tree_data.data(), tree_data.size(), 1, dim, len1, 1, 1, false, false, 1.f, false));
        EXPECT_NEAR(coefs[0], p1[(len1 - 1) * dim] - p1[0], 1e-5f);
    } else {
        ASSERT_EQ(0, branched_sig_d(p1.data(), bsig.data(), 1, dim, len1, max_nodes, 1, false, false, 1., true, true));
        ASSERT_EQ(0, branched_sig_to_log_sig_d(bsig.data(), bsig_ls.data(), 1, dim, max_nodes, 0, 1, true, true));
        ASSERT_EQ(0, branched_sig_to_log_sig_backprop_d(bsig.data(), d_bsig_ls.data(), d_bsig_out.data(), 1, dim, max_nodes, 0, 1, true, true));
        const double eps = 1e-6;
        for (uint64_t k = 1; k < bs_len; ++k) {
            std::vector<double> bp = bsig, bm = bsig, op(bs_len), om(bs_len);
            bp[k] += eps; bm[k] -= eps;
            ASSERT_EQ(0, branched_sig_to_log_sig_d(bp.data(), op.data(), 1, dim, max_nodes, 0, 1, true, true));
            ASSERT_EQ(0, branched_sig_to_log_sig_d(bm.data(), om.data(), 1, dim, max_nodes, 0, 1, true, true));
            double fd = 0.;
            for (uint64_t i = 0; i < bs_len; ++i) fd += d_bsig_ls[i] * (op[i] - om[i]) / (2. * eps);
            EXPECT_NEAR(d_bsig_out[k], fd, 1e-6);
        }
    }
}

// Single-pair calls of the infinite-depth kernel functions in dimension 2. Corrected paths have levels 1 and 2.
template<typename T>
struct BranchedPoly {
    using Vec = std::vector<T>;

    static Vec scale(const Vec& gram, uint64_t segments) {
        Vec fit(2);
        if constexpr (std::is_same_v<T, float>) EXPECT_EQ(0, branched_sig_kernel_polynomial_scale_f(gram.data(), fit.data(), 1, segments));
        else EXPECT_EQ(0, branched_sig_kernel_polynomial_scale_d(gram.data(), fit.data(), 1, segments));
        return fit;
    }

    static Vec kernel(const Vec& gram, uint64_t len1, uint64_t len2, bool grid) {
        Vec out(grid ? len1 * len2 : 1);
        if constexpr (std::is_same_v<T, float>) EXPECT_EQ(0, branched_sig_kernel_polynomial_f(gram.data(), out.data(), nullptr, 1, 2, len1, len2, grid));
        else EXPECT_EQ(0, branched_sig_kernel_polynomial_d(gram.data(), out.data(), nullptr, 1, 2, len1, len2, grid));
        return out;
    }

    static Vec kernel_grad(const Vec& gram, uint64_t len1, uint64_t len2) {
        const Vec one = { T(1) };
        Vec grad(gram.size());
        if constexpr (std::is_same_v<T, float>) EXPECT_EQ(0, branched_sig_kernel_polynomial_backprop_f(gram.data(), grad.data(), one.data(), nullptr, 1, 2, len1, len2, false));
        else EXPECT_EQ(0, branched_sig_kernel_polynomial_backprop_d(gram.data(), grad.data(), one.data(), nullptr, 1, 2, len1, len2, false));
        return grad;
    }

    static Vec paths(const Vec& x, const Vec& y, T gain) {
        const Vec gains = { gain };
        Vec out(1);
        if constexpr (std::is_same_v<T, float>) EXPECT_EQ(0, branched_sig_kernel_polynomial_paths_f(x.data(), y.data(), out.data(), nullptr, 1, 2, x.size() / 2, y.size() / 2, false, 0, T(1), gains.data()));
        else EXPECT_EQ(0, branched_sig_kernel_polynomial_paths_d(x.data(), y.data(), out.data(), nullptr, 1, 2, x.size() / 2, y.size() / 2, false, 0, T(1), gains.data()));
        return out;
    }

    static std::vector<Vec> paths_grad(const Vec& x, const Vec& y, T gain) {
        const Vec gains = { gain };
        const Vec one = { T(1) };
        Vec dx(x.size()), dy(y.size()), pull(1);
        if constexpr (std::is_same_v<T, float>) EXPECT_EQ(0, branched_sig_kernel_polynomial_paths_backprop_f(x.data(), y.data(), one.data(), nullptr, dx.data(), dy.data(), 1, 2, x.size() / 2, y.size() / 2, false, 0, T(1), gains.data(), pull.data()));
        else EXPECT_EQ(0, branched_sig_kernel_polynomial_paths_backprop_d(x.data(), y.data(), one.data(), nullptr, dx.data(), dy.data(), 1, 2, x.size() / 2, y.size() / 2, false, 0, T(1), gains.data(), pull.data()));
        return { dx, dy, pull };
    }

    static Vec corrected_scale(const Vec& gen, uint64_t order) {
        Vec fit(2);
        if constexpr (std::is_same_v<T, float>) EXPECT_EQ(0, branched_sig_kernel_polynomial_corrected_scale_f(gen.data(), fit.data(), 1, gen.size() / 6, 2, 2, order));
        else EXPECT_EQ(0, branched_sig_kernel_polynomial_corrected_scale_d(gen.data(), fit.data(), 1, gen.size() / 6, 2, 2, order));
        return fit;
    }

    static Vec corrected(const Vec& gen1, const Vec& gen2, uint64_t order) {
        Vec out(1);
        if constexpr (std::is_same_v<T, float>) EXPECT_EQ(0, branched_sig_kernel_polynomial_corrected_f(gen1.data(), gen2.data(), out.data(), 1, 2, 2, gen1.size() / 6, gen2.size() / 6, order, false));
        else EXPECT_EQ(0, branched_sig_kernel_polynomial_corrected_d(gen1.data(), gen2.data(), out.data(), 1, 2, 2, gen1.size() / 6, gen2.size() / 6, order, false));
        return out;
    }

    static std::vector<Vec> corrected_grad(const Vec& gen1, const Vec& gen2, uint64_t order) {
        const Vec one = { T(1) };
        Vec grad1(gen1.size() / 3), grad2(gen2.size() / 3), pull1(1), pull2(1);
        if constexpr (std::is_same_v<T, float>) EXPECT_EQ(0, branched_sig_kernel_polynomial_corrected_backprop_f(gen1.data(), gen2.data(), one.data(), grad1.data(), grad2.data(), pull1.data(), pull2.data(), 1, 2, 2, gen1.size() / 6, gen2.size() / 6, order, false));
        else EXPECT_EQ(0, branched_sig_kernel_polynomial_corrected_backprop_d(gen1.data(), gen2.data(), one.data(), grad1.data(), grad2.data(), pull1.data(), pull2.data(), 1, 2, 2, gen1.size() / 6, gen2.size() / 6, order, false));
        return { grad1, grad2, pull1, pull2 };
    }
};

template<typename T>
void check_branched_poly_kernels() {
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
    for (T& v : self) v *= a * a;
    const auto grid = K::kernel(self, len1, len1, true);
    T largest = T(0);
    for (uint64_t i = 0; i < len1; ++i) largest = std::max(largest, grid[i * (len1 + 1)]);
    EXPECT_NEAR(largest, 4. - 3. * a * a, tol);
    EXPECT_NEAR(grid[static_cast<uint64_t>(fit[1]) * (len1 + 1)], largest, tol);

    // The solvers for increments, paths and corrected paths agree where they overlap.
    const T gain = T(0.3);
    auto gram = make_gram(p1, p2, dim, len1, len2);
    for (T& v : gram) v *= gain;
    const T value = K::kernel(gram, len1, len2, false)[0];
    EXPECT_NEAR(K::paths(p1, p2, gain)[0], value, tol);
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
    const auto path_grads = K::paths_grad(p1, p2, gain);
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
        check([&](const auto& x) { return K::paths(x, p2, gain); }, p1, path_grads[0], dim);
        check([&](const auto& y) { return K::paths(p1, y, gain); }, p2, path_grads[1], dim);
        check([&](const auto& g) { return K::corrected(g, gen2, order); }, gen1, corrected_grads[0], 6);
        check([&](const auto& g) { return K::corrected(gen1, g, order); }, gen2, corrected_grads[1], 6);

        // Derivatives with respect to the logarithms of the scales.
        const double up = std::exp(eps), down = std::exp(-eps);
        EXPECT_NEAR(path_grads[2][0], (K::paths(p1, p2, gain * up)[0] - K::paths(p1, p2, gain * down)[0]) / (2. * eps), 1e-6);
        EXPECT_NEAR(corrected_grads[2][0], (K::corrected(generators(p1, 0.5 * up, -0.2), gen2, order)[0]
            - K::corrected(generators(p1, 0.5 * down, -0.2), gen2, order)[0]) / (2. * eps), 1e-6);
        EXPECT_NEAR(corrected_grads[3][0], (K::corrected(gen1, generators(p2, 0.6 * up, -0.3), order)[0]
            - K::corrected(gen1, generators(p2, 0.6 * down, -0.3), order)[0]) / (2. * eps), 1e-6);
    }
}

// Every row must match the call on that prefix, and derivatives of the last row only must give the
// gradient of the plain call.
template<typename T>
void check_stream() {
    const uint64_t dim = 2, deg = 3, len = 4, steps = len - 1;
    const double tol = std::is_same_v<T, float> ? 1e-5 : 1e-12;
    std::vector<T> path = { T(0), T(0), T(0.2), T(-0.1), T(0.4), T(0.3), T(0.1), T(0.5) };
    std::vector<T> correction = { T(0.1), T(-0.2), T(0.05), T(0.3) };
    ASSERT_EQ(0, prepare_log_sig(dim, deg, 3, false));
    ASSERT_EQ(0, prepare_branched_sig(dim, deg, false, false));
    ASSERT_EQ(0, prepare_branched_sig(dim, deg, true, false));
    ASSERT_EQ(0, prepare_branched_log_sig(dim, deg, 3, true, false));
    const auto signature = [] { if constexpr (std::is_same_v<T, float>) return &::signature_f; else return &::signature_d; }();
    const auto sig_backprop = [] { if constexpr (std::is_same_v<T, float>) return &::sig_backprop_f; else return &::sig_backprop_d; }();
    const auto branched_sig = [] { if constexpr (std::is_same_v<T, float>) return &::branched_sig_f; else return &::branched_sig_d; }();
    const auto branched_sig_backprop = [] { if constexpr (std::is_same_v<T, float>) return &::branched_sig_backprop_f; else return &::branched_sig_backprop_d; }();
    const auto log_sig_from_path = [] { if constexpr (std::is_same_v<T, float>) return &::log_sig_from_path_f; else return &::log_sig_from_path_d; }();
    const auto log_sig_from_path_backprop = [] { if constexpr (std::is_same_v<T, float>) return &::log_sig_from_path_backprop_f; else return &::log_sig_from_path_backprop_d; }();
    const auto branched_log_sig_from_path = [] { if constexpr (std::is_same_v<T, float>) return &::branched_log_sig_from_path_f; else return &::branched_log_sig_from_path_d; }();
    const auto branched_log_sig_from_path_backprop = [] { if constexpr (std::is_same_v<T, float>) return &::branched_log_sig_from_path_backprop_f; else return &::branched_log_sig_from_path_backprop_d; }();

    const auto check = [&](uint64_t width, const auto& forward, const auto& backward) {
        std::vector<T> last(width, T(0)), derivs(steps * width, T(0));
        for (uint64_t i = 1; i < width; ++i) last[i] = derivs[(steps - 1) * width + i] = T(0.1) * static_cast<T>(i);
        std::vector<T> rows(steps * width), row(width), grad(path.size()), expected(path.size());
        ASSERT_EQ(0, forward(rows.data(), len, true));
        ASSERT_EQ(0, backward(derivs.data(), grad.data(), rows.data(), true));
        for (uint64_t t = 0; t < steps; ++t) {
            ASSERT_EQ(0, forward(row.data(), t + 2, false));
            for (uint64_t i = 0; i < width; ++i) EXPECT_NEAR(rows[t * width + i], row[i], tol);
        }
        ASSERT_EQ(0, backward(last.data(), expected.data(), row.data(), false));
        for (uint64_t i = 0; i < path.size(); ++i) EXPECT_NEAR(grad[i], expected[i], tol);
    };

    for (const uint64_t correction_len : { uint64_t(0), dim * dim }) {
        const T* const c = correction_len ? correction.data() : nullptr;
        check(sig_length(dim, deg),
            [&](T* out, uint64_t n, bool stream) {
                return signature(path.data(), out, 1, dim, n, deg, false, false, T(1), true, 1, c, correction_len, 0, 0, 2, 0, stream);
            },
            [&](const T* derivs, T* out, const T* sig, bool stream) {
                return sig_backprop(path.data(), out, derivs, sig, 1, dim, len, deg, false, false, T(1), true, 1, c, correction_len, 0, 0, 2, 0, stream);
            });
        for (const bool planar : { false, true })
            check(branched_sig_length(dim, deg, planar),
                [&](T* out, uint64_t n, bool stream) {
                    return branched_sig(path.data(), out, 1, dim, n, deg, 1, false, false, T(1), planar, true, c, correction_len, 0, 0, stream);
                },
                [&](const T* derivs, T* out, const T* sig, bool stream) {
                    return branched_sig_backprop(path.data(), out, derivs, sig, 1, dim, len, deg, 1, false, false, T(1), planar, true, c, correction_len, 0, 0, stream);
                });
    }
    check(log_sig_length(dim, deg),
        [&](T* out, uint64_t n, bool stream) { return log_sig_from_path(path.data(), out, 1, n, dim, deg, 1, stream); },
        [&](const T* derivs, T* out, const T*, bool stream) {
            return log_sig_from_path_backprop(derivs, out, path.data(), 1, len, dim, deg, 1, stream);
        });
    check(branched_log_sig_length(dim, deg, true),
        [&](T* out, uint64_t n, bool stream) { return branched_log_sig_from_path(path.data(), out, 1, n, dim, deg, 1, stream); },
        [&](const T* derivs, T* out, const T*, bool stream) {
            return branched_log_sig_from_path_backprop(derivs, out, path.data(), 1, len, dim, deg, 1, stream);
        });
}

} // namespace

TEST(cAbiCoverageCpuTest, CombineFloat) { check_combine_all<float>(); }
TEST(cAbiCoverageCpuTest, CombineDouble) { check_combine_all<double>(); }
TEST(cAbiCoverageCpuTest, LogSigToSigFloat) { check_logsig_to_sig<float>(); }
TEST(cAbiCoverageCpuTest, LogSigToSigDouble) { check_logsig_to_sig<double>(); }
TEST(cAbiCoverageCpuTest, KernelsAndBranchedFloat) { check_kernels_and_branched<float>(); }
TEST(cAbiCoverageCpuTest, KernelsAndBranchedDouble) { check_kernels_and_branched<double>(); }
TEST(cAbiCoverageCpuTest, BranchedPolyKernelsFloat) { check_branched_poly_kernels<float>(); }
TEST(cAbiCoverageCpuTest, BranchedPolyKernelsDouble) { check_branched_poly_kernels<double>(); }
TEST(cAbiCoverageCpuTest, StreamFloat) { check_stream<float>(); }
TEST(cAbiCoverageCpuTest, StreamDouble) { check_stream<double>(); }
