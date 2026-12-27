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

template<typename T>
void check_linear_sig_and_join() {
    const uint64_t dim = 2, deg = 3;
    const uint64_t sl = sig_length(dim, deg);
    const double tol = std::is_same_v<T, float> ? 1e-4 : 1e-11;

    std::vector<T> disp = { T(0.3), T(-0.2) };
    std::vector<T> lin_out(sl), path_out(sl);
    std::vector<T> two_pt = { T(0), T(0), disp[0], disp[1] };

    if constexpr (std::is_same_v<T, float>) {
        ASSERT_EQ(0, linear_sig_f(disp.data(), lin_out.data(), 1, dim, deg, true, 1));
        ASSERT_EQ(0, signature_f(two_pt.data(), path_out.data(), 1, dim, 2, deg, false, false, 1.f, true, 1));
    } else {
        ASSERT_EQ(0, linear_sig_d(disp.data(), lin_out.data(), 1, dim, deg, true, 1));
        ASSERT_EQ(0, signature_d(two_pt.data(), path_out.data(), 1, dim, 2, deg, false, false, 1., true, 1));
    }
    for (uint64_t i = 0; i < sl; ++i)
        EXPECT_NEAR(static_cast<double>(lin_out[i]), static_cast<double>(path_out[i]), tol);

    std::vector<T> path1 = { T(0), T(0), T(0.2), T(-0.1), T(0.4), T(0.3) };
    std::vector<T> sig1(sl), joined(sl), combined(sl);
    if constexpr (std::is_same_v<T, float>) {
        ASSERT_EQ(0, signature_f(path1.data(), sig1.data(), 1, dim, 3, deg, false, false, 1.f, true, 1));
        ASSERT_EQ(0, sig_join_f(sig1.data(), disp.data(), joined.data(), 1, dim, deg, false, true, 1));
        ASSERT_EQ(0, sig_combine_f(sig1.data(), lin_out.data(), combined.data(), 1, dim, deg, true, 1));
    } else {
        ASSERT_EQ(0, signature_d(path1.data(), sig1.data(), 1, dim, 3, deg, false, false, 1., true, 1));
        ASSERT_EQ(0, sig_join_d(sig1.data(), disp.data(), joined.data(), 1, dim, deg, false, true, 1));
        ASSERT_EQ(0, sig_combine_d(sig1.data(), lin_out.data(), combined.data(), 1, dim, deg, true, 1));
    }
    for (uint64_t i = 0; i < sl; ++i)
        EXPECT_NEAR(static_cast<double>(joined[i]), static_cast<double>(combined[i]), tol);

    std::vector<T> d_out(sl), d_sig(sl), d_disp(dim);
    for (uint64_t i = 0; i < sl; ++i) d_out[i] = static_cast<T>(0.1 * (i + 1));
    if constexpr (std::is_same_v<T, float>) {
        ASSERT_EQ(0, sig_join_backprop_f(d_out.data(), d_sig.data(), d_disp.data(), sig1.data(), disp.data(), 1, dim, deg, false, true, 1));
        std::vector<T> d_s1(sl), d_s2(sl);
        ASSERT_EQ(0, sig_combine_backprop_f(d_out.data(), d_s1.data(), d_s2.data(), sig1.data(), lin_out.data(), 1, dim, deg, true, 1));
        for (uint64_t i = 0; i < sl; ++i)
            EXPECT_NEAR(static_cast<double>(d_sig[i]), static_cast<double>(d_s1[i]), 1e-3);
    } else {
        ASSERT_EQ(0, sig_join_backprop_d(d_out.data(), d_sig.data(), d_disp.data(), sig1.data(), disp.data(), 1, dim, deg, false, true, 1));
        const double eps = 1e-6;
        for (uint64_t c = 0; c < dim; ++c) {
            std::vector<double> dp = disp, dm = disp, op(sl), om(sl);
            dp[c] += eps; dm[c] -= eps;
            ASSERT_EQ(0, sig_join_d(sig1.data(), dp.data(), op.data(), 1, dim, deg, false, true, 1));
            ASSERT_EQ(0, sig_join_d(sig1.data(), dm.data(), om.data(), 1, dim, deg, false, true, 1));
            double fd = 0.;
            for (uint64_t i = 0; i < sl; ++i) fd += d_out[i] * (op[i] - om[i]) / (2. * eps);
            EXPECT_NEAR(d_disp[c], fd, 1e-6);
        }
    }
}

template<typename T>
void check_log_sig_join_and_exp() {
    const uint64_t dim = 2, deg = 3;
    ASSERT_EQ(0, prepare_log_sig(dim, deg, 2, false));
    ASSERT_EQ(0, prepare_log_sig(dim, deg, 3, false));
    const uint64_t lsl = log_sig_length(dim, deg);
    const uint64_t sl = sig_length(dim, deg);
    const double tol = std::is_same_v<T, float> ? 1e-3 : 1e-10;

    std::vector<T> path1 = { T(0), T(0), T(0.2), T(-0.15), T(0.35), T(0.25) };
    std::vector<T> disp = { T(-0.1), T(0.3) };
    std::vector<T> path_full = path1;
    path_full.push_back(path1[4] + disp[0]);
    path_full.push_back(path1[5] + disp[1]);

    std::vector<T> ls1(lsl), ls_joined(lsl), ls_full(lsl), sig_exp(sl), sig_ref(sl);
    if constexpr (std::is_same_v<T, float>) {
        ASSERT_EQ(0, log_sig_from_path_f(path1.data(), ls1.data(), 1, 3, dim, deg, 1));
        ASSERT_EQ(0, log_sig_join_f(ls1.data(), disp.data(), ls_joined.data(), 1, dim, deg, 1));
        ASSERT_EQ(0, log_sig_from_path_f(path_full.data(), ls_full.data(), 1, 4, dim, deg, 1));
        ASSERT_EQ(0, logsig_to_sig_f(ls1.data(), sig_exp.data(), 1, dim, deg, false, false, 2, true, 1));
        ASSERT_EQ(0, signature_f(path1.data(), sig_ref.data(), 1, dim, 3, deg, false, false, 1.f, true, 1));
    } else {
        ASSERT_EQ(0, log_sig_from_path_d(path1.data(), ls1.data(), 1, 3, dim, deg, 1));
        ASSERT_EQ(0, log_sig_join_d(ls1.data(), disp.data(), ls_joined.data(), 1, dim, deg, 1));
        ASSERT_EQ(0, log_sig_from_path_d(path_full.data(), ls_full.data(), 1, 4, dim, deg, 1));
        ASSERT_EQ(0, logsig_to_sig_d(ls1.data(), sig_exp.data(), 1, dim, deg, false, false, 2, true, 1));
        ASSERT_EQ(0, signature_d(path1.data(), sig_ref.data(), 1, dim, 3, deg, false, false, 1., true, 1));
    }
    for (uint64_t i = 0; i < lsl; ++i)
        EXPECT_NEAR(static_cast<double>(ls_joined[i]), static_cast<double>(ls_full[i]), tol);
    for (uint64_t i = 0; i < sl; ++i)
        EXPECT_NEAR(static_cast<double>(sig_exp[i]), static_cast<double>(sig_ref[i]), tol);

    std::vector<T> d_ls(lsl), d_ls_in(lsl), d_disp(dim);
    std::vector<T> d_sig(sl), d_ls_exp(lsl);
    for (uint64_t i = 0; i < lsl; ++i) d_ls[i] = static_cast<T>(0.15 * (i + 1));
    for (uint64_t i = 0; i < sl; ++i) d_sig[i] = static_cast<T>(0.1 * (i + 1));

    if constexpr (std::is_same_v<T, float>) {
        ASSERT_EQ(0, log_sig_join_backprop_f(d_ls.data(), d_ls_in.data(), d_disp.data(), ls1.data(), disp.data(), 1, dim, deg, 1));
        ASSERT_EQ(0, logsig_to_sig_backprop_f(ls1.data(), d_ls_exp.data(), d_sig.data(), 1, dim, deg, false, false, 2, true, 1));
        std::vector<T> d_path(path1.size()), d_ls_b1(lsl), d_ls_b2(lsl), d_sig_out(sl);
        ASSERT_EQ(0, log_sig_from_path_backprop_f(d_ls.data(), d_path.data(), path1.data(), 1, 3, dim, deg, 1));
        ASSERT_EQ(0, log_sig_combine_backprop_f(d_ls.data(), d_ls_b1.data(), d_ls_b2.data(), ls1.data(), ls1.data(), 1, dim, deg, 1));
        ASSERT_EQ(0, sig_to_log_sig_backprop_f(sig_ref.data(), d_sig_out.data(), d_ls.data(), 1, dim, deg, false, false, 2, true, 1));
        for (T v : d_disp) EXPECT_TRUE(std::isfinite(v));
        for (T v : d_ls_exp) EXPECT_TRUE(std::isfinite(v));
    } else {
        ASSERT_EQ(0, log_sig_join_backprop_d(d_ls.data(), d_ls_in.data(), d_disp.data(), ls1.data(), disp.data(), 1, dim, deg, 1));
        ASSERT_EQ(0, logsig_to_sig_backprop_d(ls1.data(), d_ls_exp.data(), d_sig.data(), 1, dim, deg, false, false, 2, true, 1));
        const double eps = 1e-6;
        for (uint64_t c = 0; c < dim; ++c) {
            std::vector<double> dp = disp, dm = disp, op(lsl), om(lsl);
            dp[c] += eps; dm[c] -= eps;
            ASSERT_EQ(0, log_sig_join_d(ls1.data(), dp.data(), op.data(), 1, dim, deg, 1));
            ASSERT_EQ(0, log_sig_join_d(ls1.data(), dm.data(), om.data(), 1, dim, deg, 1));
            double fd = 0.;
            for (uint64_t i = 0; i < lsl; ++i) fd += d_ls[i] * (op[i] - om[i]) / (2. * eps);
            EXPECT_NEAR(d_disp[c], fd, 1e-6);
        }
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

    // branched_log_sig_join & branched_sig_to_log_sig_backprop
    const uint64_t max_nodes = 2;
    ASSERT_EQ(0, prepare_branched_sig(dim, max_nodes, true, false));
    ASSERT_EQ(0, prepare_branched_log_sig(dim, max_nodes, 3, true, false));
    ASSERT_EQ(0, prepare_branched_log_sig(dim, max_nodes, 0, true, false));
    const uint64_t bls_len = branched_log_sig_length(dim, max_nodes, true);
    const uint64_t bs_len = branched_sig_length(dim, max_nodes, true);
    std::vector<T> disp = { T(0.2), T(-0.1) };
    std::vector<T> p1_ext = p1;
    p1_ext.push_back(p1[p1.size() - 2] + disp[0]);
    p1_ext.push_back(p1[p1.size() - 1] + disp[1]);
    std::vector<T> bls(bls_len), bls_joined(bls_len), bls_ext(bls_len);
    std::vector<T> d_bls(bls_len, T(1)), d_bls_in(bls_len), d_disp(dim);
    std::vector<T> bsig(bs_len), bsig_ls(bs_len), d_bsig_out(bs_len);
    std::vector<T> d_bsig_ls(bs_len, T(0.5));
    if constexpr (std::is_same_v<T, float>) {
        ASSERT_EQ(0, branched_log_sig_from_path_f(p1.data(), bls.data(), 1, len1, dim, max_nodes, 1));
        ASSERT_EQ(0, branched_log_sig_join_f(bls.data(), disp.data(), bls_joined.data(), 1, dim, max_nodes, false, 1));
        ASSERT_EQ(0, branched_log_sig_from_path_f(p1_ext.data(), bls_ext.data(), 1, len1 + 1, dim, max_nodes, 1));
        ASSERT_EQ(0, branched_log_sig_join_backprop_f(d_bls.data(), d_bls_in.data(), d_disp.data(), bls.data(), disp.data(), 1, dim, max_nodes, false, 1));
        std::vector<float> d_path(p1.size());
        ASSERT_EQ(0, branched_log_sig_from_path_backprop_f(d_bls.data(), d_path.data(), p1.data(), 1, len1, dim, max_nodes, 1));
        ASSERT_EQ(0, branched_sig_f(p1.data(), bsig.data(), 1, dim, len1, max_nodes, 1, false, false, 1.f, true, true));
        ASSERT_EQ(0, branched_sig_to_log_sig_f(bsig.data(), bsig_ls.data(), 1, dim, max_nodes, 0, 1, true, true));
        ASSERT_EQ(0, branched_sig_to_log_sig_backprop_f(bsig.data(), d_bsig_ls.data(), d_bsig_out.data(), 1, dim, max_nodes, 0, 1, true, true));
        std::vector<float> d_p_bsig(p1.size()), d_c1(bs_len), d_c2(bs_len);
        ASSERT_EQ(0, branched_sig_backprop_f(p1.data(), d_p_bsig.data(), d_bsig_ls.data(), bsig.data(), 1, dim, len1, max_nodes, 1, false, false, 1.f, true, true));
        ASSERT_EQ(0, branched_sig_combine_backprop_f(bsig.data(), bsig.data(), d_bsig_ls.data(), d_c1.data(), d_c2.data(), 1, dim, max_nodes, 1, true, true));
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
        ASSERT_EQ(0, branched_log_sig_from_path_d(p1.data(), bls.data(), 1, len1, dim, max_nodes, 1));
        ASSERT_EQ(0, branched_log_sig_join_d(bls.data(), disp.data(), bls_joined.data(), 1, dim, max_nodes, false, 1));
        ASSERT_EQ(0, branched_log_sig_from_path_d(p1_ext.data(), bls_ext.data(), 1, len1 + 1, dim, max_nodes, 1));
        ASSERT_EQ(0, branched_log_sig_join_backprop_d(d_bls.data(), d_bls_in.data(), d_disp.data(), bls.data(), disp.data(), 1, dim, max_nodes, false, 1));
        ASSERT_EQ(0, branched_sig_d(p1.data(), bsig.data(), 1, dim, len1, max_nodes, 1, false, false, 1., true, true));
        ASSERT_EQ(0, branched_sig_to_log_sig_d(bsig.data(), bsig_ls.data(), 1, dim, max_nodes, 0, 1, true, true));
        ASSERT_EQ(0, branched_sig_to_log_sig_backprop_d(bsig.data(), d_bsig_ls.data(), d_bsig_out.data(), 1, dim, max_nodes, 0, 1, true, true));
        const double eps = 1e-6;
        for (uint64_t c = 0; c < dim; ++c) {
            std::vector<double> dp = disp, dm = disp, op(bls_len), om(bls_len);
            dp[c] += eps; dm[c] -= eps;
            ASSERT_EQ(0, branched_log_sig_join_d(bls.data(), dp.data(), op.data(), 1, dim, max_nodes, false, 1));
            ASSERT_EQ(0, branched_log_sig_join_d(bls.data(), dm.data(), om.data(), 1, dim, max_nodes, false, 1));
            double fd = 0.;
            for (uint64_t i = 0; i < bls_len; ++i) fd += d_bls[i] * (op[i] - om[i]) / (2. * eps);
            EXPECT_NEAR(d_disp[c], fd, 1e-6);
        }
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
    for (uint64_t i = 0; i < bls_len; ++i)
        EXPECT_NEAR(static_cast<double>(bls_joined[i]), static_cast<double>(bls_ext[i]), tol);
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

TEST(cAbiCoverageCpuTest, LinearSigAndJoinFloat) { check_linear_sig_and_join<float>(); }
TEST(cAbiCoverageCpuTest, LinearSigAndJoinDouble) { check_linear_sig_and_join<double>(); }
TEST(cAbiCoverageCpuTest, LogSigJoinAndExpFloat) { check_log_sig_join_and_exp<float>(); }
TEST(cAbiCoverageCpuTest, LogSigJoinAndExpDouble) { check_log_sig_join_and_exp<double>(); }
TEST(cAbiCoverageCpuTest, KernelsAndBranchedFloat) { check_kernels_and_branched<float>(); }
TEST(cAbiCoverageCpuTest, KernelsAndBranchedDouble) { check_kernels_and_branched<double>(); }
TEST(cAbiCoverageCpuTest, BranchedPolyKernelsFloat) { check_branched_poly_kernels<float>(); }
TEST(cAbiCoverageCpuTest, BranchedPolyKernelsDouble) { check_branched_poly_kernels<double>(); }
TEST(cAbiCoverageCpuTest, StreamFloat) { check_stream<float>(); }
TEST(cAbiCoverageCpuTest, StreamDouble) { check_stream<double>(); }
