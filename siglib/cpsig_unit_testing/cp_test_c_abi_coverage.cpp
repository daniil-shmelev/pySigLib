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

    // branched_sig_kernel & branched_sig_kernel_poly (forward + backprop)
    const uint64_t depth = 2, order = 3;
    T bk_fd = T(0), bk_poly = T(0);
    std::vector<T> bk_grad_fd(g_len), bk_grad_poly(g_len);
    if constexpr (std::is_same_v<T, float>) {
        ASSERT_EQ(0, branched_sig_kernel_f(g.data(), &bk_fd, 1, dim, len1, len2, depth, 0, 0, false, 1));
        ASSERT_EQ(0, branched_sig_kernel_backprop_f(g.data(), bk_grad_fd.data(), one.data(), nullptr, 1, dim, len1, len2, depth, 0, 0, false, 1));
        ASSERT_EQ(0, branched_sig_kernel_poly_f(g.data(), &bk_poly, nullptr, 1, dim, len1, len2, depth, order, false, 1));
        ASSERT_EQ(0, branched_sig_kernel_poly_backprop_f(g.data(), bk_grad_poly.data(), one.data(), nullptr, 1, dim, len1, len2, depth, order, false, 1));
    } else {
        ASSERT_EQ(0, branched_sig_kernel_d(g.data(), &bk_fd, 1, dim, len1, len2, depth, 0, 0, false, 1));
        ASSERT_EQ(0, branched_sig_kernel_backprop_d(g.data(), bk_grad_fd.data(), one.data(), nullptr, 1, dim, len1, len2, depth, 0, 0, false, 1));
        ASSERT_EQ(0, branched_sig_kernel_poly_d(g.data(), &bk_poly, nullptr, 1, dim, len1, len2, depth, order, false, 1));
        ASSERT_EQ(0, branched_sig_kernel_poly_backprop_d(g.data(), bk_grad_poly.data(), one.data(), nullptr, 1, dim, len1, len2, depth, order, false, 1));
        const double eps = 1e-6;
        for (uint64_t idx = 0; idx < g_len; ++idx) {
            std::vector<double> gp = g, gm = g;
            gp[idx] += eps; gm[idx] -= eps;
            double vp = 0., vm = 0., pp = 0., pm = 0.;
            ASSERT_EQ(0, branched_sig_kernel_d(gp.data(), &vp, 1, dim, len1, len2, depth, 0, 0, false, 1));
            ASSERT_EQ(0, branched_sig_kernel_d(gm.data(), &vm, 1, dim, len1, len2, depth, 0, 0, false, 1));
            EXPECT_NEAR(bk_grad_fd[idx], (vp - vm) / (2. * eps), 1e-6);
            ASSERT_EQ(0, branched_sig_kernel_poly_d(gp.data(), &pp, nullptr, 1, dim, len1, len2, depth, order, false, 1));
            ASSERT_EQ(0, branched_sig_kernel_poly_d(gm.data(), &pm, nullptr, 1, dim, len1, len2, depth, order, false, 1));
            EXPECT_NEAR(bk_grad_poly[idx], (pp - pm) / (2. * eps), 1e-6);
        }
    }
    EXPECT_TRUE(std::isfinite(bk_fd) && bk_fd > T(0));
    EXPECT_TRUE(std::isfinite(bk_poly) && bk_poly > T(0));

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

} // namespace

TEST(cAbiCoverageCpuTest, LinearSigAndJoinFloat) { check_linear_sig_and_join<float>(); }
TEST(cAbiCoverageCpuTest, LinearSigAndJoinDouble) { check_linear_sig_and_join<double>(); }
TEST(cAbiCoverageCpuTest, LogSigJoinAndExpFloat) { check_log_sig_join_and_exp<float>(); }
TEST(cAbiCoverageCpuTest, LogSigJoinAndExpDouble) { check_log_sig_join_and_exp<double>(); }
TEST(cAbiCoverageCpuTest, KernelsAndBranchedFloat) { check_kernels_and_branched<float>(); }
TEST(cAbiCoverageCpuTest, KernelsAndBranchedDouble) { check_kernels_and_branched<double>(); }
