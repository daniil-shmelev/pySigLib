/* Copyright 2025 Daniil Shmelev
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

#include "cppch.h"
#include "cpsig.h"
#include "macros.h"
#include "cp_dispatch.h"
#include "cache_lifecycle/cp_bch_cache.h"
#include "cache_lifecycle/cp_poly_cache.h"
#include "cache_lifecycle/cp_branched_cache.h"
#include "cache_lifecycle/cp_branched_log_cache.h"
#include "cache_lifecycle/cp_branched_sig_coef_cache.h"


namespace cpsig {
HWY_EXPORT_T(sig_kernel_f, sig_kernel_<float>);
HWY_EXPORT_T(sig_kernel_d, sig_kernel_<double>);
HWY_EXPORT_T(sig_kernel_backprop_f, batch_sig_kernel_backprop_<float>);
HWY_EXPORT_T(sig_kernel_backprop_d, batch_sig_kernel_backprop_<double>);
HWY_EXPORT_T(sig_kernel_paths_f, sig_kernel_paths_<float>);
HWY_EXPORT_T(sig_kernel_paths_d, sig_kernel_paths_<double>);
HWY_EXPORT_T(sig_kernel_paths_backprop_f, sig_kernel_paths_backprop_<float>);
HWY_EXPORT_T(sig_kernel_paths_backprop_d, sig_kernel_paths_backprop_<double>);

extern "C" {


	CPSIG_API int sig_kernel_f(const float* gram, float* out, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid, int n_jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(sig_kernel_f)(gram, out, batch_size, dimension, length1, length2, dyadic_order_1, dyadic_order_2, return_grid, n_jobs));
	}

	CPSIG_API int sig_kernel_d(const double* gram, double* out, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid, int n_jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(sig_kernel_d)(gram, out, batch_size, dimension, length1, length2, dyadic_order_1, dyadic_order_2, return_grid, n_jobs));
	}


	CPSIG_API int sig_kernel_backprop_f(const float* gram, float* out, const float* derivs, const float* k_grid, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid, int n_jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(sig_kernel_backprop_f)(gram, out, derivs, k_grid, batch_size, dimension, length1, length2, dyadic_order_1, dyadic_order_2, return_grid, n_jobs));
	}

	CPSIG_API int sig_kernel_backprop_d(const double* gram, double* out, const double* derivs, const double* k_grid, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid, int n_jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(sig_kernel_backprop_d)(gram, out, derivs, k_grid, batch_size, dimension, length1, length2, dyadic_order_1, dyadic_order_2, return_grid, n_jobs));
	}

	CPSIG_API int sig_kernel_paths_f(const float* path1, const float* path2, float* out, uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, int kernel_type, float kernel_param, int n_jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(sig_kernel_paths_f)(path1, path2, out, batch1, batch2, is_gram, symmetric, dimension, length1, length2, dyadic_order_1, dyadic_order_2, kernel_type, kernel_param, n_jobs));
	}

	CPSIG_API int sig_kernel_paths_d(const double* path1, const double* path2, double* out, uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, int kernel_type, double kernel_param, int n_jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(sig_kernel_paths_d)(path1, path2, out, batch1, batch2, is_gram, symmetric, dimension, length1, length2, dyadic_order_1, dyadic_order_2, kernel_type, kernel_param, n_jobs));
	}

	CPSIG_API int sig_kernel_paths_backprop_f(const float* path1, const float* path2, const float* derivs, float* grad1, float* grad2, uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, int kernel_type, float kernel_param, int n_jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(sig_kernel_paths_backprop_f)(path1, path2, derivs, grad1, grad2, batch1, batch2, is_gram, symmetric, dimension, length1, length2, dyadic_order_1, dyadic_order_2, kernel_type, kernel_param, n_jobs));
	}

	CPSIG_API int sig_kernel_paths_backprop_d(const double* path1, const double* path2, const double* derivs, double* grad1, double* grad2, uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, int kernel_type, double kernel_param, int n_jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(sig_kernel_paths_backprop_d)(path1, path2, derivs, grad1, grad2, batch1, batch2, is_gram, symmetric, dimension, length1, length2, dyadic_order_1, dyadic_order_2, kernel_type, kernel_param, n_jobs));
	}
}

}  // namespace cpsig
