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
#include "common/cppch.h"
#include "cpsig.h"
#include "common/macros.h"
#include "common/cp_dispatch.h"
#include "common/multithreading.h"
#include "../../shared/branched_polynomial.h"


namespace cpsig {
HWY_EXPORT_T(branched_sig_kernel_f, branched_sig_kernel_<float>);
HWY_EXPORT_T(branched_sig_kernel_d, branched_sig_kernel_<double>);
HWY_EXPORT_T(branched_sig_kernel_backprop_f, batch_branched_sig_kernel_backprop_<float>);
HWY_EXPORT_T(branched_sig_kernel_backprop_d, batch_branched_sig_kernel_backprop_<double>);

HWY_EXPORT_T(branched_sig_kernel_polynomial_f, branched_sig_kernel_polynomial_<float>);
HWY_EXPORT_T(branched_sig_kernel_polynomial_d, branched_sig_kernel_polynomial_<double>);
HWY_EXPORT_T(branched_sig_kernel_polynomial_backprop_f, branched_sig_kernel_polynomial_backprop_<float>);
HWY_EXPORT_T(branched_sig_kernel_polynomial_backprop_d, branched_sig_kernel_polynomial_backprop_<double>);

HWY_EXPORT_T(branched_sig_kernel_polynomial_paths_f, branched_sig_kernel_polynomial_paths_<float>);
HWY_EXPORT_T(branched_sig_kernel_polynomial_paths_d, branched_sig_kernel_polynomial_paths_<double>);
HWY_EXPORT_T(branched_sig_kernel_polynomial_paths_backprop_f, branched_sig_kernel_polynomial_paths_backprop_<float>);
HWY_EXPORT_T(branched_sig_kernel_polynomial_paths_backprop_d, branched_sig_kernel_polynomial_paths_backprop_<double>);

HWY_EXPORT_T(branched_sig_kernel_polynomial_corrected_scale_f, branched_sig_kernel_polynomial_corrected_scale_<float>);
HWY_EXPORT_T(branched_sig_kernel_polynomial_corrected_scale_d, branched_sig_kernel_polynomial_corrected_scale_<double>);
HWY_EXPORT_T(branched_sig_kernel_polynomial_corrected_f, branched_sig_kernel_polynomial_corrected_<float>);
HWY_EXPORT_T(branched_sig_kernel_polynomial_corrected_d, branched_sig_kernel_polynomial_corrected_<double>);
HWY_EXPORT_T(branched_sig_kernel_polynomial_corrected_backprop_f, branched_sig_kernel_polynomial_corrected_backprop_<float>);
HWY_EXPORT_T(branched_sig_kernel_polynomial_corrected_backprop_d, branched_sig_kernel_polynomial_corrected_backprop_<double>);

// Only the lower triangle is needed. Symmetry supplies the upper
// neighbour at i == j and the minimum occurs on the diagonal.
template<class T>
static void fit_scales(const T* gram, T* fit, uint64_t batch, uint64_t n, int jobs) {
    const BranchedPolyDims dims(n+1, n+1, false, batch, 1);
    if (!jobs || (batch && (!fit || (n && !gram))))
        throw std::invalid_argument("invalid branched scale buffers or job count");
    auto worker = [&](uint64_t begin, uint64_t end) {
        std::vector<double> row(n+1, 1.);
        for (uint64_t b = begin; b < end; ++b) {
            const T* g = n ? gram+b*dims.cells : nullptr;
            double largest = 0.;
            for (uint64_t i = 0; i < n; ++i) {
                const double v = g[i*(n+1)];
                if (!std::isfinite(v)) branched_poly_check_status(1);
                largest = std::max(largest, v);
            }
            BranchedScaleSearch root;
            if (largest > 1.) root.a = root.hi = std::min(1., 2.*sqrt(log(4.)/largest));
            uint64_t active;
            double w;
            do {
                active = 0;
                w = 1.;
                const double h = -.5*root.a*root.a;
                for (uint64_t i = 1; i <= n && w > 0.; ++i) {
                    double corner = 1.;
                    for (uint64_t j = 1; j <= i; ++j) {
                        const double up = i == j ? row[j-1] : row[j];
                        const double delta = g[(i-1)*n+j-1];
                        if (!std::isfinite(delta)) branched_poly_check_status(1);
                        row[j] = (row[j-1]*up + h*delta)/corner;
                        if (!(row[j] > 0.) || !std::isfinite(row[j])) { w = 0.; break; }
                        corner = up;
                    }
                    if (w > 0. && row[i] < w) { w = row[i]; active = i; }
                }
            } while (!root.update(w, sizeof(T) == 4 ? 1.e-8 : 2.e-13));
            if (!root.a) branched_poly_check_status(2);
            fit[2*b] = T(root.a);
            fit[2*b+1] = T(active);
        }
    };
    if (jobs == 1 || batch <= 1) worker(0, batch);
    else spawn_batch_threads(batch, jobs, worker);
}

extern "C" {
    CPSIG_API int branched_sig_kernel_polynomial_scale_f(const float* gram, float* fit, uint64_t batch, uint64_t n, int jobs) noexcept {
        SAFE_CALL(fit_scales(gram, fit, batch, n, jobs));
    }

    CPSIG_API int branched_sig_kernel_polynomial_scale_d(const double* gram, double* fit, uint64_t batch, uint64_t n, int jobs) noexcept {
        SAFE_CALL(fit_scales(gram, fit, batch, n, jobs));
    }

	CPSIG_API int branched_sig_kernel_polynomial_corrected_scale_f(const float* gen, float* fit, uint64_t batch, uint64_t segments, uint64_t dim, uint64_t levels, uint64_t order, int jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(branched_sig_kernel_polynomial_corrected_scale_f)(gen, fit, batch, segments, dim, levels, order, jobs));
	}

	CPSIG_API int branched_sig_kernel_polynomial_corrected_scale_d(const double* gen, double* fit, uint64_t batch, uint64_t segments, uint64_t dim, uint64_t levels, uint64_t order, int jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(branched_sig_kernel_polynomial_corrected_scale_d)(gen, fit, batch, segments, dim, levels, order, jobs));
	}

	CPSIG_API int branched_sig_kernel_polynomial_corrected_f(const float* gen1, const float* gen2, float* out, uint64_t batch, uint64_t dim, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool grid, int jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(branched_sig_kernel_polynomial_corrected_f)(gen1, gen2, out, batch, dim, levels, segments1, segments2, order, grid, jobs));
	}

	CPSIG_API int branched_sig_kernel_polynomial_corrected_d(const double* gen1, const double* gen2, double* out, uint64_t batch, uint64_t dim, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool grid, int jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(branched_sig_kernel_polynomial_corrected_d)(gen1, gen2, out, batch, dim, levels, segments1, segments2, order, grid, jobs));
	}

	CPSIG_API int branched_sig_kernel_polynomial_corrected_backprop_f(const float* gen1, const float* gen2, const float* derivs, float* grad1, float* grad2, float* pull1, float* pull2, uint64_t batch, uint64_t dim, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool grid, int jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(branched_sig_kernel_polynomial_corrected_backprop_f)(gen1, gen2, derivs, grad1, grad2, pull1, pull2, batch, dim, levels, segments1, segments2, order, grid, jobs));
	}

	CPSIG_API int branched_sig_kernel_polynomial_corrected_backprop_d(const double* gen1, const double* gen2, const double* derivs, double* grad1, double* grad2, double* pull1, double* pull2, uint64_t batch, uint64_t dim, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool grid, int jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(branched_sig_kernel_polynomial_corrected_backprop_d)(gen1, gen2, derivs, grad1, grad2, pull1, pull2, batch, dim, levels, segments1, segments2, order, grid, jobs));
	}

	CPSIG_API int branched_sig_kernel_polynomial_paths_f(const float* x, const float* y, float* out, float* state, uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2, bool grid, int kernel_type, float param, const float* gain, int jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(branched_sig_kernel_polynomial_paths_f)(x, y, out, state, batch, dim, l1, l2, grid, kernel_type, param, gain, jobs));
	}

	CPSIG_API int branched_sig_kernel_polynomial_paths_d(const double* x, const double* y, double* out, double* state, uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2, bool grid, int kernel_type, double param, const double* gain, int jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(branched_sig_kernel_polynomial_paths_d)(x, y, out, state, batch, dim, l1, l2, grid, kernel_type, param, gain, jobs));
	}

	CPSIG_API int branched_sig_kernel_polynomial_paths_backprop_f(const float* x, const float* y, const float* derivs, const float* state, float* dx, float* dy, uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2, bool grid, int kernel_type, float param, const float* gain, float* pullback, int jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(branched_sig_kernel_polynomial_paths_backprop_f)(x, y, derivs, state, dx, dy, batch, dim, l1, l2, grid, kernel_type, param, gain, pullback, jobs));
	}

	CPSIG_API int branched_sig_kernel_polynomial_paths_backprop_d(const double* x, const double* y, const double* derivs, const double* state, double* dx, double* dy, uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2, bool grid, int kernel_type, double param, const double* gain, double* pullback, int jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(branched_sig_kernel_polynomial_paths_backprop_d)(x, y, derivs, state, dx, dy, batch, dim, l1, l2, grid, kernel_type, param, gain, pullback, jobs));
	}


	CPSIG_API int branched_sig_kernel_polynomial_f(const float* gram, float* out, float* state, uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2, bool grid, int jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(branched_sig_kernel_polynomial_f)(gram, out, state, batch, dim, l1, l2, grid, jobs));
	}

	CPSIG_API int branched_sig_kernel_polynomial_d(const double* gram, double* out, double* state, uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2, bool grid, int jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(branched_sig_kernel_polynomial_d)(gram, out, state, batch, dim, l1, l2, grid, jobs));
	}

	CPSIG_API int branched_sig_kernel_polynomial_backprop_f(const float* gram, float* grad, const float* derivs, const float* state, uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2, bool grid, int jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(branched_sig_kernel_polynomial_backprop_f)(gram, grad, derivs, state, batch, dim, l1, l2, grid, jobs));
	}

	CPSIG_API int branched_sig_kernel_polynomial_backprop_d(const double* gram, double* grad, const double* derivs, const double* state, uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2, bool grid, int jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(branched_sig_kernel_polynomial_backprop_d)(gram, grad, derivs, state, batch, dim, l1, l2, grid, jobs));
	}


	CPSIG_API int branched_sig_kernel_f(const float* gram, float* out, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t depth, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid, int n_jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(branched_sig_kernel_f)(gram, out, batch_size, dimension, length1, length2, depth, dyadic_order_1, dyadic_order_2, return_grid, n_jobs));
	}

	CPSIG_API int branched_sig_kernel_d(const double* gram, double* out, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t depth, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid, int n_jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(branched_sig_kernel_d)(gram, out, batch_size, dimension, length1, length2, depth, dyadic_order_1, dyadic_order_2, return_grid, n_jobs));
	}

	CPSIG_API int branched_sig_kernel_backprop_f(const float* gram, float* out, const float* derivs, const float* k_stack, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t depth, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid, int n_jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(branched_sig_kernel_backprop_f)(gram, out, derivs, k_stack, batch_size, dimension, length1, length2, depth, dyadic_order_1, dyadic_order_2, return_grid, n_jobs));
	}

	CPSIG_API int branched_sig_kernel_backprop_d(const double* gram, double* out, const double* derivs, const double* k_stack, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t depth, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid, int n_jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(branched_sig_kernel_backprop_d)(gram, out, derivs, k_stack, batch_size, dimension, length1, length2, depth, dyadic_order_1, dyadic_order_2, return_grid, n_jobs));
	}
}

}  // namespace cpsig
