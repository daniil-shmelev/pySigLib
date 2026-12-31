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


namespace cpsig {
HWY_EXPORT_T(ew_sig_f, ew_sig_<float>);
HWY_EXPORT_T(ew_sig_d, ew_sig_<double>);
HWY_EXPORT_T(ew_sig_backprop_f, ew_sig_backprop_<float>);
HWY_EXPORT_T(ew_sig_backprop_d, ew_sig_backprop_<double>);

extern "C" {

	CPSIG_API int ew_sig_f(const float* path, const float* decay, const float* clock, float* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug, float end_time, bool scalar_term, bool stream, int n_jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(ew_sig_f)(path, decay, clock, out, batch_size, dimension, length, degree, block_size, batch_decay, batch_clock, dyadic_order, time_aug, end_time, scalar_term, stream, n_jobs));
	}

	CPSIG_API int ew_sig_d(const double* path, const double* decay, const double* clock, double* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug, double end_time, bool scalar_term, bool stream, int n_jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(ew_sig_d)(path, decay, clock, out, batch_size, dimension, length, degree, block_size, batch_decay, batch_clock, dyadic_order, time_aug, end_time, scalar_term, stream, n_jobs));
	}

	CPSIG_API int ew_sig_backprop_f(const float* path, const float* decay, const float* clock, float* path_out, float* decay_out, float* clock_out, const float* sig_derivs, const float* sig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug, float end_time, bool scalar_term, bool stream, int n_jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(ew_sig_backprop_f)(path, decay, clock, path_out, decay_out, clock_out, sig_derivs, sig, batch_size, dimension, length, degree, block_size, batch_decay, batch_clock, dyadic_order, time_aug, end_time, scalar_term, stream, n_jobs));
	}

	CPSIG_API int ew_sig_backprop_d(const double* path, const double* decay, const double* clock, double* path_out, double* decay_out, double* clock_out, const double* sig_derivs, const double* sig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug, double end_time, bool scalar_term, bool stream, int n_jobs) noexcept {
		SAFE_CALL(HWY_DYNAMIC_DISPATCH_T(ew_sig_backprop_d)(path, decay, clock, path_out, decay_out, clock_out, sig_derivs, sig, batch_size, dimension, length, degree, block_size, batch_decay, batch_clock, dyadic_order, time_aug, end_time, scalar_term, stream, n_jobs));
	}

}

}  // namespace cpsig
