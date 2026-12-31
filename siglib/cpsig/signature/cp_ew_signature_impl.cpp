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
#include "common/cp_simd_config.h"
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "signature/cp_ew_signature_impl.cpp"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "cpsig.h"
#include "signature/cp_ew_signature.h"
#include "common/macros.h"

HWY_BEFORE_NAMESPACE();
namespace cpsig {
namespace HWY_NAMESPACE {

template void ew_sig_<float>(const float* path, const float* decay, const float* clock, float* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug, float end_time, bool scalar_term, bool stream, int n_jobs);

template void ew_sig_<double>(const double* path, const double* decay, const double* clock, double* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug, double end_time, bool scalar_term, bool stream, int n_jobs);

template void ew_sig_backprop_<float>(const float* path, const float* decay, const float* clock, float* path_out, float* decay_out, float* clock_out, const float* sig_derivs, const float* sig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug, float end_time, bool scalar_term, bool stream, int n_jobs);

template void ew_sig_backprop_<double>(const double* path, const double* decay, const double* clock, double* path_out, double* decay_out, double* clock_out, const double* sig_derivs, const double* sig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug, double end_time, bool scalar_term, bool stream, int n_jobs);

}
}
HWY_AFTER_NAMESPACE();
