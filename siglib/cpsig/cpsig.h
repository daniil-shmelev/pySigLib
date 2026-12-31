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

#pragma once
#include <cstdint>

#if defined(CPSIG_EXPORTS)
	#if defined (_MSC_VER)
		#define CPSIG_API __declspec(dllexport)
	#elif defined (__GNUC__)
		#define CPSIG_API __attribute__((visibility("default")))
	#else
		#define CPSIG_API
	#endif
#else
	#if defined (_MSC_VER)
		#define CPSIG_API __declspec(dllimport)
	#elif defined (__GNUC__)
		#define CPSIG_API 
	#else
		#define CPSIG_API 
	#endif
#endif

extern "C" {

	/**
	* @brief Returns the CPU error message for the current thread.
	*/
	CPSIG_API const char* cpsig_last_error_message() noexcept;

	/** @defgroup transform_path_functions Transform path functions
	* @{
	*/

	/**
	* @brief Applies time-augmentation and/or the lead-lag transformation to a batch of paths.
	*
	*
	* @param data_in Pointer to input path data (row-major), size = `batch_size * length * dimension`.
	* @param data_out Pointer to output buffer (row-major, preallocated), size = `batch_size * transformed_length * transformed_dimension`, where
	*					`transformed_length = lead_lag ? length * 2 - 1 : length` and `transformed_dimension = (lead_lag ? 2 : 1) * dimension + (time_aug ? 1 : 0)`.
	* @param batch_size Batch size of the paths.
	* @param dimension Dimension of the paths.
	* @param length Length of the paths.
	* @param time_aug Whether to add time augmentation (default = false).
	* @param lead_lag Whether to apply the lead-lag transform (default = false).
	* @param end_time End time for time augmentation (default = 1.0).
	* @param n_jobs Number of threads to run in parallel. If n_jobs = 1, the computation is run serially. If set to -1, all 
	*				available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example 
	*				if n_jobs = -2, all threads but one are used (default = 1).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int transform_path_f(const float* data_in, float* data_out, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug = false, bool lead_lag = false, float end_time = 1., int n_jobs = 1) noexcept;
	/** @copydoc transform_path_f */
	[[nodiscard]] CPSIG_API int transform_path_d(const double* data_in, double* data_out, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug = false, bool lead_lag = false, double end_time = 1., int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup transform_path_backprop_functions Transform path backprop functions
	* @{
	*/

	/**
	* @brief Backpropagation through the transform_path function.
	*
	*
	* @param derivs Pointer to derivatives with respect to transformed path (row-major), size = `batch_size * transformed_length * transformed_dimension`, where
	*					`transformed_length = lead_lag ? length * 2 - 1 : length` and `transformed_dimension = (lead_lag ? 2 : 1) * dimension + (time_aug ? 1 : 0)`.
	* @param data_out Pointer to output buffer (row-major, preallocated), size = `batch_size * length * dimension`.
	* @param batch_size Batch size of the paths.
	* @param dimension Dimension of the original (pre-transformation) paths.
	* @param length Length of the original (pre-transformation) paths.
	* @param time_aug Whether time augmentation was applied (default = false).
	* @param lead_lag Whether the lead-lag transform was applied (default = false).
	* @param end_time End time for time augmentation (default = 1.0).
	* @param n_jobs Number of threads to run in parallel. If n_jobs = 1, the computation is run serially. If set to -1, all 
	*				available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example 
	*				if n_jobs = -2, all threads but one are used (default = 1).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int transform_path_backprop_f(const float* derivs, float* data_out, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug = false, bool lead_lag = false, float end_time = 1., int n_jobs = 1) noexcept;
	/** @copydoc transform_path_backprop_f */
	[[nodiscard]] CPSIG_API int transform_path_backprop_d(const double* derivs, double* data_out, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug = false, bool lead_lag = false, double end_time = 1., int n_jobs = 1) noexcept;
	/** @} */

	/**
	* @brief Returns the length of a truncated signature.
	*
	*
	* @param dimension Dimension of the underlying path.
	* @param degree Truncation degree of the signature.
	* @return Length of a truncated signature. A returned value of 0 indicates integer overflow.
	*/
	CPSIG_API uint64_t sig_length(uint64_t dimension, uint64_t degree) noexcept;

	/** @defgroup sig_combine_functions Sig combine functions
	* @{
	*/

	/**
	* @brief Combines pairs of truncated signatures of the same degree and dimension.
	*
	*
	* @param sig1 Pointer to the batch of first truncated signatures (row-major), size = `batch_size * sig_length(dimension, degree)`.
	* @param sig2 Pointer to the batch of second truncated signatures (row-major), size = `batch_size * sig_length(dimension, degree)`.
	*					Must have the same batch size, degree and dimension as the first.
	* @param out Pointer to the output buffer (row-major, preallocated), size = `batch_size * sig_length(dimension, degree)`.
	* @param batch_size Batch size of sig1 and sig2.
	* @param dimension Dimension of the underlying paths.
	* @param degree Truncation degree of the signatures.
	* @param n_jobs Number of threads to run in parallel. If n_jobs = 1, the computation is run serially. If set to -1, all 
	*				available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example 
	*				if n_jobs = -2, all threads but one are used (default = 1).
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int sig_combine_f(const float* sig1, const float* sig2, float* out, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool scalar_term = true, int n_jobs = 1) noexcept;
	/** @copydoc sig_combine_f */
	[[nodiscard]] CPSIG_API int sig_combine_d(const double* sig1, const double* sig2, double* out, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool scalar_term = true, int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup sig_combine_backprop_functions Sig combine backprop functions
	* @{
	*/

	/**
	* @brief Backpropagation through the sig_combine function.
	*
	*
	* @param sig_combined_derivs Pointer to the derivatives with respect to the combined signatures (row-major), size = `batch_size * sig_length(dimension, degree)`.
	* @param sig1_deriv Pointer to the output buffer for the derivatives with respect to sig1 (row-major, preallocated), size = `batch_size * sig_length(dimension, degree)`.
	* @param sig2_deriv Pointer to the output buffer for the derivatives with respect to sig2 (row-major, preallocated), size = `batch_size * sig_length(dimension, degree)`.
	* @param sig1 Pointer to the batch of first truncated signatures (row-major, precomputed), size = `batch_size * sig_length(dimension, degree)`.
	* @param sig2 Pointer to the batch of second truncated signatures (row-major, precomputed), size = `batch_size * sig_length(dimension, degree)`. Must have the same batch size, degree and dimension as sig1.
	* @param batch_size Batch size of the signatures.
	* @param dimension Dimension of the underlying paths.
	* @param degree Truncation degree of the signatures.
	* @param n_jobs Number of threads to run in parallel. If n_jobs = 1, the computation is run serially. If set to -1, all 
	*				available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example 
	*				if n_jobs = -2, all threads but one are used (default = 1).
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int sig_combine_backprop_f(const float* sig_combined_derivs, float* sig1_deriv, float* sig2_deriv, const float* sig1, const float* sig2, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool scalar_term = true, int n_jobs = 1) noexcept;
	/** @copydoc sig_combine_backprop_f */
	[[nodiscard]] CPSIG_API int sig_combine_backprop_d(const double* sig_combined_derivs, double* sig1_deriv, double* sig2_deriv, const double* sig1, const double* sig2, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool scalar_term = true, int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup linear_sig_functions Linear sig functions
	* @{
	*/
	/**
	* @brief Computes the signature of each straight-line displacement.
	* @param displacement Row-major segment displacements, size batch_size * dimension.
	* @param out Preallocated signatures, size batch_size * (sig_length(dimension, degree) - !scalar_term), using the transformed dimension.
	* @param batch_size Number of independent batch items.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param degree Truncation degree.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int linear_sig_f(const float* displacement, float* out, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool scalar_term = true, int n_jobs = 1) noexcept;
	/** @copydoc linear_sig_f */
	[[nodiscard]] CPSIG_API int linear_sig_d(const double* displacement, double* out, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool scalar_term = true, int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup sig_join_functions Sig join functions
	* @{
	*/
	/**
	* @brief Appends or prepends a straight-line segment to each signature.
	* @param sig Input signature buffer, size batch_size * (sig_length(dimension, degree) - !scalar_term).
	* @param displacement Row-major segment displacements, size batch_size * dimension.
	* @param out Preallocated signatures, size batch_size * (sig_length(dimension, degree) - !scalar_term), using the transformed dimension.
	* @param batch_size Number of independent batch items.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param degree Truncation degree.
	* @param prepend Whether to prepend the segment; false appends it.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int sig_join_f(const float* sig, const float* displacement, float* out, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool prepend = false, bool scalar_term = true, int n_jobs = 1) noexcept;
	/** @copydoc sig_join_f */
	[[nodiscard]] CPSIG_API int sig_join_d(const double* sig, const double* displacement, double* out, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool prepend = false, bool scalar_term = true, int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup sig_join_backprop_functions Sig join backprop functions
	* @{
	*/
	/**
	* @brief Backpropagates through sig_join to signatures and displacements.
	* @param d_out Input cotangents, with the same layout as the forward output.
	* @param d_sig Preallocated gradient buffer, size batch_size * (sig_length(dimension, degree) - !scalar_term).
	* @param d_displacement Preallocated displacement gradients, size batch_size * dimension.
	* @param sig Input signature buffer, size batch_size * (sig_length(dimension, degree) - !scalar_term).
	* @param displacement Row-major segment displacements, size batch_size * dimension.
	* @param batch_size Number of independent batch items.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param degree Truncation degree.
	* @param prepend Whether to prepend the segment; false appends it.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int sig_join_backprop_f(const float* d_out, float* d_sig, float* d_displacement, const float* sig, const float* displacement, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool prepend = false, bool scalar_term = true, int n_jobs = 1) noexcept;
	/** @copydoc sig_join_backprop_f */
	[[nodiscard]] CPSIG_API int sig_join_backprop_d(const double* d_out, double* d_sig, double* d_displacement, const double* sig, const double* displacement, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool prepend = false, bool scalar_term = true, int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup sig_coef_functions Signature coefficient functions
	* @{
	*/

	/**
	* @brief For a batch of paths of type float, computes coefficients of their signatures.
	*
	*
	* @param path Pointer to path data (row-major), size = `batch_size * length * dimension`.
	* @param out Pointer to output buffer (preallocated), size = `batch_size * (prefixes ? sum(max(degrees[i], 1)) : num_multi_idx)`.
	* @param multi_idx Pointer to flattened array of multi indices, size = `sum(degrees[i])`.
	* @param num_multi_idx Number of multi indices.
	* @param degrees Pointer to array of degrees of the multi indices, size = `num_multi_idx`.
	* @param batch_size Batch size.
	* @param dimension Dimension of the path.
	* @param length Length of the path.
	* @param time_aug Whether to add time augmentation (default = false).
	* @param lead_lag Whether to apply lead-lag transform (default = false).
	* @param end_time End time for time augmentation (default = 1.0).
	* @param prefixes If `true`, will additionally return coefficients for all prefixes of words (default = false).
	* @param n_jobs Number of threads to run in parallel. If n_jobs = 1, the computation is run serially. If set to -1, all 
	*				available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example 
	*				if n_jobs = -2, all threads but one are used (default = 1).
	* @param method Coefficient algorithm: 0 for Horner, 1 for prefix-suffix (default).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int sig_coef_f(const float* path, float* out, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug = false, bool lead_lag = false, float end_time = 1., bool prefixes = false, int n_jobs = 1, int method = 1) noexcept;
	/** @copydoc sig_coef_f */
	[[nodiscard]] CPSIG_API int sig_coef_d(const double* path, double* out, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug = false, bool lead_lag = false, double end_time = 1., bool prefixes = false, int n_jobs = 1, int method = 1) noexcept;
	/** @} */

	/** @defgroup sig_coef_backprop_functions Signature coefficient backprop functions
	* @{
	*/

	/**
	* @brief Backpropagation through the sig_coef functions
	*
	*
	* @param path Pointer to path data (row-major), size = `batch_size * length * dimension`.
	* @param out Pointer to output buffer (preallocated), size = `batch_size * length * dimension`.
	* @param coefs Prefix coefficients from `sig_coef` with `prefixes=true`. The prefix-suffix method accepts nullptr for one derivative per complete word.
	* @param derivs One derivative per prefix coefficient, or one per requested word and path when coefs is nullptr.
	* @param multi_idx Pointer to flattened array of multi indices, size = `sum(degrees[i])`.
	* @param num_multi_idx Number of multi indices.
	* @param degrees Pointer to array of degrees of the multi indices, size = `num_multi_idx`.
	* @param batch_size Batch size.
	* @param dimension Dimension of the path.
	* @param length Length of the path.
	* @param time_aug Whether time augmentation was applied (default = false).
	* @param lead_lag Whether the lead-lag transform was applied (default = false).
	* @param end_time End time for time augmentation (default = 1.0).
	* @param n_jobs Number of threads to run in parallel. If n_jobs = 1, the computation is run serially. If set to -1, all 
	*				available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example 
	*				if n_jobs = -2, all threads but one are used (default = 1).
	* @param method Coefficient algorithm: 0 for Horner, 1 for prefix-suffix (default).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int sig_coef_backprop_f(const float* path, float* out, const float* coefs, const float* derivs, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug = false, bool lead_lag = false, float end_time = 1., int n_jobs = 1, int method = 1) noexcept;
	/** @copydoc sig_coef_backprop_f */
	[[nodiscard]] CPSIG_API int sig_coef_backprop_d(const double* path, double* out, const double* coefs, const double* derivs, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug = false, bool lead_lag = false, double end_time = 1., int n_jobs = 1, int method = 1) noexcept;
	/** @} */

	/** @defgroup signature_functions Signature functions
	* @{
	*/

	/**
	* @brief Computes the signatures of a batch of paths.
	* @param path Pointer to path batch data (row-major), size = `batch_size * length * dimension`.
	* @param out Pointer to output buffer (row-major, preallocated), size = `batch_size * sig_length(dimension, degree)`.
	* @param batch_size Batch size of the paths.
	* @param dimension Dimension of the path.
	* @param length Length of the path.
	* @param degree Truncation degree of the signature.
	* @param time_aug Whether to add time augmentation (default = false).
	* @param lead_lag Whether to apply lead-lag transform (default = false).
	* @param end_time End time for time augmentation (default = 1.0).
	* @param n_jobs Number of threads to run in parallel. If n_jobs = 1, the computation is run serially. If set to -1, all 
	*				available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example 
	*				if n_jobs = -2, all threads but one are used (default = 1).
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @param correction Optional segment corrections, with levels 2 through m concatenated in word order over original path channels. Null means no correction; incompatible with lead_lag.
	* @param correction_len Number of coefficients per correction row.
	* @param correction_batch_stride Stride between correction batch items, in elements; zero broadcasts.
	* @param correction_segment_stride Stride between correction segments, in elements; zero broadcasts.
	* @param method 0 for standard evaluation, 1 for prefix-suffix, or 2 for automatic selection.
	* @param ps_split With `method=1`, pass a prefix length from 1 to `degree`, or zero to select the split automatically. All other methods require zero.
	* @param stream If true, write one row per segment instead of only the final result, `(lead_lag ? 2 : 1) * (length - 1)` rows for each path.
	*				Row `t` is the result for the first `t + 2` points (default = false).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int signature_f(const float* path, float* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, bool time_aug = false, bool lead_lag = false, float end_time = 1., bool scalar_term = true, int n_jobs = 1, const float* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0, int method = 0, uint64_t ps_split = 0, bool stream = false) noexcept;
	/** @copydoc signature_f */
	[[nodiscard]] CPSIG_API int signature_d(const double* path, double* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, bool time_aug = false, bool lead_lag = false, double end_time = 1., bool scalar_term = true, int n_jobs = 1, const double* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0, int method = 0, uint64_t ps_split = 0, bool stream = false) noexcept;
	/** @} */

	/** @defgroup sig_backprop_functions Signature backprop functions
	* @{
	*/

	/**
	* @brief Backpropagation through the signature_f function.
	*
	* @param path Pointer to path batch data (row-major), size = `batch_size * length * dimension`.
	* @param out Pointer to output buffer (row-major, preallocated), size = `batch_size * length * dimension`.
	* @param sig_derivs Pointer to derivatives with respect to the signatures (row-major), size = `batch_size * sig_length(dimension, degree)`.
	* @param sig Pointer to signatures of the paths (row-major, precomputed), size = `batch_size * sig_length(dimension, degree)`. Prefix-suffix backward uses these final values to reconstruct intermediate states.
	* @param batch_size Batch size of the paths.
	* @param dimension Dimension of the path.
	* @param length Length of the path.
	* @param degree Truncation degree of the signature.
	* @param time_aug Whether time augmentation was applied (default = false).
	* @param lead_lag Whether the lead-lag transform was applied (default = false).
	* @param end_time End time for time augmentation (default = 1.0).
	* @param n_jobs Number of threads to run in parallel. If n_jobs = 1, the computation is run serially. If set to -1, all 
	*				available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example 
	*				if n_jobs = -2, all threads but one are used (default = 1).
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @param correction Optional segment corrections, with levels 2 through m concatenated in word order over original path channels. Null means no correction; incompatible with lead_lag.
	* @param correction_len Number of coefficients per correction row.
	* @param correction_batch_stride Stride between correction batch items, in elements; zero broadcasts.
	* @param correction_segment_stride Stride between correction segments, in elements; zero broadcasts.
	* @param method 0 for standard evaluation, 1 for prefix-suffix, or 2 for automatic selection.
	* @param ps_split With `method=1`, pass a prefix length from 1 to `degree`, or zero to select the split automatically. All other methods require zero.
	* @param stream If true, the signatures and their derivatives hold one row per segment, laid out as `signature` writes them (default = false).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int sig_backprop_f(const float* path, float* out, const float* sig_derivs, const float* sig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, bool time_aug = false, bool lead_lag = false, float end_time = 1., bool scalar_term = true, int n_jobs = 1, const float* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0, int method = 0, uint64_t ps_split = 0, bool stream = false) noexcept;
	/** @copydoc sig_backprop_f */
	[[nodiscard]] CPSIG_API int sig_backprop_d(const double* path, double* out, const double* sig_derivs, const double* sig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, bool time_aug = false, bool lead_lag = false, double end_time = 1., bool scalar_term = true, int n_jobs = 1, const double* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0, int method = 0, uint64_t ps_split = 0, bool stream = false) noexcept;
	/** @} */

	/** @defgroup ew_sig_functions Exponentially weighted signature functions
	* @{
	*/

	/**
	* @brief Computes the exponentially weighted signatures of a batch of paths `X`: the signatures up to time `t` of the
	*		paths `Y` with `dY_u = exp(-(clock_t - clock_u) * decay) dX_u`.
	*
	* @param path Pointer to path batch data (row-major), size = `batch_size * length * dimension`.
	* @param decay Pointer to the diagonal blocks of the decay matrix (row-major), size = `(d / b) * b * b`, or `batch_size` times that with `batch_decay`.
	* @param clock Pointer to the clock at every point, size = `length`, or `batch_size * length` with `batch_clock`.
	*				If null, the clock is uniform on `[0, end_time]`.
	* @param out Pointer to output buffer (row-major, preallocated), size = `batch_size * sig_length(d, degree)`, with
	*				`length - 1` signatures per path with `stream`.
	* @param batch_size Batch size of the paths.
	* @param dimension Dimension of the paths.
	* @param length Length of the paths.
	* @param degree Truncation degree of the signature, at most 16.
	* @param block_size Size `b` of the diagonal blocks of the decay. Must divide `d = dimension + (time_aug ? 1 : 0)`.
	* @param batch_decay Whether every path has its own decay.
	* @param batch_clock Whether every path has its own clock.
	* @param dyadic_order Each segment is split into `2^dyadic_order` pieces on which the reweighted path is taken to be linear.
	* @param time_aug Whether to add time augmentation (default = false).
	* @param end_time End time for time augmentation and for the uniform clock (default = 1.0).
	* @param scalar_term Whether the signatures include the leading 1 (default = true).
	* @param n_jobs Number of threads to run in parallel. If n_jobs = 1, the computation is run serially. If set to -1, all
	*				available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example
	*				if n_jobs = -2, all threads but one are used (default = 1).
	* @param stream Whether there is one signature per segment of the path instead of one per path (default = false).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int ew_sig_f(const float* path, const float* decay, const float* clock, float* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug = false, float end_time = 1., bool scalar_term = true, bool stream = false, int n_jobs = 1) noexcept;
	/** @copydoc ew_sig_f */
	[[nodiscard]] CPSIG_API int ew_sig_d(const double* path, const double* decay, const double* clock, double* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug = false, double end_time = 1., bool scalar_term = true, bool stream = false, int n_jobs = 1) noexcept;

	/**
	* @brief Backpropagation through the ew_sig_f function.
	*
	* @param path Pointer to path batch data (row-major), size = `batch_size * length * dimension`.
	* @param decay Pointer to the diagonal blocks of the decay matrix, as in ew_sig_f.
	* @param clock Pointer to the clock, as in ew_sig_f. May be null.
	* @param path_out Pointer to the derivatives with respect to the paths (preallocated), of the size of `path`.
	* @param decay_out Pointer to the derivatives with respect to the decay (preallocated), of the size of `decay`.
	* @param clock_out Pointer to the derivatives with respect to the clock (preallocated), of the size of `clock`. Unused if `clock` is null.
	* @param sig_derivs Pointer to the derivatives with respect to the signatures, of the size of the output of ew_sig_f.
	* @param sig Pointer to the output of ew_sig_f. Only read with `stream`.
	* @param batch_size Batch size of the paths.
	* @param dimension Dimension of the paths.
	* @param length Length of the paths.
	* @param degree Truncation degree of the signature, at most 16.
	* @param block_size Size `b` of the diagonal blocks of the decay. Must divide `d = dimension + (time_aug ? 1 : 0)`.
	* @param batch_decay Whether every path has its own decay.
	* @param batch_clock Whether every path has its own clock.
	* @param dyadic_order Each segment is split into `2^dyadic_order` pieces on which the reweighted path is taken to be linear.
	* @param time_aug Whether to add time augmentation (default = false).
	* @param end_time End time for time augmentation and for the uniform clock (default = 1.0).
	* @param scalar_term Whether the signatures include the leading 1 (default = true).
	* @param n_jobs Number of threads to run in parallel. If n_jobs = 1, the computation is run serially. If set to -1, all
	*				available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example
	*				if n_jobs = -2, all threads but one are used (default = 1).
	* @param stream Whether there is one signature per segment of the path instead of one per path (default = false).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int ew_sig_backprop_f(const float* path, const float* decay, const float* clock, float* path_out, float* decay_out, float* clock_out, const float* sig_derivs, const float* sig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug = false, float end_time = 1., bool scalar_term = true, bool stream = false, int n_jobs = 1) noexcept;
	/** @copydoc ew_sig_backprop_f */
	[[nodiscard]] CPSIG_API int ew_sig_backprop_d(const double* path, const double* decay, const double* clock, double* path_out, double* decay_out, double* clock_out, const double* sig_derivs, const double* sig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug = false, double end_time = 1., bool scalar_term = true, bool stream = false, int n_jobs = 1) noexcept;
	/** @} */

	/**
	* @brief Returns the length of a truncated log signature.
	*
	*
	* @param dimension Dimension of the underlying path.
	* @param degree Truncation degree of the log signature.
	* @return Length of a truncated log signature. A returned value of 0 indicates integer overflow or invalid parameters (dimension == 0 or degree == 0).
	*/
	CPSIG_API uint64_t log_sig_length(uint64_t dimension, uint64_t degree) noexcept;

	/**
	* @brief Sets the cache directory to use in ``prepare_log_sig`` when ``use_disk=true``.
	If the cache directory is unset, a default directory will be used. This function is not thread safe.
	*
	*
	* @param dir Cache directory
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int set_cache_dir(const char* dir) noexcept;

	/**
	* @brief Prepares for log signature calculations. This function is not thread safe.
	*
	*
	* @param dimension Dimension of the underlying path.
	* @param degree Truncation degree of the log signature.
	* @param method Method to use for log signature calculation. Please see Python documentation for details.
	* @param use_disk If ``false``, will cache prepared objects in memory only.
        If ``true``, will also save these objects in a cache directory to be
        re-used for future runs.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int prepare_log_sig(uint64_t dimension, uint64_t degree, int method, bool use_disk = false) noexcept;

	/**
	* @brief Clear the log signature cache generated by `prepare_log_sig`. This function is not thread safe.
	* 
	* @param use_disk If ``false``, will clear the cache from memory only.
        If ``true``, will also clear the cache directory.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int clear_cache(bool use_disk = false) noexcept;

	/** @brief Release all in-memory cpsig caches. Idempotent; cache-backed computations require preparation again. */
	CPSIG_API void cpsig_shutdown() noexcept;

	/** @defgroup sig_to_log_sig_functions Sig to log sig functions
	* @{
	*/

	/**
	* @brief Converts a batch of signatures to log signatures using the specified method.
	* @param sig Pointer to batch of signatures (row-major), size = `batch_size * sig_length(dimension, degree)`.
	* @param out Pointer to output buffer (preallocated), size = `batch_size * (method ? log_sig_length(dimension, degree) : sig_length(dimension, degree))`.
	* @param batch_size Batch size.
	* @param dimension Dimension of the paths.
	* @param degree Truncation degree of the (log) signatures.
	* @param time_aug Whether time augmentation was used for the signature computations (default = false).
	* @param lead_lag Whether the lead-lag transform was used for the signature computations (default = false).
	* @param method The method to use for the log calculation (`0`, `1` or `2`). Please see the Python documentation for details.
	* @param n_jobs Number of threads to run in parallel. If n_jobs = 1, the computation is run serially. If set to -1, all 
	*				available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example 
	*				if n_jobs = -2, all threads but one are used (default = 1).
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int sig_to_log_sig_f(const float* sig, float* out, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool time_aug = false, bool lead_lag = false, int method = 0, bool scalar_term = true, int n_jobs = 1) noexcept;
	/** @copydoc sig_to_log_sig_f */
	[[nodiscard]] CPSIG_API int sig_to_log_sig_d(const double* sig, double* out, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool time_aug = false, bool lead_lag = false, int method = 0, bool scalar_term = true, int n_jobs = 1) noexcept;
	/** @} */

	
	/** @defgroup sig_to_log_sig_backprop_functions Sig to log sig backprop functions
	* @{
	*/

	/**
	* @brief Backpropagates derivatives through the `sig_to_log_sig_f` function.
	* @param sig Pointer to batch of signatures (row-major), size = `batch_size * sig_length(dimension, degree)`.
	* @param out Pointer to output buffer (preallocated), size = `batch_size * sig_length(dimension, degree)`.
	* @param log_sig_derivs Pointer to derivatives with respect to the log signature, size = `batch_size * (method ? log_sig_length(dimension, degree) : sig_length(dimension, degree))`.
	* @param batch_size Batch size.
	* @param dimension Dimension of the paths.
	* @param degree Truncation degree of the (log) signatures.
	* @param time_aug Whether time augmentation was used for the signature computations (default = false).
	* @param lead_lag Whether the lead-lag transform was used for the signature computations (default = false).
	* @param method The method used for the log calculation (`0`, `1` or `2`). Please see the Python documentation for details.
	* @param n_jobs Number of threads to run in parallel. If n_jobs = 1, the computation is run serially. If set to -1, all
	*				available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example
	*				if n_jobs = -2, all threads but one are used (default = 1).
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int sig_to_log_sig_backprop_f(const float* sig, float* out, const float* log_sig_derivs, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool time_aug, bool lead_lag, int method, bool scalar_term = true, int n_jobs = 1) noexcept;
	/** @copydoc sig_to_log_sig_backprop_f */
	[[nodiscard]] CPSIG_API int sig_to_log_sig_backprop_d(const double* sig, double* out, const double* log_sig_derivs, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool time_aug, bool lead_lag, int method, bool scalar_term = true, int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup log_sig_combine_functions Log sig combine functions
	* @{
	*/

	/**
	* @brief Combines two Lyndon-basis log signatures. Prepare method 3 first.
	* @param log_sig1 Input log signatures, size batch_size * log_sig_length(dimension, degree).
	* @param log_sig2 Input log signatures, size batch_size * log_sig_length(dimension, degree).
	* @param out Preallocated Lyndon-basis logarithms, size batch_size * log_sig_length(dimension, degree).
	* @param batch_size Number of independent batch items.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param degree Truncation degree.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int log_sig_combine_f(const float* log_sig1, const float* log_sig2, float* out,
		uint64_t batch_size, uint64_t dimension, uint64_t degree, int n_jobs = 1) noexcept;
	/** @copydoc log_sig_combine_f */
	[[nodiscard]] CPSIG_API int log_sig_combine_d(const double* log_sig1, const double* log_sig2, double* out,
		uint64_t batch_size, uint64_t dimension, uint64_t degree, int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup log_sig_combine_backprop_functions Log sig combine backprop functions
	* @{
	*/

	/**
	* @brief Backpropagates through log_sig_combine. Prepare method 3 first.
	* @param d_out Input cotangents, with the same layout as the forward output.
	* @param d_ls1 Preallocated log-signature gradients, size batch_size * log_sig_length(dimension, degree).
	* @param d_ls2 Preallocated log-signature gradients, size batch_size * log_sig_length(dimension, degree).
	* @param ls1 Input log signatures, size batch_size * log_sig_length(dimension, degree).
	* @param ls2 Input log signatures, size batch_size * log_sig_length(dimension, degree).
	* @param batch_size Number of independent batch items.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param degree Truncation degree.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int log_sig_combine_backprop_f(const float* d_out, float* d_ls1, float* d_ls2,
		const float* ls1, const float* ls2, uint64_t batch_size, uint64_t dimension, uint64_t degree, int n_jobs = 1) noexcept;
	/** @copydoc log_sig_combine_backprop_f */
	[[nodiscard]] CPSIG_API int log_sig_combine_backprop_d(const double* d_out, double* d_ls1, double* d_ls2,
		const double* ls1, const double* ls2, uint64_t batch_size, uint64_t dimension, uint64_t degree, int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup log_sig_join_functions Log sig join functions
	* @{
	*/
	/**
	* @brief Appends a straight-line segment to a Lyndon-basis log signature. Prepare method 3 first.
	* @param log_sig Input log signatures, size batch_size * log_sig_length(dimension, degree).
	* @param displacement Row-major segment displacements, size batch_size * dimension.
	* @param out Preallocated Lyndon-basis logarithms, size batch_size * log_sig_length(dimension, degree).
	* @param batch_size Number of independent batch items.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param degree Truncation degree.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int log_sig_join_f(const float* log_sig, const float* displacement, float* out, uint64_t batch_size, uint64_t dimension, uint64_t degree, int n_jobs = 1) noexcept;
	/** @copydoc log_sig_join_f */
	[[nodiscard]] CPSIG_API int log_sig_join_d(const double* log_sig, const double* displacement, double* out, uint64_t batch_size, uint64_t dimension, uint64_t degree, int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup log_sig_join_backprop_functions Log sig join backprop functions
	* @{
	*/
	/**
	* @brief Backpropagates through log_sig_join. Prepare method 3 first.
	* @param d_out Input cotangents, with the same layout as the forward output.
	* @param d_logsig Preallocated log-signature gradients, size batch_size * log_sig_length(dimension, degree).
	* @param d_displacement Preallocated displacement gradients, size batch_size * dimension.
	* @param log_sig Input log signatures, size batch_size * log_sig_length(dimension, degree).
	* @param displacement Row-major segment displacements, size batch_size * dimension.
	* @param batch_size Number of independent batch items.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param degree Truncation degree.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int log_sig_join_backprop_f(const float* d_out, float* d_logsig, float* d_displacement, const float* log_sig, const float* displacement, uint64_t batch_size, uint64_t dimension, uint64_t degree, int n_jobs = 1) noexcept;
	/** @copydoc log_sig_join_backprop_f */
	[[nodiscard]] CPSIG_API int log_sig_join_backprop_d(const double* d_out, double* d_logsig, double* d_displacement, const double* log_sig, const double* displacement, uint64_t batch_size, uint64_t dimension, uint64_t degree, int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup log_sig_from_path_functions Log-signature from path functions
	* @{
	*/
	/**
	* @brief Computes Lyndon-basis log signatures directly from paths. Prepare method 3 first.
	* @param path Row-major input paths, size batch_size * length * dimension.
	* @param out Preallocated Lyndon-basis logarithms, size batch_size * log_sig_length(dimension, degree).
	* @param batch_size Number of independent batch items.
	* @param length Number of points in each input path.
	* @param dimension Dimension of the input path before transformations requested by this call.
	* @param degree Truncation degree.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @param stream If true, write one row per segment instead of only the final result, `length - 1` rows for each path.
	*				Row `t` is the result for the first `t + 2` points (default = false).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int log_sig_from_path_f(const float* path, float* out,
		uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t degree, int n_jobs = 1, bool stream = false) noexcept;
	/** @copydoc log_sig_from_path_f */
	[[nodiscard]] CPSIG_API int log_sig_from_path_d(const double* path, double* out,
		uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t degree, int n_jobs = 1, bool stream = false) noexcept;

	/**
	* @brief Backpropagates through direct BCH path computation. Prepare method 3 first.
	* @param d_out Input cotangents, with the same layout as the forward output.
	* @param d_path Preallocated path gradients, size batch_size * length * dimension.
	* @param path Row-major input paths, size batch_size * length * dimension.
	* @param batch_size Number of independent batch items.
	* @param length Number of points in each input path.
	* @param dimension Dimension of the input path before transformations requested by this call.
	* @param degree Truncation degree.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @param stream If true, the derivatives hold one row per segment, laid out as `log_sig_from_path` writes them (default = false).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int log_sig_from_path_backprop_f(const float* d_out, float* d_path, const float* path,
		uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t degree, int n_jobs = 1, bool stream = false) noexcept;
	/** @copydoc log_sig_from_path_backprop_f */
	[[nodiscard]] CPSIG_API int log_sig_from_path_backprop_d(const double* d_out, double* d_path, const double* path,
		uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t degree, int n_jobs = 1, bool stream = false) noexcept;
	/** @} */

	/** @defgroup logsig_to_sig_functions Log-signature to signature (tensor exponential) functions
	* @{
	*/

	/**
	* @brief Converts log signatures to signatures. Prepare the selected method first, except method 0.
	* @param log_sig Input log signatures; per item, method 0 uses sig_length(d, degree) - !scalar_term entries and methods 1 or 2 use log_sig_length(d, degree), where d is the effective dimension.
	* @param out Preallocated signatures, size batch_size * (sig_length(dimension, degree) - !scalar_term), using the transformed dimension.
	* @param batch_size Number of independent batch items.
	* @param dimension Original path dimension; the effective dimension is d = (lead_lag ? 2 * dimension : dimension) + time_aug.
	* @param degree Truncation degree.
	* @param time_aug Whether to include time augmentation.
	* @param lead_lag Whether to include the lead-lag transform.
	* @param method Log-signature coordinates: 0 expanded, 1 Lyndon-word, 2 Lyndon-basis.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int logsig_to_sig_f(const float* log_sig, float* out,
		uint64_t batch_size, uint64_t dimension, uint64_t degree,
		bool time_aug = false, bool lead_lag = false, int method = 0, bool scalar_term = true, int n_jobs = 1) noexcept;
	/** @copydoc logsig_to_sig_f */
	[[nodiscard]] CPSIG_API int logsig_to_sig_d(const double* log_sig, double* out,
		uint64_t batch_size, uint64_t dimension, uint64_t degree,
		bool time_aug = false, bool lead_lag = false, int method = 0, bool scalar_term = true, int n_jobs = 1) noexcept;

	/**
	* @brief Backpropagates through logsig_to_sig with respect to the log signature.
	* @param log_sig Input log signatures; per item, method 0 uses sig_length(d, degree) - !scalar_term entries and methods 1 or 2 use log_sig_length(d, degree), where d is the effective dimension.
	* @param out Preallocated gradients, with the same layout as log_sig.
	* @param sig_derivs Output cotangents, size batch_size * (sig_length(d, degree) - !scalar_term).
	* @param batch_size Number of independent batch items.
	* @param dimension Original path dimension; the effective dimension is d = (lead_lag ? 2 * dimension : dimension) + time_aug.
	* @param degree Truncation degree.
	* @param time_aug Whether to include time augmentation.
	* @param lead_lag Whether to include the lead-lag transform.
	* @param method Log-signature coordinates: 0 expanded, 1 Lyndon-word, 2 Lyndon-basis.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int logsig_to_sig_backprop_f(const float* log_sig, float* out, const float* sig_derivs,
		uint64_t batch_size, uint64_t dimension, uint64_t degree,
		bool time_aug = false, bool lead_lag = false, int method = 0, bool scalar_term = true, int n_jobs = 1) noexcept;
	/** @copydoc logsig_to_sig_backprop_f */
	[[nodiscard]] CPSIG_API int logsig_to_sig_backprop_d(const double* log_sig, double* out, const double* sig_derivs,
		uint64_t batch_size, uint64_t dimension, uint64_t degree,
		bool time_aug = false, bool lead_lag = false, int method = 0, bool scalar_term = true, int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup sig_kernel_functions Signature kernel functions
	* @{
	*/

	/**
	* @brief Computes signature kernels of a batch of paths from their gram matrices.
	*
	* @param gram Pointer to batch gram matrix data (row-major), size = `batch_size * (length1 - 1) * (length2 - 1)`.
	* @param out Pointer to output buffer (row-major, preallocated), size = `batch_size * (return_grid ? (((length1 - 1) << dyadic_order_1) + 1) * (((length2 - 1) << dyadic_order_2) + 1) : 1)`.
	* @param batch_size Batch size of the paths.
	* @param dimension Dimension of the path.
	* @param length1 Length of the first path.
	* @param length2 Length of the second path.
	* @param dyadic_order_1 Dyadic refinement for the first path.
	* @param dyadic_order_2 Dyadic refinement for the second path.
	* @param return_grid Whether to return the entire PDE grid (default = false).
	* @param n_jobs Number of threads to run in parallel. If n_jobs = 1, the computation is run serially. If set to -1, all
	*				available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example
	*				if n_jobs = -2, all threads but one are used (default = 1).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int sig_kernel_f(const float* gram, float* out, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid = false, int n_jobs = 1) noexcept;
	/** @copydoc sig_kernel_f */
	[[nodiscard]] CPSIG_API int sig_kernel_d(const double* gram, double* out, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid = false, int n_jobs = 1) noexcept;

	/**
	* @brief Computes paired or Gram-matrix signature kernels directly from paths for built-in static kernels.
	*
	* @param path1 Pointer to first batch of paths (row-major), size = `batch1 * length1 * dimension`.
	* @param path2 Pointer to second batch of paths (row-major), size = `batch2 * length2 * dimension`.
	* @param out Pointer to output buffer: size `batch1` if `!is_gram`, or `batch1 * batch2` if `is_gram`.
	* @param batch1 Batch size of `path1`.
	* @param batch2 Batch size of `path2`.
	* @param is_gram If true, computes all-pairs Gram matrix `(batch1, batch2)`; otherwise paired `(batch1,)`.
	* @param symmetric If true (only valid when `is_gram`), exploits `path1 == path2` symmetry.
	* @param dimension Dimension of the paths.
	* @param length1 Length of `path1`.
	* @param length2 Length of `path2`.
	* @param dyadic_order_1 Dyadic refinement for `path1`.
	* @param dyadic_order_2 Dyadic refinement for `path2`.
	* @param kernel_type Built-in static kernel id: 0 = linear/scaled-linear (`kernel_param = scale^2`), 1 = RBF (`kernel_param = 1/sigma`).
	* @param kernel_param Scalar parameter for the static kernel.
	* @param n_jobs Number of threads (1 = serial, -1 = all available).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int sig_kernel_paths_f(const float* path1, const float* path2, float* out, uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, int kernel_type, float kernel_param, int n_jobs = 1) noexcept;
	/** @copydoc sig_kernel_paths_f */
	[[nodiscard]] CPSIG_API int sig_kernel_paths_d(const double* path1, const double* path2, double* out, uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, int kernel_type, double kernel_param, int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup polynomial_sig_kernel_functions Polynomial signature kernel functions
	* @{
	*/

	/**
	* @brief Computes monomial polynomial approximations from increment gram matrices.
	*
	* @param gram Pointer to batch gram matrix data (row-major), size = `batch_size * (length1 - 1) * (length2 - 1)`.
	* @param out Pointer to output buffer (row-major, preallocated), size = `batch_size * (return_grid ? length1 * length2 : 1)`.
	* @param state Optional output buffer for incoming tile coefficients, size = `batch_size * 2 * (length1 - 1) * (length2 - 1) * (order + 1)`.
	* @param batch_size Batch size of the path pairs.
	* @param dimension Dimension of the original paths.
	* @param length1 Length of the first paths.
	* @param length2 Length of the second paths.
	* @param order Highest retained polynomial degree, between 2 and 64.
	* @param return_grid Whether to return values at all original path vertices.
	* @param n_jobs Number of threads used across independent batch pairs.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int sig_kernel_poly_f(const float* gram, float* out, float* state, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t order, bool return_grid = false, int n_jobs = 1) noexcept;
	/** @copydoc sig_kernel_poly_f */
	[[nodiscard]] CPSIG_API int sig_kernel_poly_d(const double* gram, double* out, double* state, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t order, bool return_grid = false, int n_jobs = 1) noexcept;
	/** @brief Backpropagates through sig_kernel_poly_f with respect to gram.
	* @param gram Input increment Gram matrices, size batch_size * (length1 - 1) * (length2 - 1).
	* @param gram_derivs Preallocated gradients with the same shape as gram.
	* @param output_derivs Output cotangents, with the same shape as the forward result.
	* @param state Forward cell coefficients, size 2 * batch_size * (length1 - 1) * (length2 - 1) * (order + 1).
	* @param batch_size Number of independent batch items.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param length1 Number of points in the first path.
	* @param length2 Number of points in the second path.
	* @param order Polynomial approximation degree, from 2 through 64.
	* @param return_grid Whether output cotangents include all original path vertices.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int sig_kernel_poly_backprop_f(const float* gram, float* gram_derivs, const float* output_derivs, const float* state, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t order, bool return_grid = false, int n_jobs = 1) noexcept;
	/** @copydoc sig_kernel_poly_backprop_f */
	[[nodiscard]] CPSIG_API int sig_kernel_poly_backprop_d(const double* gram, double* gram_derivs, const double* output_derivs, const double* state, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t order, bool return_grid = false, int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup branched_sig_kernel_polynomial_functions Infinite-depth branched kernel functions
	* @{
	*/

	/**
	* @brief Fits the scale that bounds the infinite-depth branched kernel of each path, on the CPU.
	*
	* The scale a in (0, 1] is the largest for which the prefix self-kernels of the path scaled by a do not exceed 4 - 3a^2.
	*
	* @param gram Self-increment matrices of the unscaled paths, size = `batch * segments * segments`.
	* @param fit Output, size = `batch * 2`: the scale and the index of the active prefix.
	* @param batch Number of paths.
	* @param segments Number of segments per path.
	* @param n_jobs Number of threads to run in parallel, as in branched_sig_kernel_f.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_sig_kernel_polynomial_scale_f(const float* gram, float* fit, uint64_t batch, uint64_t segments, int n_jobs = 1) noexcept;
	/** @copydoc branched_sig_kernel_polynomial_scale_f */
	[[nodiscard]] CPSIG_API int branched_sig_kernel_polynomial_scale_d(const double* gram, double* fit, uint64_t batch, uint64_t segments, int n_jobs = 1) noexcept;

	/**
	* @brief Computes the infinite-depth branched kernel from scaled increments, on the CPU.
	*
	* @param gram Increments scaled by both fitted scales, size = `batch * (length1 - 1) * (length2 - 1)`.
	* @param out Output, size = `batch * (return_grid ? length1 * length2 : 1)`.
	* @param state Optional output for backprop, size = `batch * length1 * length2`; may be null.
	* @param batch Number of path pairs.
	* @param dimension Dimension of the paths.
	* @param length1 Length of the first paths.
	* @param length2 Length of the second paths.
	* @param return_grid Whether to return values at all path vertices.
	* @param n_jobs Number of threads to run in parallel, as in branched_sig_kernel_f.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_sig_kernel_polynomial_f(const float* gram, float* out, float* state, uint64_t batch, uint64_t dimension, uint64_t length1, uint64_t length2, bool return_grid, int n_jobs = 1) noexcept;
	/** @copydoc branched_sig_kernel_polynomial_f */
	[[nodiscard]] CPSIG_API int branched_sig_kernel_polynomial_d(const double* gram, double* out, double* state, uint64_t batch, uint64_t dimension, uint64_t length1, uint64_t length2, bool return_grid, int n_jobs = 1) noexcept;

	/**
	* @brief Backpropagates through branched_sig_kernel_polynomial_f.
	*
	* @param gram Increments passed to the forward call.
	* @param grad Output derivatives with respect to gram, with the same size.
	* @param derivs Derivatives with respect to the forward output.
	* @param state State of the matching forward call; null recomputes it.
	* @param batch Number of path pairs.
	* @param dimension Dimension of the paths.
	* @param length1 Length of the first paths.
	* @param length2 Length of the second paths.
	* @param return_grid Whether derivs holds values at all path vertices.
	* @param n_jobs Number of threads to run in parallel, as in branched_sig_kernel_f.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_sig_kernel_polynomial_backprop_f(const float* gram, float* grad, const float* derivs, const float* state, uint64_t batch, uint64_t dimension, uint64_t length1, uint64_t length2, bool return_grid, int n_jobs = 1) noexcept;
	/** @copydoc branched_sig_kernel_polynomial_backprop_f */
	[[nodiscard]] CPSIG_API int branched_sig_kernel_polynomial_backprop_d(const double* gram, double* grad, const double* derivs, const double* state, uint64_t batch, uint64_t dimension, uint64_t length1, uint64_t length2, bool return_grid, int n_jobs = 1) noexcept;

	/**
	* @brief Computes the infinite-depth branched kernel directly from paths, on the CPU.
	*
	* @param x First paths, size = `batch * length1 * dimension`.
	* @param y Second paths, size = `batch * length2 * dimension`.
	* @param out Output, size = `batch * (return_grid ? length1 * length2 : 1)`.
	* @param state Optional output for backprop, size = `batch * length1 * length2`; may be null.
	* @param batch Number of path pairs.
	* @param dimension Dimension of the paths.
	* @param length1 Length of the first paths.
	* @param length2 Length of the second paths.
	* @param return_grid Whether to return values at all path vertices.
	* @param kernel_type 0 for the linear kernel, 1 for RBF.
	* @param param Squared scale of the linear kernel, or the inverse RBF bandwidth.
	* @param gain Product of the two fitted scales of each pair, size = `batch`.
	* @param n_jobs Number of threads to run in parallel, as in branched_sig_kernel_f.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_sig_kernel_polynomial_paths_f(const float* x, const float* y, float* out, float* state, uint64_t batch, uint64_t dimension, uint64_t length1, uint64_t length2, bool return_grid, int kernel_type, float param, const float* gain, int n_jobs = 1) noexcept;
	/** @copydoc branched_sig_kernel_polynomial_paths_f */
	[[nodiscard]] CPSIG_API int branched_sig_kernel_polynomial_paths_d(const double* x, const double* y, double* out, double* state, uint64_t batch, uint64_t dimension, uint64_t length1, uint64_t length2, bool return_grid, int kernel_type, double param, const double* gain, int n_jobs = 1) noexcept;

	/**
	* @brief Backpropagates through branched_sig_kernel_polynomial_paths_f.
	*
	* @param x First paths.
	* @param y Second paths.
	* @param derivs Derivatives with respect to the forward output.
	* @param state State of the matching forward call; null recomputes it.
	* @param dx Output derivatives with respect to x; may be null.
	* @param dy Output derivatives with respect to y; may be null.
	* @param batch Number of path pairs.
	* @param dimension Dimension of the paths.
	* @param length1 Length of the first paths.
	* @param length2 Length of the second paths.
	* @param return_grid Whether derivs holds values at all path vertices.
	* @param kernel_type 0 for the linear kernel, 1 for RBF.
	* @param param Squared scale of the linear kernel, or the inverse RBF bandwidth.
	* @param gain Product of the two fitted scales of each pair, size = `batch`.
	* @param pullback Output derivatives with respect to log(gain), size = `batch`.
	* @param n_jobs Number of threads to run in parallel, as in branched_sig_kernel_f.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_sig_kernel_polynomial_paths_backprop_f(const float* x, const float* y, const float* derivs, const float* state, float* dx, float* dy, uint64_t batch, uint64_t dimension, uint64_t length1, uint64_t length2, bool return_grid, int kernel_type, float param, const float* gain, float* pullback, int n_jobs = 1) noexcept;
	/** @copydoc branched_sig_kernel_polynomial_paths_backprop_f */
	[[nodiscard]] CPSIG_API int branched_sig_kernel_polynomial_paths_backprop_d(const double* x, const double* y, const double* derivs, const double* state, double* dx, double* dy, uint64_t batch, uint64_t dimension, uint64_t length1, uint64_t length2, bool return_grid, int kernel_type, double param, const double* gain, double* pullback, int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup branched_sig_kernel_polynomial_corrected_functions Corrected infinite-depth branched kernel functions
	* @{
	*/

	/**
	* @brief Fits the scale of each path for the corrected infinite-depth branched kernel, on the CPU.
	*
	* Each row of a generator buffer holds the increment of one segment followed by its corrections of levels
	* 2 to `levels` in word order, as in branched_sig. Scaling a path by a multiplies level k by a^k.
	*
	* @param gen Unscaled generators, size = `batch * segments * (dimension + ... + dimension^levels)`.
	* @param fit Output, size = `batch * 2`: the scale and the index of the active prefix.
	* @param batch Number of paths.
	* @param segments Number of segments per path.
	* @param dimension Dimension of the paths.
	* @param levels Highest corrected level.
	* @param order Polynomial order in each pair of segments, from 0 to 15.
	* @param n_jobs Number of threads to run in parallel, as in branched_sig_kernel_f.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_sig_kernel_polynomial_corrected_scale_f(const float* gen, float* fit, uint64_t batch, uint64_t segments, uint64_t dimension, uint64_t levels, uint64_t order, int n_jobs = 1) noexcept;
	/** @copydoc branched_sig_kernel_polynomial_corrected_scale_f */
	[[nodiscard]] CPSIG_API int branched_sig_kernel_polynomial_corrected_scale_d(const double* gen, double* fit, uint64_t batch, uint64_t segments, uint64_t dimension, uint64_t levels, uint64_t order, int n_jobs = 1) noexcept;

	/**
	* @brief Computes the infinite-depth branched kernel of corrected paths, on the CPU.
	*
	* @param gen1 Generators of the first scaled paths, size = `batch * segments1 * (dimension + ... + dimension^levels)`.
	* @param gen2 Generators of the second scaled paths, size = `batch * segments2 * (dimension + ... + dimension^levels)`.
	* @param out Output, size = `batch * (return_grid ? (segments1 + 1) * (segments2 + 1) : 1)`.
	* @param batch Number of path pairs.
	* @param dimension Dimension of the paths.
	* @param levels Highest corrected level.
	* @param segments1 Number of segments of the first paths.
	* @param segments2 Number of segments of the second paths.
	* @param order Polynomial order in each pair of segments, from 0 to 15.
	* @param return_grid Whether to return values at all path vertices.
	* @param n_jobs Number of threads to run in parallel, as in branched_sig_kernel_f.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_sig_kernel_polynomial_corrected_f(const float* gen1, const float* gen2, float* out, uint64_t batch, uint64_t dimension, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool return_grid, int n_jobs = 1) noexcept;
	/** @copydoc branched_sig_kernel_polynomial_corrected_f */
	[[nodiscard]] CPSIG_API int branched_sig_kernel_polynomial_corrected_d(const double* gen1, const double* gen2, double* out, uint64_t batch, uint64_t dimension, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool return_grid, int n_jobs = 1) noexcept;

	/**
	* @brief Backpropagates through branched_sig_kernel_polynomial_corrected_f.
	*
	* Either gradient may be null, together with its pull.
	*
	* @param gen1 Scaled generators of the first paths.
	* @param gen2 Scaled generators of the second paths.
	* @param derivs Derivatives with respect to the forward output.
	* @param grad1 Output derivatives with respect to the scaled increments of the first paths, size = `batch * segments1 * dimension`.
	* @param grad2 The same for the second paths.
	* @param pull1 Output derivatives with respect to the logarithm of the first scale, size = `batch`.
	* @param pull2 The same for the second scale.
	* @param batch Number of path pairs.
	* @param dimension Dimension of the paths.
	* @param levels Highest corrected level.
	* @param segments1 Number of segments of the first paths.
	* @param segments2 Number of segments of the second paths.
	* @param order Polynomial order in each pair of segments, from 0 to 15.
	* @param return_grid Whether derivs holds values at all path vertices.
	* @param n_jobs Number of threads to run in parallel, as in branched_sig_kernel_f.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_sig_kernel_polynomial_corrected_backprop_f(const float* gen1, const float* gen2, const float* derivs, float* grad1, float* grad2, float* pull1, float* pull2, uint64_t batch, uint64_t dimension, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool return_grid, int n_jobs = 1) noexcept;
	/** @copydoc branched_sig_kernel_polynomial_corrected_backprop_f */
	[[nodiscard]] CPSIG_API int branched_sig_kernel_polynomial_corrected_backprop_d(const double* gen1, const double* gen2, const double* derivs, double* grad1, double* grad2, double* pull1, double* pull2, uint64_t batch, uint64_t dimension, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool return_grid, int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup branched_sig_kernel_functions Branched signature kernel functions
	* @{
	*/

	/**
	* @brief Computes the depth-recursive branched signature kernel from batch gram matrices.
	*
	* Computes the non-planar BCK branched signature kernel using the Chevyrev-Oberhauser recursion.
	* The core consumes precomputed static-kernel increments rather than path coordinates.
	*
	* @param gram Pointer to batch gram matrix data (row-major), size = `batch_size * (length1 - 1) * (length2 - 1)`.
	* @param out Pointer to output buffer (row-major, preallocated), size = `batch_size * (return_grid ? (((length1 - 1) << dyadic_order_1) + 1) * (((length2 - 1) << dyadic_order_2) + 1) : 1)`.
	* @param batch_size Batch size of the path pairs.
	* @param dimension Dimension of the original paths. The kernel core uses `gram`, so this is retained for API parity.
	* @param length1 Length of the first paths.
	* @param length2 Length of the second paths.
	* @param depth Truncation depth of the branched kernel recursion. If zero, the output is filled with ones.
	* @param dyadic_order_1 Dyadic refinement for the first paths.
	* @param dyadic_order_2 Dyadic refinement for the second paths.
	* @param return_grid If true, returns the final-depth grid; otherwise returns the endpoint scalar per batch item.
	* @param n_jobs Number of threads to run in parallel. If n_jobs = 1, the computation is run serially. If set to -1, all
	*				available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example
	*				if n_jobs = -2, all threads but one are used (default = 1).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_sig_kernel_f(const float* gram, float* out, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t depth, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid = false, int n_jobs = 1) noexcept;
	/** @copydoc branched_sig_kernel_f */
	[[nodiscard]] CPSIG_API int branched_sig_kernel_d(const double* gram, double* out, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t depth, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid = false, int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup sig_kernel_backprop_functions Signature kernel backprop functions
	* @{
	*/

	/**
	* @brief Backpropagation through sig_kernel.
	*
	* @param gram Pointer to batch gram matrix data (row-major), size = `batch_size * (length1 - 1) * (length2 - 1)`.
	* @param out Pointer to output buffer (row-major, preallocated), size = `batch_size * (length1 - 1) * (length2 - 1)`.
	* @param derivs Pointer to input derivatives. If `return_grid` is false, size = `batch_size`. If `return_grid` is true, size = `batch_size * (((length1 - 1) << dyadic_order_1) + 1) * (((length2 - 1) << dyadic_order_2) + 1)`.
	* @param k_grid Pointer to batch of signature kernel PDE grids (row-major, precomputed), size = `batch_size * (((length1 - 1) << dyadic_order_1) + 1) * (((length2 - 1) << dyadic_order_2) + 1)`.
	* @param batch_size Batch size of the paths.
	* @param dimension Dimension of the paths.
	* @param length1 Length of the first paths.
	* @param length2 Length of the second paths.
	* @param dyadic_order_1 Dyadic refinement for the first paths.
	* @param dyadic_order_2 Dyadic refinement for the second paths.
	* @param return_grid If true, derivs is expected to be grid-sized per batch element; if false, derivs has one scalar per batch element.
	* @param n_jobs Number of threads to run in parallel. If n_jobs = 1, the computation is run serially. If set to -1, all
	*				available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example
	*				if n_jobs = -2, all threads but one are used (default = 1).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int sig_kernel_backprop_f(const float* gram, float* out, const float* derivs, const float* k_grid, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid = false, int n_jobs = 1) noexcept;
	/** @copydoc sig_kernel_backprop_f */
	[[nodiscard]] CPSIG_API int sig_kernel_backprop_d(const double* gram, double* out, const double* derivs, const double* k_grid, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid = false, int n_jobs = 1) noexcept;

	/**
	* @brief Fused backpropagation through paired or Gram-matrix signature kernels directly to path gradients.
	*
	* @param path1 Pointer to first batch of paths, size = `batch1 * length1 * dimension`.
	* @param path2 Pointer to second batch of paths, size = `batch2 * length2 * dimension`.
	* @param derivs Pointer to upstream scalar derivatives: size `batch1` if `!is_gram`, or `batch1 * batch2` if `is_gram`.
	* @param grad1 Optional output buffer for `path1` gradients (nullable if not needed), size = `batch1 * length1 * dimension`.
	* @param grad2 Optional output buffer for `path2` gradients (nullable if not needed), size = `batch2 * length2 * dimension`.
	* @param batch1 Batch size of `path1`.
	* @param batch2 Batch size of `path2`.
	* @param is_gram If true, backpropagates through the `(batch1, batch2)` Gram matrix; otherwise paired `(batch1,)`.
	* @param symmetric If true (only valid when `is_gram` and `dyadic_order_1 == dyadic_order_2`), exploits `path1 == path2` symmetry.
	* @param dimension Dimension of the paths.
	* @param length1 Length of `path1`.
	* @param length2 Length of `path2`.
	* @param dyadic_order_1 Dyadic refinement for `path1`.
	* @param dyadic_order_2 Dyadic refinement for `path2`.
	* @param kernel_type Built-in static kernel id: 0 = linear/scaled-linear (`kernel_param = scale^2`), 1 = RBF (`kernel_param = 1/sigma`).
	* @param kernel_param Scalar parameter for the static kernel.
	* @param n_jobs Number of threads (1 = serial, -1 = all available).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int sig_kernel_paths_backprop_f(const float* path1, const float* path2, const float* derivs, float* grad1, float* grad2, uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, int kernel_type, float kernel_param, int n_jobs = 1) noexcept;
	/** @copydoc sig_kernel_paths_backprop_f */
	[[nodiscard]] CPSIG_API int sig_kernel_paths_backprop_d(const double* path1, const double* path2, const double* derivs, double* grad1, double* grad2, uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, int kernel_type, double kernel_param, int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup branched_sig_kernel_backprop_functions Branched signature kernel backprop functions
	* @{
	*/

	/**
	* @brief Backpropagates through branched_sig_kernel_f with respect to the gram matrix.
	*
	* Computes derivatives with respect to the precomputed static-kernel increments used by the branched
	* signature kernel. Path-coordinate derivatives are handled by the Python static-kernel wrappers.
	*
	* @param gram Pointer to batch gram matrix data (row-major), size = `batch_size * (length1 - 1) * (length2 - 1)`.
	* @param out Pointer to output buffer for dF/d(gram) (row-major, preallocated), size = `batch_size * (length1 - 1) * (length2 - 1)`.
	* @param derivs Pointer to input derivatives. If `return_grid` is false, size = `batch_size`. If `return_grid` is true, size = `batch_size * (((length1 - 1) << dyadic_order_1) + 1) * (((length2 - 1) << dyadic_order_2) + 1)`.
	* @param k_stack Optional pointer to precomputed forward grids K_0, ..., K_depth (row-major). May be null. If supplied, size = `batch_size * (depth + 1) * (((length1 - 1) << dyadic_order_1) + 1) * (((length2 - 1) << dyadic_order_2) + 1)`.
	* @param batch_size Batch size of the path pairs.
	* @param dimension Dimension of the original paths. The kernel core uses `gram`, so this is retained for API parity.
	* @param length1 Length of the first paths.
	* @param length2 Length of the second paths.
	* @param depth Truncation depth of the branched kernel recursion. If zero, derivatives with respect to `gram` are zero.
	* @param dyadic_order_1 Dyadic refinement for the first paths.
	* @param dyadic_order_2 Dyadic refinement for the second paths.
	* @param return_grid If true, `derivs` is expected to be grid-sized per batch item; otherwise it has one scalar per batch item.
	* @param n_jobs Number of threads to run in parallel. If n_jobs = 1, the computation is run serially. If set to -1, all
	*				available threads are used. For n_jobs below -1, (max_threads + 1 + n_jobs) threads are used. For example
	*				if n_jobs = -2, all threads but one are used (default = 1).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_sig_kernel_backprop_f(const float* gram, float* out, const float* derivs, const float* k_stack, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t depth, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid = false, int n_jobs = 1) noexcept;
	/** @copydoc branched_sig_kernel_backprop_f */
	[[nodiscard]] CPSIG_API int branched_sig_kernel_backprop_d(const double* gram, double* out, const double* derivs, const double* k_stack, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t depth, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid = false, int n_jobs = 1) noexcept;
	/** @} */

	/** @defgroup branched_sig_functions Branched signature functions
	* @{
	*/

	/** @brief Prepares the branched-signature cache.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param max_nodes Maximum number of nodes in the branched basis.
	* @param planar Whether to use the planar MKW basis instead of the non-planar BCK basis.
	* @param use_disk Whether to load and save prepared tables in the disk cache.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int prepare_branched_sig(uint64_t dimension, uint64_t max_nodes, bool planar = false, bool use_disk = false) noexcept;
	/**
	* @brief Returns the branched-signature length including the scalar term.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param max_nodes Maximum number of nodes in the branched basis.
	* @param planar Whether to use the planar MKW basis instead of the non-planar BCK basis.
	* @return Number of coefficients; zero can indicate invalid parameters or overflow.
	*/
	CPSIG_API uint64_t branched_sig_length(uint64_t dimension, uint64_t max_nodes, bool planar = false) noexcept;
	/**
	* @brief Returns the scalar-free branched-log length, compressed for planar coordinates.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param max_nodes Maximum number of nodes in the branched basis.
	* @param planar Whether to use the planar MKW basis instead of the non-planar BCK basis.
	* @return Number of coefficients; zero can indicate invalid parameters or overflow.
	*/
	CPSIG_API uint64_t branched_log_sig_length(uint64_t dimension, uint64_t max_nodes, bool planar = false) noexcept;

	/**
	* @brief Computes branched signatures of paths. Call prepare_branched_sig first.
	* @param path Row-major input paths, size batch_size * length * dimension.
	* @param out Preallocated signatures, size batch_size * (branched_sig_length(dimension, max_nodes, planar) - !scalar_term), using the transformed dimension.
	* @param batch_size Number of independent batch items.
	* @param dimension Dimension of the input path before transformations requested by this call.
	* @param length Number of points in each input path.
	* @param max_nodes Maximum number of nodes in the branched basis.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @param time_aug Whether to include time augmentation.
	* @param lead_lag Whether to include the lead-lag transform.
	* @param end_time End time for time augmentation.
	* @param planar Whether to use the planar MKW basis instead of the non-planar BCK basis.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @param correction Optional segment corrections, with levels 2 through m concatenated in word order over original path channels. Null means no correction; incompatible with lead_lag.
	* @param correction_len Number of coefficients per correction row.
	* @param correction_batch_stride Stride between correction batch items, in elements; zero broadcasts.
	* @param correction_segment_stride Stride between correction segments, in elements; zero broadcasts.
	* @param stream If true, write one row per segment instead of only the final result, `(lead_lag ? 2 : 1) * (length - 1)` rows for each path.
	*				Row `t` is the result for the first `t + 2` points (default = false).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_sig_f(const float* path, float* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, int n_jobs = 1, bool time_aug = false, bool lead_lag = false, float end_time = 1.f, bool planar = false, bool scalar_term = true, const float* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0, bool stream = false) noexcept;
	/** @copydoc branched_sig_f */
	[[nodiscard]] CPSIG_API int branched_sig_d(const double* path, double* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, int n_jobs = 1, bool time_aug = false, bool lead_lag = false, double end_time = 1., bool planar = false, bool scalar_term = true, const double* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0, bool stream = false) noexcept;
	/** @} */

	/** @defgroup branched_sig_coef_functions Branched signature coefficient functions
	* @{
	*/

	/**
	* @brief Prepares a sparse branched-signature coefficient cache.
	*
	* The exact dimensions, degree, planar convention, and serialized tree data
	* must be reused by the forward and backpropagation calls. `tree_data` starts
	* with the number of requested basis elements. Each basis element then starts
	* with its number of roots, followed by preorder `(label, num_children)` pairs.
	*
	* @param tree_data Serialized requested trees and ordered forests.
	* @param tree_data_len Number of uint64_t values in `tree_data`.
	* @param data_dimension Dimension of the unaugmented path.
	* @param dimension Dimension after time or lead-lag augmentation.
	* @param max_nodes Maximum number of nodes in the requested basis elements.
	* @param planar Whether the data uses the planar MKW ordered-forest basis.
	* @param use_disk Whether to persist and load the shared host-side sparse plan.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int prepare_branched_sig_coef(const uint64_t* tree_data, uint64_t tree_data_len, uint64_t data_dimension, uint64_t dimension, uint64_t max_nodes, bool planar = false, bool use_disk = false) noexcept;

	/**
	* @brief Computes selected branched-signature coefficients for float paths.
	*
	* The sparse computation keeps the union of the coproduct dependency closures
	* of the requested basis elements. Call prepare_branched_sig_coef with matching
	* dimensions, degree, planar convention, and tree data before this function.
	*
	* @param path Pointer to row-major path data, size = `batch_size * length * dimension`.
	* @param out Pointer to the preallocated coefficient output, size = `batch_size * tree_data[0]`.
	* @param tree_data Serialized requested trees passed to prepare_branched_sig_coef.
	* @param tree_data_len Number of uint64_t values in `tree_data`.
	* @param batch_size Number of paths.
	* @param dimension Dimension of the unaugmented path.
	* @param length Number of points in each path.
	* @param max_nodes Maximum number of nodes in the prepared branched basis.
	* @param n_jobs Number of CPU threads. Use 1 for serial execution or -1 for all available threads.
	* @param time_aug Whether to add time augmentation.
	* @param lead_lag Whether to apply the lead-lag transform.
	* @param end_time End time for time augmentation.
	* @param planar Whether the data uses the planar MKW ordered-forest basis.
	* @param correction Optional segment correction data, with the layout used by branched_sig_f.
	* @param correction_len Width of one correction row.
	* @param correction_batch_stride Correction stride between batch items, in elements.
	* @param correction_segment_stride Correction stride between path segments, in elements.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_sig_coef_f(const float* path, float* out, const uint64_t* tree_data, uint64_t tree_data_len, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, int n_jobs = 1, bool time_aug = false, bool lead_lag = false, float end_time = 1.f, bool planar = false, const float* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0) noexcept;
	/** @copydoc branched_sig_coef_f */
	[[nodiscard]] CPSIG_API int branched_sig_coef_d(const double* path, double* out, const uint64_t* tree_data, uint64_t tree_data_len, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, int n_jobs = 1, bool time_aug = false, bool lead_lag = false, double end_time = 1., bool planar = false, const double* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0) noexcept;
	/** @} */

	/** @defgroup branched_sig_coef_backprop_functions Branched signature coefficient backprop functions
	* @{
	*/

	/**
	* @brief Backpropagates through selected float branched-signature coefficients.
	*
	* Reverse mode reuses the prepared sparse coproduct closure, seeds cotangents
	* at the requested coefficients, and replays segment products backward.
	* Correction data is treated as constant.
	*
	* @param path Pointer to row-major path data, size = `batch_size * length * dimension`.
	* @param out Pointer to the preallocated path derivative output, size = `batch_size * length * dimension`.
	* @param coefs Forward coefficient values from branched_sig_coef_f, size = `batch_size * tree_data[0]`.
	* @param derivs Coefficient cotangents, size = `batch_size * tree_data[0]`.
	* @param tree_data Serialized requested trees passed to the forward call.
	* @param tree_data_len Number of uint64_t values in `tree_data`.
	* @param batch_size Number of paths.
	* @param dimension Dimension of the unaugmented path.
	* @param length Number of points in each path.
	* @param max_nodes Maximum number of nodes in the prepared branched basis.
	* @param n_jobs Number of CPU threads. Use 1 for serial execution or -1 for all available threads.
	* @param time_aug Whether time augmentation was used in the forward call.
	* @param lead_lag Whether lead-lag was used in the forward call.
	* @param end_time End time used for time augmentation.
	* @param planar Whether the data uses the planar MKW ordered-forest basis.
	* @param correction Optional correction data from the forward call.
	* @param correction_len Width of one correction row.
	* @param correction_batch_stride Correction stride between batch items, in elements.
	* @param correction_segment_stride Correction stride between path segments, in elements.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_sig_coef_backprop_f(const float* path, float* out, const float* coefs, const float* derivs, const uint64_t* tree_data, uint64_t tree_data_len, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, int n_jobs = 1, bool time_aug = false, bool lead_lag = false, float end_time = 1.f, bool planar = false, const float* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0) noexcept;
	/** @copydoc branched_sig_coef_backprop_f */
	[[nodiscard]] CPSIG_API int branched_sig_coef_backprop_d(const double* path, double* out, const double* coefs, const double* derivs, const uint64_t* tree_data, uint64_t tree_data_len, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, int n_jobs = 1, bool time_aug = false, bool lead_lag = false, double end_time = 1., bool planar = false, const double* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0) noexcept;
	/** @} */

	/** @addtogroup branched_sig_functions
	* @{
	*/
	/** @brief Prepares branched-log caches for methods 0, 1, 2, or 3.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param max_nodes Maximum number of nodes in the branched basis.
	* @param method Method to prepare: 0 expanded, 1 or 2 compressed planar MKW, or 3 direct planar BCH.
	* @param planar Whether to use the planar MKW basis instead of the non-planar BCK basis.
	* @param use_disk Whether to load and save prepared tables in the disk cache.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int prepare_branched_log_sig(uint64_t dimension, uint64_t max_nodes, int method, bool planar = false, bool use_disk = false) noexcept;

	/**
	* @brief Combines branched signatures using the prepared coproduct.
	* @param bsig1 Input signature buffer, size batch_size * (branched_sig_length(dimension, max_nodes, planar) - !scalar_term).
	* @param bsig2 Input signature buffer, size batch_size * (branched_sig_length(dimension, max_nodes, planar) - !scalar_term).
	* @param out Preallocated signatures, size batch_size * (branched_sig_length(dimension, max_nodes, planar) - !scalar_term), using the transformed dimension.
	* @param batch_size Number of independent batch items.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param max_nodes Maximum number of nodes in the branched basis.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @param planar Whether to use the planar MKW basis instead of the non-planar BCK basis.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_sig_combine_f(const float* bsig1, const float* bsig2, float* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, int n_jobs = 1, bool planar = false, bool scalar_term = true) noexcept;
	/** @copydoc branched_sig_combine_f */
	[[nodiscard]] CPSIG_API int branched_sig_combine_d(const double* bsig1, const double* bsig2, double* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, int n_jobs = 1, bool planar = false, bool scalar_term = true) noexcept;

	/**
	* @brief Computes the truncated Hopf logarithm of a branched signature.
	*
	* Method 0 returns the expanded decorated-tree or ordered-forest basis and
	* preserves the scalar-term convention. Methods 1 and 2 return scalar-free
	* compressed MKW coordinates and require planar=true. Method 3 is available
	* only through branched_log_sig_from_path_f and branched_log_sig_from_path_d.
	* @param bsig Input signature buffer, size batch_size * (branched_sig_length(dimension, max_nodes, planar) - !scalar_term).
	* @param out Preallocated logarithms; method 0 matches bsig, while methods 1 or 2 use batch_size * branched_log_sig_length(dimension, max_nodes, true) entries.
	* @param batch_size Number of independent batch items.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param max_nodes Maximum number of nodes in the branched basis.
	* @param method Branched-log method: 0 expanded, 1 or 2 compressed planar MKW. Conversion does not accept method 3.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @param planar Whether to use the planar MKW basis instead of the non-planar BCK basis.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_sig_to_log_sig_f(const float* bsig, float* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, int method = 0, int n_jobs = 1, bool planar = false, bool scalar_term = true) noexcept;
	/** @copydoc branched_sig_to_log_sig_f */
	[[nodiscard]] CPSIG_API int branched_sig_to_log_sig_d(const double* bsig, double* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, int method = 0, int n_jobs = 1, bool planar = false, bool scalar_term = true) noexcept;

	/**
	* @brief Backpropagation through branched_sig_to_log_sig.
	*
	* Computes the vector-Jacobian product from derivatives with respect to the
	* branched log signature to derivatives with respect to the branched signature.
	* @param bsig Input signature buffer, size batch_size * (branched_sig_length(dimension, max_nodes, planar) - !scalar_term).
	* @param derivs Input cotangents, with the same layout as the forward output.
	* @param out Preallocated gradients, with the same layout as bsig.
	* @param batch_size Number of independent batch items.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param max_nodes Maximum number of nodes in the branched basis.
	* @param method Branched-log method: 0 expanded, 1 or 2 compressed planar MKW. Conversion does not accept method 3.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @param planar Whether to use the planar MKW basis instead of the non-planar BCK basis.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_sig_to_log_sig_backprop_f(const float* bsig, const float* derivs, float* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, int method = 0, int n_jobs = 1, bool planar = false, bool scalar_term = true) noexcept;
	/** @copydoc branched_sig_to_log_sig_backprop_f */
	[[nodiscard]] CPSIG_API int branched_sig_to_log_sig_backprop_d(const double* bsig, const double* derivs, double* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, int method = 0, int n_jobs = 1, bool planar = false, bool scalar_term = true) noexcept;

	/** @brief Computes method 3 for a planar MKW path directly using BCH.
	* @param path Row-major input paths, size batch_size * length * dimension.
	* @param out Preallocated compressed planar logarithms, size batch_size * branched_log_sig_length(dimension, max_nodes, true).
	* @param batch_size Number of independent batch items.
	* @param length Number of points in each input path.
	* @param dimension Dimension of the input path before transformations requested by this call.
	* @param max_nodes Maximum number of nodes in the branched basis.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @param stream If true, write one row per segment instead of only the final result, `length - 1` rows for each path.
	*				Row `t` is the result for the first `t + 2` points (default = false).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_log_sig_from_path_f(const float* path, float* out, uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t max_nodes, int n_jobs = 1, bool stream = false) noexcept;
	/** @copydoc branched_log_sig_from_path_f */
	[[nodiscard]] CPSIG_API int branched_log_sig_from_path_d(const double* path, double* out, uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t max_nodes, int n_jobs = 1, bool stream = false) noexcept;

	/** @brief Backpropagation through the direct planar MKW BCH computation.
	* @param derivs Input cotangents, with the same layout as the forward output.
	* @param path_derivs Preallocated path gradients, size batch_size * length * dimension.
	* @param path Row-major input paths, size batch_size * length * dimension.
	* @param batch_size Number of independent batch items.
	* @param length Number of points in each input path.
	* @param dimension Dimension of the input path before transformations requested by this call.
	* @param max_nodes Maximum number of nodes in the branched basis.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @param stream If true, the derivatives hold one row per segment, laid out as `branched_log_sig_from_path` writes them (default = false).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_log_sig_from_path_backprop_f(const float* derivs, float* path_derivs, const float* path, uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t max_nodes, int n_jobs = 1, bool stream = false) noexcept;
	/** @copydoc branched_log_sig_from_path_backprop_f */
	[[nodiscard]] CPSIG_API int branched_log_sig_from_path_backprop_d(const double* derivs, double* path_derivs, const double* path, uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t max_nodes, int n_jobs = 1, bool stream = false) noexcept;

	/**
	* @brief Append or prepend a linear segment to planar method-2/3 log coordinates.
	* Requires method-3 preparation.
	* @param logsig Input log coordinates.
	* @param displacement Segment displacement.
	* @param out Output log coordinates.
	* @param batch_size Number of batch items.
	* @param dimension Number of channels.
	* @param max_nodes Truncation degree.
	* @param prepend If true, prepend the segment.
	* @param n_jobs Number of CPU threads.
	* @return Status code, zero on success.
	*/
	[[nodiscard]] CPSIG_API int branched_log_sig_join_f(const float* logsig, const float* displacement, float* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool prepend, int n_jobs = 1) noexcept;
	/** @copydoc branched_log_sig_join_f */
	[[nodiscard]] CPSIG_API int branched_log_sig_join_d(const double* logsig, const double* displacement, double* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool prepend, int n_jobs = 1) noexcept;
	/**
	* @brief Backpropagate through a planar branched log signature join.
	* @param derivs Output derivatives.
	* @param d_logsig Input log coordinate derivatives.
	* @param d_displacement Displacement derivatives.
	* @param logsig Input log coordinates.
	* @param displacement Segment displacement.
	* @param batch_size Number of batch items.
	* @param dimension Number of channels.
	* @param max_nodes Truncation degree.
	* @param prepend If true, prepend the segment.
	* @param n_jobs Number of CPU threads.
	* @return Status code, zero on success.
	*/
	[[nodiscard]] CPSIG_API int branched_log_sig_join_backprop_f(const float* derivs, float* d_logsig, float* d_displacement, const float* logsig, const float* displacement, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool prepend, int n_jobs = 1) noexcept;
	/** @copydoc branched_log_sig_join_backprop_f */
	[[nodiscard]] CPSIG_API int branched_log_sig_join_backprop_d(const double* derivs, double* d_logsig, double* d_displacement, const double* logsig, const double* displacement, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool prepend, int n_jobs = 1) noexcept;

	/**
	* @brief Backpropagates through branched_sig_combine to both inputs.
	* @param bsig1 Input signature buffer, size batch_size * (branched_sig_length(dimension, max_nodes, planar) - !scalar_term).
	* @param bsig2 Input signature buffer, size batch_size * (branched_sig_length(dimension, max_nodes, planar) - !scalar_term).
	* @param derivs Input cotangents, with the same layout as the forward output.
	* @param out1 Preallocated gradient buffer, size batch_size * (branched_sig_length(dimension, max_nodes, planar) - !scalar_term).
	* @param out2 Preallocated gradient buffer, size batch_size * (branched_sig_length(dimension, max_nodes, planar) - !scalar_term).
	* @param batch_size Number of independent batch items.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param max_nodes Maximum number of nodes in the branched basis.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @param planar Whether to use the planar MKW basis instead of the non-planar BCK basis.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_sig_combine_backprop_f(const float* bsig1, const float* bsig2, const float* derivs, float* out1, float* out2, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, int n_jobs = 1, bool planar = false, bool scalar_term = true) noexcept;
	/** @copydoc branched_sig_combine_backprop_f */
	[[nodiscard]] CPSIG_API int branched_sig_combine_backprop_d(const double* bsig1, const double* bsig2, const double* derivs, double* out1, double* out2, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, int n_jobs = 1, bool planar = false, bool scalar_term = true) noexcept;

	/**
	* @brief Backpropagates through branched_sig with correction data held fixed.
	* @param path Row-major input paths, size batch_size * length * dimension.
	* @param out Preallocated gradients, with the same layout as path.
	* @param bsig_derivs Output cotangents, size batch_size * (branched_sig_length(dimension, max_nodes, planar) - !scalar_term).
	* @param bsig Input signature buffer, size batch_size * (branched_sig_length(dimension, max_nodes, planar) - !scalar_term).
	* @param batch_size Number of independent batch items.
	* @param dimension Dimension of the input path before transformations requested by this call.
	* @param length Number of points in each input path.
	* @param max_nodes Maximum number of nodes in the branched basis.
	* @param n_jobs Number of CPU threads; 1 is serial and -1 uses all available threads.
	* @param time_aug Whether to include time augmentation.
	* @param lead_lag Whether to include the lead-lag transform.
	* @param end_time End time for time augmentation.
	* @param planar Whether to use the planar MKW basis instead of the non-planar BCK basis.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @param correction Optional segment corrections, with levels 2 through m concatenated in word order over original path channels. Null means no correction; incompatible with lead_lag.
	* @param correction_len Number of coefficients per correction row.
	* @param correction_batch_stride Stride between correction batch items, in elements; zero broadcasts.
	* @param correction_segment_stride Stride between correction segments, in elements; zero broadcasts.
	* @param stream If true, the signatures and their derivatives hold one row per segment, laid out as `branched_sig` writes them (default = false).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CPSIG_API int branched_sig_backprop_f(const float* path, float* out, const float* bsig_derivs, const float* bsig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, int n_jobs = 1, bool time_aug = false, bool lead_lag = false, float end_time = 1.f, bool planar = false, bool scalar_term = true, const float* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0, bool stream = false) noexcept;
	/** @copydoc branched_sig_backprop_f */
	[[nodiscard]] CPSIG_API int branched_sig_backprop_d(const double* path, double* out, const double* bsig_derivs, const double* bsig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, int n_jobs = 1, bool time_aug = false, bool lead_lag = false, double end_time = 1., bool planar = false, bool scalar_term = true, const double* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0, bool stream = false) noexcept;
	/** @} */
}
