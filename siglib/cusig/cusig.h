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

#if defined(CUSIG_EXPORTS)
	#if defined(_MSC_VER)
		#define CUSIG_API __declspec(dllexport)
	#elif defined(__GNUC__)
		#define CUSIG_API __attribute__((visibility("default")))
	#else
		#define CUSIG_API
	#endif
#else
	#if defined(_MSC_VER)
		#define CUSIG_API __declspec(dllimport)
	#elif defined(__GNUC__)
		#define CUSIG_API
	#else
		#define CUSIG_API
	#endif
#endif

extern "C" {

	/**
	* @brief Returns the CUDA error message for the current thread.
	*/
	CUSIG_API const char* cusig_last_error_message() noexcept;

	/**
	* @brief Sets the active CUDA stream for subsequent cusig calls on the calling thread.
	* Pass nullptr (default) to use the legacy default stream (stream 0).
	*/
	CUSIG_API void cusig_set_stream(void* stream) noexcept;

	/**
	* @brief Returns the active CUDA stream for the calling thread (nullptr = default stream).
	*/
	CUSIG_API void* cusig_get_stream() noexcept;

	
	/** @defgroup transform_path_cuda_functions Transform path CUDA functions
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
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int transform_path_cuda_f(const float* data_in, float* data_out, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug, bool lead_lag, float end_time = 1.) noexcept;
	/** @copydoc transform_path_cuda_f */
	[[nodiscard]] CUSIG_API int transform_path_cuda_d(const double* data_in, double* data_out, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug, bool lead_lag, double end_time = 1.) noexcept;
	/** @} */
	

	/** @defgroup transform_path_backprop_cuda_functions Transform path backprop CUDA functions
	* @{
	*/

	/**
	* @brief Backpropagation through the transform_path_cuda function
	*
	*
	* @param derivs Pointer to derivatives with respect to transformed path (row-major), size = `batch_size * transformed_length * transformed_dimension`, where
	*					`transformed_length = lead_lag ? length_ * 2 - 1` and `transformed_dimension = (lead_lag ? 2 : 1) * dimension + (time_aug ? 1 : 0)`.
	* @param data_out Pointer to output buffer (row-major, preallocated), size = `batch_size * length * dimension`.
	* @param batch_size Batch size of the paths.
	* @param dimension Dimension of the original (pre-transformation) paths.
	* @param length Length of the original (pre-transformation) paths.
	* @param time_aug Whether time augmentation was applied (default = false).
	* @param lead_lag Whether the lead-lag transform was applied (default = false).
	* @param end_time End time for time augmentation (default = 1.0).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int transform_path_backprop_cuda_f(const float* derivs, float* data_out, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug, bool lead_lag, float end_time = 1.) noexcept;
	/** @copydoc transform_path_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int transform_path_backprop_cuda_d(const double* derivs, double* data_out, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug, bool lead_lag, double end_time = 1.) noexcept;
	/** @} */

	/** @defgroup sig_kernel_cuda_functions Sig kernel CUDA functions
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
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int sig_kernel_cuda_f(const float* gram, float* out, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid = false) noexcept;
	/** @copydoc sig_kernel_cuda_f */
	[[nodiscard]] CUSIG_API int sig_kernel_cuda_d(const double* gram, double* out, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid = false) noexcept;

	/**
	* @brief Computes paired or Gram-matrix signature kernels directly from device paths for built-in static kernels.
	*
	* @param path1 Pointer to first batch of paths (row-major, on device), size = `batch1 * length1 * dimension`.
	* @param path2 Pointer to second batch of paths (row-major, on device), size = `batch2 * length2 * dimension`.
	* @param out Pointer to device output buffer: size `batch1` if `!is_gram`, or `batch1 * batch2` if `is_gram`.
	* @param batch1 Batch size of `path1`.
	* @param batch2 Batch size of `path2`.
	* @param is_gram If true, computes all-pairs Gram matrix `(batch1, batch2)`; otherwise paired `(batch1,)`.
	* @param symmetric If true (only valid when `is_gram` and `dyadic_order_1 == dyadic_order_2`), exploits `path1 == path2` symmetry.
	* @param dimension Dimension of the paths.
	* @param length1 Length of `path1`.
	* @param length2 Length of `path2`.
	* @param dyadic_order_1 Dyadic refinement for `path1`.
	* @param dyadic_order_2 Dyadic refinement for `path2`.
	* @param kernel_type Built-in static kernel id: 0 = linear/scaled-linear (`kernel_param = scale^2`), 1 = RBF (`kernel_param = 1/sigma`).
	* @param kernel_param Scalar parameter for the static kernel.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int sig_kernel_paths_cuda_f(const float* path1, const float* path2, float* out, uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, int kernel_type, float kernel_param) noexcept;
	/** @copydoc sig_kernel_paths_cuda_f */
	[[nodiscard]] CUSIG_API int sig_kernel_paths_cuda_d(const double* path1, const double* path2, double* out, uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, int kernel_type, double kernel_param) noexcept;
	/** @} */

	/** @defgroup sig_kernel_poly_cuda_functions Polynomial sig kernel CUDA functions
	* @{
	*/

	/**
	* @brief Computes polynomial signature kernels from batch gram matrices on the GPU.
	*
	* @param gram Pointer to batch gram matrix data on the device, size = `batch_size * (length1 - 1) * (length2 - 1)`.
	* @param out Pointer to device output, size = `batch_size * (return_grid ? length1 * length2 : 1)`.
	* @param state Optional device output for incoming cell coefficients, size = `2 * batch_size * (length1 - 1) * (length2 - 1) * (order + 1)`. May be null.
	* @param batch_size Number of path pairs.
	* @param dimension Path dimension, retained for API parity with sig_kernel_cuda_f.
	* @param length1 Length of the first paths.
	* @param length2 Length of the second paths.
	* @param order Highest retained polynomial degree, between 2 and 64.
	* @param return_grid Whether to return the full original-vertex grid.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int sig_kernel_poly_cuda_f(const float* gram, float* out, float* state, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t order, bool return_grid = false) noexcept;
	/** @copydoc sig_kernel_poly_cuda_f */
	[[nodiscard]] CUSIG_API int sig_kernel_poly_cuda_d(const double* gram, double* out, double* state, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t order, bool return_grid = false) noexcept;

	/**
	* @brief Backpropagates through polynomial signature kernels on the GPU.
	*
	* @param gram Pointer to batch gram matrix data on the device, size = `batch_size * (length1 - 1) * (length2 - 1)`.
	* @param gram_derivs Pointer to device gram derivatives, with the same size as `gram`.
	* @param output_derivs Pointer to device output derivatives, size = `batch_size * (return_grid ? length1 * length2 : 1)`.
	* @param state Optional incoming-coefficient state produced by sig_kernel_poly_cuda_f. If null, the state is regenerated.
	* @param batch_size Number of path pairs.
	* @param dimension Path dimension, retained for API parity.
	* @param length1 Length of the first paths.
	* @param length2 Length of the second paths.
	* @param order Highest retained polynomial degree, between 2 and 64.
	* @param return_grid Whether `output_derivs` contains full-grid derivatives.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int sig_kernel_poly_backprop_cuda_f(const float* gram, float* gram_derivs, const float* output_derivs, const float* state, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t order, bool return_grid = false) noexcept;
	/** @copydoc sig_kernel_poly_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int sig_kernel_poly_backprop_cuda_d(const double* gram, double* gram_derivs, const double* output_derivs, const double* state, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t order, bool return_grid = false) noexcept;
	/** @} */

	/** @defgroup branched_sig_kernel_polynomial_cuda_functions Infinite-depth branched kernel functions
	* @{
	*/

	/**
	* @brief Fits the scale that bounds the infinite-depth branched kernel of each path, on the GPU.
	*
	* The scale a in (0, 1] is the largest for which the prefix self-kernels of the path scaled by a do not exceed 4 - 3a^2.
	*
	* @param gram Self-increment matrices of the unscaled paths, size = `batch * segments * segments`.
	* @param fit Output, size = `batch * 2`: the scale and the index of the active prefix.
	* @param batch Number of paths.
	* @param segments Number of segments per path.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int branched_sig_kernel_polynomial_scale_cuda_f(const float* gram, float* fit, uint64_t batch, uint64_t segments) noexcept;
	/** @copydoc branched_sig_kernel_polynomial_scale_cuda_f */
	[[nodiscard]] CUSIG_API int branched_sig_kernel_polynomial_scale_cuda_d(const double* gram, double* fit, uint64_t batch, uint64_t segments) noexcept;

	/**
	* @brief Fits the same scales directly from the increments of linear features, on the GPU.
	*
	* @param increments Path increments, size = `batch * segments * dimension`.
	* @param fit Output, as for branched_sig_kernel_polynomial_scale_cuda_f.
	* @param batch Number of paths.
	* @param segments Number of segments per path.
	* @param dimension Dimension of the paths.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int branched_sig_kernel_polynomial_scale_linear_cuda_f(const float* increments, float* fit, uint64_t batch, uint64_t segments, uint64_t dimension) noexcept;
	/** @copydoc branched_sig_kernel_polynomial_scale_linear_cuda_f */
	[[nodiscard]] CUSIG_API int branched_sig_kernel_polynomial_scale_linear_cuda_d(const double* increments, double* fit, uint64_t batch, uint64_t segments, uint64_t dimension) noexcept;

	/**
	* @brief Computes the infinite-depth branched kernel from scaled increments, on the GPU.
	*
	* @param gram Increments scaled by both fitted scales, size = `batch * (length1 - 1) * (length2 - 1)`.
	* @param out Output, size = `batch * (return_grid ? length1 * length2 : 1)`.
	* @param state Optional output for backprop, size = `batch * length1 * length2`; may be null.
	* @param batch Number of path pairs.
	* @param dimension Dimension of the paths.
	* @param length1 Length of the first paths.
	* @param length2 Length of the second paths.
	* @param return_grid Whether to return values at all path vertices.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int branched_sig_kernel_polynomial_cuda_f(const float* gram, float* out, float* state, uint64_t batch, uint64_t dimension, uint64_t length1, uint64_t length2, bool return_grid) noexcept;
	/** @copydoc branched_sig_kernel_polynomial_cuda_f */
	[[nodiscard]] CUSIG_API int branched_sig_kernel_polynomial_cuda_d(const double* gram, double* out, double* state, uint64_t batch, uint64_t dimension, uint64_t length1, uint64_t length2, bool return_grid) noexcept;

	/**
	* @brief Backpropagates through branched_sig_kernel_polynomial_cuda_f.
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
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int branched_sig_kernel_polynomial_backprop_cuda_f(const float* gram, float* grad, const float* derivs, const float* state, uint64_t batch, uint64_t dimension, uint64_t length1, uint64_t length2, bool return_grid) noexcept;
	/** @copydoc branched_sig_kernel_polynomial_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int branched_sig_kernel_polynomial_backprop_cuda_d(const double* gram, double* grad, const double* derivs, const double* state, uint64_t batch, uint64_t dimension, uint64_t length1, uint64_t length2, bool return_grid) noexcept;
	/** @} */

	/** @defgroup branched_sig_kernel_polynomial_corrected_cuda_functions Corrected infinite-depth branched kernel functions
	* @{
	*/

	/**
	* @brief Fits the scale of each path for the corrected infinite-depth branched kernel, on the GPU.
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
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int branched_sig_kernel_polynomial_corrected_scale_cuda_f(const float* gen, float* fit, uint64_t batch, uint64_t segments, uint64_t dimension, uint64_t levels, uint64_t order) noexcept;
	/** @copydoc branched_sig_kernel_polynomial_corrected_scale_cuda_f */
	[[nodiscard]] CUSIG_API int branched_sig_kernel_polynomial_corrected_scale_cuda_d(const double* gen, double* fit, uint64_t batch, uint64_t segments, uint64_t dimension, uint64_t levels, uint64_t order) noexcept;

	/**
	* @brief Computes the infinite-depth branched kernel of corrected paths, on the GPU.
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
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int branched_sig_kernel_polynomial_corrected_cuda_f(const float* gen1, const float* gen2, float* out, uint64_t batch, uint64_t dimension, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool return_grid) noexcept;
	/** @copydoc branched_sig_kernel_polynomial_corrected_cuda_f */
	[[nodiscard]] CUSIG_API int branched_sig_kernel_polynomial_corrected_cuda_d(const double* gen1, const double* gen2, double* out, uint64_t batch, uint64_t dimension, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool return_grid) noexcept;

	/**
	* @brief Backpropagates through branched_sig_kernel_polynomial_corrected_cuda_f.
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
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int branched_sig_kernel_polynomial_corrected_backprop_cuda_f(const float* gen1, const float* gen2, const float* derivs, float* grad1, float* grad2, float* pull1, float* pull2, uint64_t batch, uint64_t dimension, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool return_grid) noexcept;
	/** @copydoc branched_sig_kernel_polynomial_corrected_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int branched_sig_kernel_polynomial_corrected_backprop_cuda_d(const double* gen1, const double* gen2, const double* derivs, double* grad1, double* grad2, double* pull1, double* pull2, uint64_t batch, uint64_t dimension, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool return_grid) noexcept;
	/** @} */

	/** @defgroup branched_sig_kernel_cuda_functions Branched sig kernel CUDA functions
	* @{
	*/

	/**
	* @brief Computes the depth-recursive branched signature kernel from batch gram matrices on the GPU.
	*
	* Computes the non-planar BCK branched signature kernel using the Chevyrev-Oberhauser recursion.
	* The core consumes precomputed static-kernel increments rather than path coordinates.
	*
	* @param gram Pointer to batch gram matrix data (row-major, on device), size = `batch_size * (length1 - 1) * (length2 - 1)`.
	* @param out Pointer to output buffer (row-major, preallocated, on device), size = `batch_size * (return_grid ? (((length1 - 1) << dyadic_order_1) + 1) * (((length2 - 1) << dyadic_order_2) + 1) : 1)`.
	* @param batch_size Batch size of the path pairs.
	* @param dimension Dimension of the original paths. The kernel core uses `gram`, so this is retained for API parity.
	* @param length1 Length of the first paths.
	* @param length2 Length of the second paths.
	* @param depth Truncation depth of the branched kernel recursion. If zero, the output is filled with ones.
	* @param dyadic_order_1 Dyadic refinement for the first paths.
	* @param dyadic_order_2 Dyadic refinement for the second paths.
	* @param return_grid If true, returns the final-depth grid; otherwise returns the endpoint scalar per batch item.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int branched_sig_kernel_cuda_f(const float* gram, float* out, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t depth, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid = false) noexcept;
	/** @copydoc branched_sig_kernel_cuda_f */
	[[nodiscard]] CUSIG_API int branched_sig_kernel_cuda_d(const double* gram, double* out, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t depth, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid = false) noexcept;
	/** @} */

	/** @defgroup sig_kernel_backprop_cuda_functions Sig kernel backprop CUDA functions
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
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int sig_kernel_backprop_cuda_f(const float* gram, float* out, const float* derivs, const float* k_grid, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid = false) noexcept;
	/** @copydoc sig_kernel_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int sig_kernel_backprop_cuda_d(const double* gram, double* out, const double* derivs, const double* k_grid, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid = false) noexcept;

	/**
	* @brief Fused CUDA backpropagation through paired or Gram-matrix signature kernels directly to path gradients.
	*
	* @param path1 Pointer to first batch of paths (on device), size = `batch1 * length1 * dimension`.
	* @param path2 Pointer to second batch of paths (on device), size = `batch2 * length2 * dimension`.
	* @param derivs Pointer to upstream scalar derivatives (on device): size `batch1` if `!is_gram`, or `batch1 * batch2` if `is_gram`.
	* @param grad1 Optional device output buffer for `path1` gradients (nullable if not needed), size = `batch1 * length1 * dimension`.
	* @param grad2 Optional device output buffer for `path2` gradients (nullable if not needed), size = `batch2 * length2 * dimension`.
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
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int sig_kernel_paths_backprop_cuda_f(const float* path1, const float* path2, const float* derivs, float* grad1, float* grad2, uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, int kernel_type, float kernel_param) noexcept;
	/** @copydoc sig_kernel_paths_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int sig_kernel_paths_backprop_cuda_d(const double* path1, const double* path2, const double* derivs, double* grad1, double* grad2, uint64_t batch1, uint64_t batch2, bool is_gram, bool symmetric, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t dyadic_order_1, uint64_t dyadic_order_2, int kernel_type, double kernel_param) noexcept;
	/** @} */

	/** @defgroup branched_sig_kernel_backprop_cuda_functions Branched sig kernel backprop CUDA functions
	* @{
	*/

	/**
	* @brief Backpropagates through branched_sig_kernel_cuda_f with respect to the gram matrix on the GPU.
	*
	* Computes derivatives with respect to the precomputed static-kernel increments used by the branched
	* signature kernel. Path-coordinate derivatives are handled by the Python static-kernel wrappers.
	*
	* @param gram Pointer to batch gram matrix data (row-major, on device), size = `batch_size * (length1 - 1) * (length2 - 1)`.
	* @param out Pointer to output buffer for dF/d(gram) (row-major, preallocated, on device), size = `batch_size * (length1 - 1) * (length2 - 1)`.
	* @param derivs Pointer to input derivatives (on device). If `return_grid` is false, size = `batch_size`. If `return_grid` is true, size = `batch_size * (((length1 - 1) << dyadic_order_1) + 1) * (((length2 - 1) << dyadic_order_2) + 1)`.
	* @param k_stack Optional pointer to precomputed forward grids K_0, ..., K_depth (row-major, on device). May be null. If supplied, size = `batch_size * (depth + 1) * (((length1 - 1) << dyadic_order_1) + 1) * (((length2 - 1) << dyadic_order_2) + 1)`.
	* @param batch_size Batch size of the path pairs.
	* @param dimension Dimension of the original paths. The kernel core uses `gram`, so this is retained for API parity.
	* @param length1 Length of the first paths.
	* @param length2 Length of the second paths.
	* @param depth Truncation depth of the branched kernel recursion. If zero, derivatives with respect to `gram` are zero.
	* @param dyadic_order_1 Dyadic refinement for the first paths.
	* @param dyadic_order_2 Dyadic refinement for the second paths.
	* @param return_grid If true, `derivs` is expected to be grid-sized per batch item; otherwise it has one scalar per batch item.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int branched_sig_kernel_backprop_cuda_f(const float* gram, float* out, const float* derivs, const float* k_stack, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t depth, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid = false) noexcept;
	/** @copydoc branched_sig_kernel_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int branched_sig_kernel_backprop_cuda_d(const double* gram, double* out, const double* derivs, const double* k_stack, uint64_t batch_size, uint64_t dimension, uint64_t length1, uint64_t length2, uint64_t depth, uint64_t dyadic_order_1, uint64_t dyadic_order_2, bool return_grid = false) noexcept;
	/** @} */

	/** @defgroup signature_cuda_functions Signature CUDA functions
	* @{
	*/

	/**
	* @brief Computes the truncated signatures of a batch of paths on the GPU.
	*
	* @param path Pointer to input batch path data (row-major, on device), size = `batch_size * length * dimension`.
	* @param out Pointer to output buffer (row-major, preallocated, on device), size = `batch_size * sig_length(transformed_dimension, degree)`,
	*			  where `transformed_dimension = (lead_lag ? 2 : 1) * dimension + (time_aug ? 1 : 0)`.
	* @param batch_size Batch size.
	* @param dimension Dimension of the paths.
	* @param length Length of the paths.
	* @param degree Truncation degree of the signature.
	* @param time_aug Whether to add time augmentation (default = false).
	* @param lead_lag Whether to apply the lead-lag transform (default = false).
	* @param end_time End time for time augmentation (default = 1.0).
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
	[[nodiscard]] CUSIG_API int signature_cuda_f(const float* path, float* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, bool time_aug = false, bool lead_lag = false, float end_time = 1.f, bool scalar_term = true, const float* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0, int method = 0, uint64_t ps_split = 0, bool stream = false) noexcept;
	/** @copydoc signature_cuda_f */
	[[nodiscard]] CUSIG_API int signature_cuda_d(const double* path, double* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, bool time_aug = false, bool lead_lag = false, double end_time = 1., bool scalar_term = true, const double* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0, int method = 0, uint64_t ps_split = 0, bool stream = false) noexcept;
	/** @} */

	/** @defgroup sig_backprop_cuda_functions Signature backpropagation CUDA functions
	* @{
	*/

	/**
	* @brief Backpropagates through the batch signature computation on the GPU (float).
	*
	* @param path Pointer to input batch path data (row-major, on device), size = `batch_size * length * dimension`.
	* @param out Pointer to output buffer (row-major, preallocated, on device), same size as path.
	* @param sig_derivs Pointer to dF/d(sig) (on device), size = `batch_size * sig_length(transformed_dimension, degree)`.
	* @param sig Pointer to forward signatures (on device), same size as sig_derivs. With `method=1`, this may be `nullptr` because prefix-suffix recomputes its states from the path.
	* @param batch_size Batch size.
	* @param dimension Dimension of the paths.
	* @param length Length of the paths.
	* @param degree Truncation degree of the signature.
	* @param time_aug Whether time augmentation was applied (default = false).
	* @param lead_lag Whether the lead-lag transform was applied (default = false).
	* @param end_time End time for time augmentation (default = 1.0).
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @param correction Optional segment corrections, with levels 2 through m concatenated in word order over original path channels. Null means no correction; incompatible with lead_lag.
	* @param correction_len Number of coefficients per correction row.
	* @param correction_batch_stride Stride between correction batch items, in elements; zero broadcasts.
	* @param correction_segment_stride Stride between correction segments, in elements; zero broadcasts.
	* @param method 0 for standard evaluation, 1 for prefix-suffix, or 2 for automatic selection.
	* @param ps_split With `method=1`, pass a prefix length from 1 to `degree`, or zero to select the split automatically. All other methods require zero.
	* @param stream If true, the signatures and their derivatives hold one row per segment, laid out as `signature_cuda` writes them (default = false).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int sig_backprop_cuda_f(const float* path, float* out, const float* sig_derivs, const float* sig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, bool time_aug = false, bool lead_lag = false, float end_time = 1.f, bool scalar_term = true, const float* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0, int method = 0, uint64_t ps_split = 0, bool stream = false) noexcept;
	/** @copydoc sig_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int sig_backprop_cuda_d(const double* path, double* out, const double* sig_derivs, const double* sig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, bool time_aug = false, bool lead_lag = false, double end_time = 1., bool scalar_term = true, const double* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0, int method = 0, uint64_t ps_split = 0, bool stream = false) noexcept;
	/** @} */

	/** @defgroup ew_sig_cuda_functions Exponentially weighted signature CUDA functions
	* @{
	*/

	/**
	* @brief Computes the exponentially weighted signatures of a batch of paths `X` on the GPU: the signatures up to time `t` of the
	*		paths `Y` with `dY_u = exp(-(clock_t - clock_u) * decay) dX_u`.
	*
	* @param path Pointer to path batch data (row-major, on device), size = `batch_size * length * dimension`.
	* @param decay Pointer to the diagonal blocks of the decay matrix (row-major, on device), size = `(d / b) * b * b`, or `batch_size` times that with `batch_decay`.
	* @param clock Pointer to the clock at every point, size = `length`, or `batch_size * length` with `batch_clock`.
	*				If null, the clock is uniform on `[0, end_time]`.
	* @param out Pointer to output buffer (row-major, preallocated, on device), size = `batch_size * sig_length(d, degree)`, with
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
	* @param stream Whether there is one signature per segment of the path instead of one per path (default = false).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int ew_sig_cuda_f(const float* path, const float* decay, const float* clock, float* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug = false, float end_time = 1., bool scalar_term = true, bool stream = false) noexcept;
	/** @copydoc ew_sig_cuda_f */
	[[nodiscard]] CUSIG_API int ew_sig_cuda_d(const double* path, const double* decay, const double* clock, double* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug = false, double end_time = 1., bool scalar_term = true, bool stream = false) noexcept;

	/**
	* @brief Backpropagation through the ew_sig_cuda_f function on the GPU.
	*
	* @param path Pointer to path batch data (row-major, on device), size = `batch_size * length * dimension`.
	* @param decay Pointer to the diagonal blocks of the decay matrix, as in ew_sig_cuda_f.
	* @param clock Pointer to the clock, as in ew_sig_cuda_f. May be null.
	* @param path_out Pointer to the derivatives with respect to the paths (preallocated, on device), of the size of `path`.
	* @param decay_out Pointer to the derivatives with respect to the decay (preallocated, on device), of the size of `decay`.
	* @param clock_out Pointer to the derivatives with respect to the clock (preallocated, on device), of the size of `clock`. Unused if `clock` is null.
	* @param sig_derivs Pointer to the derivatives with respect to the signatures, of the size of the output of ew_sig_cuda_f.
	* @param sig Pointer to the output of ew_sig_cuda_f.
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
	* @param stream Whether there is one signature per segment of the path instead of one per path (default = false).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int ew_sig_backprop_cuda_f(const float* path, const float* decay, const float* clock, float* path_out, float* decay_out, float* clock_out, const float* sig_derivs, const float* sig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug = false, float end_time = 1., bool scalar_term = true, bool stream = false) noexcept;
	/** @copydoc ew_sig_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int ew_sig_backprop_cuda_d(const double* path, const double* decay, const double* clock, double* path_out, double* decay_out, double* clock_out, const double* sig_derivs, const double* sig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug = false, double end_time = 1., bool scalar_term = true, bool stream = false) noexcept;
	/** @} */

	/** @defgroup sig_combine_cuda_functions Signature combine CUDA functions
	* @{
	*/

	/**
	* @brief Combines batches of truncated signatures on the GPU using Chen's identity.
	*
	* @param sig1 Pointer to batch of first signatures (row-major, on device), size = `batch_size * sig_length(dimension, degree)`.
	* @param sig2 Pointer to batch of second signatures (row-major, on device), same size as sig1.
	* @param out Pointer to output buffer (row-major, preallocated, on device), same size as sig1.
	* @param batch_size Batch size.
	* @param dimension Dimension of the underlying path space.
	* @param degree Truncation degree of the signatures.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int sig_combine_cuda_f(const float* sig1, const float* sig2, float* out, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool scalar_term = true) noexcept;
	/** @copydoc sig_combine_cuda_f */
	[[nodiscard]] CUSIG_API int sig_combine_cuda_d(const double* sig1, const double* sig2, double* out, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool scalar_term = true) noexcept;
	/** @} */

	/** @defgroup sig_combine_backprop_cuda_functions Signature combine backprop CUDA functions
	* @{
	*/

	/**
	* @brief Batch backpropagation through sig_combine on the GPU.
	*
	* @param sig_combined_deriv Pointer to input derivatives (on device), size = `batch_size * sig_length(dimension, degree)`.
	* @param sig1_deriv Pointer to output sig1 derivatives (on device, preallocated).
	* @param sig2_deriv Pointer to output sig2 derivatives (on device, preallocated).
	* @param sig1 Pointer to first signatures (on device).
	* @param sig2 Pointer to second signatures (on device).
	* @param batch_size Batch size.
	* @param dimension Dimension of the underlying path space.
	* @param degree Truncation degree of the signatures.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int sig_combine_backprop_cuda_f(const float* sig_combined_deriv, float* sig1_deriv, float* sig2_deriv, const float* sig1, const float* sig2, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool scalar_term = true) noexcept;
	/** @copydoc sig_combine_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int sig_combine_backprop_cuda_d(const double* sig_combined_deriv, double* sig1_deriv, double* sig2_deriv, const double* sig1, const double* sig2, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool scalar_term = true) noexcept;
	/** @} */

	/** @defgroup sig_to_log_sig_cuda_functions Sig to log sig CUDA functions
	* @{
	*/

	/**
	* @brief Converts a batch of signatures to log signatures on the GPU using the specified method.
	*
	* @param sig Pointer to batch of input signatures (on device), size = `batch_size * sig_length(dimension, degree)`.
	* @param out Pointer to output buffer (on device, preallocated).
	* @param batch_size Batch size.
	* @param dimension Dimension of the underlying path space.
	* @param degree Truncation degree of the signature.
	* @param method Method for log signature computation (0, 1, or 2).
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int sig_to_log_sig_cuda_f(const float* sig, float* out, uint64_t batch_size, uint64_t dimension, uint64_t degree, int method, bool scalar_term = true) noexcept;
	/** @copydoc sig_to_log_sig_cuda_f */
	[[nodiscard]] CUSIG_API int sig_to_log_sig_cuda_d(const double* sig, double* out, uint64_t batch_size, uint64_t dimension, uint64_t degree, int method, bool scalar_term = true) noexcept;
	/** @} */

	/** @defgroup sig_to_log_sig_backprop_cuda_functions Sig to log sig backprop CUDA functions
	* @{
	*/

	/**
	* @brief Backpropagates through the sig_to_log_sig_cuda function.
	*
	* @param sig Pointer to batch of input signatures (on device), size = `batch_size * sig_length(dimension, degree)`.
	* @param out Pointer to output buffer (on device, preallocated), size = `batch_size * sig_length(dimension, degree)`.
	* @param log_sig_derivs Pointer to dF/d(log_sig) (on device).
	* @param batch_size Batch size.
	* @param dimension Dimension of the underlying path space.
	* @param degree Truncation degree of the signature.
	* @param method Method for log signature computation (0, 1, or 2).
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int sig_to_log_sig_backprop_cuda_f(const float* sig, float* out, const float* log_sig_derivs, uint64_t batch_size, uint64_t dimension, uint64_t degree, int method, bool scalar_term = true) noexcept;
	/** @copydoc sig_to_log_sig_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int sig_to_log_sig_backprop_cuda_d(const double* sig, double* out, const double* log_sig_derivs, uint64_t batch_size, uint64_t dimension, uint64_t degree, int method, bool scalar_term = true) noexcept;
	/** @} */

	/** @defgroup prepare_log_sig_cuda_functions Prepare log sig CUDA functions
	* @{
	*/

	/**
	* @brief Prepares GPU-side data structures needed for log signature methods 1, 2, and 3.
	*
	* @param dimension Dimension of the underlying path space.
	* @param degree Truncation degree.
	* @param method Method (1, 2, or 3).
	* @param use_disk If true, check the shared disk cache before computing, and save to disk if not found.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int prepare_log_sig_cuda(uint64_t dimension, uint64_t degree, int method, bool use_disk = false) noexcept;
	/** @} */

	/** @defgroup sig_coef_cuda_functions Sig coef CUDA functions
	* @{
	*/

	/**
	* @brief Computes signature coefficients for a batch of paths on the GPU.
	*
	* @param path Pointer to input batch path data (row-major, on device), size = `batch_size * length * dimension`.
	* @param out Pointer to output buffer (on device, preallocated).
	* @param multi_idx Pointer to flattened multi-indices (on host).
	* @param num_multi_idx Number of multi-indices (words).
	* @param degrees Pointer to degree of each multi-index (on host), size = `num_multi_idx`.
	* @param batch_size Batch size.
	* @param dimension Dimension of the paths.
	* @param length Length of the paths.
	* @param time_aug Whether to add time augmentation (default = false).
	* @param lead_lag Whether to apply the lead-lag transform (default = false).
	* @param end_time End time for time augmentation (default = 1.0).
	* @param prefixes If true, output all prefix coefficients; if false, output only the final coefficient (default = false).
	* @param method Coefficient algorithm: 0 for Horner, 1 for prefix-suffix (default).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int sig_coef_cuda_f(const float* path, float* out, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug = false, bool lead_lag = false, float end_time = 1., bool prefixes = false, int method = 1) noexcept;
	/** @copydoc sig_coef_cuda_f */
	[[nodiscard]] CUSIG_API int sig_coef_cuda_d(const double* path, double* out, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug = false, bool lead_lag = false, double end_time = 1., bool prefixes = false, int method = 1) noexcept;
	/** @} */

	/** @defgroup sig_coef_backprop_cuda_functions Sig coef backprop CUDA functions
	* @{
	*/

	/**
	* @brief Backpropagates through sig_coef_cuda on the GPU.
	*
	* @param path Pointer to input batch path data (row-major, on device), size = `batch_size * length * dimension`.
	* @param out Pointer to output buffer (on device, preallocated), size = `batch_size * length * dimension`.
	* @param coefs Device pointer to prefix coefficients. The prefix-suffix method accepts nullptr for one derivative per complete word.
	* @param derivs Device pointer to one derivative per prefix coefficient, or one per requested word and path when coefs is nullptr.
	* @param multi_idx Pointer to flattened multi-indices (on host).
	* @param num_multi_idx Number of multi-indices (words).
	* @param degrees Pointer to degree of each multi-index (on host), size = `num_multi_idx`.
	* @param batch_size Batch size.
	* @param dimension Dimension of the paths.
	* @param length Length of the paths.
	* @param time_aug Whether to add time augmentation (default = false).
	* @param lead_lag Whether to apply the lead-lag transform (default = false).
	* @param end_time End time for time augmentation (default = 1.0).
	* @param method Coefficient algorithm: 0 for Horner, 1 for prefix-suffix (default).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int sig_coef_backprop_cuda_f(const float* path, float* out, const float* coefs, const float* derivs, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug = false, bool lead_lag = false, float end_time = 1., int method = 1) noexcept;
	/** @copydoc sig_coef_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int sig_coef_backprop_cuda_d(const double* path, double* out, const double* coefs, const double* derivs, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug = false, bool lead_lag = false, double end_time = 1., int method = 1) noexcept;
	/** @} */

	/** @defgroup log_sig_combine_cuda_functions Log sig combine CUDA functions
	* @{
	*/

	/**
	* @brief Combines batches of truncated log-signatures on the GPU using the BCH formula.
	*
	* @param log_sig1 Pointer to batch of first log-signatures (on device), size = `batch_size * log_sig_length(dimension, degree)`.
	* @param log_sig2 Pointer to batch of second log-signatures (on device), same size as log_sig1.
	* @param out Pointer to output buffer (on device, preallocated), same size as log_sig1.
	* @param batch_size Batch size.
	* @param dimension Dimension of the underlying path space.
	* @param degree Truncation degree of the log-signatures.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int log_sig_combine_cuda_f(const float* log_sig1, const float* log_sig2, float* out, uint64_t batch_size, uint64_t dimension, uint64_t degree) noexcept;
	/** @copydoc log_sig_combine_cuda_f */
	[[nodiscard]] CUSIG_API int log_sig_combine_cuda_d(const double* log_sig1, const double* log_sig2, double* out, uint64_t batch_size, uint64_t dimension, uint64_t degree) noexcept;
	/** @} */

	/** @defgroup log_sig_combine_backprop_cuda_functions Log sig combine backprop CUDA functions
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
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int log_sig_combine_backprop_cuda_f(const float* d_out, float* d_ls1, float* d_ls2,
		const float* ls1, const float* ls2, uint64_t batch_size, uint64_t dimension, uint64_t degree) noexcept;
	/** @copydoc log_sig_combine_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int log_sig_combine_backprop_cuda_d(const double* d_out, double* d_ls1, double* d_ls2,
		const double* ls1, const double* ls2, uint64_t batch_size, uint64_t dimension, uint64_t degree) noexcept;
	/** @} */

	/** @defgroup logsig_to_sig_cuda_functions Log-signature to signature (tensor exp) CUDA functions
	* @{
	*/
	/**
	* @brief Converts log signatures to signatures. Prepare the selected method first, except method 0.
	* @param log_sig Input log signatures; per item, method 0 uses sig_length(dimension, degree) - !scalar_term entries and methods 1 or 2 use log_sig_length(dimension, degree).
	* @param out Preallocated signatures, size batch_size * (sig_length(dimension, degree) - !scalar_term), using the transformed dimension.
	* @param batch_size Number of independent batch items.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param degree Truncation degree.
	* @param method Log-signature coordinates: 0 expanded, 1 Lyndon-word, 2 Lyndon-basis.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int logsig_to_sig_cuda_f(const float* log_sig, float* out,
		uint64_t batch_size, uint64_t dimension, uint64_t degree, int method, bool scalar_term = true) noexcept;
	/** @copydoc logsig_to_sig_cuda_f */
	[[nodiscard]] CUSIG_API int logsig_to_sig_cuda_d(const double* log_sig, double* out,
		uint64_t batch_size, uint64_t dimension, uint64_t degree, int method, bool scalar_term = true) noexcept;

	/**
	* @brief Backpropagates through logsig_to_sig with respect to the log signature.
	* @param log_sig Input log signatures; per item, method 0 uses sig_length(dimension, degree) - !scalar_term entries and methods 1 or 2 use log_sig_length(dimension, degree).
	* @param d_logsig Preallocated log-signature gradients; per item, method 0 uses sig_length(dimension, degree) - !scalar_term entries and methods 1 or 2 use log_sig_length(dimension, degree).
	* @param d_sig Preallocated gradient buffer, size batch_size * (sig_length(dimension, degree) - !scalar_term).
	* @param batch_size Number of independent batch items.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param degree Truncation degree.
	* @param method Log-signature coordinates: 0 expanded, 1 Lyndon-word, 2 Lyndon-basis.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int logsig_to_sig_backprop_cuda_f(const float* log_sig, float* d_logsig, const float* d_sig,
		uint64_t batch_size, uint64_t dimension, uint64_t degree, int method, bool scalar_term = true) noexcept;
	/** @copydoc logsig_to_sig_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int logsig_to_sig_backprop_cuda_d(const double* log_sig, double* d_logsig, const double* d_sig,
		uint64_t batch_size, uint64_t dimension, uint64_t degree, int method, bool scalar_term = true) noexcept;
	/** @} */

	/** @defgroup log_sig_from_path_cuda_functions Log-signature from path CUDA functions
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
	* @param stream If true, write one row per segment instead of only the final result, `length - 1` rows for each path.
	*				Row `t` is the result for the first `t + 2` points (default = false).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int log_sig_from_path_cuda_f(const float* path, float* out,
		uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t degree, bool stream = false) noexcept;
	/** @copydoc log_sig_from_path_cuda_f */
	[[nodiscard]] CUSIG_API int log_sig_from_path_cuda_d(const double* path, double* out,
		uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t degree, bool stream = false) noexcept;

	/**
	* @brief Backpropagates through direct BCH path computation. Prepare method 3 first.
	* @param d_out Input cotangents, with the same layout as the forward output.
	* @param d_path Preallocated path gradients, size batch_size * length * dimension.
	* @param path Row-major input paths, size batch_size * length * dimension.
	* @param batch_size Number of independent batch items.
	* @param length Number of points in each input path.
	* @param dimension Dimension of the input path before transformations requested by this call.
	* @param degree Truncation degree.
	* @param stream If true, the derivatives hold one row per segment, laid out as `log_sig_from_path_cuda` writes them (default = false).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int log_sig_from_path_backprop_cuda_f(const float* d_out, float* d_path, const float* path,
		uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t degree, bool stream = false) noexcept;
	/** @copydoc log_sig_from_path_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int log_sig_from_path_backprop_cuda_d(const double* d_out, double* d_path, const double* path,
		uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t degree, bool stream = false) noexcept;
	/** @} */

	/** @defgroup clear_cache_cuda_functions Clear cache CUDA functions
	* @{
	*/

	/**
	* @brief Clears all GPU-side cached data for log signature computation.
	*
	* @param use_disk If true, also delete the shared disk cache.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int clear_cache_cuda(bool use_disk = false) noexcept;
	/** @} */

	/** @defgroup set_cache_dir_cuda_functions Set cache dir CUDA functions
	* @{
	*/

	/**
	* @brief Sets the disk cache directory for CUDA log signature data.
	*
	* This should match the directory used by cpsig, as both libraries
	* share the same disk cache format.
	*
	* @param dir Path to the cache directory.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int set_cache_dir_cuda(const char* dir) noexcept;
	/** @} */

	/** @defgroup branched_sig_coef_cuda_functions Branched signature coefficient CUDA functions
	* @{
	*/

	/**
	* @brief Prepares a sparse coefficient cache on the active CUDA device.
	*
	* @param tree_data Serialized requested trees and ordered forests in host memory.
	* @param tree_data_len Number of uint64_t values in `tree_data`.
	* @param data_dimension Dimension of the unaugmented path.
	* @param dimension Dimension after time or lead-lag augmentation.
	* @param max_nodes Maximum number of nodes in the requested basis elements.
	* @param planar Whether the data uses the planar MKW basis rather than the non-planar BCK basis.
	* @param use_disk Whether to persist and load the shared host-side sparse plan.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int prepare_branched_sig_coef_cuda(const uint64_t* tree_data, uint64_t tree_data_len, uint64_t data_dimension, uint64_t dimension, uint64_t max_nodes, bool planar = false, bool use_disk = false) noexcept;

	/**
	* @brief Computes selected branched signature coefficients on the GPU.
	*
	* Call prepare_branched_sig_coef_cuda with matching arguments on the active
	* CUDA device before this function.
	*
	* @param path Input paths on device, size = `batch_size * length * dimension`.
	* @param out Output coefficients on device, size = `batch_size * tree_data[0]`.
	* @param tree_data Serialized requested trees passed to preparation.
	* @param tree_data_len Number of uint64_t values in `tree_data`.
	* @param batch_size Number of paths.
	* @param dimension Dimension of the input paths.
	* @param length Number of points in each input path.
	* @param max_nodes Maximum number of nodes in the requested basis elements.
	* @param time_aug Whether to append time as the last channel.
	* @param lead_lag Whether to apply the lead-lag transform.
	* @param end_time Final value of the time channel.
	* @param planar Whether the data uses the planar MKW basis rather than the non-planar BCK basis.
	* @param correction Optional log-signature correction data on device.
	* @param correction_len Number of correction values per segment.
	* @param correction_batch_stride Correction stride between paths.
	* @param correction_segment_stride Correction stride between segments.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int branched_sig_coef_cuda_f(const float* path, float* out, const uint64_t* tree_data, uint64_t tree_data_len, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, bool time_aug = false, bool lead_lag = false, float end_time = 1.f, bool planar = false, const float* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0) noexcept;
	/** @copydoc branched_sig_coef_cuda_f */
	[[nodiscard]] CUSIG_API int branched_sig_coef_cuda_d(const double* path, double* out, const uint64_t* tree_data, uint64_t tree_data_len, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, bool time_aug = false, bool lead_lag = false, double end_time = 1., bool planar = false, const double* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0) noexcept;
	/** @} */

	/** @defgroup branched_sig_coef_backprop_cuda_functions Branched signature coefficient backprop CUDA functions
	* @{
	*/

	/**
	* @brief Backpropagates selected branched signature coefficients to path coordinates on the GPU.
	*
	* @param path Input paths on device, size = `batch_size * length * dimension`.
	* @param out Output path derivatives on device, with the same size as `path`.
	* @param coefs Coefficients returned by branched_sig_coef_cuda_f.
	* @param derivs Derivatives with respect to `coefs`.
	* @param tree_data Serialized requested trees passed to the forward call.
	* @param tree_data_len Number of uint64_t values in `tree_data`.
	* @param batch_size Number of paths.
	* @param dimension Dimension of the input paths.
	* @param length Number of points in each input path.
	* @param max_nodes Maximum number of nodes in the requested basis elements.
	* @param time_aug Whether the forward pass appended time as the last channel.
	* @param lead_lag Whether the forward pass applied the lead-lag transform.
	* @param end_time Final value of the time channel.
	* @param planar Whether the data uses the planar MKW basis rather than the non-planar BCK basis.
	* @param correction Optional log-signature correction data on device.
	* @param correction_len Number of correction values per segment.
	* @param correction_batch_stride Correction stride between paths.
	* @param correction_segment_stride Correction stride between segments.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int branched_sig_coef_backprop_cuda_f(const float* path, float* out, const float* coefs, const float* derivs, const uint64_t* tree_data, uint64_t tree_data_len, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, bool time_aug = false, bool lead_lag = false, float end_time = 1.f, bool planar = false, const float* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0) noexcept;
	/** @copydoc branched_sig_coef_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int branched_sig_coef_backprop_cuda_d(const double* path, double* out, const double* coefs, const double* derivs, const uint64_t* tree_data, uint64_t tree_data_len, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, bool time_aug = false, bool lead_lag = false, double end_time = 1., bool planar = false, const double* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0) noexcept;
	/** @} */

	/** @defgroup branched_sig_cuda_functions Branched signature CUDA functions
	* @{
	*/

	/**
	* @brief Prepares the branched-signature cache on the active CUDA device.
	*
	* @param dimension Dimension after time or lead-lag augmentation.
	* @param max_nodes Maximum number of nodes in the branched-signature basis.
	* @param planar Whether to prepare the planar MKW basis rather than the non-planar BCK basis.
	* @param use_disk Whether to persist and load the shared host-side cache tables.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int prepare_branched_sig_cuda(uint64_t dimension, uint64_t max_nodes, bool planar = false, bool use_disk = false) noexcept;

	/**
	* @brief Computes branched signatures of paths. Call prepare_branched_sig_cuda first.
	* @param path Row-major input paths, size batch_size * length * dimension.
	* @param out Preallocated signatures, size batch_size * (branched_sig_length(dimension, max_nodes, planar) - !scalar_term), using the transformed dimension.
	* @param batch_size Number of independent batch items.
	* @param dimension Dimension of the input path before transformations requested by this call.
	* @param length Number of points in each input path.
	* @param max_nodes Maximum number of nodes in the branched basis.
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
	[[nodiscard]] CUSIG_API int branched_sig_cuda_f(const float* path, float* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, bool time_aug = false, bool lead_lag = false, float end_time = 1.f, bool planar = false, bool scalar_term = true, const float* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0, bool stream = false) noexcept;
	/** @copydoc branched_sig_cuda_f */
	[[nodiscard]] CUSIG_API int branched_sig_cuda_d(const double* path, double* out, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, bool time_aug = false, bool lead_lag = false, double end_time = 1., bool planar = false, bool scalar_term = true, const double* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0, bool stream = false) noexcept;

	/**
	* @brief Combines branched signatures using the prepared coproduct.
	* @param bsig1 Input signature buffer, size batch_size * (branched_sig_length(dimension, max_nodes, planar) - !scalar_term).
	* @param bsig2 Input signature buffer, size batch_size * (branched_sig_length(dimension, max_nodes, planar) - !scalar_term).
	* @param out Preallocated signatures, size batch_size * (branched_sig_length(dimension, max_nodes, planar) - !scalar_term), using the transformed dimension.
	* @param batch_size Number of independent batch items.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param max_nodes Maximum number of nodes in the branched basis.
	* @param planar Whether to use the planar MKW basis instead of the non-planar BCK basis.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int branched_sig_combine_cuda_f(const float* bsig1, const float* bsig2, float* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool planar = false, bool scalar_term = true) noexcept;
	/** @copydoc branched_sig_combine_cuda_f */
	[[nodiscard]] CUSIG_API int branched_sig_combine_cuda_d(const double* bsig1, const double* bsig2, double* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool planar = false, bool scalar_term = true) noexcept;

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
	* @param planar Whether to use the planar MKW basis instead of the non-planar BCK basis.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int branched_sig_combine_backprop_cuda_f(const float* bsig1, const float* bsig2, const float* derivs, float* out1, float* out2, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool planar = false, bool scalar_term = true) noexcept;
	/** @copydoc branched_sig_combine_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int branched_sig_combine_backprop_cuda_d(const double* bsig1, const double* bsig2, const double* derivs, double* out1, double* out2, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool planar = false, bool scalar_term = true) noexcept;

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
	* @param time_aug Whether to include time augmentation.
	* @param lead_lag Whether to include the lead-lag transform.
	* @param end_time End time for time augmentation.
	* @param planar Whether to use the planar MKW basis instead of the non-planar BCK basis.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @param correction Optional segment corrections, with levels 2 through m concatenated in word order over original path channels. Null means no correction; incompatible with lead_lag.
	* @param correction_len Number of coefficients per correction row.
	* @param correction_batch_stride Stride between correction batch items, in elements; zero broadcasts.
	* @param correction_segment_stride Stride between correction segments, in elements; zero broadcasts.
	* @param stream If true, the signatures and their derivatives hold one row per segment, laid out as `branched_sig_cuda` writes them (default = false).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int branched_sig_backprop_cuda_f(const float* path, float* out, const float* bsig_derivs, const float* bsig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, bool time_aug = false, bool lead_lag = false, float end_time = 1.f, bool planar = false, bool scalar_term = true, const float* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0, bool stream = false) noexcept;
	/** @copydoc branched_sig_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int branched_sig_backprop_cuda_d(const double* path, double* out, const double* bsig_derivs, const double* bsig, uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t max_nodes, bool time_aug = false, bool lead_lag = false, double end_time = 1., bool planar = false, bool scalar_term = true, const double* correction = nullptr, uint64_t correction_len = 0, uint64_t correction_batch_stride = 0, uint64_t correction_segment_stride = 0, bool stream = false) noexcept;
	/** @} */

	/** @defgroup branched_log_sig_cuda_functions Branched log signature CUDA functions
	* @{
	*/
	/**
	* @brief Prepares the branched-signature and derived branched-log caches on the active CUDA device.
	* @param method Branched log-signature method in the range 0 to 3. Methods 1 to 3 require planar=true. Method 3 supports max_nodes up to 20.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param max_nodes Maximum number of nodes in the branched basis.
	* @param planar Whether to use the planar MKW basis instead of the non-planar BCK basis.
	* @param use_disk Whether to load and save prepared tables in the disk cache.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int prepare_branched_log_sig_cuda(uint64_t dimension, uint64_t max_nodes, int method, bool planar = false, bool use_disk = false) noexcept;

	/**
	* @brief Converts branched signatures to expanded or compressed logarithms. Prepare the selected method first.
	* @param bsig Input signature buffer, size batch_size * (branched_sig_length(dimension, max_nodes, planar) - !scalar_term).
	* @param out Preallocated logarithms; method 0 matches bsig, while methods 1 or 2 use batch_size * branched_log_sig_length(dimension, max_nodes, true) entries.
	* @param batch_size Number of independent batch items.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param max_nodes Maximum number of nodes in the branched basis.
	* @param method Branched-log method: 0 expanded, 1 or 2 compressed planar MKW. Conversion does not accept method 3.
	* @param planar Whether to use the planar MKW basis instead of the non-planar BCK basis.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int branched_sig_to_log_sig_cuda_f(const float* bsig, float* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, int method, bool planar = false, bool scalar_term = true) noexcept;
	/** @copydoc branched_sig_to_log_sig_cuda_f */
	[[nodiscard]] CUSIG_API int branched_sig_to_log_sig_cuda_d(const double* bsig, double* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, int method, bool planar = false, bool scalar_term = true) noexcept;

	/**
	* @brief Backpropagates through branched_sig_to_log_sig to its input.
	* @param bsig Input signature buffer, size batch_size * (branched_sig_length(dimension, max_nodes, planar) - !scalar_term).
	* @param derivs Input cotangents, with the same layout as the forward output.
	* @param out Preallocated gradients, with the same layout as bsig.
	* @param batch_size Number of independent batch items.
	* @param dimension Path dimension; include any augmentation already applied to input features.
	* @param max_nodes Maximum number of nodes in the branched basis.
	* @param method Branched-log method: 0 expanded, 1 or 2 compressed planar MKW. Conversion does not accept method 3.
	* @param planar Whether to use the planar MKW basis instead of the non-planar BCK basis.
	* @param scalar_term Whether signature buffers include the leading scalar entry. If false, subtract one from each expanded signature buffer length.
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int branched_sig_to_log_sig_backprop_cuda_f(const float* bsig, const float* derivs, float* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, int method, bool planar = false, bool scalar_term = true) noexcept;
	/** @copydoc branched_sig_to_log_sig_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int branched_sig_to_log_sig_backprop_cuda_d(const double* bsig, const double* derivs, double* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, int method, bool planar = false, bool scalar_term = true) noexcept;

	/** @brief Computes planar method 3 directly from a path.
	* @param path Row-major input paths, size batch_size * length * dimension.
	* @param out Preallocated compressed planar logarithms, size batch_size * branched_log_sig_length(dimension, max_nodes, true).
	* @param batch_size Number of independent batch items.
	* @param length Number of points in each input path.
	* @param dimension Dimension of the input path before transformations requested by this call.
	* @param max_nodes Maximum number of nodes in the branched basis.
	* @param stream If true, write one row per segment instead of only the final result, `length - 1` rows for each path.
	*				Row `t` is the result for the first `t + 2` points (default = false).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int branched_log_sig_from_path_cuda_f(const float* path, float* out, uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t max_nodes, bool stream = false) noexcept;
	/** @copydoc branched_log_sig_from_path_cuda_f */
	[[nodiscard]] CUSIG_API int branched_log_sig_from_path_cuda_d(const double* path, double* out, uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t max_nodes, bool stream = false) noexcept;

	/**
	* @brief Backpropagates through direct planar MKW BCH path computation.
	* @param derivs Input cotangents, with the same layout as the forward output.
	* @param path_derivs Preallocated path gradients, size batch_size * length * dimension.
	* @param path Row-major input paths, size batch_size * length * dimension.
	* @param batch_size Number of independent batch items.
	* @param length Number of points in each input path.
	* @param dimension Dimension of the input path before transformations requested by this call.
	* @param max_nodes Maximum number of nodes in the branched basis.
	* @param stream If true, the derivatives hold one row per segment, laid out as `branched_log_sig_from_path_cuda` writes them (default = false).
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int branched_log_sig_from_path_backprop_cuda_f(const float* derivs, float* path_derivs, const float* path, uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t max_nodes, bool stream = false) noexcept;
	/** @copydoc branched_log_sig_from_path_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int branched_log_sig_from_path_backprop_cuda_d(const double* derivs, double* path_derivs, const double* path, uint64_t batch_size, uint64_t length, uint64_t dimension, uint64_t max_nodes, bool stream = false) noexcept;

	/**
	* @brief Append or prepend a linear segment to planar method-2/3 log coordinates on CUDA.
	* Requires method-3 preparation.
	* @param logsig Input log coordinates.
	* @param displacement Segment displacement.
	* @param out Output log coordinates.
	* @param batch_size Number of batch items.
	* @param dimension Number of channels.
	* @param max_nodes Truncation degree.
	* @param prepend If true, prepend the segment.
	* @return Status code, zero on success.
	*/
	[[nodiscard]] CUSIG_API int branched_log_sig_join_cuda_f(const float* logsig, const float* displacement, float* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool prepend) noexcept;
	/** @copydoc branched_log_sig_join_cuda_f */
	[[nodiscard]] CUSIG_API int branched_log_sig_join_cuda_d(const double* logsig, const double* displacement, double* out, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool prepend) noexcept;
	/**
	* @brief Backpropagate through a planar branched log signature join on CUDA.
	* @param derivs Output derivatives.
	* @param d_logsig Input log coordinate derivatives.
	* @param d_displacement Displacement derivatives.
	* @param logsig Input log coordinates.
	* @param displacement Segment displacement.
	* @param batch_size Number of batch items.
	* @param dimension Number of channels.
	* @param max_nodes Truncation degree.
	* @param prepend If true, prepend the segment.
	* @return Status code, zero on success.
	*/
	[[nodiscard]] CUSIG_API int branched_log_sig_join_backprop_cuda_f(const float* derivs, float* d_logsig, float* d_displacement, const float* logsig, const float* displacement, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool prepend) noexcept;
	/** @copydoc branched_log_sig_join_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int branched_log_sig_join_backprop_cuda_d(const double* derivs, double* d_logsig, double* d_displacement, const double* logsig, const double* displacement, uint64_t batch_size, uint64_t dimension, uint64_t max_nodes, bool prepend) noexcept;
	/** @} */

	/** @defgroup linear_sig_cuda_functions Linear sig CUDA functions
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
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int linear_sig_cuda_f(const float* displacement, float* out, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool scalar_term = true) noexcept;
	/** @copydoc linear_sig_cuda_f */
	[[nodiscard]] CUSIG_API int linear_sig_cuda_d(const double* displacement, double* out, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool scalar_term = true) noexcept;
	/** @} */

	/** @defgroup sig_join_cuda_functions Sig join CUDA functions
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
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int sig_join_cuda_f(const float* sig, const float* displacement, float* out, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool prepend = false, bool scalar_term = true) noexcept;
	/** @copydoc sig_join_cuda_f */
	[[nodiscard]] CUSIG_API int sig_join_cuda_d(const double* sig, const double* displacement, double* out, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool prepend = false, bool scalar_term = true) noexcept;
	/** @} */

	/** @defgroup sig_join_backprop_cuda_functions Sig join backprop CUDA functions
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
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int sig_join_backprop_cuda_f(const float* d_out, float* d_sig, float* d_displacement, const float* sig, const float* displacement, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool prepend = false, bool scalar_term = true) noexcept;
	/** @copydoc sig_join_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int sig_join_backprop_cuda_d(const double* d_out, double* d_sig, double* d_displacement, const double* sig, const double* displacement, uint64_t batch_size, uint64_t dimension, uint64_t degree, bool prepend = false, bool scalar_term = true) noexcept;
	/** @} */

	/** @defgroup log_sig_join_cuda_functions Log sig join CUDA functions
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
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int log_sig_join_cuda_f(const float* log_sig, const float* displacement, float* out, uint64_t batch_size, uint64_t dimension, uint64_t degree) noexcept;
	/** @copydoc log_sig_join_cuda_f */
	[[nodiscard]] CUSIG_API int log_sig_join_cuda_d(const double* log_sig, const double* displacement, double* out, uint64_t batch_size, uint64_t dimension, uint64_t degree) noexcept;
	/** @} */

	/** @defgroup log_sig_join_backprop_cuda_functions Log sig join backprop CUDA functions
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
	* @return Status code (0 = success).
	*/
	[[nodiscard]] CUSIG_API int log_sig_join_backprop_cuda_f(const float* d_out, float* d_logsig, float* d_displacement, const float* log_sig, const float* displacement, uint64_t batch_size, uint64_t dimension, uint64_t degree) noexcept;
	/** @copydoc log_sig_join_backprop_cuda_f */
	[[nodiscard]] CUSIG_API int log_sig_join_backprop_cuda_d(const double* d_out, double* d_logsig, double* d_displacement, const double* log_sig, const double* displacement, uint64_t batch_size, uint64_t dimension, uint64_t degree) noexcept;
	/** @} */

	/** @brief Release all cached device allocations and the CUDA stream pool. Synchronizes the device first. Idempotent. */
	CUSIG_API void cusig_shutdown() noexcept;
}
