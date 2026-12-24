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

#pragma once

#include "cu_disk_cache.h"
#include "common/cu_utils.h"
#include "preparation/log_sig/bch_cache.h"
#include "preparation/log_sig/log_sig_cache.h"
#include "preparation/log_sig/lyndon_words.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

struct CUDACommutatorView {
	const uint32_t* row_output = nullptr;
	const uint32_t* ptr = nullptr;
	const uint32_t* i = nullptr;
	const uint32_t* j = nullptr;
	const int* value = nullptr;

	bool balanced() const noexcept { return row_output != nullptr; }

#ifdef __CUDACC__
	template<bool use_balanced_rows>
	__device__ __forceinline__ uint32_t output(uint64_t row) const {
		if constexpr (use_balanced_rows)
			return row_output[row];
		return static_cast<uint32_t>(row);
	}
#endif
};

struct CUDACommutatorPlan {
	CudaBuf<uint32_t> storage;
	CUDACommutatorView balanced_view;
	bool use_for_dense = false;
	bool use_for_linear = false;

	explicit operator bool() const noexcept { return storage.get() != nullptr; }
};

struct CUDABchCache {
	CudaBuf<BchOperation> d_bch_operations;
	CudaBuf<BchRange> d_bch_ranges;
	CUDACommutatorPlan commutator_plan;
	CudaBuf<uint32_t> linear_forward_storage;
	CUDACommutatorView linear_forward;
	CudaBuf<uint64_t> d_linear_range;
	uint64_t m2 = 0;
	uint64_t m = 0;
	uint64_t linear_dense_forward_work = 0;
	uint64_t linear_active_forward_work = 0;
	uint64_t linear_zero_work = 0;
	CudaBuf<uint32_t> d_comm_k_ptr;
	CudaBuf<uint32_t> d_comm_k_i;
	CudaBuf<uint32_t> d_comm_k_j;
	CudaBuf<int> d_comm_k_val;
	CudaBuf<uint32_t> d_comm_a_ptr;
	CudaBuf<uint32_t> d_comm_a_k;
	CudaBuf<uint32_t> d_comm_a_partner;
	CudaBuf<int> d_comm_a_signed_c;
	CudaBuf<uint64_t> d_linear_a_ptr;
	CudaBuf<uint32_t> d_linear_a_ptr32;
	CudaBuf<uint32_t> d_linear_a_idx;

	CUDABchCache() = default;
	CUDABchCache(const CUDABchCache&) = delete;
	CUDABchCache& operator=(const CUDABchCache&) = delete;
	CUDABchCache(CUDABchCache&&) noexcept = default;
	CUDABchCache& operator=(CUDABchCache&&) noexcept = default;

	CUDACommutatorView commutator_view() const noexcept {
		return { nullptr, d_comm_k_ptr.get(), d_comm_k_i.get(),
			d_comm_k_j.get(), d_comm_k_val.get() };
	}

	CUDACommutatorView commutator_view_(bool use_balanced) const noexcept {
		if (use_balanced)
			return commutator_plan.balanced_view;
		return commutator_view();
	}

	CUDACommutatorView dense_commutator_view() const noexcept {
		return commutator_view_(
			commutator_plan && commutator_plan.use_for_dense);
	}

	CUDACommutatorView linear_commutator_view() const noexcept {
		return commutator_view_(
			commutator_plan && commutator_plan.use_for_linear);
	}
};

struct CUDALogSigCache {
	CudaBuf<uint64_t> d_lyndon_idx;
	uint64_t log_sig_len = 0;
	CudaBuf<uint64_t> d_level_index;
	uint64_t sig_len = 0;
	uint64_t buff1_len = 0;
	unsigned int threads_per_block = 32;
	LogSigMethod method = LogSigMethod::Expanded;

	CudaBuf<int> d_sparse_vals;
	CudaBuf<uint64_t> d_sparse_cols;
	CudaBuf<uint64_t> d_sparse_row_ptr;
	CudaBuf<int> d_sparse_vals_t;
	CudaBuf<uint64_t> d_sparse_cols_t;
	CudaBuf<uint64_t> d_sparse_row_ptr_t;
	std::unique_ptr<CUDABchCache> bch;

	// Lazily cached expansion matrices for logsig_to_sig methods 1 and 2.
	CudaBuf<float> d_expand_m1_f;
	CudaBuf<double> d_expand_m1_d;
	CudaBuf<float> d_expand_m2_f;
	CudaBuf<double> d_expand_m2_d;

	CUDALogSigCache() = default;
	CUDALogSigCache(const CUDALogSigCache&) = delete;
	CUDALogSigCache& operator=(const CUDALogSigCache&) = delete;
	CUDALogSigCache(CUDALogSigCache&&) noexcept = default;
	CUDALogSigCache& operator=(CUDALogSigCache&&) noexcept = default;

	template<typename T>
	CudaBuf<T>& expand_matrix_slot(LogSigMethod exp_method) noexcept {
		if constexpr (std::is_same_v<T, float>)
			return exp_method == LogSigMethod::LyndonBasis ? d_expand_m2_f : d_expand_m1_f;
		else
			return exp_method == LogSigMethod::LyndonBasis ? d_expand_m2_d : d_expand_m1_d;
	}
};

struct CuLogSigCacheKey {
	int device = 0;
	uint64_t dimension = 0;
	uint64_t degree = 0;

	bool operator==(const CuLogSigCacheKey& other) const noexcept {
		return device == other.device
			&& dimension == other.dimension
			&& degree == other.degree;
	}
};

struct CuLogSigCacheKeyHash {
	size_t operator()(const CuLogSigCacheKey& key) const noexcept {
		size_t value = std::hash<int>{}(key.device);
		auto combine = [&value](uint64_t item) {
			value ^= std::hash<uint64_t>{}(item) + kFibHashConst
				+ (value << 6) + (value >> 2);
		};
		combine(key.dimension);
		combine(key.degree);
		return value;
	}
};

inline CuLogSigCacheKey make_cuda_log_sig_cache_key_(
	uint64_t dimension,
	uint64_t degree
) {
	CuLogSigCacheKey key;
	CUDA_CHECK(cudaGetDevice(&key.device));
	key.dimension = dimension;
	key.degree = degree;
	return key;
}

std::unordered_map<
	CuLogSigCacheKey, CUDALogSigCache, CuLogSigCacheKeyHash
>& get_cuda_log_sig_cache_map_();
std::mutex& get_cuda_log_sig_cache_mu_();

inline void upload_csr_to_bufs_(
	const SparseIntMatrix& matrix,
	CudaBuf<int>& value_buffer,
	CudaBuf<uint64_t>& column_buffer,
	CudaBuf<uint64_t>& offset_buffer
) {
	uint64_t nnz = 0;
	for (const auto& row : matrix.rows)
		nnz += row.size();
	std::vector<int> values(nnz);
	std::vector<uint64_t> columns(nnz);
	std::vector<uint64_t> row_offsets(matrix.n + 1);
	uint64_t entry_index = 0;
	for (uint64_t row = 0; row < matrix.n; ++row) {
		row_offsets[row] = entry_index;
		for (const Entry& entry : matrix.rows[row]) {
			values[entry_index] = entry.val;
			columns[entry_index] = entry.col;
			++entry_index;
		}
	}
	row_offsets[matrix.n] = entry_index;

	auto staged_values = upload_cuda_buf(values);
	auto staged_columns = upload_cuda_buf(columns);
	auto staged_offsets = upload_cuda_buf(row_offsets);
	value_buffer = std::move(staged_values);
	column_buffer = std::move(staged_columns);
	offset_buffer = std::move(staged_offsets);
}

inline void upload_log_sig_basis_(
	CUDALogSigCache& device_cache,
	const BasisCache& host_cache,
	uint64_t dimension,
	uint64_t degree
) {
	if (device_cache.method < LogSigMethod::LyndonWords) {
		auto lyndon_buf = upload_cuda_buf(host_cache.lyndon_idx);
		auto level_index = std::make_unique<uint64_t[]>(degree + 2);
		host_populate_level_index(level_index.get(), dimension, degree + 2);
		auto level_buf = upload_cuda_buf(level_index.get(), degree + 2);

		const uint64_t sig_len = host_sig_length(dimension, degree);
		const uint64_t buff1_len = degree >= 2
			? host_sig_length(dimension, degree - 1) : 1;
		const uint64_t max_level_size =
			level_index[degree + 1] - level_index[degree];
		const unsigned int threads_per_block =
			host_choose_threads_per_block(max_level_size);

		// Commit only after every device allocation and transfer has succeeded.
		device_cache.log_sig_len = host_cache.lyndon_idx.size();
		device_cache.d_lyndon_idx = std::move(lyndon_buf);
		device_cache.d_level_index = std::move(level_buf);
		device_cache.sig_len = sig_len;
		device_cache.buff1_len = buff1_len;
		device_cache.threads_per_block = threads_per_block;
		device_cache.method = LogSigMethod::LyndonWords;
	}
	if (host_cache.method >= LogSigMethod::LyndonBasis && device_cache.method < LogSigMethod::LyndonBasis) {
		CudaBuf<int> vals;
		CudaBuf<uint64_t> cols;
		CudaBuf<uint64_t> row_ptr;
		CudaBuf<int> vals_t;
		CudaBuf<uint64_t> cols_t;
		CudaBuf<uint64_t> row_ptr_t;
		upload_csr_to_bufs_(host_cache.inv_proj_mat, vals, cols, row_ptr);
		upload_csr_to_bufs_(host_cache.inv_proj_mat_transpose, vals_t, cols_t, row_ptr_t);

		device_cache.d_sparse_vals = std::move(vals);
		device_cache.d_sparse_cols = std::move(cols);
		device_cache.d_sparse_row_ptr = std::move(row_ptr);
		device_cache.d_sparse_vals_t = std::move(vals_t);
		device_cache.d_sparse_cols_t = std::move(cols_t);
		device_cache.d_sparse_row_ptr_t = std::move(row_ptr_t);
		device_cache.method = LogSigMethod::LyndonBasis;
	}
}

inline void prepare_log_sig_cuda_(
	uint64_t dimension,
	uint64_t degree,
	LogSigMethod method,
	bool use_disk
) {
	const LogSigMethod basis_method = (std::min)(method, LogSigMethod::LyndonBasis);
	const auto key = make_cuda_log_sig_cache_key_(dimension, degree);
	{
		std::lock_guard<std::mutex> lock(get_cuda_log_sig_cache_mu_());
		const auto found = get_cuda_log_sig_cache_map_().find(key);
		if (found != get_cuda_log_sig_cache_map_().end()
			&& found->second.method >= basis_method)
			return;
	}
	if (use_disk)
		ensure_cuda_cache_dir_();
	const auto cache_directory = get_cuda_cache_dir_() / cu_cache_folder_name;
	LogSigCache host_cache(
		dimension, degree, basis_method, cache_directory, use_disk);
	std::lock_guard<std::mutex> lock(get_cuda_log_sig_cache_mu_());
	auto& cache_map = get_cuda_log_sig_cache_map_();
	auto [found, inserted] = cache_map.try_emplace(key);
	try {
		if (found->second.method < basis_method)
			upload_log_sig_basis_(
				found->second, host_cache.basis(basis_method), dimension, degree);
	} catch (...) {
		if (inserted)
			cache_map.erase(found);
		throw;
	}
}

inline const CUDALogSigCache& get_cuda_log_sig_cache(
	uint64_t dimension,
	uint64_t degree,
	LogSigMethod method = LogSigMethod::LyndonWords
) {
	const auto key = make_cuda_log_sig_cache_key_(dimension, degree);
	std::lock_guard<std::mutex> lock(get_cuda_log_sig_cache_mu_());
	const auto found = get_cuda_log_sig_cache_map_().find(key);
	if (found == get_cuda_log_sig_cache_map_().end()
		|| found->second.method < (std::min)(method, LogSigMethod::LyndonBasis)) {
		throw cache_not_found_error(
			"CUDA log sig cache not found - call prepare_log_sig with device='cuda' first");
	}
	return found->second;
}

template<typename T>
inline std::vector<T> build_cuda_log_sig_expansion_matrix_(
	uint64_t dimension,
	uint64_t degree,
	LogSigMethod method
) {
	const uint64_t sig_len = host_sig_length(dimension, degree);
	auto level_index = std::make_unique<uint64_t[]>(degree + 2);
	host_populate_level_index(level_index.get(), dimension, degree + 2);

	const std::vector<word> lyndon_words = all_lyndon_words(dimension, degree);
	const uint64_t m = lyndon_words.size();
	std::unordered_set<word, WordHash> lyndon_set(lyndon_words.begin(), lyndon_words.end());
	std::unordered_map<word, uint64_t, WordHash> word_idx;
	word_idx.reserve(m);
	std::vector<uint64_t> lyndon_idx(m);
	for (uint64_t i = 0; i < m; ++i) {
		word_idx[lyndon_words[i]] = i;
		lyndon_idx[i] = word_to_idx(lyndon_words[i], dimension);
	}

	std::vector<T> expansions(static_cast<size_t>(m) * sig_len, static_cast<T>(0));
	for (uint64_t i = 0; i < m; ++i) {
		T* exp_i = expansions.data() + i * sig_len;
		if (lyndon_words[i].size() == 1) {
			exp_i[lyndon_idx[i]] = static_cast<T>(1);
			continue;
		}
		const auto [u, v] = standard_factorization(lyndon_words[i], lyndon_set);
		const T* exp_u = expansions.data() + word_idx.at(u) * sig_len;
		const T* exp_v = expansions.data() + word_idx.at(v) * sig_len;

		for (uint64_t tl = 2; tl <= degree; ++tl) {
			for (uint64_t l1 = 1; l1 < tl; ++l1) {
				const uint64_t l2 = tl - l1;
				T* r = exp_i + level_index[tl];
				for (const T* lu = exp_u + level_index[l1]; lu < exp_u + level_index[l1 + 1]; ++lu)
					for (const T* rv = exp_v + level_index[l2]; rv < exp_v + level_index[l2 + 1]; ++rv)
						*(r++) += *lu * *rv;
				r = exp_i + level_index[tl];
				for (const T* lv = exp_v + level_index[l1]; lv < exp_v + level_index[l1 + 1]; ++lv)
					for (const T* ru = exp_u + level_index[l2]; ru < exp_u + level_index[l2 + 1]; ++ru)
						*(r++) -= *lv * *ru;
			}
		}
	}

	std::vector<T> h_expand(static_cast<size_t>(sig_len) * m, static_cast<T>(0));
	for (uint64_t i = 0; i < m; ++i)
		for (uint64_t j = 0; j < sig_len; ++j)
			h_expand[j * m + i] = expansions[i * sig_len + j];

	if (method == LogSigMethod::LyndonWords) {
		SparseIntMatrix proj;
		lyndon_proj_matrix(proj, lyndon_words, lyndon_idx, dimension, degree);
		SparseIntMatrix inv_proj;
		proj.inverse(inv_proj);
		// SparseIntMatrix::inverse omits the unit diagonal; diagonal entries were seeded above.
		for (uint64_t i = 0; i < m; ++i) {
			const T* exp_i = expansions.data() + i * sig_len;
			for (const Entry& e : inv_proj.rows[i]) {
				const T coeff = static_cast<T>(e.val);
				for (uint64_t j = 0; j < sig_len; ++j)
					h_expand[j * m + e.col] += coeff * exp_i[j];
			}
		}
	}
	return h_expand;
}

template<typename T>
struct CudaExpMatrixView {
	const T* d_expand_mat = nullptr;
	const uint64_t* d_level_index = nullptr;
	uint64_t m = 0;
	unsigned int threads_per_block = 32;
};

template<typename T>
inline CudaExpMatrixView<T> get_cuda_exp_matrix_(
	uint64_t dimension,
	uint64_t degree,
	LogSigMethod method
) {
	const auto key = make_cuda_log_sig_cache_key_(dimension, degree);
	{
		std::lock_guard<std::mutex> lock(get_cuda_log_sig_cache_mu_());
		auto& cache_map = get_cuda_log_sig_cache_map_();
		const auto found = cache_map.find(key);
		if (found == cache_map.end() || found->second.method < method) {
			throw cache_not_found_error(
				"CUDA log sig cache not found - call prepare_log_sig with device='cuda' first");
		}
		auto& slot = found->second.expand_matrix_slot<T>(method);
		if (slot.get() != nullptr) {
			return {
				slot.get(),
				found->second.d_level_index.get(),
				found->second.log_sig_len,
				found->second.threads_per_block
			};
		}
	}

	const std::vector<T> h_expand =
		build_cuda_log_sig_expansion_matrix_<T>(dimension, degree, method);
	auto uploaded = upload_cuda_buf(h_expand);

	std::lock_guard<std::mutex> lock(get_cuda_log_sig_cache_mu_());
	auto& cache_map = get_cuda_log_sig_cache_map_();
	const auto found = cache_map.find(key);
	if (found == cache_map.end() || found->second.method < method) {
		throw cache_not_found_error(
			"CUDA log sig cache not found - call prepare_log_sig with device='cuda' first");
	}
	auto& slot = found->second.expand_matrix_slot<T>(method);
	if (slot.get() == nullptr)
		slot = std::move(uploaded);
	return {
		slot.get(),
		found->second.d_level_index.get(),
		found->second.log_sig_len,
		found->second.threads_per_block
	};
}

void release_log_sig_cache_state();
void clear_cuda_branched_sig_gpu_cache_();
void clear_cuda_branched_log_sig_gpu_cache_();
void release_sig_kernel_poly_state();
void release_branched_sig_kernel_poly_state();

inline void clear_cache_cuda_(bool use_disk) {
	release_log_sig_cache_state();
	clear_cuda_branched_sig_gpu_cache_();
	clear_cuda_branched_log_sig_gpu_cache_();
	release_sig_kernel_poly_state();
	release_branched_sig_kernel_poly_state();
	if (use_disk) {
		ensure_cuda_cache_dir_();
		std::filesystem::remove_all(
			get_cuda_cache_dir_() / cu_cache_folder_name);
	}
}
