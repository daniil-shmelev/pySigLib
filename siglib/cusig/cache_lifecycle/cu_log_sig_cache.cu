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

#include "cusig.h"
#include "cu_log_sig_cache.h"
#include "log_sig/cu_log_sig_combine.h"

// =========================================================================
// SAFE_CALL macro
// =========================================================================

#include "common/cu_macros.h"

#include <cstdint>
#include <mutex>

std::filesystem::path& cuda_cache_dir_storage_() {
	static std::filesystem::path dir;
	return dir;
}

std::shared_mutex& cuda_cache_dir_mu_() {
	static std::shared_mutex mu;
	return mu;
}

std::unordered_map<
	CuLogSigCacheKey, CUDALogSigCache, CuLogSigCacheKeyHash
>& get_cuda_log_sig_cache_map_() {
	static std::unordered_map<
		CuLogSigCacheKey, CUDALogSigCache, CuLogSigCacheKeyHash
	> cache;
	return cache;
}

std::mutex& get_cuda_log_sig_cache_mu_() {
	static std::mutex mu;
	return mu;
}

void release_log_sig_cache_state() {
	std::lock_guard<std::mutex> lock(get_cuda_log_sig_cache_mu_());
	cuda_sync_and_clear_device_map(
		get_cuda_log_sig_cache_map_(),
		[](const CuLogSigCacheKey& key) { return key.device; });
}

// =========================================================================
// Exported C functions
// =========================================================================

extern "C" {

	CUSIG_API int prepare_log_sig_cuda(
		uint64_t dimension, uint64_t degree, int method, bool use_disk
	) noexcept {
		CUDA_SAFE_CALL(
			const LogSigMethod parsed = parse_log_sig_method(method);
			if (parsed == LogSigMethod::DirectBCH)
				prepare_cuda_log_sig_method3_(
					dimension, degree, use_disk);
			else if (parsed != LogSigMethod::Expanded)
				prepare_log_sig_cuda_(dimension, degree, parsed, use_disk);
		);
	}

	CUSIG_API int clear_cache_cuda(bool use_disk) noexcept {
		CUDA_SAFE_CALL(clear_cache_cuda_(use_disk));
	}

	CUSIG_API int set_cache_dir_cuda(const char* dir) noexcept {
		CUDA_SAFE_CALL(set_cache_dir_cuda_(dir));
	}
}
