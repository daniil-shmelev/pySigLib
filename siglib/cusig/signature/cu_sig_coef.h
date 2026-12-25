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

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include "cache_lifecycle/cu_workspace_pool.h"

#define SIG_COEF_CUDA_MAX_DEGREE 20

struct SigCoefWordPacket {
	static constexpr unsigned capacity = 16;
	uint64_t outputs[capacity];
	unsigned channels[capacity * SIG_COEF_CUDA_MAX_DEGREE];
	const uint64_t* table;
	uint64_t count, first;
#ifdef __CUDACC__
	__device__ __forceinline__ uint64_t output(uint64_t w) const {
		return table ? table[count + table[2 * count + first + w]] : outputs[w];
	}
	__device__ __forceinline__ uint64_t channel(uint64_t w, unsigned degree, unsigned j) const {
		return table ? table[3 * count + table[table[2 * count + first + w]] + j] : channels[w * degree + j];
	}
#endif
};

// Per-device cached workspace owned by sig_coef_workspaces()
// and released deterministically by release_sig_coef_state() on cusig_shutdown().
struct SigCoefCudaWorkspace {
	int* retry_host = nullptr;
	int* retry_device = nullptr;
	CudaBuf<uint64_t> meta_device;
	uint64_t meta_capacity = 0;
	CudaBuf<std::byte> scratch;
	uint64_t scratch_bytes = 0;
	int device_id = -1;

	void release_scratch() noexcept {
		if (scratch.get()) {
			ScopedCudaDevice guard(device_id);
			scratch.reset();
		}
		scratch_bytes = 0;
	}
	void release_meta() noexcept {
		if (meta_device.get()) {
			ScopedCudaDevice guard(device_id);
			meta_device.reset();
		}
		meta_capacity = 0;
	}
	~SigCoefCudaWorkspace() {
		release_scratch();
		release_meta();
		if (retry_host) (void)cudaFreeHost(retry_host);
	}

	bool acquire_retry() {
		if (retry_host && retry_device) { *retry_host = 0; return true; }
		int* h = nullptr, *d = nullptr;
		auto st = cudaHostAlloc(&h, sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable);
		if (st == cudaErrorMemoryAllocation || st == cudaErrorNotSupported) { (void)cudaGetLastError(); return false; }
		CUDA_CHECK(st);
		st = cudaHostGetDevicePointer(&d, h, 0);
		if (st == cudaErrorNotSupported || st == cudaErrorInvalidValue) {
			(void)cudaGetLastError();
			(void)cudaFreeHost(h);
			return false;
		}
		CUDA_CHECK(st);
		retry_host = h; retry_device = d; *retry_host = 0;
		return true;
	}

	uint64_t* acquire_meta(uint64_t elements, CudaStreamFence& fence) {
		if (elements > (512u << 10)) return nullptr;
		if (elements > meta_capacity) {
			if (meta_device.get()) { fence.sync_before_free(); release_meta(); }
			const uint64_t alloc_elems = std::max<uint64_t>(elements, 1024);
			void* ptr = nullptr;
			const auto st = cudaMalloc(&ptr, alloc_elems * sizeof(uint64_t));
			if (st == cudaErrorMemoryAllocation) { (void)cudaGetLastError(); return nullptr; }
			CUDA_CHECK(st);
			meta_device = CudaBuf<uint64_t>::adopt(static_cast<uint64_t*>(ptr));
			meta_capacity = alloc_elems;
		}
		return meta_device.get();
	}

	void* small_scratch(uint64_t bytes, CudaStreamFence& fence) {
		if (bytes > (4u << 20)) return nullptr;
		if (bytes > scratch_bytes) {
			if (scratch.get()) { fence.sync_before_free(); release_scratch(); }
			void* ptr = nullptr;
			const auto st = cudaMalloc(&ptr, bytes);
			if (st == cudaErrorMemoryAllocation) { (void)cudaGetLastError(); return nullptr; }
			CUDA_CHECK(st);
			scratch = CudaBuf<std::byte>::adopt(static_cast<std::byte*>(ptr));
			scratch_bytes = bytes;
		}
		return scratch.get();
	}
};

inline DeviceWorkspacePool<std::unique_ptr<SigCoefCudaWorkspace>>& sig_coef_workspaces() {
	static DeviceWorkspacePool<std::unique_ptr<SigCoefCudaWorkspace>> workspaces;
	return workspaces;
}

inline SigCoefCudaWorkspace& get_sig_coef_cuda_workspace(int device) {
	auto& entry = sig_coef_workspaces().devices[device];
	if (!entry) {
		entry = std::make_unique<SigCoefCudaWorkspace>();
		entry->device_id = device;
	}
	return *entry;
}

template<class T, bool Backward>
bool prefix_suffix_coef_cuda(const T* path, T* out, const T* coefs, const T* seeds, const uint64_t* indices,
	const uint64_t* degrees, const uint64_t* metadata, uint64_t count, uint64_t batch, uint64_t dimension,
	uint64_t length, uint64_t width, bool prefixes, bool time_aug, bool lead_lag, T end_time,
	SigCoefCudaWorkspace& ws, CudaStreamFence& fence, cudaStream_t stream);
