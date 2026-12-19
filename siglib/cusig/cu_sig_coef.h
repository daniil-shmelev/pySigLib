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
#include "cu_path_reduction.h"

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

// Per-device cached workspace owned by CudaPathWorkspaces::Entry::sig_coef_state
// and released deterministically by release_cuda_path_workspaces() on cusig_shutdown().
struct SigCoefCudaWorkspace {
	int* retry_host = nullptr;
	int* retry_device = nullptr;
	uint64_t* meta_device = nullptr;
	uint64_t meta_capacity = 0;
	void* scratch = nullptr;
	uint64_t scratch_bytes = 0;
	int device_id = -1;

	void free_on_device(void* ptr) noexcept {
		if (!ptr) return;
		int active = -1;
		if (cudaGetDevice(&active) == cudaSuccess && (device_id == active || cudaSetDevice(device_id) == cudaSuccess)) {
			(void)cudaFree(ptr);
			if (active != device_id) (void)cudaSetDevice(active);
		}
	}
	void release_scratch() noexcept { free_on_device(scratch); scratch = nullptr; scratch_bytes = 0; }
	void release_meta() noexcept { free_on_device(meta_device); meta_device = nullptr; meta_capacity = 0; }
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

	uint64_t* acquire_meta(uint64_t elements, cudaStream_t stream) {
		if (elements > (512u << 10)) return nullptr;
		if (elements > meta_capacity) {
			if (meta_device) { (void)cudaStreamSynchronize(stream); release_meta(); }
			const uint64_t alloc_elems = std::max<uint64_t>(elements, 1024);
			uint64_t* ptr = nullptr;
			const auto st = cudaMalloc(&ptr, alloc_elems * sizeof(uint64_t));
			if (st == cudaErrorMemoryAllocation) { (void)cudaGetLastError(); return nullptr; }
			CUDA_CHECK(st);
			meta_device = ptr; meta_capacity = alloc_elems;
		}
		return meta_device;
	}

	void* small_scratch(uint64_t bytes, cudaStream_t stream) {
		if (bytes > (4u << 20)) return nullptr;
		if (bytes > scratch_bytes) {
			if (scratch) { (void)cudaStreamSynchronize(stream); release_scratch(); }
			void* ptr = nullptr;
			const auto st = cudaMalloc(&ptr, bytes);
			if (st == cudaErrorMemoryAllocation) { (void)cudaGetLastError(); return nullptr; }
			CUDA_CHECK(st);
			scratch = ptr; scratch_bytes = bytes;
		}
		return scratch;
	}
};

inline std::shared_ptr<SigCoefCudaWorkspace> get_sig_coef_cuda_workspace(int device) {
	auto& entry = cuda_path_workspaces().devices[device];
	auto ws = std::static_pointer_cast<SigCoefCudaWorkspace>(entry.sig_coef_state);
	if (!ws) { ws = std::make_shared<SigCoefCudaWorkspace>(); ws->device_id = device; entry.sig_coef_state = ws; }
	return ws;
}

template<class T, bool Backward>
bool prefix_suffix_coef_cuda(const T* path, T* out, const T* coefs, const T* seeds, const uint64_t* indices,
	const uint64_t* degrees, const uint64_t* metadata, uint64_t count, uint64_t batch, uint64_t dimension,
	uint64_t length, uint64_t width, bool prefixes, bool time_aug, bool lead_lag, T end_time,
	SigCoefCudaWorkspace& ws, cudaStream_t stream);
