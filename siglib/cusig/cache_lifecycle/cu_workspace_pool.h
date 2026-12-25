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

#include "common/cu_runtime_utils.h"

#include <cstddef>
#include <memory>
#include <mutex>
#include <unordered_map>

struct CudaStreamFence {
	cudaStream_t last_stream = nullptr;
	bool has_last_stream = false;
	cudaEvent_t ready_event = nullptr;

	// GPU-side ordering when a different stream reuses this workspace (zero host sync).
	void wait_for_reuse(cudaStream_t stream) {
		if (has_last_stream && last_stream != stream && ready_event) {
			cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
			if (cudaStreamIsCapturing(stream, &capture_status) == cudaSuccess
				&& capture_status != cudaStreamCaptureStatusNone) {
				cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
				CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
				const cudaError_t err = cudaEventSynchronize(ready_event);
				(void)cudaThreadExchangeStreamCaptureMode(&mode);
				CUDA_CHECK(err);
				has_last_stream = false;
			} else {
				CUDA_CHECK(cudaStreamWaitEvent(stream, ready_event, 0));
			}
		}
	}

	// Host-side sync only before freeing or reallocating buffers owned by this slot.
	void sync_before_free() noexcept {
		if (has_last_stream && ready_event) {
			(void)cudaEventSynchronize(ready_event);
			has_last_stream = false;
		}
	}

	// Record async completion marker on `stream` after launching work.
	void record(cudaStream_t stream) {
		cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
		if (cudaStreamIsCapturing(stream, &capture_status) == cudaSuccess
			&& capture_status != cudaStreamCaptureStatusNone) {
			last_stream = stream;
			has_last_stream = true;
			return;
		}
		if (!ready_event) {
			CUDA_CHECK(cudaEventCreateWithFlags(&ready_event, cudaEventDisableTiming));
		}
		CUDA_CHECK(cudaEventRecord(ready_event, stream));
		last_stream = stream;
		has_last_stream = true;
	}

	void destroy() noexcept {
		sync_before_free();
		if (ready_event) {
			(void)cudaEventDestroy(ready_event);
			ready_event = nullptr;
		}
	}
};

template<typename Entry>
struct DeviceWorkspacePool {
	std::mutex mutex;
	std::unordered_map<int, Entry> devices;
	std::unordered_map<int, CudaStreamFence> fences;

	struct ScopedStreamLease {
		DeviceWorkspacePool* pool = nullptr;
		int device = -1;
		cudaStream_t stream = nullptr;

		ScopedStreamLease(DeviceWorkspacePool& pool_, int device_, cudaStream_t stream_)
			: pool(&pool_), device(device_), stream(stream_) {
			pool->fences[device].wait_for_reuse(stream);
		}

		void sync_before_free() noexcept {
			if (pool)
				pool->fences[device].sync_before_free();
		}

		~ScopedStreamLease() noexcept {
			if (pool) {
				try { pool->fences[device].record(stream); } catch (...) {}
			}
		}

		ScopedStreamLease(const ScopedStreamLease&) = delete;
		ScopedStreamLease& operator=(const ScopedStreamLease&) = delete;
	};

	void release() {
		std::lock_guard<std::mutex> lock(mutex);
		for (auto& [dev, fence] : fences) {
			ScopedCudaDevice guard(dev);
			if (guard.valid) {
				fence.destroy();
			} else {
				fence.ready_event = nullptr;
				fence.has_last_stream = false;
			}
		}
		fences.clear();
		cuda_sync_and_clear_device_map(
			devices, [](int device) { return device; });
	}
};

struct CudaBatchWorkspaceSlot {
	std::unique_ptr<CudaBatchWorkspace<std::byte>> buffer;
	size_t requested_bytes = 0;

	size_t allocated_bytes() const noexcept {
		return buffer ? buffer->capacity() * buffer->row_elements() : 0;
	}
};
