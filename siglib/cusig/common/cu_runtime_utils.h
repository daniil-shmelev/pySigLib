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

#include "cuda_runtime.h"
#include "../cusig.h"
#include "../../shared/checked_math.h"
#include "../../shared/errors.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

struct cuda_runtime_error : coded_runtime_error {
	cuda_runtime_error(cudaError_t err, const std::string& msg)
		: coded_runtime_error(100000 + static_cast<int>(err), msg) {}

	explicit cuda_runtime_error(cudaError_t err)
		: coded_runtime_error(
			100000 + static_cast<int>(err),
			"CUDA Error (" + std::to_string(static_cast<int>(err)) + "): "
				+ cudaGetErrorString(err)) {}
};

inline size_t checked_cuda_size_add(
	size_t left, size_t right, const char* op_name
) {
	return pysiglib_math::checked_size_add(left, right, op_name);
}

inline size_t checked_cuda_size_mul(
	size_t left, size_t right, const char* op_name
) {
	return pysiglib_math::checked_size_mul(left, right, op_name);
}

inline cudaStream_t cusig_active_stream() noexcept {
	return static_cast<cudaStream_t>(cusig_get_stream());
}

inline bool cuda_device_supports_memory_pools(int device) noexcept {
	int supported = 0;
	if (cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device) != cudaSuccess) {
		(void)cudaGetLastError();
		return false;
	}
	return supported != 0;
}

inline void check_cuda_error() {
	cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess)
		throw cuda_runtime_error(err);
}

inline void check_cuda_kernel_launch() {
	check_cuda_error();
}

struct ScopedCudaDevice {
	int previous = -1;
	bool switched = false;
	bool valid = false;

	explicit ScopedCudaDevice(int device) noexcept {
		if (cudaGetDevice(&previous) != cudaSuccess)
			return;
		if (previous == device) {
			valid = true;
			return;
		}
		if (cudaSetDevice(device) == cudaSuccess) {
			switched = true;
			valid = true;
		}
	}

	~ScopedCudaDevice() {
		if (switched && previous >= 0)
			(void)cudaSetDevice(previous);
	}

	ScopedCudaDevice(const ScopedCudaDevice&) = delete;
	ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
};

template<typename Map, typename DeviceFn>
inline void cuda_sync_and_clear_device_map(Map& map, DeviceFn&& get_device) {
	if (map.empty())
		return;
	std::vector<int> devices;
	devices.reserve(map.size());
	for (const auto& entry : map)
		devices.push_back(get_device(entry.first));
	std::sort(devices.begin(), devices.end());
	devices.erase(std::unique(devices.begin(), devices.end()), devices.end());

	for (int dev : devices) {
		ScopedCudaDevice guard(dev);
		if (guard.valid)
			(void)cudaDeviceSynchronize();
		for (auto it = map.begin(); it != map.end(); ) {
			if (get_device(it->first) == dev)
				it = map.erase(it);
			else
				++it;
		}
	}
	map.clear();
}

constexpr unsigned int CUDA_BATCH_GRID_LIMIT = 65535;
constexpr uint64_t CUDA_GRID_X_LIMIT = 2147483647;
constexpr uint64_t CUDA_BATCH_GRID_CAPACITY =
	static_cast<uint64_t>(CUDA_BATCH_GRID_LIMIT) * CUDA_BATCH_GRID_LIMIT;

inline unsigned int make_cuda_1d_grid(uint64_t work_size, unsigned int block_size) {
	if (work_size == 0)
		throw std::invalid_argument("CUDA work size must be positive");
	return static_cast<unsigned int>(std::min<uint64_t>(
		work_size / block_size + (work_size % block_size != 0),
		CUDA_BATCH_GRID_LIMIT));
}

struct CudaBatchGridChunk {
	dim3 grid;
	uint64_t offset;
	uint64_t size;
};

inline uint64_t cuda_global_batch_index(
	uint64_t batch_offset, uint64_t local_batch_index
) {
	if (local_batch_index > std::numeric_limits<uint64_t>::max() - batch_offset)
		throw std::overflow_error("CUDA global batch index overflow");
	return batch_offset + local_batch_index;
}

inline uint64_t cuda_workspace_initial_capacity(
	uint64_t batch_size, size_t row_bytes, size_t free_bytes, size_t reserve_bytes = 0,
	uint64_t existing_capacity = 0
) {
	if (batch_size == 0)
		return 0;
	if (row_bytes == 0)
		throw std::invalid_argument("CUDA workspace row size must be positive");
	// Zero retains the default half-memory budget.
	const size_t budget = reserve_bytes
		? (free_bytes > reserve_bytes ? free_bytes - reserve_bytes : 0) : free_bytes / 2;
	uint64_t capacity = std::max(existing_capacity, static_cast<uint64_t>(budget / row_bytes));
	if (capacity == 0)
		capacity = 1;
	return std::min<uint64_t>(
		capacity, std::min<uint64_t>(batch_size, CUDA_BATCH_GRID_CAPACITY));
}

inline uint64_t cuda_workspace_retry_capacity(uint64_t capacity) {
	return capacity <= 1 ? 0 : std::max<uint64_t>(1, capacity / 2);
}

inline CudaBatchGridChunk make_cuda_batch_grid_chunk(
	uint64_t grid_x,
	uint64_t batch_size,
	uint64_t batch_offset,
	uint64_t max_chunk_size = CUDA_BATCH_GRID_CAPACITY
) {
	if (grid_x == 0 || grid_x > CUDA_GRID_X_LIMIT)
		throw std::invalid_argument("CUDA grid x dimension is out of range");
	if (batch_size == 0)
		throw std::invalid_argument("CUDA batch size must be positive");
	if (batch_offset >= batch_size)
		throw std::invalid_argument("CUDA batch offset is out of range");
	const uint64_t chunk_size = std::min<uint64_t>(
		batch_size - batch_offset,
		std::min<uint64_t>(CUDA_BATCH_GRID_CAPACITY, max_chunk_size));
	if (chunk_size == 0)
		throw std::invalid_argument("CUDA maximum chunk size must be positive");
	const uint64_t grid_z = chunk_size / CUDA_BATCH_GRID_LIMIT
		+ (chunk_size % CUDA_BATCH_GRID_LIMIT != 0);
	const uint64_t grid_y = chunk_size / grid_z + (chunk_size % grid_z != 0);
	return {
		dim3(
			static_cast<unsigned int>(grid_x),
			static_cast<unsigned int>(grid_y),
			static_cast<unsigned int>(grid_z)),
		batch_offset,
		chunk_size
	};
}

#ifdef __CUDACC__
__device__ __forceinline__ uint64_t cuda_batch_index() {
	return static_cast<uint64_t>(blockIdx.y)
		+ static_cast<uint64_t>(gridDim.y) * blockIdx.z;
}
#endif

#define CUDA_CHECK(call) do { \
	cudaError_t _cuda_err = (call); \
	if (_cuda_err != cudaSuccess) \
		throw cuda_runtime_error(_cuda_err); \
} while (0)

template<typename T>
class CudaBuf {
public:
	CudaBuf() noexcept : ptr_(nullptr) {}
	explicit CudaBuf(size_t bytes) {
		void* p = nullptr;
		CUDA_CHECK(cudaMalloc(&p, bytes));
		ptr_ = static_cast<T*>(p);
	}
	CudaBuf(const CudaBuf&) = delete;
	CudaBuf& operator=(const CudaBuf&) = delete;
	CudaBuf(CudaBuf&& other) noexcept : ptr_(other.ptr_) { other.ptr_ = nullptr; }
	CudaBuf& operator=(CudaBuf&& other) noexcept {
		if (this != &other) {
			reset();
			ptr_ = other.ptr_;
			other.ptr_ = nullptr;
		}
		return *this;
	}
	~CudaBuf() { reset(); }
	static CudaBuf adopt(T* ptr) noexcept {
		CudaBuf buf;
		buf.ptr_ = ptr;
		return buf;
	}
	T* get() const noexcept { return ptr_; }
	operator T*() const noexcept { return ptr_; }
	T* release() noexcept {
		T* ptr = ptr_;
		ptr_ = nullptr;
		return ptr;
	}
	void reset() noexcept {
		if (ptr_) {
			cudaFree(ptr_);
			ptr_ = nullptr;
		}
	}

private:
	T* ptr_;
};

template<typename T>
class StreamCudaBuf {
public:
	StreamCudaBuf() noexcept = default;
	StreamCudaBuf(size_t bytes, cudaStream_t stream) : stream_(stream) {
		if (bytes == 0)
			return;
		int device = 0;
		CUDA_CHECK(cudaGetDevice(&device));
		void* p = nullptr;
		if (cuda_device_supports_memory_pools(device)) {
			CUDA_CHECK(cudaMallocAsync(&p, bytes, stream));
			async_ = true;
		} else {
			CUDA_CHECK(cudaMalloc(&p, bytes));
			async_ = false;
		}
		ptr_ = static_cast<T*>(p);
	}
	StreamCudaBuf(const StreamCudaBuf&) = delete;
	StreamCudaBuf& operator=(const StreamCudaBuf&) = delete;
	StreamCudaBuf(StreamCudaBuf&& other) noexcept
		: ptr_(other.ptr_), stream_(other.stream_), async_(other.async_) {
		other.ptr_ = nullptr;
		other.async_ = false;
	}
	StreamCudaBuf& operator=(StreamCudaBuf&& other) noexcept {
		if (this != &other) {
			reset();
			ptr_ = other.ptr_;
			stream_ = other.stream_;
			async_ = other.async_;
			other.ptr_ = nullptr;
			other.async_ = false;
		}
		return *this;
	}
	~StreamCudaBuf() { reset(); }
	T* get() const noexcept { return ptr_; }
	operator T*() const noexcept { return ptr_; }
	void reset() noexcept {
		if (ptr_) {
			if (async_) {
				(void)cudaFreeAsync(ptr_, stream_);
			} else {
				(void)cudaStreamSynchronize(stream_);
				(void)cudaFree(ptr_);
			}
			ptr_ = nullptr;
			async_ = false;
		}
	}

private:
	T* ptr_ = nullptr;
	cudaStream_t stream_ = nullptr;
	bool async_ = false;
};

template<typename T>
inline CudaBuf<T> upload_cuda_buf(const T* host_data, size_t count) {
	if (count == 0)
		return {};
	CudaBuf<T> buf(count * sizeof(T));
	CUDA_CHECK(cudaMemcpy(
		buf.get(), host_data, count * sizeof(T), cudaMemcpyHostToDevice));
	return buf;
}

template<typename T>
inline CudaBuf<T> upload_cuda_buf(const std::vector<T>& host_data) {
	return upload_cuda_buf(host_data.data(), host_data.size());
}

struct GrowableCudaBuf {
	CudaBuf<std::byte> buf;
	size_t bytes = 0;

	void* ensure(size_t need) {
		if (need > bytes) {
			buf.reset();
			bytes = 0;
			if (need > 0) {
				buf = CudaBuf<std::byte>(need);
				bytes = need;
			}
		}
		return buf.get();
	}

	void* get() const noexcept { return buf.get(); }

	template<typename T>
	T* as() const noexcept { return reinterpret_cast<T*>(buf.get()); }

	void reset() noexcept {
		buf.reset();
		bytes = 0;
	}
};

template<typename T>
class CudaBatchWorkspace {
public:
	CudaBatchWorkspace(
		uint64_t batch_size,
		size_t row_elements,
		const char* op_name,
		size_t reserve_bytes = 0,
		bool persistent = false
	) : ptr_(nullptr), capacity_(0), row_elements_(row_elements), persistent_(persistent) {
		if (batch_size == 0)
			return;
		if (row_elements == 0) {
			capacity_ = std::min<uint64_t>(batch_size, CUDA_BATCH_GRID_CAPACITY);
			return;
		}
		const size_t row_bytes = checked_cuda_size_mul(
			row_elements, sizeof(T), op_name);
		stream_ = persistent ? nullptr : cusig_active_stream();
		int device = 0;
		CUDA_CHECK(cudaGetDevice(&device));
		const bool use_async = !persistent && cuda_device_supports_memory_pools(device);
		cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
		const bool capturing = use_async
			&& cudaStreamIsCapturing(stream_, &capture_status) == cudaSuccess
			&& capture_status != cudaStreamCaptureStatusNone;

		size_t free_bytes = 0;
		size_t total_bytes = 0;
		uint64_t candidate = std::min<uint64_t>(batch_size, CUDA_BATCH_GRID_CAPACITY);
		if (!capturing) {
			CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
			candidate = cuda_workspace_initial_capacity(
				batch_size, row_bytes, free_bytes, reserve_bytes);
		}

		while (true) {
			const size_t allocation_bytes = checked_cuda_size_mul(
				static_cast<size_t>(candidate), row_bytes, op_name);
			void* allocation = nullptr;
			const cudaError_t error = use_async
				? cudaMallocAsync(&allocation, allocation_bytes, stream_)
				: cudaMalloc(&allocation, allocation_bytes);
			if (error == cudaSuccess) {
				ptr_ = static_cast<T*>(allocation);
				capacity_ = candidate;
				async_ = use_async;
				break;
			}
			if (error != cudaErrorMemoryAllocation || capturing)
				CUDA_CHECK(error);
			(void)cudaGetLastError();
			if (candidate == 1) {
				throw cuda_runtime_error(
					cudaErrorMemoryAllocation,
					"CUDA Error (" + std::to_string(
						static_cast<int>(cudaErrorMemoryAllocation)) + "): "
					+ std::string(op_name) + " requires "
					+ std::to_string(row_bytes)
					+ " workspace bytes for one sample, but only "
					+ std::to_string(free_bytes) + " bytes were free");
			}
			candidate = cuda_workspace_retry_capacity(candidate);
		}
	}

	CudaBatchWorkspace(const CudaBatchWorkspace&) = delete;
	CudaBatchWorkspace& operator=(const CudaBatchWorkspace&) = delete;
	CudaBatchWorkspace(CudaBatchWorkspace&&) = delete;
	CudaBatchWorkspace& operator=(CudaBatchWorkspace&&) = delete;
	~CudaBatchWorkspace() {
		if (ptr_) {
			if (async_) {
				(void)cudaFreeAsync(ptr_, stream_);
			} else {
				if (!persistent_)
					(void)cudaStreamSynchronize(stream_);
				(void)cudaFree(ptr_);
			}
		}
	}

	T* get() const noexcept { return ptr_; }
	uint64_t capacity() const noexcept { return capacity_; }
	size_t row_elements() const noexcept { return row_elements_; }
	T* release() noexcept {
		T* result = ptr_;
		ptr_ = nullptr;
		async_ = false;
		return result;
	}

private:
	T* ptr_;
	uint64_t capacity_;
	size_t row_elements_;
	cudaStream_t stream_ = nullptr;
	bool async_ = false;
	bool persistent_ = false;
};
