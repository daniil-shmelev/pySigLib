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
#include "common/cu_utils.h"
#include "cache_lifecycle/cu_workspace_pool.h"
#include "../../shared/branched_polynomial.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

// One bounded buffer per device, shared by the kernels with and without corrections.
DeviceWorkspacePool<CudaBatchWorkspaceSlot>& branched_poly_workspaces();

template<typename T, typename Fn>
void with_branched_poly_buffer(uint64_t tasks, size_t row_elements, const char* op_name, Fn&& fn) {
    constexpr size_t budget = 128ULL << 20;
    const size_t row_bytes = checked_cuda_size_mul(row_elements, sizeof(T), op_name);
    if (!row_bytes) throw std::invalid_argument("branched kernel workspace row must be nonempty");
    const uint64_t rows = std::max<uint64_t>(
        1, std::min<uint64_t>({tasks, budget/row_bytes, CUDA_BATCH_GRID_CAPACITY}));
    const size_t requested = checked_cuda_size_mul(static_cast<size_t>(rows), row_bytes, op_name);

    auto& workspaces = branched_poly_workspaces();
    std::lock_guard lock(workspaces.mutex);
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    const cudaStream_t stream = cusig_active_stream();
    DeviceWorkspacePool<CudaBatchWorkspaceSlot>::ScopedStreamLease lease(workspaces, device, stream);
    auto& slot = workspaces.devices[device];
    if (!slot.buffer || requested > slot.requested_bytes || row_bytes > slot.allocated_bytes()) {
        lease.sync_before_free();
        slot.buffer.reset();
        slot.buffer = std::make_unique<CudaBatchWorkspace<std::byte>>(rows, row_bytes, op_name, 0, true);
        slot.requested_bytes = requested;
    }
    fn(reinterpret_cast<T*>(slot.buffer->get()),
       std::min<uint64_t>(rows, std::max<uint64_t>(1, slot.allocated_bytes()/row_bytes)));
}

// The common case keeps the ring of values between diagonals in shared memory.
// Longer paths spill to the per-device workspace, which also holds the saved
// values and those of every thread.
template<class Kernel, class Launch>
void run_branched_poly(Kernel kernel, uint64_t batch, uint64_t width, uint64_t ring, uint64_t saved,
               Launch launch, uint64_t per_thread = 0) {
    const cudaStream_t stream = cusig_active_stream();
    const size_t bytes = ring*sizeof(double);
    const size_t shared = try_configure_dynamic_smem(kernel, bytes) ? bytes : 0;
    cudaFuncAttributes attributes{};
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
    const uint64_t limit = std::min(512, attributes.maxThreadsPerBlock/32*32);
    const unsigned threads = static_cast<unsigned>(std::min<uint64_t>(limit, (width+31)/32*32));
    const uint64_t elements = saved + threads*per_thread + (shared ? 0 : ring);
    // Reserve one aligned word at the start of the buffer for the shared status.
    const uint64_t tasks = elements ? batch : 1;
    with_branched_poly_buffer<double>(tasks, elements+1, "branched polynomial kernel",
        [&](double* buffer, uint64_t capacity) {
            int* status = reinterpret_cast<int*>(buffer);
            CUDA_CHECK(cudaMemsetAsync(status, 0, sizeof(int), stream));
            for (uint64_t offset = 0; offset < batch;) {
                const auto chunk = make_cuda_batch_grid_chunk(1, batch, offset, elements ? capacity : batch);
                launch(chunk, threads, shared, buffer+1, elements, status, stream);
                offset += chunk.size;
            }
            CUDA_CHECK(cudaGetLastError());
            cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
            const bool capturing = cudaStreamIsCapturing(stream, &capture_status) == cudaSuccess
                && capture_status != cudaStreamCaptureStatusNone;
            if (!capturing) {
                int error = 0;
                CUDA_CHECK(cudaMemcpyAsync(&error, status, sizeof(int), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                branched_poly_check_status(error);
            }
        });
}
