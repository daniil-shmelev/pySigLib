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
#include "cu_disk_cache.h"
#include "../../shared/last_error.h"
#include "common/cu_path_reduction.h"
#include <cuda_runtime.h>

void release_log_sig_cache_state();
void release_log_sig_state();
void release_exp_sig_state();
void release_sig_combine_state();
void release_branched_sig_gpu_state();
void release_branched_log_sig_gpu_state();
void release_log_sig_combine_state();
void release_sig_kernel_poly_state();
void release_branched_sig_kernel_poly_state();
void release_signature_horner_workspaces();
void release_ew_signature_workspaces();
void release_sig_kernel_state();
void release_prefix_suffix_state();
void release_sig_coef_state();

namespace {
	thread_local cudaStream_t g_active_cuda_stream = nullptr;
}

extern "C" {
	CUSIG_API const char* cusig_last_error_message() noexcept {
		return get_pysiglib_last_error();
	}

	CUSIG_API void cusig_set_stream(void* stream) noexcept {
		g_active_cuda_stream = static_cast<cudaStream_t>(stream);
	}

	CUSIG_API void* cusig_get_stream() noexcept {
		return static_cast<void*>(g_active_cuda_stream);
	}

	CUSIG_API void cusig_shutdown() noexcept {
		// Sync the active device first; each per-device release helper below
		// also synchronizes every device that holds cached allocations before
		// freeing them, without creating contexts on untouched GPUs.
		try { (void)cudaDeviceSynchronize(); } catch (...) {}

		try { release_log_sig_state();                  } catch (...) {}
		try { release_log_sig_combine_state();          } catch (...) {}
		try { release_cuda_path_reduce_workspaces();    } catch (...) {}
		try { release_signature_horner_workspaces();    } catch (...) {}
		try { release_ew_signature_workspaces();        } catch (...) {}
		try { release_sig_kernel_state();               } catch (...) {}
		try { release_prefix_suffix_state();            } catch (...) {}
		try { release_sig_coef_state();                 } catch (...) {}
		try { release_exp_sig_state();                  } catch (...) {}
		try { release_sig_combine_state();              } catch (...) {}
		try { release_branched_sig_kernel_poly_state(); } catch (...) {}
		try { release_sig_kernel_poly_state();          } catch (...) {}
		try { release_log_sig_cache_state();            } catch (...) {}
		try { release_branched_sig_gpu_state();         } catch (...) {}
		try { release_branched_log_sig_gpu_state();     } catch (...) {}
		try { clear_cuda_cache_dir_();                  } catch (...) {}
	}

}
