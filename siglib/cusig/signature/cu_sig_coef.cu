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
#include "common/cu_runtime_utils.h"
#include "signature/cu_sig_coef.h"
#include "common/cu_atomic.h"
#include "common/cu_macros.h"
#include "word_coefficient.h"
#include <algorithm>
#include <array>
#include <mutex>
#include <type_traits>
#include <vector>

namespace {
namespace pc = word_coefficient;
using WordPacket = SigCoefWordPacket;

template<typename T>
__device__ __forceinline__ constexpr T inv_fact(int k) {
	constexpr double tbl[SIG_COEF_CUDA_MAX_DEGREE + 1] = {
		1.0, 1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0, 1.0 / 5040.0,
		1.0 / 40320.0, 1.0 / 362880.0, 1.0 / 3628800.0, 1.0 / 39916800.0, 1.0 / 479001600.0,
		1.0 / 6227020800.0, 1.0 / 87178291200.0, 1.0 / 1307674368000.0, 1.0 / 20922789888000.0,
		1.0 / 355687428096000.0, 1.0 / 6402373705728000.0, 1.0 / 121645100408832000.0,
		1.0 / 2432902008176640000.0
	};
	return static_cast<T>(tbl[k]);
}

template<typename T>
__device__ __forceinline__ T seg_dx_aug(const T* path, uint64_t t, uint32_t c, uint64_t dim, bool ta, bool ll, T dt) {
	if (ta && c == dim * (ll ? 2 : 1)) return dt;
	if (!ll) return path[t * dim + c] - path[(t - 1) * dim + c];
	const bool lead = c >= dim;
	const uint64_t r0 = (t - 1 + lead) >> 1, r1 = (t + lead) >> 1;
	if (r0 == r1) return T(0);
	const uint64_t col = lead ? c - dim : c;
	return path[r1 * dim + col] - path[r0 * dim + col];
}

template<typename T, int DEGREE, bool Augmented>
__global__ void sig_coef_kernel_fixed_degree(
	const T* __restrict__ path, T* __restrict__ out, const WordPacket packet,
	uint64_t group_words, uint64_t dimension, uint64_t path_length, uint64_t result_length,
	bool prefixes, uint64_t work_offset, uint64_t work_size, bool time_aug, bool lead_lag, T dt
) {
	const uint64_t local_idx = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
	if (local_idx >= work_size) return;
	const uint64_t global_idx = work_offset + local_idx;
	const uint64_t batch_idx = global_idx / group_words, w = global_idx % group_words;

	T* my_out = out + batch_idx * result_length + packet.output(w);
	const T* my_path = path + batch_idx * path_length * dimension;
	const uint64_t segments = (path_length - 1) * (Augmented && lead_lag ? 2 : 1);

	uint32_t channels[DEGREE];
	#pragma unroll
	for (int i = 0; i < DEGREE; ++i) channels[i] = static_cast<uint32_t>(packet.channel(w, DEGREE, i));

	T coefs[DEGREE + 1], prev[(!Augmented && DEGREE <= 8) ? DEGREE : 1];
	coefs[0] = T(1);
	T init_prod = T(1);
	#pragma unroll
	for (int i = 0; i < DEGREE; ++i) {
		T dv;
		if constexpr (!Augmented) {
			const T p1 = my_path[dimension + channels[i]];
			if constexpr (DEGREE <= 8) prev[i] = p1;
			dv = p1 - my_path[channels[i]];
		} else {
			dv = seg_dx_aug(my_path, 1, channels[i], dimension, time_aug, lead_lag, dt);
		}
		init_prod *= dv;
		coefs[i + 1] = init_prod * inv_fact<T>(i + 1);
	}

	for (uint64_t t = 2; t <= segments; ++t) {
		T dx[DEGREE];
		if constexpr (!Augmented) {
			const T* row = my_path + t * dimension;
			const T* row_prev = row - dimension;
			#pragma unroll
			for (int i = 0; i < DEGREE; ++i) {
				const T cur = row[channels[i]];
				if constexpr (DEGREE <= 8) { dx[i] = cur - prev[i]; prev[i] = cur; }
				else dx[i] = cur - row_prev[channels[i]];
			}
		} else {
			#pragma unroll
			for (int i = 0; i < DEGREE; ++i)
				dx[i] = seg_dx_aug(my_path, t, channels[i], dimension, time_aug, lead_lag, dt);
		}
		#pragma unroll
		for (int i = DEGREE; i >= 1; --i) {
			T temp = inv_fact<T>(i);
			#pragma unroll
			for (int k = 0; k + 1 < i; ++k) temp = temp * dx[k] + coefs[k + 1] * inv_fact<T>(i - k - 1);
			coefs[i] += temp * dx[i - 1];
		}
	}

	if (!prefixes) *my_out = coefs[DEGREE];
	else {
		#pragma unroll
		for (int i = 0; i < DEGREE; ++i) my_out[i] = coefs[i + 1];
	}
}

template<typename T, int DEGREE, bool Augmented>
__global__ void sig_coef_backprop_kernel_fixed_degree(
	const T* __restrict__ path, T* __restrict__ out, const T* __restrict__ coefs_in, const T* __restrict__ derivs_in,
	const WordPacket packet, uint64_t group_words, uint64_t dimension, uint64_t path_length, uint64_t coefs_length,
	uint64_t work_offset, uint64_t work_size, bool time_aug, bool lead_lag, T dt
) {
	const uint64_t local_idx = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
	if (local_idx >= work_size) return;
	const uint64_t global_idx = work_offset + local_idx;
	const uint64_t batch_idx = global_idx / group_words, w = global_idx % group_words;

	const uint64_t coef_offset = packet.output(w);
	const T* my_coefs = coefs_in + batch_idx * coefs_length + coef_offset;
	const T* my_derivs = derivs_in + batch_idx * coefs_length + coef_offset;
	const T* my_path = path + batch_idx * path_length * dimension;
	T* my_out = out + batch_idx * path_length * dimension;
	const uint64_t segments = (path_length - 1) * (Augmented && lead_lag ? 2 : 1);
	const uint64_t clock_ch = Augmented ? dimension * (lead_lag ? 2 : 1) : 0;

	uint32_t ch[DEGREE];
	T c[DEGREE], d[DEGREE], prev_upd[DEGREE];
	#pragma unroll
	for (int i = 0; i < DEGREE; ++i) {
		ch[i] = static_cast<uint32_t>(packet.channel(w, DEGREE, i));
		c[i] = my_coefs[i];
		d[i] = my_derivs[i];
		prev_upd[i] = T(0);
	}

	for (uint64_t t = segments; t >= 1; --t) {
		T dx[DEGREE], states[DEGREE], cur_upd[DEGREE];
		if constexpr (!Augmented) {
			const T* row1 = my_path + t * dimension;
			const T* row0 = row1 - dimension;
			#pragma unroll
			for (int i = 0; i < DEGREE; ++i) dx[i] = row1[ch[i]] - row0[ch[i]];
		} else {
			#pragma unroll
			for (int i = 0; i < DEGREE; ++i) dx[i] = seg_dx_aug(my_path, t, ch[i], dimension, time_aug, lead_lag, dt);
		}
		if (t == 1) {
			#pragma unroll
			for (int i = 0; i < DEGREE; ++i) c[i] = T(0);
		} else {
			T last_c = T(1);
			#pragma unroll
			for (int i = 1; i <= DEGREE; ++i) {
				const T inc = dx[i - 1];
				#pragma unroll
				for (int j = 0; j + 1 < i; ++j) states[j] *= inc;
				states[i - 1] = last_c * inc;
				T acc = T(0);
				#pragma unroll
				for (int j = 0; j < i; ++j) {
					const T ov = inv_fact<T>(i - j);
					acc += states[j] * (((i - j) & 1) ? -ov : ov);
				}
				last_c = c[i - 1];
				c[i - 1] += acc;
			}
		}
		#pragma unroll
		for (int i = 0; i < DEGREE; ++i) cur_upd[i] = T(0);
		#pragma unroll
		for (int i = 1; i <= DEGREE; ++i) {
			T st = inv_fact<T>(i);
			states[0] = st;
			#pragma unroll
			for (int j = 0; j + 1 < i; ++j) {
				st = st * dx[j] + c[j] * inv_fact<T>(i - j - 1);
				states[j + 1] = st;
			}
			const T output_deriv = d[i - 1];
			cur_upd[i - 1] += output_deriv * st;
			T state_deriv = output_deriv * dx[i - 1];
			#pragma unroll
			for (int j = i - 1; j-- > 0;) {
				cur_upd[j] += state_deriv * states[j];
				d[j] += state_deriv * inv_fact<T>(i - j - 1);
				state_deriv *= dx[j];
			}
		}
		if constexpr (!Augmented) {
			T* row_out = my_out + t * dimension;
			#pragma unroll
			for (int i = 0; i < DEGREE; ++i) {
				myAtomicAdd(row_out + ch[i], cur_upd[i] - prev_upd[i]);
				prev_upd[i] = cur_upd[i];
			}
		} else {
			#pragma unroll
			for (int i = 0; i < DEGREE; ++i) {
				const T diff = cur_upd[i] - prev_upd[i];
				prev_upd[i] = cur_upd[i];
				const uint32_t ci = ch[i];
				if (time_aug && ci == clock_ch) continue;
				const uint64_t row = lead_lag ? t / 2 + ((t % 2) && ci >= dimension) : t;
				const uint64_t col = (lead_lag && ci >= dimension) ? ci - dimension : ci;
				myAtomicAdd(&my_out[row * dimension + col], diff);
			}
		}
	}

	if constexpr (!Augmented) {
		#pragma unroll
		for (int i = 0; i < DEGREE; ++i) myAtomicAdd(my_out + ch[i], -prev_upd[i]);
	} else {
		#pragma unroll
		for (int i = 0; i < DEGREE; ++i) {
			const uint32_t ci = ch[i];
			if (time_aug && ci == clock_ch) continue;
			const uint64_t col = (lead_lag && ci >= dimension) ? ci - dimension : ci;
			myAtomicAdd(&my_out[col], -prev_upd[i]);
		}
	}
}

template<typename T>
__global__ void sig_coef_identity_kernel(T* out, const WordPacket packet,
	uint64_t words, uint64_t width, uint64_t degree, bool prefixes, uint64_t offset, uint64_t work) {
	const uint64_t local = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
	if (local >= work) return;
	const uint64_t job = offset + local, sample = job / words, w = job % words;
	T* result = out + sample * width + packet.output(w);
	const uint64_t count = prefixes && degree ? degree : 1;
	for (uint64_t j = 0; j < count; ++j) result[j] = degree ? T(0) : T(1);
}

template<class T, bool Backward, bool Dynamic = false>
__global__ void divided_horner_words(const T* path, T* out, const T* saved, const T* seeds,
	const uint64_t* metadata, uint64_t count, uint64_t width, uint64_t dim, uint64_t length,
	bool ta, bool ll, T time, bool prefixes, uint64_t jobs, uint64_t letters,
	T* workspace = nullptr, uint64_t stride_per_worker = 0, uint64_t workers = 0) {
	const uint64_t worker = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
	if constexpr (Dynamic) if (worker >= workers) return;
	for (uint64_t task = worker; task < jobs; task += Dynamic ? workers : uint64_t(gridDim.x) * blockDim.x) {
		const uint64_t b = task / count, w = task % count, offset = metadata[w];
		const uint64_t degree = (w + 1 < count ? metadata[w + 1] : letters) - offset;
		const uint64_t pos = b * width + metadata[count + w], stride = length * dim;
		const uint64_t* word = metadata + 3 * count + offset;
		const T* x = path + b * stride;
		T* result = out + (Backward ? b * stride : pos);
		auto scatter = [](T* dst, T v) { myAtomicAdd(dst, v); };
		if constexpr (Dynamic) if (degree && length > 1) {
			const uint64_t channel = word[0];
			bool axis = true;
			for (uint64_t j = 1; axis && j < degree; ++j) axis = word[j] == channel;
			if (axis && channel < dim * (ll ? 2 : 1))
				for (uint64_t i = channel % dim; axis && i < stride; i += dim) axis = isfinite(x[i]);
			if (axis && pc::axis_word<T, Backward>(x, result, Backward ? seeds + pos : nullptr,
				word, degree, dim, length, prefixes, !saved, ta, ll, time, scatter)) continue;
		}
		T scratch[Dynamic ? 1 : 6 * SIG_COEF_CUDA_MAX_DEGREE + 1];
		pc::horner_word<Backward, Dynamic && Backward>(x, result,
			saved ? saved + pos : nullptr, Backward ? seeds + pos : nullptr, word,
			degree, dim, length, ta, ll, time, prefixes, !saved, Dynamic ? workspace + worker * stride_per_worker : scratch,
			scatter, stride_per_worker);
	}
}
} // namespace

template<class T, bool Backward>
static void sig_coef_dispatch_cuda(const T* path, T* out, const T* coefs, const T* deriv,
	const uint64_t* indices, uint64_t count, const uint64_t* degrees, uint64_t batch,
	uint64_t dimension, uint64_t length, bool time_aug, bool lead_lag, T end_time,
	bool prefixes, int method) {
	pc::check_method(method);
	const bool prefix_suffix = method == pc::prefix_suffix;
	if (!dimension) throw std::invalid_argument("Invalid coefficient dimension");
	if (!batch || !count) return;
	if (!degrees) throw std::invalid_argument("Missing coefficient degrees");
	const bool terminal = Backward && prefix_suffix && !coefs;
	const cudaStream_t stream = nullptr;

	uint64_t max_degree = 0, index_count = 0, width = 0;
	for (uint64_t w = 0; w < count; ++w) {
		const uint64_t d = degrees[w];
		max_degree = std::max(max_degree, d);
		index_count = pc::add(index_count, d);
		width = pc::add(width, !terminal && (Backward || prefixes) ? std::max<uint64_t>(d, 1) : 1);
	}
	const uint64_t meta_total = pc::add(pc::mul(3, count), index_count);
	std::array<uint64_t, 512> stack_meta;
	std::vector<uint64_t> heap_meta;
	uint64_t* metadata = stack_meta.data();
	if (meta_total > stack_meta.size()) { heap_meta.resize(meta_total); metadata = heap_meta.data(); }
	for (uint64_t w = 0, ci = 0, cw = 0; w < count; ++w) {
		const uint64_t d = degrees[w];
		metadata[w] = ci; metadata[count + w] = cw; metadata[2 * count + w] = w;
		ci += d; cw += !terminal && (Backward || prefixes) ? std::max<uint64_t>(d, 1) : 1;
	}
	const bool deep = max_degree > SIG_COEF_CUDA_MAX_DEGREE;
	if (index_count && !indices) throw std::invalid_argument("Missing coefficient word indices");
	std::stable_sort(metadata + 2 * count, metadata + 3 * count, [&](uint64_t a, uint64_t b) { return degrees[a] < degrees[b]; });
	const uint64_t aug_dim = pc::add(pc::mul(dimension, lead_lag ? 2 : 1), time_aug ? 1 : 0);
	for (uint64_t j = 0; j < index_count; ++j)
		if (indices[j] >= aug_dim) throw std::invalid_argument("Coefficient word index out of range");
	if (index_count) std::copy_n(indices, index_count, metadata + 3 * count);

	const uint64_t output_bytes = pc::mul(Backward ? pc::mul(batch, pc::mul(length, dimension)) : pc::mul(batch, width), sizeof(T));
	const uint64_t metadata_bytes = pc::mul(meta_total, sizeof(uint64_t));

	int device = 0;
	CUDA_CHECK(cudaGetDevice(&device));
	auto& workspaces = sig_coef_workspaces();
	std::lock_guard<std::mutex> lock(workspaces.mutex);
	auto& ws = get_sig_coef_cuda_workspace(device);

	if (prefix_suffix || deep) {
		const uint64_t budget = pc::workspace_limit();
		if (metadata_bytes > budget) throw std::runtime_error("Coefficient workspace limit is too small");
		const uint64_t remaining = budget - metadata_bytes;
		if (!deep && length > 1 && (!Backward || remaining >= sizeof(int)) &&
			prefix_suffix_coef_cuda<T, Backward>(path, out, coefs, deriv, indices,
				degrees, metadata, count, batch, dimension, length, width, prefixes, time_aug,
				lead_lag, end_time, ws, stream)) return;

		CudaBuf<uint64_t> temp_info;
		uint64_t* info_dev = ws.acquire_meta(meta_total, stream);
		if (!info_dev) { temp_info = CudaBuf<uint64_t>(metadata_bytes); info_dev = temp_info.get(); }
		CUDA_CHECK(cudaMemcpyAsync(info_dev, metadata, metadata_bytes, cudaMemcpyHostToDevice, stream));
		if constexpr (Backward) if (output_bytes) CUDA_CHECK(cudaMemsetAsync(out, 0, output_bytes, stream));
		const uint64_t jobs = pc::mul(batch, count);
		const auto blocks = unsigned(std::min<uint64_t>(1 + (jobs - 1) / 128, CUDA_GRID_X_LIMIT));
		CudaBuf<T> scratch;
		if (deep) {
			const uint64_t available = remaining / sizeof(T);
			uint64_t stride = pc::add(pc::mul(6, max_degree), 1);
			if (stride > available) throw std::runtime_error("Coefficient workspace limit is too small");
			if constexpr (Backward) if (length > 1) {
				const uint64_t segments = pc::mul(length - 1, lead_lag ? 2 : 1);
				stride += std::min(segments - 1, (available - stride) / max_degree) * max_degree;
			}
			const uint64_t workers = std::min<uint64_t>({jobs, available / stride, uint64_t(blocks) * 128});
			scratch = CudaBuf<T>(workers * stride * sizeof(T));
			divided_horner_words<T, Backward, true><<<unsigned(1 + (workers - 1) / 128), 128, 0, stream>>>(path, out,
				coefs, deriv, info_dev, count, width, dimension, length, time_aug, lead_lag, end_time,
				prefixes, jobs, index_count, scratch.get(), stride, workers);
		} else {
			divided_horner_words<T, Backward><<<blocks, 128, 0, stream>>>(path, out, coefs, deriv, info_dev, count,
				width, dimension, length, time_aug, lead_lag, end_time, prefixes, jobs, index_count);
		}
		CUDA_CHECK(cudaGetLastError());
		CUDA_CHECK(cudaStreamSynchronize(stream));
		return;
	}

	const bool use_table = count > WordPacket::capacity;
	CudaBuf<uint64_t> temp_meta;
	const uint64_t* device_table = nullptr;
	if (use_table) {
		uint64_t* dst = ws.acquire_meta(meta_total, stream);
		if (!dst) { temp_meta = CudaBuf<uint64_t>(metadata_bytes); dst = temp_meta.get(); }
		CUDA_CHECK(cudaMemcpyAsync(dst, metadata, metadata_bytes, cudaMemcpyHostToDevice, stream));
		device_table = dst;
	}
	if constexpr (Backward) if (output_bytes) CUDA_CHECK(cudaMemsetAsync(out, 0, output_bytes, stream));

	const uint64_t segs = length > 1 ? pc::mul(length - 1, lead_lag ? 2 : 1) : 0;
	const T dt = (time_aug && segs) ? end_time / T(segs) : T(0);
	for (uint64_t begin = 0; begin < count;) {
		const unsigned degree = unsigned(degrees[metadata[2 * count + begin]]);
		WordPacket packet{};
		packet.table = device_table;
		packet.count = count;
		packet.first = begin;
		uint64_t group_count = 0;
		while (begin < count && (use_table || group_count < packet.capacity) && degrees[metadata[2 * count + begin]] == degree) {
			const uint64_t w = metadata[2 * count + begin++];
			if (!use_table) {
				packet.outputs[group_count] = metadata[count + w];
				for (unsigned j = 0; j < degree; ++j)
					packet.channels[group_count * degree + j] = unsigned(indices[metadata[w] + j]);
			}
			++group_count;
		}
		const uint64_t jobs = Backward && (!degree || length <= 1) ? 0 : pc::mul(batch, group_count);
		for (uint64_t offset = 0; offset < jobs;) {
			constexpr unsigned int threads = 128;
			const uint64_t work = std::min<uint64_t>(jobs - offset, CUDA_GRID_X_LIMIT * threads);
			const unsigned int blocks = static_cast<unsigned int>((work + threads - 1) / threads);
			if (!degree || length <= 1) {
				sig_coef_identity_kernel<T><<<blocks, threads, 0, stream>>>(out, packet, group_count, width, degree, prefixes, offset, work);
			} else {
				const bool augmented = time_aug || lead_lag;
				auto run_aug = [&]<int Degree, bool Aug>() {
					if constexpr (Backward)
						sig_coef_backprop_kernel_fixed_degree<T, Degree, Aug><<<blocks, threads, 0, stream>>>(path, out, coefs, deriv,
							packet, group_count, dimension, length, width, offset, work, time_aug, lead_lag, dt);
					else
						sig_coef_kernel_fixed_degree<T, Degree, Aug><<<blocks, threads, 0, stream>>>(path, out,
							packet, group_count, dimension, length, width, prefixes, offset, work, time_aug, lead_lag, dt);
				};
				auto run = [&]<int Degree>() {
					if (augmented) run_aug.template operator()<Degree, true>();
					else run_aug.template operator()<Degree, false>();
				};
#define COEFFICIENT_CASE(M) case M: run.template operator()<M>(); break
				switch (degree) {
					COEFFICIENT_CASE(1); COEFFICIENT_CASE(2); COEFFICIENT_CASE(3); COEFFICIENT_CASE(4); COEFFICIENT_CASE(5);
					COEFFICIENT_CASE(6); COEFFICIENT_CASE(7); COEFFICIENT_CASE(8); COEFFICIENT_CASE(9); COEFFICIENT_CASE(10);
					COEFFICIENT_CASE(11); COEFFICIENT_CASE(12); COEFFICIENT_CASE(13); COEFFICIENT_CASE(14); COEFFICIENT_CASE(15);
					COEFFICIENT_CASE(16); COEFFICIENT_CASE(17); COEFFICIENT_CASE(18); COEFFICIENT_CASE(19); COEFFICIENT_CASE(20);
				}
#undef COEFFICIENT_CASE
			}
			CUDA_CHECK(cudaGetLastError());
			offset += work;
		}
	}
	// Always synchronize stream 0 before returning so callers on non-blocking
	// CUDA streams (such as JAX/XLA FFI) do not race against kernels or
	// cudaMemsetAsync launched here, and cached ws.meta_device is safe to reuse.
	CUDA_CHECK(cudaStreamSynchronize(stream));
}

void release_sig_coef_state() {
	sig_coef_workspaces().release();
}

extern "C" {
	CUSIG_API int sig_coef_cuda_f(const float* path, float* out, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug, bool lead_lag, float end_time, bool prefixes, int method) noexcept {
		CUDA_SAFE_CALL((sig_coef_dispatch_cuda<float, false>(path, out, nullptr, nullptr, multi_idx, num_multi_idx, degrees, batch_size, dimension, length, time_aug, lead_lag, end_time, prefixes, method)));
	}
	CUSIG_API int sig_coef_backprop_cuda_f(const float* path, float* out, const float* coefs, const float* derivs, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug, bool lead_lag, float end_time, int method) noexcept {
		CUDA_SAFE_CALL((sig_coef_dispatch_cuda<float, true>(path, out, coefs, derivs, multi_idx, num_multi_idx, degrees, batch_size, dimension, length, time_aug, lead_lag, end_time, true, method)));
	}
	CUSIG_API int sig_coef_cuda_d(const double* path, double* out, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug, bool lead_lag, double end_time, bool prefixes, int method) noexcept {
		CUDA_SAFE_CALL((sig_coef_dispatch_cuda<double, false>(path, out, nullptr, nullptr, multi_idx, num_multi_idx, degrees, batch_size, dimension, length, time_aug, lead_lag, end_time, prefixes, method)));
	}
	CUSIG_API int sig_coef_backprop_cuda_d(const double* path, double* out, const double* coefs, const double* derivs, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug, bool lead_lag, double end_time, int method) noexcept {
		CUDA_SAFE_CALL((sig_coef_dispatch_cuda<double, true>(path, out, coefs, derivs, multi_idx, num_multi_idx, degrees, batch_size, dimension, length, time_aug, lead_lag, end_time, true, method)));
	}
}
