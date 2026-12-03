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
#include "cu_runtime_utils.h"
#include "cu_sig_coef.h"
#include "cu_atomic.h"
#include "cu_macros.h"
#include "word_coefficient.h"
#include <algorithm>
#include <mutex>
#include <type_traits>
#include <vector>

__constant__ double c_one_over_fact_d[SIG_COEF_CUDA_MAX_DEGREE + 1];
__constant__ float c_one_over_fact_f[SIG_COEF_CUDA_MAX_DEGREE + 1];
static std::mutex c_one_over_fact_mu;

template<typename T, uint64_t DEGREE, bool Augmented>
__global__ void sig_coef_kernel_fixed_degree(
	const T* __restrict__ path,
	T* __restrict__ out,
	const uint64_t* __restrict__ multi_idx,
	const T* __restrict__ one_over_fact,
	const uint64_t* __restrict__ idx_offsets,
	const uint64_t* __restrict__ out_offsets,
	uint64_t num_multi_idx,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t path_length,
	uint64_t result_length,
	bool prefixes,
	uint64_t work_offset,
	uint64_t work_size,
	const uint64_t* __restrict__ word_order,
	bool time_aug, bool lead_lag, T end_time
) {
	const uint64_t local_idx = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
	if (local_idx >= work_size) return;
	const uint64_t global_idx = work_offset + local_idx;

	const uint64_t batch_idx = global_idx / num_multi_idx;
	const uint64_t word_idx = word_order[global_idx % num_multi_idx];

	const uint64_t idx_offset = idx_offsets[word_idx];
	const uint64_t out_offset = out_offsets[word_idx];

	const uint64_t* my_multi_idx_ptr = multi_idx + idx_offset;
	T* my_out = out + batch_idx * result_length + out_offset;
	const T* my_path = path + batch_idx * path_length * dimension;
	const uint64_t segments = (path_length - 1) * (Augmented && lead_lag ? 2 : 1);
	auto point = [&](uint64_t vertex, uint64_t channel) {
		if constexpr (!Augmented) return my_path[vertex * dimension + channel];
		else return word_coefficient::point(my_path, vertex, channel, dimension, segments, time_aug, lead_lag, end_time);
	};

	// Cache channel indices and 1/k! in registers
	uint64_t channels[DEGREE];
	T ovf[DEGREE + 1];
	#pragma unroll
	for (uint64_t i = 0; i < DEGREE; ++i) {
		channels[i] = my_multi_idx_ptr[i];
		ovf[i + 1] = one_over_fact[i + 1];
	}

	T coefs[DEGREE + 1];

	// First segment
	coefs[0] = T(1);
	T init_prod = T(1);
	#pragma unroll
	for (uint64_t i = 0; i < DEGREE; ++i) {
		init_prod *= (point(1, channels[i]) - point(0, channels[i]));
		coefs[i + 1] = init_prod * ovf[i + 1];
	}

	// Main loop: Horner-based Chen's relation
	for (uint64_t t = 2; t <= segments; ++t) {
		T dx[DEGREE];
		#pragma unroll
		for (uint64_t i = 0; i < DEGREE; ++i) {
			dx[i] = point(t, channels[i]) - point(t - 1, channels[i]);
		}

		// Horner scheme, high-to-low for in-place coefs update
		#pragma unroll
		for (uint64_t i = DEGREE; i >= 1; --i) {
			T temp = ovf[i];
			#pragma unroll
			for (uint64_t k = 0; k + 1 < i; ++k) {
				temp = temp * dx[k] + coefs[k + 1] * ovf[i - k - 1];
			}
			coefs[i] += temp * dx[i - 1];
		}
	}

	if (!prefixes) {
		*my_out = coefs[DEGREE];
	}
	else {
		#pragma unroll
		for (uint64_t i = 0; i < DEGREE; ++i) {
			my_out[i] = coefs[i + 1];
		}
	}
}

template<typename T, uint64_t DEGREE, bool Augmented>
__global__ void sig_coef_backprop_kernel_fixed_degree(
	const T* __restrict__ path,
	T* __restrict__ out,
	const T* __restrict__ coefs_in,
	const T* __restrict__ derivs_in,
	const uint64_t* __restrict__ multi_idx,
	const T* __restrict__ one_over_fact,
	const uint64_t* __restrict__ idx_offsets,
	const uint64_t* __restrict__ coef_offsets,
	uint64_t num_multi_idx,
	uint64_t batch_size,
	uint64_t dimension,
	uint64_t path_length,
	uint64_t coefs_length,
	uint64_t work_offset,
	uint64_t work_size,
	const uint64_t* __restrict__ word_order,
	bool time_aug, bool lead_lag, T end_time
) {
	const uint64_t local_idx = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
	if (local_idx >= work_size) return;
	const uint64_t global_idx = work_offset + local_idx;

	const uint64_t batch_idx = global_idx / num_multi_idx;
	const uint64_t word_idx = word_order[global_idx % num_multi_idx];

	const uint64_t idx_offset = idx_offsets[word_idx];
	const uint64_t coef_offset = coef_offsets[word_idx];

	const uint64_t* my_idx = multi_idx + idx_offset;
	const T* my_coefs = coefs_in + batch_idx * coefs_length + coef_offset;
	const T* my_derivs = derivs_in + batch_idx * coefs_length + coef_offset;
	const T* my_path = path + batch_idx * path_length * dimension;
	const uint64_t segments = (path_length - 1) * (Augmented && lead_lag ? 2 : 1);
	auto point = [&](uint64_t vertex, uint64_t channel) {
		if constexpr (!Augmented) return my_path[vertex * dimension + channel];
		else return word_coefficient::point(my_path, vertex, channel, dimension, segments, time_aug, lead_lag, end_time);
	};
	T* my_out = out + batch_idx * path_length * dimension;

	uint32_t ch[DEGREE];
	T ovf[DEGREE + 1];

	#pragma unroll
	for (uint64_t i = 0; i < DEGREE; ++i) {
		ch[i] = static_cast<uint32_t>(my_idx[i]);
		ovf[i + 1] = one_over_fact[i + 1];
	}
	ovf[0] = T(1);

	T c[DEGREE + 1];
	c[0] = T(1);
	#pragma unroll
	for (uint64_t i = 0; i < DEGREE; ++i)
		c[i + 1] = my_coefs[i];

	T d[DEGREE];
	#pragma unroll
	for (uint64_t i = 0; i < DEGREE; ++i)
		d[i] = my_derivs[i];

	T states[DEGREE];
	T prev_upd[DEGREE];
	#pragma unroll
	for (uint64_t i = 0; i < DEGREE; ++i)
		prev_upd[i] = T(0);

	for (uint64_t t = segments; t >= 1; --t) {
		T dx[DEGREE];
		#pragma unroll
		for (uint64_t i = 0; i < DEGREE; ++i)
			dx[i] = point(t, ch[i]) - point(t - 1, ch[i]);

		// The signature before the first segment is the tensor unit.
		if (t == 1) {
			#pragma unroll
			for (uint64_t i = 1; i <= DEGREE; ++i)
				c[i] = T(0);
		} else {
			T last_c = c[0];
			#pragma unroll
			for (uint64_t i = 1; i <= DEGREE; ++i) {
				const T inc = dx[i - 1];
				#pragma unroll
				for (uint64_t j = 0; j + 1 < i; ++j)
					states[j] *= inc;
				states[i - 1] = last_c * inc;
				T acc = T(0);
				#pragma unroll
				for (uint64_t j = 0; j < i; ++j)
					acc += states[j] * (((i - j) & 1) ? -ovf[i - j] : ovf[i - j]);
				last_c = c[i];
				c[i] += acc;
			}
		}

		T cur_upd[DEGREE];
		#pragma unroll
		for (uint64_t i = 0; i < DEGREE; ++i)
			cur_upd[i] = T(0);

		// Reverse each Horner row in O(i) work and O(DEGREE) scratch.
		// Ascending rows consume d[i - 1] before higher rows update it.
		#pragma unroll
		for (uint64_t i = 1; i <= DEGREE; ++i) {
			states[0] = ovf[i];
			#pragma unroll
			for (uint64_t j = 0; j + 1 < i; ++j) {
				states[j + 1] = states[j] * dx[j]
					+ c[j + 1] * ovf[i - j - 1];
			}
			const T output_deriv = d[i - 1];
			cur_upd[i - 1] += output_deriv * states[i - 1];
			T state_deriv = output_deriv * dx[i - 1];
			#pragma unroll
			for (uint64_t j = i - 1; j-- > 0;) {
				cur_upd[j] += state_deriv * states[j];
				d[j] += state_deriv * ovf[i - j - 1];
				state_deriv *= dx[j];
			}
		}

		// Merged atomicAdds: net = cur_upd - prev_upd
		#pragma unroll
		for (uint64_t i = 0; i < DEGREE; ++i) {
			if constexpr (Augmented) if (time_aug && ch[i] == dimension * (lead_lag ? 2 : 1)) continue;
			const uint64_t row = Augmented && lead_lag ? t / 2 + ((t % 2) && ch[i] >= dimension) : t;
			const uint64_t column = Augmented && lead_lag && ch[i] >= dimension ? ch[i] - dimension : ch[i];
			myAtomicAdd(&my_out[row * dimension + column], cur_upd[i] - prev_upd[i]);
		}

		#pragma unroll
		for (uint64_t i = 0; i < DEGREE; ++i)
			prev_upd[i] = cur_upd[i];
	}

	// Final: write -prev_upd to position 0
	#pragma unroll
	for (uint64_t i = 0; i < DEGREE; ++i) {
		if constexpr (Augmented) if (time_aug && ch[i] == dimension * (lead_lag ? 2 : 1)) continue;
		const uint64_t column = Augmented && lead_lag && ch[i] >= dimension ? ch[i] - dimension : ch[i];
		myAtomicAdd(&my_out[column], -prev_upd[i]);
	}
}

template<typename T>
__global__ void sig_coef_identity_kernel(T* out, const uint64_t* offsets, const uint64_t* order,
    uint64_t words, uint64_t width, uint64_t degree, bool prefixes, uint64_t offset, uint64_t work) {
    const uint64_t local = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local >= work) return;
    const uint64_t job = offset + local, sample = job / words, word = order[job % words];
    T* result = out + sample * width + offsets[word];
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
        const uint64_t degree = (w+1 < count ? metadata[w+1] : letters) - offset;
        const uint64_t pos = b * width + metadata[count+w], stride = length * dim;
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
            if (axis && word_coefficient::axis_word<T, Backward>(x, result, Backward ? seeds + pos : nullptr,
                word, degree, dim, length, prefixes, !saved, ta, ll, time, scatter)) continue;
        }
        T scratch[Dynamic ? 1 : 6 * SIG_COEF_CUDA_MAX_DEGREE + 1];
        word_coefficient::horner_word<Backward, Dynamic && Backward>(x, result,
            saved ? saved+pos : nullptr, Backward ? seeds+pos : nullptr, word,
            degree, dim, length, ta, ll, time, prefixes, !saved, Dynamic ? workspace + worker * stride_per_worker : scratch,
            scatter, stride_per_worker);
    }
}

template<class T, bool Backward>
void sig_coef_cuda_impl(const T* path, T* out, const T* coefs, const T* deriv,
    const uint64_t* indices, uint64_t count, const uint64_t* degrees, uint64_t batch,
    uint64_t dimension, uint64_t length, bool time_aug, bool lead_lag, T end_time,
    bool prefixes, bool device_metadata, bool prefix_suffix = false) {
    namespace pc = word_coefficient;
    if (!dimension) throw std::invalid_argument("Invalid coefficient dimension");
    if (!batch || !count) return;
    if (!degrees) throw std::invalid_argument("Missing coefficient degrees");
    const bool terminal = Backward && prefix_suffix && !coefs;
    const cudaStream_t stream = nullptr;
    std::vector<uint64_t> host_degrees(count);
    if (device_metadata) {
        CUDA_CHECK(cudaMemcpyAsync(host_degrees.data(), degrees, pc::mul(count, sizeof(uint64_t)), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else std::copy_n(degrees, count, host_degrees.data());
    uint64_t max_degree = 0, index_count = 0, width = 0;
    std::vector<uint64_t> metadata(pc::mul(3, count));
    for (uint64_t w = 0; w < count; ++w) {
        const uint64_t degree = host_degrees[w];
        max_degree = std::max(max_degree, degree);
        metadata[w] = index_count;
        metadata[count + w] = width;
        metadata[2 * count + w] = w;
        index_count = pc::add(index_count, degree);
        width = pc::add(width, !terminal && (Backward || prefixes) ? std::max<uint64_t>(degree, 1) : 1);
    }
    const bool deep = max_degree > SIG_COEF_CUDA_MAX_DEGREE;
    if (deep && device_metadata) throw std::invalid_argument("CUDA Horner device metadata supports word lengths through 20");
    if (index_count && !indices) throw std::invalid_argument("Missing coefficient word indices");
    std::stable_sort(metadata.begin() + 2 * count, metadata.end(), [&](uint64_t a, uint64_t b) { return host_degrees[a] < host_degrees[b]; });
    if (!device_metadata) {
        const uint64_t augmented_dimension = pc::add(pc::mul(dimension, lead_lag ? 2 : 1), time_aug ? 1 : 0);
        for (uint64_t j = 0; j < index_count; ++j)
            if (indices[j] >= augmented_dimension) throw std::invalid_argument("Coefficient word index out of range");
        if (index_count) metadata.insert(metadata.end(), indices, indices + index_count);
    }
    const uint64_t output_elements = Backward ? pc::mul(batch, pc::mul(length, dimension)) : pc::mul(batch, width);
    const uint64_t output_bytes = pc::mul(output_elements, sizeof(T));
    const uint64_t workspace = pc::add(pc::mul(metadata.size(), sizeof(uint64_t)), prefix_suffix && Backward ? sizeof(int) : 0);
    if (prefix_suffix || deep) {
        const uint64_t budget = pc::workspace_limit();
        if (workspace > budget) throw std::runtime_error("Coefficient workspace limit is too small");
        if (!deep && length > 1 && prefix_suffix_coef_cuda<T, Backward>(path, out, coefs, deriv, indices,
            host_degrees.data(), metadata.data(), count, batch, dimension, length, width, prefixes, time_aug,
            lead_lag, end_time, stream)) return;
        CudaBuf<uint64_t> info(workspace);
        CUDA_CHECK(cudaMemcpyAsync(info.get(), metadata.data(), metadata.size()*sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        if constexpr (Backward) if (output_bytes) CUDA_CHECK(cudaMemsetAsync(out, 0, output_bytes, stream));
        const uint64_t jobs = pc::mul(batch, count);
        const auto blocks = unsigned(std::min<uint64_t>(1 + (jobs-1)/128, CUDA_GRID_X_LIMIT));
        CudaBuf<T> scratch;
        if (deep) {
            const uint64_t available = (budget - workspace) / sizeof(T);
            uint64_t stride = pc::add(pc::mul(6, max_degree), 1);
            if (stride > available) throw std::runtime_error("Coefficient workspace limit is too small");
            if constexpr (Backward) if (length > 1) {
                const uint64_t segments = pc::mul(length - 1, lead_lag ? 2 : 1);
                stride += std::min(segments - 1, (available - stride) / max_degree) * max_degree;
            }
            const uint64_t workers = std::min<uint64_t>({jobs, available / stride, uint64_t(blocks) * 128});
            scratch = CudaBuf<T>(workers * stride * sizeof(T));
            divided_horner_words<T, Backward, true><<<unsigned(1 + (workers-1)/128), 128, 0, stream>>>(path, out,
                coefs, deriv, info.get(), count, width, dimension, length, time_aug, lead_lag, end_time,
                prefixes, jobs, index_count, scratch.get(), stride, workers);
        } else {
            divided_horner_words<T, Backward><<<blocks, 128, 0, stream>>>(path, out, coefs, deriv, info.get(), count,
                width, dimension, length, time_aug, lead_lag, end_time, prefixes, jobs, index_count);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }
    CudaBuf<uint64_t> device_words(workspace);
    std::lock_guard<std::mutex> lock(c_one_over_fact_mu);
    try {
        CUDA_CHECK(cudaMemcpyAsync(device_words.get(), metadata.data(), metadata.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        const uint64_t* device_indices = device_metadata ? indices : device_words.get() + 3 * count;
        void* symbol = nullptr;
        {
            T factors[SIG_COEF_CUDA_MAX_DEGREE + 1];
            factors[0] = T(1);
            for (uint64_t j = 1; j <= max_degree; ++j) factors[j] = factors[j - 1] / T(j);
            if constexpr (std::is_same_v<T, float>) {
                CUDA_CHECK(cudaMemcpyToSymbolAsync(c_one_over_fact_f, factors, (max_degree + 1) * sizeof(T), 0, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaGetSymbolAddress(&symbol, c_one_over_fact_f));
            } else {
                CUDA_CHECK(cudaMemcpyToSymbolAsync(c_one_over_fact_d, factors, (max_degree + 1) * sizeof(T), 0, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaGetSymbolAddress(&symbol, c_one_over_fact_d));
            }
        }
        const T* device_factors = static_cast<const T*>(symbol);
        if constexpr (Backward)
            if (output_bytes) CUDA_CHECK(cudaMemsetAsync(out, 0, output_bytes, stream));
        for (uint64_t begin = 0; begin < count;) {
            uint64_t end = begin + 1;
            const uint64_t degree = host_degrees[metadata[2 * count + begin]];
            while (end < count && host_degrees[metadata[2 * count + end]] == degree) ++end;
            const uint64_t group_count = end - begin;
            const uint64_t* order = device_words.get() + 2 * count + begin;
            const uint64_t jobs = Backward && (!degree || length <= 1) ? 0 : pc::mul(batch, group_count);
            for (uint64_t offset = 0; offset < jobs;) {
                constexpr unsigned int threads = 256;
                const uint64_t work = std::min<uint64_t>(jobs - offset, CUDA_GRID_X_LIMIT * threads);
                const unsigned int blocks = static_cast<unsigned int>((work + threads - 1) / threads);
                if (!degree || length <= 1) {
                    sig_coef_identity_kernel<T><<<blocks, threads, 0, stream>>>(out, device_words.get() + count,
                                                                                order, group_count, width, degree, prefixes, offset, work);
                } else {
                    auto run = [&]<uint64_t Degree>() {
                        auto launch = [&]<bool Augmented>() {
                            if constexpr (Backward)
                                sig_coef_backprop_kernel_fixed_degree<T, Degree, Augmented><<<blocks, 256, 0, stream>>>(path, out, coefs, deriv,
                                    device_indices, device_factors, device_words.get(), device_words.get() + count,
                                    group_count, batch, dimension, length, width, offset, work, order, time_aug, lead_lag, end_time);
                            else
                                sig_coef_kernel_fixed_degree<T, Degree, Augmented><<<blocks, 256, 0, stream>>>(path, out,
                                    device_indices, device_factors, device_words.get(), device_words.get() + count,
                                    group_count, batch, dimension, length, width, prefixes, offset, work, order, time_aug, lead_lag, end_time);
                        };
                        if (time_aug || lead_lag) launch.template operator()<true>();
                        else launch.template operator()<false>();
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
            begin = end;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } catch (...) {
        (void)cudaStreamSynchronize(stream);
        throw;
    }
}

template<class T, bool Backward>
void sig_coef_horner_cuda(const T* path, T* out, const T* coefs, const T* deriv,
    const uint64_t* indices, uint64_t count, const uint64_t* degrees, uint64_t batch,
    uint64_t dimension, uint64_t length, bool time_aug, bool lead_lag, T end_time,
    bool prefixes, bool device_metadata) {
    sig_coef_cuda_impl<T, Backward>(path, out, coefs, deriv, indices, count, degrees,
        batch, dimension, length, time_aug, lead_lag, end_time, prefixes, device_metadata);
}

#define INSTANTIATE_HORNER(T, B) \
template void sig_coef_horner_cuda<T, B>(const T*, T*, const T*, const T*, const uint64_t*, uint64_t, const uint64_t*, uint64_t, uint64_t, uint64_t, bool, bool, T, bool, bool)
INSTANTIATE_HORNER(float, false);
INSTANTIATE_HORNER(float, true);
INSTANTIATE_HORNER(double, false);
INSTANTIATE_HORNER(double, true);
#undef INSTANTIATE_HORNER

template<class T, bool Backward>
void sig_coef_dispatch_cuda(const T* path, T* out, const T* coefs, const T* deriv,
    const uint64_t* indices, uint64_t words, const uint64_t* degrees, uint64_t batch,
    uint64_t dimension, uint64_t length, bool time_aug, bool lead_lag, T end_time,
    bool prefixes, int method) {
    word_coefficient::check_method(method);
    if (method == word_coefficient::prefix_suffix)
        sig_coef_cuda_impl<T, Backward>(path, out, coefs, deriv, indices, words, degrees,
            batch, dimension, length, time_aug, lead_lag, end_time, prefixes, false, true);
    else
        sig_coef_horner_cuda<T, Backward>(path, out, coefs, deriv, indices, words, degrees,
            batch, dimension, length, time_aug, lead_lag, end_time, prefixes, false);
}

extern "C" {
	CUSIG_API int sig_coef_cuda_f(const float* path, float* out, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length, bool prefixes) noexcept {
		CUDA_SAFE_CALL((sig_coef_horner_cuda<float, false>(path, out, nullptr, nullptr, multi_idx, num_multi_idx, degrees, batch_size, dimension, length, false, false, 1., prefixes, true)));
	}

	CUSIG_API int sig_coef_method_cuda_f(const float* path, float* out, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length, bool prefixes, bool time_aug, bool lead_lag, float end_time, int method) noexcept {
		CUDA_SAFE_CALL((sig_coef_dispatch_cuda<float, false>(path, out, nullptr, nullptr, multi_idx, num_multi_idx, degrees, batch_size, dimension, length, time_aug, lead_lag, end_time, prefixes, method)));
	}

	CUSIG_API int sig_coef_backprop_cuda_f(const float* path, float* out, const float* coefs, const float* derivs, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length) noexcept {
		CUDA_SAFE_CALL((sig_coef_horner_cuda<float, true>(path, out, coefs, derivs, multi_idx, num_multi_idx, degrees, batch_size, dimension, length, false, false, 1., true, true)));
	}

	CUSIG_API int sig_coef_backprop_method_cuda_f(const float* path, float* out, const float* coefs, const float* derivs, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug, bool lead_lag, float end_time, int method) noexcept {
		CUDA_SAFE_CALL((sig_coef_dispatch_cuda<float, true>(path, out, coefs, derivs, multi_idx, num_multi_idx, degrees, batch_size, dimension, length, time_aug, lead_lag, end_time, true, method)));
	}

	CUSIG_API int sig_coef_cuda_d(const double* path, double* out, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length, bool prefixes) noexcept {
		CUDA_SAFE_CALL((sig_coef_horner_cuda<double, false>(path, out, nullptr, nullptr, multi_idx, num_multi_idx, degrees, batch_size, dimension, length, false, false, 1., prefixes, true)));
	}

	CUSIG_API int sig_coef_method_cuda_d(const double* path, double* out, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length, bool prefixes, bool time_aug, bool lead_lag, double end_time, int method) noexcept {
		CUDA_SAFE_CALL((sig_coef_dispatch_cuda<double, false>(path, out, nullptr, nullptr, multi_idx, num_multi_idx, degrees, batch_size, dimension, length, time_aug, lead_lag, end_time, prefixes, method)));
	}

	CUSIG_API int sig_coef_backprop_cuda_d(const double* path, double* out, const double* coefs, const double* derivs, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length) noexcept {
		CUDA_SAFE_CALL((sig_coef_horner_cuda<double, true>(path, out, coefs, derivs, multi_idx, num_multi_idx, degrees, batch_size, dimension, length, false, false, 1., true, true)));
	}

	CUSIG_API int sig_coef_backprop_method_cuda_d(const double* path, double* out, const double* coefs, const double* derivs, const uint64_t* multi_idx, uint64_t num_multi_idx, const uint64_t* degrees, uint64_t batch_size, uint64_t dimension, uint64_t length, bool time_aug, bool lead_lag, double end_time, int method) noexcept {
		CUDA_SAFE_CALL((sig_coef_dispatch_cuda<double, true>(path, out, coefs, derivs, multi_idx, num_multi_idx, degrees, batch_size, dimension, length, time_aug, lead_lag, end_time, true, method)));
	}
}
