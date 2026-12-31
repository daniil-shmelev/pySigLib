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
#include "common/cu_macros.h"
#include "common/cu_runtime_utils.h"
#include "lasso/cu_sig_lasso_kernels.cuh"
#include "sig_lasso_core.h"
#include "sig_lasso_math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace cusig_lasso {
namespace {

inline uint64_t pad32(uint64_t n) noexcept { return (n + 31ull) & ~31ull; }
inline unsigned int ceil_div_u32(uint64_t a, uint64_t b) { return static_cast<unsigned int>((a + b - 1) / b); }
inline unsigned int t4_block_size(size_t n) noexcept {
    return n <= 128 ? 32u : (n <= 512 ? 64u : (n <= 2048 ? 128u : kBlockSize));
}

template<typename Fn>
inline void dispatch_single_target(bool single_t, Fn&& fn) {
    if (single_t) fn(std::true_type{});
    else fn(std::false_type{});
}

template<typename Fn>
inline void dispatch_gemm_tile(uint64_t M, uint64_t N, uint64_t B, Fn&& fn) {
    if (M <= 20)
        fn(std::integral_constant<int, 16>{}, std::integral_constant<int, 128>{},
           dim3(ceil_div_u32(N, 128), ceil_div_u32(M, 16), static_cast<unsigned int>(B)));
    else if (M <= 32)
        fn(std::integral_constant<int, 32>{}, std::integral_constant<int, 128>{},
           dim3(ceil_div_u32(N, 128), ceil_div_u32(M, 32), static_cast<unsigned int>(B)));
    else
        fn(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{},
           dim3(ceil_div_u32(N, 64), ceil_div_u32(M, 64), static_cast<unsigned int>(B)));
    check_cuda_kernel_launch();
}

template<typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    std::shared_ptr<void> owner;
    T* get() const noexcept { return ptr; }
    explicit operator bool() const noexcept { return ptr != nullptr; }
};

struct InternalLevel {
    size_t depth = 0, n_planes = 0;
    std::vector<siglasso::Word> words;
    DevBuf<double> val_d, coeff_d, tt_d, integrals_d;
    DevBuf<float> moments_f, moment_l2_f;
};

struct QueryContext {
    size_t n_targets = 1, capacity = 0, global_best_deg = 1;
    bool single_mode = true, max_mode = false, max_per_target = false;
    const siglasso::ActiveWords* single_active = nullptr;
    siglasso::SearchResult* single_result = nullptr;
    const std::vector<siglasso::Separation*>* sep_queries = nullptr;
    double alpha = 0.0, threshold = 0.0, global_best = 0.0, residual_mass = 0.0, r_scale = 0.0;
    double raw_scales[kMaxTargets]{}, muls[kMaxTargets]{}, best_scores[kMaxTargets]{};
    double host_target_cut[kMaxTargets]{}, host_raw_cut[kMaxTargets]{}, terminal_caps[2]{};
    size_t best_degs[kMaxTargets]{};

    DevBuf<double> res_d, target_cut_d, target_raw_cut_d, omitted_d;
    DevBuf<float> batch_abs_f, res_signed_f, res_abs_f;
    DevBuf<float> w_norm_f, w_he_f, w_bm_f, w_rem_f; // optional GEMM-T4 [T*d, ...]
    DevBuf<uint32_t> counters_d;
};

struct PinnedScratch { uint32_t counters[4]; int err; double omitted; double stats[3]; };
struct PinnedDeleter { void operator()(PinnedScratch* p) const noexcept { if (p) (void)cudaFreeHost(p); } };

struct ScratchPool {
    cudaStream_t stream = nullptr;
    cudaMemPool_t private_pool = nullptr;
    bool async = false;

    void retain_workspace(int device, uint64_t threshold) {
        cudaMemPoolProps props{};
        props.allocType = cudaMemAllocationTypePinned;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id = device;
        CUDA_CHECK(cudaMemPoolCreate(&private_pool, &props));
        CUDA_CHECK(cudaMemPoolSetAttribute(private_pool, cudaMemPoolAttrReleaseThreshold, &threshold));
    }

    cudaError_t allocate(void** ptr, size_t bytes) const {
        if (private_pool) return cudaMallocFromPoolAsync(ptr, bytes, private_pool, stream);
        return async ? cudaMallocAsync(ptr, bytes, stream) : cudaMalloc(ptr, bytes);
    }

    void free_block(void* ptr) const noexcept {
        if (!ptr) return;
        if (async) (void)cudaFreeAsync(ptr, stream);
        else { (void)cudaStreamSynchronize(stream); (void)cudaFree(ptr); }
    }

    ~ScratchPool() { if (private_pool) (void)cudaMemPoolDestroy(private_pool); }
};

template<typename AllocScratch>
void launch_eval_words_batched(
    const double* inc_d, const uint64_t* letters_d, const uint64_t* offsets_d,
    const double* inv_w_d, const double* w_d, double* out_d,
    size_t n_words, size_t max_deg, size_t n, uint64_t n_pad, size_t l,
    bool scale_by_factorial, cudaStream_t stream, AllocScratch&& alloc_scratch
) {
    for (size_t offset = 0; offset < n_words; ) {
        const auto chunk = make_cuda_batch_grid_chunk(ceil_div_u32(n_pad, kBlockSize), n_words, offset);
        if (max_deg <= 16) {
            eval_words_horner_d_kernel<<<chunk.grid, kBlockSize, 0, stream>>>(
                inc_d, letters_d, offsets_d + offset, inv_w_d, w_d,
                out_d + offset * n_pad, chunk.size, n, n_pad, l, scale_by_factorial);
        } else {
            auto scratch = alloc_scratch(siglasso::multiply(siglasso::multiply(chunk.size, max_deg + 1), n_pad));
            eval_words_general_d_kernel<<<chunk.grid, kBlockSize, 0, stream>>>(
                inc_d, letters_d, offsets_d + offset, inv_w_d, w_d, scratch.get(),
                out_d + offset * n_pad, chunk.size, max_deg, n, n_pad, l, scale_by_factorial);
        }
        check_cuda_kernel_launch();
        offset += chunk.size;
    }
}

class LassoCUDA final : public siglasso::Backend {
    cudaStream_t stream_ = nullptr;
    int device_ = 0;
    std::shared_ptr<ScratchPool> pool_;
    uint64_t n_pad_ = 0;
    bool terminal_only_ = false, use_groups_ = false;
    size_t proposal_degree_ = 0, root_planes_ = 0, n_groups_ = 0;
    std::unique_ptr<PinnedScratch, PinnedDeleter> pinned_;

    siglasso::Array responses_;
    std::vector<size_t> ext_of_int_, int_of_ext_;

    DevBuf<double> d_inc_d_, d_tv_d_, d_endpoints_d_, d_weights_, d_inv_weights_;
    DevBuf<float> d_inc_f_, d_tail_inc_f_, d_term_norms_, d_tail_l2_, d_leaf_boxes_;
    DevBuf<float> d_root_norm_, d_root_tail_, d_group_norms_, d_group_tail_;
    DevBuf<float> d_tt_suffix_, d_root_moments_, d_root_l2_;
    DevBuf<uint16_t> d_leaf_panels_, d_group_panels_;

    uint32_t read_u32(const uint32_t* d_ptr) {
        CUDA_CHECK(cudaMemcpyAsync(&pinned_->counters[0], d_ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return pinned_->counters[0];
    }

    void read_u32x2(const uint32_t* d_ptr, uint32_t out[2]) {
        CUDA_CHECK(cudaMemcpyAsync(pinned_->counters, d_ptr, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        out[0] = pinned_->counters[0]; out[1] = pinned_->counters[1];
    }

    uint32_t read_groups(const uint32_t* counter, uint64_t tasks, siglasso::BoundCounts* level) {
        if (!level) return read_u32(counter);
        uint32_t counts[2];
        read_u32x2(counter, counts);
        level->groups += tasks;
        level->pruned += tasks - counts[0];
        const uint64_t padding = n_groups_ * kGroupWidth - options.dimension;
        level->singletons += uint64_t(counts[0]) * kGroupWidth - uint64_t(counts[1]) * padding;
        return counts[0];
    }

public:
    template<typename T>
    DevBuf<T> alloc_dev(size_t count) {
        if (!count) return {};
        const size_t bytes = siglasso::multiply(count, sizeof(T));
        budget->acquire(bytes, bytes);
        const size_t alloc_bytes = (bytes + 255ull) & ~255ull;
        void* p = nullptr;
        cudaError_t err = pool_->allocate(&p, alloc_bytes);
        if (err == cudaErrorMemoryAllocation && pool_->private_pool) {
            (void)cudaGetLastError();
            (void)cudaMemPoolTrimTo(pool_->private_pool, 0);
            err = pool_->allocate(&p, alloc_bytes);
        }
        if (err != cudaSuccess) {
            budget->release(bytes, bytes);
            if (err == cudaErrorMemoryAllocation) { (void)cudaGetLastError(); throw siglasso::BudgetExceeded(); }
            throw cuda_runtime_error(err);
        }
        return {
            static_cast<T*>(p), count,
            std::shared_ptr<void>(p, [account = budget, bytes, pool = pool_](void* ptr) {
                pool->free_block(ptr);
                account->release(bytes, bytes);
            })
        };
    }

    size_t panel_width() const {
        const size_t l = options.length - 1;
        if (options.degree >= 5 && l > 1 && l <= 16) {
            const size_t rows = options.dimension + options.degree * (options.degree + 1) / 2;
            if (!options.memory_limit || (n_pad_ && rows <= options.memory_limit / 16 / sizeof(float) / n_pad_ / l))
                return 1;
        }
        return !options.memory_limit && options.degree >= 3 && options.dimension <= 128 && l <= 32 ? 4 : 6;
    }

    size_t panels() const { const size_t pw = panel_width(); return (options.length - 1 + pw - 1) / pw; }
    bool joint_search_enabled() const { return options.response_batch_size > 1; }
    size_t search_degree() const override { return proposal_degree_ ? proposal_degree_ : options.degree; }
    bool has_channel_permutation() const override { return !ext_of_int_.empty(); }

    siglasso::Word to_external_word(const siglasso::Word& w) const override {
        if (ext_of_int_.empty()) return w;
        siglasso::Word out(w.size());
        for (size_t i = 0; i < w.size(); ++i) out[i] = ext_of_int_[w[i]];
        return out;
    }

    siglasso::Word to_internal_word(const siglasso::Word& w) const override {
        if (int_of_ext_.empty()) return w;
        siglasso::Word out(w.size());
        for (size_t i = 0; i < w.size(); ++i) out[i] = int_of_ext_[w[i]];
        return out;
    }

    template<typename T>
    LassoCUDA(const siglasso::SearchOptions& o, const T* d_paths, const T* d_y, std::shared_ptr<siglasso::Budget> bdg = {})
        : Backend(o, std::move(bdg)), stream_(cusig_active_stream()), n_pad_(pad32(o.samples)) {
        CUDA_CHECK(cudaGetDevice(&device_));
        pool_ = std::make_shared<ScratchPool>();
        pool_->stream = stream_;
        pool_->async = cuda_device_supports_memory_pools(device_);
        if (pool_->async) {
            if (o.memory_limit == 0) pool_->retain_workspace(device_, 512ull << 20);
            else if (d_y && o.degree >= 5 && o.memory_limit >= (256ull << 20))
                pool_->retain_workspace(device_, std::min<size_t>(o.memory_limit / 2, 2ull << 30));
        }
        terminal_only_ = (d_y != nullptr) && o.degree <= 2;
        PinnedScratch* p_raw = nullptr;
        CUDA_CHECK(cudaHostAlloc(&p_raw, sizeof(PinnedScratch), cudaHostAllocDefault));
        pinned_.reset(p_raw);

        std::vector<double> inv_w(o.degree + 1, 1.0);
        for (size_t k = 1; k <= o.degree; ++k) inv_w[k] = 1.0 / weights[k];
        for (size_t a = 1; a + 3 <= o.degree; ++a) {
            const double sc = inv_w[a + 1];
            inv_w.push_back(sc / static_cast<double>(a + 2));
            inv_w.push_back(sc / static_cast<double>(a + 3));
        }
        d_weights_ = alloc_dev<double>(weights.size());
        d_inv_weights_ = alloc_dev<double>(inv_w.size());
        CUDA_CHECK(cudaMemcpyAsync(d_weights_.get(), weights.data(), weights.size() * sizeof(double), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_inv_weights_.get(), inv_w.data(), inv_w.size() * sizeof(double), cudaMemcpyHostToDevice, stream_));

        auto d_err = alloc_dev<int>(1);
        pinned_->err = 999;
        CUDA_CHECK(cudaMemcpyAsync(d_err.get(), &pinned_->err, sizeof(int), cudaMemcpyHostToDevice, stream_));

        if (d_y) {
            const size_t y_total = siglasso::multiply(o.samples, o.targets);
            responses_ = alloc(y_total);
            auto d_y_tmp = alloc_dev<double>(y_total);
            validate_y_kernel<T><<<ceil_div_u32(y_total, kBlockSize), kBlockSize, 0, stream_>>>(
                d_y, d_y_tmp.get(), y_total, o.loss, d_err.get());
            check_cuda_kernel_launch();
            CUDA_CHECK(cudaMemcpyAsync(responses_.data, d_y_tmp.get(), y_total * sizeof(double), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaMemcpyAsync(&pinned_->err, d_err.get(), sizeof(int), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            if (pinned_->err == 1) throw std::invalid_argument("Targets must be finite");
            if (pinned_->err == 2) throw std::invalid_argument("Logistic targets must be binary");
            if (pinned_->err == 3) throw std::invalid_argument("Poisson targets must be nonnegative counts");
        }

        const size_t n = o.samples, length = o.length, d = o.dimension, segments = length - 1;
        auto d_total_v = alloc_dev<double>(n), d_inv_v = alloc_dev<double>(n);
        pinned_->err = 999;
        CUDA_CHECK(cudaMemcpyAsync(d_err.get(), &pinned_->err, sizeof(int), cudaMemcpyHostToDevice, stream_));
        compute_variation_kernel<T><<<ceil_div_u32(n, 4), 128, (d <= 32) ? (4 * 544 * sizeof(T)) : 0, stream_>>>(
            d_paths, d_total_v.get(), d_inv_v.get(), n, length, d, d_err.get());
        check_cuda_kernel_launch();
        CUDA_CHECK(cudaMemcpyAsync(&pinned_->err, d_err.get(), sizeof(int), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (pinned_->err != 999) throw std::invalid_argument("Paths must be finite");
        if (segments == 0) return;

        const size_t inc_elems = siglasso::multiply(siglasso::multiply(d, segments), n_pad_);
        auto d_inc_raw = alloc_dev<double>(inc_elems);
        const bool permute = !o.selected_only && d > 1 && o.degree > 1;
        DevBuf<double> d_energy;
        if (permute) {
            d_energy = alloc_dev<double>(d);
            CUDA_CHECK(cudaMemsetAsync(d_energy.get(), 0, d * sizeof(double), stream_));
        }
        extract_increments_tiled_kernel<T><<<dim3(ceil_div_u32(n_pad_, 32), ceil_div_u32(d, 32)), dim3(32, 8), 0, stream_>>>(
            d_paths, d_total_v.get(), d_inv_v.get(), d_inc_raw.get(),
            permute ? d_energy.get() : nullptr, nullptr, n, n_pad_, length, d, d);
        check_cuda_kernel_launch();

        if (!o.selected_only) {
            d_tv_d_ = alloc_dev<double>(n);
            compute_normalized_tv_kernel<<<ceil_div_u32(n, kBlockSize), kBlockSize, 0, stream_>>>(
                d_inc_raw.get(), d_tv_d_.get(), n, n_pad_, segments, d);
            check_cuda_kernel_launch();
        }

        DevBuf<uint64_t> d_ext;
        if (permute) {
            std::vector<double> total_energy(d, 0.0);
            CUDA_CHECK(cudaMemcpyAsync(total_energy.data(), d_energy.get(), d * sizeof(double), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            std::vector<std::pair<double, size_t>> rank(d);
            for (size_t a = 0; a < d; ++a) rank[a] = {-total_energy[a], a};
            std::sort(rank.begin(), rank.end());
            ext_of_int_.resize(d); int_of_ext_.resize(d);
            std::vector<uint64_t> ext_u64(d);
            for (size_t r = 0; r < d; ++r) {
                ext_of_int_[r] = ext_u64[r] = rank[r].second;
                int_of_ext_[rank[r].second] = r;
            }
            d_ext = alloc_dev<uint64_t>(d);
            CUDA_CHECK(cudaMemcpyAsync(d_ext.get(), ext_u64.data(), d * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_));
            d_inc_d_ = alloc_dev<double>(inc_elems);
        } else {
            d_inc_d_ = std::move(d_inc_raw);
        }

        if (permute || (!o.selected_only && o.degree > 1)) {
            d_inc_f_ = alloc_dev<float>(inc_elems);
            if (!o.memory_limit || inc_elems * sizeof(float) <= budget->available() / 4)
                d_tail_inc_f_ = alloc_dev<float>(inc_elems);
            dim3 grid(ceil_div_u32(n_pad_, kBlockSize), static_cast<unsigned int>(d));
            permute_and_cast_increments_kernel<<<grid, kBlockSize, 0, stream_>>>(
                permute ? d_inc_raw.get() : d_inc_d_.get(), permute ? d_inc_d_.get() : nullptr,
                d_inc_f_.get(), d_tail_inc_f_.get(), d_ext.get(), n, n_pad_, segments, d);
            check_cuda_kernel_launch();
        }
    }

    siglasso::Array response(size_t target) override {
        auto result = alloc(options.samples);
        for (size_t i = 0; i < options.samples; ++i) result.data[i] = responses_.data[i * options.targets + target];
        return result;
    }

    // ---- GPU Preparation ----
    void prepare() override {
        const size_t n = options.samples, l = options.length - 1, d = options.dimension, m = options.degree;
        if (options.selected_only || l == 0) return;

        d_endpoints_d_ = alloc_dev<double>(siglasso::multiply(d, n_pad_));
        d_term_norms_ = alloc_dev<float>(siglasso::multiply(d, n_pad_));
        if (!options.memory_limit || siglasso::multiply(d, n_pad_) * sizeof(float) <= budget->available() / 8)
            d_tail_l2_ = alloc_dev<float>(siglasso::multiply(d, n_pad_));
        if (l >= 6 && (!options.memory_limit || siglasso::multiply(d * kLeafPlanes, n_pad_) * sizeof(float) <= budget->available() / 6))
            d_leaf_boxes_ = alloc_dev<float>(siglasso::multiply(d * kLeafPlanes, n_pad_));

        const double err = siglasso::terminal_roundoff(0, n * l, l);
        const double tiny_l = 32.0 * static_cast<double>(l + 1) * std::numeric_limits<double>::min();
        const dim3 d_grid(ceil_div_u32(n_pad_, kBlockSize), static_cast<unsigned int>(d));
        prepare_leaf_stats_kernel<<<d_grid, kBlockSize, 0, stream_>>>(
            d_inc_d_.get(), d_term_norms_.get(), d_tail_l2_.get(), d_endpoints_d_.get(),
            d_leaf_boxes_.get(), n, n_pad_, l, d, err, tiny_l);
        check_cuda_kernel_launch();

        const size_t n_panels = panels(), pw = panel_width();
        if (!terminal_only_) {
            d_leaf_panels_ = alloc_dev<uint16_t>(siglasso::multiply(siglasso::multiply(d, n_panels), n_pad_));
            prepare_compact_panels_kernel<<<d_grid, kBlockSize, 0, stream_>>>(
                d_inc_d_.get(), d_leaf_panels_.get(), n, n_pad_, l, d, pw, n_panels);
            check_cuda_kernel_launch();
        }

        n_groups_ = (d + kGroupWidth - 1) / kGroupWidth;
        use_groups_ = (d >= 16);
        d_root_norm_ = alloc_dev<float>(n_pad_);
        if (d_tail_l2_) d_root_tail_ = alloc_dev<float>(n_pad_);
        if (use_groups_) {
            d_group_norms_ = alloc_dev<float>(siglasso::multiply(n_groups_, n_pad_));
            if (d_tail_l2_) d_group_tail_ = alloc_dev<float>(siglasso::multiply(n_groups_, n_pad_));
            if (!terminal_only_) d_group_panels_ = alloc_dev<uint16_t>(siglasso::multiply(siglasso::multiply(n_groups_, n_panels), n_pad_));
        }
        prepare_group_envelopes_kernel<<<ceil_div_u32(n_pad_, kBlockSize), kBlockSize, 0, stream_>>>(
            d_term_norms_.get(), d_tail_l2_.get(), d_leaf_panels_.get(),
            d_root_norm_.get(), d_root_tail_.get(), d_group_norms_.get(), d_group_tail_.get(),
            d_group_panels_.get(), n_pad_, d, n_groups_, n_panels);
        check_cuda_kernel_launch();
        if (terminal_only_) { CUDA_CHECK(cudaStreamSynchronize(stream_)); return; }

        const size_t planes = m * (m - 1) / 2;
        d_tt_suffix_ = alloc_dev<float>(siglasso::multiply(planes, siglasso::multiply(l, n_pad_)));
        CUDA_CHECK(cudaMemsetAsync(d_tt_suffix_.get(), 0, d_tt_suffix_.count * sizeof(float), stream_));
        const double eps1 = 16.0 * static_cast<double>(l + 2) * std::numeric_limits<double>::epsilon();
        const dim3 tt_grid(ceil_div_u32(n, kBlockSize), static_cast<unsigned int>(std::min<size_t>(d, 32)));
        prepare_tt_q1_kernel<<<tt_grid, kBlockSize, 0, stream_>>>(
            d_inc_d_.get(), d_tt_suffix_.get(), d_inv_weights_.get(), n, n_pad_, l, d, m, eps1);
        check_cuda_kernel_launch();
        for (size_t q = 2; q < m; ++q) {
            prepare_tt_q_kernel<<<tt_grid, kBlockSize, 0, stream_>>>(
                d_inc_d_.get(), d_tt_suffix_.get(), d_inv_weights_.get(), n, n_pad_, l, d, m, q);
            check_cuda_kernel_launch();
        }

        const size_t q_begin = options.exact_degree ? m : 1;
        root_planes_ = options.exact_degree ? 1 : m;
        d_root_moments_ = alloc_dev<float>(siglasso::multiply(root_planes_, siglasso::multiply(n_panels, n_pad_)));
        d_root_l2_ = alloc_dev<float>(siglasso::multiply(root_planes_, n_pad_));
        const double l2_pad = 1.0 + 16.0 * static_cast<double>(l + 1) * std::numeric_limits<double>::epsilon();
        const double tiny = 32.0 * static_cast<double>(n + 1) * static_cast<double>(l + 1) * std::numeric_limits<double>::min();
        compute_root_moments_kernel<<<dim3(ceil_div_u32(n_pad_, kBlockSize), static_cast<unsigned int>(root_planes_)), kBlockSize, 0, stream_>>>(
            d_tt_suffix_.get(), d_weights_.get(), d_root_moments_.get(), d_root_l2_.get(),
            n, n_pad_, l, m, q_begin, root_planes_, pw, n_panels, l2_pad, tiny);
        check_cuda_kernel_launch();
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    DevBuf<double> eval_words_exact_dev(const std::vector<siglasso::Word>& words, bool scale_by_factorial) {
        const size_t h_count = words.size(), n = options.samples, l = options.length - 1;
        auto d_out = alloc_dev<double>(siglasso::multiply(h_count, n_pad_));
        if (!h_count) return d_out;
        if (l == 0) { CUDA_CHECK(cudaMemsetAsync(d_out.get(), 0, d_out.count * sizeof(double), stream_)); return d_out; }
        std::vector<uint64_t> h_letters, h_offsets(h_count + 1, 0);
        size_t max_deg = 0;
        for (size_t h = 0; h < h_count; ++h) {
            max_deg = std::max(max_deg, words[h].size());
            h_letters.insert(h_letters.end(), words[h].begin(), words[h].end());
            h_offsets[h + 1] = h_letters.size();
        }
        auto d_letters = alloc_dev<uint64_t>(h_letters.size()), d_offsets = alloc_dev<uint64_t>(h_offsets.size());
        CUDA_CHECK(cudaMemcpyAsync(d_letters.get(), h_letters.data(), h_letters.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_offsets.get(), h_offsets.data(), h_offsets.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_));
        launch_eval_words_batched(
            d_inc_d_.get(), d_letters.get(), d_offsets.get(), d_inv_weights_.get(), d_weights_.get(), d_out.get(),
            h_count, max_deg, n, n_pad_, l, scale_by_factorial, stream_,
            [&](size_t elems) { return alloc_dev<double>(elems); });
        return d_out;
    }

    siglasso::NodePtr eval_single_word_host(const siglasso::Word& word) {
        auto node = std::make_shared<siglasso::Node>();
        node->word = word;
        node->values = alloc(options.samples);
        if (options.length <= 1) { std::fill_n(node->values.data, options.samples, 0.0); return node; }
        auto d_col = eval_words_exact_dev({word}, false);
        CUDA_CHECK(cudaMemcpyAsync(node->values.data, d_col.get(), options.samples * sizeof(double), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return node;
    }

    void sync_cutoffs_to_device(QueryContext& qctx) {
        if (qctx.single_mode) {
            double cut = qctx.alpha;
            if (qctx.capacity && qctx.single_result->candidates.size() == qctx.capacity)
                cut = std::max(cut, qctx.single_result->candidates.front().score);
            qctx.host_target_cut[0] = qctx.host_raw_cut[0] = cut;
        }
        CUDA_CHECK(cudaMemcpyAsync(qctx.target_cut_d.get(), qctx.host_target_cut, qctx.n_targets * sizeof(double), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(qctx.target_raw_cut_d.get(), qctx.host_raw_cut, qctx.n_targets * sizeof(double), cudaMemcpyHostToDevice, stream_));
    }

    void verify_and_admit_hits(QueryContext& qctx, const std::vector<siglasso::Word>& hit_words) {
        if (hit_words.empty()) return;
        const size_t n = options.samples, n_t = qctx.n_targets;
        std::vector<siglasso::Word> filtered;
        filtered.reserve(hit_words.size());
        for (const auto& w : hit_words) {
            if (highest_degree_only && w.size() < options.degree) continue;
            if (qctx.single_mode && qctx.single_active && !qctx.single_active->empty() && qctx.single_active->count(w)) continue;
            filtered.push_back(w);
        }
        if (filtered.empty()) return;

        const size_t H = filtered.size();
        DevBuf<double> d_cols = eval_words_exact_dev(filtered, false);
        auto d_dots = alloc_dev<double>(siglasso::multiply(H, n_t));
        score_columns_exact_d_kernel<<<dim3(static_cast<unsigned int>(H), static_cast<unsigned int>(n_t)), kBlockSize, 0, stream_>>>(
            d_cols.get(), qctx.res_d.get(), d_dots.get(), H, static_cast<uint32_t>(n_t), n, n_pad_);
        check_cuda_kernel_launch();
        std::vector<double> h_dots(H * n_t);
        CUDA_CHECK(cudaMemcpyAsync(h_dots.data(), d_dots.get(), h_dots.size() * sizeof(double), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        std::vector<std::pair<siglasso::Array, size_t>> pending_cols;
        bool cutoffs_changed = false;
        auto fetch_col = [&](size_t h) -> siglasso::Array {
            auto arr = alloc(n);
            pending_cols.emplace_back(arr, h);
            return arr;
        };

        for (size_t h = 0; h < H; ++h) {
            const auto& word = filtered[h];
            const double factor = weights[word.size()] / static_cast<double>(n);
            if (qctx.single_mode) {
                const double score = siglasso::finite(std::abs(h_dots[h]) * factor);
                qctx.single_result->omitted = std::max(qctx.single_result->omitted, siglasso::guard(score));
                if (score > qctx.alpha &&
                    siglasso::shortlist(qctx.single_result->candidates, qctx.capacity, word, score, [&] { return fetch_col(h); })) {
                    ++stats.constructed;
                    if (qctx.capacity && qctx.single_result->candidates.size() == qctx.capacity &&
                        qctx.single_result->candidates.front().score > qctx.host_target_cut[0])
                        cutoffs_changed = true;
                }
            } else if (qctx.max_mode) {
                for (size_t u = 0; u < n_t; ++u) {
                    const double score = siglasso::finite(std::abs(h_dots[h * n_t + u]) * factor);
                    if (qctx.max_per_target) {
                        if (score > qctx.best_scores[u]) {
                            qctx.best_scores[u] = score; qctx.best_degs[u] = word.size();
                            const double nr = score * (1.0 - 1e-11), ns = nr * qctx.raw_scales[u];
                            if (nr > qctx.host_raw_cut[u]) { qctx.host_raw_cut[u] = nr; cutoffs_changed = true; }
                            if (ns > qctx.host_target_cut[u]) { qctx.host_target_cut[u] = ns; cutoffs_changed = true; }
                        }
                    } else if (score > qctx.global_best) {
                        qctx.global_best = score; qctx.global_best_deg = word.size();
                        const double nc = score * (1.0 - 1e-11);
                        for (size_t v = 0; v < n_t; ++v) {
                            if (nc > qctx.host_raw_cut[v]) { qctx.host_raw_cut[v] = nc; cutoffs_changed = true; }
                            if (nc > qctx.host_target_cut[v]) { qctx.host_target_cut[v] = nc; cutoffs_changed = true; }
                        }
                    }
                }
            } else {
                siglasso::Array shared_col;
                for (size_t u = 0; u < n_t; ++u) {
                    auto* sep = (*qctx.sep_queries)[u];
                    if (!sep->active.empty() && sep->active.count(word)) continue;
                    const double score = siglasso::finite(std::abs(h_dots[h * n_t + u]) * factor);
                    if (score <= sep->penalty) continue;
                    sep->found.omitted = std::max(sep->found.omitted, siglasso::guard(score));
                    if (score <= sep->threshold) continue;
                    siglasso::shortlist(sep->found.candidates, sep->capacity, word, score, [&] {
                        if (!shared_col.owner) shared_col = fetch_col(h);
                        return shared_col;
                    });
                }
            }
        }
        bool queued_copies = false;
        for (const auto& [arr, h] : pending_cols) {
            if (arr.owner.use_count() > 1) {
                CUDA_CHECK(cudaMemcpyAsync(arr.data, d_cols.get() + h * n_pad_, n * sizeof(double), cudaMemcpyDeviceToHost, stream_));
                queued_copies = true;
            }
        }
        if (queued_copies) CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (cutoffs_changed) sync_cutoffs_to_device(qctx);
    }

    template<typename WordAt>
    void score_and_admit_cols(QueryContext& qctx, const double* cols_d, size_t cnt, size_t deg, WordAt&& word_at) {
        auto d_hit_idx = alloc_dev<uint32_t>(cnt);
        CUDA_CHECK(cudaMemsetAsync(qctx.counters_d.get(), 0, sizeof(uint32_t), stream_));
        score_and_filter_cols_d_kernel<<<static_cast<unsigned int>(cnt), kBlockSize, 0, stream_>>>(
            cols_d, qctx.res_d.get(), qctx.target_raw_cut_d.get(), weights[deg] / static_cast<double>(options.samples),
            cnt, static_cast<uint32_t>(qctx.n_targets), options.samples, n_pad_, qctx.single_mode,
            d_hit_idx.get(), qctx.counters_d.get(), qctx.omitted_d.get());
        check_cuda_kernel_launch();
        const uint32_t n_h = read_u32(qctx.counters_d.get());
        if (!n_h) return;
        std::vector<uint32_t> h_idx(n_h);
        CUDA_CHECK(cudaMemcpyAsync(h_idx.data(), d_hit_idx.get(), n_h * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        std::vector<siglasso::Word> words;
        words.reserve(n_h);
        for (uint32_t idx : h_idx) words.push_back(word_at(idx));
        verify_and_admit_hits(qctx, words);
    }

    GpuQueryParams make_qp(const QueryContext& qctx, size_t deg) const {
        const size_t n = options.samples, l = options.length - 1;
        GpuQueryParams qp{};
        qp.n = n; qp.n_pad = n_pad_; qp.l = l; qp.d = options.dimension;
        qp.n_targets = static_cast<uint32_t>(qctx.n_targets);
        qp.single_mode = qctx.single_mode ? 1u : 0u;
        qp.count_bounds = options.count_bounds;
        const double rounding = siglasso::terminal_roundoff(options.degree, n, l);
        qp.slack = rounding * std::max(qctx.terminal_caps[0], qctx.terminal_caps[1]) / static_cast<double>(n) + 1e-15;
        qp.tiny = 32.0 * static_cast<double>(n + 1) * static_cast<double>(l + 1) * std::numeric_limits<double>::min();
        qp.r_scale = qctx.r_scale;
        qp.score_scale = weights[deg] / static_cast<double>(n);
        qp.scale_q = (1.0 + rounding) * qp.score_scale;
        const double flt_eps = static_cast<double>(std::numeric_limits<float>::epsilon());
        const double dbl_eps = std::numeric_limits<double>::epsilon();
        const double flt_term = static_cast<double>(l + 8) * flt_eps;
        qp.pad_f = (flt_term < 0.25)
            ? (flt_term / (1.0 - flt_term) + 64.0 * static_cast<double>(n + 1) * dbl_eps)
            : std::numeric_limits<double>::infinity();
        const double flt_min = static_cast<double>(std::numeric_limits<float>::min());
        const double dbl_min = std::numeric_limits<double>::min();
        for (size_t t = 0; t < qctx.n_targets; ++t) {
            qp.mul[t] = qctx.muls[t];
            qp.tiny_f[t] = 64.0 * static_cast<double>(l + 4) * flt_min * (qctx.residual_mass / std::max(qctx.muls[t], 1e-300))
                + 64.0 * static_cast<double>(n + 1) * dbl_min;
        }
        return qp;
    }

    // ---- Run T3b (if !compacted) + T4 (GEMM-T4 or adaptive block) + T5 (fused GEMM or sparse) + T6 ----
    template<bool IsQ2>
    void run_first_letter_stage(
        QueryContext& qctx, const PairU32* d_surv_mb_chunk,
        const float* d_I_f, const float* d_J_f, const float* d_norm_b_f, const float* d_h_err_f, const float* d_proj_b_f,
        size_t m_in, size_t m_orig_cap, bool compacted, const uint32_t* d_alive_orig_idx, size_t deg,
        const std::function<siglasso::Word(const HitTriple&)>& build_word
    ) {
        if (!m_in) return;
        const size_t n = options.samples, l = options.length - 1, d = options.dimension;
        const bool single_t = (qctx.n_targets == 1);
        GpuQueryParams qp = make_qp(qctx, deg);

        auto* level = options.count_bounds ? &bounds[deg - 1] : nullptr;
        DevBuf<uint32_t> d_alive_mb;
        uint32_t m_alive = static_cast<uint32_t>(m_in);
        if (!compacted) {
            d_alive_mb = alloc_dev<uint32_t>(m_in);
            CUDA_CHECK(cudaMemsetAsync(qctx.counters_d.get(), 0, sizeof(uint32_t), stream_));
            dispatch_single_target(single_t, [&](auto st) {
                screen_norm_rows_kernel<decltype(st)::value><<<static_cast<unsigned int>(m_in), kBlockSize, 0, stream_>>>(
                    nullptr, m_in, 1, d_norm_b_f, d_root_norm_.get(), qctx.batch_abs_f.get(), qctx.target_cut_d.get(),
                    qp, d_alive_mb.get(), nullptr, qctx.counters_d.get(), qctx.omitted_d.get());
            });
            check_cuda_kernel_launch();
            m_alive = read_u32(qctx.counters_d.get());
            if (level) { level->whole += m_in; level->pruned += m_in - m_alive; }
            if (!m_alive) return;
        }

        // T4: GEMM-T4 fast path (N <= 4096, m_alive >= 16, d >= 8) vs adaptive block path
        DevBuf<ContractTile> d_tiles;
        const uint64_t n_a_blocks = (d + 3) >> 2;
        bool used_gemm_t4 = false;
        if (n <= 4096 && m_alive >= 16 && d >= 8 && qctx.w_norm_f) {
            const uint64_t M_t4 = static_cast<uint64_t>(qctx.n_targets) * d;
            const bool do_proj = (d_proj_b_f != nullptr && qctx.w_bm_f && l >= 6 && qctx.r_scale > 0.0);
            const bool do_he = (d_h_err_f != nullptr && qctx.w_he_f);
            const bool need_compact = (!compacted && m_alive < m_in);
            const size_t out_mat_elems = siglasso::multiply(m_alive, M_t4);
            size_t est_bytes = siglasso::multiply(out_mat_elems, (1 + (do_proj ? 2 : 0) + (do_he ? 1 : 0)) * sizeof(float))
                + siglasso::multiply(static_cast<size_t>(m_alive) * n_a_blocks, sizeof(ContractTile));
            if (need_compact)
                est_bytes += siglasso::multiply(m_alive, (1 + (do_he ? 1 : 0) + (do_proj ? kLeafPlanes : 0)) * n_pad_ * sizeof(float));

            if (!options.memory_limit || est_bytes <= budget->available() / 2) {
                used_gemm_t4 = true;
                DevBuf<float> d_norm_c, d_he_c, d_proj_c;
                const float *norm_ptr = d_norm_b_f, *he_ptr = d_h_err_f, *proj_ptr = d_proj_b_f;
                const uint32_t* slot_to_orig = compacted ? d_alive_orig_idx : nullptr;
                if (need_compact) {
                    d_norm_c = alloc_dev<float>(siglasso::multiply(m_alive, n_pad_));
                    if (do_he) d_he_c = alloc_dev<float>(siglasso::multiply(m_alive, n_pad_));
                    if (do_proj) d_proj_c = alloc_dev<float>(siglasso::multiply(m_alive * kLeafPlanes, n_pad_));
                    compact_mb_rows_kernel<<<dim3(ceil_div_u32(n_pad_ >> 2, kBlockSize), static_cast<unsigned int>(m_alive)), kBlockSize, 0, stream_>>>(
                        d_alive_mb.get(), d_norm_b_f, d_h_err_f, d_proj_b_f,
                        d_norm_c.get(), d_he_c.get(), d_proj_c.get(), m_alive, n_pad_);
                    check_cuda_kernel_launch();
                    norm_ptr = d_norm_c.get(); he_ptr = d_he_c.get(); proj_ptr = d_proj_c.get();
                    slot_to_orig = d_alive_mb.get();
                }
                auto run_t4_gemm = [&](const float* A, const float* B, float* Out, uint64_t K, uint64_t ldA, uint64_t ldB) {
                    dispatch_gemm_tile(M_t4, m_alive, 1, [&](auto bm, auto bn, dim3 g) {
                        gemm_tn_t4_f_kernel<decltype(bm)::value, decltype(bn)::value, 16><<<g, 128, 0, stream_>>>(
                            A, B, Out, M_t4, m_alive, K, ldA, ldB);
                    });
                };

                auto d_Bdot = alloc_dev<float>(out_mat_elems);
                run_t4_gemm(qctx.w_norm_f.get(), norm_ptr, d_Bdot.get(), n_pad_, n_pad_, n_pad_);
                DevBuf<float> d_Bcs, d_Bws, d_Bhs;
                if (do_proj) {
                    d_Bcs = alloc_dev<float>(out_mat_elems); d_Bws = alloc_dev<float>(out_mat_elems);
                    run_t4_gemm(qctx.w_bm_f.get(), proj_ptr, d_Bcs.get(), 4 * n_pad_, 4 * n_pad_, kLeafPlanes * n_pad_);
                    run_t4_gemm(qctx.w_rem_f.get(), proj_ptr + 4 * n_pad_, d_Bws.get(), n_pad_, n_pad_, kLeafPlanes * n_pad_);
                }
                if (do_he) {
                    d_Bhs = alloc_dev<float>(out_mat_elems);
                    run_t4_gemm(qctx.w_he_f.get(), he_ptr, d_Bhs.get(), n_pad_, n_pad_, n_pad_);
                }

                const uint64_t total_tiles = static_cast<uint64_t>(m_alive) * n_a_blocks;
                d_tiles = alloc_dev<ContractTile>(total_tiles);
                CUDA_CHECK(cudaMemsetAsync(qctx.counters_d.get(), 0, 2 * sizeof(uint32_t), stream_));
                const double flt_eps = static_cast<double>(std::numeric_limits<float>::epsilon());
                const double dbl_eps = std::numeric_limits<double>::epsilon(), n_d = static_cast<double>(n);
                const double g_n = (n_d + 16.0) * 0.5 * flt_eps;
                const double nn_pad_t4 = (g_n < 0.25) ? (1.0 / (1.0 - g_n) * (1.0 + 4.0 * dbl_eps)) : 1e30;
                const double nn_tiny_t4 = 64.0 * (n_d + 1.0) * static_cast<double>(std::numeric_limits<float>::min());
                const double g_4n = (4.0 * n_d + static_cast<double>(l) + 64.0) * flt_eps;
                const double flt_pad_gemm_t4 = (g_4n < 0.25) ? (g_4n / (1.0 - g_4n) + 64.0 * (n_d + 1.0) * dbl_eps) : 1e30;
                const double c_tiny = 64.0 * (n_d + 1.0) * static_cast<double>(l + 1) * qctx.r_scale * static_cast<double>(std::numeric_limits<float>::min());

                emit_gemm_t4_tiles_kernel<<<ceil_div_u32(total_tiles, kBlockSize), kBlockSize, 0, stream_>>>(
                    slot_to_orig, d_Bdot.get(), d_Bcs.get(), d_Bws.get(), d_Bhs.get(), qctx.target_cut_d.get(),
                    m_alive, nn_pad_t4, nn_tiny_t4, flt_pad_gemm_t4, c_tiny, qp, d_tiles.get(), qctx.counters_d.get(), qctx.omitted_d.get());
                check_cuda_kernel_launch();
            }
        }

        const auto before_letters = level ? level->singletons : 0;
        if (!used_gemm_t4) {
            const unsigned int t4_blk = t4_block_size(n);
            DevBuf<PairU32> d_surv_grp;
            uint64_t total_t4_tasks = 0;
            if (use_groups_) {
                const uint64_t n_grp_tasks = static_cast<uint64_t>(m_alive) * n_groups_;
                d_surv_grp = alloc_dev<PairU32>(n_grp_tasks);
                CUDA_CHECK(cudaMemsetAsync(qctx.counters_d.get(), 0, 2 * sizeof(uint32_t), stream_));
                dispatch_single_target(single_t, [&](auto st) {
                    screen_norm_rows_kernel<decltype(st)::value><<<static_cast<unsigned int>(n_grp_tasks), t4_blk, 0, stream_>>>(
                        compacted ? nullptr : d_alive_mb.get(), m_alive, n_groups_, d_norm_b_f, d_group_norms_.get(),
                        qctx.batch_abs_f.get(), qctx.target_cut_d.get(), qp, nullptr, d_surv_grp.get(), qctx.counters_d.get(), qctx.omitted_d.get());
                });
                check_cuda_kernel_launch();
                const uint32_t n_surv_grp = read_groups(qctx.counters_d.get(), n_grp_tasks, level);
                if (!n_surv_grp) return;
                total_t4_tasks = static_cast<uint64_t>(n_surv_grp) * 2;
            } else {
                total_t4_tasks = static_cast<uint64_t>(m_alive) * n_a_blocks;
            }
            d_tiles = alloc_dev<ContractTile>(total_t4_tasks);
            CUDA_CHECK(cudaMemsetAsync(qctx.counters_d.get(), 0, 2 * sizeof(uint32_t), stream_));
            dispatch_single_target(single_t, [&](auto st) {
                screen_first_letters_block_kernel<decltype(st)::value><<<static_cast<unsigned int>(total_t4_tasks), t4_blk, 0, stream_>>>(
                    (!use_groups_ && !compacted) ? d_alive_mb.get() : nullptr, compacted ? d_alive_orig_idx : nullptr,
                    use_groups_ ? d_surv_grp.get() : nullptr, total_t4_tasks, m_alive, d_norm_b_f, d_h_err_f, d_proj_b_f,
                    d_term_norms_.get(), d_leaf_boxes_.get(), qctx.batch_abs_f.get(), qctx.res_signed_f.get(), qctx.res_abs_f.get(),
                    qctx.target_cut_d.get(), qp, d_tiles.get(), qctx.counters_d.get(), qctx.omitted_d.get());
            });
            check_cuda_kernel_launch();
        }

        uint32_t t4_cnts[2]{0, 0};
        read_u32x2(qctx.counters_d.get(), t4_cnts);
        const uint32_t n_tiles = t4_cnts[0], n_pairs = t4_cnts[1];
        if (level) {
            if (used_gemm_t4 || !use_groups_) level->singletons += uint64_t(m_alive) * d;
            level->pruned += level->singletons - before_letters - n_pairs;
        }
        if (!n_tiles) return;

        stats.terminal_correlations += n_pairs;
        stats.evaluated += n_pairs;
        auto d_hits = alloc_dev<HitTriple>(n_pairs);
        CUDA_CHECK(cudaMemsetAsync(qctx.counters_d.get(), 0, sizeof(uint32_t), stream_));

        // T5: Fused stacked-target custom GEMM contraction (ZERO H_slab DRAM) vs sparse fallback
        bool ran_gemm = false;
        const uint64_t n_tile = std::clamp<uint64_t>(((2048ull / std::max<uint64_t>(l, 1ull)) / 32ull) * 32ull, 32ull, 256ull);
        const uint64_t K_tile = l * n_tile;
        const double k_term_g = static_cast<double>(K_tile + 16) * static_cast<double>(std::numeric_limits<float>::epsilon());
        if ((!IsQ2 || static_cast<bool>(d_tail_inc_f_)) && n_tiles >= 16 && qctx.r_scale > 0.0 && qctx.res_signed_f && d >= 4 && k_term_g < 0.01) {
            auto d_mb_seen = alloc_dev<uint32_t>(m_orig_cap), d_a_seen = alloc_dev<uint32_t>(d);
            auto d_mb_to_dense = alloc_dev<uint32_t>(m_orig_cap), d_a_to_dense = alloc_dev<uint32_t>(d);
            auto d_dense_mb = alloc_dev<uint32_t>(m_orig_cap), d_dense_a = alloc_dev<uint32_t>(d);
            CUDA_CHECK(cudaMemsetAsync(d_mb_seen.get(), 0, m_orig_cap * sizeof(uint32_t), stream_));
            CUDA_CHECK(cudaMemsetAsync(d_a_seen.get(), 0, d * sizeof(uint32_t), stream_));
            CUDA_CHECK(cudaMemsetAsync(qctx.counters_d.get(), 0, 2 * sizeof(uint32_t), stream_));
            compact_contract_tiles_kernel<<<ceil_div_u32(n_tiles, kBlockSize), kBlockSize, 0, stream_>>>(
                d_tiles.get(), n_tiles, d_mb_seen.get(), d_a_seen.get(),
                d_mb_to_dense.get(), d_a_to_dense.get(), d_dense_mb.get(), d_dense_a.get(), qctx.counters_d.get());
            check_cuda_kernel_launch();
            uint32_t gcnts[2]{0, 0};
            read_u32x2(qctx.counters_d.get(), gcnts);
            const uint32_t m_contract = gcnts[0], d_act = gcnts[1];
            d_mb_seen = {}; d_a_seen = {};

            if (m_contract >= 4 && d_act >= 4 &&
                (n_pairs >= static_cast<uint64_t>(m_contract) * 4 || (n >= 4000 && n_pairs >= static_cast<uint64_t>(m_contract) * 2))) {
                const uint64_t n_batches_total = (n + n_tile - 1) / n_tile;
                const uint64_t M_tot = static_cast<uint64_t>(qctx.n_targets) * d_act;
                size_t max_gemm_bytes = 48ull << 20;
                if (options.memory_limit) max_gemm_bytes = std::min(max_gemm_bytes, budget->available() / 3);
                const size_t c_per_batch = static_cast<size_t>(M_tot) * K_tile * sizeof(float);
                const size_t acc_per_row = static_cast<size_t>(M_tot) * sizeof(double);
                const uint64_t m_slab = acc_per_row ? std::min<uint64_t>(m_contract, std::max<uint64_t>(1, (max_gemm_bytes / 2) / acc_per_row)) : m_contract;
                const size_t acc_bytes = static_cast<size_t>(m_slab) * acc_per_row;
                const uint64_t B_slab = (acc_bytes < max_gemm_bytes && c_per_batch)
                    ? std::min<uint64_t>(n_batches_total, (max_gemm_bytes - acc_bytes) / c_per_batch) : 0;

                if (B_slab >= 1 && m_slab >= 1) {
                    ran_gemm = true;
                    const double pad_gemm = k_term_g / (1.0 - k_term_g) + 64.0 * static_cast<double>(n + 1) * std::numeric_limits<double>::epsilon();
                    auto d_C_slab = alloc_dev<float>(siglasso::multiply(siglasso::multiply(B_slab, M_tot), K_tile));
                    auto d_acc_d = alloc_dev<double>(siglasso::multiply(m_slab, M_tot));
                    CUDA_CHECK(cudaMemsetAsync(qctx.counters_d.get(), 0, sizeof(uint32_t), stream_));

                    const uint64_t t4 = n_tile >> 2;
                    const bool cache_C = (B_slab == n_batches_total);
                    auto build_C = [&](uint64_t b0, uint64_t B_cnt) {
                        build_C_slab_kernel<<<ceil_div_u32(B_cnt * M_tot * t4, 128), 128, 0, stream_>>>(
                            d_inc_f_.get(), qctx.res_signed_f.get(), d_dense_a.get(), d_C_slab.get(),
                            d_act, static_cast<uint32_t>(qctx.n_targets), b0, B_cnt, n_tile, n, n_pad_, l);
                        check_cuda_kernel_launch();
                    };
                    if (cache_C) build_C(0, B_slab);

                    for (uint64_t m_start = 0; m_start < m_contract; m_start += m_slab) {
                        const uint64_t cur_m = std::min<uint64_t>(m_slab, m_contract - m_start);
                        CUDA_CHECK(cudaMemsetAsync(d_acc_d.get(), 0, cur_m * M_tot * sizeof(double), stream_));
                        for (uint64_t b_start = 0; b_start < n_batches_total; b_start += B_slab) {
                            const uint64_t cur_B = std::min<uint64_t>(B_slab, n_batches_total - b_start);
                            if (!cache_C) build_C(b_start, cur_B);
                            dispatch_gemm_tile(M_tot, cur_m, cur_B, [&](auto bm, auto bn, dim3 g) {
                                gemm_tn_t5_fused_kernel<decltype(bm)::value, decltype(bn)::value, 16, IsQ2><<<g, 128, 0, stream_>>>(
                                    d_C_slab.get(), d_inc_f_.get(), d_tail_inc_f_.get(), d_I_f, d_J_f, d_surv_mb_chunk,
                                    d_dense_mb.get() + m_start, d_acc_d.get(), M_tot, cur_m, d_act, b_start, n_tile, n_pad_, l);
                            });
                        }
                        check_contract_dots_kernel<IsQ2><<<ceil_div_u32(n_tiles, kBlockSize), kBlockSize, 0, stream_>>>(
                            d_tiles.get(), n_tiles, d_surv_mb_chunk, d_mb_to_dense.get(), d_a_to_dense.get(),
                            d_acc_d.get(), qctx.target_raw_cut_d.get(), m_start, cur_m, d_act, pad_gemm, qp,
                            d_hits.get(), qctx.counters_d.get(), qctx.omitted_d.get());
                        check_cuda_kernel_launch();
                    }
                }
            }
        }

        if (!ran_gemm) {
            CUDA_CHECK(cudaMemsetAsync(qctx.counters_d.get(), 0, sizeof(uint32_t), stream_));
            uint32_t splits_y = (n > 1024 && n_tiles < 96)
                ? std::min(ceil_div_u32(n, kBlockSize), std::max<uint32_t>(1u, 192u / n_tiles)) : 1u;
            auto d_tile_dots = alloc_dev<double>(siglasso::multiply(static_cast<size_t>(n_tiles) * 4, qctx.n_targets));
            if (splits_y > 1) CUDA_CHECK(cudaMemsetAsync(d_tile_dots.get(), 0, d_tile_dots.count * sizeof(double), stream_));
            contract_tiles_onthefly_kernel<IsQ2><<<dim3(n_tiles, splits_y), kBlockSize, 0, stream_>>>(
                d_tiles.get(), n_tiles, d_surv_mb_chunk, d_I_f, d_J_f, d_inc_f_.get(), qctx.res_d.get(), qp, d_tile_dots.get());
            check_cuda_kernel_launch();
            check_contract_dots_kernel<IsQ2><<<ceil_div_u32(n_tiles, kBlockSize), kBlockSize, 0, stream_>>>(
                d_tiles.get(), n_tiles, d_surv_mb_chunk, nullptr, nullptr, d_tile_dots.get(), qctx.target_raw_cut_d.get(),
                0, 0, 0, qp.pad_f, qp, d_hits.get(), qctx.counters_d.get(), qctx.omitted_d.get());
            check_cuda_kernel_launch();
        }

        const uint32_t n_hits = read_u32(qctx.counters_d.get());
        if (!n_hits) return;
        std::vector<HitTriple> h_hits(n_hits);
        CUDA_CHECK(cudaMemcpyAsync(h_hits.data(), d_hits.get(), n_hits * sizeof(HitTriple), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        std::vector<siglasso::Word> hit_words;
        hit_words.reserve(n_hits);
        for (const auto& ht : h_hits) hit_words.push_back(build_word(ht));
        verify_and_admit_hits(qctx, hit_words);
    }

    // ---- Run Terminal-2-Level Pipeline for a batch of prefixes at depth k_term ----
    void run_terminal_2level_batch(
        QueryContext& qctx, size_t k_term, const InternalLevel* parent_level,
        const DevBuf<double>* bI_d, const DevBuf<double>* bJ_d,
        const std::vector<PairU32>& batch_prefs, const std::vector<siglasso::Word>& pref_words
    ) {
        const size_t n = options.samples, l = options.length - 1, d = options.dimension;
        const size_t b_p = (k_term == 0) ? 1 : batch_prefs.size();
        if (!b_p) return;

        stats.terminal_queries += b_p;
        stats.block_queries += b_p;
        const auto corr_before = stats.terminal_correlations;
        const bool single_t = (qctx.n_targets == 1);
        const bool need_deg1 = !highest_degree_only || (k_term + 1 == options.degree);
        const double rounding = siglasso::terminal_roundoff(options.degree, n, l);
        const double tiny = 32.0 * static_cast<double>(n + 1) * static_cast<double>(l + 1) * std::numeric_limits<double>::min();
        const double flt_eps = static_cast<double>(std::numeric_limits<float>::epsilon());
        const double flt_term = static_cast<double>(l + 8) * flt_eps;
        const float kappa_l_f = (flt_term < 0.25) ? static_cast<float>(flt_term / (1.0 - flt_term) * (1.0 + 4.0 * flt_eps)) : 1e30f;
        const float tiny_f_sc = static_cast<float>(64.0 * static_cast<double>(l + 4) * static_cast<double>(std::numeric_limits<float>::min()));
        const float perp_pad_f = static_cast<float>(std::max(rounding, static_cast<double>(l + 8) * flt_eps) * (1.0 + 4.0 * flt_eps));

        DevBuf<PairU32> d_prefs;
        DevBuf<double> d_val_d;
        DevBuf<float> d_I_f, d_J_f, d_norms_f, d_ops_f, d_maxI_f, d_maxJ_f, d_proj_I_f;

        if (k_term >= 1) {
            d_prefs = alloc_dev<PairU32>(b_p);
            CUDA_CHECK(cudaMemcpyAsync(d_prefs.get(), batch_prefs.data(), b_p * sizeof(PairU32), cudaMemcpyHostToDevice, stream_));
            if (!highest_degree_only) d_val_d = alloc_dev<double>(siglasso::multiply(b_p, n_pad_));
            d_I_f = alloc_dev<float>(siglasso::multiply(siglasso::multiply(b_p, l), n_pad_));
            d_J_f = alloc_dev<float>(siglasso::multiply(siglasso::multiply(b_p, l), n_pad_));
            d_norms_f = alloc_dev<float>(siglasso::multiply(b_p, n_pad_));
            d_ops_f = alloc_dev<float>(siglasso::multiply(b_p, n_pad_));
            d_maxI_f = alloc_dev<float>(siglasso::multiply(b_p, n_pad_));
            d_maxJ_f = alloc_dev<float>(siglasso::multiply(b_p, n_pad_));
            if (need_deg1 && d_leaf_boxes_ && l >= 6) d_proj_I_f = alloc_dev<float>(siglasso::multiply(b_p * kLeafPlanes, n_pad_));

            expand_terminal_prefixes_kernel<<<dim3(ceil_div_u32(n_pad_, kBlockSize), static_cast<unsigned int>(b_p)), kBlockSize, 0, stream_>>>(
                d_inc_d_.get(), (k_term >= 2 && parent_level) ? parent_level->integrals_d.get() : nullptr,
                (k_term >= 2 && bI_d) ? bI_d->get() : nullptr, (k_term >= 2 && bJ_d) ? bJ_d->get() : nullptr,
                d_prefs.get(), d_val_d.get(), d_I_f.get(), d_J_f.get(), d_norms_f.get(), d_ops_f.get(),
                d_maxI_f.get(), d_maxJ_f.get(), d_proj_I_f.get(), b_p, k_term, n, n_pad_, l, perp_pad_f, tiny_f_sc);
            check_cuda_kernel_launch();
            stats.constructed += b_p; stats.evaluated += b_p;
            if (!highest_degree_only)
                score_and_admit_cols(qctx, d_val_d.get(), b_p, k_term, [&](uint32_t idx) { return pref_words[idx]; });
            d_val_d = {};
        }

        if (need_deg1) {
            if (k_term == 0) {
                stats.terminal_correlations += d; stats.evaluated += d;
                score_and_admit_cols(qctx, d_endpoints_d_.get(), d, 1, [](uint32_t a) { return siglasso::Word{a}; });
            } else {
                run_first_letter_stage<false>(
                    qctx, nullptr, d_I_f.get(), nullptr, d_norms_f.get(), nullptr, d_proj_I_f.get(),
                    b_p, b_p, false, nullptr, k_term + 1, [&](const HitTriple& ht) {
                        siglasso::Word w = pref_words[ht.first]; w.push_back(ht.second); return w;
                    });
                d_proj_I_f = {};
            }
        }
        d_norms_f = {};

        // T2a + T2b via unified screen_second_letters_kernel
        GpuQueryParams qp2 = make_qp(qctx, k_term + 2);
        const float root_op = static_cast<float>(std::sqrt(0.25 * static_cast<double>(l) + 0.5 * static_cast<double>(l) * static_cast<double>(l - 1) + tiny));
        auto launch_t2 = [&](uint64_t n_tasks, uint64_t n_blks, const float* bn, const float* bt,
                             const uint32_t* prefs_in, const PairU32* grp_in, uint32_t* prefs_out, PairU32* mb_out, size_t zero_cnts) {
            CUDA_CHECK(cudaMemsetAsync(qctx.counters_d.get(), 0, zero_cnts * sizeof(uint32_t), stream_));
            dispatch_single_target(single_t, [&](auto st) {
                screen_second_letters_kernel<decltype(st)::value><<<static_cast<unsigned int>(n_tasks), kBlockSize, 0, stream_>>>(
                    d_ops_f.get(), d_maxI_f.get(), d_maxJ_f.get(), d_root_norm_.get(), bn, bt,
                    qctx.batch_abs_f.get(), qctx.target_cut_d.get(), prefs_in, grp_in, n_tasks, n_blks,
                    root_op, qp2, prefs_out, mb_out, qctx.counters_d.get(), qctx.omitted_d.get());
            });
            check_cuda_kernel_launch();
        };

        auto d_alive_prefs = alloc_dev<uint32_t>(b_p);
        launch_t2(b_p, 1, d_root_norm_.get(), d_root_tail_.get(), nullptr, nullptr, d_alive_prefs.get(), nullptr, 1);
        const uint32_t n_alive_prefs = read_u32(qctx.counters_d.get());
        auto* level = options.count_bounds ? &bounds[k_term + 1] : nullptr;
        if (level) { level->whole += b_p; level->pruned += b_p - n_alive_prefs; }
        if (!n_alive_prefs) {
            if (corr_before == stats.terminal_correlations) stats.terminal_pruned += b_p;
            return;
        }

        DevBuf<PairU32> d_surv_mb;
        uint32_t n_surv_mb = 0;
        const auto before_letters = level ? level->singletons : 0;
        if (use_groups_) {
            const uint64_t n_grp_tasks = static_cast<uint64_t>(n_alive_prefs) * n_groups_;
            auto d_surv_grp = alloc_dev<PairU32>(n_grp_tasks);
            launch_t2(n_grp_tasks, n_groups_, d_group_norms_.get(), d_group_tail_.get(), d_alive_prefs.get(), nullptr, nullptr, d_surv_grp.get(), 2);
            const uint32_t n_surv_grp = read_groups(qctx.counters_d.get(), n_grp_tasks, level);
            if (n_surv_grp > 0) {
                const uint64_t n_leaf_tasks = static_cast<uint64_t>(n_surv_grp) * kGroupWidth;
                d_surv_mb = alloc_dev<PairU32>(n_leaf_tasks);
                launch_t2(n_leaf_tasks, d, d_term_norms_.get(), d_tail_l2_.get(), nullptr, d_surv_grp.get(), nullptr, d_surv_mb.get(), 1);
                n_surv_mb = read_u32(qctx.counters_d.get());
            }
        } else {
            const uint64_t n_mb_tasks = static_cast<uint64_t>(n_alive_prefs) * d;
            if (level) level->singletons += n_mb_tasks;
            d_surv_mb = alloc_dev<PairU32>(n_mb_tasks);
            launch_t2(n_mb_tasks, d, d_term_norms_.get(), d_tail_l2_.get(), d_alive_prefs.get(), nullptr, nullptr, d_surv_mb.get(), 1);
            n_surv_mb = read_u32(qctx.counters_d.get());
        }

        if (level) level->pruned += level->singletons - before_letters - n_surv_mb;
        d_ops_f = {}; d_maxI_f = {}; d_maxJ_f = {}; d_alive_prefs = {};
        if (!n_surv_mb) {
            if (corr_before == stats.terminal_correlations) stats.terminal_pruned += b_p;
            return;
        }

        const bool need_proj = (d_leaf_boxes_ && l >= 6);
        const size_t row_bytes = (2 + (need_proj ? kLeafPlanes : 0)) * n_pad_ * sizeof(float)
            + std::max<size_t>(use_groups_ ? n_groups_ : 0, (d + 3) >> 2) * sizeof(ContractTile);
        size_t max_bytes = 128ull << 20;
        if (options.memory_limit) max_bytes = std::min(max_bytes, budget->available() / 3);
        const size_t m_chunk_cap = std::clamp<size_t>(row_bytes ? (max_bytes / row_bytes) : 8192, 1, 8192);
        const bool use_fused = (n <= 1024);

        auto build_w2 = [&](const HitTriple& ht) {
            siglasso::Word w = (k_term == 0) ? siglasso::Word{} : pref_words[ht.first];
            w.push_back(ht.third); w.push_back(ht.second);
            return w;
        };

        for (size_t off = 0; off < n_surv_mb; off += m_chunk_cap) {
            const size_t chunk = std::min<size_t>(m_chunk_cap, n_surv_mb - off);
            const PairU32* surv_chunk = d_surv_mb.get() + off;
            auto d_norm_b_f = alloc_dev<float>(siglasso::multiply(chunk, n_pad_));
            auto d_h_err_f = alloc_dev<float>(siglasso::multiply(chunk, n_pad_));
            DevBuf<float> d_proj_b_f;
            if (need_proj) d_proj_b_f = alloc_dev<float>(siglasso::multiply(chunk * kLeafPlanes, n_pad_));

            if (use_fused) {
                auto d_alive_orig = alloc_dev<uint32_t>(chunk);
                CUDA_CHECK(cudaMemsetAsync(qctx.counters_d.get(), 0, sizeof(uint32_t), stream_));
                dispatch_single_target(single_t, [&](auto st) {
                    build_and_screen_mb_fused_kernel<decltype(st)::value><<<static_cast<unsigned int>(chunk), kBlockSize, 0, stream_>>>(
                        d_inc_f_.get(), d_I_f.get(), d_J_f.get(), surv_chunk, chunk, d_root_norm_.get(),
                        qctx.batch_abs_f.get(), qctx.target_cut_d.get(), qp2, kappa_l_f, tiny_f_sc, perp_pad_f, need_proj,
                        d_alive_orig.get(), d_norm_b_f.get(), d_h_err_f.get(), d_proj_b_f.get(), qctx.counters_d.get(), qctx.omitted_d.get());
                });
                check_cuda_kernel_launch();
                const uint32_t m_alive = read_u32(qctx.counters_d.get());
                if (level) { level->whole += chunk; level->pruned += chunk - m_alive; }
                if (!m_alive) continue;
                run_first_letter_stage<true>(qctx, surv_chunk, d_I_f.get(), d_J_f.get(),
                    d_norm_b_f.get(), d_h_err_f.get(), d_proj_b_f.get(), m_alive, chunk, true, d_alive_orig.get(), k_term + 2, build_w2);
            } else {
                compute_norm_proj_f_kernel<<<dim3(ceil_div_u32(n_pad_ >> 2, kBlockSize), static_cast<unsigned int>(chunk)), kBlockSize, 0, stream_>>>(
                    d_inc_f_.get(), d_I_f.get(), d_J_f.get(), surv_chunk,
                    d_norm_b_f.get(), d_h_err_f.get(), d_proj_b_f.get(), chunk, n, n_pad_, l, kappa_l_f, tiny_f_sc, perp_pad_f);
                check_cuda_kernel_launch();
                run_first_letter_stage<true>(qctx, surv_chunk, d_I_f.get(), d_J_f.get(),
                    d_norm_b_f.get(), d_h_err_f.get(), d_proj_b_f.get(), chunk, chunk, false, nullptr, k_term + 2, build_w2);
            }
        }
        if (corr_before == stats.terminal_correlations) stats.terminal_pruned += b_p;
    }

    // ---- Screen children of an internal level (or root) using compact_bound ----
    std::vector<PairU32> screen_internal_level(
        QueryContext& qctx, size_t depth, const float* moments_f, const float* moment_l2_f,
        size_t p_count, size_t n_planes, size_t first_plane, size_t stop_plane
    ) {
        if (!p_count || first_plane >= stop_plane) return {};
        const size_t n = options.samples, d = options.dimension, n_panels = panels();
        const bool single_t = (qctx.n_targets == 1);
        GpuQueryParams qp = make_qp(qctx, options.degree);
        qp.slack = siglasso::terminal_roundoff(options.degree, n, options.length - 1) * qctx.residual_mass / static_cast<double>(n);

        DevBuf<PairU32> d_surv;
        uint32_t n_surv = 0, pruned_cnt = 0;
        auto launch_screen = [&](uint64_t n_tasks, const uint16_t* panels_ptr, const float* norms_ptr,
                                 const PairU32* grp_tasks_ptr, uint64_t n_blks, PairU32* surv_ptr) {
            CUDA_CHECK(cudaMemsetAsync(qctx.counters_d.get(), 0, 2 * sizeof(uint32_t), stream_));
            dispatch_single_target(single_t, [&](auto st) {
                screen_internal_kernel<decltype(st)::value><<<static_cast<unsigned int>(n_tasks), kBlockSize, 0, stream_>>>(
                    moments_f, moment_l2_f, panels_ptr, norms_ptr, qctx.batch_abs_f.get(), qctx.target_cut_d.get(),
                    grp_tasks_ptr, n_tasks, n_blks, n_planes, first_plane, stop_plane, n_panels,
                    qp, surv_ptr, qctx.counters_d.get(), qctx.omitted_d.get(), qctx.counters_d.get() + 1);
            });
            check_cuda_kernel_launch();
            stats.block_queries += n_tasks;
        };

        if (use_groups_) {
            const uint64_t n_grp_tasks = static_cast<uint64_t>(p_count) * n_groups_;
            auto d_surv_grp = alloc_dev<PairU32>(n_grp_tasks);
            launch_screen(n_grp_tasks, d_group_panels_.get(), d_group_norms_.get(), nullptr, n_groups_, d_surv_grp.get());
            uint32_t cnts[2]{0, 0};
            read_u32x2(qctx.counters_d.get(), cnts);
            stats.pruned += cnts[1];
            if (options.count_bounds) { bounds[depth].groups += n_grp_tasks; bounds[depth].pruned += cnts[1]; }
            if (cnts[0] > 0) {
                const uint64_t n_leaf = static_cast<uint64_t>(cnts[0]) * kGroupWidth;
                d_surv = alloc_dev<PairU32>(n_leaf);
                launch_screen(n_leaf, d_leaf_panels_.get(), d_term_norms_.get(), d_surv_grp.get(), d, d_surv.get());
                read_u32x2(qctx.counters_d.get(), cnts);
                n_surv = cnts[0]; pruned_cnt = cnts[1];
            }
        } else {
            const uint64_t n_tasks = static_cast<uint64_t>(p_count) * d;
            d_surv = alloc_dev<PairU32>(n_tasks);
            launch_screen(n_tasks, d_leaf_panels_.get(), d_term_norms_.get(), nullptr, d, d_surv.get());
            uint32_t cnts[2]{0, 0};
            read_u32x2(qctx.counters_d.get(), cnts);
            n_surv = cnts[0]; pruned_cnt = cnts[1];
        }
        stats.pruned += pruned_cnt;
        if (options.count_bounds) { bounds[depth].singletons += uint64_t(n_surv) + pruned_cnt; bounds[depth].pruned += pruned_cnt; }

        std::vector<PairU32> out(n_surv);
        if (n_surv > 0) {
            CUDA_CHECK(cudaMemcpyAsync(out.data(), d_surv.get(), n_surv * sizeof(PairU32), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            std::sort(out.begin(), out.end(), [](const PairU32& a, const PairU32& b) {
                return a.first != b.first ? a.first < b.first : a.second < b.second;
            });
        }
        return out;
    }

    // ---- Recursive Bounded-Wavefront DFS for internal depth k (0 <= k <= term_depth - 2) ----
    void dfs_internal_wavefront(
        QueryContext& qctx, size_t parent_depth, size_t term_depth,
        const InternalLevel* parent_level, const std::vector<PairU32>& pending_children
    ) {
        if (pending_children.empty()) return;
        const size_t n = options.samples, l = options.length - 1, m = options.degree, sdeg = search_degree();
        const size_t ck = parent_depth + 1, n_panels = panels(), pw = panel_width();
        const size_t q_begin = highest_degree_only ? (m - ck) : 1, n_planes = highest_degree_only ? 1 : (sdeg - ck);
        const bool need_q1 = !highest_degree_only && (q_begin == 1), terminal_parent = (ck + 1 == term_depth);

        const size_t child_bytes = ((terminal_parent ? 3 : 2 + ck) * l + 1) * n_pad_ * sizeof(double)
            + n_planes * (n_panels + 1) * n_pad_ * sizeof(float);
        size_t max_bytes = 64ull << 20;
        if (options.memory_limit) {
            const size_t available = budget->available();
            if (sdeg >= 5 && ck + 2 >= term_depth)
                max_bytes = std::clamp<size_t>(available / 12, max_bytes, 256ull << 20);
            max_bytes = std::min(max_bytes, available / 4);
        }
        const size_t c_cap = std::clamp<size_t>(child_bytes ? (max_bytes / child_bytes) : 128, 1, 128);
        const double q1_scale = weights[ck + 1] / static_cast<double>(n);
        const double eps_k1 = 16.0 * static_cast<double>(ck + 2) * std::numeric_limits<double>::epsilon();
        const double l2_pad = 1.0 + 16.0 * static_cast<double>(l + 1) * std::numeric_limits<double>::epsilon();
        const double tiny = 32.0 * static_cast<double>(n + 1) * static_cast<double>(l + 1) * std::numeric_limits<double>::min();

        for (size_t c0 = 0; c0 < pending_children.size(); c0 += c_cap) {
            const size_t cnt = std::min(c_cap, pending_children.size() - c0);
            InternalLevel child_lvl;
            child_lvl.depth = ck; child_lvl.n_planes = n_planes;
            child_lvl.words.reserve(cnt);
            for (size_t u = 0; u < cnt; ++u) {
                const auto& pr = pending_children[c0 + u];
                siglasso::Word w = (parent_depth == 0) ? siglasso::Word{} : parent_level->words[pr.first];
                w.push_back(pr.second);
                child_lvl.words.push_back(std::move(w));
            }
            auto d_ch = alloc_dev<PairU32>(cnt);
            CUDA_CHECK(cudaMemcpyAsync(d_ch.get(), pending_children.data() + c0, cnt * sizeof(PairU32), cudaMemcpyHostToDevice, stream_));

            const size_t segment_elems = siglasso::multiply(siglasso::multiply(cnt, l), n_pad_);
            child_lvl.val_d = alloc_dev<double>(siglasso::multiply(cnt, n_pad_));
            child_lvl.integrals_d = alloc_dev<double>(segment_elems);
            child_lvl.moments_f = alloc_dev<float>(siglasso::multiply(siglasso::multiply(cnt * n_planes, n_panels), n_pad_));
            child_lvl.moment_l2_f = alloc_dev<float>(siglasso::multiply(cnt * n_planes, n_pad_));

            DevBuf<double> d_bI, d_bJ;
            const dim3 grid_exp(ceil_div_u32(n_pad_, kBlockSize), static_cast<unsigned int>(cnt));
            if (terminal_parent) {
                d_bI = alloc_dev<double>(segment_elems); d_bJ = alloc_dev<double>(segment_elems);
                expand_terminal_parents_kernel<<<grid_exp, kBlockSize, 0, stream_>>>(
                    d_inc_d_.get(), parent_level ? parent_level->coeff_d.get() : nullptr,
                    parent_level ? parent_level->tt_d.get() : nullptr, parent_level ? parent_level->integrals_d.get() : nullptr,
                    d_ch.get(), d_inv_weights_.get(), d_tt_suffix_.get(),
                    child_lvl.val_d.get(), child_lvl.integrals_d.get(), d_bI.get(), d_bJ.get(),
                    child_lvl.moments_f.get(), child_lvl.moment_l2_f.get(),
                    parent_depth, n, n_pad_, l, m, n_planes, pw, n_panels,
                    q1_scale, weights[ck + 2] / static_cast<double>(n), weights[ck + 3] / static_cast<double>(n),
                    eps_k1, l2_pad, tiny);
            } else {
                child_lvl.coeff_d = alloc_dev<double>(segment_elems);
                child_lvl.tt_d = alloc_dev<double>(siglasso::multiply(ck, segment_elems));
                expand_internal_children_kernel<<<grid_exp, kBlockSize, 0, stream_>>>(
                    d_inc_d_.get(), parent_level ? parent_level->coeff_d.get() : nullptr,
                    parent_level ? parent_level->tt_d.get() : nullptr, parent_level ? parent_level->integrals_d.get() : nullptr,
                    d_ch.get(), d_inv_weights_.get(), child_lvl.val_d.get(), child_lvl.coeff_d.get(),
                    child_lvl.tt_d.get(), child_lvl.integrals_d.get(),
                    need_q1 ? child_lvl.moments_f.get() : nullptr, need_q1 ? child_lvl.moment_l2_f.get() : nullptr,
                    cnt, parent_depth, n, n_pad_, l, n_planes, pw, n_panels, q1_scale, eps_k1, l2_pad, tiny);
            }
            check_cuda_kernel_launch();
            stats.constructed += cnt; stats.evaluated += cnt;

            const size_t p_start = need_q1 ? 1 : 0;
            if (!terminal_parent && p_start < n_planes) {
                dim3 grid_mom(ceil_div_u32(n_pad_, kBlockSize), static_cast<unsigned int>(cnt * (n_planes - p_start)));
                compute_internal_tt_moments_kernel<<<grid_mom, kBlockSize, 0, stream_>>>(
                    child_lvl.coeff_d.get(), child_lvl.tt_d.get(), d_tt_suffix_.get(), d_weights_.get(),
                    child_lvl.moments_f.get(), child_lvl.moment_l2_f.get(),
                    cnt, ck, n, n_pad_, l, m, q_begin, p_start, n_planes, pw, n_panels, l2_pad, tiny);
                check_cuda_kernel_launch();
            }

            if (!highest_degree_only)
                score_and_admit_cols(qctx, child_lvl.val_d.get(), cnt, ck, [&](uint32_t idx) { return child_lvl.words[idx]; });
            child_lvl.val_d = {};

            auto surv_next = screen_internal_level(qctx, ck, child_lvl.moments_f.get(), child_lvl.moment_l2_f.get(), cnt, n_planes, 0, n_planes);
            child_lvl.moments_f = {}; child_lvl.moment_l2_f = {};
            if (surv_next.empty()) continue;

            if (terminal_parent) dispatch_terminal_batches(qctx, term_depth, &child_lvl, &d_bI, &d_bJ, surv_next);
            else dfs_internal_wavefront(qctx, ck, term_depth, &child_lvl, surv_next);
        }
    }

    void dispatch_terminal_batches(
        QueryContext& qctx, size_t k_term, const InternalLevel* parent_level,
        const DevBuf<double>* bI_d, const DevBuf<double>* bJ_d, const std::vector<PairU32>& surv_prefs
    ) {
        const size_t l = options.length - 1;
        const size_t pref_bytes = (highest_degree_only ? 0 : 1) * n_pad_ * sizeof(double) + (2 * l + 9) * n_pad_ * sizeof(float);
        size_t max_bytes = 256ull << 20;
        if (options.memory_limit) max_bytes = std::min(max_bytes, budget->available() / 4);
        const size_t bp_cap = std::clamp<size_t>(pref_bytes ? (max_bytes / pref_bytes) : 1024, 1, 1024);

        for (size_t off = 0; off < surv_prefs.size(); off += bp_cap) {
            const size_t cnt = std::min(bp_cap, surv_prefs.size() - off);
            std::vector<PairU32> sub(surv_prefs.begin() + off, surv_prefs.begin() + off + cnt);
            std::vector<siglasso::Word> words;
            words.reserve(cnt);
            for (const auto& pr : sub) {
                siglasso::Word w = (k_term == 1) ? siglasso::Word{} : parent_level->words[pr.first];
                w.push_back(pr.second);
                words.push_back(std::move(w));
            }
            run_terminal_2level_batch(qctx, k_term, parent_level, bI_d, bJ_d, sub, words);
        }
    }

    void run_gpu_search(QueryContext& qctx, const double* const* host_res_ptrs) {
        SearchPass pass(*this);
        const size_t n = options.samples, l = options.length - 1, d = options.dimension;
        if (l == 0) return;

        qctx.res_d = alloc_dev<double>(siglasso::multiply(qctx.n_targets, n_pad_));
        qctx.batch_abs_f = alloc_dev<float>(siglasso::multiply(qctx.n_targets, n_pad_));
        qctx.res_signed_f = alloc_dev<float>(siglasso::multiply(qctx.n_targets, n_pad_));
        qctx.res_abs_f = alloc_dev<float>(siglasso::multiply(qctx.n_targets, n_pad_));
        qctx.target_cut_d = alloc_dev<double>(qctx.n_targets);
        qctx.target_raw_cut_d = alloc_dev<double>(qctx.n_targets);
        qctx.omitted_d = alloc_dev<double>(1);
        qctx.counters_d = alloc_dev<uint32_t>(4);

        double rmax = 0.0;
        std::vector<double> padded_res(qctx.n_targets * n_pad_, 0.0);
        for (size_t t = 0; t < qctx.n_targets; ++t) {
            const double* src = host_res_ptrs[t];
            double* dst = padded_res.data() + t * n_pad_;
            for (size_t i = 0; i < n; ++i) { dst[i] = src[i]; rmax = std::max(rmax, std::abs(src[i] * qctx.muls[t])); }
        }
        qctx.r_scale = rmax;
        CUDA_CHECK(cudaMemcpyAsync(qctx.res_d.get(), padded_res.data(), padded_res.size() * sizeof(double), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemsetAsync(qctx.omitted_d.get(), 0, sizeof(double), stream_));
        sync_cutoffs_to_device(qctx);

        auto d_stats = alloc_dev<double>(3);
        CUDA_CHECK(cudaMemsetAsync(d_stats.get(), 0, 3 * sizeof(double), stream_));
        prepare_query_residuals_kernel<<<ceil_div_u32(n_pad_, kBlockSize), kBlockSize, 0, stream_>>>(
            qctx.res_d.get(), d_tv_d_.get(), qctx.batch_abs_f.get(),
            qctx.res_signed_f.get(), qctx.res_abs_f.get(), d_stats.get(), make_qp(qctx, options.degree), options.degree);
        check_cuda_kernel_launch();
        CUDA_CHECK(cudaMemcpyAsync(pinned_->stats, d_stats.get(), 3 * sizeof(double), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        qctx.residual_mass = pinned_->stats[0]; qctx.terminal_caps[0] = pinned_->stats[1]; qctx.terminal_caps[1] = pinned_->stats[2];

        if (n <= 4096 && d >= 8 && d_term_norms_ && options.degree >= 2) {
            const size_t td_n = siglasso::multiply(siglasso::multiply(qctx.n_targets, d), n_pad_);
            const bool has_boxes = (d_leaf_boxes_ && l >= 6);
            if (!options.memory_limit || siglasso::multiply(td_n, (2 + (has_boxes ? 5 : 0)) * sizeof(float)) <= budget->available() / 6) {
                qctx.w_norm_f = alloc_dev<float>(td_n); qctx.w_he_f = alloc_dev<float>(td_n);
                if (has_boxes) { qctx.w_bm_f = alloc_dev<float>(siglasso::multiply(td_n, 4)); qctx.w_rem_f = alloc_dev<float>(td_n); }
                prepare_t4_gemm_weights_kernel<<<dim3(ceil_div_u32(n_pad_ >> 2, kBlockSize), static_cast<unsigned int>(d)), kBlockSize, 0, stream_>>>(
                    d_term_norms_.get(), d_leaf_boxes_.get(), qctx.batch_abs_f.get(), qctx.res_signed_f.get(), qctx.res_abs_f.get(),
                    qctx.w_norm_f.get(), qctx.w_he_f.get(), qctx.w_bm_f.get(), qctx.w_rem_f.get(),
                    d, static_cast<uint32_t>(qctx.n_targets), n_pad_);
                check_cuda_kernel_launch();
            }
        }

        const size_t sdeg = search_degree();
        if (sdeg == 1) {
            stats.terminal_queries += 1; stats.terminal_correlations += d; stats.evaluated += d;
            score_and_admit_cols(qctx, d_endpoints_d_.get(), d, 1, [](uint32_t a) { return siglasso::Word{a}; });
        } else if (sdeg == 2) {
            run_terminal_2level_batch(qctx, 0, nullptr, nullptr, nullptr, {}, {});
        } else {
            const size_t first_pl = highest_degree_only ? (root_planes_ == 1 ? 0 : (options.degree - 1)) : 0;
            const size_t stop_pl = highest_degree_only ? (first_pl + 1) : sdeg;
            auto surv1 = screen_internal_level(qctx, 0, d_root_moments_.get(), d_root_l2_.get(), 1, root_planes_, first_pl, stop_pl);
            const size_t term_depth = sdeg - 2;
            if (term_depth == 1) dispatch_terminal_batches(qctx, 1, nullptr, nullptr, nullptr, surv1);
            else dfs_internal_wavefront(qctx, 0, term_depth, nullptr, surv1);
        }

        if (qctx.single_mode) {
            CUDA_CHECK(cudaMemcpyAsync(&pinned_->omitted, qctx.omitted_d.get(), sizeof(double), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            qctx.single_result->omitted = std::max(qctx.single_result->omitted, pinned_->omitted);
            std::sort(qctx.single_result->candidates.begin(), qctx.single_result->candidates.end(), siglasso::better);
        }
    }

    void probe_max_lower_bounds(const std::vector<siglasso::Array>& residuals, bool exact_deg,
                                std::vector<double>& lbs, std::vector<size_t>& best_degs) {
        if (options.length <= 1 || residuals.empty()) return;
        const size_t n = options.samples, d = options.dimension, m = options.degree, n_t = residuals.size();
        const size_t probe_d = std::min<size_t>(d, 64);
        std::vector<double> padded_res(n_t * n_pad_, 0.0);
        for (size_t t = 0; t < n_t; ++t) std::memcpy(padded_res.data() + t * n_pad_, residuals[t].data, n * sizeof(double));
        auto d_res = alloc_dev<double>(padded_res.size()), d_scores = alloc_dev<double>(siglasso::multiply(probe_d * 2, n_t));
        CUDA_CHECK(cudaMemcpyAsync(d_res.get(), padded_res.data(), padded_res.size() * sizeof(double), cudaMemcpyHostToDevice, stream_));
        probe_endpoint_powers_kernel<<<dim3(static_cast<unsigned int>(probe_d), static_cast<unsigned int>(n_t)), kBlockSize, 0, stream_>>>(
            d_endpoints_d_.get(), d_res.get(), d_scores.get(), probe_d, m, 1.0 / weights[m],
            weights[1] / static_cast<double>(n), weights[m] / static_cast<double>(n), n_t, n, n_pad_, exact_deg);
        check_cuda_kernel_launch();
        std::vector<double> h_scores(probe_d * 2 * n_t);
        CUDA_CHECK(cudaMemcpyAsync(h_scores.data(), d_scores.get(), h_scores.size() * sizeof(double), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        for (size_t a = 0; a < probe_d; ++a) {
            for (size_t t = 0; t < n_t; ++t) {
                const double s1 = h_scores[(a * 2 + 0) * n_t + t], sm = h_scores[(a * 2 + 1) * n_t + t];
                if (std::isfinite(s1) && s1 > lbs[t]) { lbs[t] = s1; best_degs[t] = 1; }
                if (std::isfinite(sm) && sm > lbs[t]) { lbs[t] = sm; best_degs[t] = m; }
            }
        }
    }

    class GpuSearch final : public siglasso::FeatureSearch {
        LassoCUDA& b_;
        bool lower_degree_;
        void complete_dictionary() { if (lower_degree_) { b_.proposal_degree_ = 0; lower_degree_ = false; } }
    public:
        GpuSearch(LassoCUDA& b, bool lower) : b_(b), lower_degree_(lower) {}
        size_t response_batch() const override { return b_.options.response_batch_size; }
        bool lower_degree_active() const override { return lower_degree_; }

        siglasso::NodePtr selected(const siglasso::Word& word, bool = true) override {
            if (lower_degree_ && word.size() >= b_.options.degree) complete_dictionary();
            return b_.eval_single_word_host(word);
        }

        siglasso::SearchResult query(const siglasso::Array& residual, double alpha,
                                     const siglasso::ActiveWords& active, size_t capacity) override {
            complete_dictionary();
            return run_single(residual, alpha, active, capacity);
        }

        siglasso::SearchResult run_single(const siglasso::Array& residual, double alpha,
                                          const siglasso::ActiveWords& active, size_t capacity) {
            siglasso::SearchResult result;
            QueryContext qctx;
            qctx.n_targets = 1; qctx.single_mode = true; qctx.capacity = capacity;
            qctx.single_active = &active; qctx.single_result = &result;
            qctx.alpha = qctx.threshold = qctx.host_target_cut[0] = qctx.host_raw_cut[0] = alpha;
            qctx.muls[0] = 1.0;
            const double* ptrs[1] = {residual.data};
            b_.run_gpu_search(qctx, ptrs);
            return result;
        }

        void separate(const std::vector<siglasso::Separation*>& queries) {
            const size_t n_q = queries.size();
            if (n_q == 1) { queries[0]->found = run_single(queries[0]->residual, queries[0]->threshold, queries[0]->active, queries[0]->capacity); return; }
            double threshold = queries.front()->penalty;
            for (const auto* q : queries) threshold = std::min(threshold, q->penalty);
            if (std::any_of(queries.begin(), queries.end(), [&](const auto* q) {
                return !std::isfinite(q->penalty) || threshold < 1e-12 * q->penalty || q->penalty < 1e-240;
            })) {
                for (auto* q : queries) q->found = run_single(q->residual, q->threshold, q->active, q->capacity);
                return;
            }
            QueryContext qctx;
            qctx.n_targets = n_q; qctx.single_mode = false; qctx.sep_queries = &queries; qctx.threshold = threshold;
            const double* ptrs[kMaxTargets]{};
            for (size_t t = 0; t < n_q; ++t) {
                ptrs[t] = queries[t]->residual.data;
                qctx.muls[t] = (threshold / queries[t]->penalty) * (1.0 + 1e-12);
                qctx.host_target_cut[t] = threshold;
                qctx.host_raw_cut[t] = queries[t]->penalty;
                queries[t]->found.omitted = queries[t]->penalty;
            }
            b_.run_gpu_search(qctx, ptrs);
            for (auto* q : queries) std::sort(q->found.candidates.begin(), q->found.candidates.end(), siglasso::better);
        }

        void query_batch(const std::vector<siglasso::Separation*>& queries) override {
            if (!lower_degree_ || std::any_of(queries.begin(), queries.end(), [](const auto* q) { return !q->allow_lower_degree; })) {
                flush_lower_degree(queries);
                return;
            }
            separate(queries);
            for (auto* q : queries) {
                q->deferred_lower = q->found.candidates.empty();
                if (q->deferred_lower) q->lower_omitted = q->found.omitted;
            }
        }

        void flush_lower_degree(const std::vector<siglasso::Separation*>& queries) override {
            if (!lower_degree_) { for (auto* q : queries) q->deferred_lower = false; separate(queries); return; }
            const bool all_deferred = std::all_of(queries.begin(), queries.end(), [](const auto* q) { return q->deferred_lower; });
            std::vector<double> prev_omitted(queries.size(), 0.0);
            for (size_t i = 0; i < queries.size(); ++i) {
                if (queries[i]->deferred_lower) prev_omitted[i] = queries[i]->lower_omitted;
                queries[i]->deferred_lower = false;
            }
            complete_dictionary();
            if (all_deferred) {
                const bool saved = b_.highest_degree_only;
                b_.highest_degree_only = true;
                try { separate(queries); } catch (...) { b_.highest_degree_only = saved; throw; }
                b_.highest_degree_only = saved;
            } else {
                separate(queries);
            }
            for (size_t i = 0; i < queries.size(); ++i)
                queries[i]->found.omitted = std::max(queries[i]->found.omitted, prev_omitted[i]);
        }

        bool query_max_batch(const std::vector<siglasso::Array>& residuals, bool per_target,
                             std::vector<double>& scales, size_t& best_degree) override {
            if (residuals.size() < 2) return false;
            complete_dictionary();
            std::vector<size_t> active_t;
            for (size_t t = 0; t < residuals.size(); ++t)
                if (b_.absolute_sum(residuals[t]) > 0.0) active_t.push_back(t);
            if (active_t.size() < 2) return false;
            for (size_t t : active_t) if (!(scales[t] > 0.0) || !std::isfinite(scales[t])) return false;

            const size_t chunk = std::max<size_t>(1, std::min<size_t>(kMaxTargets, response_batch()));
            double global_best = 0.0;
            if (!per_target) for (size_t t : active_t) global_best = std::max(global_best, scales[t]);

            for (size_t c0 = 0; c0 < active_t.size(); c0 += chunk) {
                const size_t n_q = std::min(chunk, active_t.size() - c0);
                double min_lb = std::numeric_limits<double>::infinity(), max_lb = 0.0;
                for (size_t u = 0; u < n_q; ++u) {
                    min_lb = std::min(min_lb, scales[active_t[c0 + u]]);
                    max_lb = std::max(max_lb, scales[active_t[c0 + u]]);
                }
                if (per_target && (min_lb < 1e-12 * max_lb || min_lb < 1e-240)) return false;
                const double threshold = (per_target ? min_lb : global_best) * (1.0 - 1e-5);
                if (!(threshold > 0.0) || !std::isfinite(threshold)) return false;

                QueryContext qctx;
                qctx.n_targets = n_q; qctx.single_mode = false; qctx.max_mode = true; qctx.max_per_target = per_target;
                qctx.threshold = threshold; qctx.global_best = global_best; qctx.global_best_deg = best_degree;
                const double* ptrs[kMaxTargets]{};
                for (size_t u = 0; u < n_q; ++u) {
                    const size_t t = active_t[c0 + u];
                    const double lb_u = scales[t] * (1.0 - 1e-5);
                    qctx.raw_scales[u] = per_target ? (threshold / lb_u) : 1.0;
                    qctx.muls[u] = per_target ? (qctx.raw_scales[u] * (1.0 + 1e-12)) : 1.0;
                    ptrs[u] = residuals[t].data;
                    qctx.best_scores[u] = scales[t]; qctx.best_degs[u] = best_degree;
                    qctx.host_raw_cut[u] = per_target ? lb_u : threshold; qctx.host_target_cut[u] = threshold;
                }
                b_.run_gpu_search(qctx, ptrs);
                if (per_target) {
                    for (size_t u = 0; u < n_q; ++u) {
                        scales[active_t[c0 + u]] = qctx.best_scores[u];
                        if (qctx.best_scores[u] > global_best) { global_best = qctx.best_scores[u]; best_degree = qctx.best_degs[u]; }
                    }
                } else {
                    global_best = qctx.global_best; best_degree = qctx.global_best_deg;
                }
            }
            if (!per_target) std::fill(scales.begin(), scales.end(), global_best);
            return true;
        }
    };

    std::unique_ptr<siglasso::FeatureSearch> make_search() override {
        const bool lower = !options.exact_degree && joint_search_enabled() &&
            ((options.degree >= 4 && options.dimension >= 24) || (options.degree == 3 && options.dimension >= 96));
        if (lower) proposal_degree_ = options.degree - 1;
        return std::make_unique<GpuSearch>(*this, lower);
    }

    template<typename T>
    void export_typed_cuda(const siglasso::Result& result, const SigLassoOutput& output) {
        const auto convert = [](double value) { return static_cast<T>(siglasso::finite(static_cast<T>(value))); };
        const std::vector<double>* inputs[] = {&result.coefficients, &result.intercepts, &result.objectives, &result.gaps, &result.kkt};
        void* outputs[] = {output.coefficients, output.intercepts, output.objectives, output.gaps, output.kkt};
        for (size_t j = 0; j < 5; ++j) {
            const auto& src = *inputs[j];
            if (src.empty()) continue;
            std::vector<T> host_buf(src.size());
            for (size_t i = 0; i < src.size(); ++i) {
                T out = convert(src[i]);
                if (j >= 3 && out < src[i]) out = std::nextafter(out, std::numeric_limits<T>::infinity());
                host_buf[i] = out;
            }
            CUDA_CHECK(cudaMemcpyAsync(outputs[j], host_buf.data(), host_buf.size() * sizeof(T), cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        const size_t p = result.words.size(), n = options.samples;
        if (p > 0 && n > 0) {
            std::vector<T> sig_host(siglasso::multiply(n, p));
            for (size_t i = 0; i < n; ++i)
                for (size_t j = 0; j < p; ++j)
                    sig_host[i * p + j] = convert(result.selected_columns[j].values.data[i] + result.selected_columns[j].mean);
            CUDA_CHECK(cudaMemcpyAsync(output.signatures, sig_host.data(), sig_host.size() * sizeof(T), cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
    }

    void export_result(const siglasso::Result& result, const SigLassoOutput& output) override {
        if (options.single_precision) export_typed_cuda<float>(result, output);
        else export_typed_cuda<double>(result, output);
    }

    void release_fit_workspace() {
        responses_ = {};
        d_inc_d_ = {}; d_inc_f_ = {}; d_tail_inc_f_ = {}; d_tv_d_ = {}; d_endpoints_d_ = {};
        d_term_norms_ = {}; d_tail_l2_ = {}; d_leaf_boxes_ = {}; d_leaf_panels_ = {};
        d_root_norm_ = {}; d_root_tail_ = {};
        d_group_norms_ = {}; d_group_tail_ = {}; d_group_panels_ = {};
        d_tt_suffix_ = {}; d_root_moments_ = {}; d_root_l2_ = {}; d_weights_ = {}; d_inv_weights_ = {};
    }
};

// =========================================================================
// Entry-Point Helpers & GPU-Native Prediction
// =========================================================================

siglasso::SearchOptions search_options_cuda(
    const SigLassoOptions* options, uint32_t flags,
    const uint64_t* letters, const uint64_t* offsets, uint64_t words, bool predict
) {
    auto result = siglasso::parse_search_options(options, flags, letters, offsets, words, predict);
    result.cuda = true; result.n_jobs = 1; result.subtree_workers = 1;
    return result;
}

template<typename T>
void sig_working_set_cuda_impl(
    const T* path, const T* y, const double* alphas, const uint64_t* letters, const uint64_t* offsets,
    uint64_t words, uint32_t flags, const SigLassoOptions* options, SigLassoAllocator allocate, void* context
) {
    siglasso::run_working_set_fit<LassoCUDA>(path, y, alphas, letters, offsets, words, flags, options, allocate, context, search_options_cuda);
}

template<typename T>
void sig_working_set_grid_cuda_impl(
    const T* path, const T* y, const double* grid, uint64_t steps, uint32_t relative,
    const uint64_t* letters, const uint64_t* offsets, uint64_t words, uint32_t flags,
    const SigLassoOptions* options, SigLassoAllocator allocate, SigLassoGridVisitor visit, void* context
) {
    siglasso::run_working_set_grid<LassoCUDA>(path, y, grid, steps, relative, letters, offsets, words, flags, options, allocate, visit, context, search_options_cuda);
}

template<typename T>
void sig_working_set_predict_cuda_impl(
    const T* path, const T* coefficients, const T* intercept, T* output,
    const uint64_t* letters, const uint64_t* offsets, uint64_t words, const SigLassoOptions* options
) {
    if (!path || !intercept || !output || (words && !coefficients))
        throw std::invalid_argument("Missing Lasso prediction input or output");
    (void)search_options_cuda(options, 0, letters, offsets, words, true);
    cudaStream_t stream = cusig_active_stream();
    const size_t n = options->samples, length = options->length, d = options->dimension, targets = options->targets, segments = length - 1;

    StreamCudaBuf<int> d_err(3 * sizeof(int), stream);
    int init_err[3] = {999, 999, 999};
    CUDA_CHECK(cudaMemcpyAsync(d_err.get(), init_err, 3 * sizeof(int), cudaMemcpyHostToDevice, stream));

    StreamCudaBuf<double> d_intercept_d(siglasso::multiply(targets, sizeof(double)), stream);
    cast_or_check_finite_kernel<T><<<ceil_div_u32(targets, kBlockSize), kBlockSize, 0, stream>>>(intercept, d_intercept_d.get(), targets, d_err.get());
    check_cuda_kernel_launch();

    StreamCudaBuf<double> d_coef_d;
    if (words > 0) {
        const size_t c_elems = siglasso::multiply(words, targets);
        d_coef_d = StreamCudaBuf<double>(siglasso::multiply(c_elems, sizeof(double)), stream);
        cast_or_check_finite_kernel<T><<<ceil_div_u32(c_elems, kBlockSize), kBlockSize, 0, stream>>>(coefficients, d_coef_d.get(), c_elems, d_err.get() + 1);
        check_cuda_kernel_launch();
    }

    auto check_errs = [&](const char* path_msg) {
        int h_err[3] = {999, 999, 999};
        CUDA_CHECK(cudaMemcpyAsync(h_err, d_err.get(), 3 * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (h_err[0] != 999) throw std::invalid_argument("Model intercept must be finite");
        if (h_err[1] != 999) throw siglasso::NonfiniteError("Nonfinite coefficient in sig_lasso_predict");
        if (h_err[2] != 999) throw std::invalid_argument(path_msg);
    };

    if (words == 0 || segments == 0) {
        const size_t p_elems = siglasso::multiply(siglasso::multiply(n, length), d);
        cast_or_check_finite_kernel<T><<<ceil_div_u32(p_elems, kBlockSize), kBlockSize, 0, stream>>>(path, nullptr, p_elems, d_err.get() + 2);
        check_cuda_kernel_launch();
        check_errs("Paths must be finite");
        broadcast_intercept_kernel<T><<<ceil_div_u32(siglasso::multiply(n, targets), kBlockSize), kBlockSize, 0, stream>>>(intercept, output, n, targets);
        check_cuda_kernel_launch();
        return;
    }

    std::vector<size_t> used_map(d, SIZE_MAX);
    std::vector<uint64_t> active_letters, mapped_letters(offsets[words]);
    size_t max_deg = 0;
    for (size_t j = 0; j < words; ++j) {
        max_deg = std::max<size_t>(max_deg, offsets[j + 1] - offsets[j]);
        for (size_t k = offsets[j]; k < offsets[j + 1]; ++k) {
            const size_t a = letters[k];
            if (used_map[a] == SIZE_MAX) { used_map[a] = active_letters.size(); active_letters.push_back(a); }
            mapped_letters[k] = used_map[a];
        }
    }
    const size_t n_used = active_letters.size();

    std::vector<double> w_host(max_deg + 1, 1.0), inv_w_host(max_deg + 1, 1.0);
    for (size_t k = 1; k <= max_deg; ++k) { w_host[k] = w_host[k - 1] * static_cast<double>(k); inv_w_host[k] = 1.0 / w_host[k]; }
    StreamCudaBuf<double> d_w(w_host.size() * sizeof(double), stream), d_inv_w(inv_w_host.size() * sizeof(double), stream);
    StreamCudaBuf<uint64_t> d_active_ch(n_used * sizeof(uint64_t), stream), d_letters(mapped_letters.size() * sizeof(uint64_t), stream),
                            d_offsets((words + 1) * sizeof(uint64_t), stream);
    CUDA_CHECK(cudaMemcpyAsync(d_w.get(), w_host.data(), w_host.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_inv_w.get(), inv_w_host.data(), inv_w_host.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_active_ch.get(), active_letters.data(), n_used * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_letters.get(), mapped_letters.data(), mapped_letters.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_offsets.get(), offsets, (words + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));

    const size_t per_sample_bytes = (n_used * segments + words + 2 + (max_deg > 16 ? words * (max_deg + 1) : 0)) * sizeof(double);
    size_t max_bytes = 256ull << 20;
    if (options->memory_limit) {
        const size_t fixed_bytes = (targets + words * targets + 2 * (max_deg + 1)) * sizeof(double)
            + (n_used + mapped_letters.size() + words + 1) * sizeof(uint64_t);
        if (fixed_bytes >= options->memory_limit) throw siglasso::BudgetExceeded();
        max_bytes = std::min(max_bytes, options->memory_limit - fixed_bytes);
    }
    size_t tile = per_sample_bytes ? (max_bytes / per_sample_bytes) : n;
    if (tile == 0) throw siglasso::BudgetExceeded();
    tile = std::min(tile, n);

    const size_t path_stride = siglasso::multiply(length, d);
    for (size_t start = 0; start < n; start += tile) {
        const size_t cnt = std::min(tile, n - start);
        const uint64_t cnt_pad = pad32(cnt);
        const T* tile_path = path + start * path_stride;

        StreamCudaBuf<double> d_total_v(cnt * sizeof(double), stream), d_inv_v(cnt * sizeof(double), stream);
        StreamCudaBuf<double> d_inc_used(siglasso::multiply(siglasso::multiply(n_used, segments), cnt_pad) * sizeof(double), stream);
        StreamCudaBuf<double> d_phi(siglasso::multiply(words, cnt_pad) * sizeof(double), stream);

        compute_variation_kernel<T><<<ceil_div_u32(cnt, 4), 128, (d <= 32) ? (4 * 544 * sizeof(T)) : 0, stream>>>(
            tile_path, d_total_v.get(), d_inv_v.get(), cnt, length, d, d_err.get() + 2);
        check_cuda_kernel_launch();
        extract_increments_tiled_kernel<T><<<dim3(ceil_div_u32(cnt_pad, 32), ceil_div_u32(n_used, 32)), dim3(32, 8), 0, stream>>>(
            tile_path, d_total_v.get(), d_inv_v.get(), d_inc_used.get(), nullptr, d_active_ch.get(), cnt, cnt_pad, length, d, n_used);
        check_cuda_kernel_launch();
        launch_eval_words_batched(
            d_inc_used.get(), d_letters.get(), d_offsets.get(), d_inv_w.get(), d_w.get(), d_phi.get(),
            words, max_deg, cnt, cnt_pad, segments, true, stream,
            [&](size_t elems) { return StreamCudaBuf<double>(elems * sizeof(double), stream); });
        predict_linear_combine_kernel<T><<<dim3(ceil_div_u32(cnt, kBlockSize), static_cast<unsigned int>(targets)), kBlockSize, 0, stream>>>(
            d_phi.get(), d_coef_d.get(), d_intercept_d.get(), output + start * targets, cnt, cnt_pad, words, targets, d_err.get() + 2);
        check_cuda_kernel_launch();
        check_errs("Paths must be finite and predictions must be finite");
    }
}

} // namespace
} // namespace cusig_lasso

extern "C" {

CUSIG_API int sig_working_set_version_cuda() noexcept { return 2; }
CUSIG_API uint32_t sig_working_set_grid_loss_mask_cuda() noexcept { return 0x0f; }

CUSIG_API int sig_working_set_cuda_f(
    const float* path, const float* y, const double* alphas, const uint64_t* letters, const uint64_t* offsets,
    uint64_t words, uint32_t flags, const SigLassoOptions* options, SigLassoAllocator allocate, void* context
) noexcept {
    CUDA_SAFE_CALL(cusig_lasso::sig_working_set_cuda_impl<float>(path, y, alphas, letters, offsets, words, flags, options, allocate, context));
}

CUSIG_API int sig_working_set_cuda_d(
    const double* path, const double* y, const double* alphas, const uint64_t* letters, const uint64_t* offsets,
    uint64_t words, uint32_t flags, const SigLassoOptions* options, SigLassoAllocator allocate, void* context
) noexcept {
    CUDA_SAFE_CALL(cusig_lasso::sig_working_set_cuda_impl<double>(path, y, alphas, letters, offsets, words, flags, options, allocate, context));
}

CUSIG_API int sig_working_set_grid_cuda_f(
    const float* path, const float* y, const double* grid, uint64_t steps, uint32_t relative,
    const uint64_t* letters, const uint64_t* offsets, uint64_t words, uint32_t flags,
    const SigLassoOptions* options, SigLassoAllocator allocate, SigLassoGridVisitor visit, void* context
) noexcept {
    CUDA_SAFE_CALL(cusig_lasso::sig_working_set_grid_cuda_impl<float>(path, y, grid, steps, relative, letters, offsets, words, flags, options, allocate, visit, context));
}

CUSIG_API int sig_working_set_grid_cuda_d(
    const double* path, const double* y, const double* grid, uint64_t steps, uint32_t relative,
    const uint64_t* letters, const uint64_t* offsets, uint64_t words, uint32_t flags,
    const SigLassoOptions* options, SigLassoAllocator allocate, SigLassoGridVisitor visit, void* context
) noexcept {
    CUDA_SAFE_CALL(cusig_lasso::sig_working_set_grid_cuda_impl<double>(path, y, grid, steps, relative, letters, offsets, words, flags, options, allocate, visit, context));
}

CUSIG_API int sig_working_set_predict_cuda_f(
    const float* path, const float* coefficients, const float* intercept, float* output,
    const uint64_t* letters, const uint64_t* offsets, uint64_t words, const SigLassoOptions* options
) noexcept {
    CUDA_SAFE_CALL(cusig_lasso::sig_working_set_predict_cuda_impl<float>(path, coefficients, intercept, output, letters, offsets, words, options));
}

CUSIG_API int sig_working_set_predict_cuda_d(
    const double* path, const double* coefficients, const double* intercept, double* output,
    const uint64_t* letters, const uint64_t* offsets, uint64_t words, const SigLassoOptions* options
) noexcept {
    CUDA_SAFE_CALL(cusig_lasso::sig_working_set_predict_cuda_impl<double>(path, coefficients, intercept, output, letters, offsets, words, options));
}

} // extern "C"
