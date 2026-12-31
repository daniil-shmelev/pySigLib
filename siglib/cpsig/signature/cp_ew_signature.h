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

#include "common/cp_simd_config.h"
#include "hwy/highway.h"
#if defined(CPSIG_CP_EW_SIGNATURE_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CPSIG_CP_EW_SIGNATURE_H_
#undef CPSIG_CP_EW_SIGNATURE_H_
#else
#define CPSIG_CP_EW_SIGNATURE_H_
#endif
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include "ew_flow.h"
#include "signature/cp_signature_backprop.h"
#include "signature/cp_signature_forward.h"

HWY_BEFORE_NAMESPACE();
namespace cpsig {
namespace HWY_NAMESPACE {

// The operations of ew_flow.h on `width` interleaved matrices.
template<std::floating_point T>
struct EwFlowOps_ {
	uint64_t block, width;

	uint64_t size() const { return block * block * width; }

	void mul(T* RESTRICT out, const T* RESTRICT a, const T* RESTRICT b) const {
		std::fill_n(out, size(), static_cast<T>(0));
		const uint64_t row = block * width;
		for (uint64_t i = 0; i < block; ++i, out += row)
			for (uint64_t k = 0; k < block; ++k, a += width) {
				if (width == 1) { vec_mult_add(out, b + k * row, *a, block); continue; }
				for (uint64_t j = 0; j < block; ++j)
					for (uint64_t w = 0; w < width; ++w) out[j * width + w] += a[w] * b[k * row + j * width + w];
			}
	}

	void transpose(T* RESTRICT out, const T* RESTRICT a) const {
		for (uint64_t i = 0; i < block; ++i)
			for (uint64_t j = 0; j < block; ++j) std::copy_n(a + (j * block + i) * width, width, out + (i * block + j) * width);
	}

	T norm(const T* a) const {
		T result = static_cast<T>(0);
		for (uint64_t i = 0; i < block; ++i)
			for (uint64_t w = 0; w < width; ++w) {
				T sum = static_cast<T>(0);
				for (uint64_t k = 0; k < block; ++k) sum += std::abs(a[(i * block + k) * width + w]);
				result = std::max(result, sum);
			}
		return result;
	}

	template<typename F>
	void each(const F& f) const {
		const uint64_t count = size();
		for (uint64_t i = 0; i < count; ++i) f(i);
	}

	template<typename F>
	void diagonal(const F& f) const {
		for (uint64_t i = 0; i < block; ++i)
			for (uint64_t w = 0; w < width; ++w) f(i * (block + 1) * width + w);
	}
};

// out[R, trail] = rows i to i + R of matrix k times x[block, trail]
template<class Ops, uint64_t R, typename Entry>
FORCE_INLINE void ew_axis_rows_(
	const typename Ops::Slot* RESTRICT x, typename Ops::Slot* RESTRICT out,
	uint64_t i, uint64_t k, uint64_t block, uint64_t trail, const Entry& entry
) {
	for (uint64_t t = 0; t < trail; ++t) {
		typename Ops::Slot sums[R] = {};
		for (uint64_t c = 0; c < block; ++c) {
			const auto value = Ops::load(x + c * trail + t);
			for (uint64_t r = 0; r < R; ++r)
				Ops::store(sums + r, Ops::mul_add(value, Ops::load(entry(i + r, c, k)), Ops::load(sums + r)));
		}
		for (uint64_t r = 0; r < R; ++r) Ops::store(out + r * trail + t, Ops::load(sums + r));
	}
}

// Applies block diagonal matrices to the middle axis of x[lead, blocks * block, trail]. entry(i, c, k)
// is an entry of matrix k. A fixed B == block <= 4 keeps the matrices in registers.
template<class Ops, uint64_t B, typename Entry>
void ew_axis_(
	typename Ops::Slot* RESTRICT x, uint64_t lead, uint64_t blocks, uint64_t block, uint64_t trail,
	typename Ops::Slot* RESTRICT buffer, const Entry& entry
) {
	using Slot = typename Ops::Slot;
	const uint64_t b = B ? B : block;
	for (uint64_t l = 0; l < lead; ++l) {
		for (uint64_t k = 0; k < blocks; ++k, x += b * trail) {
			if constexpr (B != 0) {
				for (uint64_t t = 0; t < trail; ++t) {
					Slot out[B];
					for (uint64_t i = 0; i < B; ++i) {
						auto sum = Ops::mul(Ops::load(entry(i, 0, k)), Ops::load(x + t));
						for (uint64_t c = 1; c < B; ++c)
							sum = Ops::mul_add(Ops::load(entry(i, c, k)), Ops::load(x + c * trail + t), sum);
						Ops::store(out + i, sum);
					}
					for (uint64_t i = 0; i < B; ++i) Ops::store(x + i * trail + t, Ops::load(out + i));
				}
			}
			else {
				uint64_t i = 0;
				for (; i + 4 <= b; i += 4) ew_axis_rows_<Ops, 4>(x, buffer + i * trail, i, k, b, trail, entry);
				for (; i < b; ++i) ew_axis_rows_<Ops, 1>(x, buffer + i * trail, i, k, b, trail, entry);
				std::copy_n(buffer, b * trail, x);
			}
		}
	}
}

// Adds the gradients of the matrices in ew_axis_, given its input x and the gradient of its output.
template<class Ops, uint64_t B, typename Entry>
void ew_axis_grad_(
	const typename Ops::Slot* RESTRICT x, const typename Ops::Slot* RESTRICT grad, uint64_t lead, uint64_t blocks,
	uint64_t block, uint64_t trail, const Entry& entry_grad
) {
	const uint64_t b = B ? B : block;
	for (uint64_t l = 0; l < lead; ++l)
		for (uint64_t k = 0; k < blocks; ++k, x += b * trail, grad += b * trail)
			for (uint64_t i = 0; i < b; ++i)
				for (uint64_t c = 0; c < b; ++c) {
					auto sum = Ops::load(entry_grad(i, c, k));
					for (uint64_t t = 0; t < trail; ++t)
						sum = Ops::mul_add(Ops::load(grad + i * trail + t), Ops::load(x + c * trail + t), sum);
					Ops::store(entry_grad(i, c, k), sum);
				}
}

template<uint64_t Max, typename Call>
FORCE_INLINE void dispatch_block_(uint64_t block, const Call& call) {
	if (block == Max) call.template operator()<Max>();
	else if constexpr (Max > 2) dispatch_block_<Max - 1>(block, call);
	else call.template operator()<0>();
}

template<std::floating_point T>
struct EwInputs_ {
	const T* path;
	const T* decay;
	const T* clock;
	uint64_t dimension, length, degree;
	EwLayout layout;
	SignatureRows rows;
	bool time_aug;
	T time_step;

	bool shared_tables() const { return layout.batch_tables == 0; }
	const T* path_decay(uint64_t batch) const { return decay + batch * layout.decay_stride; }

	// The change of the clock of path `batch` over a segment.
	T clock_step(uint64_t batch, uint64_t step) const {
		if (clock == nullptr) return time_step;
		const T* const row = clock + batch * layout.clock_stride;
		return row[step + 1] - row[step];
	}
};

template<std::floating_point T>
struct EwGrads_ {
	T* path;
	T* decay;
	T* clock;
	std::mutex mutex;  // for the gradients shared by several paths
};

// Processes `lanes` paths from `first` on, one per lane of Tag. Lanes past `lanes` repeat the last path.
template<class Tag, std::floating_point T>
class EwGroup_ {
	static constexpr uint64_t L = hn::MaxLanes(Tag());
	static constexpr uint64_t EXP_BLOCK = 8;
	using Ops = std::conditional_t<(L > 1), LaneDfsOps_<T, 0, Tag>, ScalarDfsOps_<T, 0>>;
	using Slot = typename Ops::Slot;
	static_assert(sizeof(Slot) == L * sizeof(T));

	const EwInputs_<T>& in_;
	const uint64_t first_, lanes_;
	const uint64_t d_, degree_, block_, blocks_, substeps_, size_;
	// The tables are computed for flow_lanes_ paths at a time, flows_ times.
	const uint64_t flow_lanes_, flows_;
	const EwFlowOps_<T> flow_;
	uint64_t level_[18];
	T recip_[17];
	Slot root_[16];

	T h_[L];
	std::unique_ptr<Slot[]> table_, table_grad_, powers_, powers_grad_, increments_, axis_, exponentials_, work_;
	std::unique_ptr<T[]> scaled_, flow_table_, flow_grad_, scratch_;

public:
	EwGroup_(const EwInputs_<T>& in, uint64_t first, uint64_t lanes, bool backward) :
		in_(in), first_(first), lanes_(lanes), d_(in.layout.dimension), degree_(in.degree), block_(in.layout.block),
		blocks_(in.layout.blocks()), substeps_(in.layout.substeps), size_(in.rows.size),
		flow_lanes_(in.shared_tables() || block_ >= 32 ? 1 : L), flows_(in.shared_tables() ? 1 : L / flow_lanes_),
		flow_{ block_, blocks_ * flow_lanes_ }
	{
		populate_level_index(level_, d_, degree_ + 2);
		for (uint64_t k = 1; k <= degree_; ++k) {
			recip_[k] = static_cast<T>(1) / static_cast<T>(k);
			Ops::store(root_ + k - 1, Ops::set(recip_[k]));
		}
		const uint64_t top = level_[degree_ + 1] - level_[degree_];
		const uint64_t table = in.layout.table_size();
		table_ = std::make_unique<Slot[]>(table);
		increments_ = std::make_unique<Slot[]>((2 * substeps_ + 2) * d_);
		scaled_ = std::make_unique<T[]>(flows_ * flow_.size());
		flow_table_ = std::make_unique<T[]>(flows_ * (1 + substeps_) * flow_.size());
		scratch_ = std::make_unique<T[]>((backward ? ew_flow::BACKWARD_SCRATCH : ew_flow::FORWARD_SCRATCH) * flow_.size());
		if (block_ == 1) powers_ = std::make_unique<Slot[]>(size_);
		else axis_ = std::make_unique<Slot[]>(backward ? (degree_ + 1) * top : top);
		if (backward) {
			table_grad_ = std::make_unique<Slot[]>(table);
			flow_grad_ = std::make_unique<T[]>(flows_ * (1 + substeps_) * flow_.size());
			if (block_ == 1) powers_grad_ = std::make_unique<Slot[]>(size_);
			work_ = std::make_unique<Slot[]>((degree_ + 2) * d_);
		}
		if (L > 1 && degree_ == 4) exponentials_ = std::make_unique<Slot[]>(std::min(substeps_, EXP_BLOCK) * d_ * d_ * d_);
		std::fill_n(h_, L, std::numeric_limits<T>::quiet_NaN());
	}

	void forward(T* out) {
		auto state = std::make_unique<Slot[]>(size_);
		start(state.get());
		for (uint64_t step = 0; step < in_.rows.steps; ++step) {
			advance(state.get(), step);
			if (in_.rows.keeps(step)) unpack(state.get() + in_.rows.skip, out + in_.rows.offset(step), in_.rows.stride(), in_.rows.width());
		}
	}

	void backward(const T* derivs, const T* sig, EwGrads_<T>& grads) {
		const SignatureRows& rows = in_.rows;
		// The states before each segment are needed in reverse. Without `sig`, keep them for a span
		// of segments at a time and recompute the span from its first state.
		constexpr uint64_t MAX_STATES = (uint64_t(1) << 23) / sizeof(T);
		const uint64_t span = rows.steps * size_ * L <= MAX_STATES
			? rows.steps : static_cast<uint64_t>(std::ceil(std::sqrt(static_cast<double>(rows.steps))));
		const uint64_t spans = (rows.steps + span - 1) / span;
		auto states = std::make_unique<Slot[]>((span + 1) * size_);
		auto starts = std::make_unique<Slot[]>(rows.stream ? 0 : spans * size_);
		if (!rows.stream) {
			start(starts.get());
			for (uint64_t s = 1; s < spans; ++s) {
				Slot* const state = starts.get() + s * size_;
				std::copy_n(state - size_, size_, state);
				for (uint64_t step = (s - 1) * span; step < s * span; ++step) advance(state, step);
			}
		}

		auto adjoint = std::make_unique<Slot[]>(size_);
		// The gradients of a shared decay or clock are added to the output at the end.
		const uint64_t decay_stride = in_.layout.decay_stride, clock_stride = in_.layout.clock_stride;
		auto shared_decay_grad = std::make_unique<T[]>(decay_stride ? 0 : in_.layout.decay_size());
		auto shared_clock_grad = std::make_unique<T[]>(clock_stride || in_.clock == nullptr ? 0 : in_.length);
		T* const decay_grad = decay_stride ? grads.decay + first_ * decay_stride : shared_decay_grad.get();
		T* const clock_grad = clock_stride ? grads.clock + first_ * clock_stride : shared_clock_grad.get();
		Slot* const dx = increments_.get();
		Slot* const dx_grad = dx + d_;

		for (uint64_t s = spans; s-- > 0;) {
			const uint64_t begin = s * span, end = std::min(rows.steps, begin + span);
			for (uint64_t step = begin; step <= end; ++step) {
				Slot* const state = states.get() + (step - begin) * size_;
				if (step == 0) start(state);
				else if (rows.stream) {
					Ops::store(state, Ops::set(static_cast<T>(1)));
					pack<false>(state + rows.skip, sig + rows.offset(step - 1), rows.stride(), rows.width());
				}
				else if (step == begin) std::copy_n(starts.get() + s * size_, size_, state);
				else {
					std::copy_n(state - size_, size_, state);
					advance(state, step - 1);
				}
			}

			for (uint64_t step = end; step-- > begin;) {
				const Slot* const previous = states.get() + (step - begin) * size_;
				if (rows.keeps(step)) pack<true>(adjoint.get() + rows.skip, derivs + rows.offset(step), rows.stride(), rows.width());
				set_clock(step);
				load_increments(dx, step);
				multiply_increments(dx);
				pull_exponentials(states.get() + (step + 1 - begin) * size_, adjoint.get());
				pull_increments(dx, dx_grad);
				if (step != 0) pull_decay(previous, adjoint.get());
				store_increment_grads(dx_grad, step, grads.path);
				if (in_.clock != nullptr) {
					T h_grad[L] = {};
					pull_table(decay_grad, h_grad);
					for (uint64_t lane = 0; lane < lanes_; ++lane) {
						T* const row = clock_grad + lane * clock_stride;
						row[step + 1] += h_grad[lane];
						row[step] -= h_grad[lane];
					}
				}
			}
		}
		if (in_.clock == nullptr) pull_table(decay_grad, nullptr);

		const std::lock_guard<std::mutex> lock(grads.mutex);
		if (decay_stride == 0) for (uint64_t i = 0; i < in_.layout.decay_size(); ++i) grads.decay[i] += decay_grad[i];
		if (clock_stride == 0 && in_.clock != nullptr) for (uint64_t i = 0; i < in_.length; ++i) grads.clock[i] += clock_grad[i];
	}

private:
	const Slot* entry(uint64_t m, uint64_t i, uint64_t c, uint64_t k) const {
		return table_.get() + ((m * block_ + i) * block_ + c) * blocks_ + k;
	}
	Slot* entry_grad(uint64_t m, uint64_t i, uint64_t c, uint64_t k) {
		return table_grad_.get() + ((m * block_ + i) * block_ + c) * blocks_ + k;
	}

	template<bool Add>
	void pack(Slot* dst, const T* src, uint64_t stride, uint64_t words) const {
		if constexpr (L == 1) for (uint64_t i = 0; i < words; ++i) dst[i] = Add ? dst[i] + src[i] : src[i];
		else pack_lanes_<T, Tag, Add>(dst, src, stride, words, lanes_);
	}
	void unpack(const Slot* src, T* dst, uint64_t stride, uint64_t words) const {
		if constexpr (L == 1) std::copy_n(src, words, dst);
		else unpack_lanes_<T, Tag>(src, dst, stride, words, lanes_);
	}

	void start(Slot* state) const {
		std::fill_n(state, size_, Slot{});
		Ops::store(state, Ops::set(static_cast<T>(1)));
	}

	void advance(Slot* state, uint64_t step) {
		Slot* const dx = increments_.get();
		set_clock(step);
		load_increments(dx, step);
		multiply_increments(dx);
		if (step != 0) apply_decay(state);
		multiply_exponentials(state);
	}

	void load_increments(Slot* dx, uint64_t step) const {
		for (uint64_t lane = 0; lane < L; ++lane) {
			const T* const row = in_.path + ((first_ + std::min(lane, lanes_ - 1)) * in_.length + step) * in_.dimension;
			for (uint64_t c = 0; c < in_.dimension; ++c)
				reinterpret_cast<T*>(dx + c)[lane] = row[in_.dimension + c] - row[c];
		}
		if (in_.time_aug) Ops::store(dx + in_.dimension, Ops::set(in_.time_step));
	}

	void store_increment_grads(const Slot* dx_grad, uint64_t step, T* path_grad) const {
		for (uint64_t lane = 0; lane < lanes_; ++lane) {
			T* const row = path_grad + ((first_ + lane) * in_.length + step) * in_.dimension;
			for (uint64_t c = 0; c < in_.dimension; ++c) {
				const T value = reinterpret_cast<const T*>(dx_grad + c)[lane];
				row[in_.dimension + c] += value;
				row[c] -= value;
			}
		}
	}

	// Computes the table for a segment, unless the last one was for the same change of the clock.
	void set_clock(uint64_t step) {
		T h[L];
		for (uint64_t lane = 0; lane < L; ++lane) h[lane] = in_.clock_step(first_ + std::min(lane, lanes_ - 1), step);
		if (std::equal(h, h + L, h_)) return;
		std::copy_n(h, L, h_);

		const uint64_t matrix = block_ * block_, table = (1 + substeps_) * flow_.size();
		for (uint64_t flow = 0; flow < flows_; ++flow) {
			T* const scaled = scaled_.get() + flow * flow_.size();
			for (uint64_t lane = 0; lane < flow_lanes_; ++lane) {
				const T* const decay = in_.path_decay(first_ + std::min(flow + lane, lanes_ - 1));
				for (uint64_t i = 0; i < matrix; ++i)
					for (uint64_t k = 0; k < blocks_; ++k)
						scaled[(i * blocks_ + k) * flow_lanes_ + lane] = h[flow + lane] * decay[k * matrix + i];
			}
			ew_flow::forward(flow_, scaled, static_cast<T>(1), substeps_, flow_table_.get() + flow * table, scratch_.get());
		}
		for (uint64_t i = 0; i < in_.layout.table_size(); ++i) {
			T* const values = reinterpret_cast<T*>(table_.get() + i);
			if (in_.shared_tables()) std::fill_n(values, L, flow_table_[i]);
			else for (uint64_t lane = 0; lane < L; lane += flow_lanes_)
				std::copy_n(flow_table_.get() + lane / flow_lanes_ * table + i * flow_lanes_, flow_lanes_, values + lane);
		}
		if (block_ == 1) {
			std::copy_n(table_.get(), d_, powers_.get() + 1);
			for (uint64_t k = 2; k <= degree_; ++k) {
				Slot* out = powers_.get() + level_[k];
				for (uint64_t w = level_[k - 1]; w < level_[k]; ++w, out += d_) {
					const auto power = Ops::load(powers_.get() + w);
					for (uint64_t c = 0; c < d_; ++c) Ops::store(out + c, Ops::mul(power, Ops::load(table_.get() + c)));
				}
			}
		}
	}

	// Adds the gradients collected in table_grad_ since the last call.
	void pull_table(T* decay_grad, T* h_grad) {
		if (block_ == 1) {
			for (uint64_t k = degree_; k >= 1; --k) {
				const Slot* grad = powers_grad_.get() + level_[k];
				for (uint64_t w = level_[k - 1]; w < level_[k]; ++w, grad += d_) {
					const auto power = k == 1 ? Ops::set(static_cast<T>(1)) : Ops::load(powers_.get() + w);
					auto sum = Ops::load(powers_grad_.get() + w);
					for (uint64_t c = 0; c < d_; ++c) {
						const auto value = Ops::load(grad + c);
						sum = Ops::mul_add(value, Ops::load(table_.get() + c), sum);
						Ops::store(table_grad_.get() + c, Ops::mul_add(value, power, Ops::load(table_grad_.get() + c)));
					}
					Ops::store(powers_grad_.get() + w, sum);
				}
			}
			std::fill_n(powers_grad_.get(), size_, Slot{});
		}

		const uint64_t matrix = block_ * block_, table = (1 + substeps_) * flow_.size();
		for (uint64_t i = 0; i < in_.layout.table_size(); ++i) {
			const T* const values = reinterpret_cast<const T*>(table_grad_.get() + i);
			if (in_.shared_tables()) flow_grad_[i] = std::accumulate(values, values + lanes_, static_cast<T>(0));
			else for (uint64_t lane = 0; lane < L; lane += flow_lanes_)
				std::copy_n(values + lane, flow_lanes_, flow_grad_.get() + lane / flow_lanes_ * table + i * flow_lanes_);
		}
		std::fill_n(table_grad_.get(), in_.layout.table_size(), Slot{});

		const T scale = static_cast<T>(-1) / static_cast<T>(substeps_);
		for (uint64_t flow = 0; flow < flows_ && flow < lanes_; ++flow)
			ew_flow::backward(flow_, scaled_.get() + flow * flow_.size(), static_cast<T>(1), substeps_,
				flow_table_.get() + flow * table, flow_grad_.get() + flow * table, scratch_.get(), [&](uint64_t index, T value) {
					const uint64_t lane = flow + index % flow_lanes_, k = index / flow_lanes_ % blocks_;
					const uint64_t i = index / flow_.width % block_ * block_ + index / flow_.width / block_;  // transposed
					if (lane >= lanes_) return;
					decay_grad[lane * in_.layout.decay_stride + k * matrix + i] += scale * value * h_[lane];
					if (h_grad != nullptr) h_grad[lane] += scale * value * in_.path_decay(first_ + lane)[k * matrix + i];
				});
	}

	void apply_decay(Slot* state) {
		if (block_ == 1) {
			for (uint64_t w = 1; w < size_; ++w) Ops::store(state + w, Ops::mul(Ops::load(state + w), Ops::load(powers_.get() + w)));
			return;
		}
		dispatch_block_<4>(block_, [&]<uint64_t B>() HWY_ATTR {
			for (uint64_t k = 1; k <= degree_; ++k)
				for (uint64_t lead = 1, trail = level_[k] - level_[k - 1]; trail > 0; lead *= d_, trail /= d_)
					ew_axis_<Ops, B>(state + level_[k], lead, blocks_, block_, trail, axis_.get(),
						[&](uint64_t i, uint64_t c, uint64_t b) { return entry(0, i, c, b); });
		});
	}

	// Replaces the gradient of the decayed state by that of `state`.
	void pull_decay(const Slot* state, Slot* grad) {
		if (block_ == 1) {
			for (uint64_t w = 1; w < size_; ++w) {
				const auto value = Ops::load(grad + w);
				Ops::store(powers_grad_.get() + w, Ops::mul_add(value, Ops::load(state + w), Ops::load(powers_grad_.get() + w)));
				Ops::store(grad + w, Ops::mul(value, Ops::load(powers_.get() + w)));
			}
			return;
		}
		dispatch_block_<4>(block_, [&]<uint64_t B>() HWY_ATTR {
			for (uint64_t k = 1; k <= degree_; ++k) {
				const uint64_t count = level_[k + 1] - level_[k];
				Slot* const buffer = axis_.get();
				Slot* const inputs = buffer + count;  // of each axis
				std::copy_n(state + level_[k], count, inputs);
				uint64_t lead = 1, trail = count / d_;
				for (uint64_t axis = 0; axis + 1 < k; ++axis, lead *= d_, trail /= d_) {
					Slot* const next = inputs + (axis + 1) * count;
					std::copy_n(next - count, count, next);
					ew_axis_<Ops, B>(next, lead, blocks_, block_, trail, buffer,
						[&](uint64_t i, uint64_t c, uint64_t b) { return entry(0, i, c, b); });
				}
				for (uint64_t axis = k; axis-- > 0; lead /= d_, trail *= d_) {
					ew_axis_grad_<Ops, B>(inputs + axis * count, grad + level_[k], lead, blocks_, block_, trail,
						[&](uint64_t i, uint64_t c, uint64_t b) { return entry_grad(0, i, c, b); });
					ew_axis_<Ops, B>(grad + level_[k], lead, blocks_, block_, trail, buffer,
						[&](uint64_t i, uint64_t c, uint64_t b) { return entry(0, c, i, b); });
				}
			}
		});
	}

	Slot* increment(uint64_t m) { return increments_.get() + (2 + m) * d_; }

	void multiply_increments(const Slot* dx) {
		for (uint64_t m = 0; m < substeps_; ++m)
			for (uint64_t i = 0; i < block_; ++i)
				for (uint64_t k = 0; k < blocks_; ++k) {
					auto sum = Ops::zero();
					for (uint64_t c = 0; c < block_; ++c) sum = Ops::mul_add(Ops::load(entry(m + 1, i, c, k)), Ops::load(dx + k * block_ + c), sum);
					Ops::store(increment(m) + k * block_ + i, sum);
				}
	}

	void pull_increments(const Slot* dx, Slot* dx_grad) {
		std::fill_n(dx_grad, d_, Slot{});
		for (uint64_t m = 0; m < substeps_; ++m)
			for (uint64_t i = 0; i < block_; ++i)
				for (uint64_t c = 0; c < block_; ++c)
					for (uint64_t k = 0; k < blocks_; ++k) {
						const auto value = Ops::load(increment(substeps_ + m) + k * block_ + i);
						Slot* const x = dx_grad + k * block_ + c;
						Slot* const w = entry_grad(m + 1, i, c, k);
						Ops::store(x, Ops::mul_add(value, Ops::load(entry(m + 1, i, c, k)), Ops::load(x)));
						Ops::store(w, Ops::mul_add(value, Ops::load(dx + k * block_ + c), Ops::load(w)));
					}
	}

	void multiply_exponentials(Slot* state) {
		if constexpr (L > 1) {
			if (degree_ == 4) {
				for (uint64_t m = 0; m < substeps_; m += EXP_BLOCK)
					step_fwd_m4_lanes_block_<T, 0, Tag>(state, increment(m), std::min(EXP_BLOCK, substeps_ - m), d_, exponentials_.get());
				return;
			}
		}
		for (uint64_t m = 0; m < substeps_; ++m) {
			const Slot* const z = increment(m);
			if (degree_ == 1) for (uint64_t c = 0; c < d_; ++c) Ops::store(state + 1 + c, Ops::add(Ops::load(state + 1 + c), Ops::load(z + c)));
			else if constexpr (L > 1) {
				if (degree_ == 2) step_fwd_m2_lanes_<T, 0, Tag>(state, z, d_);
				else if (degree_ == 3) step_fwd_m3_lanes_<T, 0, Tag>(state, z, d_);
				else dfs_fwd_<Ops, T, 0>(state, z, d_, degree_, level_, recip_, 1, 0, root_);
			}
			else if (degree_ == 2) step_fwd_m2_single_<T, 0>(state + 1, z, d_);
			else dfs_fwd_<Ops, T, 0>(state, z, d_, degree_, level_, recip_, 1, 0, root_);
		}
	}

	// Replaces the gradient of the state after a segment by that of the decayed state before it,
	// and `state` by the decayed state up to its top level.
	void pull_exponentials(Slot* state, Slot* grad) {
		for (uint64_t m = substeps_; m-- > 0;) {
			const Slot* const z = increment(m);
			Slot* const z_grad = increment(substeps_ + m);
			if (degree_ == 1) std::copy_n(grad + 1, d_, z_grad);
			else {
				if constexpr (L > 1) {
					if (degree_ == 3) { step_bwd_m3_lanes_<T, 0, Tag>(state, grad, z, z_grad, d_); continue; }
					if (degree_ == 4 && d_ <= 16) { step_bwd_m4_lanes_<T, 0, Tag>(state, grad, z, z_grad, d_); continue; }
				}
				run_dfs_bwd_step_<Ops, T, 0>(state, grad, z, z_grad, work_.get(), d_, degree_, level_, recip_);
			}
		}
	}
};

// Calls run<Tag>() for the widest vectors that keep the threads busy and the state in cache.
template<std::floating_point T, typename Run>
void dispatch_ew_lanes_(uint64_t batch_size, uint64_t size, int n_jobs, const Run& run) {
	const uint64_t threads = std::max(1, n_jobs > 0 ? n_jobs : static_cast<int>(get_max_threads()) + 1 + n_jobs);
	auto fits = [&](uint64_t lanes) {
		return batch_size >= std::max<uint64_t>(2, lanes / 2) && size * lanes * sizeof(T) <= (uint64_t(1) << 20)
			&& (threads == 1 || (batch_size + lanes - 1) / lanes >= std::min(threads, batch_size) / 2);
	};
	if (full_vec_lanes<T> > 1 && fits(full_vec_lanes<T>)) run.template operator()<FullSimd<T>>();
	else if (vec_batch_lanes<T> > 1 && fits(vec_batch_lanes<T>)) run.template operator()<Simd<T>>();
	else run.template operator()<hn::CappedTag<T, 1>>();
}

template<std::floating_point T>
EwInputs_<T> make_ew_inputs_(
	const T* path, const T* decay, const T* clock, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size,
	bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug, T end_time, bool scalar_term, bool stream
) {
	auto layout = EwLayout::make(dimension, length, degree, block_size, dyadic_order, time_aug, clock != nullptr, batch_decay, batch_clock);
	if (degree == 1) layout.substeps = 1;  // Level 1 is exact for any dyadic_order: sum W_m = phi_1(-hA)
	const auto rows = SignatureRows::make(length, false, ::sig_length(layout.dimension, degree), scalar_term, stream);
	const T time_step = rows.steps ? end_time / static_cast<T>(rows.steps) : static_cast<T>(0);
	return { path, decay, clock, dimension, length, degree, layout, rows, time_aug, time_step };
}

template<std::floating_point T>
void ew_sig_(
	const T* path, const T* decay, const T* clock, T* out, uint64_t batch_size, uint64_t dimension, uint64_t length,
	uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock, uint64_t dyadic_order, bool time_aug, T end_time,
	bool scalar_term, bool stream, int n_jobs
) {
	const auto in = make_ew_inputs_(path, decay, clock, dimension, length, degree, block_size, batch_decay, batch_clock,
		dyadic_order, time_aug, end_time, scalar_term, stream);
	const uint64_t values = batch_size * in.rows.stride();
	if (values == 0) return;
	if (in.rows.steps == 0 || degree == 0) {
		std::fill_n(out, values, static_cast<T>(0));
		if (scalar_term) for (uint64_t i = 0; i < values; i += in.rows.width()) out[i] = static_cast<T>(1);
		return;
	}
	dispatch_ew_lanes_<T>(batch_size, in.rows.size, n_jobs, [&]<class Tag>() {
		constexpr uint64_t L = hn::MaxLanes(Tag());
		const uint64_t stride = in.rows.stride();
		auto group = [&](T* group_out) {
			const uint64_t first = static_cast<uint64_t>(group_out - out) / stride;
			EwGroup_<Tag, T>(in, first, std::min(L, batch_size - first), false).forward(group_out);
		};
		multi_threaded_batch(group, (batch_size + L - 1) / L, n_jobs, make_batch(out, stride * L));
	});
}

template<std::floating_point T>
void ew_sig_backprop_(
	const T* path, const T* decay, const T* clock, T* path_out, T* decay_out, T* clock_out, const T* sig_derivs, const T* sig,
	uint64_t batch_size, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block_size, bool batch_decay, bool batch_clock,
	uint64_t dyadic_order, bool time_aug, T end_time, bool scalar_term, bool stream, int n_jobs
) {
	const auto in = make_ew_inputs_(path, decay, clock, dimension, length, degree, block_size, batch_decay, batch_clock,
		dyadic_order, time_aug, end_time, scalar_term, stream);
	std::fill_n(path_out, batch_size * length * dimension, static_cast<T>(0));
	std::fill_n(decay_out, (batch_decay ? batch_size : 1) * in.layout.decay_size(), static_cast<T>(0));
	if (clock != nullptr) std::fill_n(clock_out, (batch_clock ? batch_size : 1) * length, static_cast<T>(0));
	if (batch_size == 0 || in.rows.steps == 0 || degree == 0) return;

	EwGrads_<T> grads{ path_out, decay_out, clock_out, {} };
	dispatch_ew_lanes_<T>(batch_size, in.rows.size, n_jobs, [&]<class Tag>() {
		constexpr uint64_t L = hn::MaxLanes(Tag());
		const uint64_t stride = in.rows.stride();
		auto group = [&](const T* group_path) {
			const uint64_t first = static_cast<uint64_t>(group_path - path) / (length * dimension);
			EwGroup_<Tag, T>(in, first, std::min(L, batch_size - first), true)
				.backward(sig_derivs + first * stride, stream ? sig + first * stride : nullptr, grads);
		};
		multi_threaded_batch(group, (batch_size + L - 1) / L, n_jobs, make_batch(path, length * dimension * L));
	});
}

}  // namespace HWY_NAMESPACE
}  // namespace cpsig
HWY_AFTER_NAMESPACE();
#endif
