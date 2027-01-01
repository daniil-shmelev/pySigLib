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
#include "signature/cu_ew_signature_spans.cuh"

#include <bit>

// Kernels for a uniform clock and the smallest decay blocks: size 1 with degrees 2 to 4, and size 2 with degree 2.
//
// The path moves by W_1 dX, ..., W_M dX within a segment, so its signature is a polynomial in dX whose coefficients
// only depend on the table. A thread computes those for its words once. Then it takes a segment in one step
// however many substeps there are, and reads dX from the path.
//
// A cell holds the words of a thread and these coefficients. It provides
//     VALUES, each_value()     the state, by position in a signature
//     LETTERS, each_letter()   the part of dX that it needs, by channel
//     ENTRIES, each_entry()    the part of an entry F, W_1, ..., W_M of the table that it needs, by position in the table
//     step(s, x)               the state s after a segment with the increment x
//     pull(s, x, ...)          the gradients of step()
//     pull_table(...)          the gradients of the table from those of the coefficients
// The letters and entries belong to one of KEYS keys, which tell which other threads have the same ones.
namespace cuda_ew {

namespace {

// A tile of words of degree N for blocks of size 1. The values K = 0, ..., N - 1 of a word and its prefixes become
//     f_K s_K + x_K sum_A c_{A,K} d_{A-1} x_A ... x_{K-1}    with A = 0, ..., K and d_K = f_K s_K, d_{-1} = 1,
// where f_K is the product of F over the letters 0 to K, and c_{A,K} the value of exp(W_1) ... exp(W_M) for the
// letters A to K.
template<typename T, int N, int TC>
struct TileCell {
	static constexpr int VALUES = N - 1 + TC, LETTERS = VALUES, ENTRIES = VALUES, KEYS = N;
	// How many values have level K + 1
	template<int K>
	__device__ __forceinline__ static constexpr int width() { return K == N - 1 ? TC : 1; }

	struct Coefficients {
		T decay[VALUES];           // f
		T prefixes[N - 1][N - 1];  // c_{A,K} at [A, K - A]
		T words[TC][N];            // c_{A,N-1}

		template<int K, int A>
		__device__ __forceinline__ T& at(int i) {
			if constexpr (K == N - 1) return words[i][A];
			else return prefixes[A][K - A];
		}
	};

	TileWord<N, TC> w;
	Coefficients c;
	uint32_t substeps;

	__device__ __forceinline__ uint32_t key(int k) const { return w.key(k); }
	__device__ __forceinline__ static constexpr int letter_key(int i) { return TileWord<N, TC>::key_of(i); }
	__device__ __forceinline__ static constexpr int entry_key(int i) { return TileWord<N, TC>::key_of(i); }

	template<typename F>
	__device__ __forceinline__ void each_letter(const F& f) const { w.each_letter(f); }
	template<typename F>
	__device__ __forceinline__ void each_entry(uint32_t m, const F& f) const { w.each_letter([&](int i, uint32_t letter) { f(i, letter * (1 + substeps) + m); }); }

	__device__ __forceinline__ TileCell(uint64_t word, const T* table, const EwLayout& layout) :
		w(word, layout.dimension), c{}, substeps(static_cast<uint32_t>(layout.substeps))
	{
		T z[ENTRIES] = {}, product = T(1);
		each_entry(0, [&](int i, uint64_t at) { z[i] = table[at]; });
		static_for<N - 1>([&]<int K>() { c.decay[K] = product *= z[K]; });
		static_for<TC>([&]<int I>() { c.decay[N - 1 + I] = product * z[N - 1 + I]; });
		for (uint32_t m = 1; m <= substeps; ++m) {
			each_entry(m, [&](int i, uint64_t at) { z[i] = table[at]; });
			static_for<N - 1>([&]<int A>() {
				constexpr int LENGTH = N - 1 - A;
				const T h = cuda_horner::horner_chain_eval_<T, LENGTH, LENGTH + 1>(c.prefixes[A], z + A);
				static_for<TC>([&]<int I>() { c.words[I][A] = fma(h, z[N - 1 + I], c.words[I][A]); });
				cuda_horner::horner_prefix_step_<T, LENGTH>(c.prefixes[A], z + A);
			});
			static_for<TC>([&]<int I>() { c.words[I][N - 1] += z[N - 1 + I]; });
		}
	}

	// q_A = d_{A-1} x_A ... x_{K-1}
	template<int K>
	__device__ __forceinline__ static void products(const T* d, const T* x, T* q) {
		T tail = T(1);
		static_for<K>([&]<int R>() {
			constexpr int A = K - R;
			q[A] = d[A - 1] * tail;
			tail *= x[A - 1];
		});
		q[0] = tail;
	}

	// Adds the gradients of d and x from those of q.
	template<int K>
	__device__ __forceinline__ static void pull_products(const T* q_grad, const T* d, const T* x, T* d_grad, T* x_grad) {
		T head[K + 1];  // the gradient of x_J ... x_{K-1}
		head[0] = q_grad[0];
		static_for<K>([&]<int J>() { head[J + 1] = fma(head[J], x[J], q_grad[J + 1] * d[J]); });
		T tail = T(1);
		static_for<K>([&]<int R>() {
			constexpr int J = K - 1 - R;
			d_grad[J] = fma(q_grad[J + 1], tail, d_grad[J]);
			x_grad[J] = fma(head[J], tail, x_grad[J]);
			tail *= x[J];
		});
	}

	__device__ __forceinline__ void step(T* s, const T* x) {
		static_for<VALUES>([&]<int I>() { s[I] *= c.decay[I]; });
		static_for<N>([&]<int R>() {  // the longest words first, which need the old values of their prefixes
			constexpr int K = N - 1 - R;
			T q[K + 1];
			products<K>(s, x, q);
			static_for<width<K>()>([&]<int I>() {
				T sum = T(0);
				static_for<K + 1>([&]<int A>() { sum = fma(c.template at<K, A>(I), q[A], sum); });
				s[K + I] = fma(sum, x[K + I], s[K + I]);
			});
		});
	}

	// Replaces the gradient of the state after a segment by that of the state s before it. Adds the gradients of the
	// coefficients, and writes those of x.
	__device__ __forceinline__ void pull(const T* s, const T* x, T* grad, T* x_grad, Coefficients& c_grad) {
		T d[VALUES], d_grad[VALUES];
		static_for<VALUES>([&]<int I>() {
			d[I] = c.decay[I] * s[I];
			d_grad[I] = grad[I];
			x_grad[I] = T(0);
		});
		static_for<N>([&]<int K>() {
			T q[K + 1], q_grad[K + 1] = {};
			products<K>(d, x, q);
			static_for<width<K>()>([&]<int I>() {
				const T scaled = grad[K + I] * x[K + I];
				T sum = T(0);
				static_for<K + 1>([&]<int A>() {
					const T coefficient = c.template at<K, A>(I);
					T& coefficient_grad = c_grad.template at<K, A>(I);
					sum = fma(coefficient, q[A], sum);
					q_grad[A] = fma(coefficient, scaled, q_grad[A]);
					coefficient_grad = fma(scaled, q[A], coefficient_grad);
				});
				x_grad[K + I] = fma(grad[K + I], sum, x_grad[K + I]);
			});
			pull_products<K>(q_grad, d, x, d_grad, x_grad);
		});
		static_for<VALUES>([&]<int I>() {
			c_grad.decay[I] = fma(d_grad[I], s[I], c_grad.decay[I]);
			grad[I] = c.decay[I] * d_grad[I];
		});
	}

	// Calls add(gradients of entry m, m). This uses up the coefficients.
	template<typename F>
	__device__ __forceinline__ void pull_table(Coefficients& c_grad, const T* table, const F& add) {
		T z[ENTRIES] = {}, z_grad[ENTRIES], product_grad = T(0);
		each_entry(0, [&](int i, uint64_t at) { z[i] = table[at]; });
		static_for<TC>([&]<int I>() {
			z_grad[N - 1 + I] = c_grad.decay[N - 1 + I] * c.decay[N - 2];
			product_grad = fma(c_grad.decay[N - 1 + I], z[N - 1 + I], product_grad);
		});
		static_for<N - 1>([&]<int R>() {
			constexpr int K = N - 2 - R;
			product_grad += c_grad.decay[K];
			if constexpr (K > 0) z_grad[K] = product_grad * c.decay[K - 1];
			else z_grad[K] = product_grad;
			product_grad *= z[K];
		});
		add(z_grad, 0);
		for (uint32_t m = substeps; m > 0; --m) {
			each_entry(m, [&](int i, uint64_t at) { z[i] = table[at]; });
			static_for<N - 1>([&]<int I>() { z_grad[I] = T(0); });
			static_for<TC>([&]<int I>() { z_grad[N - 1 + I] = c_grad.words[I][N - 1]; });
			static_for<N - 1>([&]<int A>() {
				constexpr int LENGTH = N - 1 - A;
				T* const s = c.prefixes[A], * const s_grad = c_grad.prefixes[A];
				cuda_horner::horner_prefix_step_<T, LENGTH, true>(s, z + A);
				T step_grad[LENGTH], h_grad = T(0);
				cuda_horner::horner_prefix_pullback_<T, LENGTH>(s, z + A, s_grad, step_grad);
				static_for<LENGTH>([&]<int K>() { z_grad[A + K] += step_grad[K]; });
				static_for<TC>([&]<int I>() { h_grad = fma(c_grad.words[I][A], z[N - 1 + I], h_grad); });
				const T h = horner_chain_pullback_<T, LENGTH, LENGTH + 1>(s, z + A, h_grad, s_grad, z_grad + A);
				static_for<TC>([&]<int I>() { z_grad[N - 1 + I] = fma(c_grad.words[I][A], h, z_grad[N - 1 + I]); });
			});
			add(z_grad, m);
		}
	}
};

// A word of two blocks of size 2. Its state becomes
//     (F_0 s_1 + P_0 x_0,  F_0 s_2 F_1^T + (F_0 s_1) (P_1 x_1)^T + C (x_0 x_1^T))
// for the increments x_0 and x_1 of the two blocks. Here P = sum_m W_m, and C = sum_m (W_1 + ... + W_{m-1} + W_m / 2) x W_m.
template<typename T>
struct PairCell {
	static constexpr int VALUES = 6, LETTERS = 4, ENTRIES = 8, KEYS = 2;

	struct Coefficients {
		T decay[8];   // F_0, F_1
		T linear[8];  // P_0, P_1
		T mixed[16];  // C
	};

	using Ops = WordOps<T, 2, 2>;
	BlockWord<2, 2> w;
	Coefficients c;
	uint32_t substeps;

	__device__ __forceinline__ uint32_t key(int k) const { return w.letters[k]; }
	__device__ __forceinline__ static constexpr int letter_key(int i) { return i / 2; }
	__device__ __forceinline__ static constexpr int entry_key(int i) { return i / 4; }

	// The index in C of two entries of the matrices W_m for the two blocks
	__device__ __forceinline__ static constexpr int mixed(int i, int j) { return ((i >> 1) * 2 + (j >> 1)) * 4 + (i & 1) * 2 + (j & 1); }

	template<typename F>
	__device__ __forceinline__ void each_letter(const F& f) const { static_for<LETTERS>([&]<int I>() { f(I, w.letters[I / 2] * 2 + I % 2); }); }

	template<typename F>
	__device__ __forceinline__ void each_entry(uint32_t m, const F& f) const {
		static_for<ENTRIES>([&]<int I>() { f(I, (w.letters[I / 4] * (1 + substeps) + m) * 4 + I % 4); });
	}

	__device__ __forceinline__ PairCell(uint64_t word, const T* table, const EwLayout& layout) :
		w(word, layout), c{}, substeps(static_cast<uint32_t>(layout.substeps))
	{
		each_entry(0, [&](int i, uint64_t at) { c.decay[i] = table[at]; });
		for (uint32_t m = 1; m <= substeps; ++m) {
			T z[ENTRIES];
			each_entry(m, [&](int i, uint64_t at) { z[i] = table[at]; });
			static_for<16>([&]<int V>() {
				constexpr int I = V / 4, J = V % 4;
				c.mixed[mixed(I, J)] = fma(fma(T(0.5), z[I], c.linear[I]), z[4 + J], c.mixed[mixed(I, J)]);
			});
			static_for<ENTRIES>([&]<int I>() { c.linear[I] += z[I]; });
		}
	}

	__device__ __forceinline__ void step(T* s, const T* x) {
		T u[4] = {}, xx[4] = {};
		add_product<2>(u, c.linear, x);
		add_product<2>(u + 2, c.linear + 4, x + 2);
		add_outer<2>(xx, x, x + 2);
		Ops{ w }.template apply_decay<false>(s, c.decay);
		add_outer<2>(s + 2, s, u + 2);
		add_product<4>(s + 2, c.mixed, xx);
		s[0] += u[0];
		s[1] += u[1];
	}

	__device__ __forceinline__ void pull(const T* s, const T* x, T* grad, T* x_grad, Coefficients& c_grad) {
		T d[2] = {}, u[2] = {}, u_grad[2] = {}, xx[4] = {}, xx_grad[4] = {};
		add_product<2>(d, c.decay, s);
		add_product<2>(u, c.linear + 4, x + 2);
		add_outer<2>(xx, x, x + 2);
		static_for<LETTERS>([&]<int I>() { x_grad[I] = T(0); });

		add_outer<2>(c_grad.linear, grad, x);
		add_product<2, true>(x_grad, c.linear, grad);
		add_product<2, true>(u_grad, grad + 2, d);
		add_outer<2>(c_grad.linear + 4, u_grad, x + 2);
		add_product<2, true>(x_grad + 2, c.linear + 4, u_grad);
		add_outer<4>(c_grad.mixed, grad + 2, xx);
		add_product<4, true>(xx_grad, c.mixed, grad + 2);
		add_product<2>(x_grad, xx_grad, x + 2);
		add_product<2, true>(x_grad + 2, xx_grad, x);

		add_product<2>(grad, grad + 2, u);
		Ops{ w }.pull_decay(s, c.decay, grad, c_grad.decay);
	}

	template<typename F>
	__device__ __forceinline__ void pull_table(Coefficients& c_grad, const T* table, const F& add) {
		add(c_grad.decay, 0);
		for (uint32_t m = substeps; m > 0; --m) {
			T z[ENTRIES], z_grad[ENTRIES], half_grad[4] = {};
			each_entry(m, [&](int i, uint64_t at) { z[i] = table[at]; });
			static_for<4>([&]<int I>() { c.linear[I] -= z[I]; });
			static_for<ENTRIES>([&]<int I>() { z_grad[I] = c_grad.linear[I]; });
			static_for<16>([&]<int V>() {
				constexpr int I = V / 4, J = V % 4;
				const T g = c_grad.mixed[mixed(I, J)];
				z_grad[4 + J] = fma(g, fma(T(0.5), z[I], c.linear[I]), z_grad[4 + J]);
				half_grad[I] = fma(g, z[4 + J], half_grad[I]);
			});
			static_for<4>([&]<int I>() {
				z_grad[I] = fma(T(0.5), half_grad[I], z_grad[I]);
				c_grad.linear[I] += half_grad[I];
			});
			add(z_grad, m);
		}
	}
};

// The threads of a span have `stride` consecutive indices, and a CUDA block has all those of some spans or a part of one.
struct Teams {
	uint64_t cells, stride;  // per span
	uint32_t chunk;  // the segments of a span that are in shared memory at a time
};

// A thread and the team of threads in its CUDA block that take the same span. Without a cell it has the first one.
struct TeamThread {
	uint64_t task, cell;
	bool exists, active;  // whether there is a span, and a cell
	uint32_t size, member, team;

	__device__ __forceinline__ TeamThread(const Teams& teams, const Spans& spans, uint64_t first) {
		const uint64_t index = thread_index(first * blockDim.x), span = index / teams.stride;
		exists = span < spans.tasks();
		active = exists && index % teams.stride < teams.cells;
		task = exists ? span : 0;
		cell = active ? index % teams.stride : 0;
		size = static_cast<uint32_t>(min(teams.stride, static_cast<uint64_t>(blockDim.x)));
		member = threadIdx.x % size;
		team = threadIdx.x / size;
	}

	// Splits the calls f(0), ..., f(count - 1) between the threads of the team.
	template<typename F>
	__device__ __forceinline__ void share(uint32_t count, const F& f) const {
		for (uint32_t i = member; i < count; i += size) f(i);
	}

	// Loads the increments of `count` segments, with the last one in place of those past the end of the path.
	template<typename T>
	__device__ __forceinline__ void load(T* increments, const EwInputs<T>& in, uint64_t path, uint64_t begin, uint32_t count) const {
		const uint32_t dim = static_cast<uint32_t>(in.layout.dimension);
		share(count * dim, [&](uint32_t i) { increments[i] = in.increment(path, min(begin + i / dim, in.layout.steps - 1), i % dim); });
	}
};

// Computes the states of the spans from the `starts` before them, or from empty ones if that is null. Writes the rows of
// the output, or if that is null the states after the spans to `ends`.
template<typename T, class Cell>
__global__ __launch_bounds__(128) void ew_fast_forward_ker(
	EwInputs<T> in, Spans spans, const T* __restrict__ tables, SigRows<const T> starts, SigRows<T> ends, T* __restrict__ out,
	uint64_t offset, Teams teams, uint64_t first
) {
	extern __shared__ double shared[];  // the increments of a chunk of segments, for each span
	const EwLayout& layout = in.layout;
	const SignatureRows& rows = in.rows;
	const TeamThread thread(teams, spans, first);
	const uint64_t task = thread.task, batch = spans.path(task), begin = spans.begin(task);
	const uint32_t dim = static_cast<uint32_t>(layout.dimension);
	T* const increments = reinterpret_cast<T*>(shared) + thread.team * teams.chunk * dim;
	Cell cell(thread.cell, table_block(tables, layout, layout.table(batch, 0), 0), layout);
	T s[Cell::VALUES] = {}, x[Cell::LETTERS] = {};
	if (starts.data != nullptr) cell.w.each_value([&](uint32_t i, uint64_t position) { s[i] = starts.at(task, 0)[position - 1]; });
	for (uint64_t done = 0; done < spans.steps; done += teams.chunk) {
		const uint32_t count = static_cast<uint32_t>(min(static_cast<uint64_t>(teams.chunk), spans.steps - done));
		__syncthreads();
		thread.load(increments, in, offset + batch, begin + done, count);
		__syncthreads();
		if (!thread.active) continue;
		for (uint32_t k = 0; k < count && begin + done + k < layout.steps; ++k) {
			const uint64_t step = begin + done + k;
			cell.each_letter([&](int i, uint32_t letter) { x[i] = increments[k * dim + letter]; });
			cell.step(s, x);
			if (out == nullptr || !rows.keeps(step)) continue;
			T* const row = out + batch * rows.stride() + rows.offset(step) - rows.skip;
			cell.w.each_owned([&](uint32_t i, uint64_t position) { row[position] = s[i]; });
			if (rows.skip == 0 && thread.cell == 0) row[0] = T(1);
		}
	}
	if (thread.active && out == nullptr) cell.w.each_owned([&](uint32_t i, uint64_t position) { ends.at(task, 0)[position - 1] = s[i]; });
}

// The gradients of the path and the tables if Final, given those of the states after the spans from outside of them, or
// null for a single span. Otherwise only the gradients of the states before the spans from the rows in them.
//
// The sums over a warp need all lanes to take the same steps. So threads without a cell take the first one with a zero
// gradient, and the last spans go through the last segment again in place of those past the end of the path.
template<typename T, class Cell, bool Final>
__global__ __launch_bounds__(128, sizeof(T) == 4 ? 4 : 2) void ew_fast_backward_ker(
	EwInputs<T> in, Spans spans, const T* __restrict__ tables, const T* __restrict__ sig, const T* __restrict__ derivs,
	SigRows<const T> end_grads, SigRows<T> start_grads, T* __restrict__ path_out, T* __restrict__ table_grads,
	uint64_t offset, Teams teams, uint64_t first
) {
	extern __shared__ double shared[];  // the increments of a chunk of segments and their gradients, for each span
	const EwLayout& layout = in.layout;
	const SignatureRows& rows = in.rows;
	const TeamThread thread(teams, spans, first);
	const bool active = thread.active;
	const uint64_t task = thread.task, batch = spans.path(task), begin = spans.begin(task), path = offset + batch;
	const uint32_t dim = static_cast<uint32_t>(layout.dimension), chunk = teams.chunk;
	T* const increments = reinterpret_cast<T*>(shared) + thread.team * (Final ? 2 : 1) * chunk * dim;
	T* const increment_grads = increments + chunk * dim;

	const uint64_t table = layout.table(batch, 0);
	const T* const entries = table_block(tables, layout, table, 0);
	Cell cell(thread.cell, entries, layout);
	typename Cell::Coefficients c_grad{};
	T grad[Cell::VALUES] = {};
	if (active && end_grads.data != nullptr) cell.w.each_owned([&](uint32_t i, uint64_t position) { grad[i] = end_grads.at(task, 0)[position - 1]; });
	sig += batch * rows.stride();
	derivs += batch * rows.stride();
	path_out += path * in.input.stride;

	WarpSums<Cell::KEYS> sums;
	if constexpr (Final) sums.init([&](int k) { return thread.team * dim + cell.key(k); });

	for (uint64_t rest = spans.steps; rest > 0;) {
		const uint32_t count = static_cast<uint32_t>(min(static_cast<uint64_t>(chunk), rest));
		rest -= count;
		thread.load(increments, in, path, begin + rest, count);
		if constexpr (Final) thread.share(count * dim, [&](uint32_t i) { increment_grads[i] = T(0); });
		__syncthreads();
		for (uint32_t k = count; k-- > 0;) {
			const uint64_t segment = begin + rest + k, step = min(segment, layout.steps - 1);
			T s[Cell::VALUES] = {}, x[Cell::LETTERS] = {}, x_grad[Cell::LETTERS];
			if (active && segment == step) {
				const T* const row = derivs + rows.offset(step) - rows.skip;
				cell.w.each_owned([&](uint32_t i, uint64_t position) { grad[i] += row[position]; });
			}
			if (Final && step > 0) {
				const T* const row = sig + rows.offset(step - 1) - rows.skip;
				cell.w.each_value([&](uint32_t i, uint64_t position) { s[i] = row[position]; });
			}
			cell.each_letter([&](int i, uint32_t letter) { x[i] = increments[k * dim + letter]; });
			cell.pull(s, x, grad, x_grad, c_grad);
			if constexpr (Final) {
				sums.template reduce<Cell::LETTERS>(x_grad, [](int i) { return Cell::letter_key(i); });
				cell.each_letter([&](int i, uint32_t letter) {
					if (sums.sums[Cell::letter_key(i)].last) myAtomicAdd(increment_grads + k * dim + letter, x_grad[i]);
				});
			}
		}
		__syncthreads();
		if constexpr (Final) {
			thread.share(count * dim, [&](uint32_t i) {
				if (!thread.exists || i % dim >= in.input.dimension) return;
				T* const point = path_out + min(begin + rest + i / dim, layout.steps - 1) * in.input.dimension + i % dim;
				myAtomicAdd(point + in.input.dimension, increment_grads[i]);
				myAtomicAdd(point, -increment_grads[i]);
			});
			__syncthreads();
		}
	}

	if constexpr (Final) {
		T* const entry_grads = table_block(table_grads, layout, table, 0);
		cell.pull_table(c_grad, entries, [&](T* values, uint32_t m) {
			sums.template reduce<Cell::ENTRIES>(values, [](int i) { return Cell::entry_key(i); });
			cell.each_entry(m, [&](int i, uint64_t at) { if (sums.sums[Cell::entry_key(i)].last) myAtomicAdd(entry_grads + at, values[i]); });
		});
	}
	else if (active) cell.w.each_value([&](uint32_t i, uint64_t position) { myAtomicAdd(start_grads.at(task, 0) + position - 1, grad[i]); });
}

// Calls run<Cell>(cells per span).
template<typename T, typename Run>
void dispatch_cell(const EwInputs<T>& in, const Run& run) {
	const uint64_t dim = in.layout.dimension;
	if (in.layout.block == 2) return run.template operator()<PairCell<T>>(in.layout.blocks() * in.layout.blocks());
	const int tile = tile_width(dim, in.degree);
	const uint64_t cells = tile_count(dim, in.degree, tile);
	auto with_degree = [&]<int N>() {
		if (tile == 4) run.template operator()<TileCell<T, N, 4>>(cells);
		else if (tile == 2) run.template operator()<TileCell<T, N, 2>>(cells);
		else run.template operator()<TileCell<T, N, 1>>(cells);
	};
	if (in.degree == 2) with_degree.template operator()<2>();
	else if (in.degree == 3) with_degree.template operator()<3>();
	else with_degree.template operator()<4>();
}

// Calls launch<Cell>(first CUDA block, CUDA blocks, threads, bytes of shared memory, teams) with `arrays` arrays of increments.
template<typename T, typename Launch>
void launch_cells(const EwInputs<T>& in, const Spans& spans, int arrays, const Launch& launch) {
	dispatch_cell(in, [&]<class Cell>(uint64_t cells) {
		const unsigned int threads = static_cast<unsigned int>(std::clamp<uint64_t>((cells + 31) / 32 * 32, 32, 128));
		// A warp can take several small spans.
		const uint64_t stride = cells < 32 ? std::bit_ceil(cells) : (cells + threads - 1) / threads * threads;
		const size_t segment = std::max<size_t>(threads / stride, 1) * arrays * in.layout.dimension * sizeof(T);
		const Teams teams{ cells, stride, static_cast<uint32_t>(std::clamp<size_t>(FAST_CHUNK_BYTES / segment, 1, 32)) };
		launch_blocks((checked_cuda_size_mul(spans.tasks(), stride, "CUDA ew_sig") + threads - 1) / threads, [&](uint64_t first, unsigned int grid) {
			launch.template operator()<Cell>(first, grid, threads, teams.chunk * segment, teams);
		});
	});
}

}  // namespace

template<typename T>
void run_fast(const EwInputs<T>& in, const Spans& spans, const T* tables, const T* starts, T* ends, T* out, uint64_t offset, cudaStream_t stream) {
	const uint64_t width = in.rows.size - 1;
	launch_cells(in, spans, 1, [&]<class Cell>(uint64_t first, unsigned int grid, unsigned int threads, size_t bytes, const Teams& teams) {
		ew_fast_forward_ker<T, Cell><<<grid, threads, bytes, stream>>>(in, spans, tables, one_row(starts, width, spans.tasks()),
			one_row(ends, width, spans.tasks()), out, offset, teams, first);
	});
}

template<typename T, bool Final>
void pull_fast(
	const EwInputs<T>& in, const Spans& spans, const T* tables, const T* sig, const T* derivs, const T* end_grads, T* start_grads,
	T* path_out, T* table_grads, uint64_t offset, cudaStream_t stream
) {
	const uint64_t width = in.rows.size - 1;
	launch_cells(in, spans, Final ? 2 : 1, [&]<class Cell>(uint64_t first, unsigned int grid, unsigned int threads, size_t bytes, const Teams& teams) {
		ew_fast_backward_ker<T, Cell, Final><<<grid, threads, bytes, stream>>>(in, spans, tables, sig, derivs,
			one_row(end_grads, width, spans.tasks()), one_row(start_grads, width, spans.tasks()), path_out, table_grads, offset, teams, first);
	});
}

#define INSTANTIATE_EW_FAST(T) \
	template void run_fast(const EwInputs<T>&, const Spans&, const T*, const T*, T*, T*, uint64_t, cudaStream_t); \
	template void pull_fast<T, false>(const EwInputs<T>&, const Spans&, const T*, const T*, const T*, const T*, T*, T*, T*, uint64_t, cudaStream_t); \
	template void pull_fast<T, true>(const EwInputs<T>&, const Spans&, const T*, const T*, const T*, const T*, T*, T*, T*, uint64_t, cudaStream_t);
INSTANTIATE_EW_FAST(float)
INSTANTIATE_EW_FAST(double)
#undef INSTANTIATE_EW_FAST

}  // namespace cuda_ew
