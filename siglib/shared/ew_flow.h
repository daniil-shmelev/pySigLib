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

#include "signature_rows.h"

#include <cstdint>
#include <stdexcept>
#include <string>

// The exponentially weighted signature (EWS) is the signature of the path Y with increments
//     dY_u = exp(-(clock_T - clock_u) A) dX_u,
// where the decay A is block diagonal. Each segment is split into `substeps` linear pieces of Y, and
// the state then follows
//     S <- (F S) * exp(W_1 dX) * ... * exp(W_M dX),
// where F = exp(-h A) acts on every tensor index, h is the change of the clock over the segment and
// W_m = exp(-(M - m) h A / M) phi(-h A / M) / M with phi(X) = int_0^1 exp(s X) ds.
//
// This header holds the layout of the tables (F, W_1, ..., W_M) and the algorithm that computes them
// and their adjoint, shared by the CPU and CUDA kernels. They provide the matrix operations.
struct EwLayout {
	uint64_t dimension;     // channels of the path seen by the signature
	uint64_t block;         // size of the diagonal blocks of the decay
	uint64_t substeps;      // linear pieces per segment
	uint64_t steps;         // segments per path
	uint64_t batch_tables;  // tables between two paths of a batch, 0 if they share a decay and a clock
	uint64_t step_tables;   // tables between two segments, 0 for a uniform clock
	uint64_t decay_stride;  // values between the decays of two paths, 0 if they share one
	uint64_t clock_stride;  // values between the clocks of two paths, 0 if they share one

	SIGNATURE_ROWS_FN uint64_t blocks() const { return dimension / block; }
	SIGNATURE_ROWS_FN uint64_t matrix() const { return block * block; }
	SIGNATURE_ROWS_FN uint64_t decay_size() const { return dimension * block; }

	// A table is [blocks, 1 + substeps, block, block], with F first and W_m at index m.
	SIGNATURE_ROWS_FN uint64_t table_size() const { return decay_size() * (1 + substeps); }
	SIGNATURE_ROWS_FN uint64_t table(uint64_t batch, uint64_t step) const { return batch * batch_tables + step * step_tables; }
	SIGNATURE_ROWS_FN uint64_t path_tables() const { return step_tables ? steps : 1; }
	SIGNATURE_ROWS_FN uint64_t table_path(uint64_t table) const { return batch_tables ? table / batch_tables : 0; }
	SIGNATURE_ROWS_FN uint64_t table_step(uint64_t table) const { return table % path_tables(); }
	// Distinct tables for `batch` paths.
	SIGNATURE_ROWS_FN uint64_t tables(uint64_t batch) const { return batch_tables ? batch * batch_tables : path_tables(); }

	static EwLayout make(
		uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block, uint64_t dyadic_order,
		bool time_aug, bool has_clock, bool batch_decay, bool batch_clock
	) {
		if (dimension == 0) throw std::invalid_argument("ew_sig received path of dimension 0");
		if (degree > 16) throw std::invalid_argument("ew_sig requires degree <= 16");
		const uint64_t channels = dimension + (time_aug ? 1 : 0);
		if (block == 0 || channels % block != 0)
			throw std::invalid_argument("ew_sig received decay blocks of size " + std::to_string(block) +
				" for " + std::to_string(channels) + " channels");
		if (dyadic_order > 16) throw std::invalid_argument("ew_sig requires dyadic_order <= 16");
		if (batch_clock && !has_clock) throw std::invalid_argument("ew_sig received batch_clock without a clock");
		const uint64_t steps = length > 1 ? length - 1 : 0;
		// The pieces only matter from degree 2 on: sum_m W_m = phi(-h A)
		const uint64_t substeps = degree == 1 ? 1 : uint64_t(1) << dyadic_order;
		return { channels, block, substeps, steps, batch_decay || batch_clock ? (has_clock ? steps : 1) : 0,
			has_clock ? 1u : 0u, batch_decay ? channels * block : 0, batch_clock ? length : 0 };
	}
};

namespace ew_flow {

// The Taylor degree for phi on matrices of norm at most 1/2, accurate to machine precision.
template<typename T>
constexpr int TAYLOR_DEGREE = sizeof(T) == 4 ? 7 : 13;
constexpr int MAX_DOUBLINGS = 64;

// Matrices of scratch space.
constexpr uint64_t FORWARD_SCRATCH = 4, BACKWARD_SCRATCH = 10;

// Ops provides, for row-major matrices of size() = block * block values that do not overlap:
//     mul(out, a, b)      out = a b
//     transpose(out, a)   out = a^T
//     norm(a)             the largest absolute row sum
//     each(f)             f(i) for i < size()
//     diagonal(f)         f(i) for the indices i < size() on the diagonal
// On CUDA a block of threads can share each operation, which then ends with a barrier.

// How often to halve a matrix to make its norm at most 1/2. Scales x accordingly.
template<typename T, typename Ops>
SIGNATURE_ROWS_FN int halve(const Ops& ops, T* x, T& shrink) {
	T norm = ops.norm(x);
	int count = 0;
	shrink = T(1);
	for (; norm > T(0.5) && count < MAX_DOUBLINGS; ++count) { norm *= T(0.5); shrink *= T(0.5); }
	const T scale = shrink;
	ops.each([&](uint64_t i) { x[i] *= scale; });
	return count;
}

// The coefficient of x^k in phi(x), 1 / (k + 1)!.
template<typename T>
SIGNATURE_ROWS_FN T taylor_coefficient(int k) {
	T value = T(1);
	for (int i = 2; i <= k + 1; ++i) value /= T(i);
	return value;
}

// Writes [F, W_1, ..., W_M] for one block of the decay.
template<typename T, typename Ops>
SIGNATURE_ROWS_FN void forward(const Ops& ops, const T* decay, T h, uint64_t substeps, T* table, T* scratch) {
	const uint64_t n = ops.size();
	T* const x = scratch;
	T* phi = x + n;
	T* e = phi + n;
	T* next = e + n;

	const T scale = -h / T(substeps);
	ops.each([&](uint64_t i) { x[i] = scale * decay[i]; });
	T shrink;
	const int count = halve(ops, x, shrink);

	T c = taylor_coefficient<T>(TAYLOR_DEGREE<T>);
	ops.each([&](uint64_t i) { phi[i] = T(0); });
	ops.diagonal([&](uint64_t i) { phi[i] = c; });
	for (int k = TAYLOR_DEGREE<T>; k-- > 0;) {
		ops.mul(next, x, phi);
		c = taylor_coefficient<T>(k);
		ops.diagonal([&](uint64_t i) { next[i] += c; });
		T* const last = phi; phi = next; next = last;
	}
	ops.mul(e, x, phi);
	ops.diagonal([&](uint64_t i) { e[i] += T(1); });
	for (int s = 0; s < count; ++s) {
		// phi(2x) = phi(x) (exp(x) + 1) / 2
		ops.mul(next, phi, e);
		ops.each([&](uint64_t i) { phi[i] = T(0.5) * (phi[i] + next[i]); });
		ops.mul(next, e, e);
		T* const last = e; e = next; next = last;
	}

	const T inverse = T(1) / T(substeps);
	T* const w = table + substeps * n;
	ops.each([&](uint64_t i) { w[i] = inverse * phi[i]; });
	for (uint64_t m = substeps; m-- > 1;) ops.mul(table + m * n, e, table + (m + 1) * n);
	for (uint64_t m = substeps; m > 1; m >>= 1) {
		ops.mul(next, e, e);
		T* const last = e; e = next; next = last;
	}
	ops.each([&](uint64_t i) { table[i] = e[i]; });
}

// Given the gradient of the table, which is overwritten, calls accumulate(i, value) with the gradient
// of the transpose of x = -h decay / substeps.
//
// The gradient of <G, f(x)> is the transpose of f'(x)[G^T], the derivative of f in direction G^T, so
// this needs no history of the intermediate matrices. All gradients below are transposed.
template<typename T, typename Ops, typename Accumulate>
SIGNATURE_ROWS_FN void backward(
	const Ops& ops, const T* decay, T h, uint64_t substeps, const T* table, T* table_grad, T* scratch, const Accumulate& accumulate
) {
	const uint64_t n = ops.size();
	T* const x = scratch;
	T* const x_grad = x + n;
	T* const direction = x_grad + n;
	T* phi = direction + n;
	T* dphi = phi + n;
	T* e = dphi + n;
	T* de = e + n;
	T* const buffer = de + n;
	T* next = buffer + n;
	T* dnext = next + n;

	const T scale = -h / T(substeps);
	ops.each([&](uint64_t i) { x[i] = scale * decay[i]; });

	// The gradients of phi(x) and e = exp(x) = 1 + x phi(x)
	const T* const w = table + substeps * n;
	ops.each([&](uint64_t i) { phi[i] = T(substeps) * w[i]; });
	ops.mul(e, x, phi);
	ops.diagonal([&](uint64_t i) { e[i] += T(1); });
	T* e_grad = de;
	ops.transpose(e_grad, table_grad);
	for (uint64_t power = substeps; power > 1; power >>= 1) {
		// From the gradient of e^power to that of e^(power / 2)
		ops.each([&](uint64_t i) { buffer[i] = e[i]; });
		for (uint64_t m = power >> 1; m > 1; m >>= 1) {
			ops.mul(next, buffer, buffer);
			ops.each([&](uint64_t i) { buffer[i] = next[i]; });
		}
		ops.mul(next, e_grad, buffer);
		ops.mul(dnext, buffer, e_grad);
		ops.each([&](uint64_t i) { e_grad[i] = next[i] + dnext[i]; });
	}
	ops.transpose(dphi, table_grad + n);
	for (uint64_t m = 1; m < substeps; ++m) {
		ops.mul(next, table + (m + 1) * n, dphi);
		ops.each([&](uint64_t i) { e_grad[i] += next[i]; });
		ops.mul(next, dphi, e);
		ops.transpose(dphi, table_grad + (m + 1) * n);
		ops.each([&](uint64_t i) { dphi[i] += next[i]; });
	}
	const T inverse = T(1) / T(substeps);
	ops.mul(x_grad, phi, e_grad);
	ops.mul(next, e_grad, x);
	ops.each([&](uint64_t i) { direction[i] = inverse * dphi[i] + next[i]; });

	// The derivative of phi in this direction
	T shrink;
	const int count = halve(ops, x, shrink);
	T c = taylor_coefficient<T>(TAYLOR_DEGREE<T>);
	ops.each([&](uint64_t i) { phi[i] = T(0); dphi[i] = T(0); direction[i] *= shrink; });
	ops.diagonal([&](uint64_t i) { phi[i] = c; });
	for (int k = TAYLOR_DEGREE<T>; k-- > 0;) {
		ops.mul(dnext, x, dphi);
		ops.mul(buffer, direction, phi);
		ops.mul(next, x, phi);
		c = taylor_coefficient<T>(k);
		ops.each([&](uint64_t i) { dnext[i] += buffer[i]; });
		ops.diagonal([&](uint64_t i) { next[i] += c; });
		T* last = phi; phi = next; next = last;
		last = dphi; dphi = dnext; dnext = last;
	}
	if (count > 0) {
		ops.mul(e, x, phi);
		ops.mul(de, x, dphi);
		ops.mul(buffer, direction, phi);
		ops.diagonal([&](uint64_t i) { e[i] += T(1); });
		ops.each([&](uint64_t i) { de[i] += buffer[i]; });
	}
	for (int s = 0; s < count; ++s) {
		ops.mul(next, dphi, e);
		ops.mul(buffer, phi, de);
		ops.each([&](uint64_t i) { dphi[i] = T(0.5) * (dphi[i] + next[i] + buffer[i]); });
		if (s + 1 == count) break;
		ops.mul(next, phi, e);
		ops.each([&](uint64_t i) { phi[i] = T(0.5) * (phi[i] + next[i]); });
		ops.mul(next, de, e);
		ops.mul(buffer, e, de);
		ops.each([&](uint64_t i) { de[i] = next[i] + buffer[i]; });
		ops.mul(next, e, e);
		T* const last = e; e = next; next = last;
	}
	ops.each([&](uint64_t i) { accumulate(i, x_grad[i] + dphi[i]); });
}

}  // namespace ew_flow
