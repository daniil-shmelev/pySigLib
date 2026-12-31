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

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

// Checks of the exponentially weighted signature, shared by the CPU and CUDA tests. Library<T> provides
// signature(path, batch, dimension, length, degree, stream), and the two functions below for host data.
namespace ew_checks {

template<typename T>
struct EwProblem {
	uint64_t batch, dimension, length, degree, block, dyadic_order = 2;
	bool batch_decay = false, batch_clock = false, stream = false, scalar_term = true;
	std::vector<T> path, decay, clock;

	uint64_t width() const {
		uint64_t size = 1, power = 1;
		for (uint64_t k = 0; k < degree; ++k) size += power *= dimension;
		return size - (scalar_term ? 0 : 1);
	}
	uint64_t values() const { return batch * (stream ? length - 1 : 1) * width(); }
};

template<typename T>
struct EwGradients {
	std::vector<T> path, decay, clock;
};

inline double noise(uint64_t i) { return std::sin(12.9898 * static_cast<double>(i + 1)) * 0.7; }

template<typename T>
EwProblem<T> make_problem(uint64_t batch, uint64_t dimension, uint64_t length, uint64_t degree, uint64_t block, bool batch_decay, bool batch_clock, bool stream) {
	EwProblem<T> p{ batch, dimension, length, degree, block, 2, batch_decay, batch_clock, stream };
	for (uint64_t i = 0; i < batch * length * dimension; ++i) p.path.push_back(static_cast<T>(noise(i)));
	for (uint64_t i = 0; i < (batch_decay ? batch : 1) * dimension * block; ++i) p.decay.push_back(static_cast<T>(1 + noise(i + 500)));
	for (uint64_t b = 0; b < (batch_clock ? batch : 1); ++b)
		for (uint64_t i = 0; i < length; ++i) p.clock.push_back(static_cast<T>(0.3 * static_cast<double>(i) + 0.1 * noise(i + 7 * b)));
	return p;
}

template<typename T>
void expect_near(const std::vector<T>& actual, const std::vector<T>& expected, double tolerance) {
	ASSERT_EQ(actual.size(), expected.size());
	for (size_t i = 0; i < actual.size(); ++i) ASSERT_NEAR(actual[i], expected[i], tolerance) << "at " << i;
}

// In one dimension the signature is the exponential of the discounted increment.
template<template<typename> class Library, typename T>
void check_one_dimension(double tolerance) {
	EwProblem<T> p{ 1, 1, 4, 3, 1 };
	p.path = { T(0), T(1), T(-0.5), T(2) };
	p.clock = { T(0), T(0.5), T(0.5), T(2) };
	p.decay = { T(0.8) };
	double level1 = 0;
	for (uint64_t i = 0; i < 3; ++i) {
		const double h = p.clock[i + 1] - p.clock[i], a = p.decay[0], dx = p.path[i + 1] - p.path[i];
		level1 += dx * std::exp(-a * (p.clock[3] - p.clock[i + 1])) * (h == 0 ? 1 : (1 - std::exp(-a * h)) / (a * h));
	}
	const std::vector<T> expected{ T(1), T(level1), T(level1 * level1 / 2), T(level1 * level1 * level1 / 6) };
	expect_near(Library<T>::ew_sig(p), expected, tolerance);
}

template<template<typename> class Library, typename T>
void check_zero_decay(double tolerance) {
	for (const uint64_t block : { 1, 3 })
		for (const bool stream : { false, true }) {
			auto p = make_problem<T>(5, 3, 6, 4, block, false, false, stream);
			std::fill(p.decay.begin(), p.decay.end(), T(0));
			expect_near(Library<T>::ew_sig(p), Library<T>::signature(p), tolerance);
		}
}

// A batch gives the same results as one call per path, and shared gradients are sums over the batch.
template<template<typename> class Library, typename T>
void check_batches(double tolerance) {
	const uint64_t batch = 9, d = 4, length = 5;
	for (const uint64_t block : { 1, 2, 4 })
		for (int flags = 0; flags < 8; ++flags) {
			const auto p = make_problem<T>(batch, d, length, 3, block, flags & 1, flags & 2, flags & 4);
			std::vector<T> derivs(p.values());
			for (size_t i = 0; i < derivs.size(); ++i) derivs[i] = static_cast<T>(noise(i));
			const auto sig = Library<T>::ew_sig(p);
			const auto grads = Library<T>::ew_sig_backprop(p, sig, derivs);

			std::vector<T> expected_sig;
			EwGradients<T> expected{ {}, std::vector<T>(p.decay.size()), std::vector<T>(p.clock.size()) };
			for (uint64_t b = 0; b < batch; ++b) {
				auto part = [b](const std::vector<T>& x, uint64_t count) {
					return std::vector<T>(x.begin() + b * count, x.begin() + (b + 1) * count);
				};
				const uint64_t decay_size = d * block, decay_at = p.batch_decay ? b * decay_size : 0, clock_at = p.batch_clock ? b * length : 0;
				EwProblem<T> single = p;
				single.batch = 1;
				single.batch_decay = single.batch_clock = false;
				single.path = part(p.path, length * d);
				single.decay = std::vector<T>(p.decay.begin() + decay_at, p.decay.begin() + decay_at + decay_size);
				single.clock = std::vector<T>(p.clock.begin() + clock_at, p.clock.begin() + clock_at + length);
				const auto own_sig = Library<T>::ew_sig(single);
				const auto own = Library<T>::ew_sig_backprop(single, own_sig, part(derivs, single.values()));
				expected_sig.insert(expected_sig.end(), own_sig.begin(), own_sig.end());
				expected.path.insert(expected.path.end(), own.path.begin(), own.path.end());
				for (uint64_t i = 0; i < decay_size; ++i) expected.decay[decay_at + i] += own.decay[i];
				for (uint64_t i = 0; i < length; ++i) expected.clock[clock_at + i] += own.clock[i];
			}
			expect_near(sig, expected_sig, tolerance);
			expect_near(grads.path, expected.path, tolerance);
			expect_near(grads.decay, expected.decay, tolerance);
			expect_near(grads.clock, expected.clock, tolerance);
		}
}

// The last signature alone, and its gradients, agree with those of all signatures for a path that the GPU splits.
template<template<typename> class Library>
void check_long_path(double tolerance) {
	for (const uint64_t block : { 1, 2, 4 })
		for (const uint64_t length : { 130, 300 }) {
			auto p = make_problem<double>(2, 4, length, 2, block, false, true, false);
			for (double& x : p.path) x *= 0.1;
			for (double& t : p.clock) t *= 5. / static_cast<double>(length);
			auto all = p;
			all.stream = true;
			std::vector<double> derivs(p.values()), all_derivs(all.values());
			const size_t width = derivs.size() / 2, stride = all_derivs.size() / 2;
			for (size_t i = 0; i < derivs.size(); ++i) all_derivs[(i / width + 1) * stride - width + i % width] = derivs[i] = noise(i);
			const auto sig = Library<double>::ew_sig(p), all_sig = Library<double>::ew_sig(all);
			std::vector<double> last;
			for (size_t b = 1; b <= 2; ++b) last.insert(last.end(), all_sig.begin() + b * stride - width, all_sig.begin() + b * stride);
			expect_near(last, sig, tolerance);
			const auto grads = Library<double>::ew_sig_backprop(p, sig, derivs), all_grads = Library<double>::ew_sig_backprop(all, all_sig, all_derivs);
			expect_near(all_grads.path, grads.path, tolerance);
			expect_near(all_grads.decay, grads.decay, tolerance);
			expect_near(all_grads.clock, grads.clock, tolerance);
		}
}

template<template<typename> class Library>
void check_finite_differences() {
	for (const uint64_t block : { 1, 2, 4 })
		for (const bool stream : { false, true }) {
			auto p = make_problem<double>(2, 4, 4, 3, block, false, true, stream);
			p.scalar_term = stream;
			std::vector<double> derivs(p.values());
			for (size_t i = 0; i < derivs.size(); ++i) derivs[i] = noise(i);
			const auto grads = Library<double>::ew_sig_backprop(p, Library<double>::ew_sig(p), derivs);
			auto check = [&](std::vector<double>& input, const std::vector<double>& grad) {
				ASSERT_EQ(input.size(), grad.size());
				for (size_t i = 0; i < input.size(); ++i) {
					const double eps = 1e-5, value = input[i];
					double loss[2] = { 0, 0 };
					for (int side = 0; side < 2; ++side) {
						input[i] = value + (side ? eps : -eps);
						const auto sig = Library<double>::ew_sig(p);
						for (size_t k = 0; k < sig.size(); ++k) loss[side] += sig[k] * derivs[k];
					}
					input[i] = value;
					ASSERT_NEAR(grad[i], (loss[1] - loss[0]) / (2 * eps), 1e-6);
				}
			};
			check(p.path, grads.path);
			check(p.decay, grads.decay);
			check(p.clock, grads.clock);
		}
}

}  // namespace ew_checks
