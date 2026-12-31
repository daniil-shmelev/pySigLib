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

#include "cu_test_helpers.h"
#include "../cpsig_unit_testing/ew_signature_checks.h"

using namespace ew_checks;

namespace {

template<typename T, typename F, typename D>
constexpr auto choose(F f, D d) {
	if constexpr (std::is_same_v<T, float>) return f;
	else return d;
}

template<typename T>
struct CudaLibrary {
	static std::vector<T> signature(const EwProblem<T>& p) {
		const DeviceBuffer<T> path(p.path);
		DeviceBuffer<T> out(p.values());
		EXPECT_EQ(0, (choose<T>(signature_cuda_f, signature_cuda_d)(path.data(), out.data(), p.batch, p.dimension, p.length, p.degree,
			false, false, T(1), p.scalar_term, nullptr, 0, 0, 0, 0, 0, p.stream)));
		return out.download();
	}

	static std::vector<T> ew_sig(const EwProblem<T>& p) {
		const DeviceBuffer<T> path(p.path), decay(p.decay), clock(p.clock);
		DeviceBuffer<T> out(p.values());
		EXPECT_EQ(0, (choose<T>(ew_sig_cuda_f, ew_sig_cuda_d)(path.data(), decay.data(), clock.data(), out.data(),
			p.batch, p.dimension, p.length, p.degree, p.block, p.batch_decay, p.batch_clock, p.dyadic_order,
			false, T(1), p.scalar_term, p.stream)));
		return out.download();
	}

	static EwGradients<T> ew_sig_backprop(const EwProblem<T>& p, const std::vector<T>& sig, const std::vector<T>& derivs) {
		const DeviceBuffer<T> path(p.path), decay(p.decay), clock(p.clock), device_sig(sig), device_derivs(derivs);
		DeviceBuffer<T> path_out(p.path.size()), decay_out(p.decay.size()), clock_out(p.clock.size());
		EXPECT_EQ(0, (choose<T>(ew_sig_backprop_cuda_f, ew_sig_backprop_cuda_d)(path.data(), decay.data(), clock.data(),
			path_out.data(), decay_out.data(), clock_out.data(), device_derivs.data(), device_sig.data(),
			p.batch, p.dimension, p.length, p.degree, p.block, p.batch_decay, p.batch_clock, p.dyadic_order,
			false, T(1), p.scalar_term, p.stream)));
		return { path_out.download(), decay_out.download(), clock_out.download() };
	}
};

}  // namespace

TEST(EwSignatureCudaTest, OneDimension) {
	check_one_dimension<CudaLibrary, float>(1e-5);
	check_one_dimension<CudaLibrary, double>(1e-12);
}

TEST(EwSignatureCudaTest, ZeroDecay) {
	check_zero_decay<CudaLibrary, float>(1e-4);
	check_zero_decay<CudaLibrary, double>(1e-12);
}

TEST(EwSignatureCudaTest, Batches) {
	check_batches<CudaLibrary, float>(1e-2);
	check_batches<CudaLibrary, double>(1e-10);
}

TEST(EwSignatureCudaTest, FiniteDifferences) { check_finite_differences<CudaLibrary>(); }

TEST(EwSignatureCudaTest, LongPath) { check_long_path<CudaLibrary>(1e-9); }

TEST(EwSignatureCudaTest, InvalidArguments) {
	double x[8] = {}, out[32];
	auto call = [&](uint64_t dimension, uint64_t degree, uint64_t block, bool batch_clock, uint64_t dyadic_order) {
		return ew_sig_cuda_d(x, x, nullptr, out, 1, dimension, 2, degree, block, false, batch_clock, dyadic_order);
	};
	EXPECT_NE(0, call(0, 2, 1, false, 2));
	EXPECT_NE(0, call(1, 17, 1, false, 2));
	EXPECT_NE(0, call(3, 2, 2, false, 2));
	EXPECT_NE(0, call(2, 2, 0, false, 2));
	EXPECT_NE(0, call(2, 2, 1, true, 2));
	EXPECT_NE(0, call(2, 2, 1, false, 17));
}
