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

#include "cp_test_helpers.h"
#include "ew_signature_checks.h"

using namespace ew_checks;

namespace {

template<typename T, typename F, typename D>
constexpr auto choose(F f, D d) {
	if constexpr (std::is_same_v<T, float>) return f;
	else return d;
}

template<typename T>
struct CpuLibrary {
	static std::vector<T> signature(const EwProblem<T>& p) {
		std::vector<T> out(p.values());
		EXPECT_EQ(0, (choose<T>(signature_f, signature_d)(p.path.data(), out.data(), p.batch, p.dimension, p.length, p.degree,
			false, false, T(1), p.scalar_term, 1, nullptr, 0, 0, 0, 0, 0, p.stream)));
		return out;
	}

	static std::vector<T> ew_sig(const EwProblem<T>& p) {
		std::vector<T> out(p.values());
		EXPECT_EQ(0, (choose<T>(ew_sig_f, ew_sig_d)(p.path.data(), p.decay.data(), p.clock.data(), out.data(),
			p.batch, p.dimension, p.length, p.degree, p.block, p.batch_decay, p.batch_clock, p.dyadic_order,
			false, T(1), p.scalar_term, p.stream, 2)));
		return out;
	}

	static EwGradients<T> ew_sig_backprop(const EwProblem<T>& p, const std::vector<T>& sig, const std::vector<T>& derivs) {
		EwGradients<T> out{ std::vector<T>(p.path.size()), std::vector<T>(p.decay.size()), std::vector<T>(p.clock.size()) };
		EXPECT_EQ(0, (choose<T>(ew_sig_backprop_f, ew_sig_backprop_d)(p.path.data(), p.decay.data(), p.clock.data(),
			out.path.data(), out.decay.data(), out.clock.data(), derivs.data(), sig.data(),
			p.batch, p.dimension, p.length, p.degree, p.block, p.batch_decay, p.batch_clock, p.dyadic_order,
			false, T(1), p.scalar_term, p.stream, 2)));
		return out;
	}
};

}  // namespace

TEST(EwSignatureTest, OneDimension) {
	check_one_dimension<CpuLibrary, float>(1e-5);
	check_one_dimension<CpuLibrary, double>(1e-12);
}

TEST(EwSignatureTest, ZeroDecay) {
	check_zero_decay<CpuLibrary, float>(1e-4);
	check_zero_decay<CpuLibrary, double>(1e-12);
}

TEST(EwSignatureTest, Batches) {
	check_batches<CpuLibrary, float>(1e-2);
	check_batches<CpuLibrary, double>(1e-10);
}

TEST(EwSignatureTest, FiniteDifferences) { check_finite_differences<CpuLibrary>(); }

TEST(EwSignatureTest, LongPath) { check_long_path<CpuLibrary>(1e-9); }

TEST(EwSignatureTest, InvalidArguments) {
	double x[8] = {}, out[32];
	auto call = [&](uint64_t dimension, uint64_t degree, uint64_t block, bool batch_clock, uint64_t dyadic_order) {
		return ew_sig_d(x, x, nullptr, out, 1, dimension, 2, degree, block, false, batch_clock, dyadic_order);
	};
	EXPECT_NE(0, call(0, 2, 1, false, 2));
	EXPECT_NE(0, call(1, 17, 1, false, 2));
	EXPECT_NE(0, call(3, 2, 2, false, 2));
	EXPECT_NE(0, call(2, 2, 0, false, 2));
	EXPECT_NE(0, call(2, 2, 1, true, 2));
	EXPECT_NE(0, call(2, 2, 1, false, 17));
}
