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

#include "lasso/cp_lasso_acceleration.h"
#include <Eigen/Dense>

namespace siglasso {
bool solve_positive_definite(double* matrix, double* rhs, size_t n) {
    Eigen::Map<Eigen::MatrixXd> a(matrix, n, n);
    Eigen::Map<Eigen::VectorXd> x(rhs, n);
    Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> factor(a);
    if (factor.info() != Eigen::Success) return false;
    factor.solveInPlace(x);
    return x.allFinite();
}
} // namespace siglasso
