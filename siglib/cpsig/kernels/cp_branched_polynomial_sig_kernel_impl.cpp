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

#include "common/cppch.h"
#include "common/cp_simd_config.h"
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "kernels/cp_branched_polynomial_sig_kernel_impl.cpp"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "common/multithreading.h"
#include "kernels/cp_branched_polynomial_paths.h"

HWY_BEFORE_NAMESPACE();
namespace cpsig {
namespace HWY_NAMESPACE {

// Accumulate in double even for float inputs: each vertex is reused by all
// subsequent cells. Stored states retain the caller's dtype.
template<class Input, class T>
void poly_pair(Input input, T* out, T* state, const BranchedPolyDims& d,
                bool grid, double* row) {
    const bool transpose = d.rows < d.cols;
    const uint64_t rows = transpose ? d.cols : d.rows;
    const uint64_t cols = transpose ? d.rows : d.cols;
    double* rbf = row+cols;
    auto similarity = [&](uint64_t i, uint64_t j) {
        return transpose ? input.similarity(j,i) : input.similarity(i,j);
    };
    if constexpr (Input::rbf)
        for (uint64_t j = 0; j < cols; ++j) rbf[j] = similarity(0,j);
    std::fill_n(row, cols, 1.);
    auto index = [&](uint64_t i, uint64_t j) {
        return transpose ? j*d.cols+i : i*d.cols+j;
    };
    if (state) {
        for (uint64_t i = 0; i < d.rows; ++i) state[i*d.cols] = T(1);
        for (uint64_t j = 0; j < d.cols; ++j) state[j] = T(1);
    }
    if (out && grid) {
        for (uint64_t i = 0; i < d.rows; ++i) out[i*d.cols] = T(1);
        for (uint64_t j = 0; j < d.cols; ++j) out[j] = T(1);
    }
    for (uint64_t i = 1; i < rows; ++i) {
        double a = 1., previous = 0.;
        if constexpr (Input::rbf) {
            previous = rbf[0];
            rbf[0] = similarity(i,0);
        }
        for (uint64_t j = 1; j < cols; ++j) {
            const double c = row[j];
            double delta;
            if constexpr (Input::rbf) {
                const double value = similarity(i,j);
                delta = (value-rbf[j]) - (rbf[j-1]-previous);
                previous = rbf[j];
                rbf[j] = value;
            } else {
                delta = transpose ? input.increment(j,i,d.cols) : input.increment(i,j,d.cols);
            }
            if (!std::isfinite(delta)) branched_poly_check_status(1);
            row[j] = std::fma(row[j-1], c, -.5*input.factor()*delta)/a;
            if (!(row[j] > 0.) || !std::isfinite(row[j])) branched_poly_check_status(4);
            if (state) state[index(i,j)] = T(row[j]);
            if (out && grid) {
                out[index(i,j)] = T(1./row[j]/row[j]);
                if (!std::isfinite(out[index(i,j)])) branched_poly_check_status(8);
            }
            a = c;
        }
    }
    if (out && !grid) {
        out[0] = T(1./row[cols-1]/row[cols-1]);
        if (!std::isfinite(out[0])) branched_poly_check_status(8);
    }
}

template<class Input, class T>
void poly_forward(Input input, T* out, T* state, uint64_t batch,
                   const BranchedPolyDims& d, bool grid, int jobs) {
    if (!jobs) throw std::invalid_argument("n_jobs cannot be 0");
    if (!batch) return;
    if (!out || (d.cells && !input.x)) throw std::invalid_argument("null branched polynomial kernel buffer");
    auto worker = [&](uint64_t begin, uint64_t end) {
        std::vector<double> row((Input::rbf ? 2 : 1)*std::min(d.rows,d.cols));
        for (uint64_t b = begin; b < end; ++b)
            poly_pair(input.pair(b,d), out+b*d.output, state ? state+b*d.vertices : nullptr,
                       d, grid, row.data());
    };
    if (jobs == 1 || batch == 1) worker(0, batch);
    else spawn_batch_threads(batch, jobs, worker);
}

template<class Input, class T>
void poly_backward(Input input, const T* derivs, const T* state, T* grad, T* dx, T* dy,
                    uint64_t batch, const BranchedPolyDims& d, bool grid, int jobs) {
    if (!jobs) throw std::invalid_argument("n_jobs cannot be 0");
    if (!batch || (!Input::paths && !d.cells)) return;
    if (!input.x || !derivs || (Input::paths ? !dx && !dy : !grad))
        throw std::invalid_argument("null branched polynomial kernel backward buffer");
    auto worker = [&](uint64_t begin, uint64_t end) {
        std::vector<T> recomputed(state ? 0 : d.vertices);
        const uint64_t width = (Input::rbf ? 2 : 1)*std::min(d.rows,d.cols);
        std::vector<double> row(state ? d.cols : std::max(d.cols, width));
        for (uint64_t b = begin; b < end; ++b) {
            const auto pair = input.pair(b,d);
            T* gx = dx ? dx+b*d.rows*input.dim : nullptr;
            T* gy = dy ? dy+b*d.cols*input.dim : nullptr;
            if (gx) std::fill_n(gx, d.rows*input.dim, T(0));
            if (gy) std::fill_n(gy, d.cols*input.dim, T(0));
            if (pair.pullback) *pair.pullback = T(0);
            if (!d.cells) continue;
            double pull = 0.;
            const T* w = state ? state+b*d.vertices : recomputed.data();
            if (!state)
                poly_pair(pair, static_cast<T*>(nullptr), recomputed.data(), d, false, row.data());
            for (uint64_t j = 0; j < d.cols; ++j)
                if (w[j] != T(1)) branched_poly_check_status(16);
            const T* seed = derivs+b*d.output;
            // Include the two leading boundaries for the path chain rule.
            constexpr uint64_t first = Input::paths ? 0 : 1;
            std::fill_n(row.data(), d.cols, 0.);
            for (uint64_t i = d.rows; i-- > first;) {
                if (w[i*d.cols] != T(1)) branched_poly_check_status(16);
                double right = 0., diagonal = 0.;
                for (uint64_t j = d.cols; j-- > first;) {
                    const uint64_t k = i*d.cols+j;
                    if (!(w[k] > 0) || !std::isfinite(w[k])) branched_poly_check_status(16);
                    const double v = grid ? seed[k] : (k == d.vertices-1 ? seed[0] : 0.);
                    const double down = row[j];
                    const double g = i && j ? branched_poly_gradient(
                        w, v, down, right, diagonal, i, j, d.rows, d.cols) : 0.;
                    if constexpr (Input::paths)
                        pull += pair.accumulate(gx, gy, i, j, g, down, right, diagonal);
                    else
                        grad[b*d.cells+(i-1)*(d.cols-1)+j-1] = T(g);
                    diagonal = down;
                    row[j] = right = g;
                }
            }
            if (pair.pullback) *pair.pullback = T(pull);
        }
    };
    if (jobs == 1 || batch == 1) worker(0, batch);
    else spawn_batch_threads(batch, jobs, worker);
}

template<std::floating_point T>
void branched_sig_kernel_polynomial_(const T* gram, T* out, T* state, uint64_t batch, uint64_t dim,
                                uint64_t l1, uint64_t l2, bool grid, int jobs) {
    const BranchedPolyDims d(l1, l2, grid, batch, dim);
    poly_forward(PolyInput<T, PolySource::Gram>{gram}, out, state, batch, d, grid, jobs);
}

template<std::floating_point T>
void branched_sig_kernel_polynomial_backprop_(const T* gram, T* grad, const T* derivs, const T* state,
                                         uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2,
                                         bool grid, int jobs) {
    const BranchedPolyDims d(l1, l2, grid, batch, dim);
    poly_backward<PolyInput<T, PolySource::Gram>, T>({gram}, derivs, state, grad, nullptr, nullptr,
                                                       batch, d, grid, jobs);
}

template<std::floating_point T>
void branched_sig_kernel_polynomial_paths_(const T* x, const T* y, T* out, T* state,
                                      uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2,
                                      bool grid, int kernel_type, T param, const T* gain, int jobs) {
    const BranchedPolyDims d(l1, l2, grid, batch, dim);
    with_poly_paths(x, y, batch, dim, d, kernel_type, param, gain, static_cast<T*>(nullptr), [&](auto input) {
        poly_forward(input, out, state, batch, d, grid, jobs);
    });
}

template<std::floating_point T>
void branched_sig_kernel_polynomial_paths_backprop_(const T* x, const T* y, const T* derivs, const T* state,
                                               T* dx, T* dy, uint64_t batch, uint64_t dim,
                                               uint64_t l1, uint64_t l2, bool grid,
                                               int kernel_type, T param, const T* gain, T* pullback, int jobs) {
    const BranchedPolyDims d(l1, l2, grid, batch, dim);
    with_poly_paths(x, y, batch, dim, d, kernel_type, param, gain, pullback, [&](auto input) {
        poly_backward(input, derivs, state, static_cast<T*>(nullptr), dx, dy, batch, d, grid, jobs);
    });
}

template void branched_sig_kernel_polynomial_paths_<float>(const float* x, const float* y, float* out, float* state, uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2, bool grid, int kernel_type, float param, const float* gain, int jobs);
template void branched_sig_kernel_polynomial_paths_<double>(const double* x, const double* y, double* out, double* state, uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2, bool grid, int kernel_type, double param, const double* gain, int jobs);
template void branched_sig_kernel_polynomial_paths_backprop_<float>(const float* x, const float* y, const float* derivs, const float* state, float* dx, float* dy, uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2, bool grid, int kernel_type, float param, const float* gain, float* pullback, int jobs);
template void branched_sig_kernel_polynomial_paths_backprop_<double>(const double* x, const double* y, const double* derivs, const double* state, double* dx, double* dy, uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2, bool grid, int kernel_type, double param, const double* gain, double* pullback, int jobs);
template void branched_sig_kernel_polynomial_<float>(const float* gram, float* out, float* state, uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2, bool grid, int jobs);
template void branched_sig_kernel_polynomial_<double>(const double* gram, double* out, double* state, uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2, bool grid, int jobs);
template void branched_sig_kernel_polynomial_backprop_<float>(const float* gram, float* grad, const float* derivs, const float* state, uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2, bool grid, int jobs);
template void branched_sig_kernel_polynomial_backprop_<double>(const double* gram, double* grad, const double* derivs, const double* state, uint64_t batch, uint64_t dim, uint64_t l1, uint64_t l2, bool grid, int jobs);
}
}
HWY_AFTER_NAMESPACE();
