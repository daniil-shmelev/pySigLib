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
#define HWY_TARGET_INCLUDE "kernels/cp_branched_polynomial_corrected_sig_kernel_impl.cpp"
#include "hwy/foreach_target.h"
#include "hwy/aligned_allocator.h"
#include "hwy/highway.h"
#include "hwy/contrib/math/math-inl.h"
#include "common/multithreading.h"
#include "../../shared/branched_polynomial_corrected.h"

HWY_BEFORE_NAMESPACE();
namespace cpsig {
namespace HWY_NAMESPACE {

inline void check_jobs(int jobs) {
    if (!jobs) throw std::invalid_argument("n_jobs cannot be 0");
}

template<class Worker>
void run_batch(uint64_t batch, int jobs, Worker worker) {
    if (jobs == 1 || batch <= 1) worker(0, batch);
    else spawn_batch_threads(batch, jobs, worker);
}

namespace hn = hwy::HWY_NAMESPACE;

// One value for each of several cells.
struct Lanes {
    using D = hn::ScalableTag<double>;
    static constexpr uint64_t size = hn::MaxLanes(D());
    hn::Vec<D> v;
    HWY_INLINE Lanes() = default;
    HWY_INLINE Lanes(double x) : v(hn::Set(D(), x)) {}
    HWY_INLINE Lanes(hn::Vec<D> x) : v(x) {}
    static HWY_INLINE Lanes load(const double* p) { return hn::LoadU(D(), p); }
    HWY_INLINE void store(double* p) const { hn::StoreU(v, D(), p); }
    HWY_INLINE Lanes& operator+=(Lanes x) { v = hn::Add(v, x.v); return *this; }
    HWY_INLINE Lanes& operator*=(Lanes x) { v = hn::Mul(v, x.v); return *this; }
};
HWY_INLINE Lanes operator+(Lanes x, Lanes y) { return hn::Add(x.v, y.v); }
HWY_INLINE Lanes operator-(Lanes x, Lanes y) { return hn::Sub(x.v, y.v); }
HWY_INLINE Lanes operator*(Lanes x, Lanes y) { return hn::Mul(x.v, y.v); }
HWY_INLINE Lanes operator-(Lanes x) { return hn::Neg(x.v); }
HWY_INLINE Lanes corrected_max(Lanes x, Lanes y) { return hn::Max(x.v, y.v); }
HWY_INLINE Lanes corrected_abs(Lanes x) { return hn::Abs(x.v); }
HWY_INLINE Lanes corrected_exp(Lanes x) { return hn::Exp(Lanes::D(), x.v); }
HWY_INLINE double corrected_top(Lanes x) { return hn::ReduceMax(Lanes::D(), x.v); }
HWY_INLINE bool corrected_below(Lanes x, double limit) { return hn::AllTrue(Lanes::D(), hn::Lt(x.v, hn::Set(Lanes::D(), limit))); }

#include "../../shared/branched_polynomial_corrected-inl.h"

HWY_INLINE Lanes corrected_exp_step(Lanes e, Lanes x, Lanes d) {
    const Lanes::D tag;
    if (HWY_LIKELY(hn::AllTrue(tag, hn::Lt(hn::Abs(d.v), hn::Set(tag, 1.e-2))))) return corrected_exp_series(e, d);
    return corrected_exp(x+d);
}

struct LaneBuffer {
    hwy::AlignedFreeUniquePtr<double[]> memory;
    explicit LaneBuffer(uint64_t count)
        : memory(hwy::AllocateAligned<double>(branched_poly_mul(count+1, Lanes::size))) {
        if (!memory) throw std::bad_alloc();
        std::fill_n(memory.get(), (count+1)*Lanes::size, 0.);
    }
    HWY_INLINE Lanes* data() const { return reinterpret_cast<Lanes*>(memory.get()); }
    HWY_INLINE Lanes& operator[](uint64_t k) const { return data()[k]; }
};

struct LaneSegment {
    const Lanes* values;
    HWY_INLINE Lanes operator()(uint64_t index, int) const { return values[index]; }
};

// Cells on an anti-diagonal are independent, so lane k solves row i+k, column
// j-k of a strip of rows. Data for the columns are stored by component and in
// reverse order, so that the lanes are adjacent. Columns outside the path have
// zero generators, which leaves the edges of the rows unchanged.
struct Columns {
    uint64_t count, stride;
    explicit Columns(uint64_t count) : count(count), stride(count+2*Lanes::size) {}
    // First lane for column j. Lane k holds column j-k.
    HWY_INLINE uint64_t at(uint64_t j) const { return count+Lanes::size-1-j; }
    HWY_INLINE void load(const double* from, uint64_t j, uint64_t size, Lanes* to) const {
        for (uint64_t k = 0; k < size; ++k) to[k] = Lanes::load(from+k*stride+at(j));
    }
    HWY_INLINE void store(const Lanes* from, uint64_t j, uint64_t size, double* to) const {
        for (uint64_t k = 0; k < size; ++k) from[k].store(to+k*stride+at(j));
    }
    // Reset the columns outside the path.
    void clear(double* data, uint64_t size) const {
        for (uint64_t k = 0; k < size; ++k) {
            std::fill_n(data+k*stride, Lanes::size, 0.);
            std::fill_n(data+k*stride+Lanes::size+count, Lanes::size, 0.);
        }
    }
    static constexpr uint64_t extra = Lanes::size-1;
};

template<class S>
struct Workspace {
    uint64_t width, edge, size;
    Columns columns;
    LaneBuffer rows, column, moving, entering, values, scratch;
    std::vector<double> edges, generators;
    Workspace(const S& s, uint64_t cols, uint64_t saved)
        : width(corrected_generators(s)), edge(corrected_edge(s)), size(corrected_values(s)), columns(cols),
          rows(width), column(width), moving(edge), entering(edge), values(branched_poly_mul(size, saved)),
          scratch(corrected_scratch(s)), edges(edge*columns.stride), generators(width*columns.stride) {}

    // Lane k gets row i+k, or zero past the end.
    template<class T>
    void load_rows(const T* gen, uint64_t i, uint64_t count, const double* scale) {
        for (uint64_t k = 0; k < width; ++k) {
            HWY_ALIGN double lane[Lanes::size] = {};
            for (uint64_t l = 0; l < Lanes::size && i+l < count; ++l) lane[l] = double(gen[(i+l)*width+k])*scale[k];
            rows[k] = Lanes::load(lane);
        }
    }
    template<class T>
    void load_columns(const T* gen, const double* scale) {
        columns.clear(generators.data(), width);
        for (uint64_t k = 0; k < width; ++k)
            for (uint64_t j = 0; j < columns.count; ++j)
                generators[k*columns.stride+columns.at(j)] = double(gen[j*width+k])*scale[k];
    }
    // Solve the cells of all lanes, with lane 0 in column j.
    HWY_INLINE bool cell(const S& s, uint64_t j, Lanes* value, double tol) {
        columns.load(generators.data(), j, width, column.data());
        columns.load(edges.data(), j, edge, entering.data());
        const bool valid = corrected_cell(s, LaneSegment{rows.data()}, LaneSegment{column.data()},
                                          moving.data(), entering.data(), value, scratch.data(), tol);
        columns.store(entering.data(), j, edge, edges.data());
        return valid;
    }
    void start_rows(const S& s) {
        corrected_start(s, moving.data());
        columns.clear(edges.data(), edge);
    }
};

inline double lane_of(const Lanes& x, uint64_t k) {
    HWY_ALIGN double lane[Lanes::size];
    x.store(lane);
    return lane[k];
}

inline uint64_t strips(uint64_t rows) { return (rows+Lanes::size-1)/Lanes::size; }

template<class S, class T>
void corrected_pair(const S& s, const T* gen1, const T* gen2, T* out, const CorrectedDims& d, Workspace<S>& w, bool saved) {
    const std::vector<double> one(w.width, 1.);
    w.load_columns(gen2, one.data());
    std::fill(w.edges.begin(), w.edges.end(), 0.);
    if (out) for (uint64_t k = 0; k < d.output; ++k) if (d.border(k)) out[k] = T(1);
    if (!d.segments2) return;
    Lanes* value = w.values.data();
    for (uint64_t i = 0; i < d.segments1; i += Lanes::size) {
        w.load_rows(gen1, i, d.segments1, one.data());
        w.start_rows(s);
        const uint64_t used = std::min<uint64_t>(Lanes::size, d.segments1-i);
        for (uint64_t j = 0; j < d.segments2+used-1; ++j) {
            if (!w.cell(s, j, value, 1.e-15)) branched_poly_check_status(4);
            if (saved) value += w.size;
            if (!out || !(d.grid || i+used == d.segments1)) continue;
            for (uint64_t k = 0; k < used; ++k) {
                const int64_t target = j >= k && j-k < d.segments2 ? d.target(i+k, j-k) : -1;
                if (target < 0) continue;
                out[target] = T(std::exp(lane_of(corrected_hi(s, w.moving.data()), k)));
                if (!std::isfinite(out[target])) branched_poly_check_status(8);
            }
        }
    }
}

template<std::floating_point T>
void branched_sig_kernel_polynomial_corrected_(const T* gen1, const T* gen2, T* out, uint64_t batch, uint64_t dim, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool grid, int jobs) {
    check_jobs(jobs);
    const CorrectedDims d(batch, dim, segments1, segments2, grid);
    if (!batch) return;
    if (!out || (segments1 && !gen1) || (segments2 && !gen2)) throw std::invalid_argument("null corrected kernel buffer");
    with_corrected_shape(dim, levels, order, [&](const auto& s) {
        run_batch(batch, jobs, [&](uint64_t begin, uint64_t end) {
            Workspace w(s, segments2, 1);
            for (uint64_t b = begin; b < end; ++b)
                corrected_pair(s, gen1+b*segments1*w.width, gen2+b*segments2*w.width, out+b*d.output, d, w, false);
        });
    });
}

template<std::floating_point T>
void branched_sig_kernel_polynomial_corrected_backprop_(const T* gen1, const T* gen2, const T* derivs, T* grad1, T* grad2, T* pull1, T* pull2, uint64_t batch, uint64_t dim, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool grid, int jobs) {
    check_jobs(jobs);
    const CorrectedDims d(batch, dim, segments1, segments2, grid);
    if (!batch) return;
    if (!derivs || (segments1 && !gen1) || (segments2 && !gen2) || (grad1 && !pull1) || (grad2 && !pull2))
        throw std::invalid_argument("null corrected kernel backward buffer");
    with_corrected_shape(dim, levels, order, [&](const auto& s) {
        run_batch(batch, jobs, [&](uint64_t begin, uint64_t end) {
            const uint64_t steps = segments2+Lanes::size-1;
            Workspace w(s, segments2, branched_poly_mul(strips(segments1), steps));
            const Columns& columns = w.columns;
            const std::vector<double> one(w.width, 1.);
            std::vector<double> gx(segments1*dim), gy(dim*columns.stride);
            LaneBuffer row_bar(dim), column_bar(dim);
            for (uint64_t b = begin; b < end; ++b) {
                const T* x = gen1+b*segments1*w.width;
                corrected_pair(s, x, gen2+b*segments2*w.width, static_cast<T*>(nullptr), d, w, true);
                std::fill(gx.begin(), gx.end(), 0.);
                std::fill(gy.begin(), gy.end(), 0.);
                std::fill(w.edges.begin(), w.edges.end(), 0.);
                Lanes pull_x = 0., pull_y = 0.;
                for (uint64_t strip = segments2 ? strips(segments1) : 0; strip--;) {
                    const uint64_t i = strip*Lanes::size, used = std::min<uint64_t>(Lanes::size, segments1-i);
                    w.load_rows(x, i, segments1, one.data());
                    w.start_rows(s);
                    for (uint64_t c = 0; c < dim; ++c) row_bar[c] = Lanes(0.);
                    for (uint64_t j = segments2+used-1; j--;) {
                        const Lanes* value = w.values.data()+(strip*(segments2+w.columns.extra)+j)*w.size;
                        HWY_ALIGN double seed[Lanes::size] = {};
                        bool any = false;
                        for (uint64_t k = 0; k < used; ++k) {
                            const int64_t target = j >= k && j-k < segments2 ? d.target(i+k, j-k) : -1;
                            if (target < 0 || derivs[b*d.output+target] == T(0)) continue;
                            seed[k] = derivs[b*d.output+target]*std::exp(lane_of(value[w.size-1], k));
                            any = true;
                        }
                        if (any) corrected_hi(s, w.moving.data()) += Lanes::load(seed);
                        columns.load(w.generators.data(), j, w.width, w.column.data());
                        columns.load(w.edges.data(), j, w.edge, w.entering.data());
                        columns.load(gy.data(), j, dim, column_bar.data());
                        if (!corrected_cell_adjoint(s, LaneSegment{w.rows.data()}, LaneSegment{w.column.data()},
                                                    w.moving.data(), w.entering.data(), value, w.scratch.data(),
                                                    CorrectedSink<Lanes>{row_bar.data(), &pull_x},
                                                    CorrectedSink<Lanes>{column_bar.data(), &pull_y}))
                            branched_poly_check_status(4);
                        columns.store(w.entering.data(), j, w.edge, w.edges.data());
                        columns.store(column_bar.data(), j, dim, gy.data());
                    }
                    for (uint64_t k = 0; k < used; ++k)
                        for (uint64_t c = 0; c < dim; ++c) gx[(i+k)*dim+c] = lane_of(row_bar[c], k);
                }
                if (grad1) std::transform(gx.begin(), gx.end(), grad1+b*gx.size(), [](double v) { return T(v); });
                if (grad2)
                    for (uint64_t j = 0; j < segments2; ++j)
                        for (uint64_t c = 0; c < dim; ++c)
                            grad2[(b*segments2+j)*dim+c] = T(gy[c*columns.stride+columns.at(j)]);
                if (pull1) pull1[b] = T(hn::ReduceSum(Lanes::D(), pull_x.v));
                if (pull2) pull2[b] = T(hn::ReduceSum(Lanes::D(), pull_y.v));
            }
        });
    });
}

// The smallest K(s, s)^(-1/2) over the vertices, or 0 if a cell fails. Only the
// strips of the lower triangle are needed: by symmetry the edge along path 2
// that enters a column of the diagonal block is the one along path 1 that
// leaves the blocks before it.
template<class S, class T>
double corrected_self(const S& s, const T* gen, uint64_t segments, double a, double tol, Workspace<S>& w, uint64_t& active) {
    const CorrectedPowers powers(s.levels(), a);
    std::vector<double> scale(w.width);
    for (int k = 1; k <= s.levels(); ++k)
        std::fill_n(scale.begin()+s.offset(k), s.words(k), powers.power[k]);
    std::fill(w.edges.begin(), w.edges.end(), 0.);
    std::fill(w.generators.begin(), w.generators.end(), 0.);
    const Columns& columns = w.columns;
    double largest = 0.;
    active = 0;
    for (uint64_t i = 0; i < segments; i += Lanes::size) {
        const uint64_t used = std::min<uint64_t>(Lanes::size, segments-i);
        w.load_rows(gen, i, segments, scale.data());
        w.start_rows(s);
        // Later columns stay zero.
        for (uint64_t k = 0; k < w.width; ++k)
            for (uint64_t j = i; j < i+used; ++j)
                w.generators[k*columns.stride+columns.at(j)] = double(gen[j*w.width+k])*scale[k];
        for (uint64_t j = 0; j < i+2*used-1; ++j) {
            if (j >= i && j < i+used)
                for (uint64_t k = 0; k < w.edge; ++k)
                    w.edges[k*columns.stride+columns.at(j)] = lane_of(w.moving[k], j-i);
            if (!w.cell(s, j, w.values.data(), tol)) return 0.;
            if (j < i || (j-i)%2) continue;
            const double vertex = lane_of(corrected_hi(s, w.moving.data()), (j-i)/2);
            // K(s, s) >= 1 holds for every path.
            if (!(vertex > -1.e-3)) return 0.;
            if (vertex > largest) {
                largest = vertex;
                active = i+(j-i)/2+1;
            }
        }
        // Columns past the strip were only padding.
        for (uint64_t k = 0; k < w.edge; ++k)
            std::fill_n(w.edges.data()+k*columns.stride, columns.at(i+used-1), 0.);
    }
    return std::exp(-.5*largest);
}

template<std::floating_point T>
void branched_sig_kernel_polynomial_corrected_scale_(const T* gen, T* fit, uint64_t batch, uint64_t segments, uint64_t dim, uint64_t levels, uint64_t order, int jobs) {
    check_jobs(jobs);
    const CorrectedDims d(batch, dim, segments, segments, false);
    if (!batch) return;
    if (!fit || (segments && !gen)) throw std::invalid_argument("null corrected scale buffer");
    with_corrected_shape(dim, levels, order, [&](const auto& s) {
        const auto coarse = s.coarse();
        run_batch(batch, jobs, [&](uint64_t begin, uint64_t end) {
            Workspace w(s, segments, 1);
            Workspace rough(coarse, segments, 1);
            std::vector<double> position(dim);
            for (uint64_t b = begin; b < end; ++b) {
                const T* x = gen+b*segments*w.width;
                std::fill(position.begin(), position.end(), 0.);
                double largest = 0.;
                for (uint64_t i = 0; i < segments; ++i) {
                    double norm = 0.;
                    for (uint64_t k = 0; k < dim; ++k) {
                        position[k] += x[i*w.width+k];
                        norm += position[k]*position[k];
                    }
                    if (!std::isfinite(norm)) branched_poly_check_status(1);
                    largest = std::max(largest, norm);
                }
                CorrectedScaleSearch search(std::sqrt(largest));
                uint64_t active = 0;
                double value;
                do value = search.coarse ? corrected_self(coarse, x, segments, search.a, search.tol(), rough, active)
                                         : corrected_self(s, x, segments, search.a, search.tol(), w, active);
                while (!search.update(value));
                if (!search.a) branched_poly_check_status(2);
                fit[2*b] = T(search.a);
                fit[2*b+1] = T(active);
            }
        });
    });
}

template void branched_sig_kernel_polynomial_corrected_scale_<float>(const float* gen, float* fit, uint64_t batch, uint64_t segments, uint64_t dim, uint64_t levels, uint64_t order, int jobs);
template void branched_sig_kernel_polynomial_corrected_scale_<double>(const double* gen, double* fit, uint64_t batch, uint64_t segments, uint64_t dim, uint64_t levels, uint64_t order, int jobs);
template void branched_sig_kernel_polynomial_corrected_<float>(const float* gen1, const float* gen2, float* out, uint64_t batch, uint64_t dim, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool grid, int jobs);
template void branched_sig_kernel_polynomial_corrected_<double>(const double* gen1, const double* gen2, double* out, uint64_t batch, uint64_t dim, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool grid, int jobs);
template void branched_sig_kernel_polynomial_corrected_backprop_<float>(const float* gen1, const float* gen2, const float* derivs, float* grad1, float* grad2, float* pull1, float* pull2, uint64_t batch, uint64_t dim, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool grid, int jobs);
template void branched_sig_kernel_polynomial_corrected_backprop_<double>(const double* gen1, const double* gen2, const double* derivs, double* grad1, double* grad2, double* pull1, double* pull2, uint64_t batch, uint64_t dim, uint64_t levels, uint64_t segments1, uint64_t segments2, uint64_t order, bool grid, int jobs);
}
}
HWY_AFTER_NAMESPACE();
