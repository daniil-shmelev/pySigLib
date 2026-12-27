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

// The cell solver of branched_polynomial_corrected.h. It has no include guard: the CPU
// code includes it once per SIMD target, inside the namespace of that target.

// Collects derivatives of one segment: with respect to the scaled increment
// and to the logarithm of the scale, under which length k has weight k.
template<class V>
struct CorrectedSink {
    V* increment;
    V* log_scale;
    BRANCHED_FN void add(uint64_t index, int length, V generator, V bar) const {
        *log_scale = *log_scale+double(length)*generator*bar;
        if (length == 1) increment[index] = increment[index]+bar;
    }
};

// exp(x + d), given e = exp(x). The iterations mostly make small steps.
template<class V> BRANCHED_FN V corrected_exp_series(V e, V d) {
    return e*(1.+d*(1.+d*(1./2+d*(1./6+d*(1./24+d*(1./120))))));
}
BRANCHED_FN double corrected_exp_step(double e, double x, double d) {
    return fabs(d) < 1.e-2 ? corrected_exp_series(e, d) : exp(x+d);
}

// Loop over the points held by the caller. Point y of row x has index x*q+y.
#define BRANCHED_POINTS for (int n = 0; n < points; ++n)
#define BRANCHED_ROWS for (int x = 0; x < rows; ++x) for (int y = 0; y < q; ++y)

// a_p for |p| < levels. Longer words have a_p = g_p.
template<class V, class S, class G>
BRANCHED_FN void corrected_contract(const S& s, const G& g, const V* __restrict field, V* __restrict a) {
    const int points = corrected_points(s);
    for (int p = 1; p < s.levels(); ++p)
        for (uint64_t i = 0; i < s.words(p); ++i) {
            V* __restrict to = a+(s.offset(p)+i)*points;
            const V head = g(s.offset(p)+i, p);
            BRANCHED_POINTS to[n] = head;
            for (int k = 1; p+k <= s.levels(); ++k)
                for (uint64_t u = 0; u < s.words(k); ++u) {
                    const V value = g(s.offset(p+k)+i*s.words(k)+u, p+k);
                    const V* __restrict from = field+(s.offset(k)+u)*points;
                    BRANCHED_POINTS to[n] += value*from[n];
                }
        }
}

template<class V, class S, class G, class H>
BRANCHED_FN V corrected_longest(const S& s, const G& g, const H& h) {
    V sum = 0.;
    const uint64_t first = s.offset(s.levels());
    for (uint64_t i = 0; i < s.words(s.levels()); ++i) sum += g(first+i, s.levels())*h(first+i, s.levels());
    return sum;
}

// out_w = sum_{w=pu} K^|p| a_p field_u
template<class V, class S>
BRANCHED_FN void corrected_rate(const S& s, const V* __restrict kernel, const V* __restrict a,
                                const V* __restrict field, V* __restrict power, V* __restrict out) {
    const int points = corrected_points(s);
    for (uint64_t k = 0; k < corrected_fields(s)*points; ++k) out[k] = 0.;
    BRANCHED_POINTS power[n] = 1.;
    for (int p = 1; p < s.levels(); ++p) {
        BRANCHED_POINTS power[n] *= kernel[n];
        for (uint64_t i = 0; i < s.words(p); ++i) {
            const V* __restrict head = a+(s.offset(p)+i)*points;
            V* __restrict whole = out+(s.offset(p)+i)*points;
            BRANCHED_POINTS whole[n] += power[n]*head[n];
            for (int k = 1; p+k < s.levels(); ++k)
                for (uint64_t u = 0; u < s.words(k); ++u) {
                    V* __restrict to = out+(s.offset(p+k)+i*s.words(k)+u)*points;
                    const V* __restrict tail = field+(s.offset(k)+u)*points;
                    BRANCHED_POINTS to[n] += power[n]*head[n]*tail[n];
                }
        }
    }
}

// Apply the rule, or its transpose, along s or t. Adds to out.
template<bool Transpose, class V, class S>
BRANCHED_FN void corrected_along_s(const S& s, const V* __restrict in, V* __restrict out, int columns) {
    const int q = s.nodes();
    for (int x = 0; x < s.rows(); ++x)
        for (int k = 0; k < q; ++k) {
            const int i = s.node(x);
            const double c = Transpose ? s.rule(k,i,q) : s.rule(i,k,q);
            for (int y = 0; y < columns; ++y) {
                if constexpr (S::split) out[y] += c*s.from_row(k, in[y]);
                else out[x*columns+y] += c*in[k*columns+y];
            }
        }
}

template<bool Transpose, class V, class S>
BRANCHED_FN void corrected_along_t(const S& s, const V* __restrict in, V* __restrict out) {
    const int q = s.nodes();
    for (int x = 0; x < s.rows(); ++x)
        for (int k = 0; k < q; ++k) {
            const V c = in[x*q+k];
            for (int y = 0; y < q; ++y) out[x*q+y] += c*(Transpose ? s.rule(k,y,q) : s.rule(y,k,q));
        }
}

template<class V, class S>
BRANCHED_FN void corrected_start(const S& s, V* edge) {
    for (uint64_t k = 0; k < corrected_edge(s); ++k) edge[k] = 0.;
}

// Vertex values of an edge.
template<class V, class S> BRANCHED_FN V& corrected_lo(const S& s, V* edge) { return edge[corrected_edge(s)-2]; }
template<class V, class S> BRANCHED_FN V& corrected_hi(const S& s, V* edge) { return edge[corrected_edge(s)-1]; }

// Move edge1 across the segment of path 2 and edge2 across that of path 1.
// The new vertex is then the upper end of both. Leaves K, U and V in values.
// Returns false if the iteration does not converge.
template<class V, class S, class G, class H>
BRANCHED_FN bool corrected_cell(const S& s, const G& g, const H& h, V* __restrict edge1, V* __restrict edge2,
                                V* __restrict values, V* __restrict scratch, double tol) {
    const int q = s.nodes(), rows = s.rows(), points = corrected_points(s);
    const uint64_t fields = corrected_fields(s), size = fields*points;
    V *kernel = values, *u = kernel+points, *v = u+size;
    V *f = scratch, *source = f+points, *power = source+points, *work = power+points;
    V *a = work+points, *b = a+size, *du = b+size, *dv = du+size, *fresh = dv+size;
    const V c00 = corrected_lo(s,edge1), c10 = corrected_hi(s,edge1), c01 = corrected_hi(s,edge2);
    const V longest = corrected_longest<V>(s,g,h);

    BRANCHED_ROWS {
        f[x*q+y] = edge1[s.node(x)]+edge2[y]-c00;
        kernel[x*q+y] = corrected_exp(f[x*q+y]);
        for (uint64_t k = 0; k < fields; ++k) {
            u[k*points+x*q+y] = edge1[(1+k)*q+s.node(x)];
            v[k*points+x*q+y] = edge2[(1+k)*q+y];
        }
    }
    corrected_contract(s, g, u, a);
    CorrectedIteration iteration{tol};
    // V follows from K and U, so only changes of those two are checked.
    while (true) {
        V change = 0., largest = 1.;
        corrected_rate(s, kernel, a, v, power, dv);
        for (uint64_t k = 0; k < fields; ++k) {
            BRANCHED_ROWS v[k*points+x*q+y] = edge2[(1+k)*q+y];
            corrected_along_s<false>(s, dv+k*points, v+k*points, q);
        }
        corrected_contract(s, h, v, b);
        corrected_rate(s, kernel, b, u, power, du);
        for (uint64_t k = 0; k < fields; ++k) {
            BRANCHED_ROWS fresh[k*points+x*q+y] = edge1[(1+k)*q+s.node(x)];
            corrected_along_t<false>(s, du+k*points, fresh+k*points);
        }
        for (uint64_t k = 0; k < size; ++k) {
            change = corrected_max(change, corrected_abs(fresh[k]-u[k]));
            u[k] = fresh[k];
        }
        corrected_contract(s, g, u, a);

        BRANCHED_POINTS { source[n] = 0.; power[n] = 1.; work[n] = 0.; }
        for (int p = 1; p < s.levels(); ++p) {
            BRANCHED_POINTS power[n] = power[n]*kernel[n];
            for (uint64_t i = s.offset(p); i < s.offset(p+1); ++i)
                BRANCHED_POINTS source[n] = source[n]+power[n]*a[i*points+n]*b[i*points+n];
        }
        BRANCHED_POINTS source[n] = source[n]+power[n]*kernel[n]*longest;
        corrected_along_t<false>(s, source, work);
        BRANCHED_ROWS fresh[x*q+y] = edge1[s.node(x)]+edge2[y]-c00;
        corrected_along_s<false>(s, work, fresh, q);
        BRANCHED_POINTS {
            const V step = fresh[n]-f[n];
            change = corrected_max(change, corrected_abs(step));
            largest = corrected_max(largest, corrected_abs(fresh[n]));
            kernel[n] = corrected_exp_step(kernel[n], f[n], step);
            f[n] = fresh[n];
        }
        // Scaled kernels are small. Past the pole of the kernel the iteration
        // diverges, possibly to a negative logarithm that no longer changes.
        // Overflow and NaN end up in the sum, but not in the maximum.
        V sum = change+largest;
        BRANCHED_POINTS sum = sum+corrected_abs(source[n]);
        const double moved = s.largest(corrected_below(sum, 1.e6) ? corrected_top(change) : 1.e300);
        if (iteration.converged(moved, s.largest(corrected_top(largest)))) break;
        if (iteration.failed(moved)) return false;
    }

    // Sums over the rows. work holds the integrals of the source along t.
    const auto& w = s.rule.weight;
    V total = 0.;
    for (int x = 0; x < rows; ++x) {
        V line = 0.;
        for (int y = 0; y < q; ++y) line += w[y]*source[x*q+y];
        total += w[s.node(x)]*line;
        power[x] = line;
        fresh[x] = c01-c00;
    }
    corrected_along_s<false>(s, power, fresh, 1);
    for (int x = 0; x < rows; ++x) edge1[s.node(x)] += fresh[x];
    for (uint64_t k = 0; k <= fields; ++k) {
        const V* from = k ? dv+(k-1)*points : work;
        for (int y = 0; y < q; ++y) {
            V move = 0.;
            for (int x = 0; x < rows; ++x) move += w[s.node(x)]*from[x*q+y];
            move = s.sum(move);
            if (s.owns(y)) edge2[k*q+y] += k ? move : move+(c10-c00);
        }
        if (k) BRANCHED_ROWS edge1[k*q+s.node(x)] += w[y]*du[(k-1)*points+x*q+y];
    }
    const V upper = c10+c01-c00+s.sum(total);
    values[corrected_values(s)-1] = upper;
    if (s.owns(0)) {
        corrected_lo(s,edge1) = c01;
        corrected_hi(s,edge1) = corrected_hi(s,edge2) = upper;
    }
    return true;
}

// Pull derivatives with respect to the moved edges back to the original ones.
// Differentiates the converged equations, so it solves a linear fixed point.
template<class V, class S, class G, class H>
BRANCHED_FN bool corrected_cell_adjoint(const S& s, const G& g, const H& h, V* __restrict edge1, V* __restrict edge2,
                                        const V* __restrict values, V* __restrict scratch,
                                        const CorrectedSink<V>& sink_g, const CorrectedSink<V>& sink_h) {
    const int q = s.nodes(), rows = s.rows(), points = corrected_points(s);
    const uint64_t fields = corrected_fields(s), size = fields*points;
    const V *kernel = values, *u = kernel+points, *v = u+size;
    V *fixed = scratch, *sigma = fixed+points, *lf = sigma+points, *power = lf+points, *work = power+points;
    V *a = work+points, *b = a+size, *a_bar = b+size, *b_bar = a_bar+size;
    V *lu = b_bar+size, *lv = lu+size, *mu = lv+size, *mv = mu+size;
    const auto& w = s.rule.weight;
    const V vertex = corrected_hi(s,edge1)+corrected_hi(s,edge2), below = corrected_lo(s,edge1);
    V change = corrected_abs(vertex);
    for (uint64_t k = 0; k < uint64_t(q)*(1+fields); ++k)
        change = corrected_max(change, corrected_max(corrected_abs(edge1[k]), corrected_abs(edge2[k])));
    const double scale = s.largest(corrected_top(change));
    if (scale == 0.) {
        if (s.owns(0)) {
            corrected_lo(s,edge1) = corrected_hi(s,edge1) = 0.;
            corrected_hi(s,edge2) = below;
        }
        return true;
    }
    const V longest = corrected_longest<V>(s,g,h);
    corrected_contract(s, g, u, a);
    corrected_contract(s, h, v, b);

    V sum1 = 0., sum2 = 0.;
    for (int k = 0; k < q; ++k) {
        sum1 += edge1[k];
        sum2 += edge2[k];
    }
    BRANCHED_ROWS {
        const int m = s.node(x);
        V c1 = 0., c2 = 0.;
        for (int k = 0; k < q; ++k) { c1 += s.rule(k,m,q)*edge1[k]; c2 += s.rule(k,y,q)*edge2[k]; }
        fixed[x*q+y] = c1*w[y]+w[m]*c2+w[m]*w[y]*vertex;
    }
    BRANCHED_POINTS lf[n] = 0.;
    for (uint64_t k = 0; k < size; ++k) lu[k] = lv[k] = 0.;
    // mu and mv are the derivatives with respect to dU/dt and dV/ds.
    auto spread_u = [&]() BRANCHED_LAMBDA {
        for (uint64_t k = 0; k < fields; ++k) {
            BRANCHED_ROWS mu[k*points+x*q+y] = w[y]*edge1[(1+k)*q+s.node(x)];
            corrected_along_t<true>(s, lu+k*points, mu+k*points);
        }
    };
    auto spread_v = [&]() BRANCHED_LAMBDA {
        for (uint64_t k = 0; k < fields; ++k) {
            BRANCHED_ROWS mv[k*points+x*q+y] = w[s.node(x)]*edge2[(1+k)*q+y];
            corrected_along_s<true>(s, lv+k*points, mv+k*points, q);
        }
    };
    // out_p = K^|p| (sigma other_p + sum_u rate_pu field_u)
    auto contraction_bar = [&](const V* other, const V* rate, const V* field, V* out) BRANCHED_LAMBDA {
        BRANCHED_POINTS power[n] = 1.;
        for (int p = 1; p < s.levels(); ++p) {
            BRANCHED_POINTS power[n] *= kernel[n];
            for (uint64_t i = 0; i < s.words(p); ++i) {
                const uint64_t index = s.offset(p)+i;
                V* __restrict to = out+index*points;
                BRANCHED_POINTS to[n] = sigma[n]*other[index*points+n]+rate[index*points+n];
                for (int k = 1; p+k < s.levels(); ++k)
                    for (uint64_t c = 0; c < s.words(k); ++c)
                        BRANCHED_POINTS to[n] += rate[(s.offset(p+k)+i*s.words(k)+c)*points+n]*field[(s.offset(k)+c)*points+n];
                BRANCHED_POINTS to[n] *= power[n];
            }
        }
    };
    // out_u = sum_p (K^|p| other_p rate_pu + bar_p g_pu)
    auto field_bar = [&](const auto& generator, const V* other, const V* rate, const V* bar,
                         V* old) BRANCHED_LAMBDA {
        for (int k = 1; k < s.levels(); ++k)
            for (uint64_t c = 0; c < s.words(k); ++c) {
                BRANCHED_POINTS { work[n] = 0.; power[n] = 1.; }
                for (int p = 1; p+k <= s.levels(); ++p) {
                    BRANCHED_POINTS power[n] *= kernel[n];
                    for (uint64_t i = 0; i < s.words(p); ++i) {
                        const uint64_t head = (s.offset(p)+i)*points, whole = s.offset(p+k)+i*s.words(k)+c;
                        const V value = generator(whole, p+k);
                        BRANCHED_POINTS work[n] += bar[head+n]*value;
                        if (p+k < s.levels()) BRANCHED_POINTS work[n] += power[n]*other[head+n]*rate[whole*points+n];
                    }
                }
                V* __restrict to = old+(s.offset(k)+c)*points;
                BRANCHED_POINTS { change = corrected_max(change, corrected_abs(work[n]-to[n])); to[n] = work[n]; }
            }
    };
    spread_u();
    spread_v();
    CorrectedIteration iteration{1.e-15};
    while (true) {
        change = 0.;
        V sum = 0.;
        BRANCHED_POINTS { sigma[n] = fixed[n]; work[n] = 0.; }
        corrected_along_t<true>(s, lf, work);
        corrected_along_s<true>(s, work, sigma, q);
        contraction_bar(b, mv, v, a_bar);
        field_bar(g, b, mu, a_bar, lu);
        spread_u();
        contraction_bar(a, mu, u, b_bar);
        field_bar(h, a, mv, b_bar, lv);
        spread_v();
        BRANCHED_POINTS { work[n] = 0.; power[n] = 1.; }
        for (int p = 1; p < s.levels(); ++p) {
            BRANCHED_POINTS power[n] *= kernel[n];
            for (uint64_t i = s.offset(p)*points; i < s.offset(p+1)*points; i += points)
                BRANCHED_POINTS work[n] += double(p)*(a_bar[i+n]*a[i+n]+b_bar[i+n]*b[i+n]-sigma[n]*power[n]*a[i+n]*b[i+n]);
        }
        BRANCHED_POINTS {
            power[n] *= kernel[n]*sigma[n];
            work[n] += double(s.levels())*power[n]*longest;
            change = corrected_max(change, corrected_abs(work[n]-lf[n]));
            sum = sum+corrected_abs(work[n]);
            lf[n] = work[n];
        }
        const double moved = s.largest(corrected_below(sum, 1.e100*scale) ? corrected_top(change)/scale : 1.e300);
        if (iteration.converged(moved, 1.)) break;
        if (iteration.failed(moved)) return false;
    }

    // power still holds K^levels sigma.
    V top = 0.;
    BRANCHED_POINTS top += power[n];
    top = s.sum(top);
    const uint64_t first = s.offset(s.levels());
    for (uint64_t i = first; i < first+s.words(s.levels()); ++i) {
        const V x = g(i, s.levels()), y = h(i, s.levels());
        if (!s.owns(0)) continue;
        sink_g.add(i, s.levels(), x, top*y);
        sink_h.add(i, s.levels(), y, top*x);
    }
    auto collect = [&](const auto& generator, const V* bar, const V* field, const CorrectedSink<V>& sink) BRANCHED_LAMBDA {
        for (int p = 1; p < s.levels(); ++p)
            for (uint64_t i = 0; i < s.words(p); ++i) {
                const V* head = bar+(s.offset(p)+i)*points;
                V sum = 0.;
                BRANCHED_POINTS sum += head[n];
                sum = s.sum(sum);
                if (s.owns(0)) sink.add(s.offset(p)+i, p, generator(s.offset(p)+i, p), sum);
                for (int k = 1; p+k <= s.levels(); ++k)
                    for (uint64_t c = 0; c < s.words(k); ++c) {
                        const uint64_t index = s.offset(p+k)+i*s.words(k)+c;
                        sum = 0.;
                        BRANCHED_POINTS sum += head[n]*field[(s.offset(k)+c)*points+n];
                        sum = s.sum(sum);
                        if (s.owns(0)) sink.add(index, p+k, generator(index, p+k), sum);
                    }
            }
    };
    collect(g, a_bar, u, sink_g);
    collect(h, b_bar, v, sink_h);

    V inner = 0.;
    BRANCHED_POINTS inner += lf[n];
    inner = s.sum(inner);
    for (uint64_t k = 0; k <= fields; ++k) {
        const V* from1 = k ? lu+(k-1)*points : lf;
        const V* from2 = k ? lv+(k-1)*points : lf;
        BRANCHED_ROWS edge1[k*q+s.node(x)] += from1[x*q+y];
        for (int y = 0; y < q; ++y) {
            V move = 0.;
            for (int x = 0; x < rows; ++x) move += from2[x*q+y];
            move = s.sum(move);
            if (s.owns(y)) edge2[k*q+y] += move;
        }
    }
    if (s.owns(0)) {
        corrected_lo(s,edge1) = -(inner+sum1+sum2+vertex);
        corrected_hi(s,edge1) = sum2+vertex;
        corrected_hi(s,edge2) = sum1+vertex+below;
    }
    return true;
}

#undef BRANCHED_POINTS
#undef BRANCHED_ROWS
