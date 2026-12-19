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

template<class T, uint64_t StackCap>
struct SmallScratch {
    T stack[StackCap];
    std::vector<T> heap;
    T* ptr = stack;
    explicit SmallScratch(uint64_t n) { if (n > StackCap) { heap.resize(n); ptr = heap.data(); } }
    T* data() { return ptr; }
    T& operator[](uint64_t i) { return ptr[i]; }
};

template<bool Dual, class T>
FORCE_INLINE T legendre_scale(unsigned r) {
    static constexpr auto table = []() {
        std::array<T, 90> a{};
        for (unsigned k = 1; k < 90; ++k)
            a[k] = T(1) / T((4 * k + 2) * (Dual ? 4 * k - 2 : 4 * k + 6));
        return a;
    }();
    return r < 90 ? table[r] : T(1) / T((4 * r + 2) * (Dual ? 4 * r - 2 : 4 * r + 6));
}

// Each SIMD lane scans a contiguous time interval. Only its boundary sum crosses lanes.
// When ScaledPair is true, reads virtual (prev0 * s0 + a0, prev1 * s1) directly without copying.
template<bool Reverse, bool Dual, bool ScaledPair = false, class T>
hn::Vec<Simd<T>> striped_moment_row(const T* HWY_RESTRICT prev, T* HWY_RESTRICT next, const T* HWY_RESTRICT dx,
    unsigned previous, unsigned count, unsigned n, hn::Vec<Simd<T>> bias, T seed, T& endpoint,
    const T* HWY_RESTRICT prev1_opt = nullptr, T s0 = T(1), T a0 = T(0), T s1 = T(1)) HWY_ATTR {
    const Simd<T> tag;
    constexpr unsigned lanes = unsigned(vec_batch_lanes<T>);
    constexpr T correction = (Reverse ? T(1) : T(-1)) * (Dual ? T(1) : T(1. / 12.));
    const auto half = hn::Set(tag, T(.5));
    const auto vs0 = hn::Set(tag, s0), va0 = hn::Set(tag, a0);
    const auto corr_p1 = hn::Set(tag, ScaledPair ? correction * s1 : correction);
    const T* HWY_RESTRICT p1_ptr = previous > 1 ? (ScaledPair ? prev1_opt : prev + n) : nullptr;
    auto sum = hn::Zero(tag);

    for (unsigned t = 0; t < n; t += lanes) {
        const unsigned i = Reverse ? n - lanes - t : t;
        const auto v = hn::LoadU(tag, dx + i);
        auto p0 = hn::LoadU(tag, prev + i);
        if constexpr (ScaledPair) p0 = hn::MulAdd(p0, vs0, va0);
        else p0 = hn::Add(p0, bias);
        const auto z = hn::Mul(p0, v);
        auto mid = hn::MulAdd(z, half, sum);
        sum = hn::Add(sum, z);
        if (p1_ptr) mid = hn::MulAdd(hn::Mul(hn::LoadU(tag, p1_ptr + i), corr_p1), v, mid);
        hn::StoreU(mid, tag, next + i);
    }

    for (unsigned r = 1; r < count; ++r) {
        const T sc_val = legendre_scale<Dual, T>(r);
        const auto sc = hn::Set(tag, sc_val);
        const auto sc_sgn = hn::Set(tag, Reverse ? -sc_val : sc_val);
        T* HWY_RESTRICT dst = next + r * n;
        if constexpr (ScaledPair) {
            if (r == 1) {
                for (unsigned i = 0; i < n; i += lanes) {
                    auto low = hn::MulAdd(hn::LoadU(tag, prev + i), vs0, va0);
                    if constexpr (Dual) low = hn::Mul(sc_sgn, low);
                    else if constexpr (Reverse) low = hn::Neg(low);
                    hn::StoreU(hn::Mul(low, hn::LoadU(tag, dx + i)), tag, dst + i);
                }
            } else {
                const auto sc_s1 = hn::Set(tag, (Dual ? (Reverse ? -sc_val : sc_val) : (Reverse ? T(-1) : T(1))) * s1);
                for (unsigned i = 0; i < n; i += lanes)
                    hn::StoreU(hn::Mul(hn::Mul(hn::LoadU(tag, prev1_opt + i), sc_s1), hn::LoadU(tag, dx + i)), tag, dst + i);
            }
            continue;
        }
        const T* HWY_RESTRICT lo = prev + (r - 1) * n;
        const T* HWY_RESTRICT hi = (r + 1 < previous) ? prev + (r + 1) * n : nullptr;
        for (unsigned i = 0; i < n; i += lanes) {
            auto low = hn::LoadU(tag, lo + i);
            if (r == 1) low = hn::Add(low, bias);
            if (hi) {
                const auto vh = hn::LoadU(tag, hi + i);
                if constexpr (Dual && Reverse) low = hn::NegMulAdd(sc, low, vh);
                else if constexpr (Dual) low = hn::MulSub(sc, low, vh);
                else { low = hn::NegMulAdd(sc, vh, low); if constexpr (Reverse) low = hn::Neg(low); }
            } else {
                if constexpr (Dual) low = hn::Mul(sc_sgn, low);
                else if constexpr (Reverse) low = hn::Neg(low);
            }
            hn::StoreU(hn::Mul(low, hn::LoadU(tag, dx + i)), tag, dst + i);
        }
    }

    for (unsigned shift = 1; shift < lanes; shift *= 2)
        sum = hn::Add(sum, Reverse ? hn::SlideDownLanes(tag, sum, shift) : hn::SlideUpLanes(tag, sum, shift));
    endpoint = seed + hn::ExtractLane(sum, Reverse ? 0 : lanes - 1);
    return hn::Add(hn::Set(tag, seed), Reverse ? hn::SlideDownLanes(tag, sum, 1) : hn::SlideUpLanes(tag, sum, 1));
}

template<bool FromRight = false, bool Dual = false, class T>
void coefficient_moment_row(const T* HWY_RESTRICT prev, T* HWY_RESTRICT next, const T* HWY_RESTRICT dx,
    unsigned previous, unsigned count, unsigned size, unsigned pitch, T& carry, bool tiled) {
    const Simd<T> tag;
    constexpr unsigned lanes = unsigned(vec_batch_lanes<T>);
    if (tiled && size == pitch) {
        const auto bias = striped_moment_row<FromRight, Dual>(prev, next, dx, previous, count, size, hn::Zero(tag), carry, carry);
        for (unsigned i = 0; i < size; i += lanes) hn::StoreU(hn::Add(hn::LoadU(tag, next + i), bias), tag, next + i);
        return;
    }
    const T* mode1 = previous > 1 ? prev + pitch : nullptr;
    constexpr T correction = (FromRight ? T(1) : T(-1)) * (Dual ? T(1) : T(1) / 12);
    for (unsigned t = 0; t < size; ++t) {
        const unsigned i = FromRight ? size - 1 - t : t;
        const T v = dx[i], z = v * prev[i];
        const T mid = carry + T(.5) * z;
        carry += z;
        next[i] = mode1 ? mid + (correction * mode1[i]) * v : mid;
    }
    if (count <= 1) return;
    unsigned i = 0;
    if constexpr (lanes > 1) {
        for (; size - i >= lanes; i += lanes) {
            const auto v_sgn = FromRight ? hn::Neg(hn::LoadU(tag, dx + i)) : hn::LoadU(tag, dx + i);
            auto lo = hn::LoadU(tag, prev + i);
            auto cur = previous > 1 ? hn::LoadU(tag, prev + pitch + i) : hn::Zero(tag);
            for (unsigned r = 1; r < count; ++r) {
                const auto sc = hn::Set(tag, legendre_scale<Dual, T>(r));
                auto hi = (r + 1 < previous) ? hn::LoadU(tag, prev + (r + 1) * pitch + i) : hn::Zero(tag);
                auto val = (r + 1 < previous)
                    ? (Dual ? hn::MulSub(sc, lo, hi) : hn::NegMulAdd(sc, hi, lo))
                    : (Dual ? hn::Mul(sc, lo) : lo);
                hn::StoreU(hn::Mul(val, v_sgn), tag, next + r * pitch + i);
                lo = cur;
                cur = hi;
            }
        }
    }
    for (; i < size; ++i) {
        const T v_sgn = FromRight ? -dx[i] : dx[i];
        for (unsigned r = 1; r < count; ++r) {
            const T scale = legendre_scale<Dual, T>(r);
            const T lo = prev[(r - 1) * pitch + i], hi = r + 1 < previous ? prev[(r + 1) * pitch + i] : T(0);
            next[r * pitch + i] = (Dual ? lo * scale - hi : lo - scale * hi) * v_sgn;
        }
    }
}

// Elementwise zero-scratch fast paths shared by both striped and tiled evaluators (m <= 3).
// Returns 1 if handled & valid, 0 if handled & invalid, -1 if not handled.
template<class T, bool Backward>
int low_degree_cpu_word(const uint64_t* word, unsigned m, uint64_t n, const T* dx, T* grad,
    const T* left_mean, const T* right_mean, const T* end_delta, const T* seeds, T* output, bool prefixes) HWY_ATTR {
    const Simd<T> tag;
    constexpr unsigned lanes = unsigned(vec_batch_lanes<T>);
    using Ops = pc::ScalarOps<T>;
    if (!m) { if constexpr (!Backward) *output = 1; return 1; }
    if (m == 1) {
        if constexpr (Backward) {
            T* dg = grad + word[0] * n;
            const auto s0 = hn::Set(tag, seeds[0]);
            uint64_t i = 0;
            if constexpr (lanes > 1) for (; n - i >= lanes; i += lanes)
                hn::StoreU(hn::Add(hn::LoadU(tag, dg + i), s0), tag, dg + i);
            for (; i < n; ++i) dg[i] += seeds[0];
            return 1;
        } else {
            *output = end_delta[word[0]];
            return Ops::finite(*output) ? 1 : 0;
        }
    }
    if (m == 2 && right_mean) {
        if constexpr (Backward) {
            if (!left_mean) return -1;
            T* ga = grad + word[0] * n, *gb = grad + word[1] * n;
            const auto s0 = hn::Set(tag, seeds[0]), w1 = hn::Set(tag, seeds[1]);
            uint64_t i = 0;
            if constexpr (lanes > 1) for (; n - i >= lanes; i += lanes) {
                hn::StoreU(hn::Add(hn::LoadU(tag, ga + i), hn::MulAdd(w1, hn::LoadU(tag, right_mean + i), s0)), tag, ga + i);
                hn::StoreU(hn::MulAdd(w1, hn::LoadU(tag, left_mean + i), hn::LoadU(tag, gb + i)), tag, gb + i);
            }
            for (; i < n; ++i) {
                ga[i] += seeds[1] * right_mean[i] + seeds[0];
                gb[i] += seeds[1] * left_mean[i];
            }
            return 1;
        } else {
            const T* a = dx + word[0] * n;
            auto sum = hn::Zero(tag);
            uint64_t i = 0;
            if constexpr (lanes > 1) for (; n - i >= lanes; i += lanes)
                sum = hn::MulAdd(hn::LoadU(tag, a + i), hn::LoadU(tag, right_mean + i), sum);
            T total = hn::ReduceSum(tag, sum);
            for (; i < n; ++i) total += a[i] * right_mean[i];
            if (prefixes) {
                output[0] = end_delta[word[0]];
                output[1] = total;
                return (Ops::finite(output[0]) && Ops::finite(total)) ? 1 : 0;
            }
            *output = total;
            return Ops::finite(total) ? 1 : 0;
        }
    }
    if constexpr (!Backward) if (!prefixes && m == 3 && left_mean && right_mean) {
        const T* va = dx + word[0] * n, *vb = dx + word[1] * n, *vc = dx + word[2] * n;
        const auto neg_twelfth = hn::Set(tag, T(-1. / 12.));
        auto sum = hn::Zero(tag);
        uint64_t i = 0;
        if constexpr (lanes > 1) for (; n - i >= lanes; i += lanes) {
            auto dot = hn::Mul(hn::LoadU(tag, left_mean + i), hn::LoadU(tag, right_mean + i));
            dot = hn::MulAdd(hn::Mul(hn::LoadU(tag, va + i), neg_twelfth), hn::LoadU(tag, vc + i), dot);
            sum = hn::MulAdd(dot, hn::LoadU(tag, vb + i), sum);
        }
        T total = hn::ReduceSum(tag, sum);
        for (; i < n; ++i) total += vb[i] * (left_mean[i] * right_mean[i] - T(1. / 12.) * va[i] * vc[i]);
        *output = total;
        return Ops::finite(total) ? 1 : 0;
    }
    return -1;
}

template<class T, bool Backward, unsigned Capacity>
bool tiled_cpu_word(const uint64_t* word, unsigned m, uint64_t n, const T* dx, T* grad,
    const T* left_mean, const T* right_mean, const T* end_delta, const T* coefs, const T* seeds,
    T* output, bool prefixes, T* memory, bool checkpoint, bool tiled) {
    constexpr unsigned tile = 128;
    const Simd<T> tag;
    constexpr unsigned lanes = unsigned(vec_batch_lanes<T>);
    using Ops = pc::ScalarOps<T>;
    T primal[Capacity + 1] = {}, dual[Capacity + 1] = {};
    if constexpr (Backward) {
        T invfact = 1;
        for (unsigned j = 0; j < m; ++j) {
            dual[j] = seeds[j];
            invfact /= T(j + 1);
            if ((coefs && !Ops::finite(coefs[j])) || !Ops::finite(seeds[j]) || Ops::tiny(seeds[j], invfact * seeds[j]))
                return false;
        }
    }
    const int fast = low_degree_cpu_word<T, Backward>(word, m, n, dx, grad, left_mean, right_mean, end_delta, seeds, output, prefixes);
    if (fast >= 0) return fast != 0;

    const unsigned centre = (m - 1) / 2, modes = (m + 1) / 2;
    const bool paired = !Backward && !prefixes;
    const bool reuse_left = paired && centre == 1 && left_mean;
    unsigned rows[Capacity + 1] = {};
    for (unsigned j = 0; j < m; ++j) rows[j + 1] = rows[j] + 1 + std::min(j, m - 1 - j);
    auto counts = [&](unsigned j) { return rows[j + 1] - rows[j]; };
    const uint64_t tiles = (n - 1) / tile + 1;
    const unsigned state_len = Backward ? m : centre + 1;
    const unsigned saved_rows = Backward ? rows[m] : paired ? centre + 1 : 0;
    const unsigned row_size = saved_rows * tile;
    T* buffers = memory + (checkpoint ? tiles * state_len : 0);
    T* work = buffers + (saved_rows ? (checkpoint ? 1 : tiles) * row_size : 0);
    const unsigned left_last = Backward ? m - 1 : paired ? centre : m;

    auto primal_tile = [&](uint64_t k, T* state, T* saved) HWY_ATTR {
        const uint64_t first = k * tile;
        const unsigned size = unsigned(std::min<uint64_t>(n - first, tile));
        T* prev = Backward || (paired && !centre) ? saved : work;
        std::fill_n(prev, size, T(1));
        for (unsigned j = 1; j <= left_last; ++j) {
            T* next = Backward ? saved + rows[j] * tile : (paired && j == centre) ? saved : work + (j % 2) * modes * tile;
            if (j == 1 && left_mean && (Backward || paired)) {
                std::copy_n(left_mean + first, size, next);
                if (counts(1) > 1) std::copy_n(dx + word[0] * n + first, size, next + tile);
            } else {
                coefficient_moment_row<false, false>(prev, next, dx + word[j - 1] * n + first,
                    counts(j - 1), j < m ? counts(j) : 1, size, tile, state[j], tiled);
            }
            prev = next;
        }
    };
    if (!reuse_left && (!checkpoint || left_last > 1)) {
        for (uint64_t k = 0; k < tiles; ++k) {
            if (checkpoint) std::copy_n(primal, state_len, memory + k * state_len);
            primal_tile(k, primal, saved_rows ? (checkpoint ? buffers : buffers + k * row_size) : nullptr);
        }
    }
    if constexpr (!Backward) {
        if (prefixes) {
            for (unsigned j = 1; j <= m; ++j) {
                if (!Ops::finite(primal[j])) return false;
                output[j - 1] = primal[j];
            }
            return true;
        }
    }
    const T terminal = Backward ? seeds[m - 1] : T(1);
    T total = 0;
    for (uint64_t k = tiles; k-- > 0;) {
        const uint64_t first = k * tile;
        const unsigned size = unsigned(std::min<uint64_t>(n - first, tile));
        T* saved = checkpoint ? buffers : buffers + k * row_size;
        if (!reuse_left && checkpoint) {
            T left_state[Capacity + 1] = {};
            std::copy_n(memory + k * state_len, state_len, left_state);
            primal_tile(k, left_state, saved);
        }
        T* q = work;
        std::fill_n(q, size, terminal);
        for (unsigned j = m; j > (Backward ? 0 : centre); --j) {
            const unsigned order = j - 1, count = counts(order);
            if (Backward || order == centre) {
                const T* p0 = reuse_left ? left_mean + first : (Backward ? saved + rows[order] * tile : saved);
                const T* p1 = reuse_left ? dx + word[0] * n + first : p0 + tile;
                T* dg = Backward ? grad + word[order] * n + first : nullptr;
                const T* v = Backward ? nullptr : dx + word[centre] * n + first;
                unsigned i = 0;
                auto sum = hn::Zero(tag);
                if constexpr (lanes > 1) for (; size - i >= lanes; i += lanes) {
                    auto dot = hn::Mul(hn::LoadU(tag, p0 + i), hn::LoadU(tag, q + i));
                    if (count > 1) dot = hn::MulAdd(hn::LoadU(tag, p1 + i), hn::LoadU(tag, q + tile + i), dot);
                    for (unsigned r = 2; r < count; ++r)
                        dot = hn::MulAdd(hn::LoadU(tag, p0 + r * tile + i), hn::LoadU(tag, q + r * tile + i), dot);
                    if constexpr (Backward) hn::StoreU(hn::Add(hn::LoadU(tag, dg + i), dot), tag, dg + i);
                    else sum = hn::MulAdd(dot, hn::LoadU(tag, v + i), sum);
                }
                if constexpr (!Backward) total += hn::ReduceSum(tag, sum);
                for (; i < size; ++i) {
                    T dot = p0[i] * q[i];
                    if (count > 1) dot += p1[i] * q[tile + i];
                    for (unsigned r = 2; r < count; ++r) dot += p0[r * tile + i] * q[r * tile + i];
                    if constexpr (Backward) dg[i] += dot;
                    else total += dot * v[i];
                }
            }
            if (order > (Backward ? 0 : centre)) {
                T* next = q == work ? work + modes * tile : work;
                if (j == m && right_mean) {
                    const T init = Backward ? seeds[m - 2] : T(0), scale = T(-1. / 12.) * terminal;
                    const T* v = dx + word[order] * n + first;
                    const bool has_m1 = counts(order - 1) > 1;
                    unsigned i = 0;
                    if constexpr (lanes > 1) {
                        const auto vt = hn::Set(tag, terminal), vi = hn::Set(tag, init), vs = hn::Set(tag, scale);
                        for (; size - i >= lanes; i += lanes) {
                            hn::StoreU(hn::MulAdd(vt, hn::LoadU(tag, right_mean + first + i), vi), tag, next + i);
                            if (has_m1) hn::StoreU(hn::Mul(vs, hn::LoadU(tag, v + i)), tag, next + tile + i);
                        }
                    }
                    for (; i < size; ++i) {
                        next[i] = terminal * right_mean[first + i] + init;
                        if (has_m1) next[tile + i] = scale * v[i];
                    }
                } else {
                    coefficient_moment_row<true, true>(q, next, dx + word[order] * n + first,
                        count, counts(order - 1), size, tile, dual[order - 1], tiled);
                }
                q = next;
            }
        }
    }
    if constexpr (!Backward) { *output = total; return Ops::finite(*output); }
    return true;
}

template<class T, unsigned Capacity>
struct StripedCache {
    unsigned prev_deg = 0;
    const uint64_t* prev_word = nullptr;
    hn::Vec<Simd<T>> bias[Capacity + 1];
    hn::Vec<Simd<T>> right_bias;
    T prev_out[Capacity] = {};
    T* last_p = nullptr;
    T* last_q = nullptr;
    bool has_p = false, has_q = false;
};

template<class T, bool Backward, unsigned Capacity>
bool striped_word(const uint64_t* word, unsigned m, unsigned n, const T* dx, T* grad, const T* left_mean,
    const T* right_mean, const T* end_delta, const T* coefs, const T* seeds, T* out, bool prefixes,
    T* memory, StripedCache<T, Capacity>& cache, bool cache_primal, bool want_cache_suffix) {
    const Simd<T> tag;
    constexpr unsigned lanes = unsigned(vec_batch_lanes<T>);
    using Ops = pc::ScalarOps<T>;
    if constexpr (Backward) {
        T invfact = 1;
        for (unsigned j = 0; j < m; ++j) {
            invfact /= T(j + 1);
            if ((coefs && !Ops::finite(coefs[j])) || !Ops::finite(seeds[j]) || Ops::tiny(seeds[j], seeds[j] * invfact))
                return false;
        }
    }
    const int fast = low_degree_cpu_word<T, Backward>(word, m, n, dx, grad, left_mean, right_mean, end_delta, seeds, out, prefixes);
    if (fast >= 0) return fast != 0;

    if constexpr (!Backward) if (!prefixes && m == 4 && left_mean && right_mean) {
        const bool same_suf = cache.has_q && cache.prev_deg == 4 &&
            cache.prev_word[2] == word[2] && cache.prev_word[3] == word[3];
        const T* dxa = dx + word[0] * n, *dxb = dx + word[1] * n;
        if (same_suf || want_cache_suffix) {
            if (!same_suf) {
                T dummy = 0;
                cache.right_bias = striped_moment_row<true, true, true>(
                    right_mean, memory, dx + word[2] * n, 2, 2, n, hn::Zero(tag), T(0), dummy,
                    dx + word[3] * n, T(1), T(0), T(-1. / 12.));
                cache.last_q = memory;
                cache.has_q = true;
                cache.has_p = false;
                cache.prev_deg = 4;
            }
            cache.prev_word = word;
            const T* q0 = cache.last_q, *q1 = q0 + n;
            const auto qb = cache.right_bias;
            auto sum = hn::Zero(tag);
            for (unsigned i = 0; i < n; i += lanes) {
                auto dot = hn::Mul(hn::LoadU(tag, left_mean + i), hn::Add(hn::LoadU(tag, q0 + i), qb));
                dot = hn::MulAdd(hn::LoadU(tag, dxa + i), hn::LoadU(tag, q1 + i), dot);
                sum = hn::MulAdd(dot, hn::LoadU(tag, dxb + i), sum);
            }
            *out = hn::ReduceSum(tag, sum);
            return Ops::finite(*out);
        }
        // Single-pass zero-scratch fused scan + contraction for unique degree-4 suffix.
        const T* dxc = dx + word[2] * n, *dxd = dx + word[3] * n;
        const auto half = hn::Set(tag, T(.5)), neg_twelfth = hn::Set(tag, T(-1. / 12.));
        auto sum = hn::Zero(tag), acc_main = hn::Zero(tag), acc_bias = hn::Zero(tag);
        for (unsigned t = 0; t < n; t += lanes) {
            const unsigned i = n - lanes - t;
            const auto vc = hn::LoadU(tag, dxc + i), vd = hn::LoadU(tag, dxd + i), rd = hn::LoadU(tag, right_mean + i);
            const auto z = hn::Mul(rd, vc);
            const auto q0_loc = hn::MulAdd(hn::Mul(vd, neg_twelfth), vc, hn::MulAdd(z, half, sum));
            sum = hn::Add(sum, z);
            const auto q1 = hn::Mul(hn::Mul(rd, neg_twelfth), vc);
            const auto vb = hn::LoadU(tag, dxb + i), vb_la = hn::Mul(vb, hn::LoadU(tag, left_mean + i));
            acc_bias = hn::Add(acc_bias, vb_la);
            acc_main = hn::MulAdd(vb_la, q0_loc, hn::MulAdd(hn::Mul(vb, hn::LoadU(tag, dxa + i)), q1, acc_main));
        }
        for (unsigned shift = 1; shift < lanes; shift *= 2)
            sum = hn::Add(sum, hn::SlideDownLanes(tag, sum, shift));
        cache.has_q = cache.has_p = false;
        *out = hn::ReduceSum(tag, hn::MulAdd(acc_bias, hn::SlideDownLanes(tag, sum, 1), acc_main));
        return Ops::finite(*out);
    }

    const unsigned centre = (m - 1) / 2, width = (m + 1) / 2;
    auto count = [m](unsigned j) { return 1 + std::min(j, m - 1 - j); };
    uint64_t offsets[Capacity + 1] = {};
    for (unsigned j = 0; j < m; ++j) offsets[j + 1] = offsets[j] + count(j);

    const bool all = !Backward && prefixes;
    const unsigned last = Backward || all ? m - 1 : centre;
    unsigned lcp = 0;
    if (cache_primal && cache.prev_deg == m && cache.prev_word)
        while (lcp < m && cache.prev_word[lcp] == word[lcp]) ++lcp;
    const bool paired_reuse_p = !Backward && !prefixes && cache.has_p && cache.prev_deg == m &&
        cache.prev_word && std::equal(word, word + centre, cache.prev_word);
    const bool paired_reuse_q = !Backward && !prefixes && cache.has_q && cache.prev_deg == m &&
        cache.prev_word && std::equal(word + centre + 1, word + m, cache.prev_word + centre + 1);

    T total = 0;
    T* p = nullptr;
    cache.bias[0] = cache.bias[1] = hn::Zero(tag);
    if (all) {
        out[0] = end_delta[word[0]];
        if (!Ops::finite(out[0])) return false;
        cache.prev_out[0] = out[0];
    }

    if (paired_reuse_p) {
        p = cache.last_p;
    } else {
        const unsigned start_j = (cache_primal && lcp >= 2) ? std::min(lcp, last) + 1 : 2;
        if (all && cache_primal && lcp >= 2)
            for (unsigned j = 2; j <= std::min(lcp, m - 1); ++j) out[j - 1] = cache.prev_out[j - 1];
        if (start_j > 2) p = memory + offsets[start_j - 1] * n;
        for (unsigned j = start_j; j <= last; ++j) {
            T* next = cache_primal ? memory + offsets[j] * n : memory + (j % 2) * width * n;
            if (j == 2) {
                cache.bias[2] = striped_moment_row<false, false, true>(
                    left_mean, next, dx + word[1] * n, count(1), count(2), n, hn::Zero(tag), T(0), total,
                    dx + word[0] * n, T(1), T(0), T(1));
            } else {
                cache.bias[j] = striped_moment_row<false, false>(
                    p, next, dx + word[j - 1] * n, count(j - 1), count(j), n, cache.bias[j - 1], T(0), total);
            }
            if (all) {
                if (!Ops::finite(total)) return false;
                out[j - 1] = cache.prev_out[j - 1] = total;
            }
            p = next;
        }
        if (!Backward && !prefixes) { cache.last_p = p; cache.has_p = (centre >= 2); }
    }

    if (all) {
        const T* dx_last = dx + word[m - 1] * n;
        const T* p_last = (m == 2) ? left_mean : (cache_primal ? memory + offsets[m - 1] * n : p);
        const auto pb = (m == 2) ? hn::Zero(tag) : cache.bias[m - 1];
        auto sum = hn::Zero(tag);
        for (unsigned i = 0; i < n; i += lanes)
            sum = hn::MulAdd(hn::Add(hn::LoadU(tag, p_last + i), pb), hn::LoadU(tag, dx_last + i), sum);
        const T final_val = hn::ReduceSum(tag, sum);
        if (!Ops::finite(final_val)) return false;
        out[m - 1] = cache.prev_out[m - 1] = final_val;
        cache.prev_deg = m;
        cache.prev_word = word;
        return true;
    }

    T* work = Backward ? memory + offsets[m] * n : memory + 2 * width * n;
    T* q = nullptr;
    const T terminal = Backward ? seeds[m - 1] : T(1);
    auto right_bias = hn::Zero(tag);

    if constexpr (!Backward) {
        if (paired_reuse_q) {
            q = cache.last_q;
            right_bias = cache.right_bias;
        } else {
            const T* dxl = dx + word[m - 1] * n;
            for (unsigned order = m - 2; order > centre; --order) {
                T* next = (q == work) ? work + width * n : work;
                if (order == m - 2) {
                    right_bias = striped_moment_row<true, true, true>(
                        right_mean, next, dx + word[order] * n, count(order), count(order - 1), n,
                        hn::Zero(tag), T(0), total, dxl, T(1), T(0), T(-1. / 12.));
                } else {
                    right_bias = striped_moment_row<true, true>(
                        q, next, dx + word[order] * n, count(order), count(order - 1), n, right_bias, T(0), total);
                }
                q = next;
            }
            cache.last_q = q;
            cache.right_bias = right_bias;
            cache.has_q = (q != nullptr);
        }
        cache.prev_deg = m;
        cache.prev_word = word;
        const T* dxc = dx + word[centre] * n;
        const auto pb = cache.bias[centre];
        const unsigned cnt = count(centre);
        auto sum = hn::Zero(tag);
        for (unsigned i = 0; i < n; i += lanes) {
            auto dot = hn::Mul(hn::Add(hn::LoadU(tag, p + i), pb), hn::Add(hn::LoadU(tag, q + i), right_bias));
            for (unsigned r = 1; r < cnt; ++r)
                dot = hn::MulAdd(hn::LoadU(tag, p + r * n + i), hn::LoadU(tag, q + r * n + i), dot);
            sum = hn::MulAdd(dot, hn::LoadU(tag, dxc + i), sum);
        }
        *out = hn::ReduceSum(tag, sum);
        return Ops::finite(*out);
    }

    // Backward pass: order = m - 1 down to 0, zero-copy at order = m - 1, m - 2, 1, 0.
    const T* dxl = dx + word[m - 1] * n, *dx0 = dx + word[0] * n;
    for (unsigned j = m; j > 0; --j) {
        const unsigned order = j - 1, cnt = count(order);
        T* dg = grad + word[order] * n;
        const T* p0 = order == 1 ? left_mean : memory + offsets[order] * n;
        const T* p1 = order == 1 ? dx0 : p0 + n;
        const auto pb = order == 1 ? hn::Zero(tag) : cache.bias[order];

        if (order == m - 1) {
            const auto vt = hn::Set(tag, terminal);
            for (unsigned i = 0; i < n; i += lanes)
                hn::StoreU(hn::MulAdd(vt, hn::Add(hn::LoadU(tag, p0 + i), pb), hn::LoadU(tag, dg + i)), tag, dg + i);
        } else if (order == m - 2) {
            const auto vt = hn::Set(tag, terminal), vi = hn::Set(tag, seeds[order]), vs = hn::Set(tag, T(-1. / 12.) * terminal);
            for (unsigned i = 0; i < n; i += lanes) {
                const auto q0 = hn::MulAdd(vt, hn::LoadU(tag, right_mean + i), vi);
                const auto q1 = hn::Mul(vs, hn::LoadU(tag, dxl + i));
                auto dot = hn::Mul(hn::Add(hn::LoadU(tag, p0 + i), pb), q0);
                dot = hn::MulAdd(hn::LoadU(tag, p1 + i), q1, dot);
                hn::StoreU(hn::Add(hn::LoadU(tag, dg + i), dot), tag, dg + i);
            }
            right_bias = striped_moment_row<true, true, true>(
                right_mean, work, dx + word[order] * n, cnt, count(order - 1), n,
                hn::Zero(tag), seeds[order - 1], total, dxl, terminal, seeds[order], T(-1. / 12.) * terminal);
            q = work;
        } else {
            if (order == 0) {
                for (unsigned i = 0; i < n; i += lanes)
                    hn::StoreU(hn::Add(hn::LoadU(tag, dg + i), hn::Add(hn::LoadU(tag, q + i), right_bias)), tag, dg + i);
            } else {
                for (unsigned i = 0; i < n; i += lanes) {
                    auto dot = hn::Mul(hn::Add(hn::LoadU(tag, p0 + i), pb), hn::Add(hn::LoadU(tag, q + i), right_bias));
                    if (cnt > 1) dot = hn::MulAdd(hn::LoadU(tag, p1 + i), hn::LoadU(tag, q + n + i), dot);
                    for (unsigned r = 2; r < cnt; ++r)
                        dot = hn::MulAdd(hn::LoadU(tag, p0 + r * n + i), hn::LoadU(tag, q + r * n + i), dot);
                    hn::StoreU(hn::Add(hn::LoadU(tag, dg + i), dot), tag, dg + i);
                }
                T* next = (q == work) ? work + width * n : work;
                right_bias = striped_moment_row<true, true>(
                    q, next, dx + word[order] * n, cnt, count(order - 1), n, right_bias, seeds[order - 1], total);
                q = next;
            }
        }
    }
    cache.prev_deg = m;
    cache.prev_word = word;
    return true;
}

template<class T, bool Backward>
bool axis_cpu_words(const T* path, T* out, const T* seeds, const pc::Words& words,
    uint64_t batch, uint64_t dim, uint64_t length, bool prefixes, bool terminal, bool ta, bool ll, T time, int jobs) {
    for (uint64_t w = 0; w < words.count; ++w) {
        const auto* letters = words.word(w);
        for (uint64_t j = 1; j < words.packed[w]; ++j) if (letters[j] != letters[0]) return false;
    }
    SmallScratch<uint64_t, 32> channels(dim > 1 ? words.count : 0);
    uint64_t n_ch = 0;
    if (dim > 1) {
        for (uint64_t w = 0; w < words.count; ++w) if (words.packed[w]) {
            const uint64_t c = words.word(w)[0];
            if (!(ta && c == dim * (ll ? 2 : 1))) channels[n_ch++] = c % dim;
        }
        std::sort(channels.data(), channels.data() + n_ch);
        n_ch = uint64_t(std::unique(channels.data(), channels.data() + n_ch) - channels.data());
    }
    const uint64_t stride = length * dim;
    std::atomic<bool> valid{true};
    auto work = [&](uint64_t begin, uint64_t end) HWY_ATTR {
        const Simd<T> tag;
        constexpr unsigned lanes = unsigned(vec_batch_lanes<T>);
        for (uint64_t b = begin; b < end; ++b) {
            const T* x = path + b * stride;
            bool ok = true;
            if (dim == 1 || n_ch == dim) {
                auto finite = hn::Eq(hn::Zero(tag), hn::Zero(tag));
                uint64_t i = 0;
                for (; stride - i >= lanes; i += lanes)
                    finite = hn::And(finite, hn::Le(hn::Abs(hn::LoadU(tag, x + i)), hn::Set(tag, pc::ScalarOps<T>::maximum)));
                for (; i < stride; ++i) ok = ok && pc::ScalarOps<T>::finite(x[i]);
                ok = ok && hn::AllTrue(tag, finite);
            } else for (uint64_t ci = 0; ci < n_ch; ++ci)
                for (uint64_t i = channels[ci]; i < stride; i += dim) ok = ok && pc::ScalarOps<T>::finite(x[i]);
            if constexpr (Backward) std::fill_n(out + b * stride, stride, T(0));
            for (uint64_t w = 0; ok && w < words.count; ++w) {
                const uint64_t pos = b * words.width + words.packed[2 * words.count + w];
                const T* weights = Backward ? seeds + (terminal ? b * words.count + w : pos) : nullptr;
                ok = pc::axis_word<T, Backward>(x, out + (Backward ? b * stride : pos), weights, words.word(w),
                    words.packed[w], dim, length, prefixes, terminal, ta, ll, time, [](T* dst, T v) { *dst += v; });
            }
            if (!ok) valid.store(false, std::memory_order_relaxed);
        }
    };
    if (jobs == 1 || batch == 1) work(0, batch);
    else spawn_batch_threads(batch, jobs, work);
    return valid.load(std::memory_order_relaxed);
}

template<class T, bool Backward, unsigned Capacity = 20>
bool prefix_suffix_cpu(const T* path, T* out, const T* coefs, const T* seeds, const pc::Words& words,
    uint64_t batch, uint64_t dim, uint64_t length, bool prefixes, bool ta, bool ll, T time, int jobs, uint64_t budget_bytes) {
    const uint64_t segments = pc::mul(length - 1, ll ? 2 : 1), m = words.max_degree;
    const uint64_t dimension = pc::add(pc::mul(dim, ll ? 2 : 1), ta);
    if constexpr (Capacity == 20) {
        if (axis_cpu_words<T, Backward>(path, out, seeds, words, batch, dim, length, prefixes, !coefs, ta, ll, time, jobs)) return true;
        if (m > Capacity && m <= pc::normal_factorial_degree<T>)
            return prefix_suffix_cpu<T, Backward, pc::normal_factorial_degree<T>>(path, out, coefs, seeds, words, batch,
                dim, length, prefixes, ta, ll, time, jobs, budget_bytes);
    }
    if (!m || m > Capacity || segments == 1 || (m >= 8 && segments < (m + 3) / 4)) return false;

    uint64_t d = dimension;
    std::vector<uint64_t> channels, remapped;
    if (dimension > 4) {
        const auto* letters0 = words.word(0);
        channels.assign(letters0, letters0 + words.index_count);
        std::sort(channels.begin(), channels.end());
        channels.erase(std::unique(channels.begin(), channels.end()), channels.end());
        if (channels.size() * 2 <= dimension) {
            d = channels.size();
            remapped.reserve(words.index_count);
            for (uint64_t j = 0; j < words.index_count; ++j)
                remapped.push_back(std::lower_bound(channels.begin(), channels.end(), letters0[j]) - channels.begin());
        }
    }
    const bool compact = d < dimension;
    auto letters = [&](uint64_t w) {
        return compact ? static_cast<const uint64_t*>(remapped.data()) + (words.word(w) - words.word(0)) : words.word(w);
    };

    SmallScratch<int64_t, 64> lr(2 * d);
    int64_t* left = lr.data(), *right = left + d;
    std::fill_n(left, 2 * d, int64_t(-1));
    uint64_t end_rows = 0;
    for (uint64_t w = 0; w < words.count; ++w) {
        const auto depth = words.packed[w];
        if (depth < 2) continue;
        const auto* word = letters(w);
        if ((Backward || prefixes || depth > 2) && left[word[0]] < 0) left[word[0]] = int64_t(end_rows++);
        if ((Backward || !prefixes || depth == 2) && right[word[depth - 1]] < 0) right[word[depth - 1]] = int64_t(end_rows++);
    }

    // Group & sort words for deduplication and prefix/suffix cache reuse.
    struct WordRun { uint64_t start, len; };
    SmallScratch<uint64_t, 64> order(words.count);
    SmallScratch<WordRun, 64> runs(words.count);
    for (uint64_t w = 0; w < words.count; ++w) order[w] = w;
    if (words.count > 1) {
        const bool sort_suffix = !Backward && !prefixes;
        std::sort(order.data(), order.data() + words.count, [&](uint64_t a, uint64_t b) {
            const uint64_t da = words.packed[a], db = words.packed[b];
            if (da != db) return da < db;
            const uint64_t* wa = letters(a), *wb = letters(b);
            if (sort_suffix && da >= 4) {
                const uint64_t c = (da - 1) / 2;
                for (uint64_t j = da; j-- > c + 1;) if (wa[j] != wb[j]) return wa[j] < wb[j];
                for (uint64_t j = 0; j <= c; ++j) if (wa[j] != wb[j]) return wa[j] < wb[j];
                return a < b;
            }
            for (uint64_t j = 0; j < da; ++j) if (wa[j] != wb[j]) return wa[j] < wb[j];
            return a < b;
        });
    }
    uint64_t num_runs = 0;
    for (uint64_t i = 0; i < words.count;) {
        const uint64_t w0 = order[i], d0 = words.packed[w0];
        const uint64_t* l0 = letters(w0);
        uint64_t j = i + 1;
        while (j < words.count && words.packed[order[j]] == d0 && std::equal(l0, l0 + d0, letters(order[j]))) ++j;
        runs[num_runs++] = { i, j - i };
        i = j;
    }

    const uint64_t modes = (m + 1) / 2;
    const uint64_t workers = std::min<uint64_t>(jobs, pc::mul(batch, num_runs));
    const uint64_t budget = budget_bytes / sizeof(T);
    const uint64_t parts = std::min<uint64_t>(num_runs, std::max<uint64_t>(1, workers / batch));
    const uint64_t jobs_count = pc::mul(batch, parts);
    constexpr unsigned lane_count = unsigned(vec_batch_lanes<T>);
    const uint64_t padded = pc::add(segments, lane_count - 1) / lane_count * lane_count;
    const uint64_t primal_table_rows = modes * ((m + 2) / 2);
    const bool want_prefix_cache = !Backward && prefixes && num_runs > 1;
    uint64_t stripe_rows = Backward ? primal_table_rows + 2 * modes
        : (want_prefix_cache ? std::max<uint64_t>(primal_table_rows, 4 * modes) : 4 * modes);
    auto fits_striped = [&](uint64_t s_rows) {
        const uint64_t rpw = pc::add(pc::add(pc::mul(d, Backward && parts == 1 ? 2 : 1), end_rows), s_rows);
        const uint64_t sa = pc::add(pc::mul(rpw, workers), Backward && parts > 1 ? pc::mul(jobs_count, d) : 0);
        return lane_count > 1 && segments >= 2 * lane_count && segments <= 1024 && padded <= budget / sa;
    };
    bool striped = fits_striped(stripe_rows);
    bool cache_primal = Backward || (striped && want_prefix_cache);
    if (!striped && want_prefix_cache && fits_striped(4 * modes)) {
        stripe_rows = 4 * modes;
        striped = true;
        cache_primal = false;
    }
    const uint64_t n = striped ? padded : segments, size = pc::mul(d, n), tiles = (n - 1) / 128 + 1;
    const bool tiled = !striped && lane_count > 1 && n >= 128;
    const uint64_t partial_size = Backward && parts > 1 ? pc::mul(jobs_count, size) : 0;
    if (partial_size > budget) return false;
    const uint64_t allowance = (budget - partial_size) / workers;
    const uint64_t endpoints_size = pc::mul(end_rows, n);
    uint64_t per_worker = pc::add(pc::mul(size, Backward && parts == 1 ? 2 : 1), endpoints_size);
    if (per_worker > allowance) return false;
    const uint64_t saved_rows = Backward ? primal_table_rows : !prefixes ? (m - 1) / 2 + 1 : 0;
    const uint64_t state_len = Backward ? m : (m - 1) / 2 + 1;
    const uint64_t full = pc::add(256 * modes, pc::mul(128 * saved_rows, tiles));
    const bool checkpoint = saved_rows && tiles > 1 && (full > allowance - per_worker || full > (1u << 20) / sizeof(T));
    const uint64_t scratch_size = striped ? n * stripe_rows :
        checkpoint ? pc::add(pc::add(256 * modes, 128 * saved_rows), pc::mul(tiles, state_len)) : full;
    if (scratch_size > allowance - per_worker) return false;
    per_worker += scratch_size;

    std::vector<T> partial(partial_size);
    std::atomic<bool> valid{true};
    const uint64_t stripe_len = striped ? n / lane_count : 0;

    auto slot_index = [&](uint64_t s) -> uint64_t {
        if (striped) return (s % stripe_len) * lane_count + s / stripe_len;
        if (tiled && s < (n / 128) * 128) return (s / 128) * 128 + (s % (128 / lane_count)) * lane_count + (s % 128) / (128 / lane_count);
        return s;
    };

    auto write_gradient = [&](const T* sums, T* result) HWY_ATTR {
        bool finite = true;
        if (compact) std::fill_n(result, length * dim, T(0));
        if (striped && !ll) {
            for (uint64_t slot = 0; slot < d; ++slot) {
                const uint64_t c = compact ? channels[slot] : slot;
                if (ta && c + 1 == dimension) continue;
                const T* p = sums + slot * n;
                T prev = 0;
                uint64_t t = 0;
                for (unsigned lane = 0; lane < lane_count && t < segments; ++lane) {
                    const uint64_t k_end = std::min<uint64_t>(stripe_len, segments - t);
                    for (uint64_t k = 0; k < k_end; ++k, ++t) {
                        const T next = p[k * lane_count + lane];
                        T& dst = result[t * dim + c];
                        dst = compact ? dst + (prev - next) : (prev - next);
                        finite = pc::ScalarOps<T>::finite(dst) && finite;
                        prev = next;
                    }
                }
                T& last_dst = result[(length - 1) * dim + c];
                last_dst = compact ? last_dst + prev : prev;
                finite = pc::ScalarOps<T>::finite(last_dst) && finite;
            }
            return finite;
        }
        for (uint64_t slot = 0; slot < (compact ? d : dim); ++slot) {
            const uint64_t c = compact ? channels[slot] : slot;
            if (ta && c + 1 == dimension) continue;
            const uint64_t column = ll && c >= dim ? c - dim : c;
            T prev = 0;
            for (uint64_t t = 0; t < length; ++t) {
                const T next = t + 1 == length ? T(0) : compact
                    ? sums[slot * n + slot_index(ll ? 2 * t + (c < dim) : t)]
                    : (ll ? sums[c * n + slot_index(2 * t + 1)] + sums[(dim + c) * n + slot_index(2 * t)] : sums[c * n + slot_index(t)]);
                T& dst = result[t * dim + column];
                dst = compact ? dst + (prev - next) : (prev - next);
                finite = pc::ScalarOps<T>::finite(dst) && finite;
                prev = next;
            }
        }
        return finite;
    };

    auto work = [&](uint64_t begin, uint64_t end) HWY_ATTR {
        constexpr uint64_t stack_ws_cap = 2048;
        alignas(64) T stack_ws[stack_ws_cap];
        hwy::AlignedFreeUniquePtr<T[]> heap_ws;
        T* space = stack_ws;
        if (per_worker > stack_ws_cap) {
            heap_ws = hwy::AllocateAligned<T>(per_worker);
            if (!heap_ws) throw std::bad_alloc();
            space = heap_ws.get();
        }
        T* dx = space;
        T* endpoints = dx + size * (Backward && !partial_size ? 2 : 1);
        T* scratch = endpoints + endpoints_size;
        SmallScratch<T, 32> end_delta(d);

        for (uint64_t task = begin; task < end; ++task) {
            const uint64_t sample = task / parts, part = task % parts;
            T* grad = partial_size ? partial.data() + task * size : dx + size;
            const T* x = path + sample * length * dim;
            bool ok = true;

            for (uint64_t slot = 0; slot < d; ++slot) {
                const uint64_t c = compact ? channels[slot] : slot;
                T* p = left[slot] < 0 ? nullptr : endpoints + left[slot] * n;
                T* q = right[slot] < 0 ? nullptr : endpoints + right[slot] * n;
                T* dx_s = dx + slot * n;
                const T start = pc::point(x, 0, c, dim, segments, ta, ll, time);
                const T finish = pc::point(x, segments, c, dim, segments, ta, ll, time);
                end_delta[slot] = finish - start;

                const Simd<T> tag;
                constexpr unsigned lanes = unsigned(vec_batch_lanes<T>);
                uint64_t t_done = 0;
                if constexpr (lanes > 1) if (!ta && !ll && dim <= INT32_MAX / lanes && (!striped || n <= uint64_t(INT32_MAX) / dim)) {
                    const hn::RebindToSigned<Simd<T>> di;
                    using I = hn::TFromD<decltype(di)>;
                    const auto offsets = hn::Mul(hn::Iota(di, 0), hn::Set(di, I(dim * (striped ? stripe_len : 1))));
                    const auto tile_offsets = hn::Mul(hn::Iota(di, 0), hn::Set(di, I(dim * (128 / lanes))));
                    const auto v_start = hn::Set(tag, start), v_finish = hn::Set(tag, finish), v_half = hn::Set(tag, T(.5));
                    const auto v_max = hn::Set(tag, T(65536)), v_min = hn::Set(tag, T(1e-20)), v_zero = hn::Zero(tag);
                    auto good = hn::Eq(v_zero, v_zero);
                    for (; n - t_done >= lanes; t_done += lanes) {
                        const bool full_tile = tiled && t_done < (n / 128) * 128;
                        const uint64_t i = striped ? t_done / lanes : full_tile ? (t_done / 128) * 128 + (t_done % 128) / lanes : t_done;
                        const T* pos = x + i * dim + c;
                        auto a_off = full_tile ? tile_offsets : offsets, b_off = a_off;
                        if (striped && n != segments && i + (lanes - 1) * stripe_len >= segments) {
                            a_off = hn::Min(offsets, hn::Set(di, I((segments - i) * dim)));
                            b_off = hn::Min(offsets, hn::Set(di, I((segments - i - 1) * dim)));
                        }
                        const auto a = hn::GatherIndex(tag, pos, a_off), b = hn::GatherIndex(tag, pos + dim, b_off);
                        const auto v = hn::Sub(b, a), half = hn::Mul(v, v_half);
                        if (p) hn::StoreU(hn::Add(hn::Sub(a, v_start), half), tag, p + t_done);
                        if (q) hn::StoreU(hn::Add(hn::Sub(v_finish, b), half), tag, q + t_done);
                        const auto mag = hn::Abs(v);
                        good = hn::And(good, hn::And(hn::Le(mag, v_max), hn::Or(hn::Eq(v, v_zero), hn::Ge(mag, v_min))));
                        hn::StoreU(v, tag, dx_s + t_done);
                    }
                    ok = hn::AllTrue(tag, good) && ok;
                }
                for (uint64_t t = t_done; t < n; ++t) {
                    const uint64_t dst = slot_index(t);
                    if (t >= segments) {
                        dx_s[dst] = T(0);
                        if (p) p[dst] = T(0);
                        if (q) q[dst] = T(0);
                        continue;
                    }
                    const T a = pc::point(x, t, c, dim, segments, ta, ll, time);
                    const T b = pc::point(x, t + 1, c, dim, segments, ta, ll, time);
                    const T v = b - a;
                    dx_s[dst] = v;
                    if (p) p[dst] = (a - start) + T(.5) * v;
                    if (q) q[dst] = (finish - b) + T(.5) * v;
                    const T mag = std::abs(v);
                    ok = ok && mag <= T(65536) && (v == 0 || mag >= T(1e-20));
                }
            }

            if constexpr (Backward) std::fill_n(grad, size, T(0));
            StripedCache<T, Capacity> cache{};
            const uint64_t run_begin = num_runs * part / parts, run_end = num_runs * (part + 1) / parts;

            for (uint64_t r = run_begin; ok && r < run_end; ++r) {
                const uint64_t r_start = runs[r].start, r_len = runs[r].len, w0 = order[r_start];
                const uint64_t offset0 = sample * words.width + words.packed[2 * words.count + w0];
                const uint64_t* word = letters(w0);
                const unsigned depth = unsigned(words.packed[w0]);

                T merged_seeds[Capacity] = {};
                const T* saved = coefs ? coefs + offset0 : nullptr;
                const T* adjoints = nullptr;
                if constexpr (Backward) {
                    if (r_len == 1) {
                        if (coefs) adjoints = seeds + offset0;
                        else { if (depth) merged_seeds[depth - 1] = seeds[sample * words.count + w0]; adjoints = merged_seeds; }
                    } else {
                        for (uint64_t u = 0; u < r_len; ++u) {
                            const uint64_t wu = order[r_start + u], off_u = sample * words.width + words.packed[2 * words.count + wu];
                            if (coefs) {
                                for (unsigned j = 0; j < depth; ++j) {
                                    ok = ok && pc::ScalarOps<T>::finite(coefs[off_u + j]) && pc::ScalarOps<T>::finite(seeds[off_u + j]);
                                    merged_seeds[j] += seeds[off_u + j];
                                }
                            } else if (depth) {
                                const T sv = seeds[sample * words.count + wu];
                                ok = ok && pc::ScalarOps<T>::finite(sv);
                                merged_seeds[depth - 1] += sv;
                            }
                        }
                        if (!ok) break;
                        adjoints = merged_seeds;
                        saved = nullptr;
                    }
                }

                const T* p = depth >= 2 && left[word[0]] >= 0 ? endpoints + left[word[0]] * n : nullptr;
                const T* q = depth >= 2 && right[word[depth - 1]] >= 0 ? endpoints + right[word[depth - 1]] * n : nullptr;
                bool want_cache_suf = false;
                if constexpr (!Backward) if (!prefixes && depth == 4 && r + 1 < run_end) {
                    const uint64_t wn = order[runs[r + 1].start];
                    if (words.packed[wn] == 4) {
                        const uint64_t* nw = letters(wn);
                        want_cache_suf = (nw[2] == word[2] && nw[3] == word[3]);
                    }
                }

                if (striped) ok = striped_word<T, Backward, Capacity>(word, depth, unsigned(n), dx, grad, p, q,
                    end_delta.data(), saved, adjoints, Backward ? nullptr : out + offset0, prefixes, scratch,
                    cache, cache_primal, want_cache_suf);
                else ok = tiled_cpu_word<T, Backward, Capacity>(word, depth, n, dx, grad, p, q,
                    end_delta.data(), saved, adjoints, Backward ? nullptr : out + offset0, prefixes, scratch, checkpoint, tiled);

                if constexpr (!Backward) if (ok && r_len > 1) {
                    const uint64_t out_cnt = prefixes ? std::max<uint64_t>(depth, 1) : 1;
                    for (uint64_t u = 1; u < r_len; ++u)
                        std::copy_n(out + offset0, out_cnt, out + sample * words.width + words.packed[2 * words.count + order[r_start + u]]);
                }
            }

            if constexpr (Backward) {
                for (uint64_t t = 0; ok && t < size; ++t) ok = pc::ScalarOps<T>::finite(grad[t]);
                if (!partial_size) ok = write_gradient(grad, out + sample * length * dim) && ok;
            }
            if (!ok) valid.store(false, std::memory_order_relaxed);
        }
    };
    if (workers == 1) work(0, jobs_count);
    else spawn_batch_threads(jobs_count, jobs, work);
    if (!valid.load(std::memory_order_relaxed)) return false;
    if constexpr (Backward) if (partial_size) {
        for (uint64_t sample = 0; sample < batch; ++sample) {
            T* sums = partial.data() + sample * parts * size;
            for (uint64_t part = 1; part < parts; ++part)
                for (uint64_t t = 0; t < size; ++t) sums[t] += sums[part * size + t];
            if (!write_gradient(sums, out + sample * length * dim)) return false;
        }
    }
    return true;
}
