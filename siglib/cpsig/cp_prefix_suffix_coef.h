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

template<bool Reverse, bool Dual, class T>
hn::Vec<Simd<T>> striped_moment_row(const T* prev, T* next, const T* dx, unsigned previous, unsigned count,
    unsigned n, hn::Vec<Simd<T>> bias, T seed, T& endpoint);

// Integrating one word letter needs a segment scan only for the mean.
// Higher Legendre modes depend on the two neighbouring orders on the same segment.
template<bool FromRight = false, bool Dual = false, class T>
void coefficient_moment_row(const T* HWY_RESTRICT prev, T* HWY_RESTRICT next, const T* dx,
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
    for (unsigned r = 1; r < count; ++r) {
        const T* lo = prev + (r - 1) * pitch;
        const T scale = T(1) / T((4 * r + 2) * (Dual ? 4 * r - 2 : 4 * r + 6));
        T* dest = next + r * pitch;
        const T* hi = r + 1 < previous ? prev + (r + 1) * pitch : nullptr;
        for (unsigned i = 0; i < size; ++i) {
            const T upper = hi ? hi[i] : T(0);
            const T value = Dual ? lo[i] * scale - upper : lo[i] - scale * upper;
            dest[i] = (FromRight ? -value : value) * dx[i];
        }
    }
}

// Unified tiled word evaluator: handles forward prefixes, forward paired contraction,
// and reverse-mode differentiation in chronological segment order.
template<class T, bool Backward, unsigned Capacity>
bool tiled_cpu_word(const uint64_t* word, unsigned m, uint64_t n, const T* dx, T* grad,
    const T* left_mean, const T* right_mean, const T* coefs, const T* seeds, T* output, bool prefixes,
    T* memory, bool checkpoint, bool tiled) {
    constexpr unsigned tile = 128;
    const Simd<T> tag;
    constexpr unsigned lanes = unsigned(vec_batch_lanes<T>);
    using Ops = pc::ScalarOps<T>;
    if (!m) { if constexpr (!Backward) *output = 1; return true; }
    if constexpr (!Backward) if (!prefixes && m == 2 && right_mean) {
        const T* a = dx + word[0] * n;
        auto sum = hn::Zero(tag);
        uint64_t i = 0;
        if constexpr (lanes > 1) for (; n - i >= lanes; i += lanes)
            sum = hn::MulAdd(hn::LoadU(tag, a + i), hn::LoadU(tag, right_mean + i), sum);
        T total = hn::ReduceSum(tag, sum);
        for (; i < n; ++i) total += a[i] * right_mean[i];
        *output = total;
        return Ops::finite(total);
    }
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
                    const T init = Backward ? seeds[m - 2] : T(0);
                    for (unsigned i = 0; i < size; ++i) next[i] = terminal * right_mean[first + i] + init;
                    if (counts(order - 1) > 1) {
                        const T scale = T(-1. / 12.) * terminal;
                        const T* v = dx + word[order] * n + first;
                        for (unsigned i = 0; i < size; ++i) next[tile + i] = scale * v[i];
                    }
                } else {
                    coefficient_moment_row<true, true>(q, next, dx + word[order] * n + first,
                        count, counts(order - 1), size, tile, dual[order - 1], tiled);
                }
                q = next;
            }
        }
    }
    if constexpr (!Backward) {
        *output = total;
        return Ops::finite(*output);
    }
    return true;
}

// Each SIMD lane scans a contiguous time interval. Only its boundary sum crosses lanes.
template<bool Reverse, bool Dual, class T>
hn::Vec<Simd<T>> striped_moment_row(const T* prev, T* next, const T* dx, unsigned previous, unsigned count,
    unsigned n, hn::Vec<Simd<T>> bias, T seed, T& endpoint) {
    const Simd<T> tag;
    constexpr unsigned lanes = unsigned(vec_batch_lanes<T>);
    auto sum = hn::Zero(tag);
    for (unsigned t = 0; t < n; t += lanes) {
        const unsigned i = Reverse ? n - lanes - t : t;
        const auto v = hn::LoadU(tag, dx + i);
        const auto z = hn::Mul(hn::Add(hn::LoadU(tag, prev + i), bias), v);
        auto mid = hn::MulAdd(z, hn::Set(tag, T(.5)), sum);
        sum = hn::Add(sum, z);
        if (previous > 1) {
            const auto hi = hn::LoadU(tag, prev + n + i);
            constexpr T correction = (Reverse ? T(1) : T(-1)) * (Dual ? T(1) : T(1. / 12.));
            mid = hn::MulAdd(hn::Mul(hi, hn::Set(tag, correction)), v, mid);
        }
        hn::StoreU(mid, tag, next + i);
    }
    for (unsigned r = 1; r < count; ++r) {
        const auto scale = hn::Set(tag, T(1) / T((4 * r + 2) * (Dual ? 4 * r - 2 : 4 * r + 6)));
        const T* lo = prev + (r - 1) * n;
        const T* hi = r + 1 < previous ? prev + (r + 1) * n : nullptr;
        for (unsigned i = 0; i < n; i += lanes) {
            auto low = hn::LoadU(tag, lo + i);
            if (r == 1) low = hn::Add(low, bias);
            if constexpr (Dual) {
                low = hn::Mul(scale, low);
                if (hi) low = hn::Sub(low, hn::LoadU(tag, hi + i));
            } else if (hi) low = hn::NegMulAdd(scale, hn::LoadU(tag, hi + i), low);
            if constexpr (Reverse) low = hn::Neg(low);
            hn::StoreU(hn::Mul(low, hn::LoadU(tag, dx + i)), tag, next + r * n + i);
        }
    }
    for (unsigned shift = 1; shift < lanes; shift *= 2)
        sum = hn::Add(sum, Reverse ? hn::SlideDownLanes(tag, sum, shift) : hn::SlideUpLanes(tag, sum, shift));
    endpoint = seed + hn::ExtractLane(sum, Reverse ? 0 : lanes - 1);
    return hn::Add(hn::Set(tag, seed), Reverse ? hn::SlideDownLanes(tag, sum, 1) : hn::SlideUpLanes(tag, sum, 1));
}

template<class T, bool Backward, unsigned Capacity>
bool striped_word(const uint64_t* word, unsigned m, unsigned n, const T* dx, T* grad, const T* left_mean,
    const T* right_mean, const T* coefs, const T* seeds, T* out, bool prefixes, T* memory) {
    const Simd<T> tag;
    constexpr unsigned lanes = unsigned(vec_batch_lanes<T>);
    if (!m) { if constexpr (!Backward) *out = 1; return true; }
    const unsigned centre = (m - 1) / 2, width = (m + 1) / 2;
    auto count = [m](unsigned j) { return 1 + std::min(j, m - 1 - j); };
    uint64_t offsets[Capacity + 1] = {};
    hn::Vec<Simd<T>> bias[Capacity + 1];
    bias[0] = hn::Zero(tag);
    T invfact = 1;
    for (unsigned j = 0; j < m; ++j) {
        offsets[j + 1] = offsets[j] + count(j);
        if constexpr (Backward) {
            invfact /= T(j + 1);
            if ((coefs && !pc::ScalarOps<T>::finite(coefs[j])) || !pc::ScalarOps<T>::finite(seeds[j]) ||
                pc::ScalarOps<T>::tiny(seeds[j], seeds[j] * invfact)) return false;
        }
    }
    if (m == 2 && right_mean && (Backward || !prefixes)) {
        auto sum = hn::Zero(tag);
        for (unsigned i = 0; i < n; i += lanes) {
            const auto right = hn::LoadU(tag, right_mean + i);
            if constexpr (Backward) {
                const auto weight = hn::Set(tag, seeds[1]);
                T* a = grad + word[0] * n + i;
                T* b = grad + word[1] * n + i;
                hn::StoreU(hn::Add(hn::LoadU(tag, a), hn::MulAdd(weight, right, hn::Set(tag, seeds[0]))), tag, a);
                hn::StoreU(hn::MulAdd(weight, hn::LoadU(tag, left_mean + i), hn::LoadU(tag, b)), tag, b);
            } else sum = hn::MulAdd(hn::LoadU(tag, dx + word[0] * n + i), right, sum);
        }
        if constexpr (!Backward) { *out = hn::ReduceSum(tag, sum); return pc::ScalarOps<T>::finite(*out); }
        return true;
    }
    const bool all = !Backward && prefixes;
    T* p = memory;
    std::fill_n(p, n, T(1));
    T total = 0;
    const unsigned last = Backward ? m - 1 : all ? m : centre;
    for (unsigned j = 1; j <= last; ++j) {
        T* next = Backward ? memory + offsets[j] * n : memory + (j % 2) * width * n;
        if (j == 1 && left_mean && !all) {
            std::copy_n(left_mean, n, next);
            if (count(1) > 1) std::copy_n(dx + word[0] * n, n, next + n);
            bias[j] = hn::Zero(tag);
        } else bias[j] = striped_moment_row<false, false>(p, next, dx + word[j - 1] * n, count(j - 1),
            j == m ? 1 : count(j), n, bias[j - 1], T(0), total);
        if (all) {
            if (!pc::ScalarOps<T>::finite(total)) return false;
            out[j - 1] = total;
        }
        p = next;
    }
    if (all) return true;
    T* work = Backward ? memory + offsets[m] * n : memory + 2 * width * n;
    T* q = work;
    const T terminal = Backward ? seeds[m - 1] : T(1);
    std::fill_n(q, n, terminal);
    auto right_bias = hn::Zero(tag);
    for (unsigned j = m; j > 0; --j) {
        const unsigned order = j - 1;
        if constexpr (Backward) p = memory + offsets[order] * n;
        if (Backward || order == centre) {
            T* dg = Backward ? grad + word[order] * n : nullptr;
            auto sum = hn::Zero(tag);
            for (unsigned i = 0; i < n; i += lanes) {
                auto dot = hn::Mul(hn::Add(hn::LoadU(tag, p + i), bias[order]),
                    hn::Add(hn::LoadU(tag, q + i), right_bias));
                for (unsigned r = 1; r < count(order); ++r)
                    dot = hn::MulAdd(hn::LoadU(tag, p + r * n + i), hn::LoadU(tag, q + r * n + i), dot);
                if constexpr (Backward) hn::StoreU(hn::Add(hn::LoadU(tag, dg + i), dot), tag, dg + i);
                else sum = hn::MulAdd(dot, hn::LoadU(tag, dx + word[centre] * n + i), sum);
            }
            if constexpr (!Backward) {
                *out = hn::ReduceSum(tag, sum);
                return pc::ScalarOps<T>::finite(*out);
            }
        }
        if (order) {
            T* next = q == work ? work + width * n : work;
            const T initial = Backward ? seeds[order - 1] : T(0);
            if (j == m && right_mean) {
                for (unsigned i = 0; i < n; ++i) next[i] = terminal * right_mean[i] + initial;
                if (count(order - 1) > 1) {
                    const T scale = T(-1. / 12.) * terminal;
                    for (unsigned i = 0; i < n; ++i) next[n + i] = scale * dx[word[order] * n + i];
                }
                right_bias = hn::Zero(tag);
            } else right_bias = striped_moment_row<true, true>(q, next, dx + word[order] * n, count(order),
                count(order - 1), n, right_bias, initial, total);
            q = next;
        }
    }
    return true;
}

template<class T, bool Backward>
bool axis_cpu_words(const T* path, T* out, const T* seeds, const pc::Words& words,
    uint64_t batch, uint64_t dim, uint64_t length, bool prefixes, bool terminal, bool ta, bool ll, T time, int jobs) {
    for (uint64_t w = 0; w < words.count; ++w) {
        const auto* letters = words.word(w);
        for (uint64_t j = 1; j < words.packed[w]; ++j) if (letters[j] != letters[0]) return false;
    }
    std::vector<uint64_t> channels;
    if (dim > 1) {
        for (uint64_t w = 0; w < words.count; ++w) if (words.packed[w]) {
            const uint64_t c = words.word(w)[0];
            if (!(ta && c == dim * (ll ? 2 : 1))) channels.push_back(c % dim);
        }
        std::sort(channels.begin(), channels.end());
        channels.erase(std::unique(channels.begin(), channels.end()), channels.end());
    }
    const uint64_t stride = length * dim;
    std::atomic<bool> valid{true};
    auto work = [&](uint64_t begin, uint64_t end) HWY_ATTR {
        const Simd<T> tag;
        constexpr unsigned lanes = unsigned(vec_batch_lanes<T>);
        for (uint64_t b = begin; b < end; ++b) {
            const T* x = path + b * stride;
            bool ok = true;
            if (dim == 1 || channels.size() == dim) {
                auto finite = hn::Eq(hn::Zero(tag), hn::Zero(tag));
                uint64_t i = 0;
                for (; stride - i >= lanes; i += lanes)
                    finite = hn::And(finite, hn::Le(hn::Abs(hn::LoadU(tag, x + i)), hn::Set(tag, pc::ScalarOps<T>::maximum)));
                for (; i < stride; ++i) ok = ok && pc::ScalarOps<T>::finite(x[i]);
                ok = ok && hn::AllTrue(tag, finite);
            } else for (const auto c : channels)
                for (uint64_t i = c; i < stride; i += dim) ok = ok && pc::ScalarOps<T>::finite(x[i]);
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
    uint64_t batch, uint64_t dim, uint64_t length, bool prefixes, bool ta, bool ll, T time, int jobs) {
    const uint64_t segments = pc::mul(length - 1, ll ? 2 : 1), m = words.max_degree;
    const uint64_t dimension = pc::add(pc::mul(dim, ll ? 2 : 1), ta);
    if constexpr (Capacity == 20) {
        if (axis_cpu_words<T, Backward>(path, out, seeds, words, batch, dim, length, prefixes, !coefs, ta, ll, time, jobs)) return true;
        // Above these degrees even the reciprocal factorial enters the subnormal range.
        if (m > Capacity && m <= pc::normal_factorial_degree<T>)
            return prefix_suffix_cpu<T, Backward, pc::normal_factorial_degree<T>>(path, out, coefs, seeds, words, batch,
                dim, length, prefixes, ta, ll, time, jobs);
    }
    if (!m || m > Capacity || segments == 1 || (m >= 8 && segments < (m + 3) / 4)) return false;
    uint64_t d = dimension;
    std::vector<uint64_t> channels, remapped;
    if (dimension > 4) {
        const auto* letters = words.word(0);
        channels.assign(letters, letters + words.index_count);
        std::sort(channels.begin(), channels.end());
        channels.erase(std::unique(channels.begin(), channels.end()), channels.end());
        if (channels.size() * 2 <= dimension) {
            d = channels.size();
            remapped.reserve(words.index_count);
            for (uint64_t j = 0; j < words.index_count; ++j)
                remapped.push_back(std::lower_bound(channels.begin(), channels.end(), letters[j]) - channels.begin());
        }
    }
    const bool compact = d < dimension;
    auto letters = [&](uint64_t w) {
        return compact ? static_cast<const uint64_t*>(remapped.data()) + (words.word(w) - words.word(0)) : words.word(w);
    };
    std::vector<int64_t> left(d, -1), right(d, -1);
    uint64_t end_rows = 0;
    if (Backward || !prefixes) for (uint64_t w = 0; w < words.count; ++w) {
        const auto depth = words.packed[w];
        if (depth < 2) continue;
        const auto* word = letters(w);
        if ((Backward || depth > 2) && left[word[0]] < 0) left[word[0]] = end_rows++;
        if (right[word[depth - 1]] < 0) right[word[depth - 1]] = end_rows++;
    }
    const uint64_t modes = (m + 1) / 2;
    const uint64_t workers = std::min<uint64_t>(jobs, pc::mul(batch, words.count));
    const uint64_t budget = pc::workspace_limit() / sizeof(T);
    const uint64_t parts = std::min<uint64_t>(words.count, std::max<uint64_t>(1, workers / batch));
    const uint64_t jobs_count = pc::mul(batch, parts);
    constexpr unsigned lane_count = unsigned(vec_batch_lanes<T>);
    const uint64_t padded = pc::add(segments, lane_count - 1) / lane_count * lane_count;
    const uint64_t stripe_rows = Backward ? modes * ((m + 2) / 2) + 2 * modes : 4 * modes;
    const uint64_t rows_per_worker = pc::add(pc::add(pc::mul(d, Backward && parts == 1 ? 2 : 1), end_rows), stripe_rows);
    const uint64_t stripe_all = pc::add(pc::mul(rows_per_worker, workers), Backward && parts > 1 ? pc::mul(jobs_count, d) : 0);
    const bool striped = lane_count > 1 && segments >= 4 * lane_count && !ta && !ll &&
        segments <= 1024 && padded <= INT32_MAX / dim && padded <= budget / stripe_all;
    const uint64_t n = striped ? padded : segments, size = pc::mul(d, n), tiles = (n - 1) / 128 + 1;
    const bool tiled = !striped && lane_count > 1 && n >= 128 && (ta || ll || dim <= INT32_MAX / 128);
    // Different word partitions have independent increment gradients.
    const uint64_t partial_size = Backward && parts > 1 ? pc::mul(jobs_count, size) : 0;
    if (partial_size > budget) return false;
    const uint64_t allowance = (budget - partial_size) / workers;
    const uint64_t endpoints_size = pc::mul(end_rows, n);
    uint64_t per_worker = pc::add(pc::mul(size, Backward && parts == 1 ? 2 : 1), endpoints_size);
    if (per_worker > allowance) return false;
    const uint64_t saved_rows = Backward ? modes * ((m + 2) / 2) : !prefixes ? (m - 1) / 2 + 1 : 0;
    const uint64_t state_len = Backward ? m : (m - 1) / 2 + 1;
    const uint64_t full = pc::add(256 * modes, pc::mul(128 * saved_rows, tiles));
    const bool checkpoint = saved_rows && tiles > 1 && (full > allowance - per_worker || full > (1u << 20) / sizeof(T));
    const uint64_t scratch_size = striped ? n * stripe_rows :
        checkpoint ? pc::add(pc::add(256 * modes, 128 * saved_rows), pc::mul(tiles, state_len)) : full;
    if (scratch_size > allowance - per_worker) return false;
    per_worker += scratch_size;
    std::vector<T> partial(partial_size);
    std::atomic<bool> valid{true};
    auto slot_index = [&](uint64_t s) {
        if (striped) return (s % (n / lane_count)) * lane_count + s / (n / lane_count);
        if (tiled && s < n / 128 * 128) return s / 128 * 128 + s % (128 / lane_count) * lane_count + s % 128 / (128 / lane_count);
        return s;
    };
    auto write_gradient = [&](const T* sums, T* result) HWY_ATTR {
        bool finite = true;
        if (compact) {
            std::fill_n(result, length * dim, T(0));
            for (uint64_t slot = 0; slot < d; ++slot) {
                const uint64_t c = channels[slot];
                if (ta && c + 1 == dimension) continue;
                const uint64_t column = ll && c >= dim ? c - dim : c;
                T prev = 0;
                for (uint64_t t = 0; t < length; ++t) {
                    const T next = t + 1 == length ? T(0) : sums[slot * n + slot_index(ll ? 2 * t + (c < dim) : t)];
                    T& dst = result[t * dim + column];
                    dst += prev - next;
                    finite = pc::ScalarOps<T>::finite(dst) && finite;
                    prev = next;
                }
            }
            return finite;
        }
        for (uint64_t c = 0; c < dim; ++c) {
            const T* p = sums + c * n;
            T prev = 0;
            for (uint64_t t = 0; t < length; ++t) {
                const T next = t + 1 == length ? T(0) : ll ? p[slot_index(2 * t + 1)] + sums[(dim + c) * n + slot_index(2 * t)] : p[slot_index(t)];
                result[t * dim + c] = prev - next;
                finite = pc::ScalarOps<T>::finite(result[t * dim + c]) && finite;
                prev = next;
            }
        }
        return finite;
    };
    auto work = [&](uint64_t begin, uint64_t end) HWY_ATTR {
        auto space = hwy::AllocateAligned<T>(per_worker);
        if (!space) throw std::bad_alloc();
        T* dx = space.get();
        T* endpoints = dx + size * (Backward && !partial_size ? 2 : 1);
        T* scratch = endpoints + endpoints_size;
        for (uint64_t task = begin; task < end; ++task) {
            const uint64_t sample = task / parts, part = task % parts;
            T* grad = partial_size ? partial.data() + task * size : dx + size;
            const T* x = path + sample * length * dim;
            bool ok = true;
            for (uint64_t slot = 0; slot < d; ++slot) {
                const uint64_t c = compact ? channels[slot] : slot;
                T* p = left[slot] < 0 ? nullptr : endpoints + left[slot] * n;
                T* q = right[slot] < 0 ? nullptr : endpoints + right[slot] * n;
                const T start = pc::point(x, 0, c, dim, segments, ta, ll, time);
                const T finish = pc::point(x, segments, c, dim, segments, ta, ll, time);
                uint64_t t = 0;
                const Simd<T> tag;
                constexpr unsigned lanes = unsigned(vec_batch_lanes<T>);
                if constexpr (lanes > 1) if (!ta && !ll && dim <= INT32_MAX / lanes) {
                    const hn::RebindToSigned<Simd<T>> di;
                    using I = hn::TFromD<decltype(di)>;
                    const auto offsets = hn::Mul(hn::Iota(di, 0), hn::Set(di, I(dim * (striped ? n / lanes : 1))));
                    const auto tile_offsets = hn::Mul(hn::Iota(di, 0), hn::Set(di, I(dim * (128 / lanes))));
                    auto good = hn::Eq(hn::Zero(tag), hn::Zero(tag));
                    for (; n - t >= lanes; t += lanes) {
                        const bool full_tile = tiled && t < n / 128 * 128;
                        const uint64_t i = striped ? t / lanes : full_tile ? t / 128 * 128 + t % 128 / lanes : t;
                        const T* pos = x + i * dim + c;
                        auto a_offsets = full_tile ? tile_offsets : offsets, b_offsets = a_offsets;
                        if (striped && n != segments && i + (lanes - 1) * (n / lanes) >= segments) {
                            a_offsets = hn::Min(offsets, hn::Set(di, I((segments - i) * dim)));
                            b_offsets = hn::Min(offsets, hn::Set(di, I((segments - i - 1) * dim)));
                        }
                        const auto a = hn::GatherIndex(tag, pos, a_offsets), b = hn::GatherIndex(tag, pos + dim, b_offsets);
                        const auto v = hn::Sub(b, a);
                        const auto half = hn::Mul(v, hn::Set(tag, T(.5)));
                        if (p) hn::StoreU(hn::Add(hn::Sub(a, hn::Set(tag, start)), half), tag, p + t);
                        if (q) hn::StoreU(hn::Add(hn::Sub(hn::Set(tag, finish), b), half), tag, q + t);
                        const auto mag = hn::Abs(v);
                        good = hn::And(good, hn::And(hn::Le(mag, hn::Set(tag, T(65536))),
                            hn::Or(hn::Eq(v, hn::Zero(tag)), hn::Ge(mag, hn::Set(tag, T(1e-20))))));
                        hn::StoreU(v, tag, dx + slot * n + t);
                    }
                    ok = hn::AllTrue(tag, good) && ok;
                }
                for (; t < n; ++t) {
                    const uint64_t dst = slot_index(t);
                    const T a = pc::point(x, t, c, dim, segments, ta, ll, time);
                    const T b = pc::point(x, t + 1, c, dim, segments, ta, ll, time);
                    const T v = b - a;
                    if (p) p[dst] = (a - start) + T(.5) * v;
                    if (q) q[dst] = (finish - b) + T(.5) * v;
                    dx[slot * n + dst] = v;
                    ok = ok && std::abs(v) <= T(65536) && (v == 0 || std::abs(v) >= T(1e-20));
                }
            }
            if constexpr (Backward) std::fill_n(grad, size, T(0));
            for (uint64_t w = words.count * part / parts; ok && w < words.count * (part + 1) / parts; ++w) {
                const uint64_t offset = sample * words.width + words.packed[2 * words.count + w];
                const uint64_t* word = letters(w);
                const unsigned depth = unsigned(words.packed[w]);
                T terminal[Capacity] = {};
                const T* saved = coefs ? coefs + offset : nullptr;
                const T* adjoints = nullptr;
                if constexpr (Backward) {
                    if (coefs) adjoints = seeds + offset;
                    else {
                        if (depth) terminal[depth - 1] = seeds[sample * words.count + w];
                        adjoints = terminal;
                    }
                }
                const T* p = depth >= 2 && left[word[0]] >= 0 ? endpoints + left[word[0]] * n : nullptr;
                const T* q = depth >= 2 && right[word[depth - 1]] >= 0 ? endpoints + right[word[depth - 1]] * n : nullptr;
                if (striped) ok = striped_word<T, Backward, Capacity>(word, depth, unsigned(n), dx, grad, p, q,
                    saved, adjoints, Backward ? nullptr : out + offset, prefixes, scratch);
                else ok = tiled_cpu_word<T, Backward, Capacity>(word, depth, n, dx, grad, p, q,
                    saved, adjoints, Backward ? nullptr : out + offset, prefixes, scratch, checkpoint, tiled);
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
