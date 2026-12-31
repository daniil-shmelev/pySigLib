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

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace signature_method {

enum Method { standard = 0, prefix_suffix = 1, automatic = 2 };

// The prefix-suffix method only computes the full path, so a stream uses the standard method.
inline int select_stream(int method, bool stream) {
    if (stream && method == prefix_suffix)
        throw std::invalid_argument("the prefix-suffix signature method cannot stream");
    return stream ? standard : method;
}

inline uint64_t tensor_width(uint64_t dimension, uint64_t degree, uint64_t segments, uint64_t limit) {
    const uint64_t max_power = limit / dimension, max_half_power = limit / segments;
    uint64_t width = 1;
    for (uint64_t k = 1; k <= degree; ++k) {
        if (width > max_power) return 0;
        width *= dimension;
        if (k == (degree + 1) / 2 && width > max_half_power) return 0;
    }
    return width;
}

template<class T>
bool use_prefix_suffix_cuda_quadratic(uint64_t batch, uint64_t dimension, uint64_t segments, bool backward) {
    constexpr bool fp64 = std::is_same_v<T, double>;
    if constexpr (fp64) {
        if (!backward && batch <= 4 && segments <= 8192) {
            if (segments >= 2048 && (dimension <= 4 || dimension == 8)) return true;
            if (dimension >= 48 && dimension <= 128 && segments >= 1024 && segments <= 4096) return true;
        }
        return false;
    }
    if (batch > 128)
        return backward && batch <= 256 && segments <= 64 && dimension >= 96 && dimension <= 128;

    if (!backward && batch <= 4 && segments >= 2048 && segments <= 8192 && dimension == 8) return true;
    if (segments > 4096) return false;
    if (dimension == 4 && batch >= 16 && batch <= 32 && segments >= 2048) return true;
    if (dimension < 48 || dimension > 128) return false;
    if (!backward)
        return (batch <= 4 && dimension >= 96 && segments >= 1024)
            || (dimension >= 64 && batch >= 16 && segments >= 256)
            || (dimension >= 96 && batch >= (dimension == 128 ? 8 : 16) && segments >= 256);
    if (dimension >= 64 && batch > 16 && segments >= 128) return true;
    return (dimension >= 96 && batch >= 64) || (dimension == 128 && batch >= 8 && segments >= 256);
}

template<class T>
bool use_prefix_suffix_cuda_cubic(uint64_t batch, uint64_t dimension, uint64_t segments, bool backward) {
    constexpr bool fp64 = std::is_same_v<T, double>;
    if (!backward && batch <= 4 && segments <= 8192) {
        if (segments >= 3072 && ((dimension == 5 && batch == 1) || (!fp64 && (dimension == 3 || dimension == 4))))
            return true;
        if (fp64 && segments >= 2048 && (dimension <= 4 || dimension == 8)) return true;
    }
    if (segments > 4096 || batch > 32) return false;
    if (backward && dimension >= 48 && dimension <= 64 && segments >= 64 && segments <= 1024) return true;
    if (batch < 8) return false;
    if (backward)
        return (dimension >= 12 && dimension <= 24 && segments >= (fp64 ? 64ULL : 96ULL))
            || (!fp64 && dimension >= 8 && dimension < 12 && segments >= (batch >= 16 ? 256ULL : 512ULL));
    return (dimension == 8 && segments >= 1536 && (!fp64 || batch <= 16))
        || (fp64 && ((dimension == 12 && batch <= 16 && segments >= 512)
            || (dimension == 16 && segments >= 256) || (dimension >= 20 && dimension <= 24 && segments >= 768)));
}

template<class T>
bool use_prefix_suffix_cuda(uint64_t batch, uint64_t dimension, uint64_t length, uint64_t degree, bool backward) {
    const uint64_t segments = length - 1;
    if (degree == 2) return use_prefix_suffix_cuda_quadratic<T>(batch, dimension, segments, backward);
    if (degree == 3 && use_prefix_suffix_cuda_cubic<T>(batch, dimension, segments, backward)) return true;
    if (dimension == 3 && batch <= 4 && degree >= 6 && degree <= 10 && segments <= 32768) {
        if constexpr (std::is_same_v<T, float>) {
            if (backward && segments >= 128) {
                if (degree == 6) return batch <= 2 || segments >= 512;
                if (degree == 7 && batch == 1) return true;
                // Above the scan workspace limit the higher degrees use a different factor builder.
                if (degree == 10) return segments >= 256 && (batch <= 2 || segments <= 12288);
                return segments >= 1024 && (degree != 9 || segments <= 24576);
            }
            if (!backward && degree >= 8 && segments >= 1024) return true;
            if (!backward && batch == 1 && degree == 7 && segments >= 4096) return true;
            if (!backward && segments >= 8192) return batch == 1 || (degree == 8 && batch == 2);
        } else if (segments >= 8192 && degree <= 8) return true;
    }
    if constexpr (std::is_same_v<T, float>) {
        if (dimension == 2 && degree >= 12 && segments >= 512 && segments <= 4096 && batch <= 32) return true;
        const uint64_t min_segments = batch >= 16 ? 128 : 256;
        if (backward && degree == 4 && batch >= 8 && segments <= 4096
            && dimension == 8 && segments >= 2 * min_segments) return true;
    }
    if (segments > 4096 || dimension > 32 || (batch > 128 && (dimension > 4 || segments < 128 || degree < 6)))
        return false;
    const uint64_t width = tensor_width(dimension, degree, segments, 1ULL << 24);
    if (!width) return false;
    const bool grouped = (dimension <= 4 || dimension == 6 || dimension == 8 || dimension == 10
        || dimension == 12 || dimension == 16 || dimension == 24 || dimension == 32)
        && degree >= (dimension <= 4 ? 6 : 4) && degree <= (dimension <= 4 ? 16 : (dimension == 6 ? 9 : 8));
    const bool dimension_six_tree = dimension == 6 && degree >= 7 && degree <= 9;
    const uint64_t work = batch <= UINT64_MAX / segments ? batch * segments : UINT64_MAX;
    if constexpr (std::is_same_v<T, double>) {
        if (batch <= 32 && segments >= 64) {
            if (dimension == 2 && degree >= (backward ? 10 : 12)) return true;
            if (!backward && dimension == 4 && (degree >= 8 || (degree >= 6 && segments >= 256))) return true;
        }
    }
    if (batch >= 8 && segments >= 128 && dimension <= 4) {
        if constexpr (std::is_same_v<T, double>) {
            if ((dimension == 2 && degree >= 12)
                || (dimension == 3 && degree >= (backward ? 6 : 8))
                || (dimension == 4 && degree >= (backward ? 6 : 7))) return true;
        } else if (backward) {
            if (dimension == 2 && degree >= 12 && segments >= 512) return true;
            if (dimension == 3 && ((degree >= 10 && segments >= 256)
                || (degree >= 8 && segments >= 512))) return true;
            if (dimension == 4 && (degree >= 8 || (degree >= 6 && segments >= 512))) return true;
        } else if (segments >= 256 && ((dimension == 3 && degree >= 11)
            || (dimension == 4 && degree >= (batch > 32 || segments >= 512 ? 8 : 9)))) return true;
    }
    if (batch > 128) return false;
    if (!backward && dimension == 3 && ((degree >= 13 && segments >= 128)
        || (std::is_same_v<T, double> && batch >= 8 && degree >= 10))) return true;
    if constexpr (std::is_same_v<T, double>) {
        if (dimension == 3 && batch <= 8 && segments >= 128 && degree >= 6 && degree <= 8) {
            if (backward || degree == 8 || segments >= 512) return true;
            if (degree == 7 && batch >= 4 && segments >= 256) return true;
        }
    }
    if (batch >= 8 && batch <= 32 && segments >= 128) {
        if constexpr (std::is_same_v<T, double>) {
            if (!backward && ((dimension == 3 && (degree == 6 || (degree == 7 && segments >= 256)))
                || (dimension == 4 && degree == 5 && batch >= 16 && segments >= 512))) return true;
        }
        if (backward && dimension == 3 && segments >= 256 && (degree == 5 || (degree == 4 && batch == 32))) return true;
    }
    if (backward) {
        if (dimension == 5 && degree == 5 && segments >= 96) return true;
        if (degree == 3 && dimension >= 12 && dimension <= 24 && batch <= 4 && segments >= 512)
            return std::is_same_v<T, float> && dimension >= 16 && batch >= 2;
        if (!grouped && dimension >= 5 && dimension <= 12 && batch >= 16
            && segments >= 256 && width >= 1728)
            return true;
        if (dimension >= 8 && dimension <= 12 && degree >= 4 && segments >= 1024
            && ((batch <= 4 && width >= 10000) || (std::is_same_v<T, float> && batch >= 8 && width >= 4096)))
            return true;
    }
    if constexpr (std::is_same_v<T, double>) {
        if (dimension == 3 && degree >= 12 && degree <= 14 && batch >= 2 && batch <= 16
            && segments >= 128 && segments <= 512) return true;
        if (!backward && dimension > 4 && degree >= 4 && !grouped && work >= 256 && width >= 32768)
            return true;
        if (!backward && dimension == 5 && degree >= 5 && batch <= 32 && segments >= 128)
            return true;
        if (!backward && dimension == 3 && degree >= 9 && batch <= 4
            && (segments >= 1024 || (degree >= 10 && segments >= 128))) return true;
        if (!backward) {
            if (dimension_six_tree) return degree == 7 && batch >= 4 && segments >= 128;
            return dimension > 4 && degree >= 4 && work >= 512 && ((!grouped && width >= 4096)
                || (width >= 131072 && degree * (degree - 1) >= 3 * dimension));
        }
        if (batch <= 32 && dimension == 2 && degree >= 14 && segments < 64)
            return false;
        if (batch <= 32 && dimension_six_tree && segments <= 64) return false;
        if (dimension == 2)
            return degree >= (batch <= 4 ? 10 : 12) && (segments >= 128 || width >= 16384 || batch >= 8)
                && (batch <= 32 || width >= 65536);
        if (dimension == 3) {
            if (batch <= 4 && degree == 4 && segments >= 512) return true;
            if (batch >= 4 && segments < 128) {
                if (degree == 7 && segments >= 32 && (segments >= 64 || work >= 512)) return true;
                if ((degree == 8 && work >= 256) || (degree == 9 && work >= 128)) return true;
            }
            return degree >= (batch <= 4 ? 8 : 9) && (degree >= 10 || segments >= 64);
        }
        if (dimension == 4)
            return degree >= 5 && (segments >= 64 || work >= 512 || width >= 65536);
        return (batch <= 32 && segments >= 64 && degree >= 4 && width >= 625)
            || (width >= 4096 && (batch <= 32 || width >= 16384));
    }
    if (!backward) return !(dimension_six_tree && segments >= 64)
        && dimension > 4 && segments >= 256 && width >= 65536 && batch * width >= 2097152 && work >= 512;
    if (!grouped) return width >= 4096 && work >= 128;
    if (dimension == 2) return false;
    if (dimension == 3) return width >= 196608 && (work >= 512 || (width >= 1048576 && work >= 128));
    if (dimension == 4) return width >= 65536 && work >= 128;
    if (dimension_six_tree && ((degree == 7 && (segments < 128 || work < 2048))
        || (degree == 8 && (segments < 64 || batch < 8)))) return false;
    return (segments >= 64 || width >= 262144) && ((width >= 65536 && work >= 128)
        || (dimension >= 8 && width >= 32768 && work >= 4096));
}

template<class T>
bool use_prefix_suffix_augmented(uint64_t batch, uint64_t dimension, uint64_t length, uint64_t degree,
    bool time_aug, bool lead_lag, bool cuda, bool backward, int cpu_jobs) {
    if (dimension > 6 || length > 4097 || degree > 12) return false;
    const uint64_t d = dimension * (1 + lead_lag) + time_aug, n = (length - 1) * (1 + lead_lag);
    if (!cuda && d >= 5)
        return d <= 8 && n >= 64 && tensor_width(d, degree, n, n >= 128 ? 1ULL << 23 : 1ULL << 20) > 4096;
    if (cuda && batch >= 2 && batch <= 32) {
        if constexpr (std::is_same_v<T, double>) {
            if (degree == 4 && d >= 5 && n >= 128) return true;
            if (d == 4 && degree == 6 && n >= 256) return true;
        } else if (backward && lead_lag && degree == 4 && d >= 6 && n >= 192 && batch >= 16) {
            return true;
        }
    }
    if (length < 65 || degree < 5) return false;
    const bool wide = d == 5 && (degree == 7 || degree == 8);
    if (wide && n >= 256) return true;
    if (batch < 2 || batch > 32 || n < 128) return false;
    if (n > 2048) return lead_lag && !time_aug && d == 4 && (degree == 7 || degree == 8)
        && batch <= 8 && (!cuda || backward || std::is_same_v<T, double>);
    const bool deep = (d == 2 && degree == 12) || (d == 3 && degree >= 8 && degree <= 10)
        || (d == 4 && degree >= 7 && degree <= 8) || wide || (d == 6 && degree == 7);
    if (time_aug && !lead_lag && d == 3 && batch >= 8 && (degree == 6 || degree == 7)) {
        if (n <= 512 && cuda && std::is_same_v<T, double>) return true;
        if (!cuda && degree == 7 && n <= 1024 && (cpu_jobs != 1 || std::is_same_v<T, double>)) return true;
    }
    if (lead_lag && !time_aug && d == 4 && n >= 256 && n <= 1024 && (degree == 5 || degree == 6)) {
        if (degree == 6 && batch >= 4 && batch <= 16) {
            if (cuda) return std::is_same_v<T, double> || (backward && batch >= 8 && n >= 384);
            if (cpu_jobs == 1) return true;
            return std::is_same_v<T, float> ? n <= 768 : n <= 384 && batch <= 8;
        }
        if (cuda && std::is_same_v<T, double> && batch >= 8 && n <= 512) return true;
    }
    if (cuda && std::is_same_v<T, float>) {
        if (!backward) return false;
        if (time_aug && !lead_lag && d == 3 && batch == 8 && n >= 512 && n <= 1024
            && degree >= 6 && degree <= 8) return true;
        if (d == 3 && degree == 8) return (lead_lag && batch >= 8 && n >= 512)
            || (n >= 1024 && (!lead_lag || batch >= 4));
        return deep || (d == 4 && degree == 5 && n >= 512);
    }
    return deep || (d == 3 && degree == 6 && n >= 256 && cuda)
        || (d == 4 && degree == 5 && n >= 256 && cuda && backward);
}

template<class T>
bool use_prefix_suffix_long(uint64_t batch, uint64_t dimension, uint64_t length, uint64_t degree,
    bool cuda, bool backward, int cpu_jobs) {
    if (cuda && batch <= 4) {
        if constexpr (std::is_same_v<T, float>) {
            if (backward && dimension == 3 && degree == 9 && length >= 24577 && length <= 65537) return true;
            if (backward && batch <= 2 && length > 131074 && length <= 262146
                && ((dimension == 2 && degree == 12) || (dimension == 3 && degree == 8))) return true;
        } else if (dimension == 3 && degree == 9 && length >= 8193 && length <= 65537) return true;
    }
    if (!cuda && cpu_jobs != 1 && batch == 1 && dimension == 3 && degree == 8
        && length > 131074 && length <= (1ULL << 22) + 1) return true;
    if (batch <= 2 && length <= 131074) {
        if (dimension == 2 && degree == 12 && length >= 16385) return true;
        if ((cuda || cpu_jobs != 1) && dimension == 3
            && (degree == 10 || degree == 12 || (degree == 8 && length >= 32769))) return true;
    }
    return !cuda && batch <= 4 && dimension == 3 && length <= 32769
        && degree >= 6 && degree <= 8 && (backward || degree == 8 || (degree == 7 && std::is_same_v<T, float>));
}

template<class T>
inline bool use_prefix_suffix_cpu_backward(uint64_t batch, uint64_t dimension, uint64_t segments, uint64_t degree, int cpu_jobs) {
    if (dimension <= 1) return false;
    if (degree == 4 && dimension <= 10) {
        constexpr bool fp64 = std::is_same_v<T, double>;
        const uint64_t min_batch = fp64 ? 2ULL : 4ULL;
        if (batch >= min_batch) {
            if (cpu_jobs == 1) return false;
            if (dimension <= 4 && batch >= 8) return false;
            if (dimension == 5 && (fp64 ? batch >= 8 : (batch >= 64 || segments <= 256))) return false;
            if (batch >= 64) return false;
        }
    }
    const uint64_t limit = dimension <= 8 && segments >= 128 ? 1ULL << 23 : 1ULL << 20;
    const uint64_t width = tensor_width(dimension, degree, segments, limit);
    if (!width) return false;
    if (width >= (batch >= 8 ? 729ULL : 2048ULL)) return true;

    // Use the size of the prefix and suffix scans to account for long, narrow paths.
    uint64_t scan_elements = segments;
    for (uint64_t k = 0; k < (degree + 1) / 2; ++k) scan_elements *= dimension;
    return scan_elements >= (batch <= 32 && segments >= 128 ? 1152ULL : 2048ULL);
}

template<class T>
bool use_prefix_suffix_cpu(uint64_t batch, uint64_t dimension, uint64_t length, uint64_t degree,
    bool backward, int cpu_jobs) {
    const uint64_t segments = length - 1;
    if (batch > 32 && (dimension > 4 || segments < 128 || degree < 6)) return false;
    if (degree == 2)
        return dimension >= 4 && dimension <= 64
            && (segments >= 2048 || (!backward && dimension >= 32 && segments * dimension >= 4096));
    if (dimension > 32) return false;
    if (degree == 3 && dimension <= 24 && segments >= 256) {
        if (backward && batch >= 8 && dimension <= (cpu_jobs == 1 ? 8ULL : 6ULL)) return false;
        if (dimension >= 12 || (backward && dimension >= 4)) return true;
        if (dimension >= 8 && segments >= (batch >= 8 ? 1024ULL : 3072ULL)) return true;
    }
    const bool deep = dimension <= 8 && segments >= 128;
    const uint64_t width = tensor_width(dimension, degree, segments, deep ? 1ULL << 23 : 1ULL << 20);
    if (!width) return false;
    if (backward)
        return (batch >= 8 && width >= 729) || (std::is_same_v<T, float> && width >= 2048);
    if (batch > 32)
        return degree >= (dimension == 2 ? 12 : dimension == 3 ? 7 : 6);
    const bool narrow_batch = dimension <= 3 || (dimension <= 8 && segments >= 64 && width > 4096)
        || (dimension == 8 && segments >= 96);
    if (batch >= 8 && width >= (narrow_batch ? 4096ULL : 32768ULL)) return true;
    if (deep && (dimension == 3 || dimension == 4)) {
        if (dimension == 3 && degree == 7 && segments >= 256) {
            if constexpr (std::is_same_v<T, float>) return cpu_jobs != 1 || batch < 8 || segments >= 512;
            return segments <= 512 || (batch <= 8 && segments >= 1024);
        }
        if (degree >= (dimension == 3 ? 8 : 6)) return true;
    }
    if (deep && dimension == 2 && degree >= 12) return true;
    return (deep && width >= 32768) || (std::is_same_v<T, float> && width >= 131072);
}

template<class T>
bool use_prefix_suffix(int method, uint64_t ps_split, uint64_t batch, uint64_t dimension,
    uint64_t length, uint64_t degree, bool time_aug, bool lead_lag, uint64_t correction_len,
    bool cuda, bool backward, int cpu_jobs = 1) {
    if (method < standard || method > automatic)
        throw std::invalid_argument("Invalid signature method");
    if (ps_split && (method != prefix_suffix || ps_split > degree))
        throw std::invalid_argument("A prefix length from 1 to degree requires the prefix-suffix method");
    if (method != automatic) return method == prefix_suffix;
    if (!batch || !dimension || degree < 2 || degree > 16 || length < 17) return false;
    if (!cuda && backward && !correction_len && degree >= 4 && length <= 4097) {
        if ((time_aug || lead_lag) && dimension > 6) return false;
        const uint64_t multiplier = lead_lag ? 2 : 1;
        return use_prefix_suffix_cpu_backward<T>(batch, dimension * multiplier + time_aug,
            (length - 1) * multiplier, degree, cpu_jobs);
    }
    if (time_aug || lead_lag)
        return !correction_len && use_prefix_suffix_augmented<T>(batch, dimension, length, degree,
            time_aug, lead_lag, cuda, backward, cpu_jobs);
    if (dimension == 1) return false;
    if (correction_len)
        return !cuda && std::is_same_v<T, float> && batch <= 32 && length <= 4097 && dimension <= 32
            && correction_len == dimension * dimension && degree >= 2 * dimension + 1
            && tensor_width(dimension, degree, length - 1, 1ULL << 20) >= (1ULL << 17);
    if (length >= 8193 && use_prefix_suffix_long<T>(batch, dimension, length, degree, cuda, backward, cpu_jobs))
        return true;
    if (cuda) return use_prefix_suffix_cuda<T>(batch, dimension, length, degree, backward);
    return length <= 4097 && use_prefix_suffix_cpu<T>(batch, dimension, length, degree, backward, cpu_jobs);
}

} // namespace signature_method
