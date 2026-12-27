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

#include "py_common.h"

#include <limits>

namespace pysiglib_nb {

namespace {

void parse_word_tuple(
    PyObject* word_obj,
    uint64_t max_val,
    const char* err_prefix,
    std::vector<uint64_t>& multi_idx,
    std::vector<uint64_t>& degrees,
    uint64_t& prefix_len
) {
    if (!PyTuple_Check(word_obj)) {
        throw nb::type_error((std::string(err_prefix) + " must be a tuple of integers.").c_str());
    }
    Py_ssize_t wlen = PyTuple_Size(word_obj);
    degrees.push_back(static_cast<uint64_t>(wlen));
    prefix_len += (wlen == 0) ? 1 : static_cast<uint64_t>(wlen);

    for (Py_ssize_t j = 0; j < wlen; ++j) {
        PyObject* item = PyTuple_GetItem(word_obj, j);
        if (!item || !PyLong_Check(item)) {
            nb::object tname = nb::str(nb::handle(reinterpret_cast<PyObject*>(Py_TYPE(item))));
            throw nb::type_error((
                std::string(err_prefix) + " must be a tuple of integers. Found element of type " +
                nb::cast<std::string>(tname) + " instead.").c_str());
        }
        long long v = PyLong_AsLongLong(item);
        if (v == -1 && PyErr_Occurred()) throw nb::python_error();
        if (v < 0 || static_cast<uint64_t>(v) >= max_val) {
            throw nb::value_error((
                std::string(err_prefix) + " must only contain letters in the range [0, " +
                std::to_string(max_val) + ")").c_str());
        }
        multi_idx.push_back(static_cast<uint64_t>(v));
    }
}

void unpack_words(
    nb::handle words_obj,
    uint64_t max_val,
    std::vector<uint64_t>& multi_idx,
    std::vector<uint64_t>& degrees,
    uint64_t& prefix_len
) {
    PyObject* raw = words_obj.ptr();
    prefix_len = 0;

    try {
        if (PyTuple_Check(raw)) {
            parse_word_tuple(raw, max_val, "word", multi_idx, degrees, prefix_len);
        } else if (PyList_Check(raw)) {
            Py_ssize_t n = PyList_Size(raw);
            degrees.reserve(static_cast<size_t>(n));
            for (Py_ssize_t i = 0; i < n; ++i) {
                PyObject* item = PyList_GetItem(raw, i);
                parse_word_tuple(item, max_val, "Every word in word", multi_idx, degrees, prefix_len);
            }
        } else {
            throw nb::type_error("word must be a tuple of integers or a list of tuples of integers.");
        }
    } catch (const nb::python_error&) {
        throw;
    }

    if (degrees.empty()) {
        throw nb::value_error("words must be a non-empty list of multi-indices.");
    }
}

uint64_t validate_flat_words(
    const std::vector<uint64_t>& multi_idx,
    const std::vector<uint64_t>& degrees,
    uint64_t max_val
) {
    if (degrees.empty()) {
        throw nb::value_error("words must be a non-empty list of multi-indices.");
    }
    uint64_t total_letters = 0;
    uint64_t prefix_len = 0;
    const uint64_t midx_len = static_cast<uint64_t>(multi_idx.size());
    for (uint64_t d : degrees) {
        if (d > midx_len - total_letters) {
            throw nb::value_error("word_degrees sum exceeds flat_words length.");
        }
        total_letters += d;
        const uint64_t add = (d == 0) ? 1 : d;
        if (prefix_len > std::numeric_limits<uint64_t>::max() - add) {
            throw nb::value_error("Integer overflow computing prefix length.");
        }
        prefix_len += add;
    }
    if (total_letters != midx_len) {
        throw nb::value_error("flat_words length does not match sum of word_degrees.");
    }
    for (uint64_t v : multi_idx) {
        if (v >= max_val) {
            throw nb::value_error((
                "word must only contain letters in the range [0, " +
                std::to_string(max_val) + ")").c_str());
        }
    }
    return prefix_len;
}

nb::object sig_coef_impl(
    PathView data,
    const std::vector<uint64_t>& multi_idx,
    const std::vector<uint64_t>& degrees,
    uint64_t prefix_len,
    bool prefixes,
    int method_code,
    int n_jobs
) {
    check_n_jobs(n_jobs);

    const uint64_t num_words = static_cast<uint64_t>(degrees.size());
    if (num_words == 0) {
        throw nb::value_error("words must be a non-empty list of multi-indices.");
    }
    const uint64_t result_len = prefixes ? prefix_len : num_words;

    SmallShape out_shape = data.batch_shape;
    out_shape.push(static_cast<int64_t>(result_len));
    ArrayView result = alloc_output(data.arr, out_shape);

    if (data.batch_size == 0) {
        return result.owner;
    }

    const uint64_t* midx_ptr = multi_idx.empty() ? nullptr : multi_idx.data();
    const uint64_t* deg_ptr = degrees.data();

    int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
        if (data.arr.device == DeviceKind::CPU) {
            return run_cpu_op([&]() {
                if constexpr (std::is_same_v<T, float>) {
                    return ::sig_coef_f(
                        data.arr.cptr<float>(), result.mptr<float>(),
                        midx_ptr, num_words, deg_ptr,
                        data.batch_size, data.data_dimension, data.data_length,
                        data.time_aug, data.lead_lag, static_cast<float>(data.end_time),
                        prefixes, n_jobs, method_code);
                } else {
                    return ::sig_coef_d(
                        data.arr.cptr<double>(), result.mptr<double>(),
                        midx_ptr, num_words, deg_ptr,
                        data.batch_size, data.data_dimension, data.data_length,
                        data.time_aug, data.lead_lag, data.end_time,
                        prefixes, n_jobs, method_code);
                }
            });
        }
        auto fn = cuda_api().sig_coef.get<T>();
        return run_cuda_op(data.arr.torch_device, [&]() {
            return fn(
                data.arr.cptr<T>(), result.mptr<T>(),
                midx_ptr, num_words, deg_ptr,
                data.batch_size, data.data_dimension, data.data_length,
                data.time_aug, data.lead_lag, static_cast<T>(data.end_time),
                prefixes, method_code);
        });
    });

    if (err) {
        throw_native_error("pysiglib.sig_coef", err, result.device);
    }
    return result.owner;
}

nb::object sig_coef_backprop_impl(
    PathView data,
    const std::vector<uint64_t>& multi_idx,
    const std::vector<uint64_t>& degrees,
    uint64_t prefix_len,
    nb::handle coefs_obj,
    nb::handle derivs_obj,
    int method_code,
    int n_jobs
) {
    check_n_jobs(n_jobs);

    const uint64_t num_words = static_cast<uint64_t>(degrees.size());
    if (num_words == 0) {
        throw nb::value_error("words must be a non-empty list of multi-indices.");
    }

    ArrayView coefs_probe = extract_array(coefs_obj, "coef");
    ArrayView derivs_probe = extract_array(derivs_obj, "deriv");
    if (coefs_probe.shape != derivs_probe.shape) {
        throw nb::value_error("coefs and derivs must have the same shape");
    }
    if (coefs_probe.shape.ndim < 1) {
        throw nb::value_error("coef must have at least rank 1, got rank 0.");
    }
    const uint64_t coefs_last = static_cast<uint64_t>(coefs_probe.shape.back(1));
    const bool terminal = (method_code == 1) && (coefs_last == num_words);
    const uint64_t expected_len = terminal ? num_words : prefix_len;
    if (!terminal && coefs_last != prefix_len) {
        throw nb::value_error((
            "Expected coefs.shape[-1] == " + std::to_string(prefix_len) +
            ". Please make sure coefs was generated using prefixes=True.").c_str());
    }

    SmallShape coef_batch = coefs_probe.shape.leading(1);
    SmallShape deriv_batch = derivs_probe.shape.leading(1);
    check_compatible(coefs_probe, derivs_probe, coef_batch, deriv_batch, "coef, deriv");
    check_compatible(data.arr, coefs_probe, data.batch_shape, coef_batch, "path, coefs and derivs");
    (void)expected_len;

    SmallShape out_shape = data.batch_shape;
    out_shape.push(static_cast<int64_t>(data.data_length));
    out_shape.push(static_cast<int64_t>(data.data_dimension));
    ArrayView result = alloc_output(data.arr, out_shape);

    if (data.batch_size == 0) {
        return result.owner;
    }

    const uint64_t* midx_ptr = multi_idx.empty() ? nullptr : multi_idx.data();
    const uint64_t* deg_ptr = degrees.data();

    int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
        const T* saved = terminal ? nullptr : coefs_probe.cptr<T>();
        if (data.arr.device == DeviceKind::CPU) {
            return run_cpu_op([&]() {
                if constexpr (std::is_same_v<T, float>) {
                    return ::sig_coef_backprop_f(
                        data.arr.cptr<float>(), result.mptr<float>(),
                        saved, derivs_probe.cptr<float>(),
                        midx_ptr, num_words, deg_ptr,
                        data.batch_size, data.data_dimension, data.data_length,
                        data.time_aug, data.lead_lag, static_cast<float>(data.end_time),
                        n_jobs, method_code);
                } else {
                    return ::sig_coef_backprop_d(
                        data.arr.cptr<double>(), result.mptr<double>(),
                        saved, derivs_probe.cptr<double>(),
                        midx_ptr, num_words, deg_ptr,
                        data.batch_size, data.data_dimension, data.data_length,
                        data.time_aug, data.lead_lag, data.end_time,
                        n_jobs, method_code);
                }
            });
        }
        auto fn = cuda_api().sig_coef_backprop.get<T>();
        return run_cuda_op(data.arr.torch_device, [&]() {
            return fn(
                data.arr.cptr<T>(), result.mptr<T>(),
                saved, derivs_probe.cptr<T>(),
                midx_ptr, num_words, deg_ptr,
                data.batch_size, data.data_dimension, data.data_length,
                data.time_aug, data.lead_lag, static_cast<T>(data.end_time),
                method_code);
        });
    });

    if (err) {
        throw_native_error("pysiglib.sig_coef_backprop", err, result.device);
    }
    return result.owner;
}

} // namespace

void bind_signature(nb::module_& m) {
    m.def("sig_length", [](int64_t dimension, int64_t degree, bool time_aug, bool lead_lag, bool scalar_term) -> uint64_t {
        uint64_t d = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        return checked_sig_length(aug_dim(d, time_aug, lead_lag), deg, scalar_term);
    }, nb::arg("dimension"), nb::arg("degree"), nb::arg("time_aug") = false,
       nb::arg("lead_lag") = false, nb::arg("scalar_term") = false);

    m.def("log_sig_length", [](int64_t dimension, int64_t degree, bool time_aug, bool lead_lag) -> uint64_t {
        uint64_t d = check_pos(dimension, "dimension");
        uint64_t deg = check_pos(degree, "degree");
        return checked_log_sig_length(aug_dim(d, time_aug, lead_lag), deg);
    }, nb::arg("dimension"), nb::arg("degree"), nb::arg("time_aug") = false, nb::arg("lead_lag") = false);

    m.def("transform_path", [](nb::object path, bool time_aug, bool lead_lag, double end_time, int n_jobs) -> nb::object {
        if (!time_aug && !lead_lag) {
            return path;
        }
        check_n_jobs(n_jobs);
        PathView data = extract_path(path, time_aug, lead_lag, end_time, "path");
        if (time_aug && data.data_length < 2) {
            throw nb::value_error((
                "transform_path(time_aug=True) requires path length >= 2, got " +
                std::to_string(data.data_length) + ". ").c_str());
        }
        SmallShape out_shape = data.batch_shape;
        out_shape.push(static_cast<int64_t>(data.length));
        out_shape.push(static_cast<int64_t>(data.dimension));
        ArrayView result = alloc_output(data.arr, out_shape);
        if (data.batch_size == 0) {
            return result.owner;
        }
        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            if (data.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::transform_path_f(
                            data.arr.cptr<float>(), result.mptr<float>(),
                            data.batch_size, data.data_dimension, data.data_length,
                            data.time_aug, data.lead_lag, static_cast<float>(data.end_time), n_jobs);
                    } else {
                        return ::transform_path_d(
                            data.arr.cptr<double>(), result.mptr<double>(),
                            data.batch_size, data.data_dimension, data.data_length,
                            data.time_aug, data.lead_lag, data.end_time, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().transform_path.get<T>();
            return run_cuda_op(data.arr.torch_device, [&]() {
                return fn(
                    data.arr.cptr<T>(), result.mptr<T>(),
                    data.batch_size, data.data_dimension, data.data_length,
                    data.time_aug, data.lead_lag, static_cast<T>(data.end_time));
            });
        });
        if (err) {
            throw_native_error("pysiglib.transform_path", err, result.device);
        }
        return result.owner;
    }, nb::arg("path"), nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("end_time") = 1.0, nb::arg("n_jobs") = 1);

    m.def("transform_path_backprop", [](nb::object derivs, bool time_aug, bool lead_lag, double end_time, int n_jobs) -> nb::object {
        if (!time_aug && !lead_lag) {
            return derivs;
        }
        check_n_jobs(n_jobs);
        PathView data = extract_path(derivs, false, false, end_time, "path");
        uint64_t length = lead_lag ? (data.length + 1) / 2 : data.length;
        uint64_t dimension = time_aug ? (data.dimension - 1) : data.dimension;
        if (lead_lag) dimension /= 2;

        SmallShape out_shape = data.batch_shape;
        out_shape.push(static_cast<int64_t>(length));
        out_shape.push(static_cast<int64_t>(dimension));
        ArrayView result = alloc_output(data.arr, out_shape);
        if (data.batch_size == 0) {
            return result.owner;
        }
        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            if (data.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::transform_path_backprop_f(
                            data.arr.cptr<float>(), result.mptr<float>(),
                            data.batch_size, dimension, length,
                            time_aug, lead_lag, static_cast<float>(end_time), n_jobs);
                    } else {
                        return ::transform_path_backprop_d(
                            data.arr.cptr<double>(), result.mptr<double>(),
                            data.batch_size, dimension, length,
                            time_aug, lead_lag, end_time, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().transform_path_backprop.get<T>();
            return run_cuda_op(data.arr.torch_device, [&]() {
                return fn(
                    data.arr.cptr<T>(), result.mptr<T>(),
                    data.batch_size, dimension, length,
                    time_aug, lead_lag, static_cast<T>(end_time));
            });
        });
        if (err) {
            throw_native_error("pysiglib.transform_path_backprop", err, result.device);
        }
        return result.owner;
    }, nb::arg("derivs"), nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("end_time") = 1.0, nb::arg("n_jobs") = 1);

    m.def("sig", [](nb::object path, int64_t degree, bool time_aug, bool lead_lag,
                    double end_time, bool scalar_term, nb::object correction,
                    nb::object method, nb::object ps_split, int n_jobs) -> nb::object {
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);
        auto [method_code, ps_split_u64] = parse_sig_method(method, ps_split, deg);

        PathView data = extract_path(path, time_aug, lead_lag, end_time, "path");
        CorrectionView corr = extract_correction(correction, data, deg);
        uint64_t slen = checked_sig_length(data.dimension, deg, scalar_term);

        SmallShape out_shape = data.batch_shape;
        out_shape.push(static_cast<int64_t>(slen));
        ArrayView result = alloc_output(data.arr, out_shape);
        if (data.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            if (data.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::signature_f(
                            data.arr.cptr<float>(), result.mptr<float>(),
                            data.batch_size, data.data_dimension, data.data_length, deg,
                            data.time_aug, data.lead_lag, static_cast<float>(data.end_time),
                            scalar_term, n_jobs,
                            corr.cptr<float>(), corr.length, corr.batch_stride, corr.segment_stride,
                            method_code, ps_split_u64);
                    } else {
                        return ::signature_d(
                            data.arr.cptr<double>(), result.mptr<double>(),
                            data.batch_size, data.data_dimension, data.data_length, deg,
                            data.time_aug, data.lead_lag, data.end_time,
                            scalar_term, n_jobs,
                            corr.cptr<double>(), corr.length, corr.batch_stride, corr.segment_stride,
                            method_code, ps_split_u64);
                    }
                });
            }
            auto fn = cuda_api().signature.get<T>();
            return run_cuda_op(data.arr.torch_device, [&]() {
                return fn(
                    data.arr.cptr<T>(), result.mptr<T>(),
                    data.batch_size, data.data_dimension, data.data_length, deg,
                    data.time_aug, data.lead_lag, static_cast<T>(data.end_time),
                    scalar_term,
                    corr.cptr<T>(), corr.length, corr.batch_stride, corr.segment_stride,
                    method_code, ps_split_u64);
            });
        });

        if (err) {
            throw_native_error("pysiglib.sig", err, result.device);
        }

        warn_if_non_finite(
            result,
            "sig produced NaN or Inf values. This is typically caused by paths "
            "with large increments, leading to numerical overflow. Consider "
            "normalizing your paths.");
        return result.owner;
    }, nb::arg("path"), nb::arg("degree"), nb::arg("time_aug") = false,
       nb::arg("lead_lag") = false, nb::arg("end_time") = 1.0,
       nb::arg("scalar_term") = false, nb::arg("correction") = nb::none(),
       nb::arg("method").none() = "auto", nb::arg("ps_split") = nb::none(),
       nb::arg("n_jobs") = 1);

    m.def("sig_backprop", [](nb::object path, nb::object sig_obj, nb::object sig_derivs_obj,
                             int64_t degree, bool time_aug, bool lead_lag, double end_time,
                             nb::object correction, nb::object method, nb::object ps_split,
                             int n_jobs) -> nb::object {
        uint64_t deg = check_non_neg(degree, "degree");
        auto [method_code, ps_split_u64] = parse_sig_method(method, ps_split, deg);
        check_n_jobs(n_jobs);

        PathView path_data = extract_path(path, time_aug, lead_lag, end_time, "path");
        CorrectionView corr = extract_correction(correction, path_data, deg);
        bool scalar_term = infer_scalar_term(sig_obj, path_data.data_dimension, deg, time_aug, lead_lag);
        uint64_t slen = checked_sig_length(path_data.dimension, deg, scalar_term);

        SigView sv = extract_sig(sig_obj, slen, "sig", true);
        SigView dv = extract_sig(sig_derivs_obj, slen, "sig_derivs", true);
        check_compatible(sv.arr, dv.arr, sv.batch_shape, dv.batch_shape, "sig, sig_derivs");
        check_compatible(path_data.arr, sv.arr, path_data.batch_shape, sv.batch_shape, "path, sig and sig_derivs");

        SmallShape out_shape = path_data.batch_shape;
        out_shape.push(static_cast<int64_t>(path_data.data_length));
        out_shape.push(static_cast<int64_t>(path_data.data_dimension));
        ArrayView result = alloc_output(path_data.arr, out_shape);
        if (path_data.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(path_data.arr.dtype, [&]<typename T>() {
            if (path_data.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::sig_backprop_f(
                            path_data.arr.cptr<float>(), result.mptr<float>(),
                            dv.arr.cptr<float>(), sv.arr.cptr<float>(),
                            path_data.batch_size, path_data.data_dimension, path_data.data_length,
                            deg, path_data.time_aug, path_data.lead_lag,
                            static_cast<float>(path_data.end_time), scalar_term, n_jobs,
                            corr.cptr<float>(), corr.length, corr.batch_stride, corr.segment_stride,
                            method_code, ps_split_u64);
                    } else {
                        return ::sig_backprop_d(
                            path_data.arr.cptr<double>(), result.mptr<double>(),
                            dv.arr.cptr<double>(), sv.arr.cptr<double>(),
                            path_data.batch_size, path_data.data_dimension, path_data.data_length,
                            deg, path_data.time_aug, path_data.lead_lag,
                            path_data.end_time, scalar_term, n_jobs,
                            corr.cptr<double>(), corr.length, corr.batch_stride, corr.segment_stride,
                            method_code, ps_split_u64);
                    }
                });
            }
            auto fn = cuda_api().sig_backprop.get<T>();
            return run_cuda_op(path_data.arr.torch_device, [&]() {
                return fn(
                    path_data.arr.cptr<T>(), result.mptr<T>(),
                    dv.arr.cptr<T>(), sv.arr.cptr<T>(),
                    path_data.batch_size, path_data.data_dimension, path_data.data_length,
                    deg, path_data.time_aug, path_data.lead_lag,
                    static_cast<T>(path_data.end_time), scalar_term,
                    corr.cptr<T>(), corr.length, corr.batch_stride, corr.segment_stride,
                    method_code, ps_split_u64);
            });
        });
        if (err) {
            throw_native_error("pysiglib.sig_backprop", err, result.device);
        }
        return result.owner;
    }, nb::arg("path"), nb::arg("sig"), nb::arg("sig_derivs"), nb::arg("degree"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("end_time") = 1.0, nb::arg("correction") = nb::none(),
       nb::arg("method").none() = "auto", nb::arg("ps_split") = nb::none(),
       nb::arg("n_jobs") = 1);

    m.def("sig_combine", [](nb::object sig1, nb::object sig2, int64_t dimension, int64_t degree,
                            bool time_aug, bool lead_lag, int n_jobs) -> nb::object {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        uint64_t ad = aug_dim(dim, time_aug, lead_lag);
        bool scalar_term = infer_scalar_term(sig1, dim, deg, time_aug, lead_lag);
        uint64_t slen = checked_sig_length(ad, deg, scalar_term);

        SigView s1 = extract_sig(sig1, slen, "sig1");
        SigView s2 = extract_sig(sig2, slen, "sig2");
        check_compatible(s1.arr, s2.arr, s1.batch_shape, s2.batch_shape, "sig1, sig2");

        SmallShape out_shape = s1.batch_shape;
        out_shape.push(static_cast<int64_t>(slen));
        ArrayView result = alloc_output(s1.arr, out_shape);
        if (s1.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(s1.arr.dtype, [&]<typename T>() {
            if (s1.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::sig_combine_f(
                            s1.arr.cptr<float>(), s2.arr.cptr<float>(), result.mptr<float>(),
                            s1.batch_size, ad, deg, scalar_term, n_jobs);
                    } else {
                        return ::sig_combine_d(
                            s1.arr.cptr<double>(), s2.arr.cptr<double>(), result.mptr<double>(),
                            s1.batch_size, ad, deg, scalar_term, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().sig_combine.get<T>();
            return run_cuda_op(s1.arr.torch_device, [&]() {
                return fn(
                    s1.arr.cptr<T>(), s2.arr.cptr<T>(), result.mptr<T>(),
                    s1.batch_size, ad, deg, scalar_term);
            });
        });
        if (err) {
            throw_native_error("pysiglib.sig_combine", err, result.device);
        }
        return result.owner;
    }, nb::arg("sig1"), nb::arg("sig2"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false, nb::arg("n_jobs") = 1);

    m.def("sig_combine_backprop", [](nb::object deriv, nb::object sig1, nb::object sig2,
                                     int64_t dimension, int64_t degree,
                                     bool time_aug, bool lead_lag, int n_jobs) -> nb::tuple {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        uint64_t ad = aug_dim(dim, time_aug, lead_lag);
        bool scalar_term = infer_scalar_term(sig1, dim, deg, time_aug, lead_lag);
        uint64_t slen = checked_sig_length(ad, deg, scalar_term);

        SigView s1 = extract_sig(sig1, slen, "sig1", true);
        SigView s2 = extract_sig(sig2, slen, "sig2", true);
        SigView dv = extract_sig(deriv, slen, "sig_combined_deriv", true);
        check_compatible(s1.arr, s2.arr, s1.batch_shape, s2.batch_shape, "sig1, sig2, sig_combined_deriv");
        check_compatible(s1.arr, dv.arr, s1.batch_shape, dv.batch_shape, "sig1, sig2, sig_combined_deriv");

        SmallShape out_shape = s1.batch_shape;
        out_shape.push(static_cast<int64_t>(slen));
        ArrayView r1 = alloc_output(s1.arr, out_shape);
        ArrayView r2 = alloc_output(s1.arr, out_shape);
        if (s1.batch_size == 0) {
            return nb::make_tuple(r1.owner, r2.owner);
        }

        int err = dispatch_dtype(s1.arr.dtype, [&]<typename T>() {
            if (s1.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::sig_combine_backprop_f(
                            dv.arr.cptr<float>(), r1.mptr<float>(), r2.mptr<float>(),
                            s1.arr.cptr<float>(), s2.arr.cptr<float>(),
                            s1.batch_size, ad, deg, scalar_term, n_jobs);
                    } else {
                        return ::sig_combine_backprop_d(
                            dv.arr.cptr<double>(), r1.mptr<double>(), r2.mptr<double>(),
                            s1.arr.cptr<double>(), s2.arr.cptr<double>(),
                            s1.batch_size, ad, deg, scalar_term, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().sig_combine_backprop.get<T>();
            return run_cuda_op(s1.arr.torch_device, [&]() {
                return fn(
                    dv.arr.cptr<T>(), r1.mptr<T>(), r2.mptr<T>(),
                    s1.arr.cptr<T>(), s2.arr.cptr<T>(),
                    s1.batch_size, ad, deg, scalar_term);
            });
        });
        if (err) {
            throw_native_error("pysiglib.sig_combine_backprop", err, r1.device);
        }
        return nb::make_tuple(r1.owner, r2.owner);
    }, nb::arg("deriv"), nb::arg("sig1"), nb::arg("sig2"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false, nb::arg("n_jobs") = 1);

    m.def("linear_sig", [](nb::object displacement, int64_t dimension, int64_t degree,
                           bool scalar_term, int n_jobs) -> nb::object {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        uint64_t slen = checked_sig_length(dim, deg, scalar_term);
        SigView disp = extract_sig(displacement, dim, "displacement");

        SmallShape out_shape = disp.batch_shape;
        out_shape.push(static_cast<int64_t>(slen));
        ArrayView result = alloc_output(disp.arr, out_shape);
        if (disp.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(disp.arr.dtype, [&]<typename T>() {
            if (disp.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::linear_sig_f(
                            disp.arr.cptr<float>(), result.mptr<float>(),
                            disp.batch_size, dim, deg, scalar_term, n_jobs);
                    } else {
                        return ::linear_sig_d(
                            disp.arr.cptr<double>(), result.mptr<double>(),
                            disp.batch_size, dim, deg, scalar_term, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().linear_sig.get<T>();
            return run_cuda_op(disp.arr.torch_device, [&]() {
                return fn(
                    disp.arr.cptr<T>(), result.mptr<T>(),
                    disp.batch_size, dim, deg, scalar_term);
            });
        });
        if (err) {
            throw_native_error("pysiglib.linear_sig", err, result.device);
        }
        return result.owner;
    }, nb::arg("displacement"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("scalar_term") = false, nb::arg("n_jobs") = 1);

    m.def("sig_join", [](nb::object sig_obj, nb::object displacement, int64_t dimension,
                         int64_t degree, bool prepend, int n_jobs) -> nb::object {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        bool scalar_term = infer_scalar_term(sig_obj, dim, deg, false, false);
        uint64_t slen = checked_sig_length(dim, deg, scalar_term);

        SigView sv = extract_sig(sig_obj, slen, "sig");
        SigView disp = extract_sig(displacement, dim, "displacement");
        check_compatible(sv.arr, disp.arr, sv.batch_shape, disp.batch_shape, "sig and displacement");

        SmallShape out_shape = sv.batch_shape;
        out_shape.push(static_cast<int64_t>(slen));
        ArrayView result = alloc_output(sv.arr, out_shape);
        if (sv.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(sv.arr.dtype, [&]<typename T>() {
            if (sv.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::sig_join_f(
                            sv.arr.cptr<float>(), disp.arr.cptr<float>(), result.mptr<float>(),
                            sv.batch_size, dim, deg, prepend, scalar_term, n_jobs);
                    } else {
                        return ::sig_join_d(
                            sv.arr.cptr<double>(), disp.arr.cptr<double>(), result.mptr<double>(),
                            sv.batch_size, dim, deg, prepend, scalar_term, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().sig_join.get<T>();
            return run_cuda_op(sv.arr.torch_device, [&]() {
                return fn(
                    sv.arr.cptr<T>(), disp.arr.cptr<T>(), result.mptr<T>(),
                    sv.batch_size, dim, deg, prepend, scalar_term);
            });
        });
        if (err) {
            throw_native_error("pysiglib.sig_join", err, result.device);
        }
        return result.owner;
    }, nb::arg("sig"), nb::arg("displacement"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("prepend") = false, nb::arg("n_jobs") = 1);

    m.def("sig_join_backprop", [](nb::object d_out, nb::object sig_obj, nb::object displacement,
                                  int64_t dimension, int64_t degree, bool prepend, int n_jobs) -> nb::tuple {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        bool scalar_term = infer_scalar_term(sig_obj, dim, deg, false, false);
        uint64_t slen = checked_sig_length(dim, deg, scalar_term);

        SigView dout = extract_sig(d_out, slen, "d_out", true);
        SigView sv = extract_sig(sig_obj, slen, "sig");
        SigView disp = extract_sig(displacement, dim, "displacement");
        check_compatible(dout.arr, sv.arr, dout.batch_shape, sv.batch_shape, "d_out and sig");
        check_compatible(sv.arr, disp.arr, sv.batch_shape, disp.batch_shape, "sig and displacement");

        SmallShape sig_shape = dout.batch_shape;
        sig_shape.push(static_cast<int64_t>(slen));
        SmallShape disp_shape = dout.batch_shape;
        disp_shape.push(static_cast<int64_t>(dim));

        ArrayView d_sig = alloc_output(dout.arr, sig_shape);
        ArrayView d_disp = alloc_output(dout.arr, disp_shape);
        if (dout.batch_size == 0) {
            return nb::make_tuple(d_sig.owner, d_disp.owner);
        }

        int err = dispatch_dtype(dout.arr.dtype, [&]<typename T>() {
            if (dout.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::sig_join_backprop_f(
                            dout.arr.cptr<float>(), d_sig.mptr<float>(), d_disp.mptr<float>(),
                            sv.arr.cptr<float>(), disp.arr.cptr<float>(),
                            dout.batch_size, dim, deg, prepend, scalar_term, n_jobs);
                    } else {
                        return ::sig_join_backprop_d(
                            dout.arr.cptr<double>(), d_sig.mptr<double>(), d_disp.mptr<double>(),
                            sv.arr.cptr<double>(), disp.arr.cptr<double>(),
                            dout.batch_size, dim, deg, prepend, scalar_term, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().sig_join_backprop.get<T>();
            return run_cuda_op(dout.arr.torch_device, [&]() {
                return fn(
                    dout.arr.cptr<T>(), d_sig.mptr<T>(), d_disp.mptr<T>(),
                    sv.arr.cptr<T>(), disp.arr.cptr<T>(),
                    dout.batch_size, dim, deg, prepend, scalar_term);
            });
        });
        if (err) {
            throw_native_error("pysiglib.sig_join_backprop", err, d_sig.device);
        }
        return nb::make_tuple(d_sig.owner, d_disp.owner);
    }, nb::arg("d_out"), nb::arg("sig"), nb::arg("displacement"), nb::arg("dimension"),
       nb::arg("degree"), nb::arg("prepend") = false, nb::arg("n_jobs") = 1);

    m.def("sig_coef", [](nb::object path, nb::object words, bool time_aug, bool lead_lag,
                         double end_time, bool prefixes, nb::object method, int n_jobs) -> nb::object {
        int method_code = parse_coef_method(method);
        PathView data = extract_path(path, time_aug, lead_lag, end_time, "path");
        std::vector<uint64_t> multi_idx, degrees;
        uint64_t prefix_len = 0;
        unpack_words(words, data.dimension, multi_idx, degrees, prefix_len);
        return sig_coef_impl(std::move(data), multi_idx, degrees, prefix_len, prefixes, method_code, n_jobs);
    }, nb::arg("path"), nb::arg("words"), nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("end_time") = 1.0, nb::arg("prefixes") = false, nb::arg("method").none() = "ps", nb::arg("n_jobs") = 1);

    m.def("sig_coef_flat", [](nb::object path, std::vector<uint64_t> multi_idx, std::vector<uint64_t> degrees,
                              bool time_aug, bool lead_lag, double end_time, bool prefixes,
                              nb::object method, int n_jobs) -> nb::object {
        int method_code = parse_coef_method(method);
        PathView data = extract_path(path, time_aug, lead_lag, end_time, "path");
        uint64_t prefix_len = validate_flat_words(multi_idx, degrees, data.dimension);
        return sig_coef_impl(std::move(data), multi_idx, degrees, prefix_len, prefixes, method_code, n_jobs);
    }, nb::arg("path"), nb::arg("multi_idx"), nb::arg("degrees"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("end_time") = 1.0, nb::arg("prefixes") = false, nb::arg("method").none() = "ps", nb::arg("n_jobs") = 1);

    m.def("sig_coef_backprop", [](nb::object path, nb::object words, nb::object coefs, nb::object derivs,
                                  bool time_aug, bool lead_lag, double end_time,
                                  nb::object method, int n_jobs) -> nb::object {
        int method_code = parse_coef_method(method);
        PathView data = extract_path(path, time_aug, lead_lag, end_time, "path");
        std::vector<uint64_t> multi_idx, degrees;
        uint64_t prefix_len = 0;
        unpack_words(words, data.dimension, multi_idx, degrees, prefix_len);
        return sig_coef_backprop_impl(std::move(data), multi_idx, degrees, prefix_len, coefs, derivs, method_code, n_jobs);
    }, nb::arg("path"), nb::arg("words"), nb::arg("coefs"), nb::arg("derivs"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("end_time") = 1.0, nb::arg("method").none() = "ps", nb::arg("n_jobs") = 1);

    m.def("sig_coef_backprop_flat", [](nb::object path, std::vector<uint64_t> multi_idx, std::vector<uint64_t> degrees,
                                       nb::object coefs, nb::object derivs,
                                       bool time_aug, bool lead_lag, double end_time,
                                       nb::object method, int n_jobs) -> nb::object {
        int method_code = parse_coef_method(method);
        PathView data = extract_path(path, time_aug, lead_lag, end_time, "path");
        uint64_t prefix_len = validate_flat_words(multi_idx, degrees, data.dimension);
        return sig_coef_backprop_impl(std::move(data), multi_idx, degrees, prefix_len, coefs, derivs, method_code, n_jobs);
    }, nb::arg("path"), nb::arg("multi_idx"), nb::arg("degrees"),
       nb::arg("coefs"), nb::arg("derivs"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("end_time") = 1.0, nb::arg("method").none() = "ps", nb::arg("n_jobs") = 1);
}

} // namespace pysiglib_nb
