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

#include "common.h"
#include "log_sig_method.h"

#include <tuple>

namespace pysiglib_nb {

namespace {

constexpr uint64_t max_cuda_mkw_degree = 20;

void check_cuda_degree(const ArrayView& log_sig, uint64_t degree, uint64_t max_degree) {
    if (log_sig.device != DeviceKind::CPU && degree > max_degree) {
        throw_not_implemented("CUDA MKW BCH method supports degree at most 20");
    }
}

// Shared by log_sig_combine and branched_log_sig_combine.
template <typename Cpu, typename Cuda>
nb::object combine_log_sigs(const char* fn_name, const std::string& name1, const std::string& name2, nb::handle ls1, nb::handle ls2,
                            uint64_t dim, uint64_t deg, uint64_t len, int n_jobs, Cpu cpu, Cuda cuda, uint64_t max_cuda_degree = UINT64_MAX) {
    SigView s1 = extract_sig(ls1, len, name1.c_str());
    SigView s2 = extract_sig(ls2, len, name2.c_str());
    check_compatible(s1.arr, s2.arr, s1.batch_shape, s2.batch_shape, (name1 + ", " + name2).c_str());
    check_cuda_degree(s1.arr, deg, max_cuda_degree);

    Shape out_shape = s1.batch_shape;
    out_shape.push_back(len);
    ArrayView result = alloc_output(s1.arr, out_shape);
    if (s1.batch_size == 0) {
        return result.owner;
    }

    int err = dispatch_dtype(s1.arr.dtype, [&]<typename T>() {
        return run_batched<T>(s1.arr, n_jobs, cpu, cuda,
            s1.arr.cptr<T>(), s2.arr.cptr<T>(), result.mptr<T>(), s1.batch_size, dim, deg);
    });
    if (err) {
        throw_native_error(fn_name, err, result.device);
    }
    return result.owner;
}

template <typename Cpu, typename Cuda>
nb::tuple combine_log_sigs_backprop(const char* fn_name, const std::string& name1, const std::string& name2, const std::string& deriv_name,
                                    nb::handle deriv, nb::handle ls1, nb::handle ls2, uint64_t dim, uint64_t deg, uint64_t len,
                                    int n_jobs, Cpu cpu, Cuda cuda, uint64_t max_cuda_degree = UINT64_MAX) {
    SigView s1 = extract_sig(ls1, len, name1.c_str());
    SigView s2 = extract_sig(ls2, len, name2.c_str());
    SigView dv = extract_sig(deriv, len, deriv_name.c_str());
    const std::string names = name1 + ", " + name2 + ", " + deriv_name;
    check_compatible(s1.arr, s2.arr, s1.batch_shape, s2.batch_shape, names.c_str());
    check_compatible(s1.arr, dv.arr, s1.batch_shape, dv.batch_shape, names.c_str());
    check_cuda_degree(s1.arr, deg, max_cuda_degree);

    Shape out_shape = s1.batch_shape;
    out_shape.push_back(len);
    ArrayView r1 = alloc_output(s1.arr, out_shape);
    ArrayView r2 = alloc_output(s1.arr, out_shape);
    if (s1.batch_size == 0) {
        return nb::make_tuple(r1.owner, r2.owner);
    }

    int err = dispatch_dtype(s1.arr.dtype, [&]<typename T>() {
        return run_batched<T>(s1.arr, n_jobs, cpu, cuda, dv.arr.cptr<T>(), r1.mptr<T>(), r2.mptr<T>(),
            s1.arr.cptr<T>(), s2.arr.cptr<T>(), s1.batch_size, dim, deg);
    });
    if (err) {
        throw_native_error(fn_name, err, r1.device);
    }
    return nb::make_tuple(r1.owner, r2.owner);
}

} // namespace

void bind_log_sig(nb::module_& m) {
    m.def("set_cache_dir", [](const std::string& dir) {
        int err = ::set_cache_dir(dir.c_str());
        if (err) {
            throw_native_error("pysiglib.set_cache_dir", err, DeviceKind::CPU);
        }
        if (cuda_api().loaded) {
            err = cuda_api().set_cache_dir(dir.c_str());
            if (err) {
                throw_native_error("pysiglib.set_cache_dir (CUDA)", err, DeviceKind::CUDA);
            }
        }
    }, nb::arg("dir"));

    m.def("prepare_log_sig", [](int64_t dimension, int64_t degree, int method,
                                bool time_aug, bool lead_lag, bool use_disk,
                                const std::string& device) {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        const auto parsed_method = parse_log_sig_method(method);
        check_device_str(device);
        if (parsed_method == LogSigMethod::Expanded) return;

        uint64_t ad = aug_dim(dim, time_aug, lead_lag);

        if (device == "cpu" || device == "both") {
            int err = run_native(::prepare_log_sig, ad, deg, method, use_disk);
            if (err) {
                throw_native_error("pysiglib.prepare_log_sig", err, DeviceKind::CPU);
            }
        }
        if (cuda_api().loaded && (device == "cuda" || device == "both")) {
            int err = run_native(cuda_api().prepare_log_sig, ad, deg, method, use_disk);
            if (err) {
                throw_native_error("pysiglib.prepare_log_sig (CUDA)", err, DeviceKind::CUDA);
            }
        }
    }, nb::arg("dimension"), nb::arg("degree"), nb::arg("method"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("use_disk") = false, nb::arg("device") = "both");

    m.def("clear_cache", [](bool use_disk, const std::string& device) {
        check_device_str(device);
        if (device == "cpu" || device == "both") {
            int err = ::clear_cache(use_disk);
            if (err) {
                throw_native_error("pysiglib.clear_cache", err, DeviceKind::CPU);
            }
        }
        if (cuda_api().loaded && (device == "cuda" || device == "both")) {
            int err = cuda_api().clear_cache(use_disk);
            if (err) {
                throw_native_error("pysiglib.clear_cache (CUDA)", err, DeviceKind::CUDA);
            }
        }
    }, nb::arg("use_disk") = false, nb::arg("device") = "both");

    m.def("sig_to_log_sig", [](nb::object sig_obj, int64_t dimension, int64_t degree,
                               bool time_aug, bool lead_lag, int method, int n_jobs) -> nb::object {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        if (parse_log_sig_method(method) == LogSigMethod::DirectBCH) {
            throw nb::value_error("method=3 is not supported in sig_to_log_sig. Use log_sig(path, degree, method=3) instead.");
        }
        check_n_jobs(n_jobs);

        uint64_t ad = aug_dim(dim, time_aug, lead_lag);
        auto [data, scalar_term] = extract_sig_with_optional_scalar(sig_obj, checked_sig_length(ad, deg, true), "sig");
        uint64_t out_len = method ? checked_log_sig_length(ad, deg) : data.arr.shape.back();

        Shape out_shape = data.batch_shape;
        out_shape.push_back(out_len);
        ArrayView result = alloc_output(data.arr, out_shape);
        if (data.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            if (data.arr.device == DeviceKind::CPU) {
                return run_native(FnPair{::sig_to_log_sig_f, ::sig_to_log_sig_d}.get<T>(),
                    data.arr.cptr<T>(), result.mptr<T>(), data.batch_size, dim, deg, time_aug, lead_lag,
                    method, scalar_term, n_jobs);
            }
            return run_cuda_op(data.arr.torch_device, cuda_api().sig_to_log_sig.get<T>(),
                data.arr.cptr<T>(), result.mptr<T>(), data.batch_size, ad, deg, method, scalar_term);
        });
        if (err) {
            throw_native_error("pysiglib.sig_to_log_sig", err, result.device);
        }
        return result.owner;
    }, nb::arg("sig"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("method") = 1, nb::arg("n_jobs") = 1);

    m.def("sig_to_log_sig_backprop", [](nb::object sig_obj, nb::object log_sig_derivs,
                                        int64_t dimension, int64_t degree,
                                        bool time_aug, bool lead_lag, int method, int n_jobs) -> nb::object {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        if (parse_log_sig_method(method) == LogSigMethod::DirectBCH) {
            throw nb::value_error("method=3 is not supported in sig_to_log_sig_backprop. Use log_sig_backprop instead.");
        }
        check_n_jobs(n_jobs);

        uint64_t ad = aug_dim(dim, time_aug, lead_lag);
        auto [data, scalar_term] = extract_sig_with_optional_scalar(sig_obj, checked_sig_length(ad, deg, true), "sig");
        uint64_t ls_len = method ? checked_log_sig_length(ad, deg) : data.arr.shape.back();

        SigView derivs = extract_sig(log_sig_derivs, ls_len, "log_sig_derivs", method == 0);
        check_compatible(data.arr, derivs.arr, data.batch_shape, derivs.batch_shape, "sig and log_sig_derivs");

        Shape out_shape = data.batch_shape;
        out_shape.push_back(data.arr.shape.back());
        ArrayView result = alloc_output(data.arr, out_shape);
        if (data.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            if (data.arr.device == DeviceKind::CPU) {
                return run_native(FnPair{::sig_to_log_sig_backprop_f, ::sig_to_log_sig_backprop_d}.get<T>(),
                    data.arr.cptr<T>(), result.mptr<T>(), derivs.arr.cptr<T>(), data.batch_size, dim, deg,
                    time_aug, lead_lag, method, scalar_term, n_jobs);
            }
            return run_cuda_op(data.arr.torch_device, cuda_api().sig_to_log_sig_backprop.get<T>(),
                data.arr.cptr<T>(), result.mptr<T>(), derivs.arr.cptr<T>(), data.batch_size, ad, deg, method,
                scalar_term);
        });
        if (err) {
            throw_native_error("pysiglib.sig_to_log_sig_backprop", err, result.device);
        }
        return result.owner;
    }, nb::arg("sig"), nb::arg("log_sig_derivs"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("method") = 1, nb::arg("n_jobs") = 1);

    m.def("log_sig_from_path", [](nb::object path, int64_t degree, bool stream, int n_jobs) -> nb::object {
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        PathView data = extract_path(path, false, false, 1.0, "path");
        uint64_t ls_len = checked_log_sig_length(data.data_dimension, deg);

        ArrayView result = alloc_output(data.arr, sig_shape(data, ls_len, stream));
        if (data.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            if (data.arr.device == DeviceKind::CPU) {
                return run_native(FnPair{::log_sig_from_path_f, ::log_sig_from_path_d}.get<T>(),
                    data.arr.cptr<T>(), result.mptr<T>(), data.batch_size, data.data_length,
                    data.data_dimension, deg, n_jobs, stream);
            }
            return run_cuda_op(data.arr.torch_device, cuda_api().log_sig_from_path.get<T>(),
                data.arr.cptr<T>(), result.mptr<T>(), data.batch_size, data.data_length, data.data_dimension,
                deg, stream);
        });
        if (err) {
            throw_native_error("pysiglib.log_sig (method=3)", err, result.device);
        }
        return result.owner;
    }, nb::arg("path"), nb::arg("degree"), nb::arg("stream") = false, nb::arg("n_jobs") = 1);

    m.def("log_sig_from_path_backprop", [](nb::object grad_output, nb::object path,
                                           int64_t degree, int n_jobs) -> nb::object {
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        PathView data = extract_path(path, false, false, 1.0, "path");
        uint64_t ls_len = checked_log_sig_length(data.data_dimension, deg);
        SigView derivs = extract_sig(grad_output, ls_len, "grad_output");
        const bool stream = infer_stream(data, derivs, "path and grad_output");

        Shape out_shape = data.batch_shape;
        out_shape.push_back(data.data_length);
        out_shape.push_back(data.data_dimension);
        ArrayView result = alloc_output(data.arr, out_shape);
        if (data.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            if (data.arr.device == DeviceKind::CPU) {
                return run_native(FnPair{::log_sig_from_path_backprop_f, ::log_sig_from_path_backprop_d}.get<T>(),
                    derivs.arr.cptr<T>(), result.mptr<T>(), data.arr.cptr<T>(), data.batch_size,
                    data.data_length, data.data_dimension, deg, n_jobs, stream);
            }
            return run_cuda_op(data.arr.torch_device, cuda_api().log_sig_from_path_backprop.get<T>(),
                derivs.arr.cptr<T>(), result.mptr<T>(), data.arr.cptr<T>(), data.batch_size,
                data.data_length, data.data_dimension, deg, stream);
        });
        if (err) {
            throw_native_error("pysiglib.log_sig_from_path_backprop", err, result.device);
        }
        return result.owner;
    }, nb::arg("grad_output"), nb::arg("path"), nb::arg("degree"), nb::arg("n_jobs") = 1);

    m.def("log_sig_combine", [](nb::object ls1, nb::object ls2, int64_t dimension, int64_t degree,
                                bool time_aug, bool lead_lag, int n_jobs) -> nb::object {
        const uint64_t ad = aug_dim(check_non_neg(dimension, "dimension"), time_aug, lead_lag);
        const uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);
        return combine_log_sigs("pysiglib.log_sig_combine", "log_sig1", "log_sig2", ls1, ls2,
            ad, deg, checked_log_sig_length(ad, deg), n_jobs,
            FnPair{::log_sig_combine_f, ::log_sig_combine_d}, cuda_api().log_sig_combine);
    }, nb::arg("log_sig1"), nb::arg("log_sig2"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false, nb::arg("n_jobs") = 1);

    m.def("log_sig_combine_backprop", [](nb::object deriv, nb::object ls1, nb::object ls2,
                                         int64_t dimension, int64_t degree,
                                         bool time_aug, bool lead_lag, int n_jobs) -> nb::tuple {
        const uint64_t ad = aug_dim(check_non_neg(dimension, "dimension"), time_aug, lead_lag);
        const uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);
        return combine_log_sigs_backprop("pysiglib.log_sig_combine_backprop", "ls1", "ls2", "deriv", deriv, ls1, ls2,
            ad, deg, checked_log_sig_length(ad, deg), n_jobs,
            FnPair{::log_sig_combine_backprop_f, ::log_sig_combine_backprop_d}, cuda_api().log_sig_combine_backprop);
    }, nb::arg("deriv"), nb::arg("ls1"), nb::arg("ls2"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false, nb::arg("n_jobs") = 1);

    m.def("branched_log_sig_combine", [](nb::object blogsig1, nb::object blogsig2,
                                         int64_t dimension, int64_t degree, int n_jobs) -> nb::object {
        const uint64_t dim = check_non_neg(dimension, "dimension");
        const uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);
        return combine_log_sigs("pysiglib.branched_log_sig_combine", "blogsig1", "blogsig2", blogsig1, blogsig2,
            dim, deg, checked_branched_log_sig_length(dim, deg, true), n_jobs,
            FnPair{::branched_log_sig_combine_f, ::branched_log_sig_combine_d},
            cuda_api().branched_log_sig_combine, max_cuda_mkw_degree);
    }, nb::arg("blogsig1"), nb::arg("blogsig2"), nb::arg("dimension"), nb::arg("degree"), nb::arg("n_jobs") = 1);

    m.def("branched_log_sig_combine_backprop", [](nb::object derivs, nb::object blogsig1, nb::object blogsig2,
                                                  int64_t dimension, int64_t degree, int n_jobs) -> nb::tuple {
        const uint64_t dim = check_non_neg(dimension, "dimension");
        const uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);
        return combine_log_sigs_backprop("pysiglib.branched_log_sig_combine_backprop", "blogsig1", "blogsig2", "derivs",
            derivs, blogsig1, blogsig2, dim, deg, checked_branched_log_sig_length(dim, deg, true), n_jobs,
            FnPair{::branched_log_sig_combine_backprop_f, ::branched_log_sig_combine_backprop_d},
            cuda_api().branched_log_sig_combine_backprop, max_cuda_mkw_degree);
    }, nb::arg("derivs"), nb::arg("blogsig1"), nb::arg("blogsig2"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("n_jobs") = 1);

    m.def("logsig_to_sig", [](nb::object log_sig_obj, int64_t dimension, int64_t degree,
                              bool time_aug, bool lead_lag, int method, bool scalar_term,
                              int n_jobs) -> nb::object {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        const auto parsed_method = parse_log_sig_conversion_method(method);
        check_n_jobs(n_jobs);

        uint64_t ad = aug_dim(dim, time_aug, lead_lag);
        const uint64_t full_len = checked_sig_length(ad, deg, true);
        SigView data;
        if (parsed_method == LogSigMethod::Expanded) {
            std::tie(data, scalar_term) = extract_sig_with_optional_scalar(log_sig_obj, full_len, "log_sig");
        } else {
            data = extract_sig(log_sig_obj, checked_log_sig_length(ad, deg), "log_sig");
        }
        uint64_t out_len = scalar_term ? full_len : full_len - 1;

        Shape out_shape = data.batch_shape;
        out_shape.push_back(out_len);
        ArrayView result = alloc_output(data.arr, out_shape);
        if (data.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            if (data.arr.device == DeviceKind::CPU) {
                return run_native(FnPair{::logsig_to_sig_f, ::logsig_to_sig_d}.get<T>(),
                    data.arr.cptr<T>(), result.mptr<T>(), data.batch_size, dim, deg, time_aug, lead_lag,
                    method, scalar_term, n_jobs);
            }
            return run_cuda_op(data.arr.torch_device, cuda_api().logsig_to_sig.get<T>(),
                data.arr.cptr<T>(), result.mptr<T>(), data.batch_size, ad, deg, method, scalar_term);
        });
        if (err) {
            throw_native_error("pysiglib.logsig_to_sig", err, result.device);
        }
        return result.owner;
    }, nb::arg("log_sig"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("method") = 1, nb::arg("scalar_term") = false, nb::arg("n_jobs") = 1);

    m.def("logsig_to_sig_backprop", [](nb::object log_sig_obj, nb::object sig_derivs,
                                       int64_t dimension, int64_t degree,
                                       bool time_aug, bool lead_lag, int method,
                                       bool scalar_term, int n_jobs) -> nb::object {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        const auto parsed_method = parse_log_sig_conversion_method(method);
        check_n_jobs(n_jobs);

        uint64_t ad = aug_dim(dim, time_aug, lead_lag);
        const uint64_t full_len = checked_sig_length(ad, deg, true);
        SigView data;
        if (parsed_method == LogSigMethod::Expanded) {
            std::tie(data, scalar_term) = extract_sig_with_optional_scalar(log_sig_obj, full_len, "log_sig");
        } else {
            data = extract_sig(log_sig_obj, checked_log_sig_length(ad, deg), "log_sig");
        }
        uint64_t slen = scalar_term ? full_len : full_len - 1;

        SigView derivs = extract_sig(sig_derivs, slen, "sig_derivs", true);
        check_compatible(data.arr, derivs.arr, data.batch_shape, derivs.batch_shape, "log_sig and sig_derivs");

        Shape out_shape = data.batch_shape;
        out_shape.push_back(data.arr.shape.back());
        ArrayView result = alloc_output(data.arr, out_shape);
        if (data.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            if (data.arr.device == DeviceKind::CPU) {
                return run_native(FnPair{::logsig_to_sig_backprop_f, ::logsig_to_sig_backprop_d}.get<T>(),
                    data.arr.cptr<T>(), result.mptr<T>(), derivs.arr.cptr<T>(), data.batch_size, dim, deg,
                    time_aug, lead_lag, method, scalar_term, n_jobs);
            }
            return run_cuda_op(data.arr.torch_device, cuda_api().logsig_to_sig_backprop.get<T>(),
                data.arr.cptr<T>(), result.mptr<T>(), derivs.arr.cptr<T>(), data.batch_size, ad, deg, method,
                scalar_term);
        });
        if (err) {
            throw_native_error("pysiglib.logsig_to_sig_backprop", err, result.device);
        }
        return result.owner;
    }, nb::arg("log_sig"), nb::arg("sig_derivs"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("method") = 1, nb::arg("scalar_term") = false, nb::arg("n_jobs") = 1);
}

} // namespace pysiglib_nb
