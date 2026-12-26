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

namespace pysiglib_nb {

namespace {

void check_log_sig_method(int method) {
    if (method < 0 || method > 3) {
        throw nb::value_error(("method must be one of 0, 1, 2 or 3. Got " + std::to_string(method) + " instead.").c_str());
    }
}

void check_device_str(const std::string& device) {
    if (device != "cpu" && device != "cuda" && device != "both") {
        throw nb::value_error("device must be 'cpu', 'cuda', or 'both'");
    }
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
        check_log_sig_method(method);
        check_device_str(device);
        if (method == 0) return;

        uint64_t dim = static_cast<uint64_t>(dimension);
        uint64_t deg = static_cast<uint64_t>(degree);
        uint64_t ad = aug_dim(dim, time_aug, lead_lag);

        if (device == "cpu" || device == "both") {
            int err = run_cpu_op([&]() {
                return ::prepare_log_sig(ad, deg, method, use_disk);
            });
            if (err) {
                throw_native_error("pysiglib.prepare_log_sig", err, DeviceKind::CPU);
            }
        }
        if (cuda_api().loaded && (device == "cuda" || device == "both")) {
            int err = run_cpu_op([&]() {
                return cuda_api().prepare_log_sig(ad, deg, method, use_disk);
            });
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
        check_log_sig_method(method);
        if (method == 3) {
            throw nb::value_error("method=3 is not supported in sig_to_log_sig. Use log_sig(path, degree, method=3) instead.");
        }
        check_n_jobs(n_jobs);

        uint64_t ad = aug_dim(dim, time_aug, lead_lag);
        bool scalar_term = infer_scalar_term(sig_obj, dim, deg, time_aug, lead_lag);
        uint64_t slen = checked_sig_length(ad, deg, scalar_term);
        SigView data = extract_sig(sig_obj, slen, "sig");
        uint64_t out_len = method ? checked_log_sig_length(ad, deg) : slen;

        SmallShape out_shape = data.batch_shape;
        out_shape.push(static_cast<int64_t>(out_len));
        ArrayView result = alloc_output(data.arr, out_shape);
        if (data.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            if (data.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::sig_to_log_sig_f(
                            data.arr.cptr<float>(), result.mptr<float>(),
                            data.batch_size, dim, deg, time_aug, lead_lag, method, scalar_term, n_jobs);
                    } else {
                        return ::sig_to_log_sig_d(
                            data.arr.cptr<double>(), result.mptr<double>(),
                            data.batch_size, dim, deg, time_aug, lead_lag, method, scalar_term, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().sig_to_log_sig.get<T>();
            return run_cuda_op(data.arr.torch_device, [&]() {
                return fn(
                    data.arr.cptr<T>(), result.mptr<T>(),
                    data.batch_size, ad, deg, method, scalar_term);
            });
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
        check_log_sig_method(method);
        if (method == 3) {
            throw nb::value_error("method=3 is not supported in sig_to_log_sig_backprop. Use log_sig_backprop instead.");
        }
        check_n_jobs(n_jobs);

        uint64_t ad = aug_dim(dim, time_aug, lead_lag);
        bool scalar_term = infer_scalar_term(sig_obj, dim, deg, time_aug, lead_lag);
        uint64_t slen = checked_sig_length(ad, deg, scalar_term);
        uint64_t ls_len = method ? checked_log_sig_length(ad, deg) : slen;

        SigView data = extract_sig(sig_obj, slen, "sig");
        SigView derivs = extract_sig(log_sig_derivs, ls_len, "log_sig_derivs", method == 0);
        check_compatible(data.arr, derivs.arr, data.batch_shape, derivs.batch_shape, "sig and log_sig_derivs");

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
                        return ::sig_to_log_sig_backprop_f(
                            data.arr.cptr<float>(), result.mptr<float>(), derivs.arr.cptr<float>(),
                            data.batch_size, dim, deg, time_aug, lead_lag, method, scalar_term, n_jobs);
                    } else {
                        return ::sig_to_log_sig_backprop_d(
                            data.arr.cptr<double>(), result.mptr<double>(), derivs.arr.cptr<double>(),
                            data.batch_size, dim, deg, time_aug, lead_lag, method, scalar_term, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().sig_to_log_sig_backprop.get<T>();
            return run_cuda_op(data.arr.torch_device, [&]() {
                return fn(
                    data.arr.cptr<T>(), result.mptr<T>(), derivs.arr.cptr<T>(),
                    data.batch_size, ad, deg, method, scalar_term);
            });
        });
        if (err) {
            throw_native_error("pysiglib.sig_to_log_sig_backprop", err, result.device);
        }
        return result.owner;
    }, nb::arg("sig"), nb::arg("log_sig_derivs"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("method") = 1, nb::arg("n_jobs") = 1);

    m.def("log_sig_from_path", [](nb::object path, int64_t degree, int n_jobs) -> nb::object {
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        PathView data = extract_path(path, false, false, 1.0, "path");
        uint64_t ls_len = checked_log_sig_length(data.data_dimension, deg);

        SmallShape out_shape = data.batch_shape;
        out_shape.push(static_cast<int64_t>(ls_len));
        ArrayView result = alloc_output(data.arr, out_shape);
        if (data.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            if (data.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::log_sig_from_path_f(
                            data.arr.cptr<float>(), result.mptr<float>(),
                            data.batch_size, data.data_length, data.data_dimension, deg, n_jobs);
                    } else {
                        return ::log_sig_from_path_d(
                            data.arr.cptr<double>(), result.mptr<double>(),
                            data.batch_size, data.data_length, data.data_dimension, deg, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().log_sig_from_path.get<T>();
            return run_cuda_op(data.arr.torch_device, [&]() {
                return fn(
                    data.arr.cptr<T>(), result.mptr<T>(),
                    data.batch_size, data.data_length, data.data_dimension, deg);
            });
        });
        if (err) {
            throw_native_error("pysiglib.log_sig (method=3)", err, result.device);
        }
        return result.owner;
    }, nb::arg("path"), nb::arg("degree"), nb::arg("n_jobs") = 1);

    m.def("log_sig_from_path_backprop", [](nb::object grad_output, nb::object path,
                                           int64_t degree, int n_jobs) -> nb::object {
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        PathView data = extract_path(path, false, false, 1.0, "path");
        uint64_t ls_len = checked_log_sig_length(data.data_dimension, deg);
        SigView derivs = extract_sig(grad_output, ls_len, "grad_output");
        check_compatible(data.arr, derivs.arr, data.batch_shape, derivs.batch_shape, "path and grad_output");

        SmallShape out_shape = data.batch_shape;
        out_shape.push(static_cast<int64_t>(data.data_length));
        out_shape.push(static_cast<int64_t>(data.data_dimension));
        ArrayView result = alloc_output(data.arr, out_shape);
        if (data.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            if (data.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::log_sig_from_path_backprop_f(
                            derivs.arr.cptr<float>(), result.mptr<float>(), data.arr.cptr<float>(),
                            data.batch_size, data.data_length, data.data_dimension, deg, n_jobs);
                    } else {
                        return ::log_sig_from_path_backprop_d(
                            derivs.arr.cptr<double>(), result.mptr<double>(), data.arr.cptr<double>(),
                            data.batch_size, data.data_length, data.data_dimension, deg, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().log_sig_from_path_backprop.get<T>();
            return run_cuda_op(data.arr.torch_device, [&]() {
                return fn(
                    derivs.arr.cptr<T>(), result.mptr<T>(), data.arr.cptr<T>(),
                    data.batch_size, data.data_length, data.data_dimension, deg);
            });
        });
        if (err) {
            throw_native_error("pysiglib.log_sig_from_path_backprop", err, result.device);
        }
        return result.owner;
    }, nb::arg("grad_output"), nb::arg("path"), nb::arg("degree"), nb::arg("n_jobs") = 1);

    m.def("log_sig_combine", [](nb::object ls1, nb::object ls2, int64_t dimension, int64_t degree,
                                bool time_aug, bool lead_lag, int n_jobs) -> nb::object {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        uint64_t ad = aug_dim(dim, time_aug, lead_lag);
        uint64_t ls_len = checked_log_sig_length(ad, deg);

        SigView s1 = extract_sig(ls1, ls_len, "log_sig1");
        SigView s2 = extract_sig(ls2, ls_len, "log_sig2");
        check_compatible(s1.arr, s2.arr, s1.batch_shape, s2.batch_shape, "log_sig1, log_sig2");

        SmallShape out_shape = s1.batch_shape;
        out_shape.push(static_cast<int64_t>(ls_len));
        ArrayView result = alloc_output(s1.arr, out_shape);
        if (s1.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(s1.arr.dtype, [&]<typename T>() {
            if (s1.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::log_sig_combine_f(
                            s1.arr.cptr<float>(), s2.arr.cptr<float>(), result.mptr<float>(),
                            s1.batch_size, ad, deg, n_jobs);
                    } else {
                        return ::log_sig_combine_d(
                            s1.arr.cptr<double>(), s2.arr.cptr<double>(), result.mptr<double>(),
                            s1.batch_size, ad, deg, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().log_sig_combine.get<T>();
            return run_cuda_op(s1.arr.torch_device, [&]() {
                return fn(
                    s1.arr.cptr<T>(), s2.arr.cptr<T>(), result.mptr<T>(),
                    s1.batch_size, ad, deg);
            });
        });
        if (err) {
            throw_native_error("pysiglib.log_sig_combine", err, result.device);
        }
        return result.owner;
    }, nb::arg("log_sig1"), nb::arg("log_sig2"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false, nb::arg("n_jobs") = 1);

    m.def("log_sig_combine_backprop", [](nb::object deriv, nb::object ls1, nb::object ls2,
                                         int64_t dimension, int64_t degree,
                                         bool time_aug, bool lead_lag, int n_jobs) -> nb::tuple {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        uint64_t ad = aug_dim(dim, time_aug, lead_lag);
        uint64_t ls_len = checked_log_sig_length(ad, deg);

        SigView s1 = extract_sig(ls1, ls_len, "ls1");
        SigView s2 = extract_sig(ls2, ls_len, "ls2");
        SigView dv = extract_sig(deriv, ls_len, "deriv");
        check_compatible(s1.arr, s2.arr, s1.batch_shape, s2.batch_shape, "ls1, ls2, deriv");
        check_compatible(s1.arr, dv.arr, s1.batch_shape, dv.batch_shape, "ls1, ls2, deriv");

        SmallShape out_shape = s1.batch_shape;
        out_shape.push(static_cast<int64_t>(ls_len));
        ArrayView r1 = alloc_output(s1.arr, out_shape);
        ArrayView r2 = alloc_output(s1.arr, out_shape);
        if (s1.batch_size == 0) {
            return nb::make_tuple(r1.owner, r2.owner);
        }

        int err = dispatch_dtype(s1.arr.dtype, [&]<typename T>() {
            if (s1.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::log_sig_combine_backprop_f(
                            dv.arr.cptr<float>(), r1.mptr<float>(), r2.mptr<float>(),
                            s1.arr.cptr<float>(), s2.arr.cptr<float>(),
                            s1.batch_size, ad, deg, n_jobs);
                    } else {
                        return ::log_sig_combine_backprop_d(
                            dv.arr.cptr<double>(), r1.mptr<double>(), r2.mptr<double>(),
                            s1.arr.cptr<double>(), s2.arr.cptr<double>(),
                            s1.batch_size, ad, deg, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().log_sig_combine_backprop.get<T>();
            return run_cuda_op(s1.arr.torch_device, [&]() {
                return fn(
                    dv.arr.cptr<T>(), r1.mptr<T>(), r2.mptr<T>(),
                    s1.arr.cptr<T>(), s2.arr.cptr<T>(),
                    s1.batch_size, ad, deg);
            });
        });
        if (err) {
            throw_native_error("pysiglib.log_sig_combine_backprop", err, r1.device);
        }
        return nb::make_tuple(r1.owner, r2.owner);
    }, nb::arg("deriv"), nb::arg("ls1"), nb::arg("ls2"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false, nb::arg("n_jobs") = 1);

    m.def("logsig_to_sig", [](nb::object log_sig_obj, int64_t dimension, int64_t degree,
                              bool time_aug, bool lead_lag, int method, bool scalar_term,
                              int n_jobs) -> nb::object {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        if (method != 0 && method != 1 && method != 2) {
            throw nb::value_error("method must be 0, 1, or 2");
        }
        check_n_jobs(n_jobs);

        uint64_t ad = aug_dim(dim, time_aug, lead_lag);
        uint64_t input_len = 0;
        if (method == 0) {
            scalar_term = infer_scalar_term(log_sig_obj, dim, deg, time_aug, lead_lag);
            input_len = checked_sig_length(ad, deg, scalar_term);
        } else {
            input_len = checked_log_sig_length(ad, deg);
        }
        uint64_t out_len = checked_sig_length(ad, deg, scalar_term);

        SigView data = extract_sig(log_sig_obj, input_len, "log_sig");
        SmallShape out_shape = data.batch_shape;
        out_shape.push(static_cast<int64_t>(out_len));
        ArrayView result = alloc_output(data.arr, out_shape);
        if (data.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            if (data.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::logsig_to_sig_f(
                            data.arr.cptr<float>(), result.mptr<float>(),
                            data.batch_size, dim, deg, time_aug, lead_lag, method, scalar_term, n_jobs);
                    } else {
                        return ::logsig_to_sig_d(
                            data.arr.cptr<double>(), result.mptr<double>(),
                            data.batch_size, dim, deg, time_aug, lead_lag, method, scalar_term, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().logsig_to_sig.get<T>();
            return run_cuda_op(data.arr.torch_device, [&]() {
                return fn(
                    data.arr.cptr<T>(), result.mptr<T>(),
                    data.batch_size, ad, deg, method, scalar_term);
            });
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
        if (method != 0 && method != 1 && method != 2) {
            throw nb::value_error("method must be 0, 1, or 2");
        }
        check_n_jobs(n_jobs);

        uint64_t ad = aug_dim(dim, time_aug, lead_lag);
        uint64_t input_len = 0;
        if (method == 0) {
            scalar_term = infer_scalar_term(log_sig_obj, dim, deg, time_aug, lead_lag);
            input_len = checked_sig_length(ad, deg, scalar_term);
        } else {
            input_len = checked_log_sig_length(ad, deg);
        }
        uint64_t slen = checked_sig_length(ad, deg, scalar_term);

        SigView data = extract_sig(log_sig_obj, input_len, "log_sig");
        SigView derivs = extract_sig(sig_derivs, slen, "sig_derivs", true);
        check_compatible(data.arr, derivs.arr, data.batch_shape, derivs.batch_shape, "log_sig and sig_derivs");

        SmallShape out_shape = data.batch_shape;
        out_shape.push(static_cast<int64_t>(input_len));
        ArrayView result = alloc_output(data.arr, out_shape);
        if (data.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            if (data.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::logsig_to_sig_backprop_f(
                            data.arr.cptr<float>(), result.mptr<float>(), derivs.arr.cptr<float>(),
                            data.batch_size, dim, deg, time_aug, lead_lag, method, scalar_term, n_jobs);
                    } else {
                        return ::logsig_to_sig_backprop_d(
                            data.arr.cptr<double>(), result.mptr<double>(), derivs.arr.cptr<double>(),
                            data.batch_size, dim, deg, time_aug, lead_lag, method, scalar_term, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().logsig_to_sig_backprop.get<T>();
            return run_cuda_op(data.arr.torch_device, [&]() {
                return fn(
                    data.arr.cptr<T>(), result.mptr<T>(), derivs.arr.cptr<T>(),
                    data.batch_size, ad, deg, method, scalar_term);
            });
        });
        if (err) {
            throw_native_error("pysiglib.logsig_to_sig_backprop", err, result.device);
        }
        return result.owner;
    }, nb::arg("log_sig"), nb::arg("sig_derivs"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("method") = 1, nb::arg("scalar_term") = false, nb::arg("n_jobs") = 1);

    m.def("log_sig_join", [](nb::object log_sig_obj, nb::object displacement,
                             int64_t dimension, int64_t degree, int n_jobs) -> nb::object {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        uint64_t ls_len = checked_log_sig_length(dim, deg);
        SigView lsv = extract_sig(log_sig_obj, ls_len, "log_sig");
        SigView disp = extract_sig(displacement, dim, "displacement");
        check_compatible(lsv.arr, disp.arr, lsv.batch_shape, disp.batch_shape, "log_sig and displacement");

        SmallShape out_shape = lsv.batch_shape;
        out_shape.push(static_cast<int64_t>(ls_len));
        ArrayView result = alloc_output(lsv.arr, out_shape);
        if (lsv.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(lsv.arr.dtype, [&]<typename T>() {
            if (lsv.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::log_sig_join_f(
                            lsv.arr.cptr<float>(), disp.arr.cptr<float>(), result.mptr<float>(),
                            lsv.batch_size, dim, deg, n_jobs);
                    } else {
                        return ::log_sig_join_d(
                            lsv.arr.cptr<double>(), disp.arr.cptr<double>(), result.mptr<double>(),
                            lsv.batch_size, dim, deg, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().log_sig_join.get<T>();
            return run_cuda_op(lsv.arr.torch_device, [&]() {
                return fn(
                    lsv.arr.cptr<T>(), disp.arr.cptr<T>(), result.mptr<T>(),
                    lsv.batch_size, dim, deg);
            });
        });
        if (err) {
            throw_native_error("pysiglib.log_sig_join", err, result.device);
        }
        return result.owner;
    }, nb::arg("log_sig"), nb::arg("displacement"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("n_jobs") = 1);

    m.def("log_sig_join_backprop", [](nb::object d_out, nb::object log_sig_obj, nb::object displacement,
                                      int64_t dimension, int64_t degree, int n_jobs) -> nb::tuple {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        uint64_t ls_len = checked_log_sig_length(dim, deg);
        SigView dout = extract_sig(d_out, ls_len, "d_out");
        SigView lsv = extract_sig(log_sig_obj, ls_len, "log_sig");
        SigView disp = extract_sig(displacement, dim, "displacement");
        check_compatible(dout.arr, lsv.arr, dout.batch_shape, lsv.batch_shape, "d_out and log_sig");
        check_compatible(lsv.arr, disp.arr, lsv.batch_shape, disp.batch_shape, "log_sig and displacement");

        SmallShape ls_shape = dout.batch_shape;
        ls_shape.push(static_cast<int64_t>(ls_len));
        SmallShape disp_shape = dout.batch_shape;
        disp_shape.push(static_cast<int64_t>(dim));

        ArrayView d_logsig = alloc_output(dout.arr, ls_shape);
        ArrayView d_disp = alloc_output(dout.arr, disp_shape);
        if (dout.batch_size == 0) {
            return nb::make_tuple(d_logsig.owner, d_disp.owner);
        }

        int err = dispatch_dtype(dout.arr.dtype, [&]<typename T>() {
            if (dout.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::log_sig_join_backprop_f(
                            dout.arr.cptr<float>(), d_logsig.mptr<float>(), d_disp.mptr<float>(),
                            lsv.arr.cptr<float>(), disp.arr.cptr<float>(),
                            dout.batch_size, dim, deg, n_jobs);
                    } else {
                        return ::log_sig_join_backprop_d(
                            dout.arr.cptr<double>(), d_logsig.mptr<double>(), d_disp.mptr<double>(),
                            lsv.arr.cptr<double>(), disp.arr.cptr<double>(),
                            dout.batch_size, dim, deg, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().log_sig_join_backprop.get<T>();
            return run_cuda_op(dout.arr.torch_device, [&]() {
                return fn(
                    dout.arr.cptr<T>(), d_logsig.mptr<T>(), d_disp.mptr<T>(),
                    lsv.arr.cptr<T>(), disp.arr.cptr<T>(),
                    dout.batch_size, dim, deg);
            });
        });
        if (err) {
            throw_native_error("pysiglib.log_sig_join_backprop", err, d_logsig.device);
        }
        return nb::make_tuple(d_logsig.owner, d_disp.owner);
    }, nb::arg("d_out"), nb::arg("log_sig"), nb::arg("displacement"), nb::arg("dimension"),
       nb::arg("degree"), nb::arg("n_jobs") = 1);
}

} // namespace pysiglib_nb
