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

void check_device_str(const std::string& device) {
    if (device != "cpu" && device != "cuda" && device != "both") {
        throw nb::value_error("device must be 'cpu', 'cuda', or 'both'");
    }
}

void throw_not_implemented(const char* msg) {
    PyErr_SetString(PyExc_NotImplementedError, msg);
    throw nb::python_error();
}

std::pair<uint64_t, uint64_t> validate_and_parse_tree_data(
    const std::vector<uint64_t>& tree_data,
    uint64_t aug_dimension,
    bool planar
) {
    const uint64_t td_len = static_cast<uint64_t>(tree_data.size());
    if (td_len == 0) {
        throw nb::value_error("branched_sig_coef tree_data must not be empty");
    }
    const uint64_t num_trees = tree_data[0];
    if (num_trees == 0) {
        throw nb::value_error("branched_sig_coef requires at least one tree");
    }
    if (num_trees > td_len - 1) {
        throw nb::value_error("branched_sig_coef tree_data is truncated");
    }

    uint64_t pos = 1;
    uint64_t max_nodes = 0;
    for (uint64_t i = 0; i < num_trees; ++i) {
        if (pos >= td_len) {
            throw nb::value_error("branched_sig_coef tree_data is truncated");
        }
        const uint64_t num_roots = tree_data[pos++];
        if (!planar && num_roots > 1) {
            throw nb::value_error("non-planar branched_sig_coef element must contain at most one tree");
        }
        if (num_roots > (td_len - pos) / 2) {
            throw nb::value_error("branched_sig_coef root count is invalid");
        }
        uint64_t nodes = 0;
        uint64_t pending = num_roots;
        while (pending > 0) {
            --pending;
            if (td_len - pos < 2) {
                throw nb::value_error("branched_sig_coef tree_data is truncated");
            }
            const uint64_t label = tree_data[pos++];
            const uint64_t num_children = tree_data[pos++];
            if (label >= aug_dimension) {
                throw nb::value_error("branched_sig_coef tree label is outside the path dimension");
            }
            ++nodes;
            if (num_children > (td_len - pos) / 2 || pending > (td_len - pos) / 2 - num_children) {
                throw nb::value_error("branched_sig_coef child count is invalid");
            }
            pending += num_children;
        }
        if (nodes > max_nodes) {
            max_nodes = nodes;
        }
    }
    if (pos != td_len) {
        throw nb::value_error("branched_sig_coef tree_data has trailing values");
    }
    return {num_trees, max_nodes};
}

} // namespace

void bind_branched(nb::module_& m) {
    m.def("branched_sig_length", [](int64_t dimension, int64_t degree, bool planar, bool scalar_term) -> uint64_t {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        return checked_branched_sig_length(dim, deg, planar, scalar_term);
    }, nb::arg("dimension"), nb::arg("degree"), nb::arg("planar") = false, nb::arg("scalar_term") = false);

    m.def("branched_log_sig_length", [](int64_t dimension, int64_t degree, bool planar) -> uint64_t {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        return checked_branched_log_sig_length(dim, deg, planar);
    }, nb::arg("dimension"), nb::arg("degree"), nb::arg("planar") = false);

    m.def("prepare_branched_sig", [](int64_t dimension, int64_t degree, bool use_disk,
                                     bool time_aug, bool lead_lag, bool planar,
                                     const std::string& device) {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        check_device_str(device);
        uint64_t ad = aug_dim(dim, time_aug, lead_lag);

        if (device == "cpu" || device == "both") {
            int err = run_cpu_op([&]() {
                return ::prepare_branched_sig(ad, deg, planar, use_disk);
            });
            if (err) {
                throw_native_error("pysiglib.prepare_branched_sig", err, DeviceKind::CPU);
            }
        }
        if (cuda_api().loaded && (device == "cuda" || device == "both")) {
            int err = run_cpu_op([&]() {
                return cuda_api().prepare_branched_sig(ad, deg, planar, use_disk);
            });
            if (err) {
                throw_native_error("pysiglib.prepare_branched_sig (CUDA)", err, DeviceKind::CUDA);
            }
        }
    }, nb::arg("dimension"), nb::arg("degree"), nb::arg("use_disk") = false,
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("planar") = false, nb::arg("device") = "both");

    m.def("prepare_branched_log_sig", [](int64_t dimension, int64_t degree, int method,
                                         bool use_disk, bool time_aug, bool lead_lag,
                                         bool planar, const std::string& device) {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        check_device_str(device);
        uint64_t ad = aug_dim(dim, time_aug, lead_lag);

        if (device == "cpu" || device == "both") {
            int err = run_cpu_op([&]() {
                return ::prepare_branched_log_sig(ad, deg, method, planar, use_disk);
            });
            if (err) {
                throw_native_error("pysiglib.prepare_branched_log_sig", err, DeviceKind::CPU);
            }
        }
        if (method == 3 && deg > 20 && cuda_api().loaded && (device == "cuda" || device == "both")) {
            throw_not_implemented("CUDA MKW BCH method supports degree at most 20");
        }
        if (cuda_api().loaded && (device == "cuda" || device == "both")) {
            int err = run_cpu_op([&]() {
                return cuda_api().prepare_branched_log_sig(ad, deg, method, planar, use_disk);
            });
            if (err) {
                throw_native_error("pysiglib.prepare_branched_log_sig (CUDA)", err, DeviceKind::CUDA);
            }
        }
    }, nb::arg("dimension"), nb::arg("degree"), nb::arg("method"),
       nb::arg("use_disk") = false, nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("planar") = false, nb::arg("device") = "both");

    m.def("prepare_branched_sig_coef", [](std::vector<uint64_t> tree_data, int64_t dimension,
                                          int64_t aug_dimension, int64_t degree,
                                          bool planar, bool use_disk, const std::string& device) {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t ad = check_non_neg(aug_dimension, "aug_dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        check_device_str(device);

        const uint64_t* td_ptr = tree_data.data();
        const uint64_t td_len = static_cast<uint64_t>(tree_data.size());

        if (device == "cpu" || device == "both") {
            int err = run_cpu_op([&]() {
                return ::prepare_branched_sig_coef(td_ptr, td_len, dim, ad, deg, planar, use_disk);
            });
            if (err) {
                throw_native_error("pysiglib.prepare_branched_sig_coef", err, DeviceKind::CPU);
            }
        }
        if (cuda_api().loaded && (device == "cuda" || device == "both")) {
            int err = run_cpu_op([&]() {
                return cuda_api().prepare_branched_sig_coef(td_ptr, td_len, dim, ad, deg, planar, use_disk);
            });
            if (err) {
                throw_native_error("pysiglib.prepare_branched_sig_coef (CUDA)", err, DeviceKind::CUDA);
            }
        }
    }, nb::arg("tree_data"), nb::arg("dimension"), nb::arg("aug_dimension"), nb::arg("degree"),
       nb::arg("planar") = false, nb::arg("use_disk") = false, nb::arg("device") = "both");

    m.def("branched_sig", [](nb::object path, int64_t degree, bool time_aug, bool lead_lag,
                             double end_time, bool planar, bool scalar_term,
                             nb::object correction, int n_jobs) -> nb::object {
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        PathView data = extract_path(path, time_aug, lead_lag, end_time, "path");
        CorrectionView corr = extract_correction(correction, data, deg);
        uint64_t bsig_len = checked_branched_sig_length(data.dimension, deg, planar, scalar_term);

        SmallShape out_shape = data.batch_shape;
        out_shape.push(static_cast<int64_t>(bsig_len));
        ArrayView result = alloc_output(data.arr, out_shape);
        if (data.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            if (data.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::branched_sig_f(
                            data.arr.cptr<float>(), result.mptr<float>(),
                            data.batch_size, data.data_dimension, data.data_length, deg,
                            n_jobs, data.time_aug, data.lead_lag, static_cast<float>(data.end_time),
                            planar, scalar_term,
                            corr.cptr<float>(), corr.length, corr.batch_stride, corr.segment_stride);
                    } else {
                        return ::branched_sig_d(
                            data.arr.cptr<double>(), result.mptr<double>(),
                            data.batch_size, data.data_dimension, data.data_length, deg,
                            n_jobs, data.time_aug, data.lead_lag, data.end_time,
                            planar, scalar_term,
                            corr.cptr<double>(), corr.length, corr.batch_stride, corr.segment_stride);
                    }
                });
            }
            auto fn = cuda_api().branched_sig.get<T>();
            return run_cuda_op(data.arr.torch_device, [&]() {
                return fn(
                    data.arr.cptr<T>(), result.mptr<T>(),
                    data.batch_size, data.data_dimension, data.data_length, deg,
                    data.time_aug, data.lead_lag, static_cast<T>(data.end_time),
                    planar, scalar_term,
                    corr.cptr<T>(), corr.length, corr.batch_stride, corr.segment_stride);
            });
        });
        if (err) {
            throw_native_error("pysiglib.branched_sig", err, result.device);
        }
        return result.owner;
    }, nb::arg("path"), nb::arg("degree"), nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("end_time") = 1.0, nb::arg("planar") = false, nb::arg("scalar_term") = false,
       nb::arg("correction") = nb::none(), nb::arg("n_jobs") = 1);

    m.def("branched_sig_backprop", [](nb::object path, nb::object bsig, nb::object bsig_derivs,
                                      int64_t degree, bool time_aug, bool lead_lag, double end_time,
                                      bool planar, nb::object correction, int n_jobs) -> nb::object {
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        PathView path_data = extract_path(path, time_aug, lead_lag, end_time, "path");
        CorrectionView corr = extract_correction(correction, path_data, deg);
        bool scalar_term = infer_branched_scalar_term(bsig, path_data.dimension, deg, planar);
        uint64_t bsig_len = checked_branched_sig_length(path_data.dimension, deg, planar, scalar_term);

        SigView sv = extract_sig(bsig, bsig_len, "bsig", true);
        SigView dv = extract_sig(bsig_derivs, bsig_len, "bsig_derivs", true);
        check_compatible(sv.arr, dv.arr, sv.batch_shape, dv.batch_shape, "bsig, bsig_derivs");
        check_compatible(path_data.arr, sv.arr, path_data.batch_shape, sv.batch_shape, "path and bsig");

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
                        return ::branched_sig_backprop_f(
                            path_data.arr.cptr<float>(), result.mptr<float>(),
                            dv.arr.cptr<float>(), sv.arr.cptr<float>(),
                            path_data.batch_size, path_data.data_dimension, path_data.data_length, deg,
                            n_jobs, path_data.time_aug, path_data.lead_lag,
                            static_cast<float>(path_data.end_time), planar, scalar_term,
                            corr.cptr<float>(), corr.length, corr.batch_stride, corr.segment_stride);
                    } else {
                        return ::branched_sig_backprop_d(
                            path_data.arr.cptr<double>(), result.mptr<double>(),
                            dv.arr.cptr<double>(), sv.arr.cptr<double>(),
                            path_data.batch_size, path_data.data_dimension, path_data.data_length, deg,
                            n_jobs, path_data.time_aug, path_data.lead_lag,
                            path_data.end_time, planar, scalar_term,
                            corr.cptr<double>(), corr.length, corr.batch_stride, corr.segment_stride);
                    }
                });
            }
            auto fn = cuda_api().branched_sig_backprop.get<T>();
            return run_cuda_op(path_data.arr.torch_device, [&]() {
                return fn(
                    path_data.arr.cptr<T>(), result.mptr<T>(),
                    dv.arr.cptr<T>(), sv.arr.cptr<T>(),
                    path_data.batch_size, path_data.data_dimension, path_data.data_length, deg,
                    path_data.time_aug, path_data.lead_lag,
                    static_cast<T>(path_data.end_time), planar, scalar_term,
                    corr.cptr<T>(), corr.length, corr.batch_stride, corr.segment_stride);
            });
        });
        if (err) {
            throw_native_error("pysiglib.branched_sig_backprop", err, result.device);
        }
        return result.owner;
    }, nb::arg("path"), nb::arg("bsig"), nb::arg("bsig_derivs"), nb::arg("degree"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false, nb::arg("end_time") = 1.0,
       nb::arg("planar") = false, nb::arg("correction") = nb::none(), nb::arg("n_jobs") = 1);

    m.def("branched_sig_combine", [](nb::object bsig1, nb::object bsig2, int64_t dimension,
                                     int64_t degree, bool planar, int n_jobs) -> nb::object {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        bool scalar_term = infer_branched_scalar_term(bsig1, dim, deg, planar);
        uint64_t bsig_len = checked_branched_sig_length(dim, deg, planar, scalar_term);
        SigView s1 = extract_sig(bsig1, bsig_len, "bsig1");
        SigView s2 = extract_sig(bsig2, bsig_len, "bsig2");
        check_compatible(s1.arr, s2.arr, s1.batch_shape, s2.batch_shape, "bsig1, bsig2");

        SmallShape out_shape = s1.batch_shape;
        out_shape.push(static_cast<int64_t>(bsig_len));
        ArrayView result = alloc_output(s1.arr, out_shape);
        if (s1.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(s1.arr.dtype, [&]<typename T>() {
            if (s1.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::branched_sig_combine_f(
                            s1.arr.cptr<float>(), s2.arr.cptr<float>(), result.mptr<float>(),
                            s1.batch_size, dim, deg, n_jobs, planar, scalar_term);
                    } else {
                        return ::branched_sig_combine_d(
                            s1.arr.cptr<double>(), s2.arr.cptr<double>(), result.mptr<double>(),
                            s1.batch_size, dim, deg, n_jobs, planar, scalar_term);
                    }
                });
            }
            auto fn = cuda_api().branched_sig_combine.get<T>();
            return run_cuda_op(s1.arr.torch_device, [&]() {
                return fn(
                    s1.arr.cptr<T>(), s2.arr.cptr<T>(), result.mptr<T>(),
                    s1.batch_size, dim, deg, planar, scalar_term);
            });
        });
        if (err) {
            throw_native_error("pysiglib.branched_sig_combine", err, result.device);
        }
        return result.owner;
    }, nb::arg("bsig1"), nb::arg("bsig2"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("planar") = false, nb::arg("n_jobs") = 1);

    m.def("branched_sig_combine_backprop", [](nb::object derivs, nb::object bsig1, nb::object bsig2,
                                              int64_t dimension, int64_t degree, bool planar,
                                              int n_jobs) -> nb::tuple {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        bool scalar_term = infer_branched_scalar_term(bsig1, dim, deg, planar);
        uint64_t bsig_len = checked_branched_sig_length(dim, deg, planar, scalar_term);

        SigView dv = extract_sig(derivs, bsig_len, "derivs", true);
        SigView s1 = extract_sig(bsig1, bsig_len, "bsig1", true);
        SigView s2 = extract_sig(bsig2, bsig_len, "bsig2", true);
        check_compatible(dv.arr, s1.arr, dv.batch_shape, s1.batch_shape, "derivs, bsig1, bsig2");
        check_compatible(dv.arr, s2.arr, dv.batch_shape, s2.batch_shape, "derivs, bsig1, bsig2");

        SmallShape out_shape = dv.batch_shape;
        out_shape.push(static_cast<int64_t>(bsig_len));
        ArrayView r1 = alloc_output(dv.arr, out_shape);
        ArrayView r2 = alloc_output(dv.arr, out_shape);
        if (dv.batch_size == 0) {
            return nb::make_tuple(r1.owner, r2.owner);
        }

        int err = dispatch_dtype(dv.arr.dtype, [&]<typename T>() {
            if (dv.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::branched_sig_combine_backprop_f(
                            s1.arr.cptr<float>(), s2.arr.cptr<float>(), dv.arr.cptr<float>(),
                            r1.mptr<float>(), r2.mptr<float>(),
                            dv.batch_size, dim, deg, n_jobs, planar, scalar_term);
                    } else {
                        return ::branched_sig_combine_backprop_d(
                            s1.arr.cptr<double>(), s2.arr.cptr<double>(), dv.arr.cptr<double>(),
                            r1.mptr<double>(), r2.mptr<double>(),
                            dv.batch_size, dim, deg, n_jobs, planar, scalar_term);
                    }
                });
            }
            auto fn = cuda_api().branched_sig_combine_backprop.get<T>();
            return run_cuda_op(dv.arr.torch_device, [&]() {
                return fn(
                    s1.arr.cptr<T>(), s2.arr.cptr<T>(), dv.arr.cptr<T>(),
                    r1.mptr<T>(), r2.mptr<T>(),
                    dv.batch_size, dim, deg, planar, scalar_term);
            });
        });
        if (err) {
            throw_native_error("pysiglib.branched_sig_combine_backprop", err, r1.device);
        }
        return nb::make_tuple(r1.owner, r2.owner);
    }, nb::arg("derivs"), nb::arg("bsig1"), nb::arg("bsig2"), nb::arg("dimension"),
       nb::arg("degree"), nb::arg("planar") = false, nb::arg("n_jobs") = 1);

    m.def("branched_sig_to_log_sig", [](nb::object bsig, int64_t dimension, int64_t degree,
                                        bool time_aug, bool lead_lag, bool planar,
                                        int method, int n_jobs) -> nb::object {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        uint64_t ad = aug_dim(dim, time_aug, lead_lag);
        bool scalar_term = infer_branched_scalar_term(bsig, ad, deg, planar);
        uint64_t bsig_len = checked_branched_sig_length(ad, deg, planar, scalar_term);
        SigView data = extract_sig(bsig, bsig_len, "bsig");
        uint64_t out_len = (method == 0) ? bsig_len : checked_branched_log_sig_length(ad, deg, true);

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
                        return ::branched_sig_to_log_sig_f(
                            data.arr.cptr<float>(), result.mptr<float>(),
                            data.batch_size, ad, deg, method, n_jobs, planar, scalar_term);
                    } else {
                        return ::branched_sig_to_log_sig_d(
                            data.arr.cptr<double>(), result.mptr<double>(),
                            data.batch_size, ad, deg, method, n_jobs, planar, scalar_term);
                    }
                });
            }
            auto fn = cuda_api().branched_sig_to_log_sig.get<T>();
            return run_cuda_op(data.arr.torch_device, [&]() {
                return fn(
                    data.arr.cptr<T>(), result.mptr<T>(),
                    data.batch_size, ad, deg, method, planar, scalar_term);
            });
        });
        if (err) {
            throw_native_error("pysiglib.branched_sig_to_log_sig", err, result.device);
        }
        return result.owner;
    }, nb::arg("bsig"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("planar") = false, nb::arg("method") = 0, nb::arg("n_jobs") = 1);

    m.def("branched_sig_to_log_sig_backprop", [](nb::object bsig, nb::object blogsig_derivs,
                                                 int64_t dimension, int64_t degree,
                                                 bool time_aug, bool lead_lag, bool planar,
                                                 int method, int n_jobs) -> nb::object {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        uint64_t ad = aug_dim(dim, time_aug, lead_lag);
        bool scalar_term = infer_branched_scalar_term(bsig, ad, deg, planar);
        uint64_t bsig_len = checked_branched_sig_length(ad, deg, planar, scalar_term);
        uint64_t bls_len = (method == 0) ? bsig_len : checked_branched_log_sig_length(ad, deg, true);

        SigView data = extract_sig(bsig, bsig_len, "bsig");
        SigView derivs = extract_sig(blogsig_derivs, bls_len, "blogsig_derivs", method == 0);
        check_compatible(data.arr, derivs.arr, data.batch_shape, derivs.batch_shape, "bsig and blogsig_derivs");

        SmallShape out_shape = data.batch_shape;
        out_shape.push(static_cast<int64_t>(bsig_len));
        ArrayView result = alloc_output(data.arr, out_shape);
        if (data.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            if (data.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::branched_sig_to_log_sig_backprop_f(
                            data.arr.cptr<float>(), derivs.arr.cptr<float>(), result.mptr<float>(),
                            data.batch_size, ad, deg, method, n_jobs, planar, scalar_term);
                    } else {
                        return ::branched_sig_to_log_sig_backprop_d(
                            data.arr.cptr<double>(), derivs.arr.cptr<double>(), result.mptr<double>(),
                            data.batch_size, ad, deg, method, n_jobs, planar, scalar_term);
                    }
                });
            }
            auto fn = cuda_api().branched_sig_to_log_sig_backprop.get<T>();
            return run_cuda_op(data.arr.torch_device, [&]() {
                return fn(
                    data.arr.cptr<T>(), derivs.arr.cptr<T>(), result.mptr<T>(),
                    data.batch_size, ad, deg, method, planar, scalar_term);
            });
        });
        if (err) {
            throw_native_error("pysiglib.branched_sig_to_log_sig_backprop", err, result.device);
        }
        return result.owner;
    }, nb::arg("bsig"), nb::arg("blogsig_derivs"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false,
       nb::arg("planar") = false, nb::arg("method") = 0, nb::arg("n_jobs") = 1);

    m.def("branched_log_sig_from_path", [](nb::object path, int64_t degree, int n_jobs) -> nb::object {
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        PathView data = extract_path(path, false, false, 1.0, "path");
        if (data.data_length == 0) {
            throw nb::value_error("branched_log_sig method 3 received an empty path");
        }
        if (data.arr.device != DeviceKind::CPU && deg > 20) {
            throw_not_implemented("CUDA MKW BCH method supports degree at most 20");
        }
        uint64_t out_len = checked_branched_log_sig_length(data.data_dimension, deg, true);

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
                        return ::branched_log_sig_from_path_f(
                            data.arr.cptr<float>(), result.mptr<float>(),
                            data.batch_size, data.data_length, data.data_dimension, deg, n_jobs);
                    } else {
                        return ::branched_log_sig_from_path_d(
                            data.arr.cptr<double>(), result.mptr<double>(),
                            data.batch_size, data.data_length, data.data_dimension, deg, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().branched_log_sig_from_path.get<T>();
            return run_cuda_op(data.arr.torch_device, [&]() {
                return fn(
                    data.arr.cptr<T>(), result.mptr<T>(),
                    data.batch_size, data.data_length, data.data_dimension, deg);
            });
        });
        if (err) {
            throw_native_error("pysiglib.branched_log_sig (method=3)", err, result.device);
        }
        return result.owner;
    }, nb::arg("path"), nb::arg("degree"), nb::arg("n_jobs") = 1);

    m.def("branched_log_sig_from_path_backprop", [](nb::object grad_output, nb::object path,
                                                    int64_t degree, int n_jobs) -> nb::object {
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        PathView data = extract_path(path, false, false, 1.0, "path");
        if (data.data_length == 0) {
            throw nb::value_error("branched_log_sig method 3 received an empty path");
        }
        if (data.arr.device != DeviceKind::CPU && deg > 20) {
            throw_not_implemented("CUDA MKW BCH method supports degree at most 20");
        }
        uint64_t out_len = checked_branched_log_sig_length(data.data_dimension, deg, true);
        SigView derivs = extract_sig(grad_output, out_len, "grad_output");
        check_compatible(data.arr, derivs.arr, data.batch_shape, derivs.batch_shape, "grad_output and path");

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
                        return ::branched_log_sig_from_path_backprop_f(
                            derivs.arr.cptr<float>(), result.mptr<float>(), data.arr.cptr<float>(),
                            data.batch_size, data.data_length, data.data_dimension, deg, n_jobs);
                    } else {
                        return ::branched_log_sig_from_path_backprop_d(
                            derivs.arr.cptr<double>(), result.mptr<double>(), data.arr.cptr<double>(),
                            data.batch_size, data.data_length, data.data_dimension, deg, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().branched_log_sig_from_path_backprop.get<T>();
            return run_cuda_op(data.arr.torch_device, [&]() {
                return fn(
                    derivs.arr.cptr<T>(), result.mptr<T>(), data.arr.cptr<T>(),
                    data.batch_size, data.data_length, data.data_dimension, deg);
            });
        });
        if (err) {
            throw_native_error("pysiglib.branched_log_sig_from_path_backprop", err, result.device);
        }
        return result.owner;
    }, nb::arg("grad_output"), nb::arg("path"), nb::arg("degree"), nb::arg("n_jobs") = 1);

    m.def("branched_log_sig_join", [](nb::object blogsig, nb::object displacement,
                                      int64_t dimension, int64_t degree,
                                      bool prepend, int n_jobs) -> nb::object {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        uint64_t bls_len = checked_branched_log_sig_length(dim, deg, true);
        SigView lsv = extract_sig(blogsig, bls_len, "blogsig");
        SigView disp = extract_sig(displacement, dim, "displacement");
        check_compatible(lsv.arr, disp.arr, lsv.batch_shape, disp.batch_shape, "join inputs");
        if (lsv.arr.device != DeviceKind::CPU && deg > 20) {
            throw_not_implemented("CUDA MKW BCH method supports degree at most 20");
        }

        SmallShape out_shape = lsv.batch_shape;
        out_shape.push(static_cast<int64_t>(bls_len));
        ArrayView result = alloc_output(lsv.arr, out_shape);
        if (lsv.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(lsv.arr.dtype, [&]<typename T>() {
            if (lsv.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::branched_log_sig_join_f(
                            lsv.arr.cptr<float>(), disp.arr.cptr<float>(), result.mptr<float>(),
                            lsv.batch_size, dim, deg, prepend, n_jobs);
                    } else {
                        return ::branched_log_sig_join_d(
                            lsv.arr.cptr<double>(), disp.arr.cptr<double>(), result.mptr<double>(),
                            lsv.batch_size, dim, deg, prepend, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().branched_log_sig_join.get<T>();
            return run_cuda_op(lsv.arr.torch_device, [&]() {
                return fn(
                    lsv.arr.cptr<T>(), disp.arr.cptr<T>(), result.mptr<T>(),
                    lsv.batch_size, dim, deg, prepend);
            });
        });
        if (err) {
            throw_native_error("pysiglib.branched_log_sig_join", err, result.device);
        }
        return result.owner;
    }, nb::arg("blogsig"), nb::arg("displacement"), nb::arg("dimension"), nb::arg("degree"),
       nb::arg("prepend") = false, nb::arg("n_jobs") = 1);

    m.def("branched_log_sig_join_backprop", [](nb::object derivs, nb::object blogsig, nb::object displacement,
                                               int64_t dimension, int64_t degree,
                                               bool prepend, int n_jobs) -> nb::tuple {
        uint64_t dim = check_non_neg(dimension, "dimension");
        uint64_t deg = check_non_neg(degree, "degree");
        check_n_jobs(n_jobs);

        uint64_t bls_len = checked_branched_log_sig_length(dim, deg, true);
        SigView lsv = extract_sig(blogsig, bls_len, "blogsig");
        SigView disp = extract_sig(displacement, dim, "displacement");
        SigView dv = extract_sig(derivs, bls_len, "derivs");
        check_compatible(lsv.arr, disp.arr, lsv.batch_shape, disp.batch_shape, "join inputs");
        check_compatible(lsv.arr, dv.arr, lsv.batch_shape, dv.batch_shape, "join inputs");
        if (lsv.arr.device != DeviceKind::CPU && deg > 20) {
            throw_not_implemented("CUDA MKW BCH method supports degree at most 20");
        }

        SmallShape ls_shape = lsv.batch_shape;
        ls_shape.push(static_cast<int64_t>(bls_len));
        SmallShape disp_shape = lsv.batch_shape;
        disp_shape.push(static_cast<int64_t>(dim));
        ArrayView d_logsig = alloc_output(lsv.arr, ls_shape);
        ArrayView d_disp = alloc_output(disp.arr, disp_shape);
        if (lsv.batch_size == 0) {
            return nb::make_tuple(d_logsig.owner, d_disp.owner);
        }

        int err = dispatch_dtype(lsv.arr.dtype, [&]<typename T>() {
            if (lsv.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::branched_log_sig_join_backprop_f(
                            dv.arr.cptr<float>(), d_logsig.mptr<float>(), d_disp.mptr<float>(),
                            lsv.arr.cptr<float>(), disp.arr.cptr<float>(),
                            lsv.batch_size, dim, deg, prepend, n_jobs);
                    } else {
                        return ::branched_log_sig_join_backprop_d(
                            dv.arr.cptr<double>(), d_logsig.mptr<double>(), d_disp.mptr<double>(),
                            lsv.arr.cptr<double>(), disp.arr.cptr<double>(),
                            lsv.batch_size, dim, deg, prepend, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().branched_log_sig_join_backprop.get<T>();
            return run_cuda_op(lsv.arr.torch_device, [&]() {
                return fn(
                    dv.arr.cptr<T>(), d_logsig.mptr<T>(), d_disp.mptr<T>(),
                    lsv.arr.cptr<T>(), disp.arr.cptr<T>(),
                    lsv.batch_size, dim, deg, prepend);
            });
        });
        if (err) {
            throw_native_error("pysiglib.branched_log_sig_join_backprop", err, d_logsig.device);
        }
        return nb::make_tuple(d_logsig.owner, d_disp.owner);
    }, nb::arg("derivs"), nb::arg("blogsig"), nb::arg("displacement"), nb::arg("dimension"),
       nb::arg("degree"), nb::arg("prepend") = false, nb::arg("n_jobs") = 1);

    m.def("branched_sig_coef", [](nb::object path, std::vector<uint64_t> tree_data,
                                  bool time_aug, bool lead_lag, double end_time,
                                  bool planar, nb::object correction, int n_jobs) -> nb::object {
        check_n_jobs(n_jobs);

        PathView data = extract_path(path, time_aug, lead_lag, end_time, "path");
        if (data.lead_lag && data.data_length == 0) {
            throw nb::value_error("lead_lag requires a path with at least one point");
        }
        auto [ntrees, deg] = validate_and_parse_tree_data(tree_data, data.dimension, planar);
        CorrectionView corr = extract_correction(correction, data, deg);

        SmallShape out_shape = data.batch_shape;
        out_shape.push(static_cast<int64_t>(ntrees));
        ArrayView result = alloc_output(data.arr, out_shape);
        if (data.batch_size == 0) {
            return result.owner;
        }

        const uint64_t* td_ptr = tree_data.data();
        const uint64_t td_len = static_cast<uint64_t>(tree_data.size());

        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            if (data.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::branched_sig_coef_f(
                            data.arr.cptr<float>(), result.mptr<float>(),
                            td_ptr, td_len, data.batch_size, data.data_dimension, data.data_length, deg,
                            n_jobs, data.time_aug, data.lead_lag, static_cast<float>(data.end_time), planar,
                            corr.cptr<float>(), corr.length, corr.batch_stride, corr.segment_stride);
                    } else {
                        return ::branched_sig_coef_d(
                            data.arr.cptr<double>(), result.mptr<double>(),
                            td_ptr, td_len, data.batch_size, data.data_dimension, data.data_length, deg,
                            n_jobs, data.time_aug, data.lead_lag, data.end_time, planar,
                            corr.cptr<double>(), corr.length, corr.batch_stride, corr.segment_stride);
                    }
                });
            }
            auto fn = cuda_api().branched_sig_coef.get<T>();
            return run_cuda_op(data.arr.torch_device, [&]() {
                return fn(
                    data.arr.cptr<T>(), result.mptr<T>(),
                    td_ptr, td_len, data.batch_size, data.data_dimension, data.data_length, deg,
                    data.time_aug, data.lead_lag, static_cast<T>(data.end_time), planar,
                    corr.cptr<T>(), corr.length, corr.batch_stride, corr.segment_stride);
            });
        });
        if (err) {
            throw_native_error("pysiglib.branched_sig_coef", err, result.device);
        }
        return result.owner;
    }, nb::arg("path"), nb::arg("tree_data"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false, nb::arg("end_time") = 1.0,
       nb::arg("planar") = false, nb::arg("correction") = nb::none(), nb::arg("n_jobs") = 1);

    m.def("branched_sig_coef_backprop", [](nb::object path, std::vector<uint64_t> tree_data,
                                           nb::object coefs, nb::object derivs,
                                           bool time_aug, bool lead_lag, double end_time,
                                           bool planar, nb::object correction, int n_jobs) -> nb::object {
        check_n_jobs(n_jobs);

        PathView path_data = extract_path(path, time_aug, lead_lag, end_time, "path");
        if (path_data.lead_lag && path_data.data_length == 0) {
            throw nb::value_error("lead_lag requires a path with at least one point");
        }
        auto [ntrees, deg] = validate_and_parse_tree_data(tree_data, path_data.dimension, planar);
        SigView cv = extract_sig(coefs, ntrees, "coefs");
        SigView dv = extract_sig(derivs, ntrees, "derivs");
        check_compatible(cv.arr, dv.arr, cv.batch_shape, dv.batch_shape, "coefs, derivs");
        check_compatible(path_data.arr, cv.arr, path_data.batch_shape, cv.batch_shape, "coefs, derivs and path");
        CorrectionView corr = extract_correction(correction, path_data, deg);

        SmallShape out_shape = path_data.batch_shape;
        out_shape.push(static_cast<int64_t>(path_data.data_length));
        out_shape.push(static_cast<int64_t>(path_data.data_dimension));
        ArrayView result = alloc_output(path_data.arr, out_shape);
        if (path_data.batch_size == 0) {
            return result.owner;
        }

        const uint64_t* td_ptr = tree_data.data();
        const uint64_t td_len = static_cast<uint64_t>(tree_data.size());

        int err = dispatch_dtype(path_data.arr.dtype, [&]<typename T>() {
            if (path_data.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::branched_sig_coef_backprop_f(
                            path_data.arr.cptr<float>(), result.mptr<float>(),
                            cv.arr.cptr<float>(), dv.arr.cptr<float>(),
                            td_ptr, td_len, path_data.batch_size, path_data.data_dimension,
                            path_data.data_length, deg, n_jobs, path_data.time_aug,
                            path_data.lead_lag, static_cast<float>(path_data.end_time), planar,
                            corr.cptr<float>(), corr.length, corr.batch_stride, corr.segment_stride);
                    } else {
                        return ::branched_sig_coef_backprop_d(
                            path_data.arr.cptr<double>(), result.mptr<double>(),
                            cv.arr.cptr<double>(), dv.arr.cptr<double>(),
                            td_ptr, td_len, path_data.batch_size, path_data.data_dimension,
                            path_data.data_length, deg, n_jobs, path_data.time_aug,
                            path_data.lead_lag, path_data.end_time, planar,
                            corr.cptr<double>(), corr.length, corr.batch_stride, corr.segment_stride);
                    }
                });
            }
            auto fn = cuda_api().branched_sig_coef_backprop.get<T>();
            return run_cuda_op(path_data.arr.torch_device, [&]() {
                return fn(
                    path_data.arr.cptr<T>(), result.mptr<T>(),
                    cv.arr.cptr<T>(), dv.arr.cptr<T>(),
                    td_ptr, td_len, path_data.batch_size, path_data.data_dimension,
                    path_data.data_length, deg, path_data.time_aug,
                    path_data.lead_lag, static_cast<T>(path_data.end_time), planar,
                    corr.cptr<T>(), corr.length, corr.batch_stride, corr.segment_stride);
            });
        });
        if (err) {
            throw_native_error("pysiglib.branched_sig_coef_backprop", err, result.device);
        }
        return result.owner;
    }, nb::arg("path"), nb::arg("tree_data"),
       nb::arg("coefs"), nb::arg("derivs"),
       nb::arg("time_aug") = false, nb::arg("lead_lag") = false, nb::arg("end_time") = 1.0,
       nb::arg("planar") = false, nb::arg("correction") = nb::none(), nb::arg("n_jobs") = 1);
}

} // namespace pysiglib_nb
