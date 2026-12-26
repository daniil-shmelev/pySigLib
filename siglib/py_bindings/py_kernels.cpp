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

SmallShape vec_to_shape(const std::vector<int64_t>& v) {
    SmallShape s;
    for (int64_t x : v) s.push(x);
    return s;
}

uint64_t dyadic_len(uint64_t path_len, uint64_t dyadic_order) {
    return ((path_len - 1) << dyadic_order) + 1;
}

} // namespace

void bind_kernels(nb::module_& m) {
    // 1. sig_kernel_paths (fused CPU/CUDA forward directly from paths)
    m.def("sig_kernel_paths", [](nb::object path1, nb::object path2,
                                 bool is_gram, bool symmetric,
                                 uint64_t do1, uint64_t do2,
                                 int kernel_type, double kernel_param,
                                 int n_jobs) -> nb::object {
        check_n_jobs(n_jobs);
        PathView p1 = extract_path(path1, false, false, 0.0, "path1");
        PathView p2 = extract_path(path2, false, false, 0.0, "path2");
        check_compatible(p1.arr, p2.arr, p1.batch_shape, p2.batch_shape, "path1, path2", !is_gram);
        if (p1.data_dimension != p2.data_dimension) {
            throw nb::value_error("path1, path2 have different dimensions");
        }

        SmallShape out_shape;
        if (is_gram) {
            out_shape.push(static_cast<int64_t>(p1.batch_size));
            out_shape.push(static_cast<int64_t>(p2.batch_size));
        } else {
            out_shape = p1.batch_shape;
        }
        ArrayView result = alloc_output(p1.arr, out_shape);
        if (p1.batch_size == 0 || p2.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(p1.arr.dtype, [&]<typename T>() {
            if (p1.arr.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::sig_kernel_paths_f(
                            p1.arr.cptr<float>(), p2.arr.cptr<float>(), result.mptr<float>(),
                            p1.batch_size, p2.batch_size, is_gram, symmetric,
                            p1.data_dimension, p1.data_length, p2.data_length,
                            do1, do2, kernel_type, static_cast<float>(kernel_param), n_jobs);
                    } else {
                        return ::sig_kernel_paths_d(
                            p1.arr.cptr<double>(), p2.arr.cptr<double>(), result.mptr<double>(),
                            p1.batch_size, p2.batch_size, is_gram, symmetric,
                            p1.data_dimension, p1.data_length, p2.data_length,
                            do1, do2, kernel_type, kernel_param, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().sig_kernel_paths.get<T>();
            return run_cuda_op(p1.arr.torch_device, [&]() {
                return fn(
                    p1.arr.cptr<T>(), p2.arr.cptr<T>(), result.mptr<T>(),
                    p1.batch_size, p2.batch_size, is_gram, symmetric,
                    p1.data_dimension, p1.data_length, p2.data_length,
                    do1, do2, kernel_type, static_cast<T>(kernel_param));
            });
        });
        if (err) {
            throw_native_error(is_gram ? "pysiglib.sig_kernel_gram" : "pysiglib.sig_kernel", err, result.device);
        }
        return result.owner;
    }, nb::arg("path1"), nb::arg("path2"), nb::arg("is_gram"), nb::arg("symmetric"),
       nb::arg("do1"), nb::arg("do2"), nb::arg("kernel_type"), nb::arg("kernel_param"),
       nb::arg("n_jobs") = 1);

    // 2. sig_kernel_paths_backprop (fused CPU/CUDA backward directly to path gradients)
    m.def("sig_kernel_paths_backprop", [](nb::object path1, nb::object path2, nb::object derivs,
                                          bool is_gram, bool symmetric,
                                          uint64_t do1, uint64_t do2,
                                          int kernel_type, double kernel_param,
                                          bool left_deriv, bool right_deriv,
                                          int n_jobs, const std::string& func_name) -> nb::tuple {
        check_n_jobs(n_jobs);
        PathView p1 = extract_path(path1, false, false, 0.0, "path1");
        PathView p2 = extract_path(path2, false, false, 0.0, "path2");
        ArrayView dv = extract_array(derivs, "derivs");

        ArrayView ld, rd;
        if (left_deriv) ld = alloc_output(p1.arr, p1.arr.shape);
        if (right_deriv) rd = alloc_output(p2.arr, p2.arr.shape);

        if (p1.batch_size > 0 && p2.batch_size > 0) {
            int err = dispatch_dtype(p1.arr.dtype, [&]<typename T>() {
                T* ld_ptr = left_deriv ? ld.mptr<T>() : nullptr;
                T* rd_ptr = right_deriv ? rd.mptr<T>() : nullptr;
                if (p1.arr.device == DeviceKind::CPU) {
                    return run_cpu_op([&]() {
                        if constexpr (std::is_same_v<T, float>) {
                            return ::sig_kernel_paths_backprop_f(
                                p1.arr.cptr<float>(), p2.arr.cptr<float>(), dv.cptr<float>(),
                                ld_ptr, rd_ptr, p1.batch_size, p2.batch_size, is_gram, symmetric,
                                p1.data_dimension, p1.data_length, p2.data_length,
                                do1, do2, kernel_type, static_cast<float>(kernel_param), n_jobs);
                        } else {
                            return ::sig_kernel_paths_backprop_d(
                                p1.arr.cptr<double>(), p2.arr.cptr<double>(), dv.cptr<double>(),
                                ld_ptr, rd_ptr, p1.batch_size, p2.batch_size, is_gram, symmetric,
                                p1.data_dimension, p1.data_length, p2.data_length,
                                do1, do2, kernel_type, kernel_param, n_jobs);
                        }
                    });
                }
                auto fn = cuda_api().sig_kernel_paths_backprop.get<T>();
                return run_cuda_op(p1.arr.torch_device, [&]() {
                    return fn(
                        p1.arr.cptr<T>(), p2.arr.cptr<T>(), dv.cptr<T>(),
                        ld_ptr, rd_ptr, p1.batch_size, p2.batch_size, is_gram, symmetric,
                        p1.data_dimension, p1.data_length, p2.data_length,
                        do1, do2, kernel_type, static_cast<T>(kernel_param));
                });
            });
            if (err) {
                std::string full_name = "pysiglib." + func_name;
                throw_native_error(full_name.c_str(), err, p1.arr.device);
            }
        }
        return nb::make_tuple(
            left_deriv ? ld.owner : nb::none(),
            right_deriv ? rd.owner : nb::none());
    }, nb::arg("path1"), nb::arg("path2"), nb::arg("derivs"),
       nb::arg("is_gram"), nb::arg("symmetric"),
       nb::arg("do1"), nb::arg("do2"), nb::arg("kernel_type"), nb::arg("kernel_param"),
       nb::arg("left_deriv"), nb::arg("right_deriv"),
       nb::arg("n_jobs") = 1, nb::arg("func_name") = "sig_kernel_backprop");

    // 3. sig_kernel_from_gram (finite difference PDE solver)
    m.def("sig_kernel_from_gram", [](nb::object gram_obj, std::vector<int64_t> batch_shape_vec,
                                     uint64_t dimension, uint64_t length1, uint64_t length2,
                                     uint64_t do1, uint64_t do2, bool return_grid,
                                     bool out_is_numpy, int n_jobs) -> nb::object {
        ArrayView gram = extract_array(gram_obj, "gram");
        SmallShape out_shape = vec_to_shape(batch_shape_vec);
        uint64_t batch_size = out_shape.product();
        if (return_grid) {
            out_shape.push(static_cast<int64_t>(dyadic_len(length1, do1)));
            out_shape.push(static_cast<int64_t>(dyadic_len(length2, do2)));
        }
        ArrayKind kind = out_is_numpy ? ArrayKind::NumPy : ArrayKind::Torch;
        ArrayView result = alloc_output_kind(kind, gram.dtype, gram.torch_device, out_shape);
        if (batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(gram.dtype, [&]<typename T>() {
            if (gram.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::sig_kernel_f(
                            gram.cptr<float>(), result.mptr<float>(),
                            batch_size, dimension, length1, length2, do1, do2, return_grid, n_jobs);
                    } else {
                        return ::sig_kernel_d(
                            gram.cptr<double>(), result.mptr<double>(),
                            batch_size, dimension, length1, length2, do1, do2, return_grid, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().sig_kernel.get<T>();
            return run_cuda_op(gram.torch_device, [&]() {
                return fn(
                    gram.cptr<T>(), result.mptr<T>(),
                    batch_size, dimension, length1, length2, do1, do2, return_grid);
            });
        });
        if (err) {
            throw_native_error("pysiglib.sig_kernel", err, result.device);
        }
        return result.owner;
    }, nb::arg("gram"), nb::arg("batch_shape"), nb::arg("dimension"),
       nb::arg("length1"), nb::arg("length2"), nb::arg("do1"), nb::arg("do2"),
       nb::arg("return_grid"), nb::arg("out_is_numpy"), nb::arg("n_jobs") = 1);

    // 4. sig_kernel_poly_from_gram (polynomial solver)
    m.def("sig_kernel_poly_from_gram", [](nb::object gram_obj, std::vector<int64_t> batch_shape_vec,
                                          uint64_t dimension, uint64_t length1, uint64_t length2,
                                          uint64_t order, bool return_grid, bool return_state,
                                          bool out_is_numpy, int n_jobs) -> nb::tuple {
        ArrayView gram = extract_array(gram_obj, "gram");
        SmallShape out_shape = vec_to_shape(batch_shape_vec);
        uint64_t batch_size = out_shape.product();
        if (return_grid) {
            out_shape.push(static_cast<int64_t>(length1));
            out_shape.push(static_cast<int64_t>(length2));
        }
        ArrayKind kind = out_is_numpy ? ArrayKind::NumPy : ArrayKind::Torch;
        ArrayView result = alloc_output_kind(kind, gram.dtype, gram.torch_device, out_shape);

        ArrayView state;
        if (return_state) {
            SmallShape st_shape;
            st_shape.push(static_cast<int64_t>(batch_size));
            st_shape.push(static_cast<int64_t>(length1 > 0 ? length1 - 1 : 0));
            st_shape.push(static_cast<int64_t>(length2 > 0 ? length2 - 1 : 0));
            st_shape.push(2);
            st_shape.push(static_cast<int64_t>(order + 1));
            state = alloc_output_kind(ArrayKind::Torch, gram.dtype, gram.torch_device, st_shape);
        }

        if (batch_size > 0) {
            int err = dispatch_dtype(gram.dtype, [&]<typename T>() {
                T* state_ptr = return_state ? state.mptr<T>() : nullptr;
                if (gram.device == DeviceKind::CPU) {
                    return run_cpu_op([&]() {
                        if constexpr (std::is_same_v<T, float>) {
                            return ::sig_kernel_poly_f(
                                gram.cptr<float>(), result.mptr<float>(), state_ptr,
                                batch_size, dimension, length1, length2, order, return_grid, n_jobs);
                        } else {
                            return ::sig_kernel_poly_d(
                                gram.cptr<double>(), result.mptr<double>(), state_ptr,
                                batch_size, dimension, length1, length2, order, return_grid, n_jobs);
                        }
                    });
                }
                auto fn = cuda_api().sig_kernel_poly.get<T>();
                return run_cuda_op(gram.torch_device, [&]() {
                    return fn(
                        gram.cptr<T>(), result.mptr<T>(), state_ptr,
                        batch_size, dimension, length1, length2, order, return_grid);
                });
            });
            if (err) {
                throw_native_error("pysiglib.sig_kernel", err, result.device);
            }
        }
        return nb::make_tuple(result.owner, return_state ? state.owner : nb::none());
    }, nb::arg("gram"), nb::arg("batch_shape"), nb::arg("dimension"),
       nb::arg("length1"), nb::arg("length2"), nb::arg("order"),
       nb::arg("return_grid"), nb::arg("return_state"), nb::arg("out_is_numpy"),
       nb::arg("n_jobs") = 1);

    // 5. sig_kernel_backprop_gram (FD or poly gram derivative)
    m.def("sig_kernel_backprop_gram", [](nb::object gram_obj, nb::object derivs_obj,
                                         nb::object k_grid_obj, nb::object state_obj,
                                         std::vector<int64_t> batch_shape_vec,
                                         uint64_t dimension, uint64_t length1, uint64_t length2,
                                         uint64_t do1, uint64_t do2,
                                         bool is_poly, uint64_t order,
                                         bool return_grid, int n_jobs) -> nb::object {
        ArrayView gram = extract_array(gram_obj, "gram");
        ArrayView derivs = extract_array(derivs_obj, "derivs");
        ArrayView k_grid;
        if (!k_grid_obj.is_none()) k_grid = extract_array(k_grid_obj, "k_grid");
        ArrayView state;
        if (!state_obj.is_none()) state = extract_array(state_obj, "state");

        SmallShape out_shape = vec_to_shape(batch_shape_vec);
        uint64_t batch_size = out_shape.product();
        out_shape.push(static_cast<int64_t>(length1 - 1));
        out_shape.push(static_cast<int64_t>(length2 - 1));
        ArrayView result = alloc_output_kind(ArrayKind::Torch, gram.dtype, gram.torch_device, out_shape);
        if (batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(gram.dtype, [&]<typename T>() {
            if (is_poly) {
                const T* state_ptr = state_obj.is_none() ? nullptr : state.cptr<T>();
                if (gram.device == DeviceKind::CPU) {
                    return run_cpu_op([&]() {
                        if constexpr (std::is_same_v<T, float>) {
                            return ::sig_kernel_poly_backprop_f(
                                gram.cptr<float>(), result.mptr<float>(), derivs.cptr<float>(),
                                state_ptr, batch_size, dimension, length1, length2, order, return_grid, n_jobs);
                        } else {
                            return ::sig_kernel_poly_backprop_d(
                                gram.cptr<double>(), result.mptr<double>(), derivs.cptr<double>(),
                                state_ptr, batch_size, dimension, length1, length2, order, return_grid, n_jobs);
                        }
                    });
                }
                auto fn = cuda_api().sig_kernel_poly_backprop.get<T>();
                return run_cuda_op(gram.torch_device, [&]() {
                    return fn(
                        gram.cptr<T>(), result.mptr<T>(), derivs.cptr<T>(),
                        state_ptr, batch_size, dimension, length1, length2, order, return_grid);
                });
            } else {
                const T* kg_ptr = k_grid_obj.is_none() ? nullptr : k_grid.cptr<T>();
                if (gram.device == DeviceKind::CPU) {
                    return run_cpu_op([&]() {
                        if constexpr (std::is_same_v<T, float>) {
                            return ::sig_kernel_backprop_f(
                                gram.cptr<float>(), result.mptr<float>(), derivs.cptr<float>(),
                                kg_ptr, batch_size, dimension, length1, length2, do1, do2, return_grid, n_jobs);
                        } else {
                            return ::sig_kernel_backprop_d(
                                gram.cptr<double>(), result.mptr<double>(), derivs.cptr<double>(),
                                kg_ptr, batch_size, dimension, length1, length2, do1, do2, return_grid, n_jobs);
                        }
                    });
                }
                auto fn = cuda_api().sig_kernel_backprop.get<T>();
                return run_cuda_op(gram.torch_device, [&]() {
                    return fn(
                        gram.cptr<T>(), result.mptr<T>(), derivs.cptr<T>(),
                        kg_ptr, batch_size, dimension, length1, length2, do1, do2, return_grid);
                });
            }
        });
        if (err) {
            throw_native_error("pysiglib.sig_kernel_backprop", err, result.device);
        }
        return result.owner;
    }, nb::arg("gram"), nb::arg("derivs"), nb::arg("k_grid").none(), nb::arg("state").none(),
       nb::arg("batch_shape"), nb::arg("dimension"), nb::arg("length1"), nb::arg("length2"),
       nb::arg("do1"), nb::arg("do2"), nb::arg("is_poly"), nb::arg("order"),
       nb::arg("return_grid"), nb::arg("n_jobs") = 1);

    // 6. branched_sig_kernel_from_gram (FD forward)
    m.def("branched_sig_kernel_from_gram", [](nb::object gram_obj, std::vector<int64_t> batch_shape_vec,
                                              uint64_t dimension, uint64_t length1, uint64_t length2,
                                              uint64_t depth, uint64_t do1, uint64_t do2,
                                              bool return_grid, bool out_is_numpy, int n_jobs) -> nb::object {
        ArrayView gram = extract_array(gram_obj, "gram");
        SmallShape out_shape = vec_to_shape(batch_shape_vec);
        uint64_t batch_size = out_shape.product();
        if (return_grid) {
            out_shape.push(static_cast<int64_t>(dyadic_len(length1, do1)));
            out_shape.push(static_cast<int64_t>(dyadic_len(length2, do2)));
        }
        ArrayKind kind = out_is_numpy ? ArrayKind::NumPy : ArrayKind::Torch;
        ArrayView result = alloc_output_kind(kind, gram.dtype, gram.torch_device, out_shape);

        if (batch_size > 0) {
            int err = dispatch_dtype(gram.dtype, [&]<typename T>() {
                if (gram.device == DeviceKind::CPU) {
                    return run_cpu_op([&]() {
                        if constexpr (std::is_same_v<T, float>) {
                            return ::branched_sig_kernel_f(
                                gram.cptr<float>(), result.mptr<float>(),
                                batch_size, dimension, length1, length2, depth, do1, do2, return_grid, n_jobs);
                        } else {
                            return ::branched_sig_kernel_d(
                                gram.cptr<double>(), result.mptr<double>(),
                                batch_size, dimension, length1, length2, depth, do1, do2, return_grid, n_jobs);
                        }
                    });
                }
                auto fn = cuda_api().branched_sig_kernel.get<T>();
                return run_cuda_op(gram.torch_device, [&]() {
                    return fn(
                        gram.cptr<T>(), result.mptr<T>(),
                        batch_size, dimension, length1, length2, depth, do1, do2, return_grid);
                });
            });
            if (err) {
                throw_native_error("pysiglib.branched_sig_kernel", err, result.device);
            }
        }
        return result.owner;
    }, nb::arg("gram"), nb::arg("batch_shape"), nb::arg("dimension"),
       nb::arg("length1"), nb::arg("length2"), nb::arg("depth"),
       nb::arg("do1"), nb::arg("do2"), nb::arg("return_grid"),
       nb::arg("out_is_numpy"), nb::arg("n_jobs") = 1);

    // 7. branched_sig_kernel_backprop_gram (FD backward)
    m.def("branched_sig_kernel_backprop_gram", [](nb::object gram_obj, nb::object derivs_obj,
                                                  nb::object k_stack_obj,
                                                  std::vector<int64_t> batch_shape_vec,
                                                  uint64_t dimension, uint64_t length1, uint64_t length2,
                                                  uint64_t depth, uint64_t do1, uint64_t do2,
                                                  bool return_grid, int n_jobs) -> nb::object {
        ArrayView gram = extract_array(gram_obj, "gram");
        ArrayView derivs = extract_array(derivs_obj, "derivs");
        ArrayView k_stack;
        if (!k_stack_obj.is_none()) k_stack = extract_array(k_stack_obj, "k_stack");

        SmallShape out_shape = vec_to_shape(batch_shape_vec);
        uint64_t batch_size = out_shape.product();
        out_shape.push(static_cast<int64_t>(length1 - 1));
        out_shape.push(static_cast<int64_t>(length2 - 1));
        ArrayView result = alloc_output_kind(ArrayKind::Torch, gram.dtype, gram.torch_device, out_shape);
        if (batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(gram.dtype, [&]<typename T>() {
            const T* ks_ptr = k_stack_obj.is_none() ? nullptr : k_stack.cptr<T>();
            if (gram.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>) {
                        return ::branched_sig_kernel_backprop_f(
                            gram.cptr<float>(), result.mptr<float>(), derivs.cptr<float>(),
                            ks_ptr, batch_size, dimension, length1, length2, depth, do1, do2, return_grid, n_jobs);
                    } else {
                        return ::branched_sig_kernel_backprop_d(
                            gram.cptr<double>(), result.mptr<double>(), derivs.cptr<double>(),
                            ks_ptr, batch_size, dimension, length1, length2, depth, do1, do2, return_grid, n_jobs);
                    }
                });
            }
            auto fn = cuda_api().branched_sig_kernel_backprop.get<T>();
            return run_cuda_op(gram.torch_device, [&]() {
                return fn(
                    gram.cptr<T>(), result.mptr<T>(), derivs.cptr<T>(),
                    ks_ptr, batch_size, dimension, length1, length2, depth, do1, do2, return_grid);
            });
        });
        if (err) {
            throw_native_error("pysiglib.branched_sig_kernel_backprop", err, result.device);
        }
        return result.owner;
    }, nb::arg("gram"), nb::arg("derivs"), nb::arg("k_stack").none(),
       nb::arg("batch_shape"), nb::arg("dimension"), nb::arg("length1"), nb::arg("length2"),
       nb::arg("depth"), nb::arg("do1"), nb::arg("do2"),
       nb::arg("return_grid"), nb::arg("n_jobs") = 1);

    // 8. Infinite-depth branched polynomial kernel ops (with and without corrections)
    auto throw_bpoly_err = [](int err, DeviceKind dev) {
        if (err) {
            throw nb::value_error(("Error in the branched polynomial kernel: " + format_native_error(err, dev)).c_str());
        }
    };

    m.def("branched_sig_kernel_polynomial_scale", [throw_bpoly_err](nb::object gram_obj, nb::object fit_obj,
                                                                    uint64_t batch, uint64_t segments, int n_jobs) {
        ArrayView gram = extract_array(gram_obj, "gram");
        ArrayView fit = extract_array(fit_obj, "fit");
        int err = dispatch_dtype(gram.dtype, [&]<typename T>() {
            if (gram.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>)
                        return ::branched_sig_kernel_polynomial_scale_f(gram.cptr<float>(), fit.mptr<float>(), batch, segments, n_jobs);
                    else
                        return ::branched_sig_kernel_polynomial_scale_d(gram.cptr<double>(), fit.mptr<double>(), batch, segments, n_jobs);
                });
            }
            auto fn = cuda_api().branched_sig_kernel_poly_scale.get<T>();
            return run_cuda_op(gram.torch_device, [&]() {
                return fn(gram.cptr<T>(), fit.mptr<T>(), batch, segments);
            });
        });
        throw_bpoly_err(err, gram.device);
    }, nb::arg("gram"), nb::arg("fit"), nb::arg("batch"), nb::arg("segments"), nb::arg("n_jobs") = 1);

    m.def("branched_sig_kernel_polynomial_scale_linear_cuda", [throw_bpoly_err](nb::object inc_obj, nb::object fit_obj,
                                                                                uint64_t batch, uint64_t segments, uint64_t dimension) {
        ArrayView inc = extract_array(inc_obj, "increments");
        ArrayView fit = extract_array(fit_obj, "fit");
        int err = dispatch_dtype(inc.dtype, [&]<typename T>() {
            auto fn = cuda_api().branched_sig_kernel_poly_scale_linear.get<T>();
            return run_cuda_op(inc.torch_device, [&]() {
                return fn(inc.cptr<T>(), fit.mptr<T>(), batch, segments, dimension);
            });
        });
        throw_bpoly_err(err, inc.device);
    }, nb::arg("increments"), nb::arg("fit"), nb::arg("batch"), nb::arg("segments"), nb::arg("dimension"));

    m.def("branched_sig_kernel_polynomial", [throw_bpoly_err](nb::object gram_obj, nb::object out_obj, nb::object state_obj,
                                                              uint64_t batch, uint64_t dimension, uint64_t length1,
                                                              uint64_t length2, bool return_grid, int n_jobs) {
        ArrayView gram = extract_array(gram_obj, "gram");
        ArrayView out = extract_array(out_obj, "out");
        ArrayView state;
        if (!state_obj.is_none()) state = extract_array(state_obj, "state");
        int err = dispatch_dtype(gram.dtype, [&]<typename T>() {
            T* st_ptr = state_obj.is_none() ? nullptr : state.mptr<T>();
            if (gram.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>)
                        return ::branched_sig_kernel_polynomial_f(gram.cptr<float>(), out.mptr<float>(), st_ptr, batch, dimension, length1, length2, return_grid, n_jobs);
                    else
                        return ::branched_sig_kernel_polynomial_d(gram.cptr<double>(), out.mptr<double>(), st_ptr, batch, dimension, length1, length2, return_grid, n_jobs);
                });
            }
            auto fn = cuda_api().branched_sig_kernel_poly.get<T>();
            return run_cuda_op(gram.torch_device, [&]() {
                return fn(gram.cptr<T>(), out.mptr<T>(), st_ptr, batch, dimension, length1, length2, return_grid);
            });
        });
        throw_bpoly_err(err, gram.device);
    }, nb::arg("gram"), nb::arg("out"), nb::arg("state").none(),
       nb::arg("batch"), nb::arg("dimension"), nb::arg("length1"), nb::arg("length2"),
       nb::arg("return_grid"), nb::arg("n_jobs") = 1);

    m.def("branched_sig_kernel_polynomial_backprop", [throw_bpoly_err](nb::object gram_obj, nb::object grad_obj,
                                                                       nb::object derivs_obj, nb::object state_obj,
                                                                       uint64_t batch, uint64_t dimension,
                                                                       uint64_t length1, uint64_t length2,
                                                                       bool return_grid, int n_jobs) {
        ArrayView gram = extract_array(gram_obj, "gram");
        ArrayView grad = extract_array(grad_obj, "grad");
        ArrayView derivs = extract_array(derivs_obj, "derivs");
        ArrayView state;
        if (!state_obj.is_none()) state = extract_array(state_obj, "state");
        int err = dispatch_dtype(gram.dtype, [&]<typename T>() {
            const T* st_ptr = state_obj.is_none() ? nullptr : state.cptr<T>();
            if (gram.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>)
                        return ::branched_sig_kernel_polynomial_backprop_f(gram.cptr<float>(), grad.mptr<float>(), derivs.cptr<float>(), st_ptr, batch, dimension, length1, length2, return_grid, n_jobs);
                    else
                        return ::branched_sig_kernel_polynomial_backprop_d(gram.cptr<double>(), grad.mptr<double>(), derivs.cptr<double>(), st_ptr, batch, dimension, length1, length2, return_grid, n_jobs);
                });
            }
            auto fn = cuda_api().branched_sig_kernel_poly_backprop.get<T>();
            return run_cuda_op(gram.torch_device, [&]() {
                return fn(gram.cptr<T>(), grad.mptr<T>(), derivs.cptr<T>(), st_ptr, batch, dimension, length1, length2, return_grid);
            });
        });
        throw_bpoly_err(err, gram.device);
    }, nb::arg("gram"), nb::arg("grad"), nb::arg("derivs"), nb::arg("state").none(),
       nb::arg("batch"), nb::arg("dimension"), nb::arg("length1"), nb::arg("length2"),
       nb::arg("return_grid"), nb::arg("n_jobs") = 1);

    m.def("branched_sig_kernel_polynomial_paths", [throw_bpoly_err](nb::object x_obj, nb::object y_obj, nb::object out_obj,
                                                                    nb::object state_obj, uint64_t batch, uint64_t dimension,
                                                                    uint64_t length1, uint64_t length2, bool return_grid,
                                                                    int kernel_type, double param, nb::object gain_obj, int n_jobs) {
        ArrayView x = extract_array(x_obj, "x");
        ArrayView y = extract_array(y_obj, "y");
        ArrayView out = extract_array(out_obj, "out");
        ArrayView gain = extract_array(gain_obj, "gain");
        ArrayView state;
        if (!state_obj.is_none()) state = extract_array(state_obj, "state");
        int err = dispatch_dtype(x.dtype, [&]<typename T>() {
            T* st_ptr = state_obj.is_none() ? nullptr : state.mptr<T>();
            return run_cpu_op([&]() {
                if constexpr (std::is_same_v<T, float>)
                    return ::branched_sig_kernel_polynomial_paths_f(x.cptr<float>(), y.cptr<float>(), out.mptr<float>(), st_ptr, batch, dimension, length1, length2, return_grid, kernel_type, static_cast<float>(param), gain.cptr<float>(), n_jobs);
                else
                    return ::branched_sig_kernel_polynomial_paths_d(x.cptr<double>(), y.cptr<double>(), out.mptr<double>(), st_ptr, batch, dimension, length1, length2, return_grid, kernel_type, param, gain.cptr<double>(), n_jobs);
            });
        });
        throw_bpoly_err(err, x.device);
    }, nb::arg("x"), nb::arg("y"), nb::arg("out"), nb::arg("state").none(),
       nb::arg("batch"), nb::arg("dimension"), nb::arg("length1"), nb::arg("length2"),
       nb::arg("return_grid"), nb::arg("kernel_type"), nb::arg("param"), nb::arg("gain"),
       nb::arg("n_jobs") = 1);

    m.def("branched_sig_kernel_polynomial_paths_backprop", [throw_bpoly_err](nb::object x_obj, nb::object y_obj,
                                                                             nb::object derivs_obj, nb::object state_obj,
                                                                             nb::object dx_obj, nb::object dy_obj,
                                                                             uint64_t batch, uint64_t dimension,
                                                                             uint64_t length1, uint64_t length2, bool return_grid,
                                                                             int kernel_type, double param,
                                                                             nb::object gain_obj, nb::object pull_obj, int n_jobs) {
        ArrayView x = extract_array(x_obj, "x");
        ArrayView y = extract_array(y_obj, "y");
        ArrayView derivs = extract_array(derivs_obj, "derivs");
        ArrayView gain = extract_array(gain_obj, "gain");
        ArrayView pull = extract_array(pull_obj, "pull");
        ArrayView state, dx, dy;
        if (!state_obj.is_none()) state = extract_array(state_obj, "state");
        if (!dx_obj.is_none()) dx = extract_array(dx_obj, "dx");
        if (!dy_obj.is_none()) dy = extract_array(dy_obj, "dy");
        int err = dispatch_dtype(x.dtype, [&]<typename T>() {
            const T* st_ptr = state_obj.is_none() ? nullptr : state.cptr<T>();
            T* dx_ptr = dx_obj.is_none() ? nullptr : dx.mptr<T>();
            T* dy_ptr = dy_obj.is_none() ? nullptr : dy.mptr<T>();
            return run_cpu_op([&]() {
                if constexpr (std::is_same_v<T, float>)
                    return ::branched_sig_kernel_polynomial_paths_backprop_f(x.cptr<float>(), y.cptr<float>(), derivs.cptr<float>(), st_ptr, dx_ptr, dy_ptr, batch, dimension, length1, length2, return_grid, kernel_type, static_cast<float>(param), gain.cptr<float>(), pull.mptr<float>(), n_jobs);
                else
                    return ::branched_sig_kernel_polynomial_paths_backprop_d(x.cptr<double>(), y.cptr<double>(), derivs.cptr<double>(), st_ptr, dx_ptr, dy_ptr, batch, dimension, length1, length2, return_grid, kernel_type, param, gain.cptr<double>(), pull.mptr<double>(), n_jobs);
            });
        });
        throw_bpoly_err(err, x.device);
    }, nb::arg("x"), nb::arg("y"), nb::arg("derivs"), nb::arg("state").none(),
       nb::arg("dx").none(), nb::arg("dy").none(),
       nb::arg("batch"), nb::arg("dimension"), nb::arg("length1"), nb::arg("length2"),
       nb::arg("return_grid"), nb::arg("kernel_type"), nb::arg("param"),
       nb::arg("gain"), nb::arg("pull"), nb::arg("n_jobs") = 1);

    m.def("branched_sig_kernel_polynomial_corrected_scale", [throw_bpoly_err](nb::object gen_obj, nb::object fit_obj,
                                                                              uint64_t batch, uint64_t segments,
                                                                              uint64_t dimension, uint64_t levels,
                                                                              uint64_t order, int n_jobs) {
        ArrayView gen = extract_array(gen_obj, "gen");
        ArrayView fit = extract_array(fit_obj, "fit");
        int err = dispatch_dtype(gen.dtype, [&]<typename T>() {
            if (gen.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>)
                        return ::branched_sig_kernel_polynomial_corrected_scale_f(gen.cptr<float>(), fit.mptr<float>(), batch, segments, dimension, levels, order, n_jobs);
                    else
                        return ::branched_sig_kernel_polynomial_corrected_scale_d(gen.cptr<double>(), fit.mptr<double>(), batch, segments, dimension, levels, order, n_jobs);
                });
            }
            auto fn = cuda_api().branched_sig_kernel_poly_corrected_scale.get<T>();
            return run_cuda_op(gen.torch_device, [&]() {
                return fn(gen.cptr<T>(), fit.mptr<T>(), batch, segments, dimension, levels, order);
            });
        });
        throw_bpoly_err(err, gen.device);
    }, nb::arg("gen"), nb::arg("fit"), nb::arg("batch"), nb::arg("segments"),
       nb::arg("dimension"), nb::arg("levels"), nb::arg("order"), nb::arg("n_jobs") = 1);

    m.def("branched_sig_kernel_polynomial_corrected", [throw_bpoly_err](nb::object gen1_obj, nb::object gen2_obj, nb::object out_obj,
                                                                        uint64_t batch, uint64_t dimension, uint64_t levels,
                                                                        uint64_t segments1, uint64_t segments2, uint64_t order,
                                                                        bool return_grid, int n_jobs) {
        ArrayView gen1 = extract_array(gen1_obj, "gen1");
        ArrayView gen2 = extract_array(gen2_obj, "gen2");
        ArrayView out = extract_array(out_obj, "out");
        int err = dispatch_dtype(gen1.dtype, [&]<typename T>() {
            if (gen1.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>)
                        return ::branched_sig_kernel_polynomial_corrected_f(gen1.cptr<float>(), gen2.cptr<float>(), out.mptr<float>(), batch, dimension, levels, segments1, segments2, order, return_grid, n_jobs);
                    else
                        return ::branched_sig_kernel_polynomial_corrected_d(gen1.cptr<double>(), gen2.cptr<double>(), out.mptr<double>(), batch, dimension, levels, segments1, segments2, order, return_grid, n_jobs);
                });
            }
            auto fn = cuda_api().branched_sig_kernel_poly_corrected.get<T>();
            return run_cuda_op(gen1.torch_device, [&]() {
                return fn(gen1.cptr<T>(), gen2.cptr<T>(), out.mptr<T>(), batch, dimension, levels, segments1, segments2, order, return_grid);
            });
        });
        throw_bpoly_err(err, gen1.device);
    }, nb::arg("gen1"), nb::arg("gen2"), nb::arg("out"),
       nb::arg("batch"), nb::arg("dimension"), nb::arg("levels"),
       nb::arg("segments1"), nb::arg("segments2"), nb::arg("order"),
       nb::arg("return_grid"), nb::arg("n_jobs") = 1);

    m.def("branched_sig_kernel_polynomial_corrected_backprop", [throw_bpoly_err](nb::object gen1_obj, nb::object gen2_obj,
                                                                                 nb::object derivs_obj,
                                                                                 nb::object grad1_obj, nb::object grad2_obj,
                                                                                 nb::object pull1_obj, nb::object pull2_obj,
                                                                                 uint64_t batch, uint64_t dimension, uint64_t levels,
                                                                                 uint64_t segments1, uint64_t segments2, uint64_t order,
                                                                                 bool return_grid, int n_jobs) {
        ArrayView gen1 = extract_array(gen1_obj, "gen1");
        ArrayView gen2 = extract_array(gen2_obj, "gen2");
        ArrayView derivs = extract_array(derivs_obj, "derivs");
        ArrayView grad1, grad2, pull1, pull2;
        if (!grad1_obj.is_none()) grad1 = extract_array(grad1_obj, "grad1");
        if (!grad2_obj.is_none()) grad2 = extract_array(grad2_obj, "grad2");
        if (!pull1_obj.is_none()) pull1 = extract_array(pull1_obj, "pull1");
        if (!pull2_obj.is_none()) pull2 = extract_array(pull2_obj, "pull2");
        int err = dispatch_dtype(gen1.dtype, [&]<typename T>() {
            T* g1_ptr = grad1_obj.is_none() ? nullptr : grad1.mptr<T>();
            T* g2_ptr = grad2_obj.is_none() ? nullptr : grad2.mptr<T>();
            T* p1_ptr = pull1_obj.is_none() ? nullptr : pull1.mptr<T>();
            T* p2_ptr = pull2_obj.is_none() ? nullptr : pull2.mptr<T>();
            if (gen1.device == DeviceKind::CPU) {
                return run_cpu_op([&]() {
                    if constexpr (std::is_same_v<T, float>)
                        return ::branched_sig_kernel_polynomial_corrected_backprop_f(gen1.cptr<float>(), gen2.cptr<float>(), derivs.cptr<float>(), g1_ptr, g2_ptr, p1_ptr, p2_ptr, batch, dimension, levels, segments1, segments2, order, return_grid, n_jobs);
                    else
                        return ::branched_sig_kernel_polynomial_corrected_backprop_d(gen1.cptr<double>(), gen2.cptr<double>(), derivs.cptr<double>(), g1_ptr, g2_ptr, p1_ptr, p2_ptr, batch, dimension, levels, segments1, segments2, order, return_grid, n_jobs);
                });
            }
            auto fn = cuda_api().branched_sig_kernel_poly_corrected_backprop.get<T>();
            return run_cuda_op(gen1.torch_device, [&]() {
                return fn(gen1.cptr<T>(), gen2.cptr<T>(), derivs.cptr<T>(), g1_ptr, g2_ptr, p1_ptr, p2_ptr, batch, dimension, levels, segments1, segments2, order, return_grid);
            });
        });
        throw_bpoly_err(err, gen1.device);
    }, nb::arg("gen1"), nb::arg("gen2"), nb::arg("derivs"),
       nb::arg("grad1").none(), nb::arg("grad2").none(),
       nb::arg("pull1").none(), nb::arg("pull2").none(),
       nb::arg("batch"), nb::arg("dimension"), nb::arg("levels"),
       nb::arg("segments1"), nb::arg("segments2"), nb::arg("order"),
       nb::arg("return_grid"), nb::arg("n_jobs") = 1);
}

} // namespace pysiglib_nb
