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

namespace pysiglib_nb {

namespace {

uint64_t dyadic_len(uint64_t path_len, uint64_t dyadic_order) {
    return ((path_len - 1) << dyadic_order) + 1;
}

std::pair<PathView, PathView> extract_kernel_paths(nb::handle path1, nb::handle path2, bool is_gram) {
    PathView p1 = extract_path(path1, false, false, 0.0, "path1");
    PathView p2 = path1.is(path2) ? p1 : extract_path(path2, false, false, 0.0, "path2");
    check_compatible(p1.arr, p2.arr, p1.batch_shape, p2.batch_shape, "path1, path2", !is_gram);
    if (p1.data_dimension != p2.data_dimension) {
        throw nb::value_error("path1, path2 have different dimensions");
    }
    if (!p1.data_length || !p2.data_length) {
        throw nb::value_error("path lengths must be positive");
    }
    return {std::move(p1), std::move(p2)};
}

std::pair<uint64_t, uint64_t> gram_lengths(const ArrayView& gram, uint64_t batch_size) {
    if (gram.shape.size() != 3 || gram.shape[0] != batch_size) {
        throw nb::value_error("gram must have shape (batch_size, length1 - 1, length2 - 1)");
    }
    return {gram.shape[1] + 1, gram.shape[2] + 1};
}

ArrayView extract_kernel_input(nb::handle obj, const char* name, const ArrayView& ref, uint64_t size) {
    ArrayView input = extract_input(obj, name);
    check_compatible(ref, input, name);
    if (input.storage.size() != size) {
        throw nb::value_error((std::string(name) + " has an invalid size").c_str());
    }
    return input;
}

} // namespace

void bind_kernels(nb::module_& m) {
    m.def("check_kernel_paths", [](nb::object path1, nb::object path2, bool is_gram) {
        auto [p1, p2] = extract_kernel_paths(path1, path2, is_gram);
        return nb::make_tuple(p1.arr.owner, p2.arr.owner);
    }, nb::arg("path1"), nb::arg("path2"), nb::arg("is_gram") = false);

    // 1. sig_kernel_paths (fused CPU/CUDA forward directly from paths)
    m.def("sig_kernel_paths", [](nb::object path1, nb::object path2,
                                 bool is_gram, bool symmetric,
                                 uint64_t do1, uint64_t do2,
                                 int kernel_type, double kernel_param,
                                 int n_jobs) -> nb::object {
        check_n_jobs(n_jobs);
        auto [p1, p2] = extract_kernel_paths(path1, path2, is_gram);

        Shape out_shape = is_gram ? Shape{p1.batch_size, p2.batch_size} : p1.batch_shape;
        ArrayView result = alloc_output(p1.arr, out_shape);
        if (p1.batch_size == 0 || p2.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(p1.arr.dtype, [&]<typename T>() {
            return run_batched<T>(p1.arr, n_jobs,
                FnPair{::sig_kernel_paths_f, ::sig_kernel_paths_d}, cuda_api().sig_kernel_paths,
                p1.arr.cptr<T>(), p2.arr.cptr<T>(), result.mptr<T>(), p1.batch_size, p2.batch_size, is_gram,
                symmetric, p1.data_dimension, p1.data_length, p2.data_length, do1, do2, kernel_type,
                static_cast<T>(kernel_param));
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
        auto [p1, p2] = extract_kernel_paths(path1, path2, is_gram);
        ArrayView dv = extract_input(derivs, "derivs");
        check_compatible(p1.arr, dv, "derivs, path1 and path2");
        if (dv.storage.size() != (is_gram ? p1.batch_size * p2.batch_size : p1.batch_size)) {
            throw nb::value_error("batch size for derivs does not match batch size of paths");
        }
        if (!is_gram && p1.batch_shape.size() > 1 && dv.shape != p1.batch_shape) {
            throw nb::value_error("derivs shape does not match path batch shape");
        }

        ArrayView ld, rd;
        if (left_deriv) ld = alloc_output(p1.arr, p1.arr.shape);
        if (right_deriv) rd = alloc_output(p2.arr, p2.arr.shape);

        if (p1.batch_size > 0 && p2.batch_size > 0) {
            int err = dispatch_dtype(p1.arr.dtype, [&]<typename T>() {
                T* ld_ptr = left_deriv ? ld.mptr<T>() : nullptr;
                T* rd_ptr = right_deriv ? rd.mptr<T>() : nullptr;
                return run_batched<T>(p1.arr, n_jobs,
                    FnPair{::sig_kernel_paths_backprop_f, ::sig_kernel_paths_backprop_d},
                    cuda_api().sig_kernel_paths_backprop,
                    p1.arr.cptr<T>(), p2.arr.cptr<T>(), dv.cptr<T>(), ld_ptr, rd_ptr, p1.batch_size,
                    p2.batch_size, is_gram, symmetric, p1.data_dimension, p1.data_length, p2.data_length,
                    do1, do2, kernel_type, static_cast<T>(kernel_param));
            });
            if (err) {
                std::string full_name = "pysiglib." + func_name;
                throw_native_error(full_name.c_str(), err, p1.arr.device);
            }
        } else {
            // In a rectangular Gram matrix only one of the two batches may be empty.
            if (left_deriv && p1.batch_size) ld.owner.attr(ld.kind == ArrayKind::NumPy ? "fill" : "fill_")(0);
            if (right_deriv && p2.batch_size) rd.owner.attr(rd.kind == ArrayKind::NumPy ? "fill" : "fill_")(0);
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
    m.def("sig_kernel_from_gram", [](nb::object gram_obj, Shape out_shape,
                                     uint64_t dimension, uint64_t do1, uint64_t do2, bool return_grid,
                                     bool out_is_numpy, int n_jobs) -> nb::object {
        ArrayView gram = extract_input(gram_obj, "gram");
        uint64_t batch_size = shape_product(out_shape);
        auto [length1, length2] = gram_lengths(gram, batch_size);
        if (return_grid) {
            out_shape.push_back(dyadic_len(length1, do1));
            out_shape.push_back(dyadic_len(length2, do2));
        }
        ArrayKind kind = out_is_numpy ? ArrayKind::NumPy : ArrayKind::Torch;
        ArrayView result = alloc_output(gram, out_shape, kind);
        if (batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(gram.dtype, [&]<typename T>() {
            return run_batched<T>(gram, n_jobs,
                FnPair{::sig_kernel_f, ::sig_kernel_d}, cuda_api().sig_kernel,
                gram.cptr<T>(), result.mptr<T>(), batch_size, dimension, length1, length2, do1, do2,
                return_grid);
        });
        if (err) {
            throw_native_error("pysiglib.sig_kernel", err, result.device);
        }
        return result.owner;
    }, nb::arg("gram"), nb::arg("batch_shape"), nb::arg("dimension"),
       nb::arg("do1"), nb::arg("do2"),
       nb::arg("return_grid"), nb::arg("out_is_numpy"), nb::arg("n_jobs") = 1);

    // 4. sig_kernel_poly_from_gram (polynomial solver)
    m.def("sig_kernel_poly_from_gram", [](nb::object gram_obj, Shape out_shape,
                                          uint64_t dimension, uint64_t order, bool return_grid, bool return_state,
                                          bool out_is_numpy, int n_jobs) -> nb::tuple {
        ArrayView gram = extract_input(gram_obj, "gram");
        uint64_t batch_size = shape_product(out_shape);
        auto [length1, length2] = gram_lengths(gram, batch_size);
        if (return_grid) {
            out_shape.push_back(length1);
            out_shape.push_back(length2);
        }
        ArrayKind kind = out_is_numpy ? ArrayKind::NumPy : ArrayKind::Torch;
        ArrayView result = alloc_output(gram, out_shape, kind);

        ArrayView state;
        if (return_state) {
            Shape st_shape{batch_size, length1 - 1, length2 - 1, 2, order + 1};
            state = alloc_output(gram, st_shape, ArrayKind::Torch);
        }

        if (batch_size > 0) {
            int err = dispatch_dtype(gram.dtype, [&]<typename T>() {
                T* state_ptr = return_state ? state.mptr<T>() : nullptr;
                return run_batched<T>(gram, n_jobs,
                    FnPair{::sig_kernel_poly_f, ::sig_kernel_poly_d}, cuda_api().sig_kernel_poly,
                    gram.cptr<T>(), result.mptr<T>(), state_ptr, batch_size, dimension, length1, length2,
                    order, return_grid);
            });
            if (err) {
                throw_native_error("pysiglib.sig_kernel", err, result.device);
            }
        }
        return nb::make_tuple(result.owner, return_state ? state.owner : nb::none());
    }, nb::arg("gram"), nb::arg("batch_shape"), nb::arg("dimension"),
       nb::arg("order"),
       nb::arg("return_grid"), nb::arg("return_state"), nb::arg("out_is_numpy"),
       nb::arg("n_jobs") = 1);

    // 5. sig_kernel_backprop_gram (FD or poly gram derivative)
    m.def("sig_kernel_backprop_gram", [](nb::object gram_obj, nb::object derivs_obj,
                                         nb::object k_grid_obj, nb::object state_obj,
                                         Shape out_shape,
                                         uint64_t dimension, uint64_t do1, uint64_t do2,
                                         bool is_poly, uint64_t order,
                                         bool return_grid, int n_jobs) -> nb::object {
        ArrayView gram = extract_input(gram_obj, "gram");
        uint64_t batch_size = shape_product(out_shape);
        auto [length1, length2] = gram_lengths(gram, batch_size);
        uint64_t grid_size = is_poly ? batch_size * length1 * length2
                                     : batch_size * dyadic_len(length1, do1) * dyadic_len(length2, do2);
        ArrayView derivs = extract_kernel_input(derivs_obj, "derivs", gram, return_grid ? grid_size : batch_size);
        ArrayView k_grid;
        if (!k_grid_obj.is_none()) k_grid = extract_kernel_input(k_grid_obj, "k_grid", gram, grid_size);
        ArrayView state;
        if (!state_obj.is_none()) {
            state = extract_kernel_input(state_obj, "state", gram, gram.storage.size() * 2 * (order + 1));
        }

        out_shape.push_back(length1 - 1);
        out_shape.push_back(length2 - 1);
        ArrayView result = alloc_output(gram, out_shape, ArrayKind::Torch);
        if (batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(gram.dtype, [&]<typename T>() {
            if (is_poly) {
                const T* state_ptr = state_obj.is_none() ? nullptr : state.cptr<T>();
                return run_batched<T>(gram, n_jobs,
                    FnPair{::sig_kernel_poly_backprop_f, ::sig_kernel_poly_backprop_d},
                    cuda_api().sig_kernel_poly_backprop,
                    gram.cptr<T>(), result.mptr<T>(), derivs.cptr<T>(), state_ptr, batch_size, dimension,
                    length1, length2, order, return_grid);
            } else {
                const T* kg_ptr = k_grid_obj.is_none() ? nullptr : k_grid.cptr<T>();
                return run_batched<T>(gram, n_jobs,
                    FnPair{::sig_kernel_backprop_f, ::sig_kernel_backprop_d}, cuda_api().sig_kernel_backprop,
                    gram.cptr<T>(), result.mptr<T>(), derivs.cptr<T>(), kg_ptr, batch_size, dimension,
                    length1, length2, do1, do2, return_grid);
            }
        });
        if (err) {
            throw_native_error("pysiglib.sig_kernel_backprop", err, result.device);
        }
        return result.owner;
    }, nb::arg("gram"), nb::arg("derivs"), nb::arg("k_grid").none(), nb::arg("state").none(),
       nb::arg("batch_shape"), nb::arg("dimension"),
       nb::arg("do1"), nb::arg("do2"), nb::arg("is_poly"), nb::arg("order"),
       nb::arg("return_grid"), nb::arg("n_jobs") = 1);

    // 6. branched_sig_kernel_from_gram (FD forward)
    m.def("branched_sig_kernel_from_gram", [](nb::object gram_obj, Shape out_shape,
                                              uint64_t dimension, uint64_t depth, uint64_t do1, uint64_t do2,
                                              bool return_grid, bool out_is_numpy, int n_jobs) -> nb::object {
        ArrayView gram = extract_input(gram_obj, "gram");
        uint64_t batch_size = shape_product(out_shape);
        auto [length1, length2] = gram_lengths(gram, batch_size);
        if (return_grid) {
            out_shape.push_back(dyadic_len(length1, do1));
            out_shape.push_back(dyadic_len(length2, do2));
        }
        ArrayKind kind = out_is_numpy ? ArrayKind::NumPy : ArrayKind::Torch;
        ArrayView result = alloc_output(gram, out_shape, kind);

        if (batch_size > 0) {
            int err = dispatch_dtype(gram.dtype, [&]<typename T>() {
                return run_batched<T>(gram, n_jobs,
                    FnPair{::branched_sig_kernel_f, ::branched_sig_kernel_d}, cuda_api().branched_sig_kernel,
                    gram.cptr<T>(), result.mptr<T>(), batch_size, dimension, length1, length2, depth, do1,
                    do2, return_grid);
            });
            if (err) {
                throw_native_error("pysiglib.branched_sig_kernel", err, result.device);
            }
        }
        return result.owner;
    }, nb::arg("gram"), nb::arg("batch_shape"), nb::arg("dimension"),
       nb::arg("depth"),
       nb::arg("do1"), nb::arg("do2"), nb::arg("return_grid"),
       nb::arg("out_is_numpy"), nb::arg("n_jobs") = 1);

    // 7. branched_sig_kernel_backprop_gram (FD backward)
    m.def("branched_sig_kernel_backprop_gram", [](nb::object gram_obj, nb::object derivs_obj,
                                                  nb::object k_stack_obj,
                                                  Shape out_shape,
                                                  uint64_t dimension, uint64_t depth, uint64_t do1, uint64_t do2,
                                                  bool return_grid, int n_jobs) -> nb::object {
        ArrayView gram = extract_input(gram_obj, "gram");
        uint64_t batch_size = shape_product(out_shape);
        auto [length1, length2] = gram_lengths(gram, batch_size);
        uint64_t grid_size = batch_size * dyadic_len(length1, do1) * dyadic_len(length2, do2);
        ArrayView derivs = extract_kernel_input(derivs_obj, "derivs", gram, return_grid ? grid_size : batch_size);
        ArrayView k_stack;
        if (!k_stack_obj.is_none()) k_stack = extract_kernel_input(k_stack_obj, "k_stack", gram, (depth + 1) * grid_size);

        out_shape.push_back(length1 - 1);
        out_shape.push_back(length2 - 1);
        ArrayView result = alloc_output(gram, out_shape, ArrayKind::Torch);
        if (batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(gram.dtype, [&]<typename T>() {
            const T* ks_ptr = k_stack_obj.is_none() ? nullptr : k_stack.cptr<T>();
            return run_batched<T>(gram, n_jobs,
                FnPair{::branched_sig_kernel_backprop_f, ::branched_sig_kernel_backprop_d},
                cuda_api().branched_sig_kernel_backprop,
                gram.cptr<T>(), result.mptr<T>(), derivs.cptr<T>(), ks_ptr, batch_size, dimension, length1,
                length2, depth, do1, do2, return_grid);
        });
        if (err) {
            throw_native_error("pysiglib.branched_sig_kernel_backprop", err, result.device);
        }
        return result.owner;
    }, nb::arg("gram"), nb::arg("derivs"), nb::arg("k_stack").none(),
       nb::arg("batch_shape"), nb::arg("dimension"),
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
        ArrayView gram = extract_input(gram_obj, "gram", {batch, segments, segments});
        ArrayView fit = extract_output(fit_obj, "fit", gram, {batch, 2});
        int err = dispatch_dtype(gram.dtype, [&]<typename T>() {
            return run_batched<T>(gram, n_jobs,
                FnPair{::branched_sig_kernel_polynomial_scale_f, ::branched_sig_kernel_polynomial_scale_d},
                cuda_api().branched_sig_kernel_polynomial_scale,
                gram.cptr<T>(), fit.mptr<T>(), batch, segments);
        });
        throw_bpoly_err(err, gram.device);
    }, nb::arg("gram"), nb::arg("fit"), nb::arg("batch"), nb::arg("segments"), nb::arg("n_jobs") = 1);

    m.def("branched_sig_kernel_polynomial_scale_linear_cuda", [throw_bpoly_err](nb::object inc_obj, nb::object fit_obj,
                                                                                uint64_t batch, uint64_t segments, uint64_t dimension) {
        ArrayView inc = extract_input(inc_obj, "increments", {batch, segments, dimension});
        if (inc.device != DeviceKind::CUDA) throw nb::value_error("increments must be on CUDA");
        ArrayView fit = extract_output(fit_obj, "fit", inc, {batch, 2});
        int err = dispatch_dtype(inc.dtype, [&]<typename T>() {
            return run_cuda_op(inc.torch_device, cuda_api().branched_sig_kernel_polynomial_scale_linear.get<T>(),
                inc.cptr<T>(), fit.mptr<T>(), batch, segments, dimension);
        });
        throw_bpoly_err(err, inc.device);
    }, nb::arg("increments"), nb::arg("fit"), nb::arg("batch"), nb::arg("segments"), nb::arg("dimension"));

    m.def("branched_sig_kernel_polynomial", [throw_bpoly_err](nb::object gram_obj, nb::object out_obj, nb::object state_obj,
                                                              uint64_t batch, uint64_t dimension, uint64_t length1,
                                                              uint64_t length2, bool return_grid, int n_jobs) {
        ArrayView gram = extract_input(gram_obj, "gram", {batch, length1 - 1, length2 - 1});
        const Shape grid{batch, length1, length2};
        ArrayView out = extract_output(out_obj, "out", gram, return_grid ? grid : Shape{batch});
        ArrayView state;
        if (!state_obj.is_none()) state = extract_output(state_obj, "state", gram, grid);
        int err = dispatch_dtype(gram.dtype, [&]<typename T>() {
            T* st_ptr = state_obj.is_none() ? nullptr : state.mptr<T>();
            return run_batched<T>(gram, n_jobs,
                FnPair{::branched_sig_kernel_polynomial_f, ::branched_sig_kernel_polynomial_d},
                cuda_api().branched_sig_kernel_polynomial,
                gram.cptr<T>(), out.mptr<T>(), st_ptr, batch, dimension, length1, length2, return_grid);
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
        const Shape grid{batch, length1, length2};
        ArrayView gram = extract_input(gram_obj, "gram", {batch, length1 - 1, length2 - 1});
        ArrayView grad = extract_output(grad_obj, "grad", gram, gram.shape);
        ArrayView derivs = extract_input(derivs_obj, "derivs", return_grid ? grid : Shape{batch}, &gram);
        ArrayView state;
        if (!state_obj.is_none()) state = extract_input(state_obj, "state", grid, &gram);
        int err = dispatch_dtype(gram.dtype, [&]<typename T>() {
            const T* st_ptr = state_obj.is_none() ? nullptr : state.cptr<T>();
            return run_batched<T>(gram, n_jobs,
                FnPair{::branched_sig_kernel_polynomial_backprop_f, ::branched_sig_kernel_polynomial_backprop_d},
                cuda_api().branched_sig_kernel_polynomial_backprop,
                gram.cptr<T>(), grad.mptr<T>(), derivs.cptr<T>(), st_ptr, batch, dimension, length1, length2,
                return_grid);
        });
        throw_bpoly_err(err, gram.device);
    }, nb::arg("gram"), nb::arg("grad"), nb::arg("derivs"), nb::arg("state").none(),
       nb::arg("batch"), nb::arg("dimension"), nb::arg("length1"), nb::arg("length2"),
       nb::arg("return_grid"), nb::arg("n_jobs") = 1);

    m.def("branched_sig_kernel_polynomial_paths", [throw_bpoly_err](nb::object x_obj, nb::object y_obj, nb::object out_obj,
                                                                    nb::object state_obj, uint64_t batch, uint64_t dimension,
                                                                    uint64_t length1, uint64_t length2, bool return_grid,
                                                                    int kernel_type, double param, nb::object gain_obj, int n_jobs) {
        ArrayView x = extract_input(x_obj, "x", {batch, length1, dimension});
        if (x.device != DeviceKind::CPU) throw nb::value_error("x must be on CPU");
        ArrayView y = extract_input(y_obj, "y", {batch, length2, dimension}, &x);
        const Shape grid{batch, length1, length2};
        ArrayView out = extract_output(out_obj, "out", x, return_grid ? grid : Shape{batch});
        ArrayView gain = extract_input(gain_obj, "gain", {batch}, &x);
        ArrayView state;
        if (!state_obj.is_none()) state = extract_output(state_obj, "state", x, grid);
        int err = dispatch_dtype(x.dtype, [&]<typename T>() {
            T* st_ptr = state_obj.is_none() ? nullptr : state.mptr<T>();
            return run_native(FnPair{::branched_sig_kernel_polynomial_paths_f, ::branched_sig_kernel_polynomial_paths_d}.get<T>(),
                x.cptr<T>(), y.cptr<T>(), out.mptr<T>(), st_ptr, batch, dimension, length1, length2,
                return_grid, kernel_type, static_cast<T>(param), gain.cptr<T>(), n_jobs);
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
        ArrayView x = extract_input(x_obj, "x", {batch, length1, dimension});
        if (x.device != DeviceKind::CPU) throw nb::value_error("x must be on CPU");
        ArrayView y = extract_input(y_obj, "y", {batch, length2, dimension}, &x);
        const Shape grid{batch, length1, length2};
        ArrayView derivs = extract_input(derivs_obj, "derivs", return_grid ? grid : Shape{batch}, &x);
        ArrayView gain = extract_input(gain_obj, "gain", {batch}, &x);
        ArrayView pull = extract_output(pull_obj, "pull", x, {batch});
        ArrayView state, dx, dy;
        if (!state_obj.is_none()) state = extract_input(state_obj, "state", grid, &x);
        if (!dx_obj.is_none()) dx = extract_output(dx_obj, "dx", x, x.shape);
        if (!dy_obj.is_none()) dy = extract_output(dy_obj, "dy", x, y.shape);
        int err = dispatch_dtype(x.dtype, [&]<typename T>() {
            const T* st_ptr = state_obj.is_none() ? nullptr : state.cptr<T>();
            T* dx_ptr = dx_obj.is_none() ? nullptr : dx.mptr<T>();
            T* dy_ptr = dy_obj.is_none() ? nullptr : dy.mptr<T>();
            return run_native(FnPair{::branched_sig_kernel_polynomial_paths_backprop_f, ::branched_sig_kernel_polynomial_paths_backprop_d}.get<T>(),
                x.cptr<T>(), y.cptr<T>(), derivs.cptr<T>(), st_ptr, dx_ptr, dy_ptr, batch, dimension,
                length1, length2, return_grid, kernel_type, static_cast<T>(param), gain.cptr<T>(),
                pull.mptr<T>(), n_jobs);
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
        const uint64_t width = checked_sig_length(dimension, levels, false);
        ArrayView gen = extract_input(gen_obj, "gen", {batch, segments, width});
        ArrayView fit = extract_output(fit_obj, "fit", gen, {batch, 2});
        int err = dispatch_dtype(gen.dtype, [&]<typename T>() {
            return run_batched<T>(gen, n_jobs,
                FnPair{::branched_sig_kernel_polynomial_corrected_scale_f, ::branched_sig_kernel_polynomial_corrected_scale_d},
                cuda_api().branched_sig_kernel_polynomial_corrected_scale,
                gen.cptr<T>(), fit.mptr<T>(), batch, segments, dimension, levels, order);
        });
        throw_bpoly_err(err, gen.device);
    }, nb::arg("gen"), nb::arg("fit"), nb::arg("batch"), nb::arg("segments"),
       nb::arg("dimension"), nb::arg("levels"), nb::arg("order"), nb::arg("n_jobs") = 1);

    m.def("branched_sig_kernel_polynomial_corrected", [throw_bpoly_err](nb::object gen1_obj, nb::object gen2_obj, nb::object out_obj,
                                                                        uint64_t batch, uint64_t dimension, uint64_t levels,
                                                                        uint64_t segments1, uint64_t segments2, uint64_t order,
                                                                        bool return_grid, int n_jobs) {
        const uint64_t width = checked_sig_length(dimension, levels, false);
        ArrayView gen1 = extract_input(gen1_obj, "gen1", {batch, segments1, width});
        ArrayView gen2 = extract_input(gen2_obj, "gen2", {batch, segments2, width}, &gen1);
        const Shape grid{batch, segments1 + 1, segments2 + 1};
        ArrayView out = extract_output(out_obj, "out", gen1, return_grid ? grid : Shape{batch});
        int err = dispatch_dtype(gen1.dtype, [&]<typename T>() {
            return run_batched<T>(gen1, n_jobs,
                FnPair{::branched_sig_kernel_polynomial_corrected_f, ::branched_sig_kernel_polynomial_corrected_d},
                cuda_api().branched_sig_kernel_polynomial_corrected,
                gen1.cptr<T>(), gen2.cptr<T>(), out.mptr<T>(), batch, dimension, levels, segments1,
                segments2, order, return_grid);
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
        const uint64_t width = checked_sig_length(dimension, levels, false);
        ArrayView gen1 = extract_input(gen1_obj, "gen1", {batch, segments1, width});
        ArrayView gen2 = extract_input(gen2_obj, "gen2", {batch, segments2, width}, &gen1);
        const Shape grid{batch, segments1 + 1, segments2 + 1};
        ArrayView derivs = extract_input(derivs_obj, "derivs", return_grid ? grid : Shape{batch}, &gen1);
        ArrayView grad1, grad2, pull1, pull2;
        if (!grad1_obj.is_none()) grad1 = extract_output(grad1_obj, "grad1", gen1, {batch, segments1, dimension});
        if (!grad2_obj.is_none()) grad2 = extract_output(grad2_obj, "grad2", gen1, {batch, segments2, dimension});
        if (!pull1_obj.is_none()) pull1 = extract_output(pull1_obj, "pull1", gen1, {batch});
        if (!pull2_obj.is_none()) pull2 = extract_output(pull2_obj, "pull2", gen1, {batch});
        int err = dispatch_dtype(gen1.dtype, [&]<typename T>() {
            T* g1_ptr = grad1_obj.is_none() ? nullptr : grad1.mptr<T>();
            T* g2_ptr = grad2_obj.is_none() ? nullptr : grad2.mptr<T>();
            T* p1_ptr = pull1_obj.is_none() ? nullptr : pull1.mptr<T>();
            T* p2_ptr = pull2_obj.is_none() ? nullptr : pull2.mptr<T>();
            return run_batched<T>(gen1, n_jobs,
                FnPair{::branched_sig_kernel_polynomial_corrected_backprop_f, ::branched_sig_kernel_polynomial_corrected_backprop_d},
                cuda_api().branched_sig_kernel_polynomial_corrected_backprop,
                gen1.cptr<T>(), gen2.cptr<T>(), derivs.cptr<T>(), g1_ptr, g2_ptr, p1_ptr, p2_ptr, batch,
                dimension, levels, segments1, segments2, order, return_grid);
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
