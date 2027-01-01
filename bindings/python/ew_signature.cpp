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

// The inputs shared by ew_sig and ew_sig_backprop.
struct EwView {
    PathView path;
    ArrayView decay;
    ArrayView clock;
    uint64_t degree;
    uint64_t dyadic_order;
    uint64_t block_size;
    bool has_clock;
    bool batch_clock = false;

    template <typename T>
    const T* clock_ptr() const noexcept {
        return has_clock && clock.storage.size() != 0 ? clock.cptr<T>() : nullptr;
    }
};

EwView extract_ew_inputs(
    nb::handle path, nb::handle decay, nb::handle clock, int64_t degree, int64_t dyadic_order, bool time_aug, double end_time
) {
    EwView view;
    view.degree = check_non_neg(degree, "degree");
    view.dyadic_order = check_non_neg(dyadic_order, "dyadic_order");
    view.path = extract_path(path, time_aug, false, end_time, "path");
    const uint64_t d = view.path.dimension;

    view.decay = extract_input(decay, "decay");
    check_compatible(view.path.arr, view.decay, "path, decay");
    const Shape& shape = view.decay.shape;
    view.block_size = shape.size() == 1 ? 1 : shape.empty() ? 0 : shape.back();
    const uint64_t b = view.block_size;
    if (b == 0 || d % b != 0 || (shape != Shape{d} && shape != Shape{d, d} && shape != Shape{d / b, b, b})) {
        throw nb::value_error(("decay must have shape (d,), (d, d) or (d / b, b, b) with d = " + std::to_string(d) +
            (time_aug ? " channels including time" : " channels")).c_str());
    }

    view.has_clock = !clock.is_none();
    if (view.has_clock) {
        view.clock = extract_input(clock, "clock");
        check_compatible(view.path.arr, view.clock, "path, clock");
        Shape batch_shape = view.path.batch_shape;
        batch_shape.push_back(view.path.data_length);
        const bool shared = view.clock.shape.size() == 1;
        if (view.clock.shape != (shared ? Shape{view.path.data_length} : batch_shape)) {
            throw nb::value_error("clock must have shape (length,) or (*batch_shape, length)");
        }
        view.batch_clock = !shared && view.clock.storage.size() != 0;
    }
    return view;
}

} // namespace

void bind_ew_signature(nb::module_& m) {
    m.def("ew_sig", [](nb::object path, nb::object decay, int64_t degree, nb::object clock, bool time_aug, double end_time,
                       int64_t dyadic_order, bool scalar_term, bool stream, int n_jobs) -> nb::object {
        check_n_jobs(n_jobs);
        const EwView in = extract_ew_inputs(path, decay, clock, degree, dyadic_order, time_aug, end_time);
        const PathView& data = in.path;

        ArrayView result = alloc_output(data.arr,
            sig_shape(data, checked_sig_length(data.dimension, in.degree, scalar_term), stream));
        if (data.batch_size == 0) {
            return result.owner;
        }

        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            return run_batched<T>(data.arr, n_jobs, FnPair{::ew_sig_f, ::ew_sig_d}, cuda_api().ew_sig,
                data.arr.cptr<T>(), in.decay.cptr<T>(), in.clock_ptr<T>(), result.mptr<T>(), data.batch_size,
                data.data_dimension, data.data_length, in.degree, in.block_size, false, in.batch_clock, in.dyadic_order,
                time_aug, static_cast<T>(end_time), scalar_term, stream);
        });
        if (err) {
            throw_native_error("pysiglib.ew_sig", err, result.device);
        }

        // A non-finite value stays in all later signatures of a path, so checking the last is enough.
        ArrayView checked = result;
        if (stream && result.storage.size() != 0) {
            checked = extract_input(result.owner[nb::make_tuple(
                nb::ellipsis(), -1, nb::slice(nb::none(), nb::none(), nb::none()))], "sig");
        }
        warn_if_non_finite(
            checked,
            "ew_sig produced NaN or Inf values. This is typically caused by paths with large increments or by a decay "
            "whose symmetric part has large negative eigenvalues. Consider normalizing your paths.");
        return result.owner;
    }, nb::arg("path"), nb::arg("decay"), nb::arg("degree"), nb::arg("clock") = nb::none(), nb::arg("time_aug") = false,
       nb::arg("end_time") = 1.0, nb::arg("dyadic_order") = 2, nb::arg("scalar_term") = false,
       nb::arg("stream") = false, nb::arg("n_jobs") = 1);

    m.def("ew_sig_backprop", [](nb::object path, nb::object sig, nb::object sig_derivs, nb::object decay, int64_t degree,
                                nb::object clock, bool time_aug, double end_time, int64_t dyadic_order,
                                int n_jobs) -> nb::tuple {
        check_n_jobs(n_jobs);
        const EwView in = extract_ew_inputs(path, decay, clock, degree, dyadic_order, time_aug, end_time);
        const PathView& data = in.path;
        auto [sv, scalar_term] = extract_sig_with_optional_scalar(
            sig, checked_sig_length(data.dimension, in.degree, true), "sig");
        SigView dv = extract_sig(sig_derivs, sv.arr.shape.back(), "sig_derivs", true);
        check_compatible(sv.arr, dv.arr, sv.batch_shape, dv.batch_shape, "sig, sig_derivs");
        const bool stream = infer_stream(data, sv, "path, sig and sig_derivs");

        ArrayView path_grad = alloc_output(data.arr, data.arr.shape);
        ArrayView decay_grad = alloc_output(data.arr, in.decay.shape);
        ArrayView clock_grad;
        if (in.has_clock) clock_grad = alloc_output(data.arr, in.clock.shape);

        int err = dispatch_dtype(data.arr.dtype, [&]<typename T>() {
            return run_batched<T>(data.arr, n_jobs, FnPair{::ew_sig_backprop_f, ::ew_sig_backprop_d}, cuda_api().ew_sig_backprop,
                data.arr.cptr<T>(), in.decay.cptr<T>(), in.clock_ptr<T>(), path_grad.mptr<T>(), decay_grad.mptr<T>(),
                in.has_clock ? clock_grad.mptr<T>() : nullptr, dv.arr.cptr<T>(), sv.arr.cptr<T>(), data.batch_size,
                data.data_dimension, data.data_length, in.degree, in.block_size, false, in.batch_clock, in.dyadic_order,
                time_aug, static_cast<T>(end_time), scalar_term, stream);
        });
        if (err) {
            throw_native_error("pysiglib.ew_sig_backprop", err, data.arr.device);
        }
        return nb::make_tuple(path_grad.owner, decay_grad.owner, in.has_clock ? clock_grad.owner : nb::object(nb::none()));
    }, nb::arg("path"), nb::arg("sig"), nb::arg("sig_derivs"), nb::arg("decay"), nb::arg("degree"),
       nb::arg("clock") = nb::none(), nb::arg("time_aug") = false, nb::arg("end_time") = 1.0,
       nb::arg("dyadic_order") = 2, nb::arg("n_jobs") = 1);
}

} // namespace pysiglib_nb
