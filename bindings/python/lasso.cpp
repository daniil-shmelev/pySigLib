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

#include <cstring>
#include <exception>
#include <limits>
#include <optional>

namespace pysiglib_nb {

namespace {

void throw_lasso_error(int status, DeviceKind device) {
    const std::string message = format_native_error(status, device);
    if (status == 1) {
        PyErr_SetString(PyExc_MemoryError, message.c_str());
        throw nb::python_error();
    }
    if (status == 2) {
        throw nb::value_error(message.c_str());
    }
    if (status == 3) {
        PyErr_SetString(PyExc_OverflowError, message.c_str());
        throw nb::python_error();
    }
    throw std::runtime_error(message);
}

uint64_t validate_packed_words(
    size_t n_letters,
    const uint64_t* offsets,
    size_t n_offsets
) {
    if (n_offsets == 0) {
        throw nb::value_error("offsets must have length at least 1");
    }
    if (offsets[0] != 0) {
        throw nb::value_error("offsets[0] must be 0");
    }
    const uint64_t n_words = static_cast<uint64_t>(n_offsets - 1);
    for (uint64_t i = 0; i < n_words; ++i) {
        if (offsets[i + 1] < offsets[i] || offsets[i + 1] > n_letters) {
            throw nb::value_error("offsets must be non-decreasing and bounded by letters length");
        }
    }
    if (offsets[n_words] != n_letters) {
        throw nb::value_error("offsets[-1] must equal letters length");
    }
    return n_words;
}

nb::dict build_stats_dict(const SigLassoStats& s, const SigLassoMetrics& metrics, bool history) {
    nb::dict d;
    d["columns"] = s.columns;
    d["evaluated"] = s.evaluated;
    d["pruned"] = s.pruned;
    d["block_queries"] = s.block_queries;
    d["cache_hits"] = s.cache_hits;
    d["cache_misses"] = s.cache_misses;
    d["peak_bytes"] = s.peak_bytes;
    d["search_passes"] = s.search_passes;
    d["constructed"] = s.constructed;
    d["activations"] = s.activations;
    d["drops"] = s.drops;
    d["certificate_passes"] = s.certificate_passes;
    d["preparation_seconds"] = s.preparation_seconds;
    d["search_seconds"] = s.search_seconds;
    d["insertion_seconds"] = s.insertion_seconds;
    d["solve_seconds"] = s.solve_seconds;
    d["total_seconds"] = s.total_seconds;
    d["certification_seconds"] = s.certification_seconds;
    d["engine"] = s.engine;
    d["numerical_failures"] = s.numerical_failures;
    d["full_transform_calls"] = s.full_transform_calls;
    d["terminal_queries"] = s.terminal_queries;
    d["terminal_pruned"] = s.terminal_pruned;
    d["terminal_correlations"] = s.terminal_correlations;
    d["output_bytes"] = s.output_bytes;
    d["output_seconds"] = s.output_seconds;
    d["peak_working_set_size"] = metrics.peak_working_set_size;
    d["restricted_solves"] = metrics.restricted_solves;
    d["coordinate_sweeps"] = metrics.coordinate_sweeps;
    d["max_coordinate_sweeps"] = metrics.max_coordinate_sweeps;
    d["newton_steps"] = metrics.newton_steps;
    d["peak_host_bytes"] = metrics.peak_host_bytes;
    d["peak_device_bytes"] = metrics.peak_device_bytes;
    if (history) {
        d["peak_search_bytes"] = metrics.peak_search_bytes;
        d["peak_working_set_bytes"] = metrics.peak_working_set_bytes;
    }
    return d;
}

template <typename T>
struct LassoHostBuffers {
    SigLassoShape shape{};
    SigLassoStats stats{};
    SigLassoMetrics metrics{};
    std::vector<uint64_t> by_degree, per_search;
    std::vector<SigLassoCertificate> certificates;
    std::vector<SigLassoIteration> history;
    std::vector<uint64_t> letters;
    std::vector<uint64_t> offsets;
    std::vector<uint64_t> converged;
    std::vector<uint64_t> iterations;
    std::vector<T> coefficients;
    std::vector<T> intercepts;
    std::vector<T> objectives;
    std::vector<T> gaps;
    std::vector<T> kkt;
    std::vector<T> signatures;
};

template <typename T>
struct LassoFitContext {
    LassoHostBuffers<T> buf;
    const ArrayView* path_view = nullptr;
    const Shape* batch_shape = nullptr;
    uint64_t samples = 0;
    bool single_target = true;
    bool return_signatures = false;
    bool return_history = false;
    bool has_memory_limit = false;
    bool is_cuda = false;
    ArrayView cuda_coef;
    ArrayView cuda_intercept;
    ArrayView cuda_objective;
    ArrayView cuda_gap;
    ArrayView cuda_kkt;
    ArrayView cuda_signatures;
    nb::handle visit_fn;
    bool alloc_oom = false;
    std::optional<nb::python_error> py_error;
    std::exception_ptr cpp_error;
};

template <typename T>
int allocate_trampoline(void* raw_ctx, const SigLassoShape* shape, SigLassoOutput* output) noexcept {
    auto* ctx = static_cast<LassoFitContext<T>*>(raw_ctx);
    auto& buf = ctx->buf;
    try {
        buf.shape = *shape;
        buf.stats = shape->stats;
        const auto& report = *reinterpret_cast<const SigLassoReport*>(shape);
        buf.metrics = report.metrics;
        if (report.degree) {
            buf.by_degree.assign(report.checks_by_degree, report.checks_by_degree + report.degree);
            buf.per_search.clear();
            if (shape->stats.search_passes)
                buf.per_search.assign(report.checks_per_search, report.checks_per_search + shape->stats.search_passes);
        }
        buf.certificates.assign(report.certificates, report.certificates + shape->targets);
        if (report.history_size)
            buf.history.assign(report.history, report.history + report.history_size);
        buf.letters.resize(shape->letters);
        buf.offsets.resize(shape->words + 1);
        buf.converged.resize(shape->targets);
        buf.iterations.resize(shape->targets);

        output->letters = buf.letters.empty() ? nullptr : buf.letters.data();
        output->offsets = buf.offsets.data();
        output->converged = buf.converged.data();
        output->iterations = buf.iterations.data();
        output->stats = &buf.stats;

        if (!ctx->is_cuda) {
            buf.coefficients.resize(static_cast<size_t>(shape->words) * static_cast<size_t>(shape->targets));
            buf.intercepts.resize(shape->targets);
            buf.objectives.resize(shape->targets);
            buf.gaps.resize(shape->targets);
            buf.kkt.resize(shape->targets);
            buf.signatures.resize(static_cast<size_t>(ctx->samples) * static_cast<size_t>(shape->words));

            output->coefficients = buf.coefficients.empty() ? nullptr : buf.coefficients.data();
            output->intercepts = buf.intercepts.data();
            output->objectives = buf.objectives.data();
            output->gaps = buf.gaps.data();
            output->kkt = buf.kkt.data();
            output->signatures = buf.signatures.empty() ? nullptr : buf.signatures.data();
        } else {
            nb::gil_scoped_acquire gil;
            Shape coef_shape = ctx->single_target ? Shape{shape->words} : Shape{shape->words, shape->targets};
            Shape tgt_shape = Shape{shape->targets};
            Shape sig_shape = *ctx->batch_shape;
            sig_shape.push_back(shape->words);

            ctx->cuda_coef = alloc_output(*ctx->path_view, coef_shape);
            ctx->cuda_intercept = alloc_output(*ctx->path_view, tgt_shape);
            ctx->cuda_objective = alloc_output(*ctx->path_view, tgt_shape);
            ctx->cuda_gap = alloc_output(*ctx->path_view, tgt_shape);
            ctx->cuda_kkt = alloc_output(*ctx->path_view, tgt_shape);
            if (shape->words > 0 || ctx->return_signatures) {
                ctx->cuda_signatures = alloc_output(*ctx->path_view, sig_shape);
            } else {
                ctx->cuda_signatures = ArrayView{};
            }

            output->coefficients = shape->words ? ctx->cuda_coef.template mptr<T>() : nullptr;
            output->intercepts = ctx->cuda_intercept.template mptr<T>();
            output->objectives = ctx->cuda_objective.template mptr<T>();
            output->gaps = ctx->cuda_gap.template mptr<T>();
            output->kkt = ctx->cuda_kkt.template mptr<T>();
            output->signatures = shape->words ? ctx->cuda_signatures.template mptr<T>() : nullptr;
        }
        return 0;
    } catch (nb::python_error& e) {
        ctx->py_error.emplace(std::move(e));
        return 1;
    } catch (const std::bad_alloc&) {
        ctx->alloc_oom = true;
        return 1;
    } catch (...) {
        ctx->cpp_error = std::current_exception();
        return 1;
    }
}

template <typename T>
nb::dict build_fit_result(LassoFitContext<T>& ctx) {
    const auto& buf = ctx.buf;
    const uint64_t n_words = buf.shape.words;
    const uint64_t n_targets = buf.shape.targets;

    nb::list words;
    for (uint64_t j = 0; j < n_words; ++j) {
        const uint64_t start = buf.offsets[j];
        const uint64_t end = buf.offsets[j + 1];
        nb::list w_items;
        for (uint64_t k = start; k < end; ++k) {
            w_items.append(nb::int_(buf.letters[k]));
        }
        words.append(nb::tuple(w_items));
    }

    auto np = nb::module_::import_("numpy");
    nb::object conv_np = np.attr("empty")(nb::make_tuple(n_targets), np.attr("uint64"));
    nb::object iter_np = np.attr("empty")(nb::make_tuple(n_targets), np.attr("uint64"));
    if (n_targets > 0) {
        auto conv_view = nb::cast<nb::ndarray<uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(conv_np, false);
        auto iter_view = nb::cast<nb::ndarray<uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(iter_np, false);
        std::memcpy(conv_view.data(), buf.converged.data(), n_targets * sizeof(uint64_t));
        std::memcpy(iter_view.data(), buf.iterations.data(), n_targets * sizeof(uint64_t));
    }

    nb::dict result;
    result["words"] = std::move(words);
    result["converged"] = std::move(conv_np);
    result["n_iter"] = std::move(iter_np);
    auto stats = build_stats_dict(buf.stats, buf.metrics, ctx.return_history);
    if (!buf.by_degree.empty()) {
        const auto& metrics = buf.metrics;
        stats["group_checks"] = metrics.group_checks;
        stats["singleton_checks"] = metrics.singleton_checks;
        stats["whole_checks"] = metrics.whole_checks;
        stats["bound_checks"] = metrics.group_checks + metrics.singleton_checks + metrics.whole_checks;
        stats["bounds_pruned"] = metrics.bounds_pruned;
        stats["bound_checks_by_degree"] = buf.by_degree;
        stats["bound_checks_per_search"] = buf.per_search;
    }
    result["stats"] = std::move(stats);
    nb::list certificates, reasons;
    const auto upper = [](double value) {
        T out = static_cast<T>(value);
        return out < value ? std::nextafter(out, std::numeric_limits<T>::infinity()) : out;
    };
    for (const auto& c : buf.certificates) {
        certificates.append(nb::make_tuple(upper(c.intercept), upper(c.active), upper(c.inactive)));
        switch (c.reason) {
            case SigLassoStop::converged: reasons.append("converged"); break;
            case SigLassoStop::max_iter: reasons.append("max_iter"); break;
            case SigLassoStop::restricted_solve_failed: reasons.append("restricted_solve_failed"); break;
            case SigLassoStop::certificate_failed: reasons.append("certificate_failed"); break;
        }
    }
    result["certificates"] = std::move(certificates);
    result["termination_reason"] = std::move(reasons);
    if (ctx.return_history) {
        nb::dict history;
        auto column = [&](const char* key, auto field) {
            nb::list values;
            for (const auto& row : buf.history) values.append(row.*field);
            history[key] = std::move(values);
        };
        column("target", &SigLassoIteration::target);
        column("iteration", &SigLassoIteration::iteration);
        column("working_set_size", &SigLassoIteration::working_set_size);
        column("support_size", &SigLassoIteration::support_size);
        column("coordinate_sweeps", &SigLassoIteration::coordinate_sweeps);
        column("objective", &SigLassoIteration::objective);
        column("solve_seconds", &SigLassoIteration::solve_seconds);
        column("search_seconds", &SigLassoIteration::search_seconds);
        if (n_targets == 1) column("bound_checks", &SigLassoIteration::bound_checks);
        result["history"] = std::move(history);
    }

    if (ctx.is_cuda) {
        result["coef"] = std::move(ctx.cuda_coef.owner);
        result["intercept"] = std::move(ctx.cuda_intercept.owner);
        result["objective"] = std::move(ctx.cuda_objective.owner);
        result["dual_gap"] = std::move(ctx.cuda_gap.owner);
        result["kkt_violation"] = std::move(ctx.cuda_kkt.owner);
        if (ctx.return_signatures) {
            result["signatures"] = std::move(ctx.cuda_signatures.owner);
        } else {
            ctx.cuda_signatures = ArrayView{};
        }
        return result;
    }

    Shape coef_shape = ctx.single_target ? Shape{n_words} : Shape{n_words, n_targets};
    ArrayView coef_arr = alloc_output(*ctx.path_view, coef_shape);
    if (!buf.coefficients.empty()) {
        std::memcpy(coef_arr.mptr<T>(), buf.coefficients.data(), buf.coefficients.size() * sizeof(T));
    }

    auto copy_target_vec = [&](const std::vector<T>& src) -> nb::object {
        ArrayView arr = alloc_output(*ctx.path_view, Shape{n_targets});
        if (!src.empty()) {
            std::memcpy(arr.mptr<T>(), src.data(), src.size() * sizeof(T));
        }
        return arr.owner;
    };

    result["coef"] = std::move(coef_arr.owner);
    result["intercept"] = copy_target_vec(buf.intercepts);
    result["objective"] = copy_target_vec(buf.objectives);
    result["dual_gap"] = copy_target_vec(buf.gaps);
    result["kkt_violation"] = copy_target_vec(buf.kkt);

    if (ctx.return_signatures) {
        Shape sig_shape = *ctx.batch_shape;
        sig_shape.push_back(n_words);
        ArrayView sig_arr = alloc_output(*ctx.path_view, sig_shape);
        if (!buf.signatures.empty()) {
            std::memcpy(sig_arr.mptr<T>(), buf.signatures.data(), buf.signatures.size() * sizeof(T));
        }
        result["signatures"] = std::move(sig_arr.owner);
    }

    return result;
}

template <typename T>
int visit_trampoline(void* raw_ctx, uint64_t index, double scale, uint64_t scale_degree, uint64_t available) noexcept {
    auto* ctx = static_cast<LassoFitContext<T>*>(raw_ctx);
    nb::gil_scoped_acquire gil;
    try {
        nb::dict raw_result = build_fit_result(*ctx);
        nb::object avail_obj = ctx->has_memory_limit ? nb::cast(available) : nb::none();
        nb::object stop = ctx->visit_fn(index, raw_result, scale, scale_degree, avail_obj);
        const int truth = PyObject_IsTrue(stop.ptr());
        if (truth < 0) {
            throw nb::python_error();
        }
        return truth ? 2 : 0;
    } catch (nb::python_error& e) {
        ctx->py_error.emplace(std::move(e));
        return 1;
    } catch (...) {
        ctx->cpp_error = std::current_exception();
        return 1;
    }
}

nb::object sig_lasso_fit(
    nb::handle path_obj,
    nb::handle y_obj,
    nb::ndarray<const double, nb::c_contig, nb::device::cpu> alphas,
    nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> letters,
    nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> offsets,
    uint64_t degree,
    uint64_t targets,
    bool single_target,
    Shape batch_shape,
    uint32_t native_mode,
    uint32_t loss_code,
    bool fit_intercept,
    double tol,
    uint64_t max_iter,
    uint64_t memory_limit,
    int n_jobs,
    uint32_t relative,
    nb::object visit_fn,
    bool return_signatures
) {
    check_n_jobs(n_jobs);
    PathView pv = extract_path(path_obj, false, false, 1.0, "path");
    ArrayView yv = extract_input(y_obj, "y");
    check_compatible(pv.arr, yv, "y and path");

    if (pv.batch_size == 0 || pv.data_length < 1) {
        throw nb::value_error("SigLasso requires at least one sample and one path point");
    }
    if (targets == 0 || yv.storage.size() != pv.batch_size * targets) {
        throw nb::value_error("y size must match path sample count times targets");
    }

    const uint64_t n_words = validate_packed_words(letters.size(), offsets.data(), offsets.size());
    const bool is_grid = !visit_fn.is_none();
    uint64_t steps = 1;
    if (!is_grid) {
        if (alphas.ndim() != 1 || alphas.shape(0) != targets) {
            throw nb::value_error("alphas must have shape (targets,) for a single fit");
        }
    } else {
        if (alphas.ndim() != 2 || alphas.shape(0) == 0 || alphas.shape(1) != targets) {
            throw nb::value_error("alphas must have shape (steps, targets) for a grid fit");
        }
        steps = static_cast<uint64_t>(alphas.shape(0));
    }

    SigLassoOptions options{};
    options.samples = pv.batch_size;
    options.length = pv.data_length;
    options.dimension = pv.data_dimension;
    options.degree = degree;
    options.targets = targets;
    options.max_iter = max_iter;
    options.memory_limit = memory_limit;
    options.tolerance = tol;
    options.n_jobs = n_jobs;
    options.intercept = fit_intercept ? 1u : 0u;
    options.single_precision = (pv.arr.dtype == DType::F32) ? 1u : 0u;
    options.loss = loss_code;
    native_mode |= SIG_LASSO_REPORT;

    const uint64_t* letters_ptr = letters.size() ? letters.data() : nullptr;
    const uint64_t* offsets_ptr = offsets.data();

    return dispatch_dtype(pv.arr.dtype, [&]<typename T>() -> nb::object {
        LassoFitContext<T> ctx;
        ctx.path_view = &pv.arr;
        ctx.batch_shape = &batch_shape;
        ctx.samples = pv.batch_size;
        ctx.single_target = single_target;
        ctx.return_signatures = return_signatures;
        ctx.return_history = native_mode & SIG_LASSO_HISTORY;
        ctx.has_memory_limit = (memory_limit != 0);
        ctx.is_cuda = (pv.arr.device == DeviceKind::CUDA);
        ctx.visit_fn = visit_fn;

        int status = 0;
        if (!ctx.is_cuda) {
            nb::gil_scoped_release release;
            if (!is_grid) {
                if constexpr (std::is_same_v<T, float>) {
                    status = ::sig_working_set_f(
                        pv.arr.cptr<float>(), yv.cptr<float>(), alphas.data(),
                        letters_ptr, offsets_ptr, n_words, native_mode, &options,
                        &allocate_trampoline<float>, &ctx);
                } else {
                    status = ::sig_working_set_d(
                        pv.arr.cptr<double>(), yv.cptr<double>(), alphas.data(),
                        letters_ptr, offsets_ptr, n_words, native_mode, &options,
                        &allocate_trampoline<double>, &ctx);
                }
            } else {
                if constexpr (std::is_same_v<T, float>) {
                    status = ::sig_working_set_grid_f(
                        pv.arr.cptr<float>(), yv.cptr<float>(), alphas.data(), steps, relative,
                        letters_ptr, offsets_ptr, n_words, native_mode, &options,
                        &allocate_trampoline<float>, &visit_trampoline<float>, &ctx);
                } else {
                    status = ::sig_working_set_grid_d(
                        pv.arr.cptr<double>(), yv.cptr<double>(), alphas.data(), steps, relative,
                        letters_ptr, offsets_ptr, n_words, native_mode, &options,
                        &allocate_trampoline<double>, &visit_trampoline<double>, &ctx);
                }
            }
        } else {
            if (!is_grid) {
                status = run_cuda_op(
                    pv.arr.torch_device,
                    cuda_api().sig_working_set.template get<T>(),
                    pv.arr.cptr<T>(), yv.cptr<T>(), alphas.data(),
                    letters_ptr, offsets_ptr, n_words, native_mode, &options,
                    &allocate_trampoline<T>, &ctx);
            } else {
                status = run_cuda_op(
                    pv.arr.torch_device,
                    cuda_api().sig_working_set_grid.template get<T>(),
                    pv.arr.cptr<T>(), yv.cptr<T>(), alphas.data(), steps, relative,
                    letters_ptr, offsets_ptr, n_words, native_mode, &options,
                    &allocate_trampoline<T>, &visit_trampoline<T>, &ctx);
            }
        }

        if (ctx.py_error.has_value()) {
            ctx.py_error->restore();
            ctx.py_error.reset();
            throw nb::python_error();
        }
        if (ctx.cpp_error) {
            std::rethrow_exception(ctx.cpp_error);
        }
        if (ctx.alloc_oom) {
            PyErr_SetString(PyExc_MemoryError, "Failed to allocate Lasso output buffers");
            throw nb::python_error();
        }
        if (status != 0) {
            throw_lasso_error(status, pv.arr.device);
        }
        if (is_grid) {
            return nb::none();
        }
        return build_fit_result(ctx);
    });
}

nb::object sig_lasso_predict(
    nb::handle path_obj,
    nb::handle coef_obj,
    nb::handle intercept_obj,
    nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> letters,
    nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> offsets,
    uint64_t selected_degree,
    bool single_target,
    uint64_t memory_limit,
    int n_jobs
) {
    check_n_jobs(n_jobs);
    PathView pv = extract_path(path_obj, false, false, 1.0, "path");
    ArrayView coef_v = extract_input(coef_obj, "coef");
    ArrayView intercept_v = extract_input(intercept_obj, "intercept");
    check_compatible(pv.arr, coef_v, "path and coef");
    check_compatible(pv.arr, intercept_v, "path and intercept");

    if (pv.data_length < 1) {
        throw nb::value_error("Paths must contain at least one point");
    }
    if (selected_degree < 1 || selected_degree > 170) {
        throw nb::value_error("Invalid model degree");
    }

    const uint64_t n_words = validate_packed_words(letters.size(), offsets.data(), offsets.size());
    uint64_t targets = 1;
    if (single_target) {
        if (coef_v.shape.size() != 1 || coef_v.shape[0] != n_words) {
            throw nb::value_error("Invalid model coefficient shape");
        }
    } else {
        if (coef_v.shape.size() != 2 || coef_v.shape[0] != n_words || coef_v.shape[1] == 0) {
            throw nb::value_error("Invalid model coefficient shape");
        }
        targets = coef_v.shape[1];
    }

    if (!(intercept_v.shape == Shape{targets} || (targets == 1 && intercept_v.shape.empty()))) {
        throw nb::value_error("Invalid model intercept shape");
    }

    Shape out_shape = pv.batch_shape;
    if (!single_target) {
        out_shape.push_back(targets);
    }
    ArrayView out = alloc_output(pv.arr, out_shape);
    if (pv.batch_size == 0) {
        return out.owner;
    }

    SigLassoOptions options{};
    options.samples = pv.batch_size;
    options.length = pv.data_length;
    options.dimension = pv.data_dimension;
    options.degree = selected_degree;
    options.targets = targets;
    options.max_iter = 1;
    options.memory_limit = memory_limit;
    options.tolerance = 1e-8;
    options.n_jobs = n_jobs;
    options.intercept = 0;
    options.single_precision = (pv.arr.dtype == DType::F32) ? 1u : 0u;
    options.loss = 0;

    const uint64_t* letters_ptr = letters.size() ? letters.data() : nullptr;
    const uint64_t* offsets_ptr = offsets.data();

    int status = dispatch_dtype(pv.arr.dtype, [&]<typename T>() {
        const T* coef_ptr = (n_words > 0) ? coef_v.cptr<T>() : nullptr;
        if (pv.arr.device == DeviceKind::CUDA) {
            return run_cuda_op(
                pv.arr.torch_device,
                cuda_api().sig_working_set_predict.template get<T>(),
                pv.arr.cptr<T>(), coef_ptr, intercept_v.cptr<T>(), out.mptr<T>(),
                letters_ptr, offsets_ptr, n_words, &options);
        }
        nb::gil_scoped_release release;
        if constexpr (std::is_same_v<T, float>) {
            return ::sig_working_set_predict_f(
                pv.arr.cptr<float>(), coef_ptr, intercept_v.cptr<float>(), out.mptr<float>(),
                letters_ptr, offsets_ptr, n_words, &options);
        } else {
            return ::sig_working_set_predict_d(
                pv.arr.cptr<double>(), coef_ptr, intercept_v.cptr<double>(), out.mptr<double>(),
                letters_ptr, offsets_ptr, n_words, &options);
        }
    });

    if (status != 0) {
        throw_lasso_error(status, pv.arr.device);
    }
    return out.owner;
}

} // namespace

void bind_lasso(nb::module_& m) {
    m.def("_sig_lasso_version", [](bool cuda) -> int {
        if (cuda) return cuda_api().loaded ? cuda_api().sig_working_set_version() : 0;
        return ::sig_working_set_version();
    }, nb::arg("cuda") = false);
    m.def("_sig_lasso_grid_loss_mask", [](bool cuda) -> uint32_t {
        if (cuda) return cuda_api().loaded ? cuda_api().sig_working_set_grid_loss_mask() : 0u;
        return ::sig_working_set_grid_loss_mask();
    }, nb::arg("cuda") = false);
    m.def("_sig_lasso_fit", &sig_lasso_fit,
        nb::arg("path"),
        nb::arg("y"),
        nb::arg("alphas"),
        nb::arg("letters"),
        nb::arg("offsets"),
        nb::arg("degree"),
        nb::arg("targets"),
        nb::arg("single_target"),
        nb::arg("batch_shape"),
        nb::arg("native_mode"),
        nb::arg("loss_code"),
        nb::arg("fit_intercept"),
        nb::arg("tol"),
        nb::arg("max_iter"),
        nb::arg("memory_limit"),
        nb::arg("n_jobs"),
        nb::arg("relative") = 0u,
        nb::arg("visit") = nb::none(),
        nb::arg("return_signatures") = false
    );
    m.def("_sig_lasso_predict", &sig_lasso_predict,
        nb::arg("path"),
        nb::arg("coef"),
        nb::arg("intercept"),
        nb::arg("letters"),
        nb::arg("offsets"),
        nb::arg("selected_degree"),
        nb::arg("single_target"),
        nb::arg("memory_limit"),
        nb::arg("n_jobs")
    );
}

} // namespace pysiglib_nb
