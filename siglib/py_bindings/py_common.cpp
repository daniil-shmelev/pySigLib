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

#include <algorithm>

#if defined(_WIN32)
    #define NOMINMAX
    #define WIN32_LEAN_AND_MEAN
    #include <windows.h>
#else
    #include <dlfcn.h>
#endif

namespace pysiglib_nb {

// =========================================================================
// Shape helpers
// =========================================================================

uint64_t shape_product(const Shape& shape) {
    uint64_t size = 1;
    for (uint64_t dim : shape) size *= dim;
    return size;
}

static std::string shape_string(const Shape& shape) {
    return nb::cast<std::string>(nb::str(nb::tuple(nb::cast(shape))));
}

// =========================================================================
// Dynamic CUDA loader
// =========================================================================

CudaApi& cuda_api() {
    static CudaApi api;
    return api;
}

static void* load_sym(void* handle, const char* name) {
#if defined(_WIN32)
    void* sym = reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(handle), name));
#else
    void* sym = dlsym(handle, name);
#endif
    if (!sym) {
        throw std::runtime_error(std::string("Failed to resolve CUDA symbol: ") + name);
    }
    return sym;
}

template <typename FnPtr>
static void bind_sym(void* handle, FnPtr& target, const char* name) {
    target = reinterpret_cast<FnPtr>(load_sym(handle, name));
}

void init_cuda(const std::string& lib_path) {
    CudaApi& api = cuda_api();
    if (api.loaded) return;

#if defined(_WIN32)
    int wlen = MultiByteToWideChar(CP_UTF8, 0, lib_path.c_str(), -1, nullptr, 0);
    if (wlen <= 0) {
        throw std::runtime_error("Failed to convert CUDA library path to UTF-16: " + lib_path);
    }
    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, lib_path.c_str(), -1, wpath.data(), wlen);
    HMODULE mod = LoadLibraryW(wpath.c_str());
    if (!mod) {
        throw std::runtime_error("Failed to load CUDA library: " + lib_path);
    }
    void* h = reinterpret_cast<void*>(mod);
#else
    void* h = dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        const char* err = dlerror();
        throw std::runtime_error("Failed to load CUDA library " + lib_path + ": " + (err ? err : "unknown error"));
    }
#endif

    api.handle = h;
    bind_sym(h, api.last_error_message, "cusig_last_error_message");
    bind_sym(h, api.shutdown, "cusig_shutdown");
    bind_sym(h, api.set_stream, "cusig_set_stream");
    bind_sym(h, api.get_stream, "cusig_get_stream");
    bind_sym(h, api.set_cache_dir, "set_cache_dir_cuda");
    bind_sym(h, api.clear_cache, "clear_cache_cuda");
    bind_sym(h, api.prepare_log_sig, "prepare_log_sig_cuda");
    bind_sym(h, api.prepare_branched_sig, "prepare_branched_sig_cuda");
    bind_sym(h, api.prepare_branched_log_sig, "prepare_branched_log_sig_cuda");
    bind_sym(h, api.prepare_branched_sig_coef, "prepare_branched_sig_coef_cuda");

    #define PYSIGLIB_LOAD_PAIR(FIELD, CNAME) \
        bind_sym(h, api.FIELD.f, CNAME "_cuda_f"); \
        bind_sym(h, api.FIELD.d, CNAME "_cuda_d");

    PYSIGLIB_LOAD_PAIR(transform_path, "transform_path")
    PYSIGLIB_LOAD_PAIR(transform_path_backprop, "transform_path_backprop")
    PYSIGLIB_LOAD_PAIR(signature, "signature")
    PYSIGLIB_LOAD_PAIR(sig_backprop, "sig_backprop")
    PYSIGLIB_LOAD_PAIR(sig_combine, "sig_combine")
    PYSIGLIB_LOAD_PAIR(sig_combine_backprop, "sig_combine_backprop")
    PYSIGLIB_LOAD_PAIR(linear_sig, "linear_sig")
    PYSIGLIB_LOAD_PAIR(sig_join, "sig_join")
    PYSIGLIB_LOAD_PAIR(sig_join_backprop, "sig_join_backprop")
    PYSIGLIB_LOAD_PAIR(sig_coef, "sig_coef")
    PYSIGLIB_LOAD_PAIR(sig_coef_backprop, "sig_coef_backprop")

    PYSIGLIB_LOAD_PAIR(sig_to_log_sig, "sig_to_log_sig")
    PYSIGLIB_LOAD_PAIR(sig_to_log_sig_backprop, "sig_to_log_sig_backprop")
    PYSIGLIB_LOAD_PAIR(log_sig_combine, "log_sig_combine")
    PYSIGLIB_LOAD_PAIR(log_sig_combine_backprop, "log_sig_combine_backprop")
    PYSIGLIB_LOAD_PAIR(log_sig_from_path, "log_sig_from_path")
    PYSIGLIB_LOAD_PAIR(log_sig_from_path_backprop, "log_sig_from_path_backprop")
    PYSIGLIB_LOAD_PAIR(logsig_to_sig, "logsig_to_sig")
    PYSIGLIB_LOAD_PAIR(logsig_to_sig_backprop, "logsig_to_sig_backprop")
    PYSIGLIB_LOAD_PAIR(log_sig_join, "log_sig_join")
    PYSIGLIB_LOAD_PAIR(log_sig_join_backprop, "log_sig_join_backprop")

    PYSIGLIB_LOAD_PAIR(branched_sig, "branched_sig")
    PYSIGLIB_LOAD_PAIR(branched_sig_backprop, "branched_sig_backprop")
    PYSIGLIB_LOAD_PAIR(branched_sig_combine, "branched_sig_combine")
    PYSIGLIB_LOAD_PAIR(branched_sig_combine_backprop, "branched_sig_combine_backprop")
    PYSIGLIB_LOAD_PAIR(branched_sig_to_log_sig, "branched_sig_to_log_sig")
    PYSIGLIB_LOAD_PAIR(branched_sig_to_log_sig_backprop, "branched_sig_to_log_sig_backprop")
    PYSIGLIB_LOAD_PAIR(branched_log_sig_from_path, "branched_log_sig_from_path")
    PYSIGLIB_LOAD_PAIR(branched_log_sig_from_path_backprop, "branched_log_sig_from_path_backprop")
    PYSIGLIB_LOAD_PAIR(branched_log_sig_join, "branched_log_sig_join")
    PYSIGLIB_LOAD_PAIR(branched_log_sig_join_backprop, "branched_log_sig_join_backprop")
    PYSIGLIB_LOAD_PAIR(branched_sig_coef, "branched_sig_coef")
    PYSIGLIB_LOAD_PAIR(branched_sig_coef_backprop, "branched_sig_coef_backprop")

    PYSIGLIB_LOAD_PAIR(sig_kernel, "sig_kernel")
    PYSIGLIB_LOAD_PAIR(sig_kernel_backprop, "sig_kernel_backprop")
    PYSIGLIB_LOAD_PAIR(sig_kernel_paths, "sig_kernel_paths")
    PYSIGLIB_LOAD_PAIR(sig_kernel_paths_backprop, "sig_kernel_paths_backprop")
    PYSIGLIB_LOAD_PAIR(sig_kernel_poly, "sig_kernel_poly")
    PYSIGLIB_LOAD_PAIR(sig_kernel_poly_backprop, "sig_kernel_poly_backprop")
    PYSIGLIB_LOAD_PAIR(branched_sig_kernel, "branched_sig_kernel")
    PYSIGLIB_LOAD_PAIR(branched_sig_kernel_backprop, "branched_sig_kernel_backprop")
    PYSIGLIB_LOAD_PAIR(branched_sig_kernel_poly_scale, "branched_sig_kernel_polynomial_scale")
    PYSIGLIB_LOAD_PAIR(branched_sig_kernel_poly_scale_linear, "branched_sig_kernel_polynomial_scale_linear")
    PYSIGLIB_LOAD_PAIR(branched_sig_kernel_poly, "branched_sig_kernel_polynomial")
    PYSIGLIB_LOAD_PAIR(branched_sig_kernel_poly_backprop, "branched_sig_kernel_polynomial_backprop")
    PYSIGLIB_LOAD_PAIR(branched_sig_kernel_poly_corrected_scale, "branched_sig_kernel_polynomial_corrected_scale")
    PYSIGLIB_LOAD_PAIR(branched_sig_kernel_poly_corrected, "branched_sig_kernel_polynomial_corrected")
    PYSIGLIB_LOAD_PAIR(branched_sig_kernel_poly_corrected_backprop, "branched_sig_kernel_polynomial_corrected_backprop")

    #undef PYSIGLIB_LOAD_PAIR

    api.loaded = true;
}

// =========================================================================
// Scalar parameter checks & lengths
// =========================================================================

uint64_t check_non_neg(int64_t val, const char* name) {
    if (val < 0) {
        throw nb::value_error((std::string(name) + " must be a non-negative integer, got " + name + " = " + std::to_string(val)).c_str());
    }
    return static_cast<uint64_t>(val);
}

uint64_t check_pos(int64_t val, const char* name) {
    if (val <= 0) {
        throw nb::value_error((std::string(name) + " must be a positive integer, got " + name + " = " + std::to_string(val)).c_str());
    }
    return static_cast<uint64_t>(val);
}

void check_n_jobs(int n_jobs) {
    if (n_jobs == 0) {
        throw nb::value_error("n_jobs cannot be 0");
    }
}

uint64_t aug_dim(uint64_t dimension, bool time_aug, bool lead_lag) {
    return (lead_lag ? 2 * dimension : dimension) + (time_aug ? 1 : 0);
}

uint64_t checked_sig_length(uint64_t dimension, uint64_t degree, bool scalar_term) {
    uint64_t out = ::sig_length(dimension, degree);
    if (out == 0) {
        throw nb::value_error("Integer overflow encountered in sig_length");
    }
    return scalar_term ? out : (out - 1);
}

uint64_t checked_log_sig_length(uint64_t dimension, uint64_t degree) {
    if (dimension == 0) {
        throw nb::value_error("dimension must be a positive integer, got dimension = 0");
    }
    if (degree == 0) {
        throw nb::value_error("degree must be a positive integer, got degree = 0");
    }
    uint64_t out = ::log_sig_length(dimension, degree);
    if (out == 0) {
        throw nb::value_error("Integer overflow encountered in log_sig_length");
    }
    return out;
}

uint64_t checked_branched_sig_length(uint64_t dimension, uint64_t degree, bool planar, bool scalar_term) {
    uint64_t out = ::branched_sig_length(dimension, degree, planar);
    if (out == 0) {
        throw nb::value_error("Invalid parameters or integer overflow in branched_sig_length");
    }
    return scalar_term ? out : (out - 1);
}

uint64_t checked_branched_log_sig_length(uint64_t dimension, uint64_t degree, bool planar) {
    if (dimension > 255) {
        throw nb::value_error("branched log signature dimension must be <= 255");
    }
    uint64_t out = ::branched_log_sig_length(dimension, degree, planar);
    if (out == 0 && dimension > 0 && degree > 0) {
        throw nb::value_error("Invalid parameters or integer overflow in branched_log_sig_length");
    }
    return out;
}

// =========================================================================
// Array views
// =========================================================================

static ArrayKind array_kind(nb::handle obj, const char* name) {
    if (nb::isinstance(obj, nb::module_::import_("numpy").attr("ndarray"))) return ArrayKind::NumPy;
    if (nb::isinstance(obj, nb::module_::import_("torch").attr("Tensor"))) return ArrayKind::Torch;
    throw nb::type_error((std::string(name) + " must be of type ndarray or Tensor, got " +
        nb::cast<std::string>(obj.type().attr("__name__")) + " instead").c_str());
}

static ArrayView array_view(nb::handle obj, const char* name, bool output) {
    ArrayView view;
    view.kind = array_kind(obj, name);
    view.owner = nb::borrow(obj);
    if (view.kind == ArrayKind::Torch) {
        view.torch_device = obj.attr("device");
        const auto device = nb::cast<std::string>(view.torch_device.attr("type"));
        if (device == "cuda") {
            if (!cuda_api().loaded) {
                throw std::runtime_error(
                    "pySigLib was built without CUDA support but received a GPU tensor. "
                    "Either move your tensor to CPU with .cpu(), or install CUDA support "
                    "with `pip install pysiglib[cuda]`.");
            }
            view.device = DeviceKind::CUDA;
        } else if (device != "cpu") {
            throw nb::value_error(("Unsupported torch device '" + device +
                "'. pySigLib only supports 'cpu' and 'cuda' tensors.").c_str());
        }
        if (!nb::cast<bool>(obj.attr("is_contiguous")()) || nb::cast<bool>(obj.attr("is_neg")())) {
            if (output) {
                throw nb::value_error((std::string(name) + " must be a contiguous output tensor without a negative bit").c_str());
            }
            view.owner = obj.attr("resolve_neg")().attr("contiguous")();
        }
    } else {
        nb::object flags = obj.attr("flags");
        if (!nb::cast<bool>(flags.attr("c_contiguous")) || !nb::cast<bool>(flags.attr("aligned")) ||
            !nb::cast<bool>(flags.attr("writeable"))) {
            if (output) {
                throw nb::value_error((std::string(name) + " must be a writable, aligned, C-contiguous output array").c_str());
            }
            view.owner = nb::module_::import_("numpy").attr("array")(obj, nb::arg("order") = "C", nb::arg("copy") = true);
        }
    }

    // DLPack cannot export tensors requiring gradients. Keep the original owner for autograd.
    nb::object buffer = view.owner;
    if (view.kind == ArrayKind::Torch && nb::cast<bool>(buffer.attr("requires_grad"))) {
        buffer = buffer.attr("detach")();
    }
    if (!nb::try_cast(buffer, view.storage, false) ||
        (view.storage.dtype() != nb::dtype<float>() && view.storage.dtype() != nb::dtype<double>())) {
        const nb::object dtype = obj.attr("dtype");
        throw nb::type_error((std::string(name) + ".dtype must be float or double, got " +
            nb::cast<std::string>(nb::str(dtype)) + " instead").c_str());
    }
    view.dtype = view.storage.dtype() == nb::dtype<float>() ? DType::F32 : DType::F64;
    view.shape.resize(view.storage.ndim());
    for (size_t i = 0; i < view.shape.size(); ++i) view.shape[i] = view.storage.shape(i);
    return view;
}

ArrayView extract_input(nb::handle obj, const char* param_name) {
    return array_view(obj, param_name, false);
}

ArrayView extract_output(nb::handle obj, const char* param_name, const ArrayView& tmpl, const Shape& shape) {
    ArrayView out = array_view(obj, param_name, true);
    check_compatible(tmpl, out, {}, {}, param_name, false);
    if (out.shape != shape) {
        throw nb::value_error((std::string(param_name) + " must have shape " + shape_string(shape) +
            ", got " + shape_string(out.shape)).c_str());
    }
    return out;
}

PathView extract_path(nb::handle obj, bool time_aug, bool lead_lag, double end_time, const char* param_name) {
    PathView pv;
    pv.arr = extract_input(obj, param_name);
    pv.time_aug = time_aug;
    pv.lead_lag = lead_lag;
    pv.end_time = end_time;

    const Shape& shape = pv.arr.shape;
    if (shape.size() < 2) {
        throw nb::value_error((std::string(param_name) + " must have at least rank 2, got rank " + std::to_string(shape.size()) + ".").c_str());
    }

    pv.batch_shape.assign(shape.begin(), shape.end() - 2);
    pv.batch_size = shape_product(pv.batch_shape);
    pv.data_length = shape[shape.size() - 2];
    pv.data_dimension = shape.back();

    if (pv.data_dimension == 0) {
        throw nb::value_error((std::string(param_name) + " has 0 channels (dimension). Path dimension must be at least 1.").c_str());
    }

    uint64_t len = pv.data_length;
    uint64_t dim = pv.data_dimension;
    if (lead_lag) {
        len = (len > 0) ? (2 * len - 1) : 0;
        dim *= 2;
    }
    if (time_aug) {
        dim += 1;
    }
    pv.length = len;
    pv.dimension = dim;
    return pv;
}

static uint64_t get_trailing_dim(nb::handle obj, const char* param_name) {
    array_kind(obj, param_name);
    nb::tuple shape = nb::borrow<nb::tuple>(obj.attr("shape"));
    if (shape.size() == 0) {
        throw nb::value_error((std::string(param_name) + " must have at least rank 1, got rank 0.").c_str());
    }
    return nb::cast<uint64_t>(shape[shape.size() - 1]);
}

SigView extract_sig(nb::handle obj, uint64_t expected_len, const char* param_name, bool allow_scalar_strip) {
    uint64_t last_len = get_trailing_dim(obj, param_name);
    nb::object target = nb::borrow(obj);
    if (allow_scalar_strip && last_len == expected_len + 1) {
        target = obj[nb::make_tuple(nb::ellipsis(), nb::slice(nb::int_(1), nb::none(), nb::none()))];
        last_len = expected_len;
    }
    if (last_len != expected_len) {
        throw nb::value_error((std::string(param_name) + " is of incorrect length. Expected " +
            std::to_string(expected_len) + ", got " + std::to_string(last_len)).c_str());
    }

    SigView sv;
    sv.arr = extract_input(target, param_name);
    sv.batch_shape.assign(sv.arr.shape.begin(), sv.arr.shape.end() - 1);
    sv.batch_size = shape_product(sv.batch_shape);
    sv.width = expected_len;
    return sv;
}

static uint64_t infer_correction_degree(uint64_t dimension, uint64_t degree, uint64_t length) {
    if (length == 0) return 1;
    if (degree < 2) {
        throw nb::value_error("correction must be empty when degree < 2");
    }
    uint64_t offset = 0;
    uint64_t level_size = dimension;
    for (uint64_t level = 2; level <= degree; ++level) {
        level_size *= dimension;
        offset += level_size;
        if (offset == length) return level;
        if (offset > length) break;
    }
    throw nb::value_error("correction length must be a prefix of tensor levels 2..degree");
}

CorrectionView extract_correction(nb::handle corr_obj, const PathView& path_data, uint64_t degree) {
    CorrectionView cv;
    if (corr_obj.is_none()) return cv;

    cv.arr = extract_input(corr_obj, "correction");
    if (cv.arr.kind != path_data.arr.kind) {
        throw nb::value_error("correction must have the same array type as path");
    }
    if (cv.arr.dtype != path_data.arr.dtype) {
        throw nb::value_error("correction and path must have the same dtype");
    }
    if (cv.arr.device != path_data.arr.device ||
        (cv.arr.kind == ArrayKind::Torch && !cv.arr.torch_device.equal(path_data.arr.torch_device))) {
        throw nb::value_error("correction and path must be on the same device");
    }
    if (cv.arr.storage.size() == 0) {
        return cv;
    }
    if (path_data.lead_lag) {
        throw nb::value_error("correction cannot be used with lead_lag=True");
    }
    if (cv.arr.shape.empty()) {
        throw nb::value_error(
            "correction shape must be (C,), (path.shape[-2] - 1, C), or "
            "path.shape[:-2] + (path.shape[-2] - 1, C)");
    }

    uint64_t segments = (path_data.data_length > 0) ? (path_data.data_length - 1) : 0;
    if (cv.arr.shape.size() == 1) {
        cv.length = cv.arr.shape[0];
        cv.batch_stride = 0;
        cv.segment_stride = 0;
    } else if (cv.arr.shape.size() == 2 && cv.arr.shape[0] == segments) {
        cv.length = cv.arr.shape[1];
        cv.batch_stride = 0;
        cv.segment_stride = cv.length;
    } else {
        Shape expected = path_data.batch_shape;
        expected.insert(expected.end(), {segments, cv.arr.shape.back()});
        if (cv.arr.shape != expected) {
            throw nb::value_error((
                "correction shape must be (C,), (path.shape[-2] - 1, C), or " +
                shape_string(expected) + " for path shape " + shape_string(path_data.arr.shape)).c_str());
        }
        cv.length = cv.arr.shape.back();
        cv.batch_stride = segments * cv.length;
        cv.segment_stride = cv.length;
    }

    infer_correction_degree(path_data.data_dimension, degree, cv.length);
    cv.has_data = true;
    return cv;
}

bool infer_scalar_term(nb::handle sig_obj, uint64_t dimension, uint64_t degree, bool time_aug, bool lead_lag) {
    uint64_t ad = aug_dim(dimension, time_aug, lead_lag);
    uint64_t full_len = checked_sig_length(ad, degree, true);
    uint64_t actual = get_trailing_dim(sig_obj, "sig");
    if (actual == full_len) return true;
    if (actual == full_len - 1) return false;
    throw nb::value_error((
        "sig has incompatible length " + std::to_string(actual) +
        " for dimension=" + std::to_string(dimension) +
        ", degree=" + std::to_string(degree) +
        " (expected " + std::to_string(full_len) + " or " + std::to_string(full_len - 1) + ").").c_str());
}

bool infer_branched_scalar_term(nb::handle bsig_obj, uint64_t dimension, uint64_t degree, bool planar) {
    uint64_t full_len = checked_branched_sig_length(dimension, degree, planar, true);
    uint64_t actual = get_trailing_dim(bsig_obj, "bsig");
    if (actual == full_len) return true;
    if (actual == full_len - 1) return false;
    throw nb::value_error((
        "bsig has incompatible length " + std::to_string(actual) +
        " for dimension=" + std::to_string(dimension) +
        ", degree=" + std::to_string(degree) +
        ", planar=" + (planar ? "True" : "False") +
        " (expected " + std::to_string(full_len) + " or " + std::to_string(full_len - 1) + ").").c_str());
}

void check_compatible(
    const ArrayView& lhs,
    const ArrayView& rhs,
    const Shape& lhs_batch,
    const Shape& rhs_batch,
    const char* names_desc,
    bool check_batch
) {
    if (lhs.kind != rhs.kind) {
        throw nb::value_error((std::string(names_desc) + " must have the same array type (all numpy arrays or all torch tensors)").c_str());
    }
    if (lhs.dtype != rhs.dtype) {
        throw nb::value_error((std::string(names_desc) + " must have the same dtype").c_str());
    }
    if (check_batch && lhs_batch != rhs_batch) {
        throw nb::value_error((std::string(names_desc) + " have different batch shapes").c_str());
    }
    if (lhs.device != rhs.device ||
        (lhs.kind == ArrayKind::Torch && !lhs.torch_device.equal(rhs.torch_device))) {
        throw nb::value_error((std::string(names_desc) + " must be on the same device").c_str());
    }
}

// =========================================================================
// Output allocation
// =========================================================================

ArrayView alloc_output(const ArrayView& tmpl, const Shape& shape, ArrayKind kind) {
    ArrayView out;
    out.kind = kind;
    out.dtype = tmpl.dtype;
    out.shape = shape;
    const nb::tuple dims(nb::cast(shape));
    if (kind == ArrayKind::NumPy) {
        if (tmpl.device != DeviceKind::CPU) {
            throw nb::value_error("NumPy output requires CPU inputs");
        }
        auto np = nb::module_::import_("numpy");
        out.owner = np.attr("empty")(dims, np.attr(tmpl.dtype == DType::F32 ? "float32" : "float64"));
    } else if (tmpl.kind == ArrayKind::Torch) {
        out.device = tmpl.device;
        out.torch_device = tmpl.torch_device;
        out.owner = tmpl.owner.attr("new_empty")(dims);
    } else {
        auto torch = nb::module_::import_("torch");
        out.owner = torch.attr("empty")(dims, nb::arg("device") = "cpu",
            nb::arg("dtype") = torch.attr(tmpl.dtype == DType::F32 ? "float32" : "float64"));
        out.torch_device = out.owner.attr("device");
    }
    out.storage = nb::cast<nb::ndarray<nb::c_contig>>(out.owner, false);
    return out;
}

// =========================================================================
// Method parsers
// =========================================================================

std::pair<int, uint64_t> parse_sig_method(nb::handle method_obj, nb::handle ps_split_obj, uint64_t degree) {
    if (!nb::isinstance<nb::str>(method_obj)) {
        throw nb::value_error("method must be 'horner', 'ps', or 'auto'");
    }
    std::string method = nb::cast<std::string>(method_obj);
    int code = -1;
    if (method == "horner") code = 0;
    else if (method == "ps") code = 1;
    else if (method == "auto") code = 2;
    else throw nb::value_error("method must be 'horner', 'ps', or 'auto'");

    if (ps_split_obj.is_none()) {
        return {code, 0};
    }
    if (code != 1) {
        throw nb::value_error("ps_split requires method='ps'");
    }
    if (nb::isinstance<nb::bool_>(ps_split_obj)) {
        throw nb::type_error("ps_split must be an integer");
    }
    int64_t val = 0;
    try {
        val = nb::cast<int64_t>(ps_split_obj);
    } catch (const nb::cast_error&) {
        throw nb::type_error("ps_split must be an integer");
    }
    if (val < 1 || static_cast<uint64_t>(val) > degree) {
        throw nb::value_error("ps_split must be between 1 and degree");
    }
    return {1, static_cast<uint64_t>(val)};
}

int parse_coef_method(nb::handle method_obj) {
    if (!nb::isinstance<nb::str>(method_obj)) {
        throw nb::value_error("method must be 'horner' or 'ps'");
    }
    std::string method = nb::cast<std::string>(method_obj);
    if (method == "ps") return 1;
    if (method == "horner") return 0;
    throw nb::value_error("method must be 'horner' or 'ps'");
}

// =========================================================================
// Native error formatting & non-finite warnings
// =========================================================================

static const char* cpp_err_base(int err_code) {
    switch (err_code) {
        case 1: return "Failed to allocate memory";
        case 2: return "Invalid argument";
        case 3: return "Out of range";
        case 4: return "Filesystem error";
        case 5: return "Could not find prepared cache. Please call the corresponding preparation function with the correct parameters.";
        case 6: return "Directory does not exist";
        case 7: return "Failed to get default cache directory. Please ensure default directory exists or provide one explicitly using pysiglib.set_cache_dir";
        case 8: return "Unexpected internal error. Cache directory was not set correctly.";
        case 9: return "Tried to read an invalid cache file. Cache may have been corrupted.";
        case 10: return "Runtime error";
        case 11: return "Unknown exception";
        default: return "Unknown error";
    }
}

std::string format_native_error(int err_code, DeviceKind device) {
    std::string message;
    if (err_code < 100000) {
        message = std::string(cpp_err_base(err_code)) + " (" + std::to_string(err_code) + ")";
    } else if (err_code == 100500) {
        message = "CUDA error: named symbol not found (500). pysiglib: This error may suggest your GPU's compute capability is currently not supported by pysiglib. Please contact the developer.";
    } else {
        message = "CUDA error (" + std::to_string(err_code - 100000) + ")";
    }

    const char* detail = nullptr;
    if (device == DeviceKind::CUDA && cuda_api().loaded && cuda_api().last_error_message) {
        detail = cuda_api().last_error_message();
    } else {
        detail = ::cpsig_last_error_message();
    }
    if (detail && detail[0] != '\0') {
        message += ": ";
        message += detail;
    }
    return message;
}

void throw_native_error(const char* fn_name, int err_code, DeviceKind device) {
    throw std::runtime_error(std::string("Error in ") + fn_name + ": " + format_native_error(err_code, device));
}

void warn_if_non_finite(const ArrayView& out_view, const char* message) {
    const size_t count = out_view.storage.size();
    if (count == 0) return;

    bool has_bad;
    if (out_view.device == DeviceKind::CPU) {
        nb::gil_scoped_release release;
        has_bad = dispatch_dtype(out_view.dtype, [&]<typename T>() {
            const T* p = out_view.cptr<T>();
            return std::any_of(p, p + count, [](T x) { return !std::isfinite(x); });
        });
    } else {
        auto checks = nb::module_::import_("pysiglib._core.param_checks");
        if (!nb::cast<bool>(checks.attr("should_check_cuda_warnings")(out_view.owner))) return;
        auto torch = nb::module_::import_("torch");
        auto bounds = torch.attr("stack")(torch.attr("aminmax")(out_view.owner));
        has_bad = !nb::cast<bool>(bounds.attr("isfinite")().attr("all")().attr("item")());
    }

    if (has_bad) {
        if (PyErr_WarnEx(PyExc_RuntimeWarning, message, 2) < 0) {
            throw nb::python_error();
        }
    }
}

// =========================================================================
// CUDA stream propagation guard
// =========================================================================

CudaStreamGuard::CudaStreamGuard(const nb::object& torch_device) {
    nb::object cuda = nb::module_::import_("torch").attr("cuda");
    auto stream = cuda.attr("current_stream")(torch_device);
    auto cur_stream = reinterpret_cast<void*>(nb::cast<uintptr_t>(stream.attr("cuda_stream")));
    dev_ctx = cuda.attr("device")(torch_device);
    dev_ctx.attr("__enter__")();

    auto& api = cuda_api();
    prev_stream = api.get_stream();
    if (cur_stream != prev_stream) {
        api.set_stream(cur_stream);
        changed_stream = true;
    }
}

CudaStreamGuard::~CudaStreamGuard() {
    if (changed_stream) cuda_api().set_stream(prev_stream);
    nb::error_scope scope;
    try {
        dev_ctx.attr("__exit__")(nb::none(), nb::none(), nb::none());
    } catch (nb::python_error& e) {
        e.discard_as_unraisable(dev_ctx);
    }
}

} // namespace pysiglib_nb
