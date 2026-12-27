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

#include <cctype>
#include <cstring>
#include <sstream>

#if defined(_WIN32)
    #define NOMINMAX
    #define WIN32_LEAN_AND_MEAN
    #include <windows.h>
#else
    #include <dlfcn.h>
#endif

namespace pysiglib_nb {

// =========================================================================
// SmallShape helpers
// =========================================================================

std::string SmallShape::to_string() const {
    std::ostringstream oss;
    const int64_t* ptr = data();
    oss << "(";
    for (int i = 0; i < ndim; ++i) {
        if (i > 0) oss << ", ";
        oss << ptr[static_cast<size_t>(i)];
    }
    if (ndim == 1) oss << ",";
    oss << ")";
    return oss.str();
}

nb::tuple SmallShape::to_tuple() const {
    PyObject* tup = PyTuple_New(static_cast<Py_ssize_t>(ndim));
    if (!tup) throw nb::python_error();
    const int64_t* ptr = data();
    for (int i = 0; i < ndim; ++i) {
        PyObject* item = PyLong_FromLongLong(static_cast<long long>(ptr[static_cast<size_t>(i)]));
        if (!item) {
            Py_DECREF(tup);
            throw nb::python_error();
        }
        PyTuple_SetItem(tup, static_cast<Py_ssize_t>(i), item);
    }
    return nb::steal<nb::tuple>(tup);
}

// =========================================================================
// PyCache
// =========================================================================

static PyObject* intern_str(const char* s) {
    PyObject* o = PyUnicode_FromString(s);
    if (!o) throw nb::python_error();
    return o;
}

static PyObject* get_attr_new(PyObject* obj, const char* name) {
    PyObject* a = PyObject_GetAttrString(obj, name);
    if (!a) throw nb::python_error();
    return a;
}

void PyCache::ensure_initialized() {
    if (initialized) return;

    np_module = PyImport_ImportModule("numpy");
    if (!np_module) throw nb::python_error();
    np_ndarray_type = get_attr_new(np_module, "ndarray");
    np_array_fn = get_attr_new(np_module, "array");
    np_empty_fn = get_attr_new(np_module, "empty");
    np_zeros_fn = get_attr_new(np_module, "zeros");
    np_float32 = get_attr_new(np_module, "float32");
    np_float64 = get_attr_new(np_module, "float64");

    torch_module = PyImport_ImportModule("torch");
    if (!torch_module) throw nb::python_error();
    torch_tensor_type = get_attr_new(torch_module, "Tensor");
    torch_empty_fn = get_attr_new(torch_module, "empty");
    torch_zeros_fn = get_attr_new(torch_module, "zeros");
    torch_float32 = get_attr_new(torch_module, "float32");
    torch_float64 = get_attr_new(torch_module, "float64");
    torch_aminmax_fn = get_attr_new(torch_module, "aminmax");
    torch_stack_fn = get_attr_new(torch_module, "stack");

    PyObject* cuda_mod = get_attr_new(torch_module, "cuda");
    torch_cuda_device = get_attr_new(cuda_mod, "device");
    torch_cuda_current_stream = get_attr_new(cuda_mod, "current_stream");
    torch_cuda_is_capturing = get_attr_new(cuda_mod, "is_current_stream_capturing");
    Py_DECREF(cuda_mod);

    PyObject* os_mod = PyImport_ImportModule("os");
    if (!os_mod) throw nb::python_error();
    PyObject* os_env = get_attr_new(os_mod, "environ");
    os_environ_get = get_attr_new(os_env, "get");
    Py_DECREF(os_env);
    Py_DECREF(os_mod);
    str_cuda_check_finite = intern_str("PYSIGLIB_CUDA_CHECK_FINITE");

    attr_dtype = intern_str("dtype");
    attr_shape = intern_str("shape");
    attr_device = intern_str("device");
    attr_type = intern_str("type");
    attr_is_contiguous = intern_str("is_contiguous");
    attr_contiguous = intern_str("contiguous");
    attr_data_ptr = intern_str("data_ptr");
    attr_cuda_stream = intern_str("cuda_stream");
    attr_enter = intern_str("__enter__");
    attr_exit = intern_str("__exit__");
    attr_tolist = intern_str("tolist");

    initialized = true;
}

void PyCache::clear() noexcept {
    if (!initialized) return;
    if (Py_IsInitialized()) {
        Py_CLEAR(np_module);
        Py_CLEAR(np_ndarray_type);
        Py_CLEAR(np_array_fn);
        Py_CLEAR(np_empty_fn);
        Py_CLEAR(np_zeros_fn);
        Py_CLEAR(np_float32);
        Py_CLEAR(np_float64);

        Py_CLEAR(torch_module);
        Py_CLEAR(torch_tensor_type);
        Py_CLEAR(torch_empty_fn);
        Py_CLEAR(torch_zeros_fn);
        Py_CLEAR(torch_float32);
        Py_CLEAR(torch_float64);
        Py_CLEAR(torch_aminmax_fn);
        Py_CLEAR(torch_stack_fn);
        Py_CLEAR(torch_cuda_device);
        Py_CLEAR(torch_cuda_current_stream);
        Py_CLEAR(torch_cuda_is_capturing);
        Py_CLEAR(os_environ_get);
        Py_CLEAR(str_cuda_check_finite);

        Py_CLEAR(attr_dtype);
        Py_CLEAR(attr_shape);
        Py_CLEAR(attr_device);
        Py_CLEAR(attr_type);
        Py_CLEAR(attr_is_contiguous);
        Py_CLEAR(attr_contiguous);
        Py_CLEAR(attr_data_ptr);
        Py_CLEAR(attr_cuda_stream);
        Py_CLEAR(attr_enter);
        Py_CLEAR(attr_exit);
        Py_CLEAR(attr_tolist);
    }
    initialized = false;
}

PyCache& py_cache() {
    static PyCache instance;
    instance.ensure_initialized();
    return instance;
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
// Array extraction (NumPy via Limited API Py_buffer, Torch via fast attrs)
// =========================================================================

static std::string py_str(PyObject* obj) {
    nb::object s = nb::str(nb::handle(obj));
    return nb::cast<std::string>(s);
}

static bool is_instance_fast(PyObject* obj, PyObject* type_obj) {
    if (reinterpret_cast<PyObject*>(Py_TYPE(obj)) == type_obj) return true;
    int rc = PyObject_IsInstance(obj, type_obj);
    if (rc < 0) throw nb::python_error();
    return rc == 1;
}

static void check_cuda_available_for_device(const std::string& dev_type) {
    if (dev_type == "cpu") return;
    if (dev_type != "cuda") {
        throw nb::value_error(
            ("Unsupported torch device '" + dev_type + "'. pySigLib only supports 'cpu' and 'cuda' tensors.").c_str());
    }
    if (!cuda_api().loaded) {
        throw std::runtime_error(
            "pySigLib was built without CUDA support but received a GPU tensor. "
            "Either move your tensor to CPU with .cpu(), or install CUDA support "
            "with `pip install pysiglib[cuda]`.");
    }
}

static SmallShape read_shape_tuple(PyObject* shape_obj) {
    SmallShape s;
    Py_ssize_t n = PySequence_Size(shape_obj);
    if (n < 0) throw nb::python_error();
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PySequence_GetItem(shape_obj, i);
        if (!item) throw nb::python_error();
        long long v = PyLong_AsLongLong(item);
        Py_DECREF(item);
        if (v == -1 && PyErr_Occurred()) throw nb::python_error();
        s.push(static_cast<int64_t>(v));
    }
    return s;
}

static bool parse_numpy_format(const char* fmt, DType& out_dtype) {
    if (!fmt) return false;
    if (std::strcmp(fmt, "f") == 0 || std::strcmp(fmt, "=f") == 0 || std::strcmp(fmt, "<f") == 0) {
        out_dtype = DType::F32;
        return true;
    }
    if (std::strcmp(fmt, "d") == 0 || std::strcmp(fmt, "=d") == 0 || std::strcmp(fmt, "<d") == 0) {
        out_dtype = DType::F64;
        return true;
    }
    return false;
}

ArrayView extract_array(nb::handle obj, const char* param_name) {
    auto& c = py_cache();
    PyObject* raw = obj.ptr();

    if (is_instance_fast(raw, c.torch_tensor_type)) {
        ArrayView view;
        view.kind = ArrayKind::Torch;

        nb::object dt_obj = nb::steal(PyObject_GetAttr(raw, c.attr_dtype));
        if (!dt_obj.is_valid()) throw nb::python_error();
        if (dt_obj.ptr() == c.torch_float32) {
            view.dtype = DType::F32;
        } else if (dt_obj.ptr() == c.torch_float64) {
            view.dtype = DType::F64;
        } else {
            throw nb::type_error((std::string(param_name) + ".dtype must be float or double, got " + py_str(dt_obj.ptr()) + " instead").c_str());
        }

        nb::object dev_obj = nb::steal(PyObject_GetAttr(raw, c.attr_device));
        if (!dev_obj.is_valid()) throw nb::python_error();
        nb::object dev_type_obj = nb::steal(PyObject_GetAttr(dev_obj.ptr(), c.attr_type));
        if (!dev_type_obj.is_valid()) throw nb::python_error();
        std::string dev_type = nb::cast<std::string>(dev_type_obj);
        check_cuda_available_for_device(dev_type);

        view.device = (dev_type == "cuda") ? DeviceKind::CUDA : DeviceKind::CPU;
        view.torch_device = std::move(dev_obj);

        nb::object is_contig_fn = nb::steal(PyObject_GetAttr(raw, c.attr_is_contiguous));
        if (!is_contig_fn.is_valid()) throw nb::python_error();
        nb::object is_contig_res = nb::steal(PyObject_CallObject(is_contig_fn.ptr(), nullptr));
        if (!is_contig_res.is_valid()) throw nb::python_error();

        if (is_contig_res.ptr() == Py_True) {
            view.owner = nb::borrow(obj);
        } else {
            nb::object contig_fn = nb::steal(PyObject_GetAttr(raw, c.attr_contiguous));
            if (!contig_fn.is_valid()) throw nb::python_error();
            nb::object contig_arr = nb::steal(PyObject_CallObject(contig_fn.ptr(), nullptr));
            if (!contig_arr.is_valid()) throw nb::python_error();
            view.owner = std::move(contig_arr);
        }

        nb::object shape_obj = nb::steal(PyObject_GetAttr(view.owner.ptr(), c.attr_shape));
        if (!shape_obj.is_valid()) throw nb::python_error();
        view.shape = read_shape_tuple(shape_obj.ptr());
        view.numel = view.shape.product();

        nb::object dptr_fn = nb::steal(PyObject_GetAttr(view.owner.ptr(), c.attr_data_ptr));
        if (!dptr_fn.is_valid()) throw nb::python_error();
        nb::object dptr_val = nb::steal(PyObject_CallObject(dptr_fn.ptr(), nullptr));
        if (!dptr_val.is_valid()) throw nb::python_error();
        unsigned long long ptr_u64 = PyLong_AsUnsignedLongLong(dptr_val.ptr());
        if (ptr_u64 == static_cast<unsigned long long>(-1) && PyErr_Occurred()) throw nb::python_error();
        view.data = reinterpret_cast<void*>(static_cast<uintptr_t>(ptr_u64));
        return view;
    }

    if (is_instance_fast(raw, c.np_ndarray_type)) {
        ArrayView view;
        view.kind = ArrayKind::NumPy;
        view.device = DeviceKind::CPU;

        if (PyObject_GetBuffer(raw, &view.pybuf, PyBUF_ND | PyBUF_STRIDES | PyBUF_FORMAT) != 0) {
            throw nb::python_error();
        }
        view.has_pybuf = true;

        if (!parse_numpy_format(view.pybuf.format, view.dtype)) {
            view.release();
            nb::object dt_obj = nb::steal(PyObject_GetAttr(raw, c.attr_dtype));
            std::string dt_str = dt_obj.is_valid() ? py_str(dt_obj.ptr()) : "unknown";
            throw nb::type_error((std::string(param_name) + ".dtype must be float or double, got " + dt_str + " instead").c_str());
        }

        const size_t align = (view.dtype == DType::F32) ? alignof(float) : alignof(double);
        const bool c_contig = PyBuffer_IsContiguous(&view.pybuf, 'C') != 0;
        const bool aligned = (view.pybuf.buf == nullptr) ||
            ((reinterpret_cast<uintptr_t>(view.pybuf.buf) % align) == 0);

        if (c_contig && aligned) {
            view.owner = nb::borrow(obj);
        } else {
            view.release();
            nb::dict kw;
            kw["order"] = "C";
            kw["copy"] = true;
            nb::object copied = nb::handle(c.np_array_fn)(obj, **kw);
            if (PyObject_GetBuffer(copied.ptr(), &view.pybuf, PyBUF_ND | PyBUF_STRIDES | PyBUF_FORMAT) != 0) {
                throw nb::python_error();
            }
            view.has_pybuf = true;
            view.owner = std::move(copied);
        }

        for (int i = 0; i < view.pybuf.ndim; ++i) {
            view.shape.push(static_cast<int64_t>(view.pybuf.shape[i]));
        }
        view.numel = view.shape.product();
        view.data = view.pybuf.buf;
        return view;
    }

    nb::object type_name = nb::getattr(nb::handle(reinterpret_cast<PyObject*>(Py_TYPE(raw))), "__name__", nb::str("UNKNOWN"));
    throw nb::type_error((std::string(param_name) + " must be of type ndarray or Tensor, got " + nb::cast<std::string>(type_name) + " instead").c_str());
}

PathView extract_path(nb::handle obj, bool time_aug, bool lead_lag, double end_time, const char* param_name) {
    PathView pv;
    pv.arr = extract_array(obj, param_name);
    pv.time_aug = time_aug;
    pv.lead_lag = lead_lag;
    pv.end_time = end_time;

    if (pv.arr.shape.ndim < 2) {
        throw nb::value_error((std::string(param_name) + " must have at least rank 2, got rank " + std::to_string(pv.arr.shape.ndim) + ".").c_str());
    }

    pv.batch_shape = pv.arr.shape.leading(2);
    pv.batch_size = pv.batch_shape.product();
    pv.data_length = static_cast<uint64_t>(pv.arr.shape.back(2));
    pv.data_dimension = static_cast<uint64_t>(pv.arr.shape.back(1));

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

static nb::object slice_drop_first_last_axis(nb::handle obj) {
    nb::tuple idx = nb::make_tuple(nb::ellipsis(), nb::slice(nb::int_(1), nb::none(), nb::none()));
    PyObject* sliced = PyObject_GetItem(obj.ptr(), idx.ptr());
    if (!sliced) throw nb::python_error();
    return nb::steal(sliced);
}

SigView extract_sig(nb::handle obj, uint64_t expected_len, const char* param_name, bool allow_scalar_strip) {
    auto& c = py_cache();
    PyObject* raw = obj.ptr();

    // Check type & rank before slicing so errors match SigInputHandler order.
    if (!is_instance_fast(raw, c.torch_tensor_type) && !is_instance_fast(raw, c.np_ndarray_type)) {
        nb::object type_name = nb::getattr(nb::handle(reinterpret_cast<PyObject*>(Py_TYPE(raw))), "__name__", nb::str("UNKNOWN"));
        throw nb::type_error((std::string(param_name) + " must be of type ndarray or Tensor, got " + nb::cast<std::string>(type_name) + " instead").c_str());
    }

    nb::object shape_obj = nb::steal(PyObject_GetAttr(raw, c.attr_shape));
    if (!shape_obj.is_valid()) throw nb::python_error();
    SmallShape raw_shape = read_shape_tuple(shape_obj.ptr());
    if (raw_shape.ndim < 1) {
        throw nb::value_error((std::string(param_name) + " must have at least rank 1, got rank 0.").c_str());
    }

    nb::object target = nb::borrow(obj);
    uint64_t last_len = static_cast<uint64_t>(raw_shape.back(1));
    if (allow_scalar_strip && last_len == expected_len + 1) {
        target = slice_drop_first_last_axis(obj);
        last_len = expected_len;
    }
    if (last_len != expected_len) {
        throw nb::value_error((std::string(param_name) + " is of incorrect length. Expected " +
            std::to_string(expected_len) + ", got " + std::to_string(last_len)).c_str());
    }

    SigView sv;
    sv.arr = extract_array(target, param_name);
    sv.batch_shape = sv.arr.shape.leading(1);
    sv.batch_size = sv.batch_shape.product();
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

    cv.arr = extract_array(corr_obj, "correction");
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
    if (cv.arr.numel == 0) {
        return cv;
    }
    if (path_data.lead_lag) {
        throw nb::value_error("correction cannot be used with lead_lag=True");
    }
    if (cv.arr.shape.ndim == 0) {
        throw nb::value_error(
            "correction shape must be (C,), (path.shape[-2] - 1, C), or "
            "path.shape[:-2] + (path.shape[-2] - 1, C)");
    }

    uint64_t segments = (path_data.data_length > 0) ? (path_data.data_length - 1) : 0;
    if (cv.arr.shape.ndim == 1) {
        cv.length = static_cast<uint64_t>(cv.arr.shape[0]);
        cv.batch_stride = 0;
        cv.segment_stride = 0;
    } else if (cv.arr.shape.ndim == 2 && static_cast<uint64_t>(cv.arr.shape[0]) == segments) {
        cv.length = static_cast<uint64_t>(cv.arr.shape[1]);
        cv.batch_stride = 0;
        cv.segment_stride = cv.length;
    } else {
        SmallShape expected = path_data.batch_shape;
        expected.push(static_cast<int64_t>(segments));
        expected.push(cv.arr.shape.back(1));
        if (cv.arr.shape != expected) {
            throw nb::value_error((
                "correction shape must be (C,), (path.shape[-2] - 1, C), or " +
                expected.to_string() + " for path shape " + path_data.arr.shape.to_string()).c_str());
        }
        cv.length = static_cast<uint64_t>(cv.arr.shape.back(1));
        cv.batch_stride = segments * cv.length;
        cv.segment_stride = cv.length;
    }

    infer_correction_degree(path_data.data_dimension, degree, cv.length);
    cv.has_data = true;
    return cv;
}

static uint64_t get_trailing_dim(nb::handle obj, const char* param_name) {
    auto& c = py_cache();
    PyObject* raw = obj.ptr();
    if (!is_instance_fast(raw, c.torch_tensor_type) && !is_instance_fast(raw, c.np_ndarray_type)) {
        nb::object type_name = nb::getattr(nb::handle(reinterpret_cast<PyObject*>(Py_TYPE(raw))), "__name__", nb::str("UNKNOWN"));
        throw nb::type_error((std::string(param_name) + " must be of type ndarray or Tensor, got " + nb::cast<std::string>(type_name) + " instead").c_str());
    }
    nb::object shape_obj = nb::steal(PyObject_GetAttr(raw, c.attr_shape));
    if (!shape_obj.is_valid()) throw nb::python_error();
    SmallShape s = read_shape_tuple(shape_obj.ptr());
    if (s.ndim < 1) {
        throw nb::value_error((std::string(param_name) + " must have at least rank 1, got rank 0.").c_str());
    }
    return static_cast<uint64_t>(s.back(1));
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
    const SmallShape& lhs_batch,
    const SmallShape& rhs_batch,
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

ArrayView alloc_output_kind(
    ArrayKind kind,
    DType dtype,
    const nb::object& torch_device,
    const SmallShape& full_shape,
    bool zero
) {
    auto& c = py_cache();
    ArrayView out;
    out.kind = kind;
    out.dtype = dtype;
    out.shape = full_shape;
    out.numel = full_shape.product();

    nb::tuple shape_tup = full_shape.to_tuple();

    if (kind == ArrayKind::NumPy) {
        out.device = DeviceKind::CPU;
        nb::dict kw;
        kw["dtype"] = nb::handle(dtype == DType::F32 ? c.np_float32 : c.np_float64);
        PyObject* fn = zero ? c.np_zeros_fn : c.np_empty_fn;
        out.owner = nb::handle(fn)(shape_tup, **kw);
        if (PyObject_GetBuffer(out.owner.ptr(), &out.pybuf, PyBUF_ND | PyBUF_STRIDES | PyBUF_FORMAT) != 0) {
            throw nb::python_error();
        }
        out.has_pybuf = true;
        out.data = out.pybuf.buf;
    } else {
        nb::dict kw;
        kw["dtype"] = nb::handle(dtype == DType::F32 ? c.torch_float32 : c.torch_float64);
        if (torch_device.is_valid() && !torch_device.is_none()) {
            kw["device"] = torch_device;
            out.torch_device = torch_device;
        } else {
            kw["device"] = "cpu";
        }
        PyObject* fn = zero ? c.torch_zeros_fn : c.torch_empty_fn;
        out.owner = nb::handle(fn)(shape_tup, **kw);
        if (!out.torch_device.is_valid() || out.torch_device.is_none()) {
            out.torch_device = nb::steal(PyObject_GetAttr(out.owner.ptr(), c.attr_device));
        }
        nb::object dev_type_obj = nb::steal(PyObject_GetAttr(out.torch_device.ptr(), c.attr_type));
        std::string dev_type = nb::cast<std::string>(dev_type_obj);
        out.device = (dev_type == "cuda") ? DeviceKind::CUDA : DeviceKind::CPU;

        nb::object dptr_fn = nb::steal(PyObject_GetAttr(out.owner.ptr(), c.attr_data_ptr));
        nb::object dptr_val = nb::steal(PyObject_CallObject(dptr_fn.ptr(), nullptr));
        unsigned long long ptr_u64 = PyLong_AsUnsignedLongLong(dptr_val.ptr());
        if (ptr_u64 == static_cast<unsigned long long>(-1) && PyErr_Occurred()) throw nb::python_error();
        out.data = reinterpret_cast<void*>(static_cast<uintptr_t>(ptr_u64));
    }

    return out;
}

ArrayView alloc_output(const ArrayView& tmpl, const SmallShape& full_shape, bool zero) {
    return alloc_output_kind(tmpl.kind, tmpl.dtype, tmpl.torch_device, full_shape, zero);
}

// =========================================================================
// Method parsers
// =========================================================================

std::pair<int, uint64_t> parse_sig_method(nb::handle method_obj, nb::handle ps_split_obj, uint64_t degree) {
    if (!PyUnicode_Check(method_obj.ptr())) {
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
    if (PyBool_Check(ps_split_obj.ptr())) {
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
    if (!PyUnicode_Check(method_obj.ptr())) {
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

static bool should_check_cuda_warnings_cpp() {
    auto& c = py_cache();
    nb::object val = nb::handle(c.os_environ_get)(nb::handle(c.str_cuda_check_finite));
    if (!val.is_valid() || val.is_none()) return false;
    std::string s = nb::cast<std::string>(val);
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) ++start;
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    std::string trimmed = s.substr(start, end - start);
    for (char& ch : trimmed) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (trimmed != "1" && trimmed != "true" && trimmed != "yes" && trimmed != "on") {
        return false;
    }
    nb::object capturing = nb::steal(PyObject_CallObject(c.torch_cuda_is_capturing, nullptr));
    if (!capturing.is_valid()) throw nb::python_error();
    return !nb::cast<bool>(capturing);
}

void warn_if_non_finite(const ArrayView& out_view, const char* message) {
    if (out_view.numel == 0) return;

    bool has_bad = false;
    if (out_view.device == DeviceKind::CPU) {
        nb::gil_scoped_release release;
        if (out_view.dtype == DType::F32) {
            const float* p = out_view.cptr<float>();
            for (uint64_t i = 0; i < out_view.numel; ++i) {
                if (!std::isfinite(p[i])) {
                    has_bad = true;
                    break;
                }
            }
        } else {
            const double* p = out_view.cptr<double>();
            for (uint64_t i = 0; i < out_view.numel; ++i) {
                if (!std::isfinite(p[i])) {
                    has_bad = true;
                    break;
                }
            }
        }
    } else {
        if (!should_check_cuda_warnings_cpp()) return;
        auto& c = py_cache();
        nb::object mm = nb::handle(c.torch_aminmax_fn)(out_view.owner);
        nb::object stacked = nb::handle(c.torch_stack_fn)(mm);
        nb::object tolist_fn = nb::steal(PyObject_GetAttr(stacked.ptr(), c.attr_tolist));
        nb::object bounds = nb::steal(PyObject_CallObject(tolist_fn.ptr(), nullptr));
        Py_ssize_t n = PySequence_Size(bounds.ptr());
        for (Py_ssize_t i = 0; i < n; ++i) {
            nb::object v = nb::steal(PySequence_GetItem(bounds.ptr(), i));
            double dv = nb::cast<double>(v);
            if (!std::isfinite(dv)) {
                has_bad = true;
                break;
            }
        }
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
    auto& c = py_cache();
    dev_ctx = nb::handle(c.torch_cuda_device)(torch_device);
    nb::object enter_fn = nb::steal(PyObject_GetAttr(dev_ctx.ptr(), c.attr_enter));
    if (!enter_fn.is_valid()) throw nb::python_error();
    nb::steal(PyObject_CallObject(enter_fn.ptr(), nullptr));
    if (PyErr_Occurred()) throw nb::python_error();
    entered = true;

    nb::object cur_stream_obj = nb::handle(c.torch_cuda_current_stream)(torch_device);
    nb::object stream_id_obj = nb::steal(PyObject_GetAttr(cur_stream_obj.ptr(), c.attr_cuda_stream));
    if (!stream_id_obj.is_valid()) throw nb::python_error();
    unsigned long long stream_u64 = PyLong_AsUnsignedLongLong(stream_id_obj.ptr());
    if (stream_u64 == static_cast<unsigned long long>(-1) && PyErr_Occurred()) throw nb::python_error();
    void* cur_stream = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_u64));

    auto& api = cuda_api();
    prev_stream = api.get_stream();
    if (cur_stream != prev_stream) {
        api.set_stream(cur_stream);
        changed_stream = true;
    }
}

CudaStreamGuard::~CudaStreamGuard() {
    if (changed_stream) {
        cuda_api().set_stream(prev_stream);
    }
    if (entered) {
        auto& c = py_cache();
        PyObject *etype = nullptr, *eval = nullptr, *etb = nullptr;
        PyErr_Fetch(&etype, &eval, &etb);
        PyObject* exit_fn = PyObject_GetAttr(dev_ctx.ptr(), c.attr_exit);
        if (exit_fn) {
            PyObject* res = PyObject_CallFunctionObjArgs(exit_fn, Py_None, Py_None, Py_None, nullptr);
            Py_XDECREF(res);
            Py_DECREF(exit_fn);
        }
        PyErr_Clear();
        if (etype || eval || etb) {
            PyErr_Restore(etype, eval, etb);
        }
    }
}

} // namespace pysiglib_nb
