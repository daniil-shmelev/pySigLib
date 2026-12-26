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

NB_MODULE(_pysiglib, m) {
    m.doc() = "Native nanobind bindings for pySigLib";

    m.def("init_cuda", &pysiglib_nb::init_cuda, nb::arg("lib_path"),
          "Dynamically load cusig shared library symbols for CUDA dispatch.");
    m.def("cuda_available", []() -> bool {
        return pysiglib_nb::cuda_api().loaded;
    });
    m.def("_cleanup", []() {
        pysiglib_nb::py_cache().clear();
    });

    pysiglib_nb::bind_signature(m);
    pysiglib_nb::bind_log_sig(m);
    pysiglib_nb::bind_branched(m);
    pysiglib_nb::bind_kernels(m);
}
