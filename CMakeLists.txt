cmake_minimum_required(VERSION 3.24)
project(pysiglib LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Global C++ toolchain requirements
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Error for old GNU toolchains.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
   CMAKE_CXX_COMPILER_VERSION VERSION_LESS 10)
    message(FATAL_ERROR
        "\n"
        "pysiglib requires GCC/G++ >= 10 for source builds.\n"
        "Detected: ${CMAKE_CXX_COMPILER} (${CMAKE_CXX_COMPILER_VERSION})\n"
        "\n"
        "Please use a newer compiler, for example:\n"
        "  CC=/usr/bin/gcc-10 CXX=/usr/bin/g++-10 uv pip install -e . --no-build-isolation --reinstall -v\n"
    )
endif()

include(CheckLanguage)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(PYSIGLIB_AVX  "Enable runtime CPU SIMD dispatch (SSE2/AVX2/NEON)"      ON)
if(DEFINED SKBUILD)
    set(_default_python_bindings ON)
else()
    set(_default_python_bindings OFF)
endif()
option(PYSIGLIB_PYTHON_BINDINGS "Build nanobind Python bindings" ${_default_python_bindings})
option(PYSIGLIB_JAX_FFI "Build JAX FFI support when headers are available" ON)
option(PYSIGLIB_BENCHMARKS "Build CodSpeed / Google Benchmark harness" OFF)
option(PYSIGLIB_TESTS "Build C++ unit tests (Google Test)" OFF)
option(PYSIGLIB_CUDA "Build CUDA plugin targets" OFF)
option(PYSIGLIB_TEST_APP "Build the legacy manual C++ test app (requires CUDA)" OFF)

if(PYSIGLIB_PYTHON_BINDINGS)
    find_package(Python 3.12 COMPONENTS Interpreter Development.Module OPTIONAL_COMPONENTS Development.SABIModule REQUIRED)
else()
    find_package(Python COMPONENTS Interpreter REQUIRED)
endif()
set(PYSIGLIB_CPSIG_PREBUILT_LIBRARY "" CACHE FILEPATH
    "Path to a prebuilt cpsig shared library")
set(PYSIGLIB_CPSIG_PREBUILT_IMPLIB "" CACHE FILEPATH
    "Path to the prebuilt cpsig import library on Windows")
set(PYSIGLIB_CPSIG_PREBUILT_TBB_LIBRARY "" CACHE FILEPATH
    "Path to the TBB shared library used by a prebuilt cpsig library")
set(PYSIGLIB_CPSIG_PREBUILT_TBB_IMPLIB "" CACHE FILEPATH
    "Path to the prebuilt TBB import library on Windows")

# Static CRT (/MT) on MSVC, to match the original B2 build.
if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/EHsc>")
endif()

find_package(Threads REQUIRED)

# ---------------------------------------------------------------------------
# CPU SIMD configuration
# ---------------------------------------------------------------------------
set(_enable_vec ${PYSIGLIB_AVX})
set(JAXLIB_FOUND FALSE)
set(JAXLIB_INCLUDE_DIR "")
set(JAXLIB_PROBE_LOG "")

# ---------------------------------------------------------------------------
# JAX FFI detection (optional). Probe the Python env for jaxlib's XLA FFI
# headers; enable the JAX FFI subproject if found. Probe logic lives in
# cmake/FindJaxlib.cmake so the plugins/cuda build can reuse it.
# ---------------------------------------------------------------------------
if(PYSIGLIB_JAX_FFI)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/FindJaxlib.cmake)
endif()

if(PYSIGLIB_PYTHON_BINDINGS)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE nanobind_ROOT
        RESULT_VARIABLE _nanobind_rc
    )
    if(NOT _nanobind_rc EQUAL 0)
        message(FATAL_ERROR
            "nanobind not found in ${Python_EXECUTABLE}. "
            "Install it with `pip install nanobind` or pass -DPYSIGLIB_PYTHON_BINDINGS=OFF.")
    endif()
    find_package(nanobind CONFIG REQUIRED)
endif()

message(STATUS "")
message(STATUS "  ---- pysiglib build summary ----")
message(STATUS "  System        : ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}")
message(STATUS "  Generator     : ${CMAKE_GENERATOR}")
message(STATUS "  CXX compiler  : ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
if(CMAKE_CONFIGURATION_TYPES)
    message(STATUS "  Build configs : ${CMAKE_CONFIGURATION_TYPES}")
else()
    message(STATUS "  Build type    : ${CMAKE_BUILD_TYPE}")
endif()
message(STATUS "  CUDA          : extracted to pysiglib-cuda plugin (install via pip install pysiglib[cuda])")
message(STATUS "  CUDA targets  : ${PYSIGLIB_CUDA}")
message(STATUS "  JAX FFI opt   : ${PYSIGLIB_JAX_FFI}")
message(STATUS "  JAX FFI       : ${JAXLIB_FOUND}")
if(JAXLIB_FOUND)
    message(STATUS "  JAX include   : ${JAXLIB_INCLUDE_DIR}")
endif()
if(PYSIGLIB_JAX_FFI AND JAXLIB_PROBE_LOG)
    message(STATUS "  JAX probe log :")
    # Print each line of the probe log as a separate STATUS message
    string(REPLACE "\n" ";" _jax_log_lines "${JAXLIB_PROBE_LOG}")
    foreach(_line IN LISTS _jax_log_lines)
        message(STATUS "  ${_line}")
    endforeach()
endif()
message(STATUS "  CPU SIMD      : ${PYSIGLIB_AVX}")
message(STATUS "  Python binds  : ${PYSIGLIB_PYTHON_BINDINGS}")
message(STATUS "  --------------------------------")
message(STATUS "")

# ---------------------------------------------------------------------------
# Generate _config.py  (consumed by pysiglib.load_siglib at runtime)
# ---------------------------------------------------------------------------
if(_enable_vec)
    set(_vec_py "True")
else()
    set(_vec_py "False")
endif()
if(JAXLIB_FOUND)
    set(_jax_py "True")
else()
    set(_jax_py "False")
endif()

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/_config.py"
"# This file is automatically generated by CMake and should not be edited.\n\
# It contains information about how the package was built.\n\
SYSTEM = '${CMAKE_SYSTEM_NAME}'\n\
BUILT_WITH_JAX_FFI = ${_jax_py}\n\
BUILT_WITH_AVX = ${_vec_py}\n\
CXX_COMPILER = '${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}'\n\
CMAKE_GENERATOR = '${CMAKE_GENERATOR}'\n")

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/_config.py" DESTINATION pysiglib)

# ---------------------------------------------------------------------------
# Sub-projects
# ---------------------------------------------------------------------------
if(PYSIGLIB_CPSIG_PREBUILT_LIBRARY)
    if(NOT EXISTS "${PYSIGLIB_CPSIG_PREBUILT_LIBRARY}")
        message(FATAL_ERROR
            "Prebuilt cpsig library not found: ${PYSIGLIB_CPSIG_PREBUILT_LIBRARY}")
    endif()
    if(NOT EXISTS "${PYSIGLIB_CPSIG_PREBUILT_TBB_LIBRARY}")
        message(FATAL_ERROR
            "Prebuilt TBB shared library not found: ${PYSIGLIB_CPSIG_PREBUILT_TBB_LIBRARY}")
    endif()
    add_library(pysiglib_prebuilt_tbb SHARED IMPORTED GLOBAL)
    set_target_properties(pysiglib_prebuilt_tbb PROPERTIES
        IMPORTED_LOCATION "${PYSIGLIB_CPSIG_PREBUILT_TBB_LIBRARY}"
    )
    if(WIN32)
        if(NOT EXISTS "${PYSIGLIB_CPSIG_PREBUILT_IMPLIB}")
            message(FATAL_ERROR
                "Prebuilt cpsig import library not found: ${PYSIGLIB_CPSIG_PREBUILT_IMPLIB}")
        endif()
        if(NOT EXISTS "${PYSIGLIB_CPSIG_PREBUILT_TBB_IMPLIB}")
            message(FATAL_ERROR
                "Prebuilt TBB import library not found: ${PYSIGLIB_CPSIG_PREBUILT_TBB_IMPLIB}")
        endif()
        set_target_properties(pysiglib_prebuilt_tbb PROPERTIES
            IMPORTED_IMPLIB "${PYSIGLIB_CPSIG_PREBUILT_TBB_IMPLIB}"
        )
    endif()
    add_library(cpsig SHARED IMPORTED GLOBAL)
    set_target_properties(cpsig PROPERTIES
        IMPORTED_LOCATION "${PYSIGLIB_CPSIG_PREBUILT_LIBRARY}"
        INTERFACE_LINK_LIBRARIES pysiglib_prebuilt_tbb
    )
    if(WIN32)
        set_target_properties(cpsig PROPERTIES
            IMPORTED_IMPLIB "${PYSIGLIB_CPSIG_PREBUILT_IMPLIB}"
        )
    endif()
    add_subdirectory(siglib/shared/preparation)
else()
    add_subdirectory(siglib/cpsig)
endif()

if(PYSIGLIB_PYTHON_BINDINGS)
    add_subdirectory(siglib/py_bindings)
endif()

if(JAXLIB_FOUND)
    add_subdirectory(siglib/jax_ffi)
endif()

if(PYSIGLIB_CUDA)
    add_subdirectory(plugins/cuda)
elseif(PYSIGLIB_TEST_APP)
    message(FATAL_ERROR "PYSIGLIB_TEST_APP requires PYSIGLIB_CUDA=ON")
endif()

if(PYSIGLIB_TEST_APP)
    add_subdirectory(siglib/test_app)
endif()

if(PYSIGLIB_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

if(PYSIGLIB_TESTS)
    enable_testing()
    add_subdirectory(siglib/cpsig_unit_testing)
endif()

set(_pysiglib_cpp_solution_targets)
if(NOT PYSIGLIB_CPSIG_PREBUILT_LIBRARY)
    list(APPEND _pysiglib_cpp_solution_targets cpsig)
endif()
if(PYSIGLIB_CUDA AND TARGET cusig)
    list(APPEND _pysiglib_cpp_solution_targets cusig)
endif()
if(PYSIGLIB_TESTS AND TARGET cpsig_tests)
    list(APPEND _pysiglib_cpp_solution_targets cpsig_tests)
endif()
if(PYSIGLIB_TESTS AND TARGET cusig_tests)
    list(APPEND _pysiglib_cpp_solution_targets cusig_tests)
endif()
if(PYSIGLIB_TEST_APP AND TARGET test_app)
    list(APPEND _pysiglib_cpp_solution_targets test_app)
endif()

add_custom_target(pysiglib_cpp_solution ALL
    DEPENDS ${_pysiglib_cpp_solution_targets}
)
