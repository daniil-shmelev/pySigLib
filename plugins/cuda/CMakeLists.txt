cmake_minimum_required(VERSION 3.24)
project(pysiglib_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
   CMAKE_CXX_COMPILER_VERSION VERSION_LESS 10)
    message(FATAL_ERROR
        "pysiglib-cuda requires GCC/G++ >= 10. Detected: "
        "${CMAKE_CXX_COMPILER} (${CMAKE_CXX_COMPILER_VERSION})")
endif()

if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/EHsc>")
endif()

find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)

get_filename_component(PYSIGLIB_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

set(PYSIGLIB_CUDA_ARCH "native" CACHE STRING
    "CUDA architectures (native, all, all-major, or semicolon-separated list)")
option(PYSIGLIB_TESTS "Build CUDA C++ unit tests (Google Test)" OFF)
option(PYSIGLIB_JAX_FFI "Build CUDA JAX FFI support when headers are available" ON)

if(PYSIGLIB_JAX_FFI AND NOT JAX_INCLUDE_DIR)
    find_package(Python COMPONENTS Interpreter REQUIRED)
endif()
set(PYSIGLIB_CUSIG_PREBUILT_LIBRARY "" CACHE FILEPATH
    "Path to a prebuilt cusig shared library")
set(PYSIGLIB_CUSIG_PREBUILT_IMPLIB "" CACHE FILEPATH
    "Path to the prebuilt cusig import library on Windows")

set(CUSIG_INSTALL_DESTINATION "pysiglib_cuda" CACHE INTERNAL "")

if(PYSIGLIB_CUSIG_PREBUILT_LIBRARY)
    if(NOT EXISTS "${PYSIGLIB_CUSIG_PREBUILT_LIBRARY}")
        message(FATAL_ERROR
            "Prebuilt cusig library not found: ${PYSIGLIB_CUSIG_PREBUILT_LIBRARY}")
    endif()
    add_library(cusig SHARED IMPORTED GLOBAL)
    set_target_properties(cusig PROPERTIES
        IMPORTED_LOCATION "${PYSIGLIB_CUSIG_PREBUILT_LIBRARY}"
    )
    if(WIN32)
        if(NOT EXISTS "${PYSIGLIB_CUSIG_PREBUILT_IMPLIB}")
            message(FATAL_ERROR
                "Prebuilt cusig import library not found: ${PYSIGLIB_CUSIG_PREBUILT_IMPLIB}")
        endif()
        set_target_properties(cusig PROPERTIES
            IMPORTED_IMPLIB "${PYSIGLIB_CUSIG_PREBUILT_IMPLIB}"
        )
    endif()
    install(FILES "${PYSIGLIB_CUSIG_PREBUILT_LIBRARY}"
        DESTINATION ${CUSIG_INSTALL_DESTINATION})
else()
    # Binary dir override is required because siglib/cusig is outside this project.
    add_subdirectory(
        "${PYSIGLIB_REPO_ROOT}/siglib/cusig"
        "${CMAKE_BINARY_DIR}/cusig_build"
    )
endif()

if(PYSIGLIB_TESTS)
    enable_testing()
    add_subdirectory(
        "${PYSIGLIB_REPO_ROOT}/siglib/cusig_unit_testing"
        "${CMAKE_BINARY_DIR}/cusig_unit_testing"
    )
endif()

# ---------------------------------------------------------------------------
# JAX FFI CUDA library. Built from the shared JAX sources with only
# PYSIGLIB_JAX_WITH_CUDA defined, so it compiles and exports only the CUDA
# handlers (linking cusig without pulling in cpsig). Skipped if jaxlib headers
# are not present so the plugin still builds for users who don't need JAX.
# ---------------------------------------------------------------------------
set(JAXLIB_FOUND FALSE)
set(JAXLIB_INCLUDE_DIR "")
if(PYSIGLIB_JAX_FFI)
    include("${PYSIGLIB_REPO_ROOT}/cmake/FindJaxlib.cmake")
endif()

set(_jax_ffi_cuda_enabled FALSE)
if(PYSIGLIB_JAX_FFI AND JAXLIB_FOUND)
    add_library(pysiglib_jax_ffi_cuda SHARED
        "${PYSIGLIB_REPO_ROOT}/bindings/jax/signature.cc"
        "${PYSIGLIB_REPO_ROOT}/bindings/jax/ew_signature.cc"
        "${PYSIGLIB_REPO_ROOT}/bindings/jax/log_sig.cc"
        "${PYSIGLIB_REPO_ROOT}/bindings/jax/kernels.cc"
        "${PYSIGLIB_REPO_ROOT}/bindings/jax/branched.cc"
        "${PYSIGLIB_REPO_ROOT}/bindings/jax/branched_polynomial.cc"
    )
    target_compile_definitions(pysiglib_jax_ffi_cuda PRIVATE PYSIGLIB_JAX_WITH_CUDA)
    set_target_properties(pysiglib_jax_ffi_cuda PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED YES
        CXX_EXTENSIONS NO
        WINDOWS_EXPORT_ALL_SYMBOLS ON
        INSTALL_RPATH "$ORIGIN"
        BUILD_WITH_INSTALL_RPATH TRUE
        MACOSX_RPATH TRUE
    )
    target_include_directories(pysiglib_jax_ffi_cuda PRIVATE
        "${JAXLIB_INCLUDE_DIR}"
        "${PYSIGLIB_REPO_ROOT}/bindings/jax"
        "${PYSIGLIB_REPO_ROOT}/siglib/cusig"
        "${PYSIGLIB_REPO_ROOT}/siglib/shared"
    )
    target_link_libraries(pysiglib_jax_ffi_cuda PRIVATE cusig CUDA::cudart)
    install(TARGETS pysiglib_jax_ffi_cuda
        LIBRARY DESTINATION ${CUSIG_INSTALL_DESTINATION}
        RUNTIME DESTINATION ${CUSIG_INSTALL_DESTINATION}
    )
    set(_jax_ffi_cuda_enabled TRUE)

    # Plugin-side config marker, read by pysiglib/jax_api/_ffi.py to decide
    # whether to attempt loading the CUDA FFI library.
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/_config.py.in"
        "${CMAKE_CURRENT_BINARY_DIR}/_config.py"
        @ONLY
    )
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/_config.py"
            DESTINATION ${CUSIG_INSTALL_DESTINATION})
endif()

message(STATUS "")
message(STATUS "  ---- pysiglib-cuda build summary ----")
message(STATUS "  System        : ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}")
message(STATUS "  CXX compiler  : ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "  CUDA compiler : ${CMAKE_CUDA_COMPILER}")
message(STATUS "  CUDA version  : ${CUDAToolkit_VERSION}")
message(STATUS "  CUDA arch     : ${PYSIGLIB_CUDA_ARCH}")
message(STATUS "  JAX FFI CUDA  : ${_jax_ffi_cuda_enabled}")
if(_jax_ffi_cuda_enabled)
    message(STATUS "  JAX include   : ${JAXLIB_INCLUDE_DIR}")
endif()
message(STATUS "  Install dest  : ${CUSIG_INSTALL_DESTINATION}/")
message(STATUS "  -------------------------------------")
message(STATUS "")
