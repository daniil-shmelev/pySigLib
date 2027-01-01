# plugins/cuda builds the same sources with PYSIGLIB_JAX_WITH_CUDA.
add_library(pysiglib_jax_ffi_cpu SHARED
    signature.cc
    ew_signature.cc
    log_sig.cc
    kernels.cc
    branched.cc
    branched_polynomial.cc
)
target_compile_definitions(pysiglib_jax_ffi_cpu PRIVATE PYSIGLIB_JAX_WITH_CPU)

set_target_properties(pysiglib_jax_ffi_cpu PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
    CXX_EXTENSIONS NO
    WINDOWS_EXPORT_ALL_SYMBOLS ON
    # Resolve libcpsig next to this library without setting LD_LIBRARY_PATH / DYLD_LIBRARY_PATH.
    BUILD_WITH_INSTALL_RPATH TRUE
    MACOSX_RPATH TRUE
)
if(APPLE)
    set_target_properties(pysiglib_jax_ffi_cpu PROPERTIES INSTALL_RPATH "@loader_path")
elseif(UNIX)
    set_target_properties(pysiglib_jax_ffi_cpu PROPERTIES INSTALL_RPATH "$ORIGIN")
endif()

target_include_directories(pysiglib_jax_ffi_cpu PRIVATE
    "${JAXLIB_INCLUDE_DIR}"
    "${PROJECT_SOURCE_DIR}/siglib/cpsig"
    "${PROJECT_SOURCE_DIR}/siglib/shared"
)

target_link_libraries(pysiglib_jax_ffi_cpu PRIVATE cpsig)

install(TARGETS pysiglib_jax_ffi_cpu
    LIBRARY DESTINATION pysiglib
    RUNTIME DESTINATION pysiglib
)
