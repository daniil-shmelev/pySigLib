if(NOT TARGET pysiglib_preparation)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../shared/preparation"
        "${CMAKE_CURRENT_BINARY_DIR}/preparation"
    )
endif()

add_library(cpsig SHARED
    common/multithreading.cpp
    log_sig/cp_bch.cpp
    cache_lifecycle/cp_branched_cache.cpp
    cache_lifecycle/cp_branched_log_cache.cpp
    branched/cp_branched_log_signature.cpp
    branched/cp_branched_sig_coef.cpp
    cache_lifecycle/cp_branched_sig_coef_cache.cpp
    branched/cp_branched_signature.cpp
    kernels/cp_branched_sig_kernel.cpp
    log_sig/cp_log_signatures.cpp
    common/cp_path_transforms.cpp
    kernels/cp_polynomial_sig_kernel.cpp
    signature/cp_sig_coef.cpp
    lasso/cp_sig_lasso.cpp
    lasso/cp_lasso_features.cpp
    lasso/cp_lyndon_products.cpp
    kernels/cp_sig_kernel.cpp
    signature/cp_signature.cpp
    common/cp_utils.cpp
    signature/cp_sig_combine.cpp
    signature/cp_sig_join.cpp
    cache_lifecycle/cp_poly_cache.cpp
    cache_lifecycle/log_sig_cache.cpp
)

include(FetchContent)
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/BLAS.cmake")

FetchContent_Declare(pysiglib_eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz
    URL_HASH SHA256=e9c326dc8c05cd1e044c71f30f1b2e34a6161a3b6ecf445d56b53ff1669e3dec
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SOURCE_SUBDIR pysiglib_headers_only
)
FetchContent_MakeAvailable(pysiglib_eigen)
target_include_directories(cpsig PRIVATE "${pysiglib_eigen_SOURCE_DIR}")
add_library(pysiglib_lasso_cpu OBJECT
    lasso/cp_working_set.cpp
    lasso/cp_lasso_acceleration.cpp
)
target_include_directories(pysiglib_lasso_cpu PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../shared"
    "${pysiglib_eigen_SOURCE_DIR}"
)
target_compile_features(pysiglib_lasso_cpu PRIVATE cxx_std_20)
set_target_properties(pysiglib_lasso_cpu PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(pysiglib_lasso_cpu PRIVATE /Zi)
endif()
target_sources(cpsig PRIVATE $<TARGET_OBJECTS:pysiglib_lasso_cpu>)

set(TBB_TEST OFF CACHE BOOL "" FORCE)
set(TBB_EXAMPLES OFF CACHE BOOL "" FORCE)
set(TBB_STRICT OFF CACHE BOOL "" FORCE)
set(TBBMALLOC_BUILD OFF CACHE BOOL "" FORCE)
set(TBBMALLOC_PROXY_BUILD OFF CACHE BOOL "" FORCE)
set(TBB_INSTALL OFF CACHE BOOL "" FORCE)
set(_pysiglib_build_shared_libs "${BUILD_SHARED_LIBS}")
set(BUILD_SHARED_LIBS ON)
FetchContent_Declare(
    oneTBB
    GIT_REPOSITORY https://github.com/uxlfoundation/oneTBB.git
    GIT_TAG 2fea40755cccad7eb8b0ee0c07ed0c4e75bf562c
)
FetchContent_MakeAvailable(oneTBB)
set(BUILD_SHARED_LIBS "${_pysiglib_build_shared_libs}")
unset(_pysiglib_build_shared_libs)

set_target_properties(cpsig PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
    CXX_EXTENSIONS NO
)
target_precompile_headers(cpsig PRIVATE common/cppch.h)
if(APPLE)
    set_target_properties(cpsig PROPERTIES INSTALL_RPATH "@loader_path")
elseif(UNIX)
    set_target_properties(cpsig PROPERTIES INSTALL_RPATH "$ORIGIN")
endif()
target_include_directories(cpsig PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../shared"
)
target_compile_definitions(cpsig PRIVATE CPSIG_EXPORTS)

target_link_libraries(cpsig
    PRIVATE Threads::Threads
    PRIVATE pysiglib_preparation
    PRIVATE pysiglib_openblas
    PUBLIC TBB::tbb
)

if(WIN32)
    add_custom_command(TARGET cpsig POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:tbb>
            $<TARGET_FILE_DIR:cpsig>
    )
endif()

if(MSVC)
    set(_cpsig_msvc_options /Zi)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" AND CMAKE_GENERATOR MATCHES "^Visual Studio")
        set(PYSIGLIB_MSVC_COMPILE_JOBS "4" CACHE STRING
            "Maximum parallel source compilations per cpsig target")
        if(NOT PYSIGLIB_MSVC_COMPILE_JOBS MATCHES "^[1-9][0-9]*$" OR
           PYSIGLIB_MSVC_COMPILE_JOBS GREATER 65536)
            message(FATAL_ERROR "PYSIGLIB_MSVC_COMPILE_JOBS must be an integer from 1 to 65536")
        endif()
        list(APPEND _cpsig_msvc_options "/MP${PYSIGLIB_MSVC_COMPILE_JOBS}")
    endif()
    target_compile_options(cpsig PRIVATE ${_cpsig_msvc_options})
    target_link_options(cpsig PRIVATE /DEBUG /OPT:REF /OPT:ICF)
endif()

# ---- Highway ---------------------------------------------------------------
option(PYSIGLIB_AVX "Enable runtime CPU SIMD dispatch (SSE2/AVX2/NEON)" ON)
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/Highway.cmake")
target_link_libraries(cpsig PRIVATE hwy)
if(PYSIGLIB_TESTS)
    target_sources(cpsig PRIVATE common/cp_dispatch_test.cpp)
    if(MSVC)
        target_link_options(cpsig PRIVATE "/MAP:${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/cpsig.map")
    endif()
endif()

set(_cpsig_kernels
    log_sig/cp_bch_impl.cpp
    branched/cp_branched_log_signature_impl.cpp
    kernels/cp_branched_polynomial_corrected_sig_kernel_impl.cpp
    kernels/cp_branched_polynomial_sig_kernel_impl.cpp
    branched/cp_branched_sig_coef_impl.cpp
    kernels/cp_branched_sig_kernel_impl.cpp
    branched/cp_branched_signature_impl.cpp
    branched/cp_branched_signature_backprop_impl.cpp
    log_sig/cp_log_signatures_impl.cpp
    lasso/cp_lasso_features_impl.cpp
    common/cp_path_transforms_impl.cpp
    kernels/cp_polynomial_sig_kernel_impl.cpp
    signature/cp_sig_coef_impl.cpp
    signature/cp_word_coef_impl.cpp
    lasso/cp_sig_lasso_impl.cpp
    signature/cp_sig_combine_impl.cpp
    signature/cp_sig_join_impl.cpp
    kernels/cp_sig_kernel_impl.cpp
    signature/cp_signature_impl.cpp
    signature/cp_signature_backprop_impl.cpp
    prefix_suffix/cp_prefix_suffix_impl.cpp
)
if(NOT PYSIGLIB_AVX)
    target_compile_definitions(cpsig PRIVATE CPSIG_SCALAR_ONLY)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    set(_cpsig_targets baseline)
    if(PYSIGLIB_AVX AND CMAKE_CXX_COMPILER_ARCHITECTURE_ID STREQUAL "x64")
        list(APPEND _cpsig_targets avx2)
    endif()
    foreach(_target IN LISTS _cpsig_targets)
        add_library(cpsig_${_target} OBJECT ${_cpsig_kernels})
        target_compile_definitions(cpsig_${_target} PRIVATE CPSIG_STATIC_TARGET CPSIG_EXPORTS)
        if(NOT PYSIGLIB_AVX)
            target_compile_definitions(cpsig_${_target} PRIVATE CPSIG_SCALAR_ONLY)
        endif()
        target_include_directories(cpsig_${_target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../shared")
        target_link_libraries(cpsig_${_target} PRIVATE hwy TBB::tbb pysiglib_preparation pysiglib_openblas)
        target_compile_options(cpsig_${_target} PRIVATE ${_cpsig_msvc_options})
        target_precompile_headers(cpsig_${_target} PRIVATE common/cppch.h)
        if(_target STREQUAL "avx2")
            target_compile_options(cpsig_${_target} PRIVATE /arch:AVX2)
        endif()
        target_sources(cpsig PRIVATE $<TARGET_OBJECTS:cpsig_${_target}>)
    endforeach()
else()
    target_sources(cpsig PRIVATE ${_cpsig_kernels})
endif()

# ---- Install ----------------------------------------------------------------
install(TARGETS cpsig tbb
    LIBRARY DESTINATION pysiglib
    RUNTIME DESTINATION pysiglib   # .dll on Windows
)
install(FILES "${highway_SOURCE_DIR}/LICENSE"
    DESTINATION pysiglib/licenses
    RENAME Highway-LICENSE.txt
)
install(FILES "${pysiglib_eigen_SOURCE_DIR}/COPYING.MPL2"
    DESTINATION pysiglib/licenses
    RENAME Eigen-MPL2.txt
)
install(FILES "${onetbb_SOURCE_DIR}/LICENSE.txt"
    DESTINATION pysiglib/licenses
    RENAME oneTBB-LICENSE.txt
)
install(FILES "${onetbb_SOURCE_DIR}/third-party-programs.txt"
    DESTINATION pysiglib/licenses
)
