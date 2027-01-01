find_package(CUDAToolkit 12 REQUIRED)

# Install dest overridden by pysiglib-cuda plugin's CMakeLists.txt.
if(NOT DEFINED CUSIG_INSTALL_DESTINATION)
    set(CUSIG_INSTALL_DESTINATION "pysiglib")
endif()

option(PYSIGLIB_CUDA_LINEINFO "Generate CUDA device line information" ON)
option(PYSIGLIB_CUDA_SEPARABLE_COMPILATION
    "Enable CUDA separable compilation" ON)
set(PYSIGLIB_CUDA_SPLIT_COMPILE "1" CACHE STRING
    "Maximum NVCC optimization threads (1 disables split compilation)")
if(NOT PYSIGLIB_CUDA_SPLIT_COMPILE MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "PYSIGLIB_CUDA_SPLIT_COMPILE must be a positive integer")
endif()
set(PYSIGLIB_CUDA_COMPILE_THREADS "1" CACHE STRING
    "Maximum NVCC threads for parallel compilation steps")
if(NOT PYSIGLIB_CUDA_COMPILE_THREADS MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "PYSIGLIB_CUDA_COMPILE_THREADS must be a positive integer")
endif()
set(PYSIGLIB_CUDA_COMPRESS_MODE "default" CACHE STRING
    "CUDA fatbin compression mode")
set_property(CACHE PYSIGLIB_CUDA_COMPRESS_MODE PROPERTY STRINGS
    default size speed balance none)
set(_pysiglib_cuda_compress_modes default size speed balance none)
if(NOT PYSIGLIB_CUDA_COMPRESS_MODE IN_LIST _pysiglib_cuda_compress_modes)
    message(FATAL_ERROR
        "Invalid PYSIGLIB_CUDA_COMPRESS_MODE: ${PYSIGLIB_CUDA_COMPRESS_MODE}")
endif()

if(NOT TARGET pysiglib_preparation)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../shared/preparation"
        "${CMAKE_CURRENT_BINARY_DIR}/preparation"
    )
endif()

set(_pysiglib_broken_cccl_header "")
if(WIN32)
    set(_pysiglib_cuda_include_dirs
        ${CUDAToolkit_INCLUDE_DIRS}
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
        ${CMAKE_CUDA_IMPLICIT_INCLUDE_DIRECTORIES}
    )
    list(REMOVE_DUPLICATES _pysiglib_cuda_include_dirs)
    foreach(_pysiglib_cuda_include_dir IN LISTS _pysiglib_cuda_include_dirs)
        set(_pysiglib_clusterlaunchcontrol_header
            "${_pysiglib_cuda_include_dir}/cuda/__ptx/instructions/generated/clusterlaunchcontrol.h")
        if(EXISTS "${_pysiglib_clusterlaunchcontrol_header}")
            file(STRINGS "${_pysiglib_clusterlaunchcontrol_header}"
                _pysiglib_broken_cccl_lines
                REGEX "reinterpret_cast<long2")
            if(_pysiglib_broken_cccl_lines)
                set(_pysiglib_broken_cccl_header
                    "${_pysiglib_clusterlaunchcontrol_header}")
                break()
            endif()
        endif()
    endforeach()
endif()

set(_pysiglib_cccl_include_dirs "")
if(_pysiglib_broken_cccl_header)
    include(FetchContent)
    FetchContent_Declare(
        pysiglib_cccl
        URL https://github.com/NVIDIA/cccl/archive/refs/tags/v3.4.0.tar.gz
        URL_HASH SHA256=F566AC36E2E4E9F8B85122BAA131E445113B6C1B4D395C94944FE9037B2A6352
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        SOURCE_SUBDIR pysiglib_headers_only
    )
    FetchContent_MakeAvailable(pysiglib_cccl)
    list(APPEND _pysiglib_cccl_include_dirs
        "${pysiglib_cccl_SOURCE_DIR}/thrust"
        "${pysiglib_cccl_SOURCE_DIR}/libcudacxx/include"
        "${pysiglib_cccl_SOURCE_DIR}/cub"
    )
endif()

add_library(cusig SHARED
    kernels/cu_branched_polynomial_corrected_sig_kernel.cu
    kernels/cu_branched_polynomial_sig_kernel.cu
    branched/cu_branched_log_bch.cu
    branched/cu_branched_log_signature.cu
    branched/cu_branched_sig_coef.cu
    branched/cu_branched_sig_combine.cu
    branched/cu_branched_signature.cu
    branched/cu_branched_signature_backprop.cu
    kernels/cu_branched_sig_kernel.cu
    log_sig/cu_exp_signature.cu
    cache_lifecycle/cu_branched_log_sig_cache.cu
    cache_lifecycle/cu_branched_sig_cache.cu
    cache_lifecycle/cu_log_sig_cache.cu
    log_sig/cu_log_sig_combine.cu
    log_sig/cu_log_signature.cu
    common/cu_path_transforms.cu
    kernels/cu_polynomial_sig_kernel.cu
    signature/cu_ew_signature.cu
    signature/cu_ew_signature_backprop.cu
    signature/cu_ew_signature_fast.cu
    signature/cu_ew_signature_weighted.cu
    signature/cu_sig_coef.cu
    prefix_suffix/cu_prefix_suffix_coef.cu
    kernels/cu_sig_kernel.cu
    signature/cu_signature.cu
    signature/cu_signature_backprop.cu
    prefix_suffix/cu_prefix_suffix.cu
    signature/cu_sig_combine.cu
    cache_lifecycle/cusig_lifecycle.cu
)

set_target_properties(cusig PROPERTIES
    CUDA_STANDARD          20
    CUDA_STANDARD_REQUIRED ON
    CXX_STANDARD           20
    CUDA_SEPARABLE_COMPILATION ${PYSIGLIB_CUDA_SEPARABLE_COMPILATION}
    CUDA_ARCHITECTURES         "${PYSIGLIB_CUDA_ARCH}"
)

if(_pysiglib_cccl_include_dirs)
    # Affected CCCL headers use 32-bit long for 64-bit PTX operands on Windows.
    target_include_directories(cusig BEFORE PRIVATE ${_pysiglib_cccl_include_dirs})
    if(MSVC)
        target_compile_options(cusig PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
        )
    endif()
endif()

target_include_directories(cusig PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../shared"
)
target_compile_definitions(cusig PRIVATE
    CUSIG_EXPORTS
    $<$<NOT:$<CONFIG:Debug>>:NDEBUG>
)

# nvcc flags: optional device line info and the device optimizer (non-Debug).
target_compile_options(cusig PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${PYSIGLIB_CUDA_LINEINFO}>>:-lineinfo>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:--dopt=on>
)

if(NOT PYSIGLIB_CUDA_SPLIT_COMPILE STREQUAL "1")
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND
       CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.2)
        target_compile_options(cusig PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--split-compile=${PYSIGLIB_CUDA_SPLIT_COMPILE}>
        )
    else()
        message(WARNING "PYSIGLIB_CUDA_SPLIT_COMPILE requires NVIDIA CUDA >= 12.2; ignoring it")
    endif()
endif()

if(NOT PYSIGLIB_CUDA_COMPILE_THREADS STREQUAL "1")
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        target_compile_options(cusig PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--threads=${PYSIGLIB_CUDA_COMPILE_THREADS}>
        )
    else()
        message(WARNING "PYSIGLIB_CUDA_COMPILE_THREADS requires NVIDIA CUDA; ignoring it")
    endif()
endif()

if(NOT PYSIGLIB_CUDA_COMPRESS_MODE STREQUAL "default")
    target_compile_options(cusig PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--compress-mode=${PYSIGLIB_CUDA_COMPRESS_MODE}>
    )
    if(PYSIGLIB_CUDA_SEPARABLE_COMPILATION)
        target_link_options(cusig PRIVATE
            "$<DEVICE_LINK:--compress-mode=${PYSIGLIB_CUDA_COMPRESS_MODE}>"
        )
    endif()
endif()

if(MSVC)
    target_compile_definitions(cusig PRIVATE _USRDLL _UNICODE UNICODE)
endif()

target_link_libraries(cusig PRIVATE CUDA::cudart CUDA::cublas pysiglib_preparation)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_property(TARGET cusig APPEND PROPERTY INSTALL_RPATH "$ORIGIN/../nvidia/cublas/lib")
endif()
get_target_property(_pysiglib_cublas_library CUDA::cublas IMPORTED_LOCATION)
get_filename_component(_pysiglib_cublas_libdir "${_pysiglib_cublas_library}" DIRECTORY)
find_path(PYSIGLIB_CUBLAS_INCLUDE_DIR cublas_v2.h
    HINTS ${CUDAToolkit_INCLUDE_DIRS}
        "${_pysiglib_cublas_libdir}/../../include"
        "${_pysiglib_cublas_libdir}/../include"
    REQUIRED)
set(_pysiglib_cublas_headers "${CMAKE_CURRENT_BINARY_DIR}/cublas-include")
file(MAKE_DIRECTORY "${_pysiglib_cublas_headers}")
foreach(_header cublas.h cublas_v2.h cublas_api.h)
    configure_file("${PYSIGLIB_CUBLAS_INCLUDE_DIR}/${_header}" "${_pysiglib_cublas_headers}/${_header}" COPYONLY)
endforeach()
target_include_directories(cusig PRIVATE "${_pysiglib_cublas_headers}")

# cudadevrt is needed for separable compilation (device linking).
if(PYSIGLIB_CUDA_SEPARABLE_COMPILATION)
    if(TARGET CUDA::cudadevrt)
        target_link_libraries(cusig PRIVATE CUDA::cudadevrt)
    else()
        find_library(_cudadevrt cudadevrt PATHS "${CUDAToolkit_LIBRARY_DIR}")
        if(_cudadevrt)
            target_link_libraries(cusig PRIVATE "${_cudadevrt}")
        endif()
    endif()
endif()

if(MSVC)
    # link.exe flags: /OPT:REF drops unused code, /OPT:ICF folds identical
    # COMDATs, and /DEBUG emits a PDB.
    target_link_options(cusig PRIVATE
        "$<HOST_LINK:/OPT:REF>"
        "$<HOST_LINK:/OPT:ICF>"
        "$<HOST_LINK:/DEBUG>"
    )
endif()

# ---- Install ----------------------------------------------------------------
install(TARGETS cusig
    LIBRARY DESTINATION ${CUSIG_INSTALL_DESTINATION}
    RUNTIME DESTINATION ${CUSIG_INSTALL_DESTINATION}   # .dll on Windows
)
find_file(PYSIGLIB_CUDA_LICENSE EULA.txt
    HINTS "${CUDAToolkit_BIN_DIR}/.." "${CUDAToolkit_LIBRARY_ROOT}" "${CUDAToolkit_TARGET_DIR}/../..")
if(PYSIGLIB_CUDA_LICENSE)
    install(FILES "${PYSIGLIB_CUDA_LICENSE}" DESTINATION "${CUSIG_INSTALL_DESTINATION}/licenses" RENAME CUDA-EULA.txt)
endif()
