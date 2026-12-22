find_package(CUDAToolkit REQUIRED)

add_executable(test_app
    test_app.cpp
    tests.cpp
    utils.cpp
)

target_compile_features(test_app PRIVATE cxx_std_20)
if(WIN32)
    target_compile_definitions(test_app PRIVATE NOMINMAX)
endif()
target_include_directories(test_app PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../cpsig"
    "${CMAKE_CURRENT_SOURCE_DIR}/../cusig"
    "${CMAKE_CURRENT_SOURCE_DIR}/../shared"
)
target_link_libraries(test_app PRIVATE cpsig cusig CUDA::cudart)

if(TARGET cpsig)
    add_dependencies(test_app cpsig)
    add_custom_command(TARGET test_app POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:cpsig>
            $<TARGET_FILE_DIR:test_app>
    )
    if(WIN32)
        if(TARGET tbb)
            set(_test_app_tbb_target tbb)
        else()
            set(_test_app_tbb_target pysiglib_prebuilt_tbb)
        endif()
        add_custom_command(TARGET test_app POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:${_test_app_tbb_target}>
                $<TARGET_FILE_DIR:test_app>
        )
    endif()
endif()

if(TARGET cusig)
    add_dependencies(test_app cusig)
    add_custom_command(TARGET test_app POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:cusig>
            $<TARGET_FILE_DIR:test_app>
    )
endif()
