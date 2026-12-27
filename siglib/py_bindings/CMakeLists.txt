# Copyright 2026 Daniil Shmelev
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================

nanobind_add_module(_pysiglib
    STABLE_ABI
    NB_STATIC
    py_module.cpp
    py_common.cpp
    py_signature.cpp
    py_log_sig.cpp
    py_branched.cpp
    py_kernels.cpp
)

set_target_properties(_pysiglib PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
    CXX_EXTENSIONS NO
    BUILD_WITH_INSTALL_RPATH TRUE
    MACOSX_RPATH TRUE
)

if(APPLE)
    set_target_properties(_pysiglib PROPERTIES INSTALL_RPATH "@loader_path")
elseif(UNIX)
    set_target_properties(_pysiglib PROPERTIES INSTALL_RPATH "$ORIGIN")
endif()

target_include_directories(_pysiglib PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../cpsig"
    "${CMAKE_CURRENT_SOURCE_DIR}/../cusig"
    "${CMAKE_CURRENT_SOURCE_DIR}/../shared"
)

target_link_libraries(_pysiglib PRIVATE cpsig ${CMAKE_DL_LIBS})

install(TARGETS _pysiglib
    LIBRARY DESTINATION pysiglib
    RUNTIME DESTINATION pysiglib
)
