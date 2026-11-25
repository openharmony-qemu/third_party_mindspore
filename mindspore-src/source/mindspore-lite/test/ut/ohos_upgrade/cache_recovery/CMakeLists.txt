# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.13)
project(mslite_cache_recovery LANGUAGES CXX)
set(MSLITE_RUNTIME_LIBRARY "" CACHE FILEPATH "OHOS MindSpore Lite library built with SUPPORT_NNRT_METAGRAPH")
get_filename_component(MSLITE_LIBRARY_DIR "${MSLITE_RUNTIME_LIBRARY}" DIRECTORY)
set(MSLITE_NDK_LIBRARY "${MSLITE_LIBRARY_DIR}/libmindspore_lite_ndk.so" CACHE FILEPATH "OHOS MindSpore Lite C API library")
if(NOT EXISTS "${MSLITE_RUNTIME_LIBRARY}" OR NOT EXISTS "${MSLITE_NDK_LIBRARY}")
  message(FATAL_ERROR "Set MSLITE_RUNTIME_LIBRARY and MSLITE_NDK_LIBRARY to matching OHOS runtime and C API libraries")
endif()
get_filename_component(SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../../.." ABSOLUTE)
add_executable(cache_recovery_test ../cache_recovery_test.cc)
target_compile_features(cache_recovery_test PRIVATE cxx_std_17)
target_include_directories(cache_recovery_test PRIVATE
  "${SOURCE_DIR}" "${SOURCE_DIR}/mindspore/mindspore/core/include")
target_link_libraries(cache_recovery_test PRIVATE "${MSLITE_RUNTIME_LIBRARY}" "${MSLITE_NDK_LIBRARY}" dl)
