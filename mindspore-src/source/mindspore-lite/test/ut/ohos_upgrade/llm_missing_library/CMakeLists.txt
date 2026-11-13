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
project(mslite_llm_missing_library LANGUAGES CXX)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "This regression requires a Linux host with linker --wrap support")
endif()
get_filename_component(LITE_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../.." ABSOLUTE)
get_filename_component(SOURCE_DIR "${LITE_DIR}/.." ABSOLUTE)
add_executable(llm_missing_library_regression
  llm_missing_library_test.cc
  "${LITE_DIR}/src/litert/c_api/llm_c.cc"
  "${LITE_DIR}/src/litert/c_api/llm_wrapper.cc"
  "${LITE_DIR}/src/common/log.cc")
target_compile_features(llm_missing_library_regression PRIVATE cxx_std_17)
target_include_directories(llm_missing_library_regression PRIVATE
  "${SOURCE_DIR}" "${LITE_DIR}" "${LITE_DIR}/src"
  "${LITE_DIR}/src/litert/kernel/cpu"
  "${SOURCE_DIR}/mindspore/mindspore/core/include"
  "${SOURCE_DIR}/mindspore/mindspore/core/mindrt/include"
  "${SOURCE_DIR}/third_party/securec/include")
target_compile_options(llm_missing_library_regression PRIVATE
  -fsanitize=address,undefined -fno-omit-frame-pointer -ffunction-sections -fdata-sections)
target_link_options(llm_missing_library_regression PRIVATE
  -fsanitize=address,undefined -Wl,--gc-sections -Wl,--wrap=dlopen)
target_link_libraries(llm_missing_library_regression PRIVATE dl pthread)
enable_testing()
add_test(NAME llm_missing_library COMMAND llm_missing_library_regression)
set_tests_properties(llm_missing_library PROPERTIES
  ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1;UBSAN_OPTIONS=halt_on_error=1")
