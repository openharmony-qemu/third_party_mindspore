cmake_minimum_required(VERSION 3.13)
project(mslite_ohos_upgrade C)
set(CMAKE_C_STANDARD 11)
set(NNACL_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../src/litert/kernel/cpu/nnacl_c")
add_executable(nnacl_upgrade_regression
  nnacl_regression.c
  "${NNACL_DIR}/base/tile_base.c"
  "${NNACL_DIR}/infer/common_infer.c"
  "${NNACL_DIR}/infer/infer_register.c"
  "${NNACL_DIR}/infer/depth_to_space_infer.c"
  "${NNACL_DIR}/infer/gather_nd_infer.c"
  "${NNACL_DIR}/infer/pad_infer.c"
  "${NNACL_DIR}/tensor_c_utils.c"
  "${NNACL_DIR}/tensorlist_c_utils.c"
  "${NNACL_DIR}/nnacl_common.c"
  "${NNACL_DIR}/logging.c")
target_include_directories(nnacl_upgrade_regression PRIVATE "${NNACL_DIR}/.." "${NNACL_DIR}/include")
target_compile_options(nnacl_upgrade_regression PRIVATE -UNDEBUG)
option(ENABLE_SANITIZERS "Enable address and undefined behavior sanitizers" ON)
if(ENABLE_SANITIZERS AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(nnacl_upgrade_regression PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(nnacl_upgrade_regression PRIVATE -fsanitize=address,undefined)
endif()
enable_testing()
add_test(NAME nnacl_upgrade_regression COMMAND nnacl_upgrade_regression)
