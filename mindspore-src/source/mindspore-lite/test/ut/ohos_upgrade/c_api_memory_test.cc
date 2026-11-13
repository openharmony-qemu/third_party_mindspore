/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// Link this integration test with runtime objects and -Wl,--wrap=free.
// Argument: arithmetic_hetero_4d.ms (Add -> Mul -> Add -> Relu, input [2,1,1,4]).
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "include/api/types.h"
#include "include/c_api/model_c.h"

#define CHECK_API(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line=%d: %s\n", __LINE__, #x); return 1; } } while (0)

namespace {
std::atomic<void *> watched[2];
std::atomic<int> frees[2];
}
extern "C" void __real_free(void *pointer);
extern "C" void __wrap_free(void *pointer) {
  for (int i = 0; i < 2; ++i) {
    if (pointer != nullptr && pointer == watched[i].load()) ++frees[i];
  }
  __real_free(pointer);
}

int TensorCreateBorrowed() {
  const int64_t shape[] = {2, 2};
  auto *data = static_cast<float *>(std::malloc(4 * sizeof(float)));
  CHECK_API(data != nullptr);
  for (int i = 0; i < 4; ++i) data[i] = static_cast<float>(i + 1);
  watched[0] = data;
  frees[0] = 0;
  auto tensor = OH_AI_TensorCreate("borrowed_create", OH_AI_DATATYPE_NUMBERTYPE_FLOAT32, shape, 2, data,
                                   4 * sizeof(float));
  CHECK_API(tensor != nullptr && OH_AI_TensorGetData(tensor) == data);
  CHECK_API(OH_AI_TensorGetMutableData(tensor) == data);
  OH_AI_TensorDestroy(&tensor);
  CHECK_API(tensor == nullptr && frees[0] == 0);
  CHECK_API(data[0] == 1 && data[3] == 4);
  watched[0] = nullptr;
  std::free(data);
  std::printf("C_API_CREATE_BORROWED_PASS caller_buffer_not_freed=1\n");
  return 0;
}

int TensorCreateRank() {
  const int64_t shape[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  auto valid = OH_AI_TensorCreate("rank16", OH_AI_DATATYPE_NUMBERTYPE_FLOAT32, shape, 16, nullptr, 0);
  CHECK_API(valid != nullptr && OH_AI_TensorGetElementNum(valid) == 1);
  OH_AI_TensorDestroy(&valid);
  auto tensor = OH_AI_TensorCreate("rank17", OH_AI_DATATYPE_NUMBERTYPE_FLOAT32, shape, 17, nullptr, 0);
  const bool rejected = tensor == nullptr;
  if (tensor != nullptr) OH_AI_TensorDestroy(&tensor);
  CHECK_API(rejected);
  auto *cpp_tensor = mindspore::MSTensor::CreateTensor("rank17", mindspore::DataType::kNumberTypeFloat32,
                                                      {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, nullptr, 0);
  const bool cpp_rejected = cpp_tensor == nullptr;
  if (cpp_tensor != nullptr) mindspore::MSTensor::DestroyTensorPtr(cpp_tensor);
  CHECK_API(cpp_rejected);
  std::printf("C_API_CREATE_RANK_PASS rank16_accepted=1 rank17_rejected=1\n");
  return 0;
}

int TensorCreateRef() {
  auto *data = static_cast<float *>(std::malloc(4 * sizeof(float)));
  CHECK_API(data != nullptr);
  for (int i = 0; i < 4; ++i) data[i] = static_cast<float>(i + 1);
  watched[0] = data;
  frees[0] = 0;
  auto *tensor = mindspore::MSTensor::CreateRefTensor("reference", mindspore::DataType::kNumberTypeFloat32,
                                                    {2, 2}, data, 4 * sizeof(float), false);
  CHECK_API(tensor != nullptr && tensor->MutableData() == data);
  mindspore::MSTensor::DestroyTensorPtr(tensor);
  CHECK_API(frees[0] == 0 && data[0] == 1 && data[3] == 4);
  watched[0] = nullptr;
  std::free(data);
  std::printf("CPP_CREATE_REF_PASS mutable_access_keeps_borrowed=1\n");
  return 0;
}

int TensorCreateOwned() {
  auto *data = static_cast<float *>(std::malloc(4 * sizeof(float)));
  CHECK_API(data != nullptr);
  for (int i = 0; i < 4; ++i) data[i] = static_cast<float>(i + 1);
  watched[0] = data;
  frees[0] = 0;
  auto *copy = mindspore::MSTensor::CreateTensor("copy", mindspore::DataType::kNumberTypeFloat32,
                                               {2, 2}, data, 4 * sizeof(float));
  CHECK_API(copy != nullptr && copy->MutableData() != data);
  watched[1] = copy->MutableData();
  frees[1] = 0;
  mindspore::MSTensor::DestroyTensorPtr(copy);
  CHECK_API(frees[0] == 0 && frees[1] == 1);
  watched[1] = nullptr;
  auto *owned = mindspore::MSTensor::CreateRefTensor("owned", mindspore::DataType::kNumberTypeFloat32,
                                                   {2, 2}, data, 4 * sizeof(float), true);
  CHECK_API(owned != nullptr);
  mindspore::MSTensor::DestroyTensorPtr(owned);
  CHECK_API(frees[0] == 1);
  watched[0] = nullptr;
  std::printf("CPP_CREATE_OWNED_PASS deep_copy_freed_once=1 owned_ref_freed_once=1\n");
  return 0;
}

int TensorOwnership() {
  const int64_t shape[] = {2, 2};
  for (int cycle = 0; cycle < 100; ++cycle) {
    auto *data = static_cast<float *>(std::malloc(4 * sizeof(float)));
    CHECK_API(data != nullptr);
    for (int i = 0; i < 4; ++i) data[i] = static_cast<float>(i + 1);
    watched[0] = data;
    frees[0] = 0;
    auto tensor = OH_AI_TensorCreate("borrowed", OH_AI_DATATYPE_NUMBERTYPE_FLOAT32, shape, 2, nullptr, 0);
    CHECK_API(tensor != nullptr && OH_AI_TensorGetData(tensor) == nullptr);
    CHECK_API(OH_AI_TensorSetUserData(tensor, data, 3 * sizeof(float)) == OH_AI_STATUS_LITE_PARAM_INVALID);
    CHECK_API(OH_AI_TensorGetData(tensor) == nullptr);
    CHECK_API(OH_AI_TensorSetUserData(tensor, data, 4 * sizeof(float)) == OH_AI_STATUS_SUCCESS);
    CHECK_API(OH_AI_TensorGetData(tensor) == data);
    auto clone = OH_AI_TensorClone(tensor);
    CHECK_API(clone != nullptr && OH_AI_TensorGetData(clone) != data);
    CHECK_API(std::strcmp(OH_AI_TensorGetName(clone), "borrowed_duplicate") == 0);
    CHECK_API(OH_AI_TensorGetElementNum(clone) == 4 && OH_AI_TensorGetDataSize(clone) == 4 * sizeof(float));
    auto *copied = static_cast<float *>(OH_AI_TensorGetMutableData(clone));
    CHECK_API(copied != nullptr && std::memcmp(copied, data, 4 * sizeof(float)) == 0);
    watched[1] = copied;
    frees[1] = 0;
    copied[0] = 9;
    data[1] = 7;
    CHECK_API(data[0] == 1 && copied[1] == 2);
    OH_AI_TensorDestroy(&tensor);
    CHECK_API(tensor == nullptr && frees[0] == 0 && copied[0] == 9 && copied[1] == 2);
    OH_AI_TensorDestroy(&clone);
    CHECK_API(clone == nullptr && frees[0] == 0 && frees[1] == 1 && data[0] == 1 && data[1] == 7);
    watched[0] = nullptr;
    watched[1] = nullptr;
    std::free(data);
  }
  std::printf("C_API_TENSOR_PASS cycles=100 deep_copy=1 borrowed_not_freed=1 clone_freed_once=1 "
              "size_error_preserves_data=1\n");
  return 0;
}

int ModelBuffers(const char *path) {
  const float expected[] = {0, 0, 2, 5.5f, 3, 0, 0, 7.5f};
  for (int cycle = 0; cycle < 3; ++cycle) {
    auto context = OH_AI_ContextCreate();
    auto model = OH_AI_ModelCreate();
    CHECK_API(context != nullptr && model != nullptr);
    OH_AI_ContextSetThreadNum(context, 2);
    OH_AI_ContextSetThreadAffinityMode(context, 0);
    auto cpu = OH_AI_DeviceInfoCreate(OH_AI_DEVICETYPE_CPU);
    CHECK_API(cpu != nullptr);
    OH_AI_ContextAddDeviceInfo(context, cpu);
    CHECK_API(OH_AI_ModelBuildFromFile(model, path, OH_AI_MODELTYPE_MINDIR, context) == OH_AI_STATUS_SUCCESS);
    auto inputs = OH_AI_ModelGetInputs(model);
    auto outputs = OH_AI_ModelGetOutputs(model);
    CHECK_API(inputs.handle_num == 1 && outputs.handle_num == 1);
    CHECK_API(OH_AI_TensorGetElementNum(inputs.handle_list[0]) == 8);
    CHECK_API(OH_AI_TensorGetElementNum(outputs.handle_list[0]) == 8);
    auto *input = static_cast<float *>(std::malloc(sizeof(expected)));
    auto *output = static_cast<float *>(std::malloc(sizeof(expected)));
    CHECK_API(input != nullptr && output != nullptr);
    for (int i = 0; i < 8; ++i) input[i] = static_cast<float>(i - 4);
    watched[0] = input;
    watched[1] = output;
    frees[0] = 0;
    frees[1] = 0;
    CHECK_API(OH_AI_TensorSetUserData(inputs.handle_list[0], input, sizeof(expected)) == OH_AI_STATUS_SUCCESS);
    CHECK_API(OH_AI_TensorSetUserData(outputs.handle_list[0], output, sizeof(expected)) == OH_AI_STATUS_SUCCESS);
    for (int repeat = 0; repeat < 3; ++repeat) {
      for (int i = 0; i < 8; ++i) output[i] = NAN;
      CHECK_API(OH_AI_ModelPredict(model, inputs, &outputs, nullptr, nullptr) == OH_AI_STATUS_SUCCESS);
      CHECK_API(OH_AI_TensorGetData(outputs.handle_list[0]) == output);
      for (int i = 0; i < 8; ++i) CHECK_API(std::fabs(output[i] - expected[i]) < 1e-6f);
    }
    OH_AI_ModelDestroy(&model);
    OH_AI_ContextDestroy(&context);
    CHECK_API(model == nullptr && context == nullptr && frees[0] == 0 && frees[1] == 0);
    CHECK_API(input[0] == -4 && output[3] == 5.5f);
    watched[0] = nullptr;
    watched[1] = nullptr;
    std::free(input);
    std::free(output);
    std::printf("C_API_MODEL_BUFFERS cycle=%d predictions=3 borrowed_not_freed=1 reference_equal=1\n", cycle);
  }
  return 0;
}

int main(int argc, char **argv) {
  CHECK_API(argc == 2 || argc == 3);
  if (argc == 3) {
    if (std::strcmp(argv[2], "factory-borrowed") == 0) return TensorCreateBorrowed();
    if (std::strcmp(argv[2], "factory-rank") == 0) return TensorCreateRank();
    if (std::strcmp(argv[2], "factory-ref") == 0) return TensorCreateRef();
    if (std::strcmp(argv[2], "factory-owned") == 0) return TensorCreateOwned();
    return 1;
  }
  CHECK_API(TensorCreateBorrowed() == 0);
  CHECK_API(TensorCreateRank() == 0);
  CHECK_API(TensorCreateRef() == 0);
  CHECK_API(TensorCreateOwned() == 0);
  CHECK_API(TensorOwnership() == 0);
  CHECK_API(ModelBuffers(argv[1]) == 0);
  std::printf("C_API_MEMORY_PASS\n");
  return 0;
}
