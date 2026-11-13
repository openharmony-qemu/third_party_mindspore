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
// Argument: arithmetic_hetero_4d.ms. Explicitly select offline-only HIAI_F and CPU.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>
#include "include/api/context.h"
#include "include/api/model.h"
#include "include/c_api/model_c.h"
#define CHECK_FALLBACK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line=%d: %s\n", __LINE__, #x); return 1; } } while (0)
int main(int argc, char **argv) {
  CHECK_FALLBACK(argc == 2);
  size_t count = 0, device_id = 0;
  bool found = false;
  auto descriptions = OH_AI_GetAllNNRTDeviceDescs(&count);
  for (size_t i = 0; descriptions != nullptr && i < count; ++i) {
    auto entry = OH_AI_GetElementOfNNRTDeviceDescs(descriptions, i);
    auto *name = OH_AI_GetNameFromNNRTDeviceDesc(entry);
    if (name != nullptr && std::strcmp(name, "HIAI_F") == 0) {
      device_id = OH_AI_GetDeviceIdFromNNRTDeviceDesc(entry);
      found = true;
    }
  }
  OH_AI_DestroyAllNNRTDeviceDescs(&descriptions);
  CHECK_FALLBACK(found);
  const float expected[] = {0, 0, 2, 5.5f, 3, 0, 0, 7.5f};
  for (int cycle = 0; cycle < 3; ++cycle) {
    auto context = std::make_shared<mindspore::Context>();
    context->SetThreadNum(2);
    context->SetThreadAffinity(0);
    auto nnrt = std::make_shared<mindspore::NNRTDeviceInfo>();
    nnrt->SetDeviceID(device_id);
    context->MutableDeviceInfo().push_back(nnrt);
    context->MutableDeviceInfo().push_back(std::make_shared<mindspore::CPUDeviceInfo>());
    mindspore::Model model;
    CHECK_FALLBACK(model.Build(argv[1], mindspore::ModelType::kMindIR, context).IsOk());
    auto inputs = model.GetInputs();
    CHECK_FALLBACK(inputs.size() == 1 && inputs[0].ElementNum() == 8);
    auto *data = static_cast<float *>(inputs[0].MutableData());
    CHECK_FALLBACK(data != nullptr);
    for (int i = 0; i < 8; ++i) data[i] = static_cast<float>(i - 4);
    int cpu = 0, delegate = 0;
    auto callback = [&](const auto &, const auto &, const mindspore::MSCallBackParam &param) {
      if (param.arch == 0) ++cpu;
      if (param.arch == 6) ++delegate;
      return true;
    };
    for (int repeat = 0; repeat < 3; ++repeat) {
      std::vector<mindspore::MSTensor> outputs;
      CHECK_FALLBACK(model.Predict(inputs, &outputs, nullptr, callback).IsOk());
      CHECK_FALLBACK(outputs.size() == 1 && outputs[0].ElementNum() == 8);
      auto *values = static_cast<const float *>(outputs[0].Data().get());
      CHECK_FALLBACK(values != nullptr);
      for (int i = 0; i < 8; ++i) CHECK_FALLBACK(std::isfinite(values[i]) && std::fabs(values[i] - expected[i]) < 1e-6f);
    }
    CHECK_FALLBACK(cpu > 0 && delegate == 0);
    std::printf("OFFLINE_BACKEND_FALLBACK cycle=%d cpu=%d delegate=%d reference_equal=1\n", cycle, cpu, delegate);
  }
  std::printf("OFFLINE_BACKEND_FALLBACK_PASS lifecycles=3 predictions=9\n");
  return 0;
}
