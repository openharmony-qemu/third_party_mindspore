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
// Arguments: repository test/resource directory, ml_face_isface or ml_ocr_cn, PATH or BUFFER.
// Reuses the existing model, NCHW input and header-prefixed golden output fixtures.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>
#include "include/api/context.h"
#include "include/api/model.h"

#define CHECK_MODEL(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line=%d: %s\n", __LINE__, #x); return 1; } } while (0)

int main(int argc, char **argv) {
  CHECK_MODEL(argc == 4);
  const std::string root(argv[1]);
  const std::string name(argv[2]);
  CHECK_MODEL(name == "ml_face_isface" || name == "ml_ocr_cn");
  const bool from_buffer = std::strcmp(argv[3], "BUFFER") == 0;
  CHECK_MODEL(from_buffer || std::strcmp(argv[3], "PATH") == 0);
  const auto path = root + "/" + name;
  std::ifstream golden_file(path + "0.output", std::ios::binary);
  uint32_t rank = 0;
  golden_file.read(reinterpret_cast<char *>(&rank), sizeof(rank));
  CHECK_MODEL(golden_file.good() && rank > 0 && rank < 8);
  size_t count = 1;
  for (uint32_t i = 0; i < rank; ++i) {
    uint32_t dim = 0;
    golden_file.read(reinterpret_cast<char *>(&dim), sizeof(dim));
    CHECK_MODEL(golden_file.good() && dim > 0 && dim <= 10000000 / count);
    count *= dim;
  }
  std::vector<float> golden(count);
  golden_file.read(reinterpret_cast<char *>(golden.data()), golden.size() * sizeof(float));
  CHECK_MODEL(golden_file.good() && golden_file.peek() == std::ifstream::traits_type::eof());
  std::ifstream model_file(path + ".ms", std::ios::binary);
  const std::vector<char> buffer((std::istreambuf_iterator<char>(model_file)), std::istreambuf_iterator<char>());
  CHECK_MODEL(!buffer.empty());
  float max_error = 0;
  for (int cycle = 0; cycle < 3; ++cycle) {
    auto context = std::make_shared<mindspore::Context>();
    context->SetThreadNum(2);
    context->SetThreadAffinity(0);
    auto cpu = std::make_shared<mindspore::CPUDeviceInfo>();
    cpu->SetEnableFP16(false);
    context->MutableDeviceInfo().push_back(cpu);
    mindspore::Model model;
    auto status = from_buffer ? model.Build(buffer.data(), buffer.size(), mindspore::ModelType::kMindIR, context)
                              : model.Build(path + ".ms", mindspore::ModelType::kMindIR, context);
    std::printf("LEGACY_BUILD model=%s source=%s cycle=%d status=%u\n", name.c_str(), argv[3], cycle,
                status.StatusCode());
    CHECK_MODEL(status.IsOk());
    auto inputs = model.GetInputs();
    CHECK_MODEL(inputs.size() == 1);
    if (name == "ml_ocr_cn") {
      CHECK_MODEL(model.Resize(inputs, {{1, 32, 512, 1}}).IsOk());
      inputs = model.GetInputs();
    }
    const auto shape = inputs[0].Shape();
    CHECK_MODEL(shape.size() == 4 && inputs[0].DataType() == mindspore::DataType::kNumberTypeFloat32);
    std::vector<float> input(inputs[0].ElementNum());
    std::ifstream input_file(path + "_0.input", std::ios::binary);
    input_file.read(reinterpret_cast<char *>(input.data()), input.size() * sizeof(float));
    CHECK_MODEL(input_file.good() && input_file.peek() == std::ifstream::traits_type::eof());
    auto *data = static_cast<float *>(inputs[0].MutableData());
    CHECK_MODEL(data != nullptr);
    const int64_t plane = shape[1] * shape[2];
    for (int64_t n = 0; n < shape[0]; ++n) {
      for (int64_t p = 0; p < plane; ++p) {
        for (int64_t c = 0; c < shape[3]; ++c) {
          data[(n * plane + p) * shape[3] + c] = input[(n * shape[3] + c) * plane + p];
        }
      }
    }
    for (int repeat = 0; repeat < 3; ++repeat) {
      std::vector<mindspore::MSTensor> outputs;
      CHECK_MODEL(model.Predict(inputs, &outputs).IsOk());
      CHECK_MODEL(outputs.size() == 1 && outputs[0].ElementNum() == static_cast<int64_t>(golden.size()));
      CHECK_MODEL(outputs[0].DataType() == mindspore::DataType::kNumberTypeFloat32);
      const auto *actual = static_cast<const float *>(outputs[0].Data().get());
      CHECK_MODEL(actual != nullptr);
      size_t failures = 0;
      for (size_t i = 0; i < golden.size(); ++i) {
        const float error = std::fabs(actual[i] - golden[i]);
        max_error = std::max(max_error, error);
        if (!std::isfinite(actual[i]) || !std::isfinite(golden[i]) || error > .01f + .01f * std::fabs(golden[i])) {
          if (failures++ < 3) std::printf("LEGACY_MISMATCH index=%zu actual=%.9g expected=%.9g\n", i, actual[i], golden[i]);
        }
      }
      CHECK_MODEL(failures == 0);
    }
  }
  std::printf("LEGACY_MODELS_PASS model=%s source=%s lifecycles=3 predictions=9 elements=%zu max_abs=%.9g "
              "rtol=.01 atol=.01\n", name.c_str(), argv[3], golden.size(), max_error);
  return 0;
}
