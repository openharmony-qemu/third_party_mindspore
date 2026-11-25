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
// Argument: arithmetic_hetero_4d.ms (Add -> Mul -> Add -> Relu, input [2,1,1,4]).
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include "include/api/context.h"
#include "include/api/model.h"

namespace {
constexpr int kWorkers = 4;
constexpr int kModels = 6;
constexpr int kRepeats = 4;

bool RunWorker(const char *path, int worker) {
  const float bias[] = {1, -2, .5f, 4};
  const float scale[] = {2, 3, -1, .5f};
  for (int cycle = 0; cycle < kModels; ++cycle) {
    auto context = std::make_shared<mindspore::Context>();
    context->SetThreadNum(2);
    context->SetThreadAffinity(0);
    context->MutableDeviceInfo().push_back(std::make_shared<mindspore::CPUDeviceInfo>());
    mindspore::Model model;
    if (!model.Build(path, mindspore::ModelType::kMindIR, context).IsOk()) return false;
    auto inputs = model.GetInputs();
    if (inputs.size() != 1 || inputs[0].ElementNum() != 8) return false;
    auto *input = static_cast<float *>(inputs[0].MutableData());
    if (input == nullptr) return false;
    for (int repeat = 0; repeat < kRepeats; ++repeat) {
      const int offset = worker + cycle + repeat;
      for (int i = 0; i < 8; ++i) input[i] = static_cast<float>(i - 4 + offset);
      std::vector<mindspore::MSTensor> outputs;
      if (!model.Predict(inputs, &outputs).IsOk() || outputs.size() != 1 || outputs[0].ElementNum() != 8) {
        return false;
      }
      auto *output = static_cast<const float *>(outputs[0].Data().get());
      if (output == nullptr) return false;
      for (int i = 0; i < 8; ++i) {
        const float original_input = static_cast<float>(i - 4 + offset);
        const float expected = std::fmax(0.f, (original_input + bias[i % 4]) * scale[i % 4] + bias[i % 4]);
        if (!std::isfinite(output[i]) || std::fabs(output[i] - expected) > 1e-6f) return false;
      }
    }
  }
  return true;
}
}  // namespace

int main(int argc, char **argv) {
  if (argc != 2) return 1;
  std::mutex mutex;
  std::condition_variable ready_condition;
  std::condition_variable start_condition;
  int ready = 0;
  bool start = false;
  std::atomic<int> completed{0};
  std::vector<std::thread> workers;
  for (int worker = 0; worker < kWorkers; ++worker) {
    workers.emplace_back([&, worker] {
      {
        std::unique_lock<std::mutex> lock(mutex);
        ++ready;
        ready_condition.notify_one();
        start_condition.wait(lock, [&] { return start; });
      }
      if (RunWorker(argv[1], worker)) ++completed;
    });
  }
  {
    std::unique_lock<std::mutex> lock(mutex);
    ready_condition.wait(lock, [&] { return ready == kWorkers; });
    start = true;
  }
  start_condition.notify_all();
  for (auto &worker : workers) worker.join();
  if (completed != kWorkers) {
    std::fprintf(stderr, "CONCURRENT_MODELS_FAIL completed=%d\n", completed.load());
    return 1;
  }
  std::printf("CONCURRENT_MODELS_PASS workers=%d models=%d predictions=%d values=%d\n", kWorkers,
              kWorkers * kModels, kWorkers * kModels * kRepeats, kWorkers * kModels * kRepeats * 8);
  return 0;
}
