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
// OHOS integration regression. Link against a runtime with SUPPORT_NNRT_METAGRAPH.
// Arguments: an online NPU-compatible float32 .ms model, an existing writable directory.
// Only cache files created in a fresh mkdtemp child of that directory are modified.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include "include/api/context.h"
#include "include/api/model.h"
#include "include/c_api/model_c.h"

#define CHECK_CASE(condition)                                                    \
  do {                                                                         \
    if (!(condition)) {                                                        \
      std::fprintf(stderr, "FAIL line=%d: %s\n", __LINE__, #condition);             \
      return 1;                                                                \
    }                                                                          \
  } while (0)

namespace {
constexpr uint32_t kVersion = 210;
constexpr char kModelName[] = "upgrade_cache_probe";

bool SelectDevice(size_t *id) {
  size_t count = 0;
  auto descriptions = OH_AI_GetAllNNRTDeviceDescs(&count);
  bool found = false;
  for (size_t i = 0; descriptions != nullptr && i < count; ++i) {
    auto entry = OH_AI_GetElementOfNNRTDeviceDescs(descriptions, i);
    const auto *name = OH_AI_GetNameFromNNRTDeviceDesc(entry);
    if (!found && name != nullptr && std::strncmp(name, "NPU_", 4) == 0) {
      *id = OH_AI_GetDeviceIdFromNNRTDeviceDesc(entry);
      found = true;
    }
  }
  OH_AI_DestroyAllNNRTDeviceDescs(&descriptions);
  return found;
}

bool SameExtensions(const std::vector<mindspore::Extension> &left,
                    const std::vector<mindspore::Extension> &right) {
  if (left.size() != right.size()) return false;
  for (size_t i = 0; i < left.size(); ++i) {
    if (left[i].name != right[i].name || left[i].value != right[i].value) return false;
  }
  return true;
}

int Run(const char *model_path, const std::vector<char> &buffer, bool from_buffer,
        const std::shared_ptr<mindspore::Context> &context, std::vector<float> *result) {
  mindspore::Model model;
  const auto status = from_buffer ? model.Build(buffer.data(), buffer.size(), mindspore::ModelType::kMindIR, context)
                                  : model.Build(model_path, mindspore::ModelType::kMindIR, context);
  std::printf("CACHE_BUILD source=%s status=%u\n", from_buffer ? "buffer" : "path", status.StatusCode());
  CHECK_CASE(status.IsOk());
  auto inputs = model.GetInputs();
  CHECK_CASE(!inputs.empty());
  for (size_t i = 0; i < inputs.size(); ++i) {
    CHECK_CASE(inputs[i].DataType() == mindspore::DataType::kNumberTypeFloat32);
    auto *data = static_cast<float *>(inputs[i].MutableData());
    CHECK_CASE(data != nullptr && inputs[i].ElementNum() > 0);
    for (int64_t j = 0; j < inputs[i].ElementNum(); ++j) {
      data[j] = static_cast<float>((j * 17 + i * 7) % 251) / 251.0f;
    }
  }
  int delegates = 0;
  int cpu = 0;
  auto callback = [&](const auto &, const auto &, const mindspore::MSCallBackParam &param) {
    if (param.arch == 6) ++delegates;
    if (param.arch == 0) ++cpu;
    return true;
  };
  for (int repeat = 0; repeat < 3; ++repeat) {
    std::vector<mindspore::MSTensor> outputs;
    CHECK_CASE(model.Predict(inputs, &outputs, nullptr, callback).IsOk());
    CHECK_CASE(!outputs.empty());
    std::vector<float> values;
    for (const auto &tensor : outputs) {
      CHECK_CASE(tensor.DataType() == mindspore::DataType::kNumberTypeFloat32);
      auto *data = static_cast<const float *>(tensor.Data().get());
      CHECK_CASE(data != nullptr && tensor.ElementNum() > 0);
      for (int64_t i = 0; i < tensor.ElementNum(); ++i) {
        CHECK_CASE(std::isfinite(data[i]));
        values.push_back(data[i]);
      }
    }
    if (repeat == 0) *result = values;
    CHECK_CASE(values == *result);
  }
  std::printf("CACHE_EXECUTION delegate=%d cpu=%d\n", delegates, cpu);
  CHECK_CASE(delegates > 0);
  return 0;
}

int Corrupt(const std::string &cache_path) {
  // This exact file belongs to the fresh directory created below; never walk a user cache tree.
  const auto path = cache_path + "/" + kModelName + "0.nncache";
  struct stat state {};
  CHECK_CASE(lstat(path.c_str(), &state) == 0 && S_ISREG(state.st_mode) && state.st_size > 6);
  const int file = open(path.c_str(), O_WRONLY | O_TRUNC | O_NOFOLLOW);
  CHECK_CASE(file >= 0);
  const auto written = write(file, "BROKEN", 6);
  const int closed = close(file);
  CHECK_CASE(written == 6 && closed == 0);
  std::printf("CACHE_CORRUPTED before=%lld after=6\n", static_cast<long long>(state.st_size));
  return 0;
}
}  // namespace

int main(int argc, char **argv) {
  CHECK_CASE(argc == 3);
  size_t device_id = 0;
  CHECK_CASE(SelectDevice(&device_id));
  std::ifstream file(argv[1], std::ios::binary);
  CHECK_CASE(file.good());
  const std::vector<char> buffer((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  CHECK_CASE(!buffer.empty());
  std::string cache_path = std::string(argv[2]) + "/cache_recovery_XXXXXX";
  CHECK_CASE(mkdtemp(cache_path.data()) != nullptr);
  auto library = dlopen("libneural_network_runtime.so", RTLD_NOW | RTLD_LOCAL);
  CHECK_CASE(library != nullptr);
  using HasCache = bool (*)(const char *, const char *, uint32_t);
  auto has_cache = reinterpret_cast<HasCache>(dlsym(library, "OH_NNModel_HasCache"));
  CHECK_CASE(has_cache != nullptr && !has_cache(cache_path.c_str(), kModelName, kVersion));
  auto context = std::make_shared<mindspore::Context>();
  context->SetThreadNum(2);
  context->SetThreadAffinity(0);
  auto device = std::make_shared<mindspore::NNRTDeviceInfo>();
  device->SetDeviceID(device_id);
  const auto extension = [](const std::string &name, const std::string &value) {
    return mindspore::Extension{name, std::vector<uint8_t>(value.begin(), value.end())};
  };
  const std::vector<mindspore::Extension> original = {
    extension("CachePath", cache_path), extension("CacheVersion", std::to_string(kVersion)),
    extension("ModelName", kModelName)};
  device->SetExtensions(original);
  context->MutableDeviceInfo().push_back(device);
  context->MutableDeviceInfo().push_back(std::make_shared<mindspore::CPUDeviceInfo>());
  std::vector<float> baseline;
  CHECK_CASE(Run(argv[1], buffer, false, context, &baseline) == 0);
  for (const bool from_buffer : {false, true}) {
    // A healthy hit and the damaged-cache attempt use the very same caller context.
    if (!has_cache(cache_path.c_str(), kModelName, kVersion)) {
      std::vector<float> reseeded;
      CHECK_CASE(Run(argv[1], buffer, false, context, &reseeded) == 0 && reseeded == baseline);
    }
    CHECK_CASE(has_cache(cache_path.c_str(), kModelName, kVersion));
    mindspore::Model missing_model;
    CHECK_CASE(!missing_model.Build(std::string(argv[1]) + ".missing", mindspore::ModelType::kMindIR,
                                   context).IsOk());
    CHECK_CASE(SameExtensions(device->GetExtensions(), original));
    std::printf("CACHE_SOURCE_ERROR rejected=1\n");
    std::vector<float> healthy;
    CHECK_CASE(Run(argv[1], buffer, from_buffer, context, &healthy) == 0 && healthy == baseline);
    CHECK_CASE(Corrupt(cache_path) == 0);
    CHECK_CASE(has_cache(cache_path.c_str(), kModelName, kVersion));
    std::vector<float> recovered;
    CHECK_CASE(Run(argv[1], buffer, from_buffer, context, &recovered) == 0 && recovered == baseline);
    CHECK_CASE(SameExtensions(device->GetExtensions(), original));
    std::printf("CACHE_RECOVERED source=%s caller_context_unchanged=1 baseline_equal=1\n",
                from_buffer ? "buffer" : "path");
  }
  dlclose(library);
  std::printf("CACHE_RECOVERY_PASS elements=%zu\n", baseline.size());
  return 0;
}
