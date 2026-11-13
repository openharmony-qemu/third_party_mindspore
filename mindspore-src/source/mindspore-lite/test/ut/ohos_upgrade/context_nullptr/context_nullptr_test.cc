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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "include/c_api/context_c.h"

namespace {
bool Matches(const char *actual, const char *expected) {
  bool equal = actual != nullptr && std::strcmp(actual, expected) == 0;
  std::free(const_cast<char *>(actual));
  return equal;
}
}  // namespace

int main() {
  auto device = OH_AI_DeviceInfoCreate(OH_AI_DEVICETYPE_CPU);
  if (device == nullptr) {
    return 1;
  }
  OH_AI_DeviceInfoSetProvider(device, "provider_before_null");
  OH_AI_DeviceInfoSetProviderDevice(device, "device_before_null");
  OH_AI_DeviceInfoSetProvider(device, nullptr);
  OH_AI_DeviceInfoSetProviderDevice(device, nullptr);
  bool passed = Matches(OH_AI_DeviceInfoGetProvider(device), "provider_before_null") &&
                Matches(OH_AI_DeviceInfoGetProviderDevice(device), "device_before_null");
  // Empty strings remain valid; the new checks only reject null pointers.
  OH_AI_DeviceInfoSetProvider(device, "");
  OH_AI_DeviceInfoSetProviderDevice(device, "");
  passed = Matches(OH_AI_DeviceInfoGetProvider(device), "") && passed;
  passed = Matches(OH_AI_DeviceInfoGetProviderDevice(device), "") && passed;
  OH_AI_DeviceInfoSetProvider(nullptr, "provider");
  OH_AI_DeviceInfoSetProviderDevice(nullptr, "device");
  OH_AI_DeviceInfoSetProvider(nullptr, nullptr);
  OH_AI_DeviceInfoSetProviderDevice(nullptr, nullptr);
  OH_AI_DeviceInfoDestroy(&device);
  passed = passed && device == nullptr;
  std::printf("CONTEXT_NULLPTR_%s\n", passed ? "PASS" : "FAIL");
  return passed ? 0 : 1;
}
