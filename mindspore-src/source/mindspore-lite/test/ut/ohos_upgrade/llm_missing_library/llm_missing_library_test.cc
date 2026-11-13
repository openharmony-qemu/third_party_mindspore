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
#include <cstring>
#include "include/c_api/llm_c.h"

extern "C" void *__real_dlopen(const char *name, int flags);
extern "C" void *__wrap_dlopen(const char *name, int flags) {
  // Force only the optional provider to be absent, regardless of host installs.
  if (name != nullptr && std::strcmp(name, "libmindspore-lite-turbo.so") == 0) {
    return nullptr;
  }
  return __real_dlopen(name, flags);
}

int main() {
  for (int i = 0; i < 3; ++i) {
    auto handle = OH_AI_LLMCreateSession();
    if (handle != nullptr) {
      OH_AI_LLMDestroy(handle);
      return 1;
    }
  }
  // LeakSanitizer also checks that the failed creations released their wrappers.
  return 0;
}
