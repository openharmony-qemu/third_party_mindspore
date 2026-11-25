/**
 * Copyright 2021-2024 Huawei Technologies Co., Ltd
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

#include "src/litert/cxx_api/model/model_impl.h"
#include <fstream>
#include <cmath>
#include <sstream>
#include <unordered_map>
#include <memory>
#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include "include/api/types.h"
#include "include/api/context.h"
#include "src/litert/inner_allocator.h"
#include "src/litert/cxx_api/converters.h"
#include "src/litert/cxx_api/graph/graph_data.h"
#include "src/litert/cxx_api/tensor/tensor_impl.h"
#include "src/litert/cxx_api/tensor_utils.h"
#include "src/common/log_adapter.h"
#include "src/litert/lite_session.h"
#include "src/litert/model_manager.h"
#include "src/common/file_utils.h"
#include "src/litert/delegate/nnrt/nnrt_wrapper.h"
#include "src/common/utils.h"
#if defined(ENABLE_PRE_INFERENCE) && defined(__linux__) && !defined(Debug)
#include "src/common/random_data_generator.h"
#endif
#include "src/common/config_file.h"
#include "src/litert/cpu_info.h"
#include "src/litert/pack_weight_manager.h"
#ifdef SUPPORT_NNRT_METAGRAPH
#include "src/litert/cache_session.h"
#include "src/litert/delegate/nnrt/extension_options_parser.h"
#endif

#include "nlohmann/json.hpp"
namespace mindspore {
namespace {
const char *const kExecutionPlan = "execution_plan";
constexpr size_t kMaxSectionNum = 100;
constexpr size_t kMaxConfigNumPerSection = 1000;
constexpr auto kSharingWorkspaceSection = "inner_common";  // don't support external user configuration
constexpr auto kSharingWorkspaceKey = "inner_sharing_workspace";
constexpr auto kSharingWorkspaceValue = "true";
constexpr auto kBuildSection = "build_session";
constexpr auto kObfRatioKey = "obf_ratio";
constexpr auto kObfNodeName = "obf_op-obf_mul";
constexpr size_t kDataIndex = 1;
constexpr float FloatMSEC = 1000.0f;
constexpr int DSPTid = 20;
constexpr int PNNATid = 60;
constexpr int kJsonIndentSpaces = 4;
#if defined(ENABLE_PRE_INFERENCE) && defined(__linux__) && !defined(Debug)
constexpr auto kCommonSection = "common";  // support external user configuration
constexpr auto kEnablePreInferenceKey = "enable_pre_inference";
constexpr auto kEnablePreInferenceValue = "true";
#endif
}  // namespace
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

bool ModelImpl::IsEnableModelSharing(const std::string &model_path) {
  const std::set<std::string> &model_path_set = ModelManager::GetInstance().GetModelPath();
  return (model_path_set.find(model_path) != model_path_set.end());
}

bool ModelImpl::IsEnableModelSharing(const std::pair<const void *, size_t> &model_buff) {
  const std::set<std::pair<const void *, size_t>> &model_buff_set = ModelManager::GetInstance().GetModelBuff();
  return (model_buff_set.find(model_buff) != model_buff_set.end());
}

void ModelImpl::SetPredictPara(const char *predict_config) { predict_config_ = predict_config; }

CreateTrainSessionProto *CreateTrainSessionCallbackHolder(CreateTrainSessionProto *proto) {
  static CreateTrainSessionProto *proto_ = nullptr;
  if (proto != nullptr) {
    proto_ = proto;
  }
  return proto_;
}

#if defined(ENABLE_PRE_INFERENCE) && defined(__linux__) && !defined(Debug)
Status ModelImpl::BuildAndRun(const void *model_data, size_t data_size, ModelType model_type,
                              const std::shared_ptr<Context> &model_context) {
  Status ret = this->Build(model_data, data_size, model_type, model_context);
  if (ret != kSuccess) {
    return ret;
  }
  for (auto &tensor : this->GetInputs()) {
    if (tensor.Shape().empty() || tensor.DataSize() == 0 ||
        std::find(tensor.Shape().begin(), tensor.Shape().end(), -1) != tensor.Shape().end()) {
      return kSuccess;
    }
    auto status = lite::GenRandomData(&tensor);
    if (status != RET_OK) {
      return kLiteError;
    }
  }
  ret = this->Predict(nullptr, nullptr);
  if (ret != kSuccess) {
    return ret;
  }
  return kSuccess;
}

Status ModelImpl::BuildAndRun(const std::string &model_path, ModelType model_type,
                              const std::shared_ptr<Context> &model_context) {
  Status ret = this->Build(model_path, model_type, model_context);
  if (ret != kSuccess) {
    return ret;
  }
  for (auto &tensor : this->GetInputs()) {
    if (tensor.Shape().empty() || tensor.DataSize() == 0 ||
        std::find(tensor.Shape().begin(), tensor.Shape().end(), -1) != tensor.Shape().end()) {
      return kSuccess;
    }
    auto status = lite::GenRandomData(&tensor);
    if (status != RET_OK) {
      return kLiteError;
    }
  }
  ret = this->Predict(nullptr, nullptr);
  if (ret != kSuccess) {
    return ret;
  }
  return kSuccess;
}

Status ModelImpl::BuildAndRun() {
  Status ret = this->Build();
  if (ret != kSuccess) {
    return ret;
  }
  for (auto &tensor : this->GetInputs()) {
    if (tensor.Shape().empty() || tensor.DataSize() == 0 ||
        std::find(tensor.Shape().begin(), tensor.Shape().end(), -1) != tensor.Shape().end()) {
      return kSuccess;
    }
    auto status = lite::GenRandomData(&tensor);
    if (status != RET_OK) {
      return kLiteError;
    }
  }
  ret = this->Predict(nullptr, nullptr);
  if (ret != kSuccess) {
    return ret;
  }
  return kSuccess;
}

bool ModelImpl::IsEnablePreInference() {
  if (config_info_.find(kCommonSection) == config_info_.end()) {
    return false;
  }
  auto common_config = config_info_.at(kCommonSection);
  if (common_config.find(kEnablePreInferenceKey) == common_config.end()) {
    return false;
  }
  return common_config.at(kEnablePreInferenceKey) == kEnablePreInferenceValue;
}
#endif
Status ModelImpl::Build(const void *model_data, size_t data_size, ModelType model_type,
                        const std::shared_ptr<Context> &ms_context) {
  if (session_ != nullptr) {
    MS_LOG(ERROR) << "Model has been called Build";
    return kLiteModelRebuild;
  }
  if (model_data == nullptr) {
    MS_LOG(ERROR) << "The input model buffer is nullptr.";
    return kLiteNullptr;
  }
  if (data_size == 0) {
    MS_LOG(ERROR) << "The input model buffer size is 0.";
    return kLiteInputParamInvalid;
  }
  if (!PlatformInstructionSetSupportCheck()) {
    MS_LOG(ERROR) << "The platform exist don't support's instruction.";
    return kLiteNotSupport;
  }

  context_ = ms_context;
  bool model_sharing_flag = IsEnableModelSharing(std::make_pair(model_data, data_size));
  if (model_sharing_flag) {
    auto ret = UpdateConfig(kSharingWorkspaceSection, std::make_pair(kSharingWorkspaceKey, kSharingWorkspaceValue));
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "UpdateConfig " << kSharingWorkspaceKey << " failed.";
      return ret;
    }
  }
  auto session = std::shared_ptr<lite::LiteSession>(CreateLiteSession(ContextUtils::Convert(ms_context.get())));
  if (session == nullptr) {
    MS_LOG(ERROR) << "Allocate session failed.";
    return kLiteNullptr;
  }

  auto ret = session->LoadModelAndCompileByBuf(static_cast<const char *>(model_data), model_type, data_size);
#ifdef SUPPORT_NNRT_METAGRAPH
  auto *cache_session = dynamic_cast<lite::CacheSession *>(session.get());
  if (ret != RET_OK && cache_session != nullptr && cache_session->CacheRestoreFailed()) {
    MS_LOG(WARNING) << "Restore cache failed; retry model compilation once without cache.";
    session.reset();
    session.reset(CreateLiteSession(ContextUtils::Convert(ms_context.get()), false));
    if (session == nullptr) {
      return kLiteNullptr;
    }
    ret = session->LoadModelAndCompileByBuf(static_cast<const char *>(model_data), model_type, data_size);
  }
#endif
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init session failed";
    return kLiteError;
  }

  session_.swap(session);
  MS_LOG(DEBUG) << "Build model success.";
  return kSuccess;
}

Status ModelImpl::Build(const std::string &model_path, ModelType model_type,
                        const std::shared_ptr<Context> &ms_context) {
  MS_LOG(DEBUG) << "Build model begin.";
  if (MS_UNLIKELY(session_ != nullptr)) {
    MS_LOG(ERROR) << "Model has been Built!";
    return kLiteModelRebuild;
  }
  if (!PlatformInstructionSetSupportCheck()) {
    MS_LOG(ERROR) << "The platform exist don't support's instruction!";
    return kLiteNotSupport;
  }

  bool model_sharing_flag = IsEnableModelSharing(model_path);
  if (model_sharing_flag) {
    auto ret = UpdateConfig(kSharingWorkspaceSection, std::make_pair(kSharingWorkspaceKey, kSharingWorkspaceValue));
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "UpdateConfig " << kSharingWorkspaceKey << " failed.";
      return ret;
    }
  }
  auto session = std::shared_ptr<lite::LiteSession>(CreateLiteSession(ContextUtils::Convert(ms_context.get())));
  if (session == nullptr) {
    MS_LOG(ERROR) << "Allocate session failed.";
    return kLiteNullptr;
  }

  auto ret = session->LoadModelAndCompileByPath(model_path, model_type);
#ifdef SUPPORT_NNRT_METAGRAPH
  auto *cache_session = dynamic_cast<lite::CacheSession *>(session.get());
  if (ret != RET_OK && cache_session != nullptr && cache_session->CacheRestoreFailed()) {
    MS_LOG(WARNING) << "Restore cache failed; retry model compilation once without cache.";
    session.reset();
    session.reset(CreateLiteSession(ContextUtils::Convert(ms_context.get()), false));
    if (session == nullptr) {
      return kLiteNullptr;
    }
    ret = session->LoadModelAndCompileByPath(model_path, model_type);
  }
#endif
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init session failed";
    return kLiteError;
  }

  session_.swap(session);
  MS_LOG(DEBUG) << "Build model success.";
  return kSuccess;
}

Status ModelImpl::Build() {
  if (session_ != nullptr) {
    MS_LOG(ERROR) << "Model has been called Build";
    return kLiteModelRebuild;
  }
  MS_LOG(DEBUG) << "Start build model.";
  if (graph_ == nullptr || graph_->graph_data_ == nullptr) {
    MS_LOG(ERROR) << "Invalid graph.";
    return kLiteNullptr;
  }

  if (context_ == nullptr) {
    MS_LOG(ERROR) << "Invalid context.";
    return kLiteNullptr;
  }

  if (!PlatformInstructionSetSupportCheck()) {
    MS_LOG(ERROR) << "The platform exist don't support's instruction.";
    return kLiteNotSupport;
  }

  auto inner_context = ContextUtils::Convert(context_.get());
  if (inner_context == nullptr) {
    MS_LOG(ERROR) << "Failed to convert Context to Lite Context";
    return kLiteNullptr;
  }

  auto create_callback = CreateTrainSessionCallbackHolder();
  if (create_callback != nullptr) {
    auto train_context = ContextUtils::Convert(context_.get());
    if (train_context == nullptr) {
      MS_LOG(ERROR) << "Failed to convert Context to Lite Context for train.";
      return kLiteNullptr;
    }

    auto session = create_callback(graph_->graph_data_, cfg_, train_context);
    if (session != nullptr) {
      session_ = session;
      MS_LOG(DEBUG) << "Build model success.";
      if (ModelDeObfuscate() != RET_OK) {
        MS_LOG(ERROR) << "Model deobfuscate failed.";
        return kLiteError;
      }
      return kSuccess;
    }
  }

  auto model = graph_->graph_data_->lite_model();
  if (model == nullptr || model->buf == nullptr) {
    MS_LOG(ERROR) << "Lite model has been freed.";
    return kLiteError;
  }

  auto session = std::shared_ptr<lite::LiteSession>(CreateLiteSession(inner_context));
  if (session == nullptr) {
    MS_LOG(ERROR) << "Allocate session failed.";
    return kLiteNullptr;
  }
  std::string model_id;
  std::string runner_id;
  auto model_buf = model->buf;
  auto model_size = model->buf_size_;
  auto is_shared_weight = false;
  auto status = lite::PackWeightManager::GetInstance()->InitPackWeightManager(model_buf, model_size, &model_id,
                                                                              &runner_id, &config_info_);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "InitPackWeightByBuf failed.";
    return kLiteError;
  }
  // free in PackWeight
  auto new_model_buf =
    lite::PackWeightManager::GetInstance()->GetSharedModelBuf(model_buf, model_id, &config_info_, &is_shared_weight);
  if (new_model_buf == nullptr) {
    MS_LOG(ERROR) << "get shared model buf is nullptr.";
    return kLiteNullptr;
  }
  model->buf = new_model_buf;
  session->SetModelId(model_id);
  auto ret = session->CompileGraph(model.get());
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Build model failed.";
    return static_cast<StatusCode>(ret);
  }
  model->buf = model_buf;
  session_.swap(session);
  MS_LOG(DEBUG) << "Build model success.";
  if (ModelDeObfuscate() != RET_OK) {
    MS_LOG(ERROR) << "Model deobfuscate failed.";
    return kLiteError;
  }
  return kSuccess;
}

static void ResetTensorData(std::vector<void *> old_data, const std::vector<lite::Tensor *> &tensors) {
  for (size_t j = 0; j < old_data.size(); j++) {
    tensors.at(j)->set_data(old_data.at(j), tensors.at(j)->own_data());
  }
}

Status ModelImpl::RunGraph(const MSKernelCallBack &before, const MSKernelCallBack &after) {
  lite::KernelCallBack before_call_back = nullptr;
  lite::KernelCallBack after_call_back = nullptr;
  if (before != nullptr) {
    before_call_back = [&](const std::vector<mindspore::lite::Tensor *> &before_inputs,
                           const std::vector<mindspore::lite::Tensor *> &before_outputs,
                           const MSCallBackParam &call_param) {
      std::vector<MSTensor> inputs = LiteTensorsToMSTensors(before_inputs);
      std::vector<MSTensor> outputs = LiteTensorsToMSTensors(before_outputs);
      return before(inputs, outputs, call_param);
    };
  }

  if (after != nullptr) {
    after_call_back = [&](const std::vector<mindspore::lite::Tensor *> &before_inputs,
                          const std::vector<mindspore::lite::Tensor *> &before_outputs,
                          const MSCallBackParam &call_param) {
      std::vector<MSTensor> inputs = LiteTensorsToMSTensors(before_inputs);
      std::vector<MSTensor> outputs = LiteTensorsToMSTensors(before_outputs);
      return after(inputs, outputs, call_param);
    };
  }
  session_->SetPredictParaSession(predict_config_);
  auto ret = session_->RunGraph(before_call_back, after_call_back);
  return static_cast<StatusCode>(ret);
}

bool ModelImpl::IsTrainModel() { return (graph_ && graph_->graph_data_ && graph_->graph_data_->IsTrainModel()); }

Status ModelImpl::LoadConfig(const std::string &config_path) {
  if (session_ != nullptr) {
    MS_LOG(ERROR) << "Model has been called Build, please call LoadConfig before Build.";
    return kLiteError;
  }
  std::map<std::string, std::map<std::string, std::string>> all_config_info;
  int ret = lite::GetAllSectionInfoFromConfigFile(config_path, &all_config_info);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "GetAllSectionInfoFromConfigFile fail!ret: " << ret;
    return kLiteError;
  }
  std::map<std::string, std::string> config_info = all_config_info[kExecutionPlan];
  if (config_info.empty()) {
    MS_LOG(WARNING) << "No valid execution plan info in config file.";
    return kSuccess;
  }

  auto parse_ret = lite::ParserMultiExecutionPlan(&config_info, &execution_plan_, &hete_execution_plan_);

  if (parse_ret != RET_OK) {
    MS_LOG(ERROR) << "LoadConfig failed: please use 'backend:CPU' only";
    xpu_backend_set_ = false;
    return kLiteError;
  }
  original_hete_execution_plan_ = hete_execution_plan_;
  config_info_ = all_config_info;
  MS_LOG(DEBUG) << "LoadConfig succeeded - loaded " << hete_execution_plan_.size()
               << " heterogeneous execution plan(s)";
  return kSuccess;
}

Status ModelImpl::UpdateConfig(const std::string &section, const std::pair<std::string, std::string> &config) {
  auto iter = config_info_.find(section);
  if (iter == config_info_.end()) {
    if (config_info_.size() >= kMaxSectionNum) {
      MS_LOG(ERROR) << "config too many sections!";
      return kLiteError;
    }
    config_info_[section][config.first] = config.second;
    return kSuccess;
  }
  if (iter->second.size() >= kMaxConfigNumPerSection) {
    MS_LOG(ERROR) << "config too many items!";
    return kLiteError;
  }
  iter->second[config.first] = config.second;
  return kSuccess;
}

std::string ModelImpl::GetConfig(const std::string &section, const std::string &key) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto iter = config_info_.find(section);
  if (iter == config_info_.end()) {
    return "";
  }
  auto elem_iter = iter->second.find(key);
  if (elem_iter == iter->second.end()) {
    return "";
  }
  return elem_iter->second;
}

Status ModelImpl::ExportTraceData(const std::vector<KernelInfo> &kernel_infos, uint64_t first_op_start_time) {
  std::vector<nlohmann::json> trace_events;
  auto pid = lite::GetCurrentPid();
  for (const auto &kernel : kernel_infos) {
    uint64_t relative_start_time = kernel.start_time - first_op_start_time;
    uint64_t relative_end_time = kernel.end_time - first_op_start_time;
    uint64_t op_time = relative_end_time - relative_start_time;
    std::string backend;
    switch (kernel.arch) {
      case kernel::kCPU:
        backend = "CPU";
        break;
      case kernel::kGPU:
        backend = "GPU";
        break;
      case kernel::kDSP:
        backend = "DSP";
        break;
      case kernel::kDelegate:
        backend = "NPU";
        break;
      default:
        backend = "Unknown!";
        break;
    }
    nlohmann::json event;
    event["name"] = kernel.name + "[" + std::to_string(op_time / FloatMSEC) + "ms]";
    event["ph"] = "X";
    event["ts"] = relative_start_time;
    event["dur"] = op_time;
    event["pid"] = pid;
    event["tid"] = kernel.tid;
    event["cat"] = "Operator";
    nlohmann::json input_shapes_json = nlohmann::json::array();
    std::transform(kernel.input_shape.begin(), kernel.input_shape.end(), std::back_inserter(input_shapes_json),
                   [](const std::vector<int64_t> &shape) { return lite::ShapeVectorToStr(shape); });
    nlohmann::json input_dtypes_json = nlohmann::json::array();
    std::transform(kernel.input_dtype.begin(), kernel.input_dtype.end(), std::back_inserter(input_dtypes_json),
                   [](const DataType &dtype) { return lite::DataTypeToString(dtype); });
    event["args"] = {{"start_time", relative_start_time},
                     {"end_time", relative_end_time},
                     {"backend", backend},
                     {"op_type", kernel.type},
                     {"input_shapes", input_shapes_json},
                     {"input_dtypes", input_dtypes_json}};
    trace_events.push_back(event);
  }
  nlohmann::json output_json;
  output_json["traceEvents"] = trace_events;
  std::string filename = std::to_string(first_op_start_time) + "_tracing.json";
  std::ofstream json_file(filename);
  if (json_file.is_open()) {
    json_file << output_json.dump(kJsonIndentSpaces);
    json_file.close();
    MS_LOG(INFO) << "Trace file generated: " << filename;
  } else {
    MS_LOG(ERROR) << "Failed to open trace file: " << filename;
    return kLiteError;
  }
  return kSuccess;
}

Status ModelImpl::RunGraphWithTracing() {
  MSKernelCallBack before = nullptr;
  MSKernelCallBack after = nullptr;
  std::vector<KernelInfo> kernel_infos;
  std::unordered_map<std::string, uint64_t> op_start_times;
  uint64_t first_op_start_time = 0;
  bool first_op_set = false;
  before = [&](const std::vector<mindspore::MSTensor> &before_inputs,
               const std::vector<mindspore::MSTensor> &before_outputs, const MSCallBackParam &call_param) {
    if (before_inputs.empty()) {
      MS_LOG(INFO) << "The num of beforeInputs is empty";
    }
    if (before_outputs.empty()) {
      MS_LOG(INFO) << "The num of beforeOutputs is empty";
    }
    auto op_start_time = lite::GetTimeUs();
    std::string op_name = call_param.node_name;
    if (!first_op_set) {
      first_op_start_time = op_start_time;
      first_op_set = true;
    }
    op_start_times[op_name] = op_start_time;
    return true;
  };
  after = [&](const std::vector<mindspore::MSTensor> &after_inputs,
              const std::vector<mindspore::MSTensor> &after_outputs, const MSCallBackParam &call_param) {
    if (after_inputs.empty()) {
      MS_LOG(INFO) << "The num of afterInputs is empty";
    }
    if (after_outputs.empty()) {
      MS_LOG(INFO) << "The num of afterOutputs is empty";
    }
    std::string op_name = call_param.node_name;
    std::string op_type = call_param.node_type;
    auto arch = call_param.arch;
    auto it = op_start_times.find(op_name);
    if (it != op_start_times.end()) {
      uint64_t op_start_time = it->second;
      auto op_end_time = lite::GetTimeUs();
      std::vector<std::vector<int64_t>> input_shapes;
      std::vector<DataType> input_dtypes;
      for (const auto &input : after_inputs) {
        input_shapes.push_back(input.Shape());
        input_dtypes.push_back(input.DataType());
      }
      int tid;
      if (arch == kernel::kDSP) {
        tid = DSPTid;
      } else if (arch == kernel::kDelegate) {
        tid = PNNATid;
      } else {
        tid = lite::GetCurrentTid();
      }
      kernel_infos.push_back({op_name, op_type, arch, op_start_time, op_end_time, input_shapes, input_dtypes, tid});
      op_start_times.erase(it);
    }
    return true;
  };
  auto result = RunGraph(before, after);
  if (result == kSuccess) {
    auto ret = ExportTraceData(kernel_infos, first_op_start_time);
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "Failed to export trace data!";
      return ret;
    }
  }
  return result;
}

Status ModelImpl::Predict(const std::vector<MSTensor> &inputs, std::vector<MSTensor> *outputs,
                          const MSKernelCallBack &before, const MSKernelCallBack &after) {
  MS_CHECK_TRUE_MSG(session_ != nullptr, kLiteNullptr, "Model has not been Built, or Model Build failed!");
  MS_CHECK_TRUE_MSG(outputs != nullptr, kLiteError, "outputs is nullptr!");
  auto input_tensors = session_->GetInputs();
  MS_CHECK_TRUE_MSG(!input_tensors.empty(), kLiteError, "Failed to get input tensor!");
  if (input_tensors.size() != inputs.size()) {
    MS_LOG(ERROR) << "Wrong input size " << inputs.size() << ", session input tensor size " << input_tensors.size();
    return kLiteError;
  }

  size_t inputs_size = input_tensors.size();
  std::vector<void *> old_data(inputs_size);
  for (size_t i = 0; i < inputs_size; i++) {
    old_data[i] = input_tensors.at(i)->data();
  }

  for (size_t i = 0; i < inputs_size; i++) {
    auto input = input_tensors.at(i);
    auto user_input = inputs.at(i);
    if (predict_config_ == nullptr && user_input.DataType() != static_cast<enum DataType>(input->data_type())) {
      ResetTensorData(old_data, input_tensors);
      MS_LOG(ERROR) << "Tensor " << user_input.Name() << " has a different data type from input" << input->tensor_name()
                    << ".";
      return kLiteInputTensorError;
    }
    if (user_input.Data() == nullptr) {
      ResetTensorData(old_data, input_tensors);
      MS_LOG(ERROR) << "Tensor " << user_input.Name() << " has no data.";
      return kLiteInputTensorError;
    }
    if (user_input.Name() == "MindDataTensor") {
      MS_LOG(ERROR) << "MindDataTensor is not supported since 2.8.0";
      return kLiteInputTensorError;
    }
    if (user_input.Name() != input->tensor_name()) {
      MS_LOG(WARNING) << "Tensor " << user_input.Name() << " has a different name from input" << input->tensor_name()
                      << ".";
    }
    if (input->data_type() == kObjectTypeString) {
#ifndef STRING_KERNEL_CLIP
      std::vector<int32_t> shape = TruncateShape(user_input.Shape(), input->data_type(), user_input.DataSize(), false);
      if (shape.empty() && !(user_input.Shape().empty())) {
        ResetTensorData(old_data, input_tensors);
        MS_LOG(ERROR) << "Input dims of tensor " << user_input.Name() << " is invalid.";
        return kLiteParamInvalid;
      }
      input->set_shape(shape);
      input->set_data(user_input.MutableData());
#else
      MS_LOG(ERROR) << unsupport_string_tensor_log;
      return kLiteError;
#endif
    } else {
      if (user_input.MutableData() != input->data()) {
        if (predict_config_ == nullptr && input->Size() != user_input.DataSize()) {
          ResetTensorData(old_data, input_tensors);
#ifndef ENABLE_LITE_ACL
          if (predict_config_ == nullptr) {
            MS_LOG(ERROR) << "Tensor " << user_input.Name() << " has wrong data size.";
            return kLiteInputTensorError;
          }
#else
          MS_LOG(WARNING) << "Please check tensor " << user_input.Name()
                          << " has been modified data size by DVPP method.";
          std::vector<int> truncate_shape = {static_cast<int>(user_input.DataSize())};
          input->set_shape(truncate_shape);
#endif
        }
        if (user_input.allocator() == input->allocator()) {
          input->set_data(user_input.MutableData());
          input->set_own_data(false);
        } else {
          void *user_data = user_input.MutableData();
          if (user_data == nullptr) {
            MS_LOG(ERROR) << "user data is nullptr";
            return kLiteNullptr;
          }
          void *input_data = input->MutableData();
          if (input_data == nullptr) {
            MS_LOG(ERROR) << "input data is nullptr";
            return kLiteNullptr;
          }
          if (user_input.DataSize() != input->Size()) {
            MS_LOG(ERROR) << "The size of the user-provided input data does not match the modle's expected input size";
            return kLiteInputParamInvalid;
          }
          memcpy(input_data, user_data, input->Size());
        }
      } else if (predict_config_ != nullptr) {
        MS_LOG(ERROR) << "Aipp must predict by create tensor!!!";
        return kLiteParamInvalid;
      }
    }
  }

  auto ori_output_tensors = GetOutputs();
  std::vector<bool> copy_output_data;
  copy_output_data.resize(ori_output_tensors.size(), false);
  if (outputs->empty()) {
    MS_LOG(DEBUG) << "user provided output is empty";
  } else if (outputs->size() != ori_output_tensors.size()) {
    MS_LOG(ERROR) << "user provided output size is not equal to model's output size";
    return kLiteError;
  } else {
    for (size_t i = 0; i < ori_output_tensors.size(); i++) {
      auto ori_output = ori_output_tensors[i];
      auto lite_impl = std::static_pointer_cast<LiteTensorImpl>(ori_output.impl());
      MS_CHECK_TRUE_RET(lite_impl != nullptr, kLiteNullptr);
      auto ori_out_tensor = static_cast<lite::Tensor *>(lite_impl->lite_tensor());
      MS_CHECK_TRUE_RET(ori_out_tensor != nullptr, kLiteNullptr);

      auto user_output = (*outputs)[i];
      auto user_lite_impl = std::static_pointer_cast<LiteTensorImpl>(user_output.impl());
      MS_CHECK_TRUE_RET(user_lite_impl != nullptr, kLiteNullptr);
      auto user_out_tensor = user_lite_impl->lite_tensor();
      if (ori_out_tensor == user_out_tensor) {
        continue;
      }

      void *user_out_data = nullptr;
      if (user_output.DataSize() > 0) {
        user_out_data = user_output.MutableData();
      }
      if (ori_out_tensor->allocator() == user_output.allocator() && user_out_data != nullptr) {
        MS_LOG(DEBUG) << "use user data";
        ori_out_tensor->set_data(user_out_data);
        ori_out_tensor->set_own_data(false);
      } else {
        copy_output_data[i] = true;
      }
    }
  }

  auto tracing = GetConfig(lite::kKernelTracingSection, lite::kEnableTracing);
  Status ret;
  if (tracing == lite::kEnableValue) {
    ret = RunGraphWithTracing();
  } else {
    ret = RunGraph(before, after);
  }
  ResetTensorData(old_data, input_tensors);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Run graph failed!ret = " << ret;
    return ret;
  }
  MS_LOG(DEBUG) << "Run graph success.";

  for (size_t i = 0; i < copy_output_data.size(); i++) {
    if (!copy_output_data[i]) {
      continue;
    }
    auto ori_output = ori_output_tensors[i];
    auto ori_out_data = ori_output.MutableData();
    MS_CHECK_TRUE_RET(ori_out_data != nullptr, kLiteNullptr);
    auto user_output = (*outputs)[i];
    MS_CHECK_TRUE_RET(user_output.MutableData() != nullptr, kLiteNullptr);
    if (user_output.DataSize() >= ori_output.DataSize()) {
      memcpy(user_output.MutableData(), ori_out_data, ori_output.DataSize());
    } else {
      MS_LOG(ERROR) << "user out data size is less than model's output data size";
      return kLiteError;
    }
  }

  if (outputs->size() == ori_output_tensors.size()) {
    return kSuccess;
  }

  auto res = GetOutputs();
  MS_CHECK_TRUE_MSG(!res.empty(), kLiteError, "Empty outputs!");
  outputs->clear();
  outputs->insert(outputs->end(), res.begin(), res.end());
  return kSuccess;
}

Status ModelImpl::Predict(const MSKernelCallBack &before, const MSKernelCallBack &after) {
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return kLiteNullptr;
  }
  auto input_tensors = session_->GetInputs();
  if (input_tensors.empty()) {
    MS_LOG(ERROR) << "Failed to get input tensor.";
    return kLiteError;
  }

  for (auto &input : input_tensors) {
    if (input->data() == nullptr) {
      MS_LOG(ERROR) << "Tensor " << input->tensor_name() << " has no data.";
      return kLiteInputTensorError;
    }
  }
  auto ret = RunGraph(before, after);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Run graph failed : " << ret;
    return ret;
  }
  MS_LOG(DEBUG) << "Run graph success.";
  return kSuccess;
}

std::vector<MSTensor> ModelImpl::GetInputs() {
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return {};
  }
  std::vector<MSTensor> res;
  auto inputs = session_->GetInputs();
  if (inputs.empty()) {
    MS_LOG(ERROR) << "The inputs of model is null.";
    return {};
  }
  res.resize(inputs.size());
  for (size_t i = 0; i < inputs.size(); i++) {
    auto impl = std::make_shared<LiteTensorImpl>(inputs[i]);
    if (impl == nullptr || impl->lite_tensor() == nullptr) {
      MS_LOG(ERROR) << "Create tensor failed.";
      return {};
    }

    res[i] = MSTensor(impl);
  }
  return res;
}

std::vector<MSTensor> ModelImpl::GetOutputs() {
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return {};
  }
  std::vector<MSTensor> res;
  auto names = session_->GetOutputTensorNames();
  if (names.empty()) {
    MS_LOG(ERROR) << "The output tensor name of this model is null.";
    return {};
  }
  auto outputs = session_->GetOutputs();
  if (outputs.empty()) {
    MS_LOG(ERROR) << "The outputs of model is null.";
    return {};
  }
  if (names.size() != outputs.size()) {
    MS_LOG(ERROR) << "The size of outputs does not match the size of names.";
    return {};
  }
  res.resize(names.size());
  for (size_t i = 0; i < names.size(); i++) {
    auto impl = std::make_shared<LiteTensorImpl>(outputs[names[i]]);
    if (impl == nullptr || impl->lite_tensor() == nullptr) {
      MS_LOG(ERROR) << "Create tensor failed.";
      return {};
    }
    auto tensor = MSTensor(impl);
    if (tensor == nullptr) {
      MS_LOG(ERROR) << "Create tensor failed.";
      return {};
    }
    res[i] = tensor;
  }
  return res;
}

std::vector<MSTensor> ModelImpl::GetGradients() const {
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return {};
  }
  auto params = session_->GetGradients();
  if (params.empty()) {
    MS_LOG(ERROR) << "No optimizer parameters avelibale.";
    return {};
  }
  std::vector<MSTensor> res = LiteTensorsToMSTensors(params, false);
  return res;
}

Status ModelImpl::ApplyGradients(const std::vector<MSTensor> &gradients) {
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return kLiteNullptr;
  }
  if (gradients.empty()) {
    MS_LOG(ERROR) << "gradients is null.";
    return kLiteInputParamInvalid;
  }
  std::vector<lite::Tensor *> inner_gradients;
  inner_gradients.resize(gradients.size());
  for (size_t i = 0; i < gradients.size(); i++) {
    auto gradient = gradients[i];
    if (gradient.impl_ == nullptr) {
      MS_LOG(ERROR) << "gradient tensor " << gradient.Name() << " is null.";
      return kLiteInputTensorError;
    }
    auto lite_impl = std::static_pointer_cast<LiteTensorImpl>(gradient.impl_);
    if (lite_impl == nullptr || lite_impl->lite_tensor() == nullptr) {
      MS_LOG(ERROR) << "gradient tensor " << gradient.Name() << " is null.";
      return kLiteInputTensorError;
    }
    inner_gradients[i] = lite_impl->lite_tensor();
  }
  auto ret = session_->ApplyGradients(inner_gradients);
  return static_cast<StatusCode>(ret);
}

std::vector<MSTensor> ModelImpl::GetFeatureMaps() const {
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return {};
  }
  auto params = session_->GetFeatureMaps();
  if (params.empty()) {
    MS_LOG(ERROR) << "No optimizer parameters avelibale.";
    return {};
  }
  std::vector<MSTensor> res = LiteTensorsToMSTensors(params, true);
  return res;
}

std::vector<MSTensor> ModelImpl::GetTrainableParams() const {
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return {};
  }
  auto params = session_->GetTrainableParams();
  if (params.empty()) {
    MS_LOG(ERROR) << "No trainable parameters available.";
    return {};
  }
  std::vector<MSTensor> res = LiteTensorsToMSTensors(params, true);
  return res;
}

Status ModelImpl::UpdateFeatureMaps(const std::vector<MSTensor> &new_weights) {
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return kLiteNullptr;
  }
  if (new_weights.empty()) {
    MS_LOG(ERROR) << "gradients is null.";
    return kLiteInputParamInvalid;
  }
  std::vector<lite::Tensor *> inner_weights;
  inner_weights.resize(new_weights.size());
  for (size_t i = 0; i < new_weights.size(); i++) {
    auto new_weight = new_weights[i];
    if (new_weight.impl_ == nullptr) {
      MS_LOG(ERROR) << "weight tensor " << new_weight.Name() << " is null.";
      return kLiteInputTensorError;
    }
    auto lite_impl = std::static_pointer_cast<LiteTensorImpl>(new_weight.impl_);
    if (lite_impl == nullptr || lite_impl->lite_tensor() == nullptr) {
      MS_LOG(ERROR) << "weight tensor " << new_weight.Name() << " is null.";
      return kLiteInputTensorError;
    }
    inner_weights[i] = lite_impl->lite_tensor();
  }
  auto ret = session_->UpdateFeatureMaps(inner_weights);
  return static_cast<StatusCode>(ret);
}

std::vector<MSTensor> ModelImpl::GetOptimizerParams() const {
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return {};
  }
  auto params = session_->GetOptimizerParams();
  if (params.empty()) {
    MS_LOG(ERROR) << "No optimizer parameters avelibale.";
    return {};
  }
  std::vector<MSTensor> res = LiteTensorsToMSTensors(params);
  return res;
}

Status ModelImpl::SetOptimizerParams(const std::vector<MSTensor> &params) {
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return kLiteNullptr;
  }
  if (params.empty()) {
    MS_LOG(ERROR) << "params is null.";
    return kLiteInputParamInvalid;
  }
  std::vector<lite::Tensor *> inner_params;
  inner_params.resize(params.size());
  for (size_t i = 0; i < params.size(); i++) {
    auto param = params[i];
    if (param.impl_ == nullptr) {
      MS_LOG(ERROR) << "Param tensor " << param.Name() << " is null.";
      return kLiteInputTensorError;
    }
    auto lite_impl = std::static_pointer_cast<LiteTensorImpl>(param.impl_);
    if (lite_impl == nullptr || lite_impl->lite_tensor() == nullptr) {
      MS_LOG(ERROR) << "Param tensor " << param.Name() << " is null.";
      return kLiteInputTensorError;
    }
    inner_params[i] = lite_impl->lite_tensor();
  }
  auto ret = session_->SetOptimizerParams(inner_params);
  return static_cast<StatusCode>(ret);
}

MSTensor ModelImpl::GetInputByTensorName(const std::string &name) {
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return MSTensor(nullptr);
  }
  auto res = session_->GetInputsByTensorName(name);
  if (res == nullptr) {
    MS_LOG(ERROR) << "Model does not contains tensor " << name << " .";
    return MSTensor(nullptr);
  }
  auto impl = std::make_shared<LiteTensorImpl>(res);
  if (impl == nullptr || impl->lite_tensor() == nullptr) {
    MS_LOG(ERROR) << "Create tensor failed.";
    return MSTensor(nullptr);
  }

  return MSTensor(impl);
}

std::vector<std::string> ModelImpl::GetOutputTensorNames() {
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return {};
  }
  return session_->GetOutputTensorNames();
}

MSTensor ModelImpl::GetOutputByTensorName(const std::string &name) {
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return MSTensor(nullptr);
  }
  auto res = session_->GetOutputByTensorName(name);
  if (res == nullptr) {
    MS_LOG(ERROR) << "Model does not contains tensor " << name << " .";
    return MSTensor(nullptr);
  }
  auto impl = std::make_shared<LiteTensorImpl>(res);
  if (impl == nullptr || impl->lite_tensor() == nullptr) {
    MS_LOG(ERROR) << "Create tensor failed.";
    return MSTensor(nullptr);
  }

  return MSTensor(impl);
}

std::vector<MSTensor> ModelImpl::GetOutputsByNodeName(const std::string &name) {
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return {};
  }
  std::vector<MSTensor> res;
  auto outputs = session_->GetOutputsByNodeName(name);
  if (outputs.empty()) {
    MS_LOG(ERROR) << "The outputs of model is null.";
    return {};
  }
  res.resize(outputs.size());
  for (size_t i = 0; i < outputs.size(); i++) {
    auto impl = std::make_shared<LiteTensorImpl>(outputs[i]);
    if (impl == nullptr || impl->lite_tensor() == nullptr) {
      MS_LOG(ERROR) << "Create tensor failed.";
      return {};
    }
    auto tensor = MSTensor(impl);
    if (tensor == nullptr) {
      MS_LOG(ERROR) << "Create tensor failed.";
      return {};
    }
    res[i] = tensor;
  }
  return res;
}

Status ModelImpl::BindGLTexture2DMemory(const std::map<std::string, unsigned int> &inputGLTexture,
                                        std::map<std::string, unsigned int> *outputGLTexture) {
  MS_LOG(INFO) << "Bind GLTexture2D to Input MsTensors and Output MsTensors";
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return kLiteError;
  }
  auto status = session_->BindGLTexture2DMemory(inputGLTexture, outputGLTexture);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Bing OpenGL Texture to OpenCl Memory failed";
    return kLiteError;
  }
  return kSuccess;
}

Status ModelImpl::Resize(const std::vector<MSTensor> &inputs, const std::vector<std::vector<int64_t>> &dims) {
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return kLiteNullptr;
  }
  if (inputs.empty()) {
    MS_LOG(ERROR) << "Inputs is null.";
    return kLiteInputParamInvalid;
  }
  if (dims.empty()) {
    MS_LOG(ERROR) << "Dims is null.";
    return kLiteInputParamInvalid;
  }
  if (inputs.size() != dims.size()) {
    MS_LOG(ERROR) << "The size of inputs does not match the size of dims.";
    return kLiteInputParamInvalid;
  }
  auto model_inputs = session_->GetInputs();
  if (model_inputs.empty()) {
    MS_LOG(ERROR) << "The inputs of model is null.";
    return kLiteParamInvalid;
  }
  if (inputs.size() != model_inputs.size()) {
    MS_LOG(ERROR) << "The size of inputs is incorrect.";
    return kLiteInputParamInvalid;
  }
  std::vector<lite::Tensor *> inner_input;
  inner_input.resize(inputs.size());
  std::vector<std::vector<int32_t>> truncated_shape;
  truncated_shape.resize(inputs.size());
  for (size_t i = 0; i < inputs.size(); i++) {
    auto input = inputs[i];
    if (input.impl_ == nullptr) {
      MS_LOG(ERROR) << "Input tensor " << input.Name() << " is null.";
      return kLiteInputTensorError;
    }
    auto lite_impl = std::static_pointer_cast<LiteTensorImpl>(input.impl_);
    if (lite_impl == nullptr || lite_impl->lite_tensor() == nullptr) {
      MS_LOG(ERROR) << "Input tensor " << input.Name() << " is null.";
      return kLiteInputTensorError;
    }
    inner_input[i] = lite_impl->lite_tensor();
    std::vector<int32_t> shape = TruncateShape(dims[i], inner_input[i]->data_type(), inner_input[i]->Size(), false);
    if (shape.empty() && !(dims[i].empty())) {
      MS_LOG(ERROR) << "Input dims[" << i << "] is invalid.";
      return kLiteParamInvalid;
    }
    truncated_shape[i] = shape;
  }
  auto ret = session_->Resize(inner_input, truncated_shape);
  return static_cast<StatusCode>(ret);
}

Status ModelImpl::UpdateWeights(const std::vector<MSTensor> &new_weights) {
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return kLiteNullptr;
  }
  if (new_weights.empty()) {
    MS_LOG(ERROR) << "New weights are empty.";
    return kLiteInputParamInvalid;
  }
  std::vector<lite::Tensor *> inner_weights;
  inner_weights.resize(new_weights.size());
  for (size_t i = 0; i < new_weights.size(); i++) {
    auto weight = new_weights[i];
    if (weight.impl_ == nullptr) {
      MS_LOG(ERROR) << "Weight tensor " << weight.Name() << " is null.";
      return kLiteInputTensorError;
    }
    auto lite_impl = std::static_pointer_cast<LiteTensorImpl>(weight.impl_);
    if (lite_impl == nullptr || lite_impl->lite_tensor() == nullptr) {
      MS_LOG(ERROR) << "Weight tensor " << weight.Name() << " is null.";
      return kLiteInputTensorError;
    }
    inner_weights[i] = lite_impl->lite_tensor();
  }
  auto ret = session_->UpdateWeights(inner_weights);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "UpdateWeights failed, and the origin weights may have been changed.";
  }
  return static_cast<StatusCode>(ret);
}

Status ModelImpl::SetupVirtualBatch(int virtual_batch_multiplier, float lr, float momentum) {
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return kLiteNullptr;
  }
  auto ret = session_->SetupVirtualBatch(virtual_batch_multiplier, lr, momentum);
  return static_cast<StatusCode>(ret);
}

Status ModelImpl::SetLearningRate(float learning_rate) {
  if (session_ == nullptr) {
    MS_LOG(ERROR) << "Model has not been called Build, or Model Build has failed";
    return kLiteNullptr;
  }
  auto ret = session_->SetLearningRate(learning_rate);
  return static_cast<StatusCode>(ret);
}

float ModelImpl::GetLearningRate() {
  if (session_ == nullptr) {
    MS_LOG(WARNING) << "Model has not been called Build, or Model Build has failed";
    return 0.0;
  }
  return session_->GetLearningRate();
}

lite::LiteSession *ModelImpl::CreateLiteSession(const std::shared_ptr<lite::InnerContext> &context, bool use_cache) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "context is nullptr";
    return nullptr;
  }
  lite::LiteSession *session = nullptr;
#ifdef SUPPORT_NNRT_METAGRAPH
  if (!use_cache) {
    // This is a fresh converted context; keep the caller's cache settings intact.
    for (auto &device : context->device_list_) {
      if (device.device_type_ != lite::DT_NNRT) {
        continue;
      }
      auto &extensions = device.device_info_.nnrt_device_info_.extensions_;
      extensions.erase(std::remove_if(extensions.begin(), extensions.end(), [](const lite::Extension &extension) {
        return extension.name == "CachePath" || extension.name == "CacheVersion";
      }), extensions.end());
    }
  }
  auto iter = std::find_if(context->device_list_.begin(), context->device_list_.end(),
                           [](lite::DeviceContext &device) { return device.device_type_ == lite::DT_NNRT; });
  if (use_cache && iter != context->device_list_.end()) {
    const auto &nnrt_device_info = iter->device_info_.nnrt_device_info_;
    if (lite::CacheSession::IsKirinNPUWithOnlineInference(nnrt_device_info.device_id_)) {
      const auto &extensions = nnrt_device_info.extensions_;
      lite::nnrt::ExtensionOptions extension_options;
      mindspore::lite::nnrt::ExtensionOptionsParser::Parse(extensions, &extension_options);

      auto has_cache = false;
      auto& nnrtWrapper = mindspore::NNRTWrapper::GetInstance();
      MS_LOG(INFO) << "loaded nnrt library at OH_NNModel_HasCache";
      has_cache = nnrtWrapper.HasCache(extension_options.cache_path_.c_str(), extension_options.model_name.c_str(), extension_options.cache_version_);      
      if (has_cache) {
        session = reinterpret_cast<lite::LiteSession *>(new (std::nothrow) lite::CacheSession());
        if (session == nullptr) {
          MS_LOG(ERROR) << "create cache session failed";
          return nullptr;
        }
      }
    }
  }
#endif

  if (session == nullptr) {
    session = new (std::nothrow) lite::LiteSession();
  }
  if (session == nullptr) {
    MS_LOG(ERROR) << "create session failed";
    return nullptr;
  }
  session->InitExecutionConfig(&execution_plan_);
  session->InitHeteExecutionConfig(&hete_execution_plan_);
  session->InitOriginalHeteExecutionConfig(&original_hete_execution_plan_);
  session->SetXpuBackendSet(xpu_backend_set_);
  session->SetConfigInfo(&config_info_);

  auto ret = session->Init(context);
  if (ret != mindspore::lite::RET_OK) {
    MS_LOG(ERROR) << "init session failed";
    delete session;
    return nullptr;
  }
  return session;
}

int ModelImpl::ModelDeObfuscate() {
  // Keep the ratio-based obfuscation path used by existing OHOS models.
  float obf_ratio = -1.0f;
  auto section = config_info_.find(kBuildSection);
  if (section != config_info_.end()) {
    auto item = section->second.find(kObfRatioKey);
    if (item != section->second.end()) {
      float candidate = 0.0f;
      std::istringstream stream(item->second);
      stream >> std::noskipws >> candidate;
      if (stream.fail() || !stream.eof() || !std::isfinite(candidate)) {
        MS_LOG(ERROR) << "Invalid obfuscate ratio: " << item->second;
        return RET_ERROR;
      }
      if (!lite::FloatCompare(candidate, 1.0f) && !lite::FloatCompare(candidate, 0.0f)) {
        obf_ratio = candidate;
      }
    }
  }
  if (obf_ratio > 50.0f) {
    MS_LOG(ERROR) << "Obf ratio is greater than 50.";
    return RET_ERROR;
  }
  if (graph_ == nullptr || graph_->graph_data_ == nullptr) {
    return RET_ERROR;
  }
  auto model = graph_->graph_data_->lite_model();
  if (model == nullptr) {
    return RET_ERROR;
  }
  std::string tensor_name;
  for (auto *node : model->graph_.all_nodes_) {
    if (node == nullptr || node->name_.find(kObfNodeName) == std::string::npos) {
      continue;
    }
    if (node->input_indices_.size() <= kDataIndex) {
      MS_LOG(ERROR) << "Obfuscate node has no ratio input.";
      return RET_ERROR;
    }
    auto index = node->input_indices_[kDataIndex];
    if (index >= model->graph_.all_tensors_.size()) {
      MS_LOG(ERROR) << "Obfuscate tensor index is invalid.";
      return RET_ERROR;
    }
    auto *tensor = model->graph_.all_tensors_[index];
    if (tensor == nullptr) {
      return RET_ERROR;
    }
    if (tensor->name() != nullptr) {
      tensor_name = tensor->name()->str();
    }
  }
  if (tensor_name.empty()) {
    return RET_OK;
  }
  using TensorPtr = std::unique_ptr<MSTensor, decltype(&MSTensor::DestroyTensorPtr)>;
  TensorPtr tensor(MSTensor::CreateTensor(tensor_name, DataType::kNumberTypeFloat32, {1, 1}, &obf_ratio,
                                        sizeof(obf_ratio)), MSTensor::DestroyTensorPtr);
  if (tensor == nullptr) {
    return RET_ERROR;
  }
  return UpdateWeights({*tensor}) == kSuccess ? RET_OK : RET_ERROR;
}

Status ModelImpl::Finalize() {
  MS_LOG(INFO) << "Finalize is only support for mindspore_lite's ascend backend.";
  return kSuccess;
}

}  // namespace mindspore
