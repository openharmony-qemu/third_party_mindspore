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
#include <memory>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "include/api/model.h"
#include "include/api/serialization.h"
#include "schema/inner/model_generated.h"
#include "src/common/utils.h"

namespace mindspore {
namespace {
// A real scalar Mul graph: output = input * ratio. Only the node name selects
// the existing ratio-based obfuscation path; no external model is required.
std::vector<uint8_t> CreateRatioGraph(bool obfuscated_name) {
  schema::MetaGraphT graph;
  graph.name = "obfuscation_ratio_regression";
  graph.version = "2.10.0";
  graph.inputIndex = {0};
  graph.outputIndex = {2};
  for (int index = 0; index < 3; ++index) {
    auto tensor = std::make_unique<schema::TensorT>();
    tensor->name = index == 1 ? "obfuscation_ratio" : "tensor_" + std::to_string(index);
    tensor->dataType = static_cast<int>(DataType::kNumberTypeFloat32);
    tensor->dims = {1, 1};
    tensor->format = schema::Format_NHWC;
    tensor->nodeType = index == 1 ? lite::NodeType_ValueNode : lite::NodeType_Parameter;
    if (index == 1) {
      const float initial_ratio = 1.0f;
      tensor->data.resize(sizeof(initial_ratio));
      std::memcpy(tensor->data.data(), &initial_ratio, sizeof(initial_ratio));
    }
    graph.allTensors.emplace_back(std::move(tensor));
  }
  auto node = std::make_unique<schema::CNodeT>();
  node->name = obfuscated_name ? "obf_op-obf_mul" : "ordinary_mul";
  node->primitive = std::make_unique<schema::PrimitiveT>();
  node->primitive->value.Set(schema::MulFusionT());
  node->inputIndex = {0, 1};
  node->outputIndex = {2};
  graph.nodes.emplace_back(std::move(node));
  auto subgraph = std::make_unique<schema::SubGraphT>();
  subgraph->inputIndices = {0};
  subgraph->outputIndices = {2};
  subgraph->nodeIndices = {0};
  subgraph->tensorIndices = {0, 1, 2};
  graph.subGraph.emplace_back(std::move(subgraph));
  flatbuffers::FlatBufferBuilder builder;
  auto root = schema::MetaGraph::Pack(builder, &graph);
  schema::FinishMetaGraphBuffer(builder, root);
  return {builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize()};
}

std::shared_ptr<Context> CpuContext() {
  auto context = std::make_shared<Context>();
  context->SetThreadNum(1);
  context->MutableDeviceInfo().push_back(std::make_shared<CPUDeviceInfo>());
  return context;
}
}  // namespace

TEST(ModelObfuscationTest, RestoresRatioWeightBeforePredict) {
  auto buffer = CreateRatioGraph(true);
  Graph graph;
  ASSERT_TRUE(Serialization::Load(buffer.data(), buffer.size(), kMindIR_Lite, &graph).IsOk());
  Model model;
  ASSERT_TRUE(model.UpdateConfig("build_session", {"obf_ratio", "2.5"}).IsOk());
  ASSERT_TRUE(model.Build(GraphCell(graph), CpuContext()).IsOk());
  auto inputs = model.GetInputs();
  ASSERT_EQ(inputs.size(), 1);
  auto data = static_cast<float *>(inputs[0].MutableData());
  ASSERT_NE(data, nullptr);
  *data = 2.0f;
  std::vector<MSTensor> outputs;
  ASSERT_TRUE(model.Predict(inputs, &outputs).IsOk());
  ASSERT_EQ(outputs.size(), 1);
  auto result = static_cast<const float *>(outputs[0].Data().get());
  ASSERT_NE(result, nullptr);
  EXPECT_FLOAT_EQ(*result, 5.0f);
}

TEST(ModelObfuscationTest, RejectsInvalidRatio) {
  for (const std::string ratio : {"", "invalid", "51", "nan", "1e1000"}) {
    SCOPED_TRACE(ratio);
    auto buffer = CreateRatioGraph(true);
    Graph graph;
    ASSERT_TRUE(Serialization::Load(buffer.data(), buffer.size(), kMindIR_Lite, &graph).IsOk());
    Model model;
    ASSERT_TRUE(model.UpdateConfig("build_session", {"obf_ratio", ratio}).IsOk());
    EXPECT_FALSE(model.Build(GraphCell(graph), CpuContext()).IsOk());
  }
}

TEST(ModelObfuscationTest, OrdinaryGraphStillPredicts) {
  auto buffer = CreateRatioGraph(false);
  Graph graph;
  ASSERT_TRUE(Serialization::Load(buffer.data(), buffer.size(), kMindIR_Lite, &graph).IsOk());
  Model model;
  ASSERT_TRUE(model.Build(GraphCell(graph), CpuContext()).IsOk());
  auto inputs = model.GetInputs();
  ASSERT_EQ(inputs.size(), 1);
  auto data = static_cast<float *>(inputs[0].MutableData());
  ASSERT_NE(data, nullptr);
  *data = 3.0f;
  std::vector<MSTensor> outputs;
  ASSERT_TRUE(model.Predict(inputs, &outputs).IsOk());
  ASSERT_EQ(outputs.size(), 1);
  auto result = static_cast<const float *>(outputs[0].Data().get());
  ASSERT_NE(result, nullptr);
  EXPECT_FLOAT_EQ(*result, 3.0f);
}
}  // namespace mindspore
