/** Copyright 2026 Huawei Technologies Co., Ltd. Licensed under the Apache License, Version 2.0. */
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
#include "nnacl_c/base/tile_base.h"
#include "nnacl_c/infer/depth_to_space_infer.h"
#include "nnacl_c/infer/gather_nd_infer.h"
#include "nnacl_c/infer/pad_infer.h"
#include "nnacl_c/nnacl_common.h"

static void CheckStrides(void) {
  int shape[] = {2, 3, 4};
  int strides[3] = {0};
  assert(ComputeStrides(shape, strides, 3) == NNACL_OK);
  assert(strides[0] == 12 && strides[1] == 4 && strides[2] == 1);
  int overflow[] = {INT_MAX, 2};
  assert(ComputeStrides(overflow, strides, 2) == NNACL_ERRCODE_MUL_OVERFLOW);
  int dynamic[] = {-1, 3};
  assert(ComputeStrides(dynamic, strides, 2) == NNACL_OK);
  int invalid[] = {-2, 3};
  assert(ComputeStrides(invalid, strides, 2) == NNACL_ERR);
}

static void CheckTile(void) {
  float input[] = {1, 2, 3, 4};
  float output[8] = {0};
  float expected[] = {1, 2, 1, 2, 3, 4, 3, 4};
  TileStruct tile = {0};
  tile.in_dim_ = 2;
  tile.in_shape_[0] = 2;
  tile.in_shape_[1] = 2;
  tile.in_strides_[0] = 2;
  tile.in_strides_[1] = 1;
  tile.out_strides_[0] = 4;
  tile.out_strides_[1] = 1;
  tile.multiples_[0] = 1;
  tile.multiples_[1] = 2;
  tile.data_size_ = sizeof(float);
  assert(Tile(input, output, &tile) == NNACL_OK);
  assert(memcmp(output, expected, sizeof(expected)) == 0);
  tile.in_dim_ = 1;
  tile.data_size_ = SIZE_MAX;
  assert(Tile(input, output, &tile) == NNACL_ERRCODE_MUL_OVERFLOW);
}

static void CheckDepthToSpace(void) {
  TensorC input = {.data_type_ = kNumberTypeFloat32, .format_ = Format_NHWC, .shape_size_ = 4,
                   .shape_ = {1, 1, 1, 4}};
  TensorC output = {0};
  const TensorC *inputs[] = {&input};
  TensorC *outputs[] = {&output};
  DepthToSpaceParameter parameter = {.block_size_ = 2};
  assert(DepthToSpaceInferShape(inputs, 1, outputs, 1, (OpParameter *)&parameter) == NNACL_OK);
  assert(output.shape_[0] == 1 && output.shape_[1] == 2 && output.shape_[2] == 2 && output.shape_[3] == 1);
  input.format_ = Format_NCHW;
  input.shape_[1] = 4;
  input.shape_[3] = 1;
  assert(DepthToSpaceInferShape(inputs, 1, outputs, 1, (OpParameter *)&parameter) == NNACL_OK);
  assert(output.shape_[0] == 1 && output.shape_[1] == 1 && output.shape_[2] == 2 && output.shape_[3] == 2);
  parameter.block_size_ = 0;
  assert(DepthToSpaceInferShape(inputs, 1, outputs, 1, (OpParameter *)&parameter) == NNACL_PARAM_INVALID);
}

static void CheckGatherAndPad(void) {
  TensorC input = {.data_type_ = kNumberTypeFloat32, .format_ = Format_NHWC, .shape_size_ = 2, .shape_ = {2, 3}};
  TensorC indices = {.data_type_ = kNumberTypeInt32, .shape_size_ = 0};
  TensorC output = {0};
  const TensorC *inputs[] = {&input, &indices};
  TensorC *outputs[] = {&output};
  OpParameter gather = {0};
  assert(GatherNdInferShape(inputs, 2, outputs, 1, &gather) == NNACL_INPUT_TENSOR_ERROR);
  indices.shape_size_ = 2;
  indices.shape_[0] = 1;
  indices.shape_[1] = 1;
  assert(GatherNdInferShape(inputs, 2, outputs, 1, &gather) == NNACL_OK);
  assert(output.shape_size_ == 2 && output.shape_[0] == 1 && output.shape_[1] == 3);
  int padding[] = {1, 2};
  indices.shape_size_ = 1;
  indices.shape_[0] = 2;
  indices.data_ = padding;
  input.shape_size_ = 1;
  PadParameter pad = {0};
  assert(PadInferShape(inputs, 2, outputs, 1, (OpParameter *)&pad) == NNACL_OK);
  assert(output.shape_size_ == 1 && output.shape_[0] == 5);
  padding[0] = INT_MAX;
  assert(PadInferShape(inputs, 2, outputs, 1, (OpParameter *)&pad) == NNACL_INFER_INVALID);
}

int main(void) {
  CheckStrides();
  CheckTile();
  CheckDepthToSpace();
  CheckGatherAndPad();
  puts("NNACL upgrade regression: 4 test groups passed");
  return 0;
}
