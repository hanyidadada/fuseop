/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_rms_norm_dynamic_quant_infershape.cpp
 * \brief Shape and data type inference for AddRmsNormDynamicQuant
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

static constexpr int IDX_0 = 0;
static constexpr int IDX_1 = 1;
static constexpr int IDX_2 = 2;
static constexpr int IDX_3 = 3;

using namespace ge;
using namespace Ops::Base;

namespace ops {

static ge::graphStatus InferShape4AddRmsNormDynamicQuant(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4AddRmsNormDynamicQuant");

    // get input shapes
    const gert::Shape* x1Shape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);

    const gert::Shape* gammaShape = context->GetInputShape(IDX_2);
    OP_CHECK_NULL_WITH_CONTEXT(context, gammaShape);

    // get output shapes
    gert::Shape* yQuantShape = context->GetOutputShape(IDX_0);
    gert::Shape* scaleShape  = context->GetOutputShape(IDX_1);
    gert::Shape* yAddShape   = context->GetOutputShape(IDX_2);
    gert::Shape* rstdShape   = context->GetOutputShape(IDX_3);
    OP_CHECK_NULL_WITH_CONTEXT(context, yQuantShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, yAddShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, rstdShape);

    // yQuant: same shape as x1
    *yQuantShape = *x1Shape;

    // yAdd: same shape as x1
    *yAddShape = *x1Shape;

    size_t xDimNum = x1Shape->GetDimNum();
    size_t gammaDimNum = gammaShape->GetDimNum();

    if (IsUnknownRank(*x1Shape) || IsUnknownRank(*gammaShape)) {
        SetUnknownRank(*scaleShape);
        SetUnknownRank(*rstdShape);
        OP_LOGD(context, "End to do InferShape4AddRmsNormDynamicQuant with unknown rank.");
        return GRAPH_SUCCESS;
    }

    OP_CHECK_IF(
        xDimNum < gammaDimNum,
        OP_LOGE(context, "x dim num should not be smaller than gamma dim num."),
        return GRAPH_FAILED);

    // scale shape: x1 shape without last dimension -> [N] for [N, D] input
    scaleShape->SetDimNum(xDimNum - 1);
    for (size_t i = 0; i < xDimNum - 1; i++) {
        scaleShape->SetDim(i, x1Shape->GetDim(i));
    }

    // rstd shape: same dims as x1, last gamma dims set to 1
    rstdShape->SetDimNum(xDimNum);
    for (size_t i = 0; i < xDimNum; i++) {
        if (i < xDimNum - gammaDimNum) {
            rstdShape->SetDim(i, x1Shape->GetDim(i));
        } else {
            rstdShape->SetDim(i, 1);
        }
    }

    OP_LOGD(context, "End to do InferShape4AddRmsNormDynamicQuant");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4AddRmsNormDynamicQuant(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4AddRmsNormDynamicQuant");

    // yQuant: INT8 (from dst_type attribute)
    ge::DataType yDtype = ge::DT_INT8;
    auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int32_t* pDstDtype = attrs->GetAttrPointer<int32_t>(1); // attr index 1 = dst_type
        if (pDstDtype != nullptr) {
            yDtype = static_cast<ge::DataType>(*pDstDtype);
        }
    }
    context->SetOutputDataType(IDX_0, yDtype);

    // scale: FP32
    context->SetOutputDataType(IDX_1, DT_FLOAT);

    // yAdd: same type as x1
    context->SetOutputDataType(IDX_2, context->GetInputDataType(IDX_0));

    // rstd: FP32
    context->SetOutputDataType(IDX_3, DT_FLOAT);

    OP_LOGD(context, "End to do InferDataType4AddRmsNormDynamicQuant");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AddRmsNormDynamicQuant)
    .InferShape(InferShape4AddRmsNormDynamicQuant)
    .InferDataType(InferDataType4AddRmsNormDynamicQuant);

} // namespace ops
