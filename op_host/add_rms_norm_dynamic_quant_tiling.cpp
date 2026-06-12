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
 * \file add_rms_norm_dynamic_quant_tiling.cpp
 * \brief Tiling strategy for AddRmsNormDynamicQuant fusion operator
 */

#include "add_rms_norm_dynamic_quant_tiling.h"

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "error_util.h"

using namespace ge;

namespace optiling {

// Tiling key encoding: (dtype_key * 10 + mode_key)
// dtype_key: 1=half, 3=bf16
// mode_key:  0=SingleN, 1=MultiN
constexpr uint32_t DTYPE_KEY_HALF  = 1;
constexpr uint32_t DTYPE_KEY_BF16  = 3;
constexpr uint32_t MODE_SINGLE_N   = 0;
constexpr uint32_t MODE_MULTI_N    = 1;

constexpr uint32_t BLOCK_ALIGN_NUM = 16;
constexpr uint32_t FLOAT_BLOCK_ALIGN_NUM = 8;
constexpr uint32_t UB_RESERVED = 1024;    // reserved UB space
constexpr uint32_t SYS_WORKSPACE = 16 * 1024 * 1024; // 16MB system workspace
constexpr uint32_t USR_WORKSPACE = 256;

// UB size per row estimate coefficients
// x1Local(D*half) + x2Local(D*half) + gammaLocal(D*half) + xFp32(D*float) + sqx(D*float) + tmp + outInt8(D)
constexpr uint32_t UB_PER_ROW_FP16_COEFF = 10;   // approx: 2+2+2+4+4+1+4 = 19, simplified to 10*D
constexpr uint32_t UB_PER_ROW_BF16_COEFF = 12;   // BF16 needs extra FP32 casts

static constexpr int IDX_X1    = 0;
static constexpr int IDX_X2    = 1;
static constexpr int IDX_GAMMA = 2;
static constexpr int IDX_YQUANT = 0;
static constexpr int IDX_SCALE  = 1;
static constexpr int IDX_YADD   = 2;
static constexpr int IDX_RSTD   = 3;

// ========== Utility Functions ==========

template <uint32_t base, typename T = uint32_t>
static T AlignUp(T a)
{
    return (a + base - 1) / base * base;
}

static uint32_t CeilDiv(uint32_t x, uint32_t y)
{
    return y == 0 ? x : (x + y - 1) / y;
}

// ========== Parameter Validation ==========

static bool CheckNullptr(gert::TilingContext* context)
{
    const gert::StorageShape* x1Shape    = context->GetInputShape(IDX_X1);
    const gert::StorageShape* x2Shape    = context->GetInputShape(IDX_X2);
    const gert::StorageShape* gammaShape = context->GetInputShape(IDX_GAMMA);
    const gert::StorageShape* yQuantShape = context->GetOutputShape(IDX_YQUANT);
    const gert::StorageShape* scaleShape  = context->GetOutputShape(IDX_SCALE);
    const gert::StorageShape* yAddShape   = context->GetOutputShape(IDX_YADD);
    const gert::StorageShape* rstdShape   = context->GetOutputShape(IDX_RSTD);

    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gammaShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, yQuantShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, yAddShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, rstdShape);
    return true;
}

static bool CheckDataType(gert::TilingContext* context)
{
    auto x1Dtype    = context->GetInputDesc(IDX_X1)->GetDataType();
    auto x2Dtype    = context->GetInputDesc(IDX_X2)->GetDataType();
    auto gammaDtype = context->GetInputDesc(IDX_GAMMA)->GetDataType();

    OP_CHECK_IF(
        x1Dtype != x2Dtype,
        OP_LOGE(context, "x1 and x2 must have the same data type."),
        return false);

    OP_CHECK_IF(
        x1Dtype != gammaDtype,
        OP_LOGE(context, "x1 and gamma must have the same data type."),
        return false);

    OP_CHECK_IF(
        x1Dtype != DT_FLOAT16 && x1Dtype != DT_BF16,
        OP_LOGE(context, "data type must be FP16 or BF16."),
        return false);

    return true;
}

static bool CheckInputOutputDim(gert::TilingContext* context)
{
    const gert::StorageShape* x1Shape    = context->GetInputShape(IDX_X1);
    const gert::StorageShape* x2Shape    = context->GetInputShape(IDX_X2);
    const gert::StorageShape* gammaShape = context->GetInputShape(IDX_GAMMA);
    const gert::StorageShape* yQuantShape = context->GetOutputShape(IDX_YQUANT);
    const gert::StorageShape* scaleShape  = context->GetOutputShape(IDX_SCALE);
    const gert::StorageShape* yAddShape   = context->GetOutputShape(IDX_YADD);
    const gert::StorageShape* rstdShape   = context->GetOutputShape(IDX_RSTD);

    size_t x1DimNum    = x1Shape->GetStorageShape().GetDimNum();
    size_t x2DimNum    = x2Shape->GetStorageShape().GetDimNum();
    size_t gammaDimNum = gammaShape->GetStorageShape().GetDimNum();
    size_t yQuantDimNum = yQuantShape->GetStorageShape().GetDimNum();
    size_t scaleDimNum  = scaleShape->GetStorageShape().GetDimNum();
    size_t yAddDimNum   = yAddShape->GetStorageShape().GetDimNum();
    size_t rstdDimNum   = rstdShape->GetStorageShape().GetDimNum();

    // x1 dims should be 2-8
    OP_CHECK_IF(
        x1DimNum < 2 || x1DimNum > 8,
        OP_LOGE(context, "x1 dim num must be in range [2, 8]."),
        return false);

    // x1, x2, yQuant, yAdd must have same dims
    OP_CHECK_IF(
        x1DimNum != x2DimNum || x1DimNum != yQuantDimNum || x1DimNum != yAddDimNum,
        OP_LOGE(context, "x1, x2, yQuant, yAdd must have same dims."),
        return false);

    // gamma dims: 1 or must be <= x1 dims
    OP_CHECK_IF(
        gammaDimNum > x1DimNum,
        OP_LOGE(context, "gamma dim num should not be greater than x1 dim num."),
        return false);

    // scale dims = x1 dims - 1
    OP_CHECK_IF(
        scaleDimNum != x1DimNum - 1,
        OP_LOGE(context, "scale dim num should be x1 dim num - 1."),
        return false);

    // rstd dims = x1 dims
    OP_CHECK_IF(
        rstdDimNum != x1DimNum,
        OP_LOGE(context, "rstd dim num should be same as x1 dim num."),
        return false);

    // last dim of x1 and gamma must match
    OP_CHECK_IF(
        x1Shape->GetStorageShape().GetDim(x1DimNum - 1) !=
            gammaShape->GetStorageShape().GetDim(gammaDimNum - 1),
        OP_LOGE(context, "Last dim of x1 and gamma must be the same."),
        return false);

    return true;
}

// ========== Parameter Extraction ==========

static void GetCompileParameters(gert::TilingContext* context, uint32_t& numCore, uint64_t& ubSize)
{
    auto ptrCompileInfo = reinterpret_cast<const DynamicQuantCompileInfo*>(context->GetCompileInfo());
    if (ptrCompileInfo == nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        numCore = ascendcPlatform.GetCoreNumAiv();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    } else {
        numCore = ptrCompileInfo->vectorCoreNum;
        ubSize  = ptrCompileInfo->ubSize;
    }
    ubSize -= UB_RESERVED;
}

static void CalculateRowAndColParams(gert::TilingContext* context, uint32_t& numRow, uint32_t& numCol)
{
    const gert::Shape x1Shape = context->GetInputShape(IDX_X1)->GetStorageShape();
    const gert::Shape gammaShape = context->GetInputShape(IDX_GAMMA)->GetStorageShape();

    numCol = gammaShape.GetShapeSize();

    size_t x1DimNum = x1Shape.GetDimNum();
    size_t gammaDimNum = gammaShape.GetDimNum();

    numRow = 1U;
    for (size_t i = 0; i < x1DimNum - gammaDimNum; ++i) {
        numRow *= x1Shape.GetDim(i);
    }
}

static float GetEpsilon(gert::TilingContext* context)
{
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return 1e-6f;
    }
    float epsilon = *attrs->GetFloat(0);
    return (epsilon >= 0) ? epsilon : 1e-6f;
}

static uint32_t GetDstType(gert::TilingContext* context)
{
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return static_cast<uint32_t>(DT_INT8);
    }
    const int32_t* pDstType = attrs->GetAttrPointer<int32_t>(1);
    if (pDstType == nullptr) {
        return static_cast<uint32_t>(DT_INT8);
    }
    return static_cast<uint32_t>(*pDstType);
}

static uint32_t GetDtypeKey(ge::DataType dataType)
{
    switch (dataType) {
        case DT_FLOAT16: return DTYPE_KEY_HALF;
        case DT_BF16:    return DTYPE_KEY_BF16;
        default:         return DTYPE_KEY_HALF;
    }
}

// ========== Tiling Strategy ==========

static void CalculateMultiCoreDistribution(
    uint32_t numRow, uint32_t numCore,
    uint32_t& headCoreNum, uint32_t& rowPerHeadCore, uint32_t& rowPerTailCore)
{
    rowPerHeadCore = CeilDiv(numRow, numCore);
    uint32_t tailCoreNum = numRow % numCore;
    if (tailCoreNum == 0) {
        headCoreNum = numCore;
        rowPerTailCore = rowPerHeadCore;
    } else {
        headCoreNum = numCore - tailCoreNum;
        rowPerTailCore = rowPerHeadCore - 1;
    }
}

static uint32_t DetermineModeAndRows(
    uint32_t numCol, uint64_t ubSize, ge::DataType dataType,
    uint32_t& multiRowNum, uint32_t& ubFactor)
{
    uint32_t coeff = (dataType == DT_BF16) ? UB_PER_ROW_BF16_COEFF : UB_PER_ROW_FP16_COEFF;
    uint32_t dataPerBlock = (dataType == DT_BF16) ? BLOCK_ALIGN_NUM : BLOCK_ALIGN_NUM;

    // Align numCol to block size
    ubFactor = AlignUp<BLOCK_ALIGN_NUM>(numCol);

    // Estimate UB required per row
    uint64_t ubPerRow = static_cast<uint64_t>(ubFactor) * coeff;

    // Calculate max rows that fit in UB
    uint32_t maxRows = static_cast<uint32_t>(ubSize / ubPerRow);

    if (maxRows < 1) {
        // Shape too large for UB, fall back to SingleN
        multiRowNum = 1;
        ubFactor = AlignUp<BLOCK_ALIGN_NUM>(numCol);
        return MODE_SINGLE_N;
    } else if (maxRows == 1) {
        multiRowNum = 1;
        return MODE_SINGLE_N;
    } else {
        multiRowNum = maxRows;
        return MODE_MULTI_N;
    }
}

// ========== Main Tiling Entry ==========

static ge::graphStatus TilingAddRmsNormDynamicQuant(gert::TilingContext* context)
{
    OP_LOGI(context, "Enter TilingAddRmsNormDynamicQuant");

    // 1. Parameter validation
    OP_CHECK_IF(!CheckNullptr(context), OP_LOGE(context, "Input shape invalid (nullptr)."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckDataType(context), OP_LOGE(context, "Data type check failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckInputOutputDim(context), OP_LOGE(context, "Dimension check failed."), return ge::GRAPH_FAILED);

    // 2. Get compilation parameters
    uint32_t numCore = 0;
    uint64_t ubSize = 0;
    GetCompileParameters(context, numCore, ubSize);

    // 3. Extract shape parameters
    uint32_t numRow = 0;
    uint32_t numCol = 0;
    CalculateRowAndColParams(context, numRow, numCol);

    // 4. Extract attributes
    float epsilon = GetEpsilon(context);
    uint32_t dstType = GetDstType(context);

    // 5. Get data type
    auto dataType = context->GetInputDesc(IDX_X1)->GetDataType();
    uint32_t dtypeKey = GetDtypeKey(dataType);

    // 6. Calculate multi-core distribution
    uint32_t headCoreNum = 0;
    uint32_t rowPerHeadCore = 0;
    uint32_t rowPerTailCore = 0;
    CalculateMultiCoreDistribution(numRow, numCore, headCoreNum, rowPerHeadCore, rowPerTailCore);

    // 7. Determine mode and UB parameters
    uint32_t multiRowNum = 1;
    uint32_t ubFactor = 0;
    uint32_t modeKey = DetermineModeAndRows(numCol, ubSize, dataType, multiRowNum, ubFactor);

    // 8. Calculate tiling key
    uint32_t tilingKey = (dtypeKey * 10) + modeKey;
    context->SetTilingKey(tilingKey);

    // 9. Build tiling data struct
    AddRmsNormDynamicQuantTilingData tilingData;
    tilingData.numRow         = numRow;
    tilingData.numCol         = numCol;
    tilingData.epsilon        = epsilon;
    tilingData.avgFactor      = (numCol == 0) ? 0.0f : (1.0f / static_cast<float>(numCol));
    tilingData.dstType        = dstType;
    tilingData.coreNum        = numCore;
    tilingData.headCoreNum    = headCoreNum;
    tilingData.rowPerHeadCore = rowPerHeadCore;
    tilingData.rowPerTailCore = rowPerTailCore;
    tilingData.multiRowNum    = multiRowNum;
    tilingData.ubFactor       = ubFactor;

    // 10. Save tiling data via memcpy (struct approach)
    auto rawTiling = context->GetRawTilingData();
    uint8_t* dataBuf = rawTiling->GetData();
    size_t dataSize = sizeof(AddRmsNormDynamicQuantTilingData);
    OP_CHECK_IF(
        dataSize > rawTiling->GetCapacity(),
        OP_LOGE(context, "Tiling data size exceeds capacity."),
        return ge::GRAPH_FAILED);
    memcpy(dataBuf, &tilingData, dataSize);
    rawTiling->SetDataSize(dataSize);

    // 11. Set block dim
    uint32_t useCoreNum = headCoreNum;
    if (rowPerTailCore > 0) {
        useCoreNum = numCore;
    }
    context->SetBlockDim(useCoreNum);

    // 12. Set workspace size
    size_t* workSpaces = context->GetWorkspaceSizes(1);
    workSpaces[0] = USR_WORKSPACE + SYS_WORKSPACE;

    // 13. Log results
    OP_LOGI(context, "Tiling Key: %u", tilingKey);
    OP_LOGI(context, "Block Dim: %u", useCoreNum);
    OP_LOGI(context, "numRow: %u, numCol: %u, multiRowNum: %u, ubFactor: %u",
            numRow, numCol, multiRowNum, ubFactor);
    OP_LOGI(context, "epsilon: %f, avgFactor: %f", epsilon, tilingData.avgFactor);
    OP_LOGI(context, "headCoreNum: %u, rowPerHeadCore: %u, rowPerTailCore: %u",
            headCoreNum, rowPerHeadCore, rowPerTailCore);
    OP_LOGI(context, "Exit TilingAddRmsNormDynamicQuant");

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AddRmsNormDynamicQuant).Tiling(TilingAddRmsNormDynamicQuant);

} // namespace optiling
