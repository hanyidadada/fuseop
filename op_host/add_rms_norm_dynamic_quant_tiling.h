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
 * \file add_rms_norm_dynamic_quant_tiling.h
 * \brief Tiling data structure for AddRmsNormDynamicQuant fusion operator
 */

#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_DYNAMIC_QUANT_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_DYNAMIC_QUANT_H_

#include <cstdint>

struct AddRmsNormDynamicQuantTilingData {
    // AddRmsNorm parameters
    uint32_t numRow;        // N - number of rows (batch dimension)
    uint32_t numCol;        // D - number of columns (hidden dimension)
    float    epsilon;       // numerical stability term
    float    avgFactor;     // 1.0 / numCol, pre-computed mean factor

    // DynamicQuant parameters
    uint32_t dstType;       // output quantization type: DT_INT8=2

    // multi-core distribution
    uint32_t coreNum;       // total number of cores used
    uint32_t headCoreNum;   // number of head cores (with ceil rows)
    uint32_t rowPerHeadCore;// rows per head core
    uint32_t rowPerTailCore;// rows per tail core

    // MultiN parameters
    uint32_t multiRowNum;   // rows processed per iteration in MultiN mode
    uint32_t ubFactor;      // UB allocation factor (aligned col size)
};

#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_DYNAMIC_QUANT_H_
