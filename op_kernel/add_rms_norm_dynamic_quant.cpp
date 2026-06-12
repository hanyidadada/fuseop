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
 * \file add_rms_norm_dynamic_quant.cpp
 * \brief Main kernel entry for AddRmsNormDynamicQuant fusion operator.
 *
 * Tiling Key Encoding: (dtype_key * 10 + mode_key)
 *   dtype_key: 1 = half, 3 = bfloat16
 *   mode_key:  0 = SingleN, 1 = MultiN
 *
 * | Key | Template | Data Type |
 * |-----|----------|-----------|
 * | 10  | SingleN  | half      |
 * | 30  | SingleN  | bfloat16  |
 * | 11  | MultiN   | half      |
 * | 31  | MultiN   | bfloat16  |
 */

#include "add_rms_norm_dynamic_quant_single_n.h"
#include "add_rms_norm_dynamic_quant_multi_n.h"

using namespace AscendC;

// Tiling key constants
constexpr uint32_t KEY_SINGLE_N_HALF = 10;
constexpr uint32_t KEY_SINGLE_N_BF16 = 30;
constexpr uint32_t KEY_MULTI_N_HALF  = 11;
constexpr uint32_t KEY_MULTI_N_BF16  = 31;

// Macro for dispatching kernel instantiation
#define FUSION_OP_IMPL(templateClass, T)          \
    do {                                           \
        templateClass<T> op(&pipe);                \
        op.Init(x1, x2, gamma,                     \
                yQuant, scale, yAdd, rstd,         \
                workspace, &tilingData);           \
        op.Process();                              \
    } while (0)

extern "C" __global__ __aicore__ void add_rms_norm_dynamic_quant(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma,
    GM_ADDR yQuant, GM_ADDR scale, GM_ADDR yAdd, GM_ADDR rstd,
    GM_ADDR workspace, GM_ADDR tiling)
{
    // Null-pointer early exit
    if (x1 == nullptr || x2 == nullptr || gamma == nullptr ||
        yQuant == nullptr || scale == nullptr || yAdd == nullptr || rstd == nullptr) {
        return;
    }

    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);

    // Core index out of range check
    if (GetBlockIdx() >= tilingData.coreNum) {
        return;
    }

    // Dispatch by tiling key
    if (TILING_KEY_IS(KEY_SINGLE_N_HALF)) {
        FUSION_OP_IMPL(KernelAddRmsNormDynamicQuantSingleN, half);
    } else if (TILING_KEY_IS(KEY_SINGLE_N_BF16)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        FUSION_OP_IMPL(KernelAddRmsNormDynamicQuantSingleN, bfloat16_t);
#endif
    } else if (TILING_KEY_IS(KEY_MULTI_N_HALF)) {
        FUSION_OP_IMPL(KernelAddRmsNormDynamicQuantMultiN, half);
    } else if (TILING_KEY_IS(KEY_MULTI_N_BF16)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        FUSION_OP_IMPL(KernelAddRmsNormDynamicQuantMultiN, bfloat16_t);
#endif
    }
}
