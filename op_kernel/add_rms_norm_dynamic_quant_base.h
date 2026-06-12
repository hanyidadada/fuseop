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
 * \file add_rms_norm_dynamic_quant_base.h
 * \brief Base utility functions and constants for AddRmsNormDynamicQuant fusion kernel
 */

#ifndef ADD_RMS_NORM_DYNAMIC_QUANT_BASE_H_
#define ADD_RMS_NORM_DYNAMIC_QUANT_BASE_H_

#include "kernel_operator.h"

using namespace AscendC;

#if __CCE_AICORE__ != 220
#define bfloat16_t int16_t
#endif

// ========== Tiling Data Structure (kernel-side, mirrors op_host definition) ==========

struct AddRmsNormDynamicQuantTilingData {
    uint32_t numRow;         // N - number of rows
    uint32_t numCol;         // D - number of columns
    float    epsilon;        // numerical stability term
    float    avgFactor;      // 1.0 / numCol, pre-computed mean factor
    uint32_t dstType;        // output quantization type: DT_INT8=2
    uint32_t coreNum;        // total number of cores used
    uint32_t headCoreNum;    // number of head cores (with ceil rows)
    uint32_t rowPerHeadCore; // rows per head core
    uint32_t rowPerTailCore; // rows per tail core
    uint32_t multiRowNum;    // rows processed per iteration in MultiN mode
    uint32_t ubFactor;       // UB allocation factor (aligned col size)
};

// ========== Constants ==========

constexpr int32_t BUFFER_NUM = 1;
constexpr int32_t NUM_PER_REP_FP32 = 64;   // ONE_REPEAT_BYTE_SIZE / sizeof(float)
constexpr int32_t NUM_PER_BLK_FP32 = 8;
constexpr int32_t NUM_PER_REP_HALF = 128;  // ONE_REPEAT_BYTE_SIZE / sizeof(half)
constexpr int32_t BLOCK_ALIGN_NUM = 16;
constexpr float ZERO_F = 0.0f;
constexpr float ONE_F = 1.0f;
constexpr float MINUS_HALF_F = -0.5f;

// DynamicQuant constants
constexpr float DYNAMIC_QUANT_INT8_SYM_SCALE = 127.0f;
constexpr float DYNAMIC_QUANT_INT8_RECIP_SCALE = 1.0f / 127.0f;
constexpr float DYNAMIC_QUANT_EPSILON = 1e-12f;

// ========== Type Traits ==========

template <typename Tp, Tp v>
struct integral_constant {
    static constexpr Tp value = v;
};
using true_type = integral_constant<bool, true>;
using false_type = integral_constant<bool, false>;

template <typename, typename>
struct is_same : public false_type {};
template <typename Tp>
struct is_same<Tp, Tp> : public true_type {};

// ========== Utility Functions ==========

template <uint32_t base, typename T = uint32_t>
__aicore__ inline T AlignUp(T a)
{
    return (a + base - 1) / base * base;
}

template <typename T>
__aicore__ inline T CeilDiv(T x, T y)
{
    return y == 0 ? x : (x + y - 1) / y;
}

// ========== Data Copy ==========

template <typename T, typename U, typename R>
__aicore__ inline void DataCopyCustom(const U& dstTensor, const R& srcTensor, const uint32_t count)
{
#if __CCE_AICORE__ == 220 || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
    DataCopyParams customCopyParams;
    customCopyParams.blockLen = count * sizeof(T);
    customCopyParams.blockCount = 1;
    if constexpr (is_same<U, AscendC::LocalTensor<T>>::value) {
        DataCopyPadParams customPadParams;
        DataCopyPad(dstTensor, srcTensor, customCopyParams, customPadParams);
    } else {
        DataCopyPad(dstTensor, srcTensor, customCopyParams);
    }
#else
    int32_t customNumPerBlock = ONE_BLK_SIZE / sizeof(T);
    if (count % customNumPerBlock == 0) {
        DataCopy(dstTensor, srcTensor, count);
    } else {
        if constexpr (is_same<U, AscendC::LocalTensor<T>>::value) {
            int32_t customNum = AlignUp<customNumPerBlock>(count);
            DataCopy(dstTensor, srcTensor, customNum);
        } else {
            int32_t customNum = count / customNumPerBlock * customNumPerBlock;
            DataCopy(dstTensor, srcTensor, customNum);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            for (int32_t i = 0; i < customNumPerBlock; i++) {
                T tensorValue = srcTensor.GetValue(count - customNumPerBlock + i);
                srcTensor.SetValue(i, tensorValue);
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            DataCopy(dstTensor[count - customNumPerBlock], srcTensor, customNumPerBlock);
        }
    }
#endif
}

// ========== Reduce Operations ==========

/**
 * \brief Reduce sum for FP32 tensor, result stored in first element of dst_local
 */
__aicore__ inline void ReduceSumCustom(
    const LocalTensor<float>& dst_local, const LocalTensor<float>& src_local,
    const LocalTensor<float>& work_local, int32_t count)
{
    uint64_t reduceMask = NUM_PER_REP_FP32;
    int32_t reduceRepeatTimes = count / NUM_PER_REP_FP32;
    int32_t reduceTailCount = count % NUM_PER_REP_FP32;
    int32_t reduceBodyCount = reduceRepeatTimes * NUM_PER_REP_FP32;

    BinaryRepeatParams reduceRepeatParams;
    reduceRepeatParams.src0RepStride = ONE_REPEAT_BYTE_SIZE / ONE_BLK_SIZE;
    reduceRepeatParams.src0BlkStride = 1;
    reduceRepeatParams.src1RepStride = 0;
    reduceRepeatParams.src1BlkStride = 1;
    reduceRepeatParams.dstRepStride = 0;
    reduceRepeatParams.dstBlkStride = 1;

    Duplicate(work_local, ZERO_F, NUM_PER_REP_FP32);
    PipeBarrier<PIPE_V>();
    if (likely(reduceRepeatTimes > 0)) {
        Add(work_local, src_local, work_local, reduceMask, reduceRepeatTimes, reduceRepeatParams);
        PipeBarrier<PIPE_V>();
    }
    if (unlikely(reduceTailCount != 0)) {
        Add(work_local, src_local[reduceBodyCount], work_local, reduceTailCount, 1, reduceRepeatParams);
        PipeBarrier<PIPE_V>();
    }
    BlockReduceSum(dst_local, work_local, 1, reduceMask, 1, 1, DEFAULT_REPEAT_STRIDE);
    PipeBarrier<PIPE_V>();
}

/**
 * \brief Block reduce sum for FP32
 */
__aicore__ inline void BlockReduceSumFP32(
    const LocalTensor<float>& dst_local, const LocalTensor<float>& src_local, int32_t count)
{
    int32_t blockRepeatTimes = count / NUM_PER_REP_FP32;
    int32_t blockTailCount = count % NUM_PER_REP_FP32;
    int32_t dstAddr = blockRepeatTimes * NUM_PER_BLK_FP32;
    int32_t srcAddr = blockRepeatTimes * NUM_PER_REP_FP32;
    if (likely(blockRepeatTimes > 0)) {
        BlockReduceSum(dst_local, src_local, blockRepeatTimes, NUM_PER_REP_FP32, 1, 1, DEFAULT_REPEAT_STRIDE);
        PipeBarrier<PIPE_V>();
    }
    if (blockTailCount != 0) {
        BlockReduceSum(dst_local[dstAddr], src_local[srcAddr], 1, blockTailCount, 1, 1, DEFAULT_REPEAT_STRIDE);
        PipeBarrier<PIPE_V>();
    }
}

/**
 * \brief Reduce max for FP32 tensor, in-place, result in first element.
 *        Matches the DynamicQuant ReduceMaxInplace pattern.
 *        Used by DynamicQuant to find row-wise maximum absolute value.
 */
__aicore__ inline void ReduceMaxInplace(const LocalTensor<float>& src_local, uint32_t count)
{
    uint64_t repsFp32 = count >> 6;       // count / 64
    uint64_t offsetsFp32 = repsFp32 << 6; // repsFp32 * 64
    uint64_t remsFp32 = count & 0x3f;     // count % 64

    if (likely(repsFp32 > 1)) {
        // 8 is rep stride for block reduce
        Max(src_local, src_local[NUM_PER_REP_FP32], src_local, NUM_PER_REP_FP32, repsFp32 - 1,
            {1, 1, 1, 0, 8, 0});
        PipeBarrier<PIPE_V>();
    }
    if (unlikely(remsFp32 > 0) && unlikely(offsetsFp32 > 0)) {
        Max(src_local, src_local[offsetsFp32], src_local, remsFp32, 1, {1, 1, 1, 0, 8, 0});
        PipeBarrier<PIPE_V>();
    }
    uint32_t mask = repsFp32 > 0 ? NUM_PER_REP_FP32 : count;
    // 8 is rep stride
    WholeReduceMax(src_local, src_local, mask, 1, 8, 1, 8);
    PipeBarrier<PIPE_V>();
}

/**
 * \brief Compute quantization: FP32 → INT32 (round) → FP16 (round) → INT8 (trunc)
 *        Following the exact precision path from DynamicQuant.
 *
 * \param outInt8   Output INT8 tensor
 * \param xFp32     Input FP32 tensor
 * \param tmpInt32  Temporary INT32 buffer (same element count as xFp32)
 * \param tmpHalf   Temporary FP16 buffer (same element count as xFp32)
 * \param count     Number of elements
 */
__aicore__ inline void QuantizeFp32ToInt8(
    const LocalTensor<int8_t>& outInt8,
    const LocalTensor<float>& xFp32,
    const LocalTensor<int32_t>& tmpInt32,
    const LocalTensor<half>& tmpHalf,
    uint32_t count)
{
    // Step 1: FP32 → INT32 with rounding (CAST_RINT = round to nearest integer)
    Cast(tmpInt32, xFp32, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();

    // Step 2: Set dequant scale to 1.0 for symmetric quantization
    SetDeqScale(static_cast<half>(1.0f));
    PipeBarrier<PIPE_V>();

    // Step 3: INT32 → FP16 with rounding (CAST_ROUND)
    Cast(tmpHalf, tmpInt32, RoundMode::CAST_ROUND, count);
    PipeBarrier<PIPE_V>();

    // Step 4: FP16 → INT8 with truncation (CAST_TRUNC)
    Cast(outInt8, tmpHalf, RoundMode::CAST_TRUNC, count);
    PipeBarrier<PIPE_V>();
}

#endif // ADD_RMS_NORM_DYNAMIC_QUANT_BASE_H_
