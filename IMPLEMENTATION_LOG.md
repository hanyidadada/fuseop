# AddRmsNormDynamicQuant 融合算子实现日志

## 版本历史

| 版本 | 日期 | 变更说明 |
|------|------|----------|
| v1.0 | 2026-06-11 | 初始实现: 框架搭建 + op_host 文件 |
| v1.1 | 2026-06-11 | op_kernel 文件创建: base.h, single_n.h, multi_n.h, .cpp 主入口 |

## 实现记录

### 环境信息
- 工作目录: add_rms_norm_dynamic_quant/
- 硬件支持: Ascend 910B (ascend910b), Ascend 910_93 (ascend910_93)
- 数据类型: FP16, BF16
- 量化类型: INT8
- Kernel模板: SingleN, MultiN

### v1.1 变更详情 (2026-06-11)

#### 新增文件

1. **op_kernel/add_rms_norm_dynamic_quant_base.h**
   - 基础工具函数和常量定义
   - `ReduceSumCustom()`: FP32 归约求和（参考 add_rms_norm_base.h）
   - `ReduceMaxCustom()`: FP32 归约求最大值（用于 DynamicQuant）
   - `QuantizeFp32ToInt8()`: 量化转换链 FP32→INT32(round)→FP16(round)→INT8(trunc)
   - `DataCopyCustom()`: 跨平台数据拷贝（支持 910B 和 910_93）
   - 类型萃取: is_same, true_type, false_type
   - 常量: DYNAMIC_QUANT_INT8_SYM_SCALE=127.0, NUM_PER_REP_FP32=64, etc.

2. **op_kernel/add_rms_norm_dynamic_quant_single_n.h**
   - SingleN 模板: 每核每次处理 1 行
   - `ProcessFp16()`: FP16 Add → FP32 RmsNorm → FP16 cast → FP32 DynamicQuant → INT8
   - `ProcessBf16()`: BF16→FP32 Add → FP32 RmsNorm → BF16 cast → FP32 DynamicQuant → INT8
   - UB 布局: x1Local, x2Local, xFp32Local, sqxLocal, tmpLocal, outInt8Local
   - 每个阶段之间通过 Event 机制同步 MTE-V pipeline
   - rstd 和 scale 按行标量输出

3. **op_kernel/add_rms_norm_dynamic_quant_multi_n.h**
   - MultiN 模板: 每核每次处理 multiRowNum 行
   - `ProcessFp16()`: 多行批量 Add → RmsNorm（逐行 reduce）→ DynamicQuant（逐行 max）
   - `ProcessBf16()`: BF16 多行路径
   - UB 布局: x1Block[M*D], x2Block[M*D], xFp32Block[M*D], sqxBlock[M*D], tmpBlock, rstdBlock[M*8], outInt8Block[M*D]
   - 使用 DataCopyPad 批量输出 rstd 和 scale
   - M 行循环: 外层 rowLoop 迭代，每轮处理 curRows 行

4. **op_kernel/add_rms_norm_dynamic_quant.cpp**
   - 主 kernel 入口函数 `add_rms_norm_dynamic_quant`
   - Tiling Key 分发:
     - KEY=10: SingleN + half
     - KEY=30: SingleN + bfloat16_t (910_93 排除)
     - KEY=11: MultiN + half
     - KEY=31: MultiN + bfloat16_t (910_93 排除)
   - 空指针检查和 core 越界检查

### 精度路径

```
FP16 路径:
  Add(FP16) → Cast(FP32) → RmsNorm(FP32) → Cast(FP16) → MulGamma(FP16)
  → Cast(FP32) → Abs(FP32) → ReduceMax(FP32) → Muls(invScale, FP32)
  → Cast(INT32, RINT) → Cast(FP16, ROUND) → Cast(INT8, TRUNC)

BF16 路径:
  Cast(BF16→FP32) → Add(FP32) → Cast(FP32→BF16, RINT)
  → Cast(BF16→FP32) → RmsNorm(FP32) → Cast(FP32→BF16, RINT)
  → Cast(BF16→FP32) → MulGamma(FP32) → Cast(FP32→BF16, RINT)
  → Cast(BF16→FP32) → Abs(FP32) → ReduceMax(FP32) → Muls(invScale, FP32)
  → Cast(INT32, RINT) → Cast(FP16, ROUND) → Cast(INT8, TRUNC)
```

### 融合优化点

关键优化：RmsNorm 的 FP16/BF16 输出不写回 GM，直接在 UB 中 Cast 到 FP32 传递给 DynamicQuant。
- 节省: 1 次 GM 写 (y RmsNorm 中间结果) + 1 次 GM 读 (x DynamicQuant)
- 预期性能提升: 10-15%

### 文件清单

```
add_rms_norm_dynamic_quant/
├── CMakeLists.txt
├── IMPLEMENTATION_LOG.md
├── op_host/
│   ├── CMakeLists.txt
│   ├── add_rms_norm_dynamic_quant_def.cpp
│   ├── add_rms_norm_dynamic_quant_infershape.cpp
│   ├── add_rms_norm_dynamic_quant_tiling.cpp
│   └── add_rms_norm_dynamic_quant_tiling.h
└── op_kernel/
    ├── add_rms_norm_dynamic_quant.cpp
    ├── add_rms_norm_dynamic_quant_base.h
    ├── add_rms_norm_dynamic_quant_single_n.h
    └── add_rms_norm_dynamic_quant_multi_n.h
```

### 待完成

- [ ] 编译验证 (需要 CANN 环境)
- [ ] docs/aclnnAddRmsNormDynamicQuant.md (API 文档)
- [ ] README.md (产品说明)
- [ ] 单元测试
- [ ] 正确性验证 (vs 串联算子)
- [ ] 性能测试

### 关键技术决策

1. **Kernel 侧 tiling 结构体**: 在 base.h 中直接定义 `AddRmsNormDynamicQuantTilingData` struct（kernel 编译单元无法 include op_host 头文件）
2. **量化精度链**: 严格遵循 DynamicQuant 参考实现: FP32→INT32(RINT)→FP16(ROUND)→INT8(TRUNC)
3. **ReduceMax**: 使用 `ReduceMaxInplace` 匹配 DynamicQuant 的 in-place 归约模式（含 WholeReduceMax）
4. **标量输出**: rstd/scale 使用 `DataCopyPad` 而非 `DataCopyCustom`（910B 对小于 32 字节的拷贝更可靠）
5. **MultiN UB 布局**: 动态计算 float 偏移量，tmp 缓冲区大小 = fp32BlockSz 以容纳量化中间缓冲
