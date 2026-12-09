# 如何把 910B 算子迁移到 950？

把 910B [算子 (Operator)](/npu-glossary/device-software/operator) 迁移到 950，指的是用 [Ascend C](/npu-glossary/device-software/ascend-c) 源码在新平台上重新编译、重新定 [Tiling 分块](/npu-glossary/device-software/tiling)、重新对齐精度与同步，而不是把 910B 编好的产物拿到新卡上直接跑。

## 先查平台信息，再动一行代码

950 的 AI Core 数量未公开，AIC 与 AIV 是否仍按 1:2 分离也未确认（见 [AIC 与 AIV](/npu-glossary/device-hardware/aic-aiv)）。910B 的 24 个 AIC + 48 个 AIV、192 KB [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)、512 KB [L1 Buffer](/npu-glossary/device-hardware/l1-buffer)、128 KB [L0 Buffer](/npu-glossary/device-hardware/l0-buffer) 都是 910B 的数，一个都不该写进 950 的代码。第一步是把这些常量全部换成平台信息接口的返回值：

| 参数 | 910B 的常见写法 | 950 的公开状态 | 迁移做法 |
|---|---|---|---|
| AIC / AIV 数 | 24 / 48（910B1） | 未公开，配比未确认 | `GetCoreNumAic()` / `GetCoreNumAiv()` |
| UB | 192 KB | 未公开 | `GetCoreMemSize(CoreMemType::UB, …)` |
| L1 | 512 KB | 未公开 | `CoreMemType::L1` |
| L0C | 128 KB | 未公开 | `CoreMemType::L0_C` |
| 每核算力 | 整芯有值，单核不单列 | 未公开 | 不参与 tiling，别拿来做预算 |

```cpp
#include "tiling/platform/platform_ascendc.h"

// 骨架：省略 tiling 结构体定义、尾块处理、workspace 计算与错误码判断，不能直接编译
ge::graphStatus TilingAdd(gert::TilingContext* context)
{
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());

    uint64_t ubSize = 0, l1Size = 0, l0cSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB,   ubSize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1,   l1Size);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize);

    uint32_t aicNum = platform.GetCoreNumAic();
    uint32_t aivNum = platform.GetCoreNumAiv();   // 取多少用多少，不要回填 48

    // 用 ubSize / l0cSize 反推 tile 与 base 块，再按 kernel 类型设 blockDim
    context->SetBlockDim(aicNum);
    return ge::GRAPH_SUCCESS;
}
```

这几个接口按 CANN 版本返回运行平台的实际值，同一份 tiling 代码在 910B 与 950 上都能自洽——硬编码则必然在换卡那一刻出错。

## 版本不对，重编也没用

[CANN](/npu-glossary/host-software/cann) 9.x 才支持 950，也不存在二进制兼容。910B 的 `.o`、静态库、自定义算子包是按 SoC 版本与架构编译的，跨代不能加载，算子必须随 CANN 9.x 的编译器重编，host 侧 tiling 与 kernel 一起换。需要按架构分支时，用平台信息里的架构/SoC 查询，不要用 910B 的宏或型号字符串判断。

## SIMD 先行，SIMT 后评估

950 同时支持 [SIMD 与 SIMT](/npu-glossary/device-hardware/simd-simt)。稳妥的顺序是：先把 910B 的 SIMD 写法搬过来，功能、精度、性能基线都立住，再评估是否值得改 SIMT。SIMD 路线能沿用原有的 kernel 结构、tiling 与[双缓冲 (Double Buffering)](/npu-glossary/device-software/double-buffering)，改动面小；SIMT 要重写并行划分，一上来就重写，功能与性能两个变量会缠在一起。

`blockDim` 是两条路线最容易混用的地方：

| 场景 | `blockDim` 含义 | 配置依据 |
|---|---|---|
| 910B SIMD | 启动的核数 | 按 kernel 类型取 AIC 数、AIV 数或组合数 |
| 950 SIMD | 启动的核数 | 平台接口返回值，勿沿用 910B |
| 950 SIMT | 线程块内的线程数 | 与逐线程索引配套 |

把 910B 的 48 当线程数传给 SIMT，或把 SIMT 的线程数当核数下发，结果都是超发或欠发。线程级协作接口只在 SIMT 模式下有意义，SIMD kernel 里调用没有语义。

## FP8 / FP4 会把 tiling 的账全部推翻

dtype 一变，三笔账同时变。第一是字节数：同样元素数下 FP8 只占一个字节、FP4 只占半个，`tileBytes` 与 `baseK` 的预算要按新 dtype 重算。第二是对齐：搬运对齐按字节算，元素变窄后"多少元素算一个对齐单位"跟着变，尾块补值也要重写（见[数据搬运 (Data Copy)](/npu-glossary/device-software/data-copy)）。第三是 L0C/UB 预算：`baseM × baseN` 的上限是容量除以累加 dtype 的字节数，输入变窄而累加仍是 FP32 时，先撞的往往还是 L0C。低精度格式的数值行为（HiF8/HiF4 与 MXFP8/MXFP4）以对应 CANN 版本为准，不能套 IEEE 经验。

还有一条 950 才有的路径：[Fixpipe](/npu-glossary/device-hardware/fixpipe) 支持 L0C → UB，910B 只能到 GM 或 L1。好处是 Cube 结果可以直接进 Vector 的工作区，省掉一次 GM 往返；代价是[同步 (Synchronization)](/npu-glossary/device-software/synchronization) 的等待对象从"搬完落 GM"变成"写 UB 完成且 Vector 可见"，两套参数结构体也不能互换。这条路径用不用，取决于融合方式，不是必须。

## 迁移检查清单

| 维度 | 检查项 | 通过标准 |
|---|---|---|
| 功能 | 单算子用例覆盖尾块、非对齐、空 tensor、超大 shape | 950 结果与 910B/基准一致 |
| tiling | 核数与 UB/L1/L0C 预算全部取自接口；尾块与对齐重算 | 无 24/48、192 KB、128 KB 硬编码，边界 shape 不越界 |
| 精度 | FP8/FP4 的[量化 (Quantization)](/npu-glossary/perf/quantization) 与反量化、累加精度、溢出与饱和 | 误差在验收阈值内，低精度格式单独验 |
| 同步 | Fixpipe 完成事件、跨核屏障、SIMT 线程级同步 | 无数据竞争，长稳跑不出错 |
| 性能 | 与 910B 基线逐 shape 对比，看搬运与计算占比 | 不劣于基线，或能说清差在哪 |
| msprof | 用 [msprof](/npu-glossary/host-software/msprof) 看 timeline 空隙与 Cube/Vector/MTE 占用 | 瓶颈可解释，采集数据留档 |

六项里最容易被跳过的是精度与同步：功能对了、性能也涨了，但低精度累加的误差和一次漏等的 Fixpipe 事件，往往要到长稳或换 shape 才暴露。

## 相关链接

- [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)
- [AIC 与 AIV](/npu-glossary/device-hardware/aic-aiv)
- [SIMD 与 SIMT](/npu-glossary/device-hardware/simd-simt)
- [Fixpipe 流水](/npu-glossary/device-hardware/fixpipe)
- [芯片规格总表](/npu-glossary/specs)

## 参考

- CANN 平台信息获取 GetCoreMemSize（`CoreMemType` 与容量查询）：<https://www.hiascend.com/document/detail/zh/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_1034.html>
- 华为 CANN《存储单元》：<https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-storage-unit>
