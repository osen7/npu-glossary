# 什么是混合精度训练 (Mixed Precision Training)？

混合精度训练（Mixed Precision Training）是前向与反向用 FP16/BF16（950 起可到 FP8/FP4）计算、把权重主副本与数值敏感算子留在 FP32，并在 FP16 路径上配合 loss scaling 的训练方式。相对 FP32，它把前向反向的字节数减半，标称算力也按精度分档；代价是数值范围变窄，溢出、下溢与舍入都要单独管。

## 精度怎么分工

| 角色 | 常见精度 | 原因 |
|---|---|---|
| 前向/反向的矩阵乘、卷积 | FP16 / BF16（950 起 FP8/FP4） | 占 FLOPs 大头，低精度收益最直接 |
| 权重主副本 (master weights) | FP32 | 更新量常小于 FP16 的最小间隔 |
| 梯度累加与归约 | FP32，或低精度梯度 + FP32 累加 | 累加顺序会改变结果 |
| 敏感算子：softmax、LayerNorm、loss | FP32 | 指数与除法对范围敏感 |
| 集合通信 | 与训练策略一致的 FP16/BF16 | 通信量随字节数减半 |

910B 的 [Cube](/npu-glossary/device-hardware/cube-unit) 支持 FP16/BF16/INT8，累加结果在 [L0C (L0 Buffer)](/npu-glossary/device-hardware/l0-buffer) 里是较高精度（通常 FP32），搬出时再由 [Fixpipe](/npu-glossary/device-hardware/fixpipe) 做类型转换。950 起新增 FP8、MXFP8、HiF8、MXFP4、HiF4，整芯片 FP8 1 PFLOPS / FP4 2 PFLOPS（发布会口径；950DT 产品文档的 FP8 是 919/804 TFLOPS，两套口径不要混用，见[芯片规格总表](/npu-glossary/specs)）。950 的 FP8/FP4 需要 [CANN](/npu-glossary/host-software/cann) 9.x 与对应框架版本，不能拿 910B 的经验直接套。

FP16 与 BF16 不是一回事：FP16 是 5 位指数、10 位尾数，范围约 `6e-5 ~ 65504`，尾数细但容易溢出；BF16 是 8 位指数、7 位尾数，范围与 FP32 同量级，不易溢出，代价是有效位数只有两三位十进制。**910B 两者都支持**，选哪个看模型更怕溢出还是更怕舍入：大模型训练常选 BF16，省掉与 loss scale 缠斗；需要更细尾数的场景常选 FP16。

“敏感算子留 FP32”落到算子内部，就是搬进 UB 后先 `Cast` 到 float 再算，算完再转回去：

```cpp
// 骨架：把 FP16 输入扩到 FP32 做敏感计算，再收窄；不能直接编译
extern "C" __global__ __aicore__ void sensitive_op_fp32(
    GM_ADDR x, GM_ADDR y, uint32_t total)
{
    constexpr uint32_t TILE_BYTES = 16 * 1024;
    TPipe pipe;
    TQue<TPosition::VECIN, 1> inQue;
    TQue<TPosition::VECOUT, 1> outQue;
    TBuf<TPosition::VECCALC> fp32Buf;
    pipe.InitBuffer(inQue, 2, TILE_BYTES);
    pipe.InitBuffer(outQue, 2, TILE_BYTES);
    pipe.InitBuffer(fp32Buf, 2 * TILE_BYTES);   // FP32 是 FP16 的两倍字节

    GlobalTensor<half> xGm, yGm;
    xGm.SetGlobalBuffer((__gm__ half*)x, total);
    yGm.SetGlobalBuffer((__gm__ half*)y, total);

    uint32_t tileLen = TILE_BYTES / sizeof(half);
    uint32_t offset = GetBlockIdx() * (total / GetBlockNum());

    LocalTensor<half> xLocal = inQue.AllocTensor<half>();
    DataCopy(xLocal, xGm[offset], tileLen);
    inQue.EnQue(xLocal);

    LocalTensor<half> in = inQue.DeQue<half>();
    LocalTensor<float> wide = fp32Buf.Get<float>();
    LocalTensor<half> out = outQue.AllocTensor<half>();
    Cast(wide, in, RoundMode::CAST_NONE, tileLen);    // FP16 → FP32
    // ……这里放必须在 FP32 下做的部分：减均值、方差、归一化……
    Cast(out, wide, RoundMode::CAST_RINT, tileLen);   // FP32 → FP16
    outQue.EnQue(out);
    inQue.FreeTensor(in);

    LocalTensor<half> res = outQue.DeQue<half>();
    DataCopy(yGm[offset], res, tileLen);
    outQue.FreeTensor(res);
}
```

代价是片上预算：FP32 工作区要按 2× tile 预留，910B 的 [UB (Unified Buffer)](/npu-glossary/device-hardware/unified-buffer) 只有 192 KB。上面的示例是两个 16 KB 队列各开 2 份、再加 32 KB 工作区，共 96 KB，仍在容量内；容量紧张时先减半 tile 或减少队列份数，否则 `InitBuffer` 直接超容量。

## FP32 主副本与 loss scaling

低精度训练最容易踩的坑是“更新被吃掉”。FP16 在 1.0 附近的间隔约为 `2^-10 ≈ 1e-3`，学习率乘梯度后若小于这个间隔，`w - lr*g` 在 FP16 里等于没变。所以优化器要持有 FP32 主副本：

```text
一步训练的精度流向（伪代码，不对应具体框架 API）
  前向：y = f(x, w_low)              # w_low 为 FP16/BF16
  损失：L = criterion(y, label)       # 在 FP32 下算
  缩放：L' = L × S
  反向：g' = ∂L'/∂w                   # 梯度仍是低精度
  还原：g  = g' / S                   # 再裁剪、查 inf/NaN
  更新：w_master ← w_master − lr × g  # 只在 FP32 主副本上做
  同步：w_low ← cast(w_master)        # 下一轮前向用
```

loss scaling 是为 FP16 准备的：反向梯度可低到 `1e-8` 量级（Micikevicius 等，2017 的统计），低于 FP16 最小非零值 `2⁻²⁴ ≈ 6e-8` 就直接下溢为 0；落在 `6e-8 ~ 6.1e-5` 之间的是非规格化数，精度骤降。乘一个大系数 `S` 把梯度抬回可表示区间，更新前再除回去；动态方案按溢出情况自动调 `S`，出现 inf/NaN 就跳过这一步并调小 `S`。**BF16 一般不需要 loss scaling**，它的指数位与 FP32 一样宽；这也是 BF16 在大模型训练里更省心的原因。

## autocast、梯度与通信

autocast 只改“算子用什么精度算”，不改参数的 dtype：它按算子表决定矩阵乘、卷积走低精度，softmax、LayerNorm、loss 留在 FP32。所以同一份 FP32 模型可以直接开 autocast，不必逐层改；但也**不能假设“开了 autocast 就全低精度”**，实际混合比例取决于算子表，表随框架与 CANN 版本变化。参数仍是 FP32，也意味着 state_dict 的大小不变，checkpoint 不会因为开了 autocast 而变小。

梯度与通信的 dtype 要一起定。数据并行下梯度走 [HCCL (Huawei Collective Communication Library)](/npu-glossary/host-software/hccl) 的 AllReduce，通信 dtype 必须与训练策略一致：低精度梯度就用 FP16/BF16 通信，省一半通信量；若为数值稳定要 FP32 通信，就在 AllReduce 前显式 cast，别让同一个 bucket 混两种 dtype——那样要么多一次拷贝，要么直接报错。主副本是 FP32 并不要求通信也是 FP32，这是两个独立决定，混为一谈会让通信量白白翻倍。

## checkpoint 与精度回归

checkpoint 要存“能无损恢复”的那一份：优化器状态与 FP32 主副本必须落盘。只存 FP16 权重的话，重启后的权重与断点前不是同一个数，长训练的曲线会对不上。分片保存（如 ZeRO 这类按参数与优化器状态切分的方案；昇腾侧对应机制以 [MindSpore](/npu-glossary/host-software/mindspore) 与 torch_npu 文档为准）时，还要把分片元数据和 dtype 一起记下来，恢复时按同一 dtype 拼回；推理部署要 FP16/BF16 时再从主副本转换，不要拿训练中间的低精度权重直接上线。

混合精度必须单独做精度回归，不能沿用 FP32 的基线：固定随机种子、固定卡数与通信拓扑，并关掉非确定实现（如原子累加带来的顺序差异），再比 loss 曲线、梯度范数和端到端指标，重点看 LayerNorm、softmax、loss 以及梯度最小的那些层；对照要覆盖“开/关 autocast”和“换 loss scale 策略”两组。**没有公开的固定加速比**：能拿到多少取决于非矩阵乘算子的占比、访存与通信，公开资料没有“FP16 相对 FP32 训练快 N 倍”的官方结论，不要把它写成承诺。

## 相关链接

- [量化](/npu-glossary/perf/quantization)
- [带宽受限](/npu-glossary/perf/memory-bound)
- [HCCL 集合通信](/npu-glossary/host-software/hccl)
- [torch_npu](/npu-glossary/host-software/pytorch-npu)
- [芯片规格总表](/npu-glossary/specs)

## 参考

- 华为 CANN《Ascend C API 参考》`Cast` 与 `RoundMode`（类型转换的舍入模式，CANN 9.0.0）：<https://www.hiascend.com/document/detail/zh/canncommercial/latest/API/ascendcopapi/atlasascendc_api_07_0018.html>
- 华为 CANN《TorchNPU 概述》AMP（`amp.autocast`、`amp.GradScaler` 与动态损失缩放）：<https://www.hiascend.com/document/detail/zh/Pytorch/latest/userguide/torchnpuoverview/docs/zh/user_guide/product_overview.md>
- Micikevicius 等《Mixed Precision Training》（ICLR 2018，loss scaling 与 FP32 主副本）：<https://arxiv.org/abs/1710.03740>
