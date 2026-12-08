# 什么是稀疏化 (Sparsity)？

稀疏化（Sparsity）是把权重或激活里接近零的元素剪掉，用压缩格式存放、用能跳过零的算子计算，从而少做乘加、少搬字节。它和[量化 (Quantization)](/npu-glossary/perf/quantization)压的不是同一个量：量化减少每个数的位宽，稀疏化减少数的个数；两者可叠加，也都要各自做精度回归。判断方案值不值，只看省下的乘加与字节是否大于索引、解压和负载不均的开销。

## 结构化与非结构化

按剪枝粒度分三类：

| 类型 | 粒度 | 索引开销 | 能否整块跳过 |
|---|---|---|---|
| 非结构化 (Unstructured) | 单个元素，位置任意 | 高，每个非零值都要记位置 | 稠密阵列上基本不能 |
| 结构化 (Structured) | 整块、整通道、整行 | 低，块表或位图即可 | 可以 |
| 半结构化 (Semi-structured, N:M) | 每 M 个连续元素保留 N 个 | 中，按组存掩码 | 取决于硬件是否支持 |

非结构化剪枝在研究中可做到 90% 量级的稀疏度（Deep Compression 一类流程），但位置随机、访存不连续，稠密硬件读进来的仍是整块数据，带宽没省；工程上以精度回归后的实际稀疏度为准。结构化把零聚成整块，kernel 才能干脆不对这一块发 [Cube](/npu-glossary/device-hardware/cube-unit) 矩阵乘指令；代价是同稀疏度下精度更差——块越大，一起被剪掉的非零值越多，也越依赖 fine-tune。

半结构化是折中。NVIDIA 从 Ampere 起为稀疏 Tensor Core 定义了 2:4 模式（每 4 个连续元素保留 2 个非零），并以此给出“稀疏算力翻倍”的口径：它限定为 2:4（50%）这一种模式、相对同精度稠密算力 2×，是那套硬件与库的定义。**昇腾公开资料里没有对应的统一 2:4 稀疏指令**，也没有公开的“稀疏算力”档位（截至 2026-12 为未公开），把 2:4 的倍数套到 910B 或 950 上会算错。950 的 FP8 1 PFLOPS / FP4 2 PFLOPS 是精度口径，与稀疏无关（发布会口径，见[芯片规格总表](/npu-glossary/specs)）。

## 稀疏存储格式

省不省带宽，先看存成什么格式：

```text
CSR（按行压缩）：val[] 存非零值，col[] 存列号，rowPtr[] 存每行起点
  稠密 3×4（· 表示 0）        val    = [1, 2, 3, 4, 5]
  1 · 2 ·                    col    = [0, 2, 1, 3, 3]
  · 3 · 4                    rowPtr = [0, 2, 4, 5]
  · · · 5
```

- **稠密 + 掩码**：存储不变，只在计算时把被剪位置乘 0；保证数值正确，但既不省字节也不省乘加。
- **COO / CSR / CSC**：存非零值加索引，适合元素级稀疏，索引本身占字节。
- **块稀疏（BSR / 块位图）**：按固定大小的块记“有/无”，索引开销随块变大迅速下降。

`4096×4096` 的 FP16 权重是 `4096² × 2 B ≈ 33.6 MB`。若做 50% 元素级稀疏、列索引按 4 B 算，每个原始元素摊到 `0.5×2 + 0.5×4 = 3 B`，比稠密的 2 B 多 50%——这是“稀疏了反而更慢”的常见来源。稀疏度到 90% 才降到 `0.1×2 + 0.1×4 = 0.6 B`，约为稠密的 30%。换成 128×128 的块稀疏：`4096/128 = 32`，共 1024 个块，块表按 4 B/块只有 4 KB，相对 33.6 MB 可以忽略，索引不再是问题。

## 收益与边界

| 环节 | 稀疏能否省 | 前提 |
|---|---|---|
| HBM 带宽 | 能 | 读进来的就是压缩格式，且没有先解压成稠密 |
| 乘加次数 | 只有跳零的算子能省 | 硬件或指令支持按块、按 N:M 跳过 |
| 片上容量 | 能 | 压缩块直接进 [UB (Unified Buffer)](/npu-glossary/device-hardware/unified-buffer) 或 L1，不必先展开 |
| 端到端时延 | 取决于实现 | 索引、解压、负载均衡的额外开销小于省下的部分 |

对 decode 这类[带宽受限 (Memory Bound)](/npu-glossary/perf/memory-bound)的推理，稀疏化的价值在权重字节，但只有**块稀疏且块表可忽略**时字节才近似减半（见上节 128×128 的算例），时间下限才跟着降；元素级稀疏在 50% 档反而多费 50% 字节。这条路还有前提——kernel 读的就是压缩格式。如果流程是“先解压成稠密张量、再调稠密 Matmul”，HBM 流量没少，还多一遍写回。

算力侧不要指望：Cube 是稠密矩阵单元，公开资料没有零值跳过的说明，掩码或乘 0 不会让 Matmul 变短。算力上的收益来自“整块不发指令”，也就是把稀疏矩阵拆成若干小的稠密矩阵乘、跳过全零块。这也是块稀疏比元素级稀疏更适合硬件的原因：前者落到“少发几次 Matmul”，后者只能“多发一次 gather”。

稀疏化没有通用加速比，也没有昇腾上“稀疏 X% 提速 Y 倍”的官方结论；收益取决于稀疏模式、算子实现与 batch 形状，只能在目标模型上用 [msprof](/npu-glossary/host-software/msprof) 实测。

## 算子与库支持

- **Cube 的 Matmul 是稠密接口**：输入是 ND 或分形格式的完整矩阵，没有“跳过零”的参数。
- **Ascend C 没有公开的稀疏矩阵乘接口**：公开文档里没有面向稀疏张量的 Matmul 或 SpMV 高阶 API（截至 2026-12 未见，以 [CANN](/npu-glossary/host-software/cann) 版本为准）。块稀疏要自己在 host 侧算块表，kernel 里只对非零块发 Matmul。
- **算子库没有公开的稀疏 GEMM**：CANN [算子库 (Operator Library)](/npu-glossary/host-software/operator-library)的矩阵乘、ATB 融合算子都按稠密实现；框架导出的稀疏张量在 NPU 上走稠密还是自定义算子，逐算子未公开，需实测。
- **950 的访存粒度更细**：从 512 B 降到 128 B，对稀疏访问更友好（见 [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)）。

掩码路线只保证数值、不省算力：

```cpp
// 骨架：用 0/1 掩码把剪枝后的权重补密再算；不能直接编译
extern "C" __global__ __aicore__ void mask_apply(
    GM_ADDR w, GM_ADDR mask, GM_ADDR out, uint32_t total)
{
    constexpr uint32_t TILE_BYTES = 16 * 1024;
    TPipe pipe;
    TQue<TPosition::VECIN, 1> inQueW, inQueM;
    TQue<TPosition::VECOUT, 1> outQue;
    pipe.InitBuffer(inQueW, 2, TILE_BYTES);
    pipe.InitBuffer(inQueM, 2, TILE_BYTES);
    pipe.InitBuffer(outQue, 2, TILE_BYTES);

    GlobalTensor<half> wGm, mGm, oGm;
    wGm.SetGlobalBuffer((__gm__ half*)w, total);
    mGm.SetGlobalBuffer((__gm__ half*)mask, total);   // 掩码是 0/1，不是位置索引
    oGm.SetGlobalBuffer((__gm__ half*)out, total);

    uint32_t tileLen = TILE_BYTES / sizeof(half);   // 省略 tile 循环
    uint32_t offset = GetBlockIdx() * (total / GetBlockNum());

    LocalTensor<half> wLocal = inQueW.AllocTensor<half>();
    LocalTensor<half> mLocal = inQueM.AllocTensor<half>();
    DataCopy(wLocal, wGm[offset], tileLen);
    DataCopy(mLocal, mGm[offset], tileLen);
    inQueW.EnQue(wLocal);
    inQueM.EnQue(mLocal);

    LocalTensor<half> a = inQueW.DeQue<half>();
    LocalTensor<half> b = inQueM.DeQue<half>();
    LocalTensor<half> o = outQue.AllocTensor<half>();
    Mul(o, a, b, tileLen);                 // Vector 逐元素相乘，没有跳过零
    outQue.EnQue(o);
    inQueW.FreeTensor(a);
    inQueM.FreeTensor(b);

    LocalTensor<half> res = outQue.DeQue<half>();
    DataCopy(oGm[offset], res, tileLen);
    outQue.FreeTensor(res);
}
```

真正省算力的写法是读块表、只对非零块发 `Matmul`，要配合 `TCubeTiling` 与 host 侧块表，代码量与 tiling 强相关，这里不铺开。落地顺序：先量化压字节，再看剪枝能否在不掉点的前提下把非零块变规整；剪完必须 fine-tune，并用 msprof 核对实际 HBM 字节数，而不只看参数里的稀疏度。

## 相关链接

- [量化](/npu-glossary/perf/quantization)
- [带宽受限](/npu-glossary/perf/memory-bound)
- [算术强度](/npu-glossary/perf/arithmetic-intensity)
- [Cube 计算单元](/npu-glossary/device-hardware/cube-unit)
- [芯片规格总表](/npu-glossary/specs)

## 参考

- 华为 CANN 文档（按版本核对 Ascend C 接口清单与算子支持范围）：<https://www.hiascend.com/document>
- CANN 基本架构（UB 192 KB / L1 512 KB / L0C 128 KB，910B 口径）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
- NVIDIA Technical Blog《Structured Sparsity in the NVIDIA Ampere Architecture》（2:4 稀疏 Tensor Core 与相对同精度稠密的 2× 口径）：<https://developer.nvidia.com/blog/structured-sparsity-in-the-nvidia-ampere-architecture-and-applications-in-search-engines/>
- Han 等《Deep Compression》（ICLR 2016，剪枝到 90% 量级稀疏度的代表工作）：<https://arxiv.org/abs/1510.00149>
