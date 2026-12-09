# 什么是 Vector 计算单元？

Vector 计算单元是昇腾 AI Core 中执行 SIMD 向量运算的模块，负责激活函数、归一化、逐元素算术、类型转换、归约等非矩阵计算。它的操作数在 Unified Buffer (UB) 上，不直接访问 HBM。

## 在流水中的位置

```text
GM → L2 → UB → Vector → UB → GM
              ▲
              └── Scalar 负责循环、地址和同步
```

910B 起 Cube 核（AIC）和 Vector 核（AIV）分离部署，AIV 数量约为 AIC 的 2 倍。纯 Vector 算子的 `block_dim` 按 AIV 数量配置；Cube/Vector 融合算子要按 AIC 与 AIV 的组合数配置，不能一律按 AIV 翻倍（规则见 [AI Core](/npu-glossary/device-hardware/ai-core)）。

## 常见算子

| 类别 | Ascend C 接口示例 |
|---|---|
| 算术 | `Add`、`Sub`、`Mul`、`Div`、`Muls`、`Adds` |
| 激活 | `Relu`、`LeakyRelu`、`Sigmoid`、`Gelu` |
| 超越函数 | `Exp`、`Log`、`Sqrt`、`Rsqrt`、`Pow` |
| 比较/选择 | `Compare`、`Select`、`Max`、`Min` |
| 类型转换 | `Cast` |
| 归约 | `ReduceSum`、`ReduceMax`、`ReduceMin` |

具体接口随 CANN 版本变化，写算子时以对应版本的《Ascend C API 参考》为准；不要凭名字猜参数。

## 一个完整的 Vector 例子

下面的加法算子展示了 `TPipe`/`TQue` 的标准写法：

```cpp
#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t TILE_LEN = 8 * 1024;  // half 元素个数

class KernelAdd {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t total)
    {
        this->total = total;
        xGm.SetGlobalBuffer((__gm__ half*)x, total);
        yGm.SetGlobalBuffer((__gm__ half*)y, total);
        zGm.SetGlobalBuffer((__gm__ half*)z, total);
        pipe.InitBuffer(inQueX, 1, TILE_LEN * sizeof(half));
        pipe.InitBuffer(inQueY, 1, TILE_LEN * sizeof(half));
        pipe.InitBuffer(outQueZ, 1, TILE_LEN * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        uint32_t perCore = total / GetBlockNum();
        uint32_t start = GetBlockIdx() * perCore;
        uint32_t end = (GetBlockIdx() == GetBlockNum() - 1) ? total : start + perCore;
        for (uint32_t off = start; off < end; off += TILE_LEN) {
            uint32_t n = (end - off < TILE_LEN) ? (end - off) : TILE_LEN;
            CopyIn(off, n);
            Compute(n);
            CopyOut(off, n);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t off, uint32_t n)
    {
        LocalTensor<half> x = inQueX.AllocTensor<half>();
        LocalTensor<half> y = inQueY.AllocTensor<half>();
        DataCopy(x, xGm[off], n);
        DataCopy(y, yGm[off], n);
        inQueX.EnQue(x);
        inQueY.EnQue(y);
    }

    __aicore__ inline void Compute(uint32_t n)
    {
        LocalTensor<half> x = inQueX.DeQue<half>();
        LocalTensor<half> y = inQueY.DeQue<half>();
        LocalTensor<half> z = outQueZ.AllocTensor<half>();
        Add(z, x, y, n);
        outQueZ.EnQue(z);
        inQueX.FreeTensor(x);
        inQueY.FreeTensor(y);
    }

    __aicore__ inline void CopyOut(uint32_t off, uint32_t n)
    {
        LocalTensor<half> z = outQueZ.DeQue<half>();
        DataCopy(zGm[off], z, n);
        outQueZ.FreeTensor(z);
    }

    TPipe pipe;
    TQue<TPosition::VECIN, 1> inQueX, inQueY;
    TQue<TPosition::VECOUT, 1> outQueZ;
    GlobalTensor<half> xGm, yGm, zGm;
    uint32_t total;
};

extern "C" __global__ __aicore__ void add_kernel(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t total)
{
    KernelAdd op;
    op.Init(x, y, z, total);
    op.Process();
}
```

注意两点：`DataCopy` 按 32 字节对齐搬运，尾块不是 16 个 half 的整数倍时要单独处理；上面是单缓冲示例，开双缓冲要把 `InitBuffer(inQueX, 1, ...)` 的 num 改成 2（不是改 `TQue` 的模板 depth）。

## 性能要点

- **UB 容量是硬约束**：910B 单核 192 KB，双缓冲后每个 buffer 只剩 96 KB 左右。
- **少做类型转换**：`Cast` 也是 Vector 指令，频繁 FP16↔FP32 会吃掉算力。
- **尽量向量化**：把标量循环改成整块 `Add`/`Mul`，不要让 Scalar 逐元素跑。
- **注意对齐**：UB 访问 32 字节对齐，非对齐会走慢路径或直接报错。

## 950 系列

950 的微架构从 SIMD 升级为 SIMD/SIMT 双模式，并提高了 Vector 算力配比；具体每核 Vector 宽度、UB 容量未公开。已有 Vector 算子需要按新指令集重新调优，不能假设二进制兼容。

## 相关链接

- [AI Core](/npu-glossary/device-hardware/ai-core)
- [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)
- [Scalar 计算单元](/npu-glossary/device-hardware/scalar-unit)
- [Ascend C](/npu-glossary/device-software/ascend-c)

## 参考

- CANN 基本架构（UB / L1 / L0 容量与数据通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
- 华为 CANN 文档总入口（按版本选择算子开发 / 运行时 / 工具章节）：<https://www.hiascend.com/document>
