# 什么是内核 (Kernel)？

内核（Kernel）是 Ascend C 里跑在 [AI Core](/npu-glossary/device-hardware/ai-core) 上的设备侧入口函数：用 `extern "C" __global__ __aicore__` 修饰，指针参数以 `GM_ADDR` 传入，标量参数按值传；一次启动会在 `blockDim` 个核上各跑同一份函数，每个核拿自己的核号，处理自己那一份数据。

## 签名里每一项在说什么

```cpp
// 声明形式，不含函数体
extern "C" __global__ __aicore__ void add_kernel(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling);
```

| 写法 | 含义 | 写错的后果 |
|---|---|---|
| `extern "C"` | 按 C 符号导出 | C++ 名字改编后 host 找不到入口 |
| `__global__` | 标记这是 kernel 入口，host 侧可调用 | 编译期不被识别为核函数 |
| `__aicore__` | 函数体在 AI Core 上执行 | 混入 host 侧 API，编译或链接失败 |
| 返回值 `void` | 核函数不返回值 | 返回值被忽略，结果要写回 GM |
| `GM_ADDR` | GM 上的地址（`__gm__ uint8_t*`） | 用 `GlobalTensor` 做形参，host 侧无法打包 |

`GM_ADDR` 只是一个地址，不是张量。核内第一件事是用 `GlobalTensor::SetGlobalBuffer((__gm__ half*)x, len)` 把地址包成带类型的视图，之后才能用 `DataCopy` 和下标访问。host 的指针不能直接解引用，device 也不认识 host 的虚拟地址——这条边界是 host/device 分离的通用约束，但昇腾的参数表里通常还多一个 tiling 指针。

标量参数按值传也很常见：`add_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t total)` 把长度这类小整数直接放进参数表，省掉一次 GM 读取；写法与约束见 [Ascend C](/npu-glossary/device-software/ascend-c)。参数顺序由 host 侧的打包顺序决定，两边必须逐位对齐：kernel 里漏掉一个参数不会在编译期报错，只会读到错误的地址。

## 核内怎么分工

`blockDim`（文档里也写作 `block_dim`）表示这次启动用几个核，每个核用 `GetBlockIdx()` 取编号、`GetBlockNum()` 取总数。910B 上核内没有线程，一个核就是一条 Cube/Vector/MTE 流水，切分只能按核做，不存在逐线程索引：

```cpp
uint32_t perCore = total / GetBlockNum();
uint32_t start = GetBlockIdx() * perCore;
uint32_t end = (GetBlockIdx() == GetBlockNum() - 1) ? total : start + perCore;
```

这是片段：没处理 `total < GetBlockNum()` 时 `perCore` 退化为 0 的情形，实际要先把 blockDim 收敛到不超过 total，或给每核留一个元素的下限。末尾的核吃掉余数，否则数据尾部没人处理。

`blockDim` 按什么配，取决于分离架构上算子在哪个核执行：纯 Vector 算子按 AIV 数配，纯 Cube 算子按 AIC 数配，Cube/Vector 融合算子按"组合数"配——一个 AIC 与两个 AIV 成一组，910B1 是 24 组，不是 48。核数随 SKU 变，别写死，用 `GetCoreNumAiv()`/`GetCoreNumAic()` 从平台信息取；910B1 的 AIC 数另有 25 核的说法，跨 SKU 的代码只该依赖接口返回值。

## 与 host 侧 launch 的关系

host 侧先算[分块 (Tiling)](/npu-glossary/device-software/tiling)，再用内核调用符 `add_kernel<<<blockDim, nullptr, stream>>>(x, y, z, tilingGm)` 启动。调用符的完整形式是 `<<<blockDim, l2ctrl, stream>>>`，第二个参数是 L2 控制配置，不需要时传 `nullptr`；它自 CANN 8.x 提供，本文按 9.x 的接口写。也可以走 [AscendCL](/npu-glossary/host-software/ascendcl) 的 `aclrtLaunchKernel` 打包参数下发。两种方式都是异步的：返回只代表 task 进了 stream，不代表算完，要结果得等 stream 或 event。

| 概念 | host 侧 | device 侧 |
|---|---|---|
| 并行度 | `blockDim` | `GetBlockNum()` |
| 我是谁 | — | `GetBlockIdx()` |
| 参数 | 打包 args 与 `GM_ADDR` | 形参 + `GET_TILING_DATA` |
| 同步 | stream / event | `TQue`、`SetFlag`/`WaitFlag` |

## 一个 kernel 不等于一个算子

GE 图里的 task 与 kernel 不一一对应：一个 task 通常落在一个 kernel 上，但融合之后，图里的多个算子可能只发一个 kernel，反过来同一个 kernel 也能被不同 shape 的 task 复用。核函数体里通常只做"本核负责的那一段"，全局的 shape 推导与切块决策留在 host——"核数 × 每核块数 = 总块数"这笔账在 host 侧算清，kernel 只按 `GetBlockIdx()` 取自己那一段。这也是昇腾算子除了 kernel 还要带一份 tiling 的原因（见[算子 (Operator)](/npu-glossary/device-software/operator)）。

## 相关链接

- 下一跳：[Ascend C](/npu-glossary/device-software/ascend-c)
- 官方：华为 CANN 文档总入口（Ascend C 编程指南·核函数与内核调用符）：<https://www.hiascend.com/document>
