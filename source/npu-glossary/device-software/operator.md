# 什么是算子 (Operator)？

算子（Operator）是昇腾上一次可下发的计算单元，由算子原型、tiling、kernel 和注册信息四部分组成，带着 shape/dtype/format 约束与一份可执行二进制，由 [CANN](/npu-glossary/host-software/cann) 里的图引擎（GE）或单算子接口下发到 [AI Core](/npu-glossary/device-hardware/ai-core) 或 AI CPU。它不是数学意义上的函数。

## 一个算子由哪几部分组成

- **原型**：算子名、输入输出、属性，以及每个输入支持的数据类型与数据排布。框架和图引擎靠它推导 shape/dtype，推不出来就在图编译阶段失败，根本到不了 kernel。Ascend C 工程里它写在 `op_host` 的 C++ `OpDef` 中；工程模板里的 JSON 是 msopgen 的算子配置，不是原型本身。
- **tiling**：host 侧按本次输入的 shape 算出的切块参数（[分块 (Tiling)](/npu-glossary/device-software/tiling)），与 kernel 一起下发。
- **kernel**：device 侧的核函数（[内核 (Kernel)](/npu-glossary/device-software/kernel)），用 [Ascend C](/npu-glossary/device-software/ascend-c) 或 [TBE](/npu-glossary/device-software/tbe) 编写。
- **注册信息**：算子信息库里的 dtype/format 支持列表、跑在 AI Core 还是 [AI CPU](/npu-glossary/device-hardware/ai-cpu)、以及编译产物的路径。

把算子当成 `y = f(x)` 是一种常见误解。公式不变，只把 dtype 换成 FP16、排布换成 NZ、尾块形状变一下，tiling 就要重算，kernel 可能整段重写；算子还带"在哪个引擎上执行""能不能被融合"这类调度属性。算子数也不等于 kernel 数：融合之后，图里的几个算子可能只剩一个 kernel。

## 与数学函数、kernel 的边界

| 维度 | 数学函数 | 昇腾算子 | kernel |
|---|---|---|---|
| 关注点 | 输入到输出的映射 | 原型 + tiling + 二进制 + 注册信息 | device 侧入口函数 |
| 关心硬件吗 | 不关心 | 关心容量、对齐、跑在哪个引擎 | 关心流水、buffer、同步 |
| 谁来调用 | 代码里直接调 | GE、aclnn 或 `aclrtLaunchKernel` | 算子下发时启动，一次多份 |
| 能否融合 | — | 能，由 GE 在图编译期决定 | 融合后多个算子可共用一个 kernel |

矩阵类算子（GEMM、Conv）跑在 [Cube 计算单元](/npu-glossary/device-hardware/cube-unit) 上，逐元素算子跑在 Vector 上，控制密集或动态 shape 的算子落到 AI CPU——"这个算子跑在哪"本身就是算子信息库要回答的问题。

## 自定义算子开发流程

| 阶段 | 做什么 | 产物 | 跑在哪 |
|---|---|---|---|
| 1. 原型 | 定义输入输出、属性、dtype/format 与 shape 推导 | `OpDef` 与算子信息库条目 | host |
| 2. tiling | 按片上容量算 `baseM/baseN/baseK`、`blockDim`，填 TilingData | tiling 函数与结构体 | host（编译期或运行期） |
| 3. kernel | 写 `extern "C" __global__ __aicore__` 核函数与 CopyIn/Compute/CopyOut | 算子二进制（`.o`/`.so`） | device（AI Core） |
| 4. 注册 | 填算子信息库、编译算子包并安装到 OPP | 算子包（`.run`） | host |

工程骨架可用 `msopgen` 生成：tiling 代码落在 `op_host`，核函数落在 `op_kernel`。四步里最容易返工的是第 2 步——tiling 改一次，kernel 的循环边界、对齐和双缓冲预算往往要跟着改。TBE 路线在同一套四步里的位置一样，只是 kernel 换成 Python DSL 加 schedule、搬运与调度由框架生成，两条路线的逐项对照见 [TBE 算子开发](/npu-glossary/device-software/tbe)。

## GE 如何调度算子

图模式下，框架图进入 GE 后先做图优化（常量折叠、算子融合、格式转换、图切分）和内存规划，再把每个 task 交给 Runtime 下发；AI Core 不适合跑的算子（控制密集、动态 shape）落到 AI CPU。自定义算子必须先把原型和算子信息库注册进去，否则 GE 在图编译阶段就报"算子未注册"，没有机会执行 kernel。

单算子模式走 aclnn 接口或 [AscendCL](/npu-glossary/host-software/ascendcl) 的 `aclrtLaunchKernel`，由 host 直接下发，不经过图编译与算子融合，也就没有融合机会（执行仍由 GE 的单算子执行器承载）。tiling 一定在下发前算好：静态 shape 可以在编译期算，动态 shape 只能运行期算，分档是常见折中。GE 内部的任务队列深度、融合策略与调度优先级未公开，不能拿 CUDA Graph 的经验去推。

## 相关链接

- 下一跳：[内核 (Kernel)](/npu-glossary/device-software/kernel)
- 官方：华为 CANN 文档总入口（算子开发与算子信息库）：<https://www.hiascend.com/document>
