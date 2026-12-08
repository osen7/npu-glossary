# 什么是 torch_npu（PyTorch NPU 适配）？

torch_npu 是 PyTorch 的昇腾适配插件：装上并 `import torch_npu` 之后，PyTorch 里多出一个 `npu` 设备类型，`tensor.to("npu:0")`、`torch.npu.*` 才开始可用。它的定位是 PyTorch 与 [CANN](/npu-glossary/host-software/cann) 之间的适配层——把 PyTorch 的算子调用、设备管理和集合通信翻译成 [AscendCL](/npu-glossary/host-software/ascendcl)、Runtime 与 [HCCL](/npu-glossary/host-software/hccl) 的调用，自己并不实现算子。

接口面比“换个 device 字符串”大得多：算子映射（把 aten 算子接到 CANN 的算子实现）、设备与流管理、分布式通信后端、profiling 入口，都在这一层。

## 版本与安装

版本要三方对齐：PyTorch、torch_npu、CANN 三者必须匹配。只升其中一个的常见现象是 `import torch_npu` 直接失败，报 `undefined symbol` 一类符号错误，或者提示 CANN 版本不匹配；这属于加载期就暴露的问题。装完可以用一行命令确认：`python3 -c "import torch; import torch_npu; a = torch.randn(3, 4).npu(); print(a + a)"`，能打出 `device='npu:0'` 的张量即为通。

## 从 CPU 到 NPU 的最小改动

```python
import torch
import torch_npu                       # 必须在 import torch 之后，负责注册 npu 后端

torch.npu.set_device(0)                # 选定本进程使用的卡
print(torch.npu.is_available(), torch.npu.device_count())

x = torch.randn(4, 3, 224, 224)
x = x.to("npu:0")                      # 等价于 x.npu()，后者落到当前卡
y = x * 2 + 1
torch.npu.synchronize()                # 同步点：测时间时才需要
print(y.cpu())
```

迁移的机械部分很短：`device="cuda"` 换成 `device="npu"`，`.cuda()` 换成 `.npu()`，`torch.cuda.*` 换成 `torch.npu.*`。需要注意 `torch.npu.set_device(0)` 设的是**当前进程的默认卡**：之后省略卡号的 `.to("npu")` 都落到这张卡上，显式写 `npu:1` 仍然能跨卡，但跨卡拷贝要付通信代价。

机械替换之后，剩下的问题集中在 dtype、张量连续性、动态 shape 和分布式几处，下面按现象归类。

## 常见迁移问题

| 问题 | 现象 | 处理 |
|---|---|---|
| dtype | `float64`/double 的算子不支持，或退回 CPU 执行 | 建模阶段就用 float32/float16；进 NPU 前 `.float()` |
| 非连续张量 | permute/transpose 之后接某些算子报错，或悄悄多一次拷贝 | 部分算子要求输入连续（典型是 reshape 与需要按 stride 访存的算子），必要时显式 `.contiguous()` |
| 动态 shape | 每来一个新 shape 就重选 tiling，越跑越慢 | 固定 batch，或只枚举少数档位 |
| HCCL 初始化 | `init_process_group` 卡住、超时或 rank 不齐 | 用 `backend="hccl"`，对齐 rank/world_size 与 MASTER_ADDR/PORT；旧版本还需要 rank table 文件 |
| 隐式同步 | 循环里 `.item()`、`print(tensor)`、`.cpu()` | 累积到 step 末再回读 |

回退到 CPU 执行不会报错，但会让算子脱离 NPU 的流水，所以看到“能跑但很慢”时，先确认算子真的落在 NPU 上：看结果张量的 `device` 或框架侧 profiler 的算子表，比猜快。

多卡训练里通常一个进程独占一张卡：启动前用 `ASCEND_RT_VISIBLE_DEVICES` 给每个进程分配可见卡，进程内的 `torch.npu.set_device(0)` 就是在可见范围内选号。两者混用时容易“看起来选了 3 号卡、实际落到 0 号”，排查时先打印 `torch.npu.current_device()` 与 `npu-smi info` 的占用对一遍。

低精度方面，910B 支持 bfloat16，950 起支持 FP8/FP4（口径见 [芯片规格总表](/npu-glossary/specs)）。把 float32 换成 bfloat16 通常只改 autocast 与少数算子，但检查点和回读数据要统一成一种精度，否则精度对比时口径都不一样。

HCCL 那段最容易卡住：单机多卡可以用 `torchrun` 起进程，rank 与 local_rank 由环境变量注入，通信域在第一次集合操作时才真正建立。如果 MASTER_ADDR/PORT 不通，或各 rank 拿到的 world_size 不一致，表现往往不是报错，而是 init 阶段长时间无输出直到超时。

## 覆盖范围与排查分层

torch_npu 只覆盖 PyTorch 这一条路径，MindSpore、自研推理服务各有各的适配方式。动态 shape、混合精度、集合通信的最终行为由 [CANN](/npu-glossary/host-software/cann)、[Runtime](/npu-glossary/host-software/runtime) 和 HCCL 决定，torch_npu 只负责把参数传下去。算子覆盖率也不是 100%，不支持的 aten 算子会直接报错，部分版本会回退到 CPU 并打警告。

排查同样要分层：Python 侧先看算子有没有落到 NPU、有没有 CPU 回退；设备侧用 [msprof](/npu-glossary/host-software/msprof) 看 kernel 与流水；再往下才是 Runtime 和驱动。

## 相关链接

- [CANN](/npu-glossary/host-software/cann)
- [HCCL 集合通信](/npu-glossary/host-software/hccl)
- [AscendCL](/npu-glossary/host-software/ascendcl)
- [ATC 模型转换](/npu-glossary/host-software/atc)
- [CANN Runtime](/npu-glossary/host-software/runtime)
- torch_npu 源码仓：<https://gitcode.com/Ascend/pytorch>
- 《TorchNPU 安装说明》（7.0.0）：<https://www.hiascend.com/document/detail/zh/Pytorch/700/configandinstg/instg/insg_0001.html>
