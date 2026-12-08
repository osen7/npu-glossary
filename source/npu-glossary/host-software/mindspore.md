# 什么是 MindSpore？

MindSpore 是华为的开源深度学习框架，和 PyTorch 一样支持自动微分、分布式训练和混合精度，但执行模型不同：默认图模式（Graph Mode），先把网络编译成图再执行；也可以切到 PyNative 逐行调试。它在昇腾上的定位类似 PyTorch + torch_npu，但框架和 Ascend 后端是同源的。

## 两种执行模式

| 模式 | 特点 | 适用 |
|---|---|---|
| Graph Mode | 先构图再编译执行，性能好，调试难 | 训练/推理部署 |
| PyNative | 逐算子执行，像 PyTorch | 调试、研究 |

```python
import mindspore as ms

ms.set_context(mode=ms.GRAPH_MODE, device_target="Ascend", device_id=0)
```

`device_target="Ascend"` 指定昇腾后端；`device_id` 是本进程用的卡。切 PyNative 把 `mode` 改成 `ms.PYNATIVE_MODE`，但性能特征会变，不要拿 PyNative 的耗时当部署指标。

## 最小训练结构

```python
import mindspore as ms
from mindspore import nn

ms.set_context(mode=ms.GRAPH_MODE, device_target="Ascend", device_id=0)

net = nn.Dense(784, 10)
loss_fn = nn.SoftmaxCrossEntropyWithLogits(sparse=True)
opt = nn.Momentum(net.trainable_params(), learning_rate=0.01, momentum=0.9)
model = ms.Model(net, loss_fn=loss_fn, optimizer=opt)
model.train(1, train_dataset)
```

`ms.Model` 封装了训练循环；自定义训练可以用 `ms.value_and_grad` 写前向/反向。数据侧用 `mindspore.dataset`，也可以接 `Dataset` 适配层。

## 分布式：HCCL

多卡训练通过 `mindspore.communication` 初始化 HCCL：

```python
import mindspore as ms
from mindspore.communication import init, get_rank, get_group_size

ms.set_context(mode=ms.GRAPH_MODE, device_target="Ascend")
ms.set_auto_parallel_context(
    parallel_mode=ms.ParallelMode.DATA_PARALLEL,
    gradients_mean=True,
)
init()   # 多卡时调用；单卡不要调
print(get_rank(), get_group_size())
```

启动多用 `msrun`（`--worker_num`/`--local_worker_num` 指定进程数），rank 和 world_size 由启动器注入。HCCL 的拓扑、超时和网卡绑定与 PyTorch 侧共用同一套底层，排查思路也一致。

## 混合精度

`mindspore.amp` 提供自动混合精度：

```python
from mindspore import amp

net = amp.auto_mixed_precision(net, amp_level="O2")
```

`O2` 通常把算子降到 FP16/BF16、保留部分 FP32；具体级别和算子白名单随版本变化，精度回归不能省。950 的 FP8/FP4 需要 CANN 9.x 和对应的 MindSpore 版本，不能拿 910B 的 `O2` 经验直接套。

## 从 PyTorch 迁移

- **API 映射**：`nn.Module`/`nn.Dense`/`nn.Conv2d` 概念相近，但初始化、优化器、数据加载接口不同。
- **执行模式**：PyTorch 的 eager 对应 PyNative；Graph Mode 下动态 shape/控制流有限制。
- **分布式**：PyTorch 的 `init_process_group("hccl")` 对应 MindSpore 的 `init()` + `set_auto_parallel_context`。
- **算子覆盖**：不支持的算子会报错或回退，迁移前先跑一遍算子清单。

## 性能与调试

- 用 `ms.profiler` 或 [msprof](/npu-glossary/host-software/msprof) 看算子耗时、流水和 HBM 带宽。
- Graph Mode 的报错位置常指向图节点，不是 Python 行号；先用 PyNative 复现，再回 Graph Mode。
- 混合精度/分布式出问题，先关掉 AMP、单卡跑通，再逐项打开。

## 相关链接

- [PyTorch NPU](/npu-glossary/host-software/pytorch-npu)
- [HCCL 集合通信](/npu-glossary/host-software/hccl)
- [CANN](/npu-glossary/host-software/cann)
- [量化工具](/npu-glossary/host-software/quantization-tools)
- [msprof](/npu-glossary/host-software/msprof)

## 参考

- MindSpore 官方文档：<https://www.mindspore.cn/docs/zh-CN/master/index.html>
- MindSpore Ascend 分布式训练：<https://www.mindspore.cn/tutorials/zh-CN/master/parallel/overview.html>
