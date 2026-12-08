# 什么是 msprof？

msprof 是 [CANN](/npu-glossary/host-software/cann) 自带的性能采集与分析工具，用来回答“这段时间设备在干什么、时间花在哪”。它把目标进程拉起来，在运行中采集算子、任务与搬运的耗时和硬件指标，最后导出成**时间轴（timeline）**和**汇总表（summary）**两类结果。

## 结果文件怎么组织

一次采集会生成一个 `PROF_*` 目录。timeline 总表 `msprof_*.json` 同时落在 `host/`、`device/` 和 `timeline/` 三处：前两处分别是主机侧下发与设备侧执行，`timeline/` 下的是两者合并后的结果，用 `chrome://tracing` 打开看的就是这一份。json 内部按层级组织，常见层级有 Ascend Hardware、CANN、CANN_Runtime 和 HCCL，分别对应设备侧任务、框架下发、运行时接口和集合通信。汇总表是 `*.csv`，按算子或接口统计耗时，常用的有 `op_summary_*.csv`（单算子明细）和 `op_statistic_*.csv`（按算子类型排序）。

## 怎么采

```bash
# 拉起训练/推理脚本并采集，其余开关按需追加
msprof --application="python3 run.py --epochs 1" --output=./prof_out
```

`--application` 是要采集的命令行，msprof 负责拉起子进程并在进程内挂采集；`--output` 是结果根目录，采集结果落在 `<output>/PROF_*/` 下，目录名建议保持原样，改名可能影响后续解析。这种“从零拉起”的方式拿到的是整个进程的完整数据，适合复现问题；已经在跑的服务进程不适用，要靠框架侧的 profiler 入口采集，比如 Ascend PyTorch Profiler（`torch_npu.profiler`），它底层仍是这套采集与解析，只是调用方式更贴近框架。两种方式的结果对不上时，先确认采集范围与开关是否一致。

## 采集本身的约束

采集有开销，开关越多、采样越密，对被测程序的扰动越大，所以定位“哪一步慢”时先用默认配置看整体，锁定区间后再加细粒度开关。官方文档给的几条硬约束也影响设计：采集时间建议控制在 5 分钟以内；磁盘和内存要预留约 20 倍于原始数据大小的空间；同一个 Device 上不支持并发拉起多个采集任务，也不能同时开两种采集工具；这是开发调测工具，不建议在生产环境长期开启。

## 看什么

- **timeline 先看空隙**：kernel 与 kernel 之间有没有长空洞、搬运和计算有没有重叠、每轮迭代之间有没有拖尾。空洞通常来自主机侧下发不及时、同步点过多，或者图被切碎了。
- **AI Core**：Cube 与 Vector 的忙碌比例，判断算力有没有被用满（见 [AI Core](/npu-glossary/device-hardware/ai-core)）。
- **MTE**：搬入/搬出流水的占用情况。910B 的 HBM 带宽是 1.6 TB/s（见 [芯片规格总表](/npu-glossary/specs)），实测带宽离这个数太远，先查是否连续、是否对齐，再看 [MTE](/npu-glossary/device-hardware/mte) 是不是被小搬运切碎了。
- **HBM**：读写带宽与容量占用，用来判断算子是不是带宽受限（见 [带宽受限](/npu-glossary/perf/memory-bound)）。
- **迭代轨迹**：训练场景看每轮的前向/反向耗时与迭代间隙，它回答的是“一轮为什么这么慢”，和“单个算子为什么慢”是两个问题。

这些指标要对着看，组合比单点有用：AI Core 忙碌率高而 MTE 占用低，说明数据供应不是瓶颈，先去查 [Tiling](/npu-glossary/device-software/tiling) 的切分和负载均衡；两者都低、timeline 上又都是空隙，说明设备大部分时间在等主机，往同步点和下发链路上查；搬运占用接近饱和而计算单元空闲，则是典型的带宽受限，先做连续化与对齐。

## 与 ncu / Nsight 的类比和差异

| 维度 | msprof | ncu | Nsight Systems |
|---|---|---|---|
| 定位 | CANN 自带，时间轴与硬件指标一起采 | 单 kernel 计数器 | 全局时间轴 |
| 采集入口 | `--application` 拉起整个进程 | 可 attach 到已运行进程 | 可 attach 到已运行进程 |
| 指标体系 | 按昇腾流水划分：Cube / Vector / MTE / Fixpipe | SM 内的指令与访存计数器 | 主机与设备的活动区间 |
| 结论能否照搬 | — | 不能，计数器语义不同 | 不能，流水划分不同 |

差异的根子在流水划分。GPU 的一个 SM 里，warp 调度、Tensor Core、访存单元处在同一套执行模型下，占用率是一个能横向比较的比值；昇腾的 Cube、Vector、[MTE](/npu-glossary/device-hardware/mte) 是并列的独立流水，各自有忙碌与等待，没有单一的“利用率”能概括。举个例子：一个矩阵乘在 GPU 上看到 SM 利用率 80%，说明算得比较满；同样规模的矩阵乘在 910B 上，若 MTE2 搬入没跟上，Cube 拿到数据时才满负荷、其余时间在等，此时该改的是数据搬运与双缓冲，而不是去调线程块数量。

## 相关链接

- [CANN](/npu-glossary/host-software/cann)
- [AscendCL](/npu-glossary/host-software/ascendcl)
- [MTE 搬运引擎](/npu-glossary/device-hardware/mte)
- [Roofline 模型](/npu-glossary/perf/roofline-model)
- [ATC 模型转换](/npu-glossary/host-software/atc)
- 华为 CANN《性能调优工具用户指南》（CANN 8.5.0）：<https://www.hiascend.com/document/detail/zh/canncommercial/850/devaids/Profiling/atlasprofiling_16_0001.html>
