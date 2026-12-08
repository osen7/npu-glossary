# 什么是昇腾驱动与固件？

昇腾驱动以驱动包的形式发布：内核态驱动把 PCIe 上的 NPU 变成一组可用的设备节点，用户态部分提供 `npu-smi` 这类运维工具和运行库；固件（firmware）跑在设备侧，管上电、加载、温度和错误上报。驱动包是 [CANN](/npu-glossary/host-software/cann) 之下最底层的一层：CANN 的 [Runtime](/npu-glossary/host-software/runtime) 通过驱动接口访问硬件，而不直接读写寄存器。

驱动和 Runtime 的分工要分清（见 [CANN Runtime](/npu-glossary/host-software/runtime)）：Runtime 在用户态做任务编排，驱动在内核态做设备控制。Runtime 出问题通常只影响一个进程，驱动或固件异常则往往表现为掉卡、`npu-smi` 查不到设备。

## 分层与组成

```text
框架/应用：PyTorch (torch_npu)、MindSpore、推理服务
CANN：GE / AscendCL / Runtime / HCCL / ATC / msprof
──────────────────────────────────────────────
驱动（内核态）：设备枚举、内存映射、任务队列、中断
驱动（用户态）：npu-smi、设备节点与运行库
固件（设备侧）：上电、加载、温度/功耗、错误上报
──────────────────────────────────────────────
昇腾硬件：310 / 910B / 910C / 950
```

这张图与 [CANN](/npu-glossary/host-software/cann) 词条的分层图同源，这里只保留与本词条相关的层。差别在归属：驱动和固件**不在 CANN 软件包里**，由单独的驱动/固件包安装，顺序是先驱动、后 CANN。固件升级一般要停机做，升级期间设备不可用，升完还要重新枚举（必要时重启主机）才能被驱动认回来。

具体分工是四件事。**设备枚举**给每张卡创建设备节点，容器里要挂载的也是这些节点（典型如 `/dev/davinci0`、`/dev/davinci_manager`）；**内存映射**让 device 内存的申请最终落到驱动的地址映射上，`aclrtMalloc` 只是上层接口；**任务队列与中断**负责把 Runtime 组好的 stream 任务排队下发，设备算完再通过中断通知主机；**错误上报**把超时、掉卡、温度越界这类设备侧事件汇总，以错误码的形式上抛给 Runtime，同时在 `npu-smi` 的 health 视图和内核日志里留下痕迹。

## npu-smi 常用命令

```bash
npu-smi info                     # 卡列表：型号、显存、温度、功耗、利用率；Version 为驱动版本
npu-smi info -t board -i 0       # 单卡详情：Software Version（驱动）/ Firmware Version（固件）
npu-smi info -t health -i 0      # 健康状态
npu-smi info -t temp -i 0        # 温度
npu-smi info -t usages -i 0      # 显存与算力占用
npu-smi -h                       # 子命令与 -t 的取值以帮助为准
```

默认的 `npu-smi info` 只打印工具版本和 `Version`（驱动版本），固件版本要加 `-t board` 才看得到。`-i` 后面跟的是**物理**设备编号，多卡机器上容易漏；`-t` 支持哪些取值随版本变化，拿不准就先 `npu-smi -h`。

物理编号和程序里的 device id 不是一回事：设置 `ASCEND_RT_VISIBLE_DEVICES` 之后，进程内可见的卡被重新映射成从 0 开始的逻辑编号。例如只对某进程暴露 2、3 号卡，进程里的 `0` 就对应物理 2 号卡。排障对不上号时，按型号或序列号确认是哪一张。

它对应 GPU 那边的 `nvidia-smi`，但只是运维入口，不是编程接口，程序里查设备信息走的是 Runtime 和 AscendCL。

装完驱动的自检可以按三步走：`npu-smi info` 能看到卡、`ls /dev/davinci*` 有节点、内核日志里没有 probe 失败。三步都过再装 CANN，否则报错会落在错误的层（比如把驱动问题当成模型转换问题去查）。

## 版本兼容

三样东西必须配套：**驱动/固件版本、CANN 版本、芯片型号**。版本用 `npu-smi info -t board -i N` 读，Software Version 是驱动、Firmware Version 是固件；配套关系查《CANN 版本配套关系》，例如 CANN 8.5.0 配套 Ascend HDK 25.5.X、25.3.X、25.2.X、25.0.X。跨大版本升级（例如 8.x → 9.x）要先升驱动/固件、再升 CANN，反过来经常在半路失败。

芯片侧同理：CANN 8.x 覆盖 910B/910C，950 需要 CANN 9.x 和配套驱动。驱动能识别一张卡，不代表 CANN 能用它。

版本不匹配的典型特征是“工具正常、初始化失败”：`npu-smi` 仍能列出设备，但程序在 `aclInit` 或紧随其后的 `aclrtSetDevice` 就返回非 0，而不是等到跑算子才出错。可操作的判据是三条命令——`ldd <可执行文件> | grep ascendcl` 看实际加载的库、`cat /usr/local/Ascend/version.info` 看 CANN 安装版本、`npu-smi info -t board -i 0` 看驱动版本，三者一起对照配套表；官方排查文档把这类失败归为驱动未正确加载、运行时库版本不一致、环境变量指向错误三类。

确实没有公开的部分是固件内部版本号的编号规则，本文不猜，按配套表核对即可。

## 相关链接

- [CANN](/npu-glossary/host-software/cann)
- [CANN Runtime](/npu-glossary/host-software/runtime)
- [AscendCL](/npu-glossary/host-software/ascendcl)
- [msprof](/npu-glossary/host-software/msprof)
- 《CANN 版本配套关系》（CANN 8.5.0）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/releasenote/releasenote_0000.html>
- 《aclInit 初始化失败常见原因排查》：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/maintenref/troubleshooting/docs/zh/FAQ/aclInit_initialization_failures.md>
