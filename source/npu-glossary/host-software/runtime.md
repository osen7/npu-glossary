# 什么是 CANN Runtime？

CANN Runtime 是 [CANN](/npu-glossary/host-software/cann) 里位于 AscendCL 与驱动之间的一层：AscendCL 是接口层，前缀 `aclrt` 的那批函数声明在 AscendCL 的头文件里，实现由 Runtime 提供；Runtime 向下把任务交给驱动，向上提供 stream、event、device 内存和设备管理。它和驱动不在同一层：Runtime 跑在用户态进程里，驱动跑在内核态，异常的表现层级也不同（掉卡、节点消失这类现象归驱动排查，见 [驱动与固件](/npu-glossary/host-software/driver)）。

这样分层的一个直接后果是：写业务代码只面对 AscendCL，做性能分析时才需要知道下面还有 Runtime。文档里的接口索引按 AscendCL 查，实现细节（排队、同步、内存策略）按 Runtime 理解。

## 四个对象

| 对象 | 语义 | 典型接口 |
|---|---|---|
| device | 物理/逻辑设备 | `aclrtSetDevice`、`aclrtResetDevice` |
| stream | 异步任务队列 | `aclrtCreateStream`、`aclrtSynchronizeStream` |
| event | 流内/流间同步点 | `aclrtCreateEvent`、`aclrtRecordEvent`、`aclrtStreamWaitEvent` |
| memory | device 内存 | `aclrtMalloc`、`aclrtMemcpy`、`aclrtFree` |

对象模型是 device/context/stream/event，但具体语义要按 CANN 的文档来：`aclrtMalloc` 必须显式给出页策略（`ACL_MEM_MALLOC_HUGE_FIRST` 优先大页，`ACL_MEM_MALLOC_HUGE_ONLY` 只接受大页，`ACL_MEM_MALLOC_NORMAL_ONLY` 只用普通页），没有“默认就行”的写法；设备的上下文也要显式建立，不能假定第一次调用会自动开好。

910B 单卡 HBM2e 容量按 SKU 为 64 GB（B1/B2/B3）或 32 GB（B4），见 [芯片规格总表](/npu-glossary/specs)。模型权重、KV cache、算子 workspace 都从这块 device 内存里分。Runtime 不区分这些用途，它只管地址与容量；区分用途的是框架和算子，所以“显存不够”的锅通常在分配策略，而不在 Runtime 这一层。

## 异步下发与同步点

```c
// 骨架：省略错误码检查、资源释放与算子下发细节
aclInit(NULL);                    // 初始化 CANN，必须先于其他接口
aclrtSetDevice(0);                // 选定设备，内部会建立 context

aclrtStream stream;
aclrtCreateStream(&stream);

// H2D 拷贝按 stream 异步：提交即返回
aclrtMemcpyAsync(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);

// 算子/模型执行同样挂在 stream 上（接口见 AscendCL 词条）
// ...

aclrtSynchronizeStream(stream);   // 本段的同步点
```

`aclrtMemcpyAsync` 和算子执行都是提交即返回：主机把任务塞进 stream 的命令队列后继续往下跑，设备侧按队列顺序执行。常见的同步点有三类：显式的 `aclrtSynchronizeStream`/`aclrtSynchronizeDevice`、event 等待，以及默认同步的 `aclrtMemcpy`。除此以外还有几处隐式同步，比如销毁 stream 会等其中任务结束，带 `WithTimeout` 的变体则在超时后返回错误码。

这里有两个常被忽略的后果。其一，异步接口的返回码只代表任务有没有成功入队，真正的执行错误要等到同步点才暴露，“明明返回成功却算错”多半是这么来的。其二，跨流依赖必须自己声明：在流 A 上 `aclrtRecordEvent`，再让流 B 的 `aclrtStreamWaitEvent` 等它，Runtime 不会替你推断两条流之间的关系。集合通信同理，[HCCL](/npu-glossary/host-software/hccl) 的通信任务也挂在 stream 上排队，它的完成顺序同样由流决定。

每多一个同步点，主机与设备之间就多一次往返；循环体里只要出现同步，流水线基本就断了。

## 内存池，以及它和驱动的边界

Runtime 管 device 内存的申请、释放与地址映射，`aclrtMalloc` 的申请策略决定优先拿哪类页。反复申请释放的代价不只是系统调用，还有碎片和隐式同步，所以框架层普遍在 Runtime 之上再叠一层缓存池（PyTorch 侧的缓存分配器就是这一类），用完的内存不立即还回去。主机侧要高带宽拷贝得用锁页内存（`aclrtMallocHost`），否则 H2D 容易退化成同步拷贝。

边界可以这样记：**地址与排队**归 Runtime，它负责申请到的这段 device 内存在哪、何时可写、stream 上的任务何时算完；**设备本身**归驱动，枚举、映射、中断与超时都由内核态处理。所以查显存不够先看分配策略与多进程占用，查设备消失再去驱动层（见 [驱动与固件](/npu-glossary/host-software/driver)）。

还有一条使用上的注意：一张卡上跑多个进程时，各自的缓存池互不知情。两个进程都只申请到“自己看着够用”的容量，合起来就会撞上整卡上限，第二个进程通常在第一次大分配时才报内存不足。

## 相关链接

- [CANN](/npu-glossary/host-software/cann)
- [AscendCL](/npu-glossary/host-software/ascendcl)
- [HCCL 集合通信](/npu-glossary/host-software/hccl)
- [驱动与固件](/npu-glossary/host-software/driver)
- [msprof](/npu-glossary/host-software/msprof)
- 《AscendCL 应用开发接口》`aclrtMemMallocPolicy` 枚举：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850alpha001/API/appdevgapi/aclcppdevg_03_1346.html>
