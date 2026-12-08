# 什么是访存连续性？

访存连续性（Memory Coalescing）指一次搬运覆盖的地址是否连续、起始地址与长度是否按硬件要求对齐。GPU 把这个词用在访存合并上：同一个 warp 内 32 个线程的地址连续，硬件就把它们合成一次事务；昇腾上没有这一步，靠你在 `DataCopy`/`LoadData` 里显式给出连续块或固定 stride，由 [MTE 搬运引擎](/npu-glossary/device-hardware/mte) 按 burst 发事务。

## 对齐要求

搬运参数先要过对齐这一关，不同目标存储的要求不一样：

| 目标存储 | 对齐 | 说明 |
|---|---|---|
| Unified Buffer (UB) | 32 B | Vector 的输入输出，逐元素算子最常踩 |
| L1 Buffer | 32 B | Cube 的输入中转 |
| L0A / L0B | 512 B | Cube 左右矩阵，按分形搬运 |
| L0C | 64 B | Cube 结果，由 Fixpipe 搬出 |

L0A/L0B 的 512 B 来自分形：16×16 的 FP16 分形正好 512 B。L0C 是例外，按 16 个 FP32 累加值即 64 B 对齐；[Ascend C](/npu-glossary/device-software/ascend-c) 里“UB 32 B、L0 512 B”是笼统说法。口径见文末参考里的 CANN《DataCopy 接口》文档。

```cpp
// 骨架：主块按 32 B 对齐切分，尾块用 DataCopyPad 补零搬入、按有效长度写回
// 省略 tiling 循环、多核切分与 UB 地址计算；不能直接编译
constexpr uint32_t TILE_BYTES = 16 * 1024;   // 16 KB，32 B 的整数倍
uint32_t tileLen = TILE_BYTES / sizeof(half);

uint32_t mainLen = (total / tileLen) * tileLen;
for (uint32_t off = 0; off < mainLen; off += tileLen) {
    DataCopy(ub, xGm[off], tileLen);        // 一次大块连续搬运
    // ... 计算 ...
    DataCopy(yGm[off], ub, tileLen);        // MTE3 搬出
}

if (mainLen < total) {
    uint32_t tail = total - mainLen;        // 尾块长度可能不足 32 B 的整数倍
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(tail * sizeof(half)), 0, 0, 0};
    DataCopyPadExtParams<half> padParams{true, 0, 0, 0};    // 右侧补 0 到 32 B
    DataCopyPad(tailUb, xGm[mainLen], padParams, copyParams);  // 搬入 tail 个有效元素
    // ... 只算前 tail 个元素，补齐部分不参与计算 ...
    DataCopyExtParams outParams{1, static_cast<uint32_t>(tail * sizeof(half)), 0, 0, 0};
    DataCopyPad(yGm[mainLen], tailUb, outParams);           // 按有效字节写回，padding 不落 GM
}
```

起始地址必须 32 B 对齐；`count × sizeof(T)` 未按 32 B 对齐时，`DataCopy` 按 32 B 向下取整、静默少搬，既不报错也不补零。补齐是 `DataCopyPad` 的能力：它按 `DataCopyExtParams` 的 `blockLen`（字节）搬有效数据，不足部分按 `padParams` 填常数。补零之后要把有效长度单独记下来，写回和计算都按有效长度截断。算力受限的算子同理——padding 只用于对齐搬运，别让它进 Cube 的累加（见[算力受限](/npu-glossary/perf/compute-bound)）。

## burst 与 MTE 搬运

MTE2/MTE3 以 burst 为单位向片上网络发请求：一段连续地址在一次 burst 里搬完，事务数少、有效字节占比高。由此有三条经验：

1. **连续优先**。大块连续搬运的带宽利用率最高，`DataCopy` 的 `count` 尽量大，不要用循环搬单元素——每多一次搬运就多一次流水开销与一次地址计算。
2. **stride 越小越好**。按行搬一个子矩阵时（行间有间隔），每一行都是一次独立的 burst；stride 越大，搬同样多的有效字节要发越多事务，有效带宽越低。
3. **粒度在变**。昇腾此前的访存粒度是 512 B，950 起降到 128 B（见 [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)）；更细的粒度对小算子、稀疏访问更友好，但按老粒度调好的 tiling 不能直接复用到 950 上。

可以用一个简单比例自查，也就是有效字节占比：`有效字节 ÷ 搬运覆盖的字节`。连续块接近 1，跨步访问与单元素搬运会掉到很低。按字节口径的 `DataCopyExtParams` 估，`blockLen` 是每块的有效字节、`srcStride` 是块间跳过的字节，比例约等于 `blockLen ÷ (blockLen + srcStride)`；连续搬运时 stride 为 0，比例就是 1。只看搬运总量会高估有效带宽，这个占比才能解释带宽为什么上不去。

搬运粒度还和 tiling 绑在一起：tile 字节数应当既是 32 B 的整数倍，又足够大到让 MTE 连续发若干 burst，而不是发一个就停。tile 太小，burst 之间填不满流水；tile 太大，UB 放不下第二份，双缓冲就没了。实操顺序是先按 UB 容量的一半（留出双缓冲）反推 tile 字节数，向下取整到 32 B 的倍数，最后单独处理尾块。

## 别把 GPU 的 128 B 事务套过来

GPU 的内存合并发生在硬件层：一个 warp 的 32 个线程各取 4 B，地址连续时正好凑成一个 128 B 事务，程序员能做的是“让相邻线程访问相邻地址”。

昇腾上这套类比会误导人：

- 910A/910B 的 Vector 是 SIMD，没有 warp，也没有“32 个线程的地址被合并”这回事；搬多少、从哪搬、stride 多少，都是你在 `DataCopy` 参数里写死的。
- 事务数由 count、stride、对齐三者共同决定，不由线程地址模式决定。“按 128 B 对齐就能合并”在昇腾上不成立，该看的是上表的 32 B/512 B。
- 合并的收益体现在 MTE 侧而不是 LSU 侧：要观察的是 MTE2/MTE3 的忙碌度与 HBM 实测带宽，而不是 warp 级的访存效率计数器。

真正要抄的是思路——“让一次搬运覆盖尽可能多的有效数据”，而不是具体的 128 B 数字。

## 相关链接

- [MTE 搬运引擎](/npu-glossary/device-hardware/mte)
- [BIU 总线接口单元](/npu-glossary/device-hardware/bus-interface-unit)
- [带宽受限](/npu-glossary/perf/memory-bound)
- [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)

## 参考

- 华为 CANN《DataCopy 接口》（对齐要求与 `DataCopyPad`）：<https://www.hiascend.com/document/detail/zh/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0102.html>
- 华为 CANN《存储单元》：<https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-storage-unit>
