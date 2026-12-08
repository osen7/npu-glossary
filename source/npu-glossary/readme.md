# 昇腾 NPU 术语词典

本词典覆盖昇腾 NPU 的硬件架构、片上存储、软件栈和性能优化，目标是给出一份**可核对**的中文术语参考：每个数字都有出处，未公开的参数不编造。

## 怎么读

- 先看 [芯片规格总表](/npu-glossary/specs)：310/310P/910A/910B/910C/950PR/950DT/960/970/980 的关键参数都在这里，其他页面只引用、不重复维护。
- 硬件章从 [达芬奇架构](/npu-glossary/device-hardware/davinci-architecture) 开始，按 AI Core → Cube/Vector/Scalar → MTE → L0/L1/L2/UB → HBM 的顺序读。
- 关心 950 系列的读者可直接看 [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)。
- 软件章从 [Ascend C](/npu-glossary/device-software/ascend-c) 开始；主机侧看 [CANN](/npu-glossary/host-software/cann)。

## 版本与口径

- 当前版本：2026-12。
- “官方”指华为/CANN 文档明确给出的参数；“公开报道”指华为全联接大会及主流媒体报道；“未公开”表示厂商没有披露，本文不填数字。
- 代码示例基于 CANN 9.x 的 Ascend C 接口，标注“骨架”的示例省略了 tiling、workspace 等工程细节，不能直接编译。

## 贡献

欢迎提交 Issue/PR 纠错或新增词条。新增前请先读 [编写规范](/npu-glossary/contributors)；至少保证：数字有出处、代码对齐官方 API、不写推测。

## 许可

MIT License。
