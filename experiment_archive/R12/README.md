# R12 · 优化工具调度

[总表](../README.md) · [训练 YAML](train.yaml) · [工具与奖励 YAML](tool.yaml) · [公共配置](../shared/restoration_common_config_4gpu.yaml)

**目标**：降低分阶段 rollout 的工具等待成本，关注吞吐和显存，不是奖励消融。

**设计参数**：Qwen3.5-9B 全参数 GRPO，2 卡，计划 4 轮 / 248 步。峰值 LR `1e-05`，Token 熵 `0.0002`，KL `0.06`，分支熵 `0.008`（固定）。

## 参数差异 · 相对 [R11](../R11/README.md)

| 字段 | 原值 | 本版 |
|---|---|---|
| `tool.park_models_on_cpu` | `未显式设置` | `True` |
| `tool.persistent_candidates` | `未显式设置` | `True` |
| `tool.schedule_lpt` | `未显式设置` | `True` |

## 奖励与实现

与上一份归档相比，奖励 YAML 参数不变。 balanced_v1：低收益同名重复按 0.5 × 此前使用次数扣分，单次最多 1.5；关闭轨迹级重复扣分。

成功修复单步：`4.0 × ΔIQA − 0.12 − 重复扣分`，低收益阈值 `≤ 0.03`。合法 Stop 为 0。[完整规则与代码依据](../shared/README.md)

配置相关提交 `d7c3bf5b`（不是运行时源码证明）。`b4284e9d` 优先调度长任务，`6b860e40` 复用候选进程，`83a2558e` 允许跨步驻留 CPU。

## 启动与续训证据

SwanLab 启动快照 1 份；启动记录不证明完成训练。未列出的材料未找到，不能用相邻版本替代。

- [版本启动脚本](launch.sh)
- 启动记录 · 基座：[ run-20261215_010048-798gpchw ](runs/run-20261215_010048-798gpchw.yaml)
