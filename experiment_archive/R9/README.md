# R9 · 降低惩罚和 Token 熵

[总表](../README.md) · [训练 YAML](train.yaml) · [工具与奖励 YAML](tool.yaml) · [公共配置](../shared/restoration_common_config_4gpu.yaml)

**目标**：减弱格式和重复惩罚，同时调低普通 Token 熵。不能把收益变化只归因于奖励。

**设计参数**：Qwen3.5-9B 全参数 GRPO，2 卡，计划 4 轮 / 248 步。峰值 LR `3e-05`，Token 熵 `0.0002`，KL `0.06`，分支熵 `0.008`（固定）。

## 参数差异 · 相对 [R8](../R8/README.md)

| 字段 | 原值 | 本版 |
|---|---|---|
| `actor_rollout_ref.actor.entropy_coeff` | `0.0012` | `0.0002` |
| `tool.repeat_action_penalty` | `0.75` | `0.0` |
| `tool.repeat_low_gain_penalty` | `2.0` | `0.5` |
| `tool.reward_profile` | `未显式设置` | `balanced_v1` |

## 奖励与实现

从旧版切换为分级惩罚；重复参数 0.75 / 2.0 → 0 / 0.5，定位失败不再扣分。 balanced_v1：低收益同名重复按 0.5 × 此前使用次数扣分，单次最多 1.5；关闭轨迹级重复扣分。

成功修复单步：`4.0 × ΔIQA − 0.12 − 重复扣分`，低收益阈值 `≤ 0.03`。合法 Stop 为 0。[完整规则与代码依据](../shared/README.md)

配置相关提交 `23a8bd85`（不是运行时源码证明）。`e3432a05` 接入分级处罚与环境异常处理；定位失败不再作为轨迹扣分项。

## 启动与续训证据

SwanLab 启动快照 1 份；启动记录不证明完成训练。未列出的材料未找到，不能用相邻版本替代。

- 启动记录 · 基座：[ run-20261212_203113-6mgv59d0 ](runs/run-20261212_203113-6mgv59d0.yaml)
