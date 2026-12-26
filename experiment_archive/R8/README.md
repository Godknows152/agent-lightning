# R8 · 统一训练和验证采样

[总表](../README.md) · [训练 YAML](train.yaml) · [工具与奖励 YAML](tool.yaml) · [公共配置](../shared/restoration_common_config_4gpu.yaml)

**目标**：让验证沿用训练采样参数及轨迹数，将验证批量对齐训练批量。

**设计参数**：Qwen3.5-9B 全参数 GRPO，2 卡，计划 4 轮 / 248 步。峰值 LR `3e-05`，Token 熵 `0.0012`，KL `0.06`，分支熵 `0.008`（固定）。

## 参数差异 · 相对 [R7](../R7/README.md)

| 字段 | 原值 | 本版 |
|---|---|---|
| `actor_rollout_ref.rollout.val_kwargs.do_sample` | `未显式设置` | `${actor_rollout_ref.rollout.do_sample}` |
| `actor_rollout_ref.rollout.val_kwargs.n` | `未显式设置` | `${actor_rollout_ref.rollout.n}` |
| `actor_rollout_ref.rollout.val_kwargs.temperature` | `未显式设置` | `${actor_rollout_ref.rollout.temperature}` |
| `actor_rollout_ref.rollout.val_kwargs.top_k` | `未显式设置` | `${actor_rollout_ref.rollout.top_k}` |
| `actor_rollout_ref.rollout.val_kwargs.top_p` | `未显式设置` | `${actor_rollout_ref.rollout.top_p}` |
| `data.val_batch_size` | `未显式设置` | `${data.train_batch_size}` |

## 奖励与实现

与上一份归档相比，奖励 YAML 参数不变。 旧版未指定 profile；低收益同名重复按 2.75 × 此前使用次数扣分，另有轨迹重复扣分。

成功修复单步：`4.0 × ΔIQA − 0.12 − 重复扣分`，低收益阈值 `≤ 0.03`。合法 Stop 为 0。[完整规则与代码依据](../shared/README.md)

配置相关提交 `c44f412c`（不是运行时源码证明）。采样路径定位参考 `a34f9de1`；`c44f412c` 引入 R8，`23a8bd85` 后补验证覆盖。早期实际验证口径未知。

## 启动与续训证据

SwanLab 启动快照 0 份；启动记录不证明完成训练。未列出的材料未找到，不能用相邻版本替代。
