# R10 · 降低学习率并按轨迹聚合

[总表](../README.md) · [训练 YAML](train.yaml) · [工具与奖励 YAML](tool.yaml) · [公共配置](../shared/restoration_common_config_4gpu.yaml)

**目标**：降低更新幅度，先对轨迹内 Token 求均值，再对轨迹平均，避免长轨迹占更大权重。

**设计参数**：Qwen3.5-9B 全参数 GRPO，2 卡，计划 4 轮 / 248 步。峰值 LR `1e-05`，Token 熵 `0.0002`，KL `0.06`，分支熵 `0.008`（固定）。

## 参数差异 · 相对 [R9](../R9/README.md)

| 字段 | 原值 | 本版 |
|---|---|---|
| `actor_rollout_ref.actor.loss_agg_mode` | `未显式设置` | `seq-mean-token-mean` |
| `actor_rollout_ref.actor.optim.lr` | `3e-05` | `1e-05` |
| `actor_rollout_ref.actor.optim.zero_indexed_step` | `未显式设置` | `False` |

## 奖励与实现

与上一份归档相比，奖励 YAML 参数不变。 balanced_v1：低收益同名重复按 0.5 × 此前使用次数扣分，单次最多 1.5；关闭轨迹级重复扣分。

成功修复单步：`4.0 × ΔIQA − 0.12 − 重复扣分`，低收益阈值 `≤ 0.03`。合法 Stop 为 0。[完整规则与代码依据](../shared/README.md)

配置相关提交 `23a8bd85`（不是运行时源码证明）。设置 `zero_indexed_step: false`，首轮即使用非零预热学习率。

## 启动与续训证据

SwanLab 启动快照 1 份；启动记录不证明完成训练。未列出的材料未找到，不能用相邻版本替代。

- [fog_r10_pair_cron · launch.sh](scripts/fog_r10_pair_cron_launch.sh)
- 启动记录 · 基座：[ run-20261214_180543-057mftfq ](runs/run-20261214_180543-057mftfq.yaml)
- 配置检查：[ fog_r10_pair_cron_validated-0,1 ](validation/fog_r10_pair_cron_validated-0,1.yaml)
- 配置检查：[ fog_r10_pair_cron_validated-2,3 ](validation/fog_r10_pair_cron_validated-2,3.yaml)
