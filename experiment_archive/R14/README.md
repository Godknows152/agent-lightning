# R14 · 降低固定分支熵

[总表](../README.md) · [训练 YAML](train.yaml) · [工具与奖励 YAML](tool.yaml) · [公共配置](../shared/restoration_common_config_4gpu.yaml)

**目标**：保留 R13 定位逻辑，检验将固定分支熵系数减半能否缓解后期退化。

**设计参数**：Qwen3.5-9B 全参数 GRPO，2 卡，计划 4 轮 / 248 步。峰值 LR `1e-05`，Token 熵 `0.0002`，KL `0.06`，分支熵 `0.004`（固定）。

## 参数差异 · 相对 [R13](../R13/README.md)

| 字段 | 原值 | 本版 |
|---|---|---|
| `actor_rollout_ref.actor.decision_point_branch_entropy_coeff` | `0.008` | `0.004` |

## 奖励与实现

与上一份归档相比，奖励 YAML 参数不变。 balanced_v1：低收益同名重复按 0.5 × 此前使用次数扣分，单次最多 1.5；关闭轨迹级重复扣分。

成功修复单步：`4.0 × ΔIQA − 0.12 − 重复扣分`，低收益阈值 `≤ 0.03`。合法 Stop 为 0。[完整规则与代码依据](../shared/README.md)

配置相关提交 `7981c224`（不是运行时源码证明）。保留多表面和 XML 回退；不改变分支熵算法。失败卡组单列，不能和主运行合并统计。

## 启动与续训证据

SwanLab 启动快照 4 份；启动记录不证明完成训练。未列出的材料未找到，不能用相邻版本替代。

- [版本启动脚本](launch.sh)
- [resume20 · start.sh](scripts/resume20_start.sh)
- [resume30_1217 · start.sh](scripts/resume30_1217_start.sh)
- 启动记录 · 基座：[ run-20261216_113227-qpo6s8pc ](runs/run-20261216_113227-qpo6s8pc.yaml)
- 启动记录 · global_step_20：[ run-20261216_163302-qpo6s8pc ](runs/run-20261216_163302-qpo6s8pc.yaml)
- 启动记录 · global_step_30：[ run-20261217_071356-qpo6s8pc ](runs/run-20261217_071356-qpo6s8pc.yaml)
- 失败目录 · 基座：[ run-20261216_022821-sibmjzmc ](runs/run-20261216_022821-sibmjzmc.yaml)
- 配置检查：[ fog_r14_pair_resume30_1217_validated ](validation/fog_r14_pair_resume30_1217_validated.yaml)
- 配置检查：[ fog_r15_pair_r14 ](validation/fog_r15_pair_r14.yaml)
