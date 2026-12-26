# R19 · 按负优势加权

[总表](../README.md) · [训练 YAML](train.yaml) · [工具与奖励 YAML](tool.yaml) · [公共配置](../shared/restoration_common_config_4gpu.yaml)

**目标**：与 R16 比较：不鼓励组内表现好的轨迹增加不确定性。停用 R18 的时间调度，按轨迹优势分配探索。

**设计参数**：Qwen3.5-9B 全参数 GRPO，2 卡，计划 4 轮 / 248 步。峰值 LR `1e-05`，Token 熵 `0.0002`，KL `0.06`，分支熵 `0.002`（负优势）。实际系数 = 名义系数 × clip(−A / 1.0, 0, 1)，只对负优势轨迹生效。

## 参数差异 · 相对 [R18](../R18/README.md)

| 字段 | 原值 | 本版 |
|---|---|---|
| `actor_rollout_ref.actor.branch_entropy_negative_advantage_temperature` | `未显式设置` | `1.0` |
| `actor_rollout_ref.actor.decision_point_branch_entropy_coeff` | `0.0005` | `0.002` |
| `trainer.branch_entropy_schedule.decay_end_ratio` | `0.65` | `未显式设置` |
| `trainer.branch_entropy_schedule.decay_start_ratio` | `0.35` | `未显式设置` |
| `trainer.branch_entropy_schedule.decay_type` | `cosine` | `未显式设置` |
| `trainer.branch_entropy_schedule.max_coeff` | `0.0005` | `未显式设置` |
| `trainer.branch_entropy_schedule.warmup_end_ratio` | `0.15` | `未显式设置` |
| `trainer.branch_entropy_schedule.warmup_start_ratio` | `0.05` | `未显式设置` |

## 奖励与实现

与上一份归档相比，奖励 YAML 参数不变。 balanced_v1：低收益同名重复按 0.5 × 此前使用次数扣分，单次最多 1.5；关闭轨迹级重复扣分。

成功修复单步：`4.0 × ΔIQA − 0.12 − 重复扣分`，低收益阈值 `≤ 0.03`。合法 Stop 为 0。[完整规则与代码依据](../shared/README.md)

配置相关提交 `5e8df25a`（不是运行时源码证明）。`5e8df25a` 引入负优势权重；`5c2e3b8f` 新增验证纯图像统计，不代表早期各段都有该指标。

## 启动与续训证据

SwanLab 启动快照 4 份；启动记录不证明完成训练。未列出的材料未找到，不能用相邻版本替代。

- [版本启动脚本](launch.sh)
- [resume160_1225 · start.sh](scripts/resume160_1225_start.sh)
- [resume40_1224 · start.sh](scripts/resume40_1224_start.sh)
- 启动记录 · 基座：[ run-20261223_174854-8553bzlx ](runs/run-20261223_174854-8553bzlx.yaml)
- 启动记录 · global_step_40：[ run-20261224_143131-8553bzlx ](runs/run-20261224_143131-8553bzlx.yaml)
- 启动记录 · global_step_40：[ run-20261224_160928-8553bzlx ](runs/run-20261224_160928-8553bzlx.yaml)
- 启动记录 · global_step_160：[ run-20261225_194219-8553bzlx ](runs/run-20261225_194219-8553bzlx.yaml)
- 配置检查：[ fog_r19_pair_resume160_1225_validated ](validation/fog_r19_pair_resume160_1225_validated.yaml)
- 配置检查：[ fog_r19_pair_resume40_1224_validated2 ](validation/fog_r19_pair_resume40_1224_validated2.yaml)
