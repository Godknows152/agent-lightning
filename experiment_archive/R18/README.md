# R18 · 按进度调度

[总表](../README.md) · [训练 YAML](train.yaml) · [工具与奖励 YAML](tool.yaml) · [公共配置](../shared/restoration_common_config_4gpu.yaml)

**目标**：检验中前期探索、后期退出。前 5% 关闭，5%–15% 线性升至峰值，保持至 35%，余弦降至 65% 后关闭。累计强度也发生变化。

**设计参数**：Qwen3.5-9B 全参数 GRPO，2 卡，计划 4 轮 / 248 步。峰值 LR `1e-05`，Token 熵 `0.0002`，KL `0.06`，分支熵 `0.0005`（进度）。

## 参数差异 · 相对 [R17](../R17/README.md)

| 字段 | 原值 | 本版 |
|---|---|---|
| `ray_kwargs.ray_init.runtime_env.env_vars.VERL_FSDP_MANUAL_REF_OFFLOAD` | `未显式设置` | `1` |
| `ray_kwargs.ray_init.runtime_env.env_vars.VERL_FSDP_SYNC_CPU_OFFLOAD` | `未显式设置` | `1` |
| `trainer.branch_entropy_schedule.decay_end_ratio` | `未显式设置` | `0.65` |
| `trainer.branch_entropy_schedule.decay_start_ratio` | `未显式设置` | `0.35` |
| `trainer.branch_entropy_schedule.decay_type` | `未显式设置` | `cosine` |
| `trainer.branch_entropy_schedule.max_coeff` | `未显式设置` | `0.0005` |
| `trainer.branch_entropy_schedule.warmup_end_ratio` | `未显式设置` | `0.15` |
| `trainer.branch_entropy_schedule.warmup_start_ratio` | `未显式设置` | `0.05` |
| `trainer.ray_kwargs.ray_init.runtime_env.env_vars.VERL_FSDP_MANUAL_REF_OFFLOAD` | `未显式设置` | `1` |

## 奖励与实现

与上一份归档相比，奖励 YAML 参数不变。 balanced_v1：低收益同名重复按 0.5 × 此前使用次数扣分，单次最多 1.5；关闭轨迹级重复扣分。

成功修复单步：`4.0 × ΔIQA − 0.12 − 重复扣分`，低收益阈值 `≤ 0.03`。合法 Stop 为 0。[完整规则与代码依据](../shared/README.md)

配置相关提交 `2a9b70ad`（不是运行时源码证明）。`758a3406` 实现全局进度调度和多样性统计，`2a9b70ad` 配置手动参考卸载，续训不重置进度。

## 启动与续训证据

SwanLab 启动快照 1 份；启动记录不证明完成训练。未列出的材料未找到，不能用相邻版本替代。

- [版本启动脚本](launch.sh)
- 启动记录 · 基座：[ run-20261219_183302-thmo5etl ](runs/run-20261219_183302-thmo5etl.yaml)
- 配置检查：[ fog_r18_pair_r18 ](validation/fog_r18_pair_r18.yaml)
