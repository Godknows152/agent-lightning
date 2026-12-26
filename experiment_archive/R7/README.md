# R7 · 同步 CPU 卸载

[总表](../README.md) · [训练 YAML](train.yaml) · [工具与奖励 YAML](tool.yaml) · [公共配置](../shared/restoration_common_config_4gpu.yaml)

**目标**：检查同步卸载对双卡训练稳定性的影响。

**设计参数**：Qwen3.5-9B 全参数 GRPO，2 卡，计划 4 轮 / 248 步。峰值 LR `3e-05`，Token 熵 `0.0012`，KL `0.06`，分支熵 `0.008`（固定）。

## 参数差异 · 相对 [R6](../R6/README.md)

| 字段 | 原值 | 本版 |
|---|---|---|
| `trainer.ray_kwargs.ray_init.runtime_env.env_vars.VERL_FSDP_SYNC_CPU_OFFLOAD` | `未显式设置` | `1` |

## 奖励与实现

与上一份归档相比，奖励 YAML 参数不变。 旧版未指定 profile；低收益同名重复按 2.75 × 此前使用次数扣分，另有轨迹重复扣分。

成功修复单步：`4.0 × ΔIQA − 0.12 − 重复扣分`，低收益阈值 `≤ 0.03`。合法 Stop 为 0。[完整规则与代码依据](../shared/README.md)

配置相关提交 `a87d3775`（不是运行时源码证明）。在 trainer 下声明 `VERL_FSDP_SYNC_CPU_OFFLOAD`，没有运行快照证明实际生效。

## 启动与续训证据

SwanLab 启动快照 0 份；启动记录不证明完成训练。未列出的材料未找到，不能用相邻版本替代。
