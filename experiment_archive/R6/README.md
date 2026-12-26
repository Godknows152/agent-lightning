# R6 · 从四卡转双卡

[总表](../README.md) · [训练 YAML](train.yaml) · [工具与奖励 YAML](tool.yaml) · [公共配置](../shared/restoration_common_config_4gpu.yaml)

**目标**：在两张卡上维持原采样量。训练、修复和 IQA 设备同时收缩到两卡。

**设计参数**：Qwen3.5-9B 全参数 GRPO，2 卡，计划 4 轮 / 248 步。峰值 LR `3e-05`，Token 熵 `0.0012`，KL `0.06`，分支熵 `0.008`（固定）。

## 参数差异 · 相对 [R5](../R5/README.md)

| 字段 | 原值 | 本版 |
|---|---|---|
| `tool.iqa_devices` | `['cuda:0', 'cuda:1', 'cuda:2', 'cuda:3']` | `['cuda:0', 'cuda:1']` |
| `tool.model_devices` | `['cuda:0', 'cuda:1', 'cuda:2', 'cuda:3']` | `['cuda:0', 'cuda:1']` |
| `tool.worker_devices` | `['cuda:0', 'cuda:1', 'cuda:2', 'cuda:3']` | `['cuda:0', 'cuda:1']` |
| `trainer.n_gpus_per_node` | `未显式设置` | `2` |
| `trainer.ray_kwargs.ray_init.runtime_env.env_vars.CUDA_VISIBLE_DEVICES` | `未显式设置` | `0,1` |

## 奖励与实现

与上一份归档相比，奖励 YAML 参数不变。 旧版未指定 profile；低收益同名重复按 2.75 × 此前使用次数扣分，另有轨迹重复扣分。

成功修复单步：`4.0 × ΔIQA − 0.12 − 重复扣分`，低收益阈值 `≤ 0.03`。合法 Stop 为 0。[完整规则与代码依据](../shared/README.md)

配置相关提交 `a87d3775`（不是运行时源码证明）。主要是设备拓扑配置变化，不是熵系数消融。

## 启动与续训证据

SwanLab 启动快照 1 份；启动记录不证明完成训练。未列出的材料未找到，不能用相邻版本替代。

- 启动记录 · 基座：[ run-20261210_224549-6jlgre26 ](runs/run-20261210_224549-6jlgre26.yaml)
