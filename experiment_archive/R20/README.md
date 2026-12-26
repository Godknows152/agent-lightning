# R20 · 提高负优势探索强度

[总表](../README.md) · [训练 YAML](train.yaml) · [工具与奖励 YAML](tool.yaml) · [公共配置](../shared/restoration_common_config_4gpu.yaml)

**目标**：从基座独立训练，不加载 R19 检查点。仅将 R19 名义系数提高至三倍，考察图像收益、路径多样性及长度超限。

**设计参数**：Qwen3.5-9B 全参数 GRPO，2 卡，计划 4 轮 / 248 步。峰值 LR `1e-05`，Token 熵 `0.0002`，KL `0.06`，分支熵 `0.006`（负优势）。实际系数 = 名义系数 × clip(−A / 1.0, 0, 1)，只对负优势轨迹生效。

**停训**：完成 Step 112；保留验证最佳 Step 90 和最后保存的 Step 110。

## 参数差异 · 相对 [R19](../R19/README.md)

| 字段 | 原值 | 本版 |
|---|---|---|
| `actor_rollout_ref.actor.decision_point_branch_entropy_coeff` | `0.002` | `0.006` |

## 奖励与实现

与上一份归档相比，奖励 YAML 参数不变。 balanced_v1：低收益同名重复按 0.5 × 此前使用次数扣分，单次最多 1.5；关闭轨迹级重复扣分。

成功修复单步：`4.0 × ΔIQA − 0.12 − 重复扣分`，低收益阈值 `≤ 0.03`。合法 Stop 为 0。[完整规则与代码依据](../shared/README.md)

归档时仓库 HEAD `5c2e3b8f`（不是运行时源码证明）。沿用 `5e8df25a` 的加权逻辑和 `5c2e3b8f` 的验证统计。配置与启动脚本来自未提交工作区，不属于该提交。

## 启动与续训证据

SwanLab 启动快照 1 份；启动记录不证明完成训练。未列出的材料未找到，不能用相邻版本替代。

- [版本启动脚本](launch.sh)
- [fog_r20_pair · launch.sh](scripts/fog_r20_pair_launch.sh)
- 启动记录 · 基座：[ run-20261226_012207-9gagonoy ](runs/run-20261226_012207-9gagonoy.yaml)
- 配置检查：[ fog_r20_pair_validated ](validation/fog_r20_pair_validated.yaml)
