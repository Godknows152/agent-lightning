# R13 · 改进动作定位

[总表](../README.md) · [训练 YAML](train.yaml) · [工具与奖励 YAML](tool.yaml) · [公共配置](../shared/restoration_common_config_4gpu.yaml)

**目标**：检验多种动作名称写法和 XML 回退能否减少决策点漏检。

**设计参数**：Qwen3.5-9B 全参数 GRPO，2 卡，计划 4 轮 / 248 步。峰值 LR `1e-05`，Token 熵 `0.0002`，KL `0.06`，分支熵 `0.008`（固定）。

## 参数差异 · 相对 [R12](../R12/README.md)

| 字段 | 原值 | 本版 |
|---|---|---|
| `trainer.restoration_multi_surface` | `未显式设置` | `True` |
| `trainer.restoration_xml_fallback` | `未显式设置` | `True` |

## 奖励与实现

与上一份归档相比，奖励 YAML 参数不变。 balanced_v1：低收益同名重复按 0.5 × 此前使用次数扣分，单次最多 1.5；关闭轨迹级重复扣分。

成功修复单步：`4.0 × ΔIQA − 0.12 − 重复扣分`，低收益阈值 `≤ 0.03`。合法 Stop 为 0。[完整规则与代码依据](../shared/README.md)

配置相关提交 `d0dfb247`（不是运行时源码证明）。`52f417f7` 加入多表面与 XML 回退；`d0dfb247` 增加 cuDNN 检查，`1e7c54e3` 清理锁页选项。

## 启动与续训证据

SwanLab 启动快照 1 份；启动记录不证明完成训练。未列出的材料未找到，不能用相邻版本替代。

- [版本启动脚本](launch.sh)
- 启动记录 · 基座：[ run-20261215_125257-apr4gpcv ](runs/run-20261215_125257-apr4gpcv.yaml)
