# 多轮图像修复与动作分支熵研究

本仓库研究一个问题：**在相同采样预算下，怎样让模型尝试更有效的工具组合，而不破坏已经学会的修复决策？**

系统先诊断退化类型，再由专家根据当前图像和工具反馈决定下一步。当前实验聚焦雾图：Qwen3.5-9B 每张图采样三条多轮轨迹，按图分组做 GRPO。R15 不加动作分支熵；R19 只对组内负优势轨迹增加探索，保留相同的图像奖励、Token 熵和 KL。

- [开发记录与实验结果](项目开发文档1215.md)：算法演变、训练进度、R15-140 与 R19-90 配对复评及局限。
- [雾图实验配置归档](experiment_archive/README.md)：未编号四卡版及 R4–R21 的参数对照、奖励、代码依据和分段启动快照。
- [评测指南](evaluation/README.md)：复用已生成的末图、配对评分及 JarvisIR 对照。
- [系统设计草案](分层多智能体图像修复系统设计草案.md)：四专家架构和历史设计，不作为当前训练参数依据。

[R21](experiment_archive/R21/README.md) 只使用图像收益，训练时每步最多补采 8 张新图，对保留的同分同路径组增加分支熵。2026-12-26 已在 A800 GPU 0、1 启动。

## 训练前检查

从仓库根目录执行。脚本针对本机双 A800 环境，包含绝对路径；换机器需先核对项目根目录、模型、数据、Conda 环境和 CUDA 扩展。`agent-lightning` 运行训练与策略推理，`verl` 运行修复工具和 IQA，权重导出另用 `qwen35-agentlightning-rl`。

```bash
T=examples/image_restoration_multi_agent/old_verl_grpo
bash "$T/scripts/fog/fog_r15_2gpu.sh" 0,1 --validate
bash "$T/scripts/fog/fog_r19_2gpu.sh" 0,1 --validate
bash "$T/scripts/fog/fog_r21_2gpu.sh" 0,1 --validate
```

`--validate` 只做前置检查并展开配置，不启动训练。正式训练入口为 [R15](examples/image_restoration_multi_agent/old_verl_grpo/scripts/fog/fog_r15_2gpu.sh) 和 [R19](examples/image_restoration_multi_agent/old_verl_grpo/scripts/fog/fog_r19_2gpu.sh)。已有实验目录受防覆盖检查保护；新实验请使用独立的配置、输出和日志路径，不要删除旧目录来绕过检查。

## 推理与评测

[R15/R19 配对评测](evaluation/fog/paired_iqa/README.md)按图、采样号和轮次配对种子，统计末图而非最佳中间图。历史五指标报告与扩展八指标协议分开存放，不能混写。比较 R19 与 JarvisIR 时，按[独立流程](evaluation/README.md)复用 R19 末图。

| 路径 | 用途 |
|---|---|
| [训练配置与脚本](examples/image_restoration_multi_agent/old_verl_grpo/) | 当前训练入口，保留历史版本用于复现 |
| [自定义 veRL](examples/image_restoration_multi_agent/verl_backend/) | 轨迹回放、分支定位、优势加权与损失计算 |
| [图像修复系统](examples/image_restoration_multi_agent/) | 诊断、专家、工具运行时、IQA 和反事实分析 |
| [评测](evaluation/) | 冻结模型推理、评分、按图配对统计 |
| [科研资料](docs/) | 论文、ALFWorld 历史实验和分析；不参与当前训练 |

本项目基于 [Microsoft Agent Lightning](https://github.com/microsoft/agent-lightning) 和 [veRL](https://github.com/volcengine/verl) 开发。保留[项目许可证](LICENSE)、[后端许可证](examples/image_restoration_multi_agent/verl_backend/LICENSE)及[后端声明](examples/image_restoration_multi_agent/verl_backend/Notice.txt)。
