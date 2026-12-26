# R21 · 纯图像收益 + 有界 DAPO + 零优势分支熵

[总表](../README.md) · [当前训练配置](bounded_dapo/train.yaml) · [奖励配置](tool.yaml) · [启动脚本快照](bounded_dapo/launch.sh) · [配置检查](bounded_dapo/validated.yaml)

原纯图像方案保留为[旧配置](train.yaml)、[旧脚本](launch.sh)和[旧展开结果](validation/validated.yaml)。当前入口从脚本所在工作树加载训练代码，数据、日志和输出沿用主仓库绝对路径。同步验证沿用修改前工作树的 `test_freq=0`，与早期快照的 10 不同。

**目标**：以 [R19](../R19/README.md) 为对照，观察在纯图像奖励下，补采和分支探索能否提高每单位时间的有效组数与独立复评收益。与 R20 无继承关系，从 Qwen3.5-9B 基座独立训练。12 月 26 日 20:14 在 A800 GPU 0、1 启动。[SwanLab 参数快照](runs/run-20261226_201903-2ev14xbo.yaml) · [训练记录](https://swanlab.cn/@Godknows/1208RL/runs/2ev14xbo)。

| 参数 / 行为 | R19 | R21 |
|---|---|---|
| Epoch / 总步数 | 4 / 248 | 3 / 186（1000 张，batch 16，丢弃尾批） |
| `reward_profile` | `balanced_v1` | `pure_image_v1` |
| `tool_call_cost` / `repeat_low_gain_penalty` | 0.12 / 0.5 | 0 / 0 |
| 非法动作、过早 Stop、无调用、格式错误和超长 | 分级扣分 | 仅记录，不扣分 |
| 成功修复得分 | 扣除成本及适用惩罚后裁剪至 ±10 | 直接使用未裁剪的 `base_reward = 4 × ΔIQA` |

[公共参数和 IQA 标定](../shared/README.md)不变。双卡，每图采样 3 条，温度 1，峰值 LR 1e-5，负优势分支熵 0.002、τ=1，Token 熵 0.0002，KL 0.06。后两者与分支熵均是损失项。保留 Stop 开放条件、生成预算、解析校验及环境失败处理。合法 Stop 为零；整条轨迹无成功修复为零；图像退化仍给负分。

**实现**：[工具](../../examples/image_restoration_multi_agent/verl_backend/verl/tools/restoration_tool.py)返回纯收益；[多轮循环](../../examples/image_restoration_multi_agent/verl_backend/verl/experimental/agent_loop/tool_agent_loop.py)校验轨迹总分等于纯图像收益；[指标](../../examples/image_restoration_multi_agent/verl_backend/verl/trainer/ppo/metric_utils.py)将零成本违规记入 `restoration_violation/*_count`。这些改动来自工作区，不是 R19 历史提交的一部分。

**采样与损失**：[采样器](../../examples/image_restoration_multi_agent/verl_backend/verl/trainer/ppo/restoration_dapo.py)在训练生成后、跨卡重排前识别三条总分完全相同的组。按缺口补采本步未用训练图（随机种子 42 + step），每图 3 条，最多 8 图。只用有分差的新组替换原同分组；不足保留原组。每步生成 48–72 条，更新 48 条。`trainer.restoration_dapo.enabled=false` 可关闭补采。

重排后按 UID 判断保留的同分组。成功动作序列一致且非空（去掉 Stop）时，[PPO 损失](../../examples/image_restoration_multi_agent/verl_backend/verl/workers/utils/losses.py)对匹配分支使用权重 0.5，即系数 0.001，不给 PPO 虚构优势。混合组内单条零优势不触发。`trainer.zero_advantage_branch_entropy_weight=0` 可独立关闭。

**比较**：记录 `dapo/extra_groups`、`dapo/replaced_groups`、`dapo/fallback_groups`、`branch/zero_eligible_groups`、`branch/zero_active_groups` 和 `branch/zero_active_trajectories`。按 `(16 − 回退组数) / 单步秒数` 观察有效组吞吐，不能只看筛选后同分比例。核对 `restoration_reward/other_penalty_mean` 为 0；按同一步检查点独立复评，不直接比较跨版总奖励。需要单项归因时分别关闭两个开关做消融。
