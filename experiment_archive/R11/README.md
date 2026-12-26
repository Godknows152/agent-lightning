# R11 · 切换 PPO 回放路径

[总表](../README.md) · [训练 YAML](train.yaml) · [工具与奖励 YAML](tool.yaml) · [公共配置](../shared/restoration_common_config_4gpu.yaml)

**目标**：用 rollout 的 log probability 走 bypass PPO-clip，并配置训练和推理回放预算。

**设计参数**：Qwen3.5-9B 全参数 GRPO，2 卡，计划 4 轮 / 248 步。峰值 LR `1e-05`，Token 熵 `0.0002`，KL `0.06`，分支熵 `0.008`（固定）。

## 参数差异 · 相对 [R10](../R10/README.md)

| 字段 | 原值 | 本版 |
|---|---|---|
| `actor_rollout_ref.actor.policy_loss.loss_mode` | `未显式设置` | `bypass_mode` |
| `actor_rollout_ref.actor.policy_loss.rollout_correction` | `未显式设置` | `${algorithm.rollout_correction}` |
| `actor_rollout_ref.rollout.calculate_log_probs` | `未显式设置` | `True` |
| `algorithm.rollout_correction.bypass_mode` | `未显式设置` | `True` |
| `algorithm.rollout_correction.loss_type` | `未显式设置` | `ppo_clip` |
| `algorithm.rollout_correction.rollout_is` | `未显式设置` | `None` |
| `algorithm.rollout_correction.rollout_rs` | `未显式设置` | `None` |
| `ray_kwargs.ray_init.runtime_env.env_vars.VERL_REPLAY_ACTOR_TARGETS` | `未显式设置` | `2500` |
| `ray_kwargs.ray_init.runtime_env.env_vars.VERL_REPLAY_ACTOR_TOKENS` | `未显式设置` | `8192` |
| `ray_kwargs.ray_init.runtime_env.env_vars.VERL_REPLAY_INFER_TARGETS` | `未显式设置` | `5000` |
| `ray_kwargs.ray_init.runtime_env.env_vars.VERL_REPLAY_INFER_TOKENS` | `未显式设置` | `16384` |
| `trainer.ray_kwargs.ray_init.runtime_env.env_vars.LD_LIBRARY_PATH` | `/home/LXJ/anaconda3/envs/agent-lightning/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:/home/LXJ/anaconda3/envs/agent-lightning/lib/python3.12/site-packages/torch/lib:/home/LXJ/anaconda3/envs/agent-lightning/lib/python3.12/site-packages/nvidia/cudnn/lib` | `${oc.env:LD_LIBRARY_PATH,}` |
| `trainer.ray_kwargs.ray_init.runtime_env.env_vars.LD_PRELOAD` | `/home/LXJ/anaconda3/envs/agent-lightning/lib/python3.12/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12` | `${oc.env:LD_PRELOAD,}` |
| `trainer.ray_kwargs.ray_init.runtime_env.env_vars.RESTORATION_DISABLE_CUDNN` | `1` | `${oc.env:RESTORATION_DISABLE_CUDNN,1}` |

## 奖励与实现

与上一份归档相比，奖励 YAML 参数不变。 balanced_v1：低收益同名重复按 0.5 × 此前使用次数扣分，单次最多 1.5；关闭轨迹级重复扣分。

成功修复单步：`4.0 × ΔIQA − 0.12 − 重复扣分`，低收益阈值 `≤ 0.03`。合法 Stop 为 0。[完整规则与代码依据](../shared/README.md)

配置相关提交 `23a8bd85`（不是运行时源码证明）。同阶段 `bdfe6ef9` 优化回放和 FSDP 分桶；未确认完成训练。

## 启动与续训证据

SwanLab 启动快照 2 份；启动记录不证明完成训练。未列出的材料未找到，不能用相邻版本替代。

- [版本启动脚本](launch.sh)
- 失败目录 · 启动记录：[ run-20261214_224506-13ar6yh9 ](runs/run-20261214_224506-13ar6yh9.yaml)
- 失败目录 · 启动记录：[ run-20261214_233126-sdg8l7cg ](runs/run-20261214_233126-sdg8l7cg.yaml)
- 配置检查：[ fog_r11_pair_cron_validated-0,1 ](validation/fog_r11_pair_cron_validated-0,1.yaml)
- 配置检查：[ fog_r11_pair_cron_validated-second ](validation/fog_r11_pair_cron_validated-second.yaml)
