# 公共参数和奖励依据

[返回版本总表](../README.md) · [公共训练配置](restoration_common_config_4gpu.yaml) · [IQA 标定](iqa_reward_v1.json) · [工具注册表](tools.yaml)

## 训练口径

本批 9B 雾图配置均继承 `ppo_trainer → restoration_common_config_4gpu → 版本训练 YAML`，再受启动覆盖影响。公共文件名里的 4gpu 不是实际卡数。这里保存归档时的共享文件，底层 Hydra 默认值和历史覆盖优先查各版 `runs/`。

- 数据：`old_verl_grpo/data/1208/fog_{train,val}.parquet`。全参数训练，开启思考，训练每批 16 张图、每图 3 条轨迹，PPO mini-batch 8、每卡 micro-batch 1。通常为 4 轮、248 步，每 10 步保存和验证，验证最多 64 张。R21 改为 3 轮、186 步，每 10 步保存，关闭同步验证。
- 训练采样温度 1，top-p 1；已核对的主输出快照 top-k 为 −1。最多 6 次助手回复，累计生成预算 2500 Token，含重建内容的回复存储上限 4096。未编号版和 R6 的验证快照每图 1 条；R8 保存的配置开始显式继承训练采样，R9 起主输出快照每图 3 条。不同采样数的 best-of-n 不直接比较。
- 学习率使用余弦调度，预热占 5%，最低比例 0.1。普通 Token 熵、分支熵和 KL 是 Actor 损失项，不是工具奖励。R18 看全局进度，R19/R20 看组内优势，不能直接比较名义系数。

## 图像收益和动作成本

`marginal_efficiency_v1` 使用当前图相对上一步的变化。先对 NIQE 取负，再按标定均值和标准差标准化各指标。MANIQA、NIQE、CLIP-IQA、TOPIQ-NR 权重约为 0.20992、0.35000、0.19787、0.24221，精确值见 JSON。

成功修复得分为 `clip(4 × ΔIQA − 0.12 − P, −10, 10)`。仅当本次加权标准化增益 ≤ 0.03，才按此前整条轨迹内同名工具使用次数 k 计算 P，不要求连续。合法 Stop 不扣调用成本。退化匹配奖励和动作稀有度奖励均关闭。

| 项目 | 未编号、R4–R8：旧配置与历史实现参考 | R9–R20：balanced_v1 |
|---|---|---|
| 低收益重复 P | (0.75 + 2.0) × k | min(0.5 × k, 1.5) |
| 独立轨迹重复扣分 | 每次额外重复 −1 | 关闭 |
| 无调用、非法调用、XML 无法解析 | −10 | −3 |
| 生成预算耗尽 | 格式处罚基准 −10 | −5 |
| 思考块错误、伪造对话角色 | 格式处罚基准 −10 | −2 |
| 调用后多余输出 | 格式处罚基准 −10 | −1 |
| 动作定位失败 | 旧实现有 −5 项，具体触发取决于代码 | 仅诊断，不扣分 |
| Stop | 提示在首次成功后开放，不推定旧版有强制门控 | 首次修复成功前非法，−3；之后 0 |

分级实现对同一根因去重，完整调用后的独立后缀错误可另扣。`other_penalty` 为总回报减纯图像收益和 Stop 得分后的残差，包含调用成本及裁剪差，不等于错误次数。

## 代码定位

旧实现参考 `a87d3775`、`c44f412c`，分级实现参考 `e3432a05`。R8 配置跨提交修改过，不能仅凭版本号恢复当时的运行代码。可在仓库根目录用 `git show <提交>:<仓库相对路径>` 查历史实现。以下链接指向当前工作树：

- [单步奖励与 Stop](../../examples/image_restoration_multi_agent/verl_backend/verl/tools/restoration_tool.py) · [格式、轨迹及统计](../../examples/image_restoration_multi_agent/verl_backend/verl/experimental/agent_loop/tool_agent_loop.py)
- [优势权重](../../examples/image_restoration_multi_agent/verl_backend/verl/workers/utils/branch_weight.py) · [Actor 损失](../../examples/image_restoration_multi_agent/verl_backend/verl/workers/utils/losses.py) · [训练与调度](../../examples/image_restoration_multi_agent/verl_backend/verl/trainer/ppo/ray_trainer.py)
