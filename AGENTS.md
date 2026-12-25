# 图像修复项目开发约定

从 [README](README.md) 确认入口；实验设计与结论见[开发记录](项目开发文档1215.md)，评测协议见[评测指南](evaluation/README.md)。`CLAUDE.md` 是本文件的软链接。进入子目录前检查更具体的 `AGENTS.md`。

## 工作范围

- 主项目位于 `examples/image_restoration_multi_agent/`。`old_verl_grpo/` 是当前训练入口，不是废弃目录；`verl_backend/` 是本地修改版，不能直接用上游安装包替换。
- 当前对照为雾图 Qwen3.5-9B 轨迹 GRPO。R15 关闭动作分支熵，R19 按负优势加权。改动前核对训练 YAML、工具 YAML 和启动参数，避免同时改变对照条件。
- `evaluation/fog/` 是评测源码位置。原 `old_verl_grpo/scripts/fog/paired_iqa` 和 `~/experiments/fog_pair_iqa_1225` 是兼容链接，历史清单依赖原绝对路径。
- `agent-lightning` 用于训练及策略推理，`verl` 用于修复与评分。不要修改共享环境、重启 Ray、占用 GPU 或停止其他任务，除非用户明确要求。

## 保护实验资产

- 未经明确授权，不删除、覆盖或迁移历史配置、脚本、数据、日志、轨迹、检查点、评分、图片、工具缓存及本地实验记录。保护根目录 `output/`、`outputs/`、训练目录的 `data/`、`log/`、`outputs/` 和 `~/experiments/`。未跟踪或被忽略不代表可删。
- 不用 `git clean`、硬重置或批量清空目录处理工作区。新实验使用独立输出目录；续训先核对模型、步数、配置和检查点。保留已有变更与软链接。
- 训练奖励采用标准化、方向统一的 MANIQA、NIQE、CLIP-IQA、TOPIQ-NR。复评报告使用原始指标，NIQE 和 BRISQUE 越低越好。按图统计，区分验证选点、独立测试和训练外指标。

## 修改与验证

- Python 使用 4 空格、类型标注和 120 字符行宽。只格式化修改的文件。提交信息使用中文。
- 训练配置改动先按根目录 README 执行 `--validate`。修改分支熵时，从 `verl_backend/` 运行开发记录 §4.8 中的 CPU 回归；修改评测时从仓库根目录运行：

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q evaluation/fog/paired_iqa
```

- 评测先做 `check`，再按需申请 GPU 做 `smoke`；不要把配置验证当作推理验收。报告实际运行的测试及未验证项。修改实验协议或取得新结果后，同步维护开发记录与评测说明。
