# 图像修复评测

代码与训练分离。实验产物不进入 Git，统一保存在 `~/experiments/evaluation/fog/`。

| 对照 | 入口 | 产物（相对评测根目录） |
|---|---|---|
| R15-140 与 R19-90 | [配对评测](fog/paired_iqa/README.md) | `r15_vs_r19/full_b128/`（历史五项 IQA，保持原样） |
| R19-90 与 JarvisIR | [后台流水线](fog/jarvisir/run.sh) | `r19_vs_jarvisir/`（八项 IQA） |

旧脚本路径及 `~/experiments/fog_pair_iqa_1225` 为兼容链接。历史 JSONL 含绝对路径，勿移除旧产物入口。旧的两模型实验目录也包含权重导出、烟测和缓存，不作为正式结果。

## R19 与 JarvisIR

从仓库根目录执行（先确认 GPU 0、1 有足够余量）：

```bash
tmux new-session -d -s fog_jarvis_r19 "bash '$PWD/evaluation/fog/jarvisir/run.sh'"
R=$HOME/experiments/evaluation/fog/r19_vs_jarvisir
cat "$R/status.txt"
tail -n 10 "$R/logs/inference.log"
```

- `prepare.py` 读取 R19 原生清单，匹配历史评分哈希，验证 200 张原图和 600 张末图，写 `samples.json` 和 `inputs/fog/` 输入链接。无需重新生成 R19。
- `run.sh` 使用本机 `JarvisIR_Latest` 和 vLLM 环境，GPU 0 为策略、GPU 1 为工具。512×512、温度 0、每图一次，保留未选择工具的原图；不启用只在末图输出后计算的内置 IQA。运行配置和日志位于 `logs/`，工具记录及图像在 `outputs/`。
- `compare.py` 要求每张图均有成功的工具端记录和有效末图。失败时不删除困难样本、不填零。排障后可用相同入口续跑。使用同一 `verl` 环境对原图、R19 三次末图和 JarvisIR 一次末图统一评分，共 1000 条 `scores.jsonl`，按内容去重计算。
- `summary.md` 为中文汇总，`report.json` 中 `grouped_comparison` 分训练内、训练外两组；`r19_vs_jarvisir` 为 R19 每图三次均值相对 JarvisIR 单次的配对增益，正数有利于 R19。NIQE、BRISQUE 反向。按图抽样 10000 次、种子 42，报告 95% 区间；`per_image.csv` 是逐图数据。单次结果无采样标准差。该设计不是 Best@3，也不是等推理成本比较；验证集参与 R19 选点，并非独立测试集。
