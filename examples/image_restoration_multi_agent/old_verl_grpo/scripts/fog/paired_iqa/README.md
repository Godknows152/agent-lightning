# Fog 最佳检查点配对复评

在本机仓库根目录执行。固定 R15-140 与 R19-90，不跟随训练中的最佳指针变化。
使用不同步数且验证集参与过选点，结果仅表示两个选定模型在本验证集的重新采样差异。

```bash
D=examples/image_restoration_multi_agent/old_verl_grpo/scripts/fog/paired_iqa
R=/home/LXJ/experiments/fog_pair_iqa_1225
# 首次导出；重复执行会重新逐张量验证，已有核验结果时无需重复执行。
for m in r15 r19; do /home/LXJ/anaconda3/envs/qwen35-agentlightning-rl/bin/python "$D/export.py" "$R" "$m" || exit 1; done
bash "$D/run.sh" "$R" check   # CPU 模拟无工具输出，只测配置与提示词链路
# 核对 2、3 卡归属和负载后执行，先 smoke，验收后改成 full 重新运行下列三步。
mode=smoke; n=1  # 全量用 mode=full; n=200
bash "$D/run.sh" "$R" "$mode" &&
CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 /home/LXJ/anaconda3/envs/verl/bin/python "$D/score.py" "$R/$mode" --device cuda:0 &&
python "$D/report.py" "$R/$mode" --images "$n"
```

推理串行，物理 GPU 2 跑 vLLM、3 跑修复工具；每个模型加载前要求两卡各空余至少 45 GiB、利用率不超过 50%，每条轨迹前要求至少 12 GiB 余量。门槛不代表预留，切换评分前也需重新检查资源。中断后同参数重跑，保留完整行；不要跨协议复用目录。

每图三次，temperature/top-p 均为 1，按图、采样号、轮次配对 vLLM 种子，不保证外部工具逐位确定。沿用训练工具反馈，主评测只对原图与每条轨迹的末图独立计算五个原始 IQA，不取最佳中间图。无工具时用原图，工具执行错误中止。calls 为修复步数，不含 stop。轨迹见 r15.jsonl、r19.jsonl，逐次打分见 scores.jsonl，逐图统计见 per_image.csv，汇总见 report.json。NIQE 越低越好，其他越高越好；先逐图平均，再按图配对重采样。单图烟测不用于解释效果。
