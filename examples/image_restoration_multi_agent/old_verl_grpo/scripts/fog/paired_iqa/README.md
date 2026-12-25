# Fog 最佳检查点配对复评

在本机仓库根目录执行。固定 R15-140 与 R19-90，不跟随训练中的最佳指针变化。
使用不同步数且验证集参与过选点，结果仅表示两个选定模型在本验证集的重新采样差异。

```bash
D=examples/image_restoration_multi_agent/old_verl_grpo/scripts/fog/paired_iqa
R=/home/LXJ/experiments/fog_pair_iqa_1225
# 首次导出；重复执行会重新逐张量验证，已有核验结果时无需重复执行。
for m in r15 r19; do /home/LXJ/anaconda3/envs/qwen35-agentlightning-rl/bin/python "$D/export.py" "$R" "$m" || exit 1; done
bash "$D/run.sh" "$R" check   # CPU 模拟无工具输出，只测配置与提示词链路
# 核对卡对归属和负载，先 smoke，验收后再用 full。
export PAIR_GPUS=2,3 PAIR_WIDTH=24
mode=smoke; n=$(((PAIR_WIDTH+2)/3))  # 全量用 mode=full; n=200
dst="$R/$mode"; if (( PAIR_WIDTH > 1 )); then dst="${dst}_b${PAIR_WIDTH}"; fi
bash "$D/run.sh" "$R" "$mode" || exit 1
# 确认生成成功，重新核查评分卡空闲后单独执行：
CUDA_VISIBLE_DEVICES=${PAIR_GPUS#*,} HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 /home/LXJ/anaconda3/envs/verl/bin/python "$D/score.py" "$dst" --device cuda:0 &&
python "$D/report.py" "$dst" --images "$n"
```

PAIR_GPUS 仅接受 2,3（默认）、0,1 或 0,3，第一卡跑 vLLM、第二卡跑修复工具。0,3 同时持有两组旧卡对锁，防止本用户的重叠评测。每个模型加载前要求两卡各空余至少 45 GiB、利用率不超过 50%，每轮生成前至少 12 GiB 余量。门槛不代表预留。中断后同参数重跑，保留完整行；不要跨协议复用目录。

PAIR_WIDTH 默认 12，范围 1–128（配置上限不是实测容量），1 为串行。两个模型依次加载，各自每批最多推进指定条数的轨迹，同一轮存活请求合批；提前结束后批次缩小，不跨批补位。烟测取前 ceil(width/3) 张图。128 路时每模型 43 张图、129 条轨迹，首批 128，尾批 1；提交批量不保证 vLLM 内部同时驻留等量序列。相同种子不保证不同批次形状逐 token 一致，正式对照必须固定宽度。模型选错工具（invalid_action）按原生反馈保留，计入 invalid_actions，不剔除或重采；其他执行故障中止。

每图三次，temperature/top-p 均为 1，按图、采样号、轮次配对 vLLM 种子，不保证外部工具逐位确定。沿用训练工具反馈，主评测只对原图与每条轨迹的末图独立计算五个原始 IQA，不取最佳中间图。无工具时用原图，工具执行错误中止。calls 为修复步数，不含 stop。轨迹见 r15.jsonl、r19.jsonl，逐次打分见 scores.jsonl，逐图统计见 per_image.csv，汇总见 report.json。NIQE 越低越好，其他越高越好；先逐图平均，再按图配对重采样。单图烟测不用于解释效果。
