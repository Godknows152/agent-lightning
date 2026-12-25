# Fog 最佳检查点配对复评

在本机仓库根目录执行。固定 R15-140 与 R19-90，不跟随训练中的最佳指针变化。
使用不同步数且验证集参与过选点，结果仅表示两个选定模型在本验证集的重新采样差异。

```bash
D=evaluation/fog/paired_iqa
R=/home/LXJ/experiments/evaluation/fog/r15_vs_r19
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

## 八项评分与分组

- 参与训练奖励（`in_reward`）：MANIQA ↑、NIQE ↓、CLIP-IQA ↑、TOPIQ-NR ↑。
- 未参与训练奖励（`held_out`）：MUSIQ ↑、BRISQUE ↓、HyperIQA ↑、TReS ↑。

`report.json` 的 `grouped_comparison` 分组给出原图、两模型均值及方向统一后的配对增益和 95% CI。原有平铺字段保留，`per_image.csv` 按组排列指标。三项新增指标在快速入口中也逐图计算，不改变训练奖励或工具反馈。

首次用 `bash "$D/download_weights.sh"` 通过环境代理下载并在 CPU 上试算三项指标，默认代理为本机 7897。旧五项结果不能直接续写；复用既有轨迹时另建目录，只复制清单，不重新生成图像：

```bash
dst="$R/full_b128_iqa8"
mkdir -p "$dst" && cp "$R/full_b128/"{r15,r19}.jsonl "$dst/" || exit 1
# 确认评分卡空闲，沿用上面的 score.py 命令，再执行 report.py --images 200。
```

## 异步流水线（可选优化入口，Python 3.11+，本机 vLLM 0.19.1）

正式基线仍由 `PAIR_ENGINE=sync`（默认）执行；优化版本不覆盖基线目录。工具反馈就绪就提交下一轮，整条轨迹结束后立即补入新图或新采样，不等待同轮慢轨迹。vLLM 使用 `AsyncLLM` 原生调度；CUDA Graph、prefix cache 默认关闭，确认兼容性后再逐项打开。

```bash
export PAIR_GPUS=0,1 PAIR_ENGINE=async
export PAIR_INFLIGHT=12 PAIR_SEQS=12 PAIR_MEMORY=0.38
export PAIR_GRAPH=0 PAIR_PREFIX=0 PAIR_TOOL_BATCH=1 PAIR_IMAGES=4
bash "$D/run.sh" "$R" smoke || exit 1
ASYNC_DST="$R/smoke_async_i12_s12_m0.38_g0_p0_t1_n4"  # 更改参数后以 async output 日志为准
```

`PAIR_TOOL_BATCH=1` 是保守默认值；`2/4/8` 仅对 NAFNet denoise、Focal dehaze/desnow、MB-TaylorFormer dehaze 启用试验性同动作同尺寸合批，最多等待 5 ms，其余工具保持原路径。生成后核查评分卡空闲，使用独立评分：

```bash
CUDA_VISIBLE_DEVICES=${PAIR_GPUS#*,} HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 /home/LXJ/anaconda3/envs/verl/bin/python \
  "$D/fast_score.py" "$ASYNC_DST" --device cuda:0 --batch-size 4 --verify &&
python "$D/report.py" "$ASYNC_DST" --images "$PAIR_IMAGES"
```

`--verify` 对每个唯一原图和末图按原逐图路径重新计算，误差限为 `1e-5 + 1e-5 * abs(reference)`；未通过前不得把批量 IQA 结果作为正式结果。MANIQA 仍逐图重置种子。不要混用两种评分协议。模型非法动作继续保留，真实工具执行故障中止批次。

工具合批并非逐像素等价：CPU 真实权重、两张 63×61 随机图上，批宽 2 相比单图的 Focal 去雾、去雪最大像素差分别为 1、4（8 bit）。因此正式对照建议保持工具批宽 1。`--verify` 仅验证末图评分，不验证工具输出或决策路径。

小样通过后再逐级提高 `PAIR_INFLIGHT`（1–256，默认 192）、`PAIR_SEQS`（1–192，默认 128）、`PAIR_MEMORY`（0.38–0.80，默认 0.70）。异步忽略 `PAIR_WIDTH`；`PAIR_IMAGES` 默认 smoke 48、check 1，full 固定 200。启动要求推理卡还需满足显存配额加 12 GiB，运行中每 5 秒检查两卡余量。相同目录续跑还会核对 `protocol.json` 的设备及配置。`timing.jsonl` 只统计本次新增轨迹，`setup_s` 与 `generation_s` 分列；请求累计秒数包含重叠等待，不能当墙钟时间。check 不运行模型，不能用于测速。

对照测速用同一组图片（如同步 `PAIR_WIDTH=128` 对异步 `PAIR_IMAGES=43`）、相同检查点与种子、独立冷缓存，核对每模型 129 条轨迹及 301 条评分；另用 ≥65 张图覆盖 192 在途的补位。分别报告总墙钟、生成和评分耗时、双卡重叠率与峰值显存。不得把配置上限当作实测容量。回退时设 `PAIR_ENGINE=sync`，沿用原同步目录。

每图三次，temperature/top-p 均为 1，按图、采样号、轮次配对 vLLM 种子，不保证外部工具逐位确定。沿用训练工具反馈，主评测只对原图与每条轨迹的末图独立计算八个原始 IQA，不取最佳中间图。无工具时用原图，工具执行错误中止。calls 为修复步数，不含 stop。轨迹见 r15.jsonl、r19.jsonl，逐次打分见 scores.jsonl，逐图统计见 per_image.csv，汇总见 report.json。NIQE 和 BRISQUE 越低越好，其他越高越好；先逐图平均，再按图配对重采样。单图烟测不用于解释效果。
