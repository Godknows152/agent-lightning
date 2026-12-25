#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
root="$HOME/experiments/evaluation/fog/r19_vs_jarvisir"
jarvis="$HOME/Python_Projects/JarvisIR_Latest"
py="$HOME/anaconda3/envs/verl/bin/python"
mkdir -p "$root/logs"
exec 9>"$root/run.lock"
flock -n 9 || exit 75
exec 8>"$HOME/.fog-paired-iqa-01.lock"
flock -n 8 || exit 75
exec >>"$root/logs/pipeline.log" 2>&1
trap 'echo "failed: $stage ($?)" > "$root/status.txt"' ERR
stage=prepare
echo "$stage" > "$root/status.txt"
date -Is
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
"$py" "$here/prepare.py" "$root"
export CONDA_ENV_ROOT="$HOME/anaconda3/envs/vLLM" LOG_DIR="$root/logs" LOG_FILE="$root/logs/inference.log"
export PYTHON="$CONDA_ENV_ROOT/bin/python"
stage=inference
echo "$stage" > "$root/status.txt"
git -C "$jarvis" rev-parse HEAD > "$root/jarvis_revision.txt"
PYTHONPATH="$jarvis/package/agent_tools/Retinexformer:$jarvis/package/agent_tools/RIDCP" \
bash "$jarvis/Scripts/Inference/run_JarvisIR_inference.sh" \
 paths.input_root="$root/inputs" paths.output_root="$root/outputs" data.subdirs='[fog]' data.max_images=200 \
 runtime.write_logs=true runtime.resume=true runtime.copy_on_no_tool=true runtime.execution_mode=split \
 runtime.strategy=vlm runtime.vlm_backend=vllm model.policy_gpus='[0]' model.vllm.tensor_parallel_size=1 \
 model.vllm.gpu_memory_utilization=0.40 model.policy_batch_size=16 model.vllm.max_num_seqs=16 \
 model.policy_image_size=512 model.max_new_tokens=400 tool.gpus='[1]' tool.enable_iqa=false \
 tool.preload_models=false hydra.run.dir="$root/logs" hydra.output_subdir=config > /dev/null
stage=scoring
echo "$stage" > "$root/status.txt"
CUDA_VISIBLE_DEVICES=0 "$py" "$here/compare.py" "$root" >> "$root/logs/scoring.log" 2>&1
echo complete > "$root/status.txt"
