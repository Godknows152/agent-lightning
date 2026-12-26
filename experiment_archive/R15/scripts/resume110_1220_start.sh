#!/usr/bin/env bash
set -euo pipefail
umask 077
pair=${1:?required GPU pair}
case "$pair" in 0,1|2,3) ;; *) exit 64 ;; esac
export PATH="/home/LXJ/anaconda3/envs/agent-lightning/bin:/home/LXJ/anaconda3/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
export LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1
# HTTPX 0.28 expects bare IPv6 loopback in proxy bypass lists. Keep other entries intact.
for key in NO_PROXY no_proxy; do
    if [[ -v $key ]]; then
        IFS=, read -ra entries <<< "${!key}"
        for i in "${!entries[@]}"; do
            if [[ ${entries[i]} =~ ^[[:space:]]*\[::1\][[:space:]]*$ ]]; then
                entries[i]='::1'
            fi
        done
        export "$key=$(IFS=,; echo "${entries[*]}")"
    fi
done
unset key entries i
ROOT="/home/LXJ/Python_Projects/Agent_Lightning-restoration-entropy"
EXAMPLE_DIR="${ROOT}/examples/image_restoration_multi_agent"
CONFIG_DIR="${ROOT}/examples/image_restoration_multi_agent/old_verl_grpo/config/fog/v4.1.4"
CONFIG_NAME="fog_config_2gpu_1214_branch_entropy_9b_r15"
OUTPUT_DIR="${ROOT}/examples/image_restoration_multi_agent/old_verl_grpo/outputs/fog/v4.1.4/2gpu/1214_branch_entropy_9b_2gpu_r15"
LOG_DIR="${ROOT}/examples/image_restoration_multi_agent/old_verl_grpo/log/fog/v4.1.4/2gpu/1214_branch_entropy_9b_2gpu_r15"
RAY_TMPDIR="/tmp/lxj_r15_110_1220"
PYTHON_BIN="/home/LXJ/anaconda3/envs/agent-lightning/bin/python"
MODEL_PATH="/home/LXJ/Python_Projects/Models/Qwen3.5-9B"

if [[ ! -d "${MODEL_PATH}" ]]; then echo "Missing model: ${MODEL_PATH}" >&2; exit 2; fi
if [[ ! -s "${ROOT}/examples/image_restoration_multi_agent/old_verl_grpo/data/1208/fog_train.parquet" ]]; then echo "Missing 1208 Fog train parquet" >&2; exit 2; fi
if [[ ! -s "${ROOT}/examples/image_restoration_multi_agent/old_verl_grpo/data/1208/fog_val.parquet" ]]; then echo "Missing 1208 Fog validation parquet" >&2; exit 2; fi
if [[ ! -s "${CONFIG_DIR}/${CONFIG_NAME}.yaml" ]]; then echo "Missing run config" >&2; exit 2; fi
[[ -s "${OUTPUT_DIR}/latest_checkpointed_iteration.txt" && $(<"${OUTPUT_DIR}/latest_checkpointed_iteration.txt") == 110 ]] || { echo "Expected R15 latest checkpoint step 110" >&2; exit 2; }
[[ -s "${OUTPUT_DIR}/global_step_110/data.pt" ]] || exit 2


cd "${ROOT}"
export OLD_VERL_REPO_ROOT="${ROOT}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$pair"
export VERL_EXPECTED_GPU_PAIR="$pair"
export VERL_FSDP_SYNC_CPU_OFFLOAD=1
export RAY_TMPDIR
export PYTHONUNBUFFERED=1
export PYTHONPATH="/tmp/a800_qwen35_accelerate_compat:${EXAMPLE_DIR}/verl_backend:${EXAMPLE_DIR}:${PYTHONPATH:-}"
# Keep the A800 sm80/PyTorch 2.10 extensions scoped to these workers and their driver.
if [[ ${FOG_QWEN35_FAST:-1} == 1 ]]; then
    fast_dir=/home/LXJ/experiments/fog_perf_1214/overlay
    [[ -r "$fast_dir/fla/__init__.py" && -r "$fast_dir/causal_conv1d_cuda.cpython-312-x86_64-linux-gnu.so" ]] || {
        echo 'Missing Qwen3.5 fast overlay' >&2; exit 2;
    }
    export PYTHONPATH="${fast_dir}:${PYTHONPATH}"
    export VERL_REQUIRE_QWEN35_FAST=1
else
    export VERL_REQUIRE_QWEN35_FAST=0
fi
export A800_PATCH_ACCELERATE_META=1
export A800_PATCH_IQA_RUNTIME=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export XFORMERS_IGNORE_FLASH_VERSION_CHECK=1
export SGLANG_DISABLE_CUDNN_CHECK=1
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
# Opt in only after a separate GPU smoke check. No writes to shared site-packages.
export RESTORATION_DISABLE_CUDNN=0
export TURBO_RAIN_XFORMERS_OVERLAY="/tmp/a800-xformers-torch210"
export MSLK_PYTHON_ONLY=1
# Use PyTorch's default pinned allocator, including when the legacy alias is inherited.
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
export SWANLAB_MODE=cloud
export SWANLAB_LOG_DIR="${OUTPUT_DIR}/swanlab"
export VERL_LOG_DIR="${LOG_DIR}"
export HYDRA_FULL_ERROR=1
export LD_LIBRARY_PATH="/home/LXJ/anaconda3/envs/agent-lightning/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:/home/LXJ/anaconda3/envs/agent-lightning/lib/python3.12/site-packages/torch/lib:/home/LXJ/anaconda3/envs/agent-lightning/lib/python3.12/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="/home/LXJ/anaconda3/envs/agent-lightning/lib/python3.12/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12${LD_PRELOAD:+:${LD_PRELOAD}}"
case "${FOG_CUDNN_CU12:-1}" in
    0) echo 'r15 requires cuDNN; refusing disabled mode' >&2; exit 2 ;;
    1)
        dnn=/home/LXJ/anaconda3/envs/vLLM/lib/python3.12/site-packages/nvidia/cudnn/lib
        [[ -r "$dnn/libcudnn.so.9" ]] || exit 2
        export LD_LIBRARY_PATH="$dnn:$LD_LIBRARY_PATH" LD_PRELOAD="$dnn/libcudnn.so.9:$LD_PRELOAD"
        CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" - <<'CHECK'
import sys
import torch
if not torch.backends.cudnn.enabled or torch.backends.cudnn.version() != 91002:
    raise RuntimeError("Expected enabled cuDNN 9.10.2 for CUDA 12")
print('r15 preflight: cuDNN enabled, version=91002', file=sys.stderr)
CHECK
        ;;
    *) exit 64 ;;
esac
unset RAY_ADDRESS || true

args=(-m verl.trainer.main_ppo --config-path "$CONFIG_DIR" --config-name "$CONFIG_NAME"
      "trainer.ray_kwargs.ray_init.runtime_env.env_vars.CUDA_VISIBLE_DEVICES='$pair'"
      "+trainer.ray_kwargs.ray_init.runtime_env.env_vars.VERL_EXPECTED_GPU_PAIR='$pair'"
      "+trainer.ray_kwargs.ray_init.runtime_env.env_vars.CUDA_DEVICE_ORDER=PCI_BUS_ID"
      "++ray_kwargs.ray_init.runtime_env.env_vars.CUDA_VISIBLE_DEVICES='$pair'"
      "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_EXPECTED_GPU_PAIR='$pair'"
      "++ray_kwargs.ray_init.runtime_env.env_vars.CUDA_DEVICE_ORDER=PCI_BUS_ID"
      "++ray_kwargs.ray_init.runtime_env.env_vars.RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES='1'"
      "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_REQUIRE_QWEN35_FAST='${VERL_REQUIRE_QWEN35_FAST}'"
      "++ray_kwargs.ray_init.runtime_env.env_vars.RESTORATION_DISABLE_CUDNN='${RESTORATION_DISABLE_CUDNN}'"
      "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_FSDP_MANUAL_REF_OFFLOAD='1'"
      "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_FSDP_SYNC_CPU_OFFLOAD='1'"
      "++ray_kwargs.ray_init.address=local" "++ray_kwargs.ray_init.num_gpus=2")
args+=(trainer.resume_mode=resume_path "trainer.resume_from_path=$OUTPUT_DIR/global_step_110" 'actor_rollout_ref.actor.checkpoint.load_contents=[model,optimizer,extra]' ++trainer.del_local_ckpt_after_load=false ++trainer.swanlab_resume_run_id=uj4rwxjb)
if [[ ${2:-} == --validate ]]; then
    export CUDA_VISIBLE_DEVICES=''
    exec "$PYTHON_BIN" -u "${args[@]}" --cfg job
fi
[[ ${2:-} == --train && ${FOG_R15_LAUNCH:-} == "$pair" ]] || exit 64
mkdir -p "$(dirname "$OUTPUT_DIR")"
mkdir -p "$LOG_DIR" "$RAY_TMPDIR"
echo "Starting ${CONFIG_NAME} at $(date -Is)"
echo "Model=${MODEL_PATH}"
echo "GPUs=${CUDA_VISIBLE_DEVICES}"
echo "Data=${ROOT}/examples/image_restoration_multi_agent/old_verl_grpo/data/1208/fog_train.parquet"
echo "Output=${OUTPUT_DIR}"
echo "Logs=${LOG_DIR}"
exec "$PYTHON_BIN" -u "${args[@]}"
