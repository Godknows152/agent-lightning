#!/usr/bin/env bash
set -euo pipefail
umask 077
# HTTPX requires an unbracketed IPv6 loopback in proxy bypass rules.
for key in NO_PROXY no_proxy; do
    if [[ -v $key ]]; then
        value=${!key}
        export "$key=${value//\[::1\]/::1}"
    fi
done
here=$(cd "$(dirname "$0")" && pwd -P)
example=$(realpath "$here/../../../examples/image_restoration_multi_agent")
cd "$example/../.."
export OLD_VERL_REPO_ROOT=$PWD CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${PAIR_GPUS:-2,3}
case $CUDA_VISIBLE_DEVICES in
  0,1|0,3|2,3) ;;
  *) echo 'Expected PAIR_GPUS=0,1, 0,3 or 2,3' >&2; exit 64 ;;
esac
export PATH=/home/LXJ/anaconda3/envs/agent-lightning/bin:$PATH
export PYTHONPATH="/tmp/a800_qwen35_accelerate_compat:$example/verl_backend:$example"
export A800_PATCH_ACCELERATE_META=1 A800_PATCH_IQA_RUNTIME=1 RESTORATION_DISABLE_CUDNN=0
export XFORMERS_IGNORE_FLASH_VERSION_CHECK=1 TURBO_RAIN_XFORMERS_OVERLAY=/tmp/a800-xformers-torch210 MSLK_PYTHON_ONLY=1
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
site=/home/LXJ/anaconda3/envs/agent-lightning/lib/python3.12/site-packages
dnn=/home/LXJ/anaconda3/envs/vLLM/lib/python3.12/site-packages/nvidia/cudnn/lib
export LD_LIBRARY_PATH="$dnn:$site/nvidia/cuda_runtime/lib:$site/torch/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="$dnn/libcudnn.so.9:$site/nvidia/cuda_runtime/lib/libcudart.so.12"
root=$(realpath -m "${1:?absolute evaluation root}")
mkdir -p "$root"
export VERL_LOG_DIR=$root
exec 9>"$root/pair.lock"
flock -n 9 || exit 75
case ${2:?check, smoke or full} in
  check) export CUDA_VISIBLE_DEVICES=''; exec python "$here/generate.py" "$root" r15 check ;;
  smoke|full)
    # Reuse the two legacy locks: 0,3 overlaps both original pairs.
    if [[ $CUDA_VISIBLE_DEVICES == 0,* ]]; then
      exec 8>"$HOME/.fog-paired-iqa-01.lock"
      flock -n 8 || exit 75
    fi
    if [[ $CUDA_VISIBLE_DEVICES == *,3 ]]; then
      exec 7>"$HOME/.fog-paired-iqa-23.lock"
      flock -n 7 || exit 75
    fi
    for m in r15 r19; do python "$here/generate.py" "$root" "$m" "$2"; done ;;
  *) exit 64 ;;
esac
