#!/bin/bash
set -euo pipefail
umask 077
cd /home/LXJ/Python_Projects/Agent_Lightning-restoration-entropy
exec 9>"$HOME/.fog-paired-iqa-01.lock"
flock -n 9
for i in 1 2;do
  for gpu in 0 1;do
    mem=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    jobs=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
    [[ $mem =~ ^[0-9]+$ && $mem -lt 200 && -z $jobs ]] || { echo "GPU $gpu busy";exit 1; }
  done
  if [[ $i == 1 ]];then sleep 3;fi
done
unset SWANLAB_RUN_ID SWANLAB_RESUME SWANLAB_RESUME_RUN_ID
export FOG_R20_LAUNCH=0,1 FOG_CUDNN_CU12=1 FOG_QWEN35_FAST=1
exec bash examples/image_restoration_multi_agent/old_verl_grpo/scripts/fog/fog_r20_2gpu.sh 0,1 --train
