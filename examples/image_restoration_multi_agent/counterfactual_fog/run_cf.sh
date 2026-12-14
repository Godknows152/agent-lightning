set -eu
cd /home/LXJ/Python_Projects/Agent_Lightning-restoration-entropy/examples/image_restoration_multi_agent/counterfactual_fog
source cf_env.sh
export CF_OUT="$CF_ROOT/$1"
mkdir "$CF_OUT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPU_LINE=$(python - <<'PY'
import subprocess as s
run=lambda q: s.check_output(['nvidia-smi','--query-'+q,'--format=csv,noheader,nounits'],text=True)
used=run('compute-apps=gpu_uuid,pid')
for line in run('gpu=index,uuid,memory.used,utilization.gpu').splitlines():
    idx,uuid,mem,util=line.split(', ')
    if uuid not in used and int(mem)<200 and int(util)==0:
        print(idx,uuid);break
PY
)
[ -n "$GPU_LINE" ] || { echo 'No free GPU'; exit 3; }
read -r CUDA_VISIBLE_DEVICES CF_UUID <<< "$GPU_LINE"
export CUDA_VISIBLE_DEVICES CF_UUID
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
printf '%s %s\n' "$$" "$GPU_LINE" > "$CF_OUT/device.txt"
exec python -u experiment.py
