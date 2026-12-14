#!/usr/bin/env bash
# No scheduling, waiting, job killing or automatic device selection.
set -eu
if [[ $# -ne 2 || ! $1 =~ ^[0-3]$ || $2 != --start-offline ]]; then
    echo 'Usage after user authorization only: bash decision/run_manual.sh GPU_INDEX --start-offline' >&2
    exit 2
fi
cd "$(dirname "$0")/.."
source cf_env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$1"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export DECISION_MANUAL=yes
check_free() {
    python - <<'PY'
import os,subprocess
query=lambda s:subprocess.check_output(['nvidia-smi','--query-'+s,'--format=csv,noheader,nounits'],text=True,timeout=15)
idx=os.environ['CUDA_VISIBLE_DEVICES']
_,uuid,mem,util=next(x.split(', ') for x in query('gpu=index,uuid,memory.used,utilization.gpu').splitlines() if x.split(',')[0]==idx)
if os.environ.get('DECISION_EXPECT_GPU_UUID', uuid) != uuid:
    raise SystemExit('GPU index no longer maps to the selected UUID')
if uuid in query('compute-apps=gpu_uuid,pid') or int(mem)>=200 or int(util)!=0:
    print('Requested card is not idle. Aborting without waiting.')
    raise SystemExit(75)
import torch
if torch.cuda.device_count()!=1 or str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')!=uuid.lower().removeprefix('gpu-'):
    raise SystemExit('Device mapping mismatch')
print('verified',idx,uuid)
PY
}
check_free
DECISION_OUT="$(dirname "$CF_ROOT")/1213_decision/run_$(date +%Y%m%d_%H%M%S)_$$"
export DECISION_OUT
mkdir "$DECISION_OUT"
cp -r decision "$DECISION_OUT/code"
cp cf_env.sh cf_design.py "$DECISION_OUT/"
echo "New output: $DECISION_OUT"
printf 'GPU %s, launcher %s\n' "$1" "$$" > "$DECISION_OUT/device.txt"
# The shared environment has cu13's cuDNN in the cu12 wheel's location.
# Scope the matching cu12 library to this experiment; don't patch site-packages.
DNN=${DECISION_CUDNN_DIR:-/home/LXJ/anaconda3/envs/vLLM/lib/python3.12/site-packages/nvidia/cudnn/lib}
[[ -r "$DNN/libcudnn.so.9" ]] || { echo 'Missing experiment cuDNN library' >&2; exit 1; }
export LD_LIBRARY_PATH="$DNN:$LD_LIBRARY_PATH"
export LD_PRELOAD="$DNN/libcudnn.so.9${LD_PRELOAD:+:$LD_PRELOAD}"
python - <<'PY' > "$DECISION_OUT/preflight.log" 2>&1
import os, torch
print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), os.environ['LD_PRELOAD'])
assert torch.version.cuda.startswith('12.') and torch.backends.cudnn.version() == 91002
x = torch.ones(1024, 3, 2, 16, 16, device='cuda', dtype=torch.bfloat16)
y = torch.nn.functional.conv3d(x, x[:8], stride=(2, 16, 16))
assert (y == 1536).all().item()
print('BF16 Conv3D passed')
PY
python -u decision/score.py > "$DECISION_OUT/score.log" 2>&1
# Only a busy first preflight is safe for cron to defer and try again later.
check_free || exit 1
python -u decision/intervene.py > "$DECISION_OUT/generate.log" 2>&1
CUDA_VISIBLE_DEVICES='' python -u decision/evaluate.py > "$DECISION_OUT/evaluate.log" 2>&1
