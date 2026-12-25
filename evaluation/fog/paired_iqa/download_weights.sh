#!/usr/bin/env bash
# Run in tmux. Fetch only the new metrics and their backbone dependencies, without using GPUs.
set -euo pipefail
export HTTPS_PROXY="${HTTPS_PROXY:-${https_proxy:-http://127.0.0.1:7897}}"
export HTTP_PROXY="${HTTP_PROXY:-$HTTPS_PROXY}" https_proxy="$HTTPS_PROXY"
export http_proxy="$HTTP_PROXY" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=0 HF_HUB_DOWNLOAD_TIMEOUT=120
cache="$HOME/.cache/pyiqa"
mkdir -p "$cache"
exec 9>"$cache/fog_download.lock"
flock -n 9 || exit 1
fetch() {
    local name=$1 prefix=$2 base tmp="$cache/$1.part"
    [[ -s "$cache/$name" ]] && return 0
    for base in https://github.com/chaofengc/IQA-PyTorch/releases/download/v0.1-weights \
                https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main; do
        echo "Fetching $name from $base"
        if curl -fsSL --retry 3 --connect-timeout 20 --max-time 900 -o "$tmp" "$base/$name" &&
            [[ $(stat -c %s "$tmp") -gt 10000 ]] && [[ $(sha256sum "$tmp") == "$prefix"* ]]; then
            mv "$tmp" "$cache/$name"
            return 0
        fi
    done
    return 1
}
failed=0
fetch brisque_svm_weights.pth '' || failed=1
fetch HyperIQA-resnet50-koniq10k-c96c41b1.pth c96c41b1 || failed=1
fetch tres_koniq-f0502926.pth f0502926 || failed=1
# timm and torchvision may need different ResNet-50 weights.
"${PAIR_PYTHON:-$HOME/anaconda3/envs/verl/bin/python}" -u - <<'PY'
import pyiqa
import torch
import traceback

failed = []
for name in ('brisque', 'hyperiqa', 'tres'):
    try:
        model = pyiqa.create_metric(name, device='cpu').eval()
        with torch.inference_mode():
            value = model(torch.rand(1, 3, 384, 384)).item()
        print(name, 'ready', value)
    except Exception:
        traceback.print_exc()
        failed.append(name)
if failed:
    raise SystemExit(f'Failed: {failed}')
PY
exit "$failed"
