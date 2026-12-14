export ENV=/home/LXJ/anaconda3/envs/agent-lightning
export PATH=$ENV/bin:$PATH
export PYTHONPATH=$PWD:/tmp/a800_qwen35_accelerate_compat:$(dirname "$PWD")/verl_backend:$(dirname "$PWD"):${PYTHONPATH:-}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XFORMERS_IGNORE_FLASH_VERSION_CHECK=1
LIB=$ENV/lib/python3.12/site-packages
export LD_LIBRARY_PATH=$LIB/nvidia/cuda_runtime/lib:$LIB/torch/lib:$LIB/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}
export CF_ROOT=/home/LXJ/experiments/fog_cf/1213_paired
