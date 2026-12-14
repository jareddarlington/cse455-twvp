#!/bin/bash
#SBATCH --job-name=o365-teacher
#SBATCH --account=ckpt-cse
#SBATCH --partition=ckpt-all
#SBATCH --constraint=l40s|l40|a40|a100|h200
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=/gscratch/scrubbed/jaredwd/cse455-twvp/logs/%x_%j.log
# Usage: sbatch slurm/teacher.sbatch [limit]      (limit = first N candidates per split; pilot)
# Blind count on train/dev/test -> gate -> traces (train) / audit (dev, test). Resumable: resubmit.
set -euo pipefail
LIMIT=${1:-0}
cd /gscratch/krishna/jaredwd/cse455-twvp
source env.sh; twvp_activate
export HF_HUB_OFFLINE=1   # weights are pre-downloaded; never hit the hub with the expired token
# compile/kernel caches on node-local disk (group disk is full; scrubbed is near its limit)
export TORCHINDUCTOR_CACHE_DIR=/tmp/$USER-inductor VLLM_CACHE_ROOT=/tmp/$USER-vllm TRITON_CACHE_DIR=/tmp/$USER-triton
export PYTHONUNBUFFERED=1
# JIT kernels need nvcc (no /usr/local/cuda on nodes); keep JIT caches out of $HOME (over quota)
module load cuda/13.4.2; export CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$(which nvcc)")")}
export FLASHINFER_WORKSPACE_BASE=/tmp/$USER-flashinfer VLLM_USE_FLASHINFER_SAMPLER=0
nvidia-smi --query-gpu=name,memory.total --format=csv
TP=${SLURM_GPUS_ON_NODE:-2}
python -c "import torch; n=torch.cuda.device_count(); assert n >= $TP, n"
python -m twvp.o365.teacher --cand-dir $O365_DIR/candidates --splits train dev test \
  --model Qwen/Qwen3.5-27B --tp $TP --limit $LIMIT
