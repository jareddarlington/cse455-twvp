#!/bin/bash
#SBATCH --job-name=s3d-teacher
#SBATCH --account=ckpt-cse
#SBATCH --partition=ckpt-all
#SBATCH --constraint=a100|h200
#SBATCH --requeue
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --output=/gscratch/scrubbed/jaredwd/cse455-twvp/logs/%x_%j.log
# Usage: sbatch slurm/s3d_teacher.sbatch [limit]   blind counts (all splits) -> gate -> traces (train). Resumable.
# 27B fits one 80 GB GPU (tp=1). For 2x 48 GB: sbatch --gpus=2 --constraint='l40s|l40|a40' ...
set -euo pipefail
LIMIT=${1:-0}
cd /gscratch/krishna/jaredwd/cse455-twvp
source env.sh
S=/gscratch/scrubbed/jaredwd/cse455-twvp
source $S/envs/vllm/bin/activate
export CPATH=$S/uv-python/cpython-3.12.16-linux-x86_64-gnu/include/python3.12   # triton needs Python.h
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0
export TORCHINDUCTOR_CACHE_DIR=/tmp/$USER-inductor VLLM_CACHE_ROOT=/tmp/$USER-vllm TRITON_CACHE_DIR=/tmp/$USER-triton
nvidia-smi --query-gpu=name,memory.total --format=csv
TP=${SLURM_GPUS_ON_NODE:-1}
M=$(ls -d $HF_HOME/hub/models--Qwen--Qwen3.5-27B/snapshots/*/ | head -1)
python -m twvp.s3d.teacher --cand-dir ${CAND_DIR:-$S3D_DIR/candidates} --splits train dev test --model $M --tp $TP --limit $LIMIT
