#!/bin/bash
#SBATCH --job-name=twvp-eval3d
#SBATCH --account=ckpt-cse
#SBATCH --partition=ckpt-all
#SBATCH --gpus=1
#SBATCH --constraint=l40s|a100|h200|l40|a40
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=/gscratch/scrubbed/%u/cse455-twvp/logs/%x_%j.log
# 3D-box eval (closer / distance / height / ground) with vLLM.
#   sbatch slurm/eval_3d.sbatch MODEL_DIR [--data datasets/sunrgbd3d/test.jsonl]
#   base model: sbatch slurm/eval_3d.sbatch base
set -euo pipefail
MODEL=${1:?usage: sbatch slurm/eval_3d.sbatch MODEL_DIR|base [flags]}; shift
cd /gscratch/krishna/jaredwd/cse455-twvp
source env.sh; twvp_train_activate
[[ $MODEL == base ]] && MODEL=$TWVP_BASE_MODEL
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR=/tmp/$USER-inductor VLLM_CACHE_ROOT=/tmp/$USER-vllm TRITON_CACHE_DIR=/tmp/$USER-triton

export FLASHINFER_WORKSPACE_BASE=/tmp/$USER-flashinfer VLLM_USE_FLASHINFER_SAMPLER=0
python -m twvp.eval.spatial3d --model "$MODEL" "$@"
