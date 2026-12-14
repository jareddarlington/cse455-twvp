#!/bin/bash
#SBATCH --job-name=twvp-eval
#SBATCH --account=ckpt-cse
#SBATCH --partition=ckpt-all
#SBATCH --gpus=1
#SBATCH --constraint=l40s|a100|h200|l40|a40
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=/gscratch/scrubbed/%u/cse455-twvp/logs/%x_%j.log
# Count accuracy + box F1 with vLLM.
#   sbatch slurm/eval_count.sbatch MODEL_DIR [--data datasets/objects365/test.jsonl] [--wandb-run-id ID --step S]
#   base model: sbatch slurm/eval_count.sbatch base
set -euo pipefail
MODEL=${1:?usage: sbatch slurm/eval_count.sbatch MODEL_DIR|base [flags]}; shift
cd /gscratch/krishna/jaredwd/cse455-twvp
source env.sh; twvp_train_activate
[[ $MODEL == base ]] && MODEL=$TWVP_BASE_MODEL
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR=/tmp/$USER-inductor VLLM_CACHE_ROOT=/tmp/$USER-vllm TRITON_CACHE_DIR=/tmp/$USER-triton
module load cuda/13.4.2; export CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$(which nvcc)")")}
export FLASHINFER_WORKSPACE_BASE=/tmp/$USER-flashinfer VLLM_USE_FLASHINFER_SAMPLER=0
python -m twvp.eval.count --model "$MODEL" "$@"
