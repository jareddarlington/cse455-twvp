#!/bin/bash
#SBATCH --job-name=twvp-sft
#SBATCH --account=ckpt-cse
#SBATCH --partition=ckpt-all
#SBATCH --gpus=4
#SBATCH --constraint=l40s|a100|h200|l40|a40
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=8:00:00
#SBATCH --requeue
#SBATCH --output=/gscratch/scrubbed/%u/cse455-twvp/logs/%x_%j.log
# Full-parameter SFT of Qwen3.5-4B (ViT frozen), FSDP over all GPUs in the job, W&B logging.
#
#   mkdir -p /gscratch/scrubbed/$USER/cse455-twvp/logs          # once per user
#   sbatch slurm/train_sft.sbatch RUN_NAME [extra sft.py / TrainingArguments flags]
#   e.g. sbatch slurm/train_sft.sbatch o365-lr1e5 --num_train_epochs 2
#        sbatch slurm/train_sft.sbatch smoke --max_train 256 --max_steps 20 --save_strategy no
#   guaranteed GPUs instead of preemptible: sbatch -A gpu-l40s-krishna -p gpu-l40s slurm/train_sft.sbatch ...
#
# Preemption (ckpt) requeues the job; it resumes from the newest checkpoint in the run dir.
set -euo pipefail
RUN=${1:?usage: sbatch slurm/train_sft.sbatch RUN_NAME [flags]}; shift
cd /gscratch/krishna/jaredwd/cse455-twvp
source env.sh; twvp_train_activate
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=${TMPDIR:-/tmp}/$USER-triton-$SLURM_JOB_ID   # fla JIT; keep out of $HOME
mkdir -p "$TWVP_RUNS/$RUN" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR" "$WANDB_CONFIG_DIR"
NG=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}
GLOBAL_BS=${GLOBAL_BS:-64}; PER_DEV=${PER_DEV:-4}
ACC=$(( GLOBAL_BS / (PER_DEV * NG) )); (( ACC >= 1 )) || ACC=1
echo "run $RUN  gpus $NG ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -1))  global bs $((PER_DEV*NG*ACC))  wandb $WANDB_ENTITY/$WANDB_PROJECT"
git log -1 --format='commit %h %s'
export WANDB_RUN_ID=${WANDB_RUN_ID:-$(echo "$USER-$RUN" | md5sum | cut -c1-12)} WANDB_RESUME=allow  # requeue continues the same W&B run
export WANDB_TAGS=${WANDB_TAGS:-$USER}

python -m torch.distributed.run --standalone --nproc_per_node "$NG" -m twvp.train.sft \
  --output_dir "$TWVP_RUNS/$RUN" --run_name "$RUN" --report_to wandb \
  --fsdp --fsdp_config configs/fsdp.json \
  --bf16 --per_device_train_batch_size "$PER_DEV" --per_device_eval_batch_size "$PER_DEV" \
  --gradient_accumulation_steps "$ACC" \
  --learning_rate 1e-5 --lr_scheduler_type cosine --warmup_steps 0.03 --weight_decay 0.0 \
  --num_train_epochs 2 --logging_steps 5 --eval_strategy steps --eval_steps 50 \
  --save_strategy steps --save_steps 100 --save_total_limit 1 \
  --dataloader_num_workers 4 --seed 0 \
  "$@"
