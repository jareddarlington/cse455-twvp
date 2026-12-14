#!/bin/bash
#SBATCH --job-name=o365-hf-export
#SBATCH --account=ckpt-cse
#SBATCH --partition=ckpt-all
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=3:00:00
#SBATCH --output=/gscratch/scrubbed/jaredwd/cse455-twvp/logs/%x_%j.log
# Usage: sbatch slurm/export_hf.sbatch REPO [extra args, e.g. --limit 20 --no-push]
set -euo pipefail
REPO=$1; shift
cd /gscratch/krishna/jaredwd/cse455-twvp
source env.sh; twvp_activate
export PYTHONUNBUFFERED=1
# token lives in the login-shell HF_HOME; env.sh points HF_HOME at the model cache
export HF_TOKEN_PATH=/gscratch/krishna/jaredwd/.cache/token
export HF_DATASETS_CACHE=${TMPDIR:-/tmp}/$USER-hfds-$SLURM_JOB_ID
# few connections through the shared proxy
export HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
trap 'rm -rf "$HF_DATASETS_CACHE"' EXIT
HF_HUB_OFFLINE=1 python scripts/check_template.py datasets/objects365/train.jsonl datasets/objects365/test.jsonl
python scripts/export_hf.py --repo "$REPO" "$@"
