#!/bin/bash
#SBATCH --job-name=twvp-models
#SBATCH --account=ckpt-cse
#SBATCH --partition=ckpt-all
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --output=/gscratch/scrubbed/jaredwd/cse455-twvp/logs/%x_%j.log
# Resumable: snapshot_download skips finished files.
set -euo pipefail
cd /gscratch/krishna/jaredwd/cse455-twvp
source env.sh; twvp_activate
python -I scripts/download_models.py "$@"
chmod -R g+rX "$HF_HOME"
