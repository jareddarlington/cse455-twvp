#!/bin/bash
#SBATCH --job-name=twvp-setup
#SBATCH --account=ckpt-cse
#SBATCH --partition=ckpt-all
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --output=/gscratch/scrubbed/jaredwd/cse455-twvp/logs/%x_%j.log
set -euo pipefail
cd /gscratch/krishna/jaredwd/cse455-twvp
bash setup_env.sh
source env.sh; twvp_activate
python -I scripts/download_models.py
chmod -R g+rX "$HF_HOME"
