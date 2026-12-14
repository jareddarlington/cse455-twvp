#!/bin/bash
#SBATCH --job-name=twvp-train-env
#SBATCH --account=ckpt-cse
#SBATCH --partition=ckpt-all
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --output=/gscratch/scrubbed/jaredwd/cse455-twvp/logs/%x_%j.log
set -euo pipefail
cd /gscratch/krishna/jaredwd/cse455-twvp
bash setup_train_env.sh
