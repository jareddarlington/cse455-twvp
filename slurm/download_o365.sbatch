#!/bin/bash
#SBATCH --job-name=o365-dl
#SBATCH --account=ckpt-cse
#SBATCH --partition=ckpt-all
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --output=/gscratch/scrubbed/jaredwd/cse455-twvp/logs/%x_%j.log
# Preemptible; the download script is resumable, so --requeue is safe.
set -euo pipefail
cd /gscratch/krishna/jaredwd/cse455-twvp
bash scripts/download_objects365.sh
