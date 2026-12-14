#!/bin/bash
#SBATCH --job-name=s3d-cand
#SBATCH --account=ckpt-cse
#SBATCH --partition=ckpt-all
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=/gscratch/scrubbed/jaredwd/cse455-twvp/logs/%x_%j.log
# SUN RGB-D 3D-box candidates + image extraction (CPU only).
set -euo pipefail
cd /gscratch/krishna/jaredwd/cse455-twvp
source env.sh
PY=${TWVP_PY:-/gscratch/scrubbed/jaredwd/cse455-twvp/envs/vllm/bin/python}
$PY -m twvp.s3d.candidates --omni $S3D_DIR/raw/datasets/Omni3D --sunzip $S3D_DIR/raw/SUNRGBD.zip \
  --images $S3D_DIR/images --out $S3D_DIR/candidates "$@"
