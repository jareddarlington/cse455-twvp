#!/bin/bash
# Training env = thin venv layered on Angad's egoplan-env (torch 2.13 / transformers 5.17 / vllm),
# adding only the small training packages. Avoids re-downloading torch through the slow proxy.
# Run inside a CPU Slurm job: sbatch slurm/setup_train_env.sbatch
set -euo pipefail
source "$(dirname "$0")/env.sh"
BASE=$TWVP_FALLBACK_ENV
export LD_LIBRARY_PATH="$BASE/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
BUILD=${TMPDIR:-/tmp}/${USER}-twvp-train-build-${SLURM_JOB_ID:-$$}
export PIP_CACHE_DIR=$BUILD/pip TMPDIR=$BUILD/tmp
mkdir -p "$TMPDIR"; trap 'rm -rf "$BUILD"' EXIT

if ! "$TWVP_TRAIN_ENV/bin/python" -c "import sys" 2>/dev/null; then
  rm -rf "$TWVP_TRAIN_ENV"
  "$BASE/bin/python" -m venv --system-site-packages "$TWVP_TRAIN_ENV"
fi
PY=$TWVP_TRAIN_ENV/bin/python
# never let pip touch the base env's heavy packages
"$PY" -m pip freeze --all 2>/dev/null | grep -iE '^(torch|torchvision|transformers|triton|numpy|tokenizers|safetensors|huggingface.hub|datasets|protobuf)==' > "$BUILD/constraints.txt"
cat "$BUILD/constraints.txt"
"$PY" -m pip install -c "$BUILD/constraints.txt" accelerate peft wandb flash-linear-attention
"$PY" - <<'PY'
import torch, transformers, accelerate, peft, wandb, fla
print("torch", torch.__version__, "transformers", transformers.__version__, "accelerate", accelerate.__version__,
      "peft", peft.__version__, "wandb", wandb.__version__, "fla", fla.__version__)
PY
chmod -R a+rX "$TWVP_TRAIN_ENV"   # teammates run from it
