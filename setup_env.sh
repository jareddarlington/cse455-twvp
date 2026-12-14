#!/bin/bash
# Build the `twvp` venv on scratch. Run inside a CPU Slurm job, not the login node.
# A venv on the cluster's Miniforge python (interpreter lives on /mmfs1/sw, not scratch), so the
# scratch sweep can only eat site-packages, and conda's shared (partly swept) pkg cache is avoided.
set -euo pipefail
source "$(dirname "$0")/env.sh"
# llguidance (vllm dep) has no glibc-2.28 wheel -> built from Rust source. Build in node-local /tmp:
# group disk is full, and scrubbed (98% of its fileset limit) throws EDQUOT on compute nodes.
BUILD=/tmp/${USER}-twvp-build-${SLURM_JOB_ID:-$$}
export XDG_CACHE_HOME=$BUILD/cache CARGO_HOME=$BUILD/cargo RUSTUP_HOME=$BUILD/rustup TMPDIR=$BUILD/tmp
export PIP_CACHE_DIR=$BUILD/pip CARGO_BUILD_JOBS=${SLURM_CPUS_PER_TASK:-1}
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
trap 'rm -rf "$BUILD"' EXIT
df -h /tmp | tail -1
BASE_PY=/mmfs1/sw/miniforge3/25.9.1-0/bin/python3
if ! "$TWVP_ENV/bin/python" -c "import sys" 2>/dev/null; then
  rm -rf "$TWVP_ENV"   # only ever our own half-built env
  "$BASE_PY" -m venv "$TWVP_ENV"
fi
source "$TWVP_ENV/bin/activate"
pip install -U pip
pip install vllm                      # pulls a matching torch + transformers
pip install pycocotools pillow pyarrow pandas pytest huggingface_hub matplotlib tqdm
python - <<'PY'
import torch, transformers, vllm
print("torch", torch.__version__, "transformers", transformers.__version__, "vllm", vllm.__version__)
PY
