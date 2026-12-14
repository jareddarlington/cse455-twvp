# Source from repo root or anywhere: `source /gscratch/krishna/jaredwd/cse455-twvp/env.sh`
umask 002   # files we create stay group-editable (shared repo with teammates)
export TWVP_ROOT=/gscratch/krishna/jaredwd/cse455-twvp
export TWVP_SCRATCH=/gscratch/scrubbed/jaredwd/cse455-twvp
export TWVP_DATA=$TWVP_SCRATCH/data
export O365_DIR=$TWVP_DATA/objects365
export S3D_DIR=$TWVP_DATA/3d   # SUN RGB-D / Omni3D 3D boxes
export TWVP_WEIGHTS=$TWVP_SCRATCH/weights
# uv env (python 3.12, vllm 0.34 / torch 2.14 / transformers 5.22 + training packages), built 2026-11-24
# after the old conda env and Angad's egoplan-env were deleted. Triton needs Python.h -> CPATH.
export TWVP_ENV=$TWVP_SCRATCH/envs/vllm
export CPATH=$TWVP_SCRATCH/uv-python/cpython-3.12.16-linux-x86_64-gnu/include/python3.12${CPATH:+:$CPATH}
# Project-scoped HF cache on scratch (models are large, regenerable).
export HF_HOME=$TWVP_SCRATCH/hf-cache
export PIP_CACHE_DIR=/gscratch/scrubbed/jaredwd/pip
# Threads from the Slurm allocation only (shared cluster); 1 when outside a job.
_n=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS=$_n MKL_NUM_THREADS=$_n OPENBLAS_NUM_THREADS=$_n NUMEXPR_MAX_THREADS=$_n
export PYTHONPATH=$TWVP_ROOT${PYTHONPATH:+:$PYTHONPATH}
# Env: our own venv if it is complete; otherwise Angad's group env (read-only use), which has
# vllm 0.31 / torch 2.13 / transformers 5.17 with Qwen3.5 support. Override with TWVP_ENV=<path>.
export TWVP_FALLBACK_ENV=/gscratch/krishna/angadw/conda-envs/egoplan-env
twvp_activate() {
  if "$TWVP_ENV/bin/python" -c "import vllm" 2>/dev/null; then
    source "$TWVP_ENV/bin/activate"
  else
    export PATH="$TWVP_FALLBACK_ENV/bin:$PATH" CONDA_PREFIX="$TWVP_FALLBACK_ENV"
    export LD_LIBRARY_PATH="$TWVP_FALLBACK_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"  # its libstdc++, not the OS one
    echo "twvp_activate: using $TWVP_FALLBACK_ENV" >&2
  fi
}

# ---- training (SFT) ----
# venv layered on the fallback env with accelerate/peft/wandb/fla (setup_train_env.sh).
export TWVP_TRAIN_ENV=$TWVP_ENV   # was a venv on Angad's env (gone); same env as eval now
# Local snapshot dir: loading by path needs no writes to the (Jared-owned) HF cache.
export TWVP_BASE_MODEL=$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ 2>/dev/null | head -1)
# Per-user run outputs + W&B files on the runner's own scratch (never $HOME).
export TWVP_RUNS=/gscratch/scrubbed/$USER/cse455-twvp/runs
export WANDB_ENTITY=${WANDB_ENTITY:-jaredwd-university-of-washington} WANDB_PROJECT=${WANDB_PROJECT:-cse455-twvp}
export WANDB_DIR=/gscratch/scrubbed/$USER/cse455-twvp/wandb
export WANDB_CACHE_DIR=$WANDB_DIR/cache WANDB_DATA_DIR=$WANDB_DIR/data WANDB_CONFIG_DIR=$WANDB_DIR/config
twvp_train_activate() {
  export LD_LIBRARY_PATH="$TWVP_FALLBACK_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  source "$TWVP_TRAIN_ENV/bin/activate"
}
