# Teammate setup (hand this file to your Claude agent)

Shared working tree on Klone: `/gscratch/krishna/jaredwd/cse455-twvp` (group `krishna`, group-writable).
Everyone works in this one checkout, so commit often and coordinate before editing the same file.

## One-time setup (run as yourself)

1. **umask**: put `umask 002` near the top of `~/.bashrc`, above the non-interactive `return` guard.
   Without it, files you create stay read-only to teammates.
2. **git**:
   ```bash
   git config --global --add safe.directory /gscratch/krishna/jaredwd/cse455-twvp
   git config --global user.name "Your Name"; git config --global user.email "you@uw.edu"
   ```
   Pushing needs your own GitHub credentials (`gh auth login`, or a PAT) and collaborator access to
   `jareddarlington/cse455-twvp` (ask Jared). Pull before you start, and push your commits.
3. **Logs dir** for Slurm output: `mkdir -p /gscratch/scrubbed/$USER/cse455-twvp/logs`
4. **W&B**: accept the invite to team `jaredwd-university-of-washington`, then
   ```bash
   source /gscratch/krishna/jaredwd/cse455-twvp/env.sh && twvp_train_activate
   wandb login            # paste your key from https://wandb.ai/authorize (stored in ~/.netrc, tiny)
   ```
   Check: https://wandb.ai/jaredwd-university-of-washington/cse455-twvp opens for you.
5. **Slurm accounts**: `sacctmgr -nP show assoc user=$USER format=Account,QOS`. You should see ckpt-cse,
   gpu-l40s-krishna and gpu-a100-krishna among others.

## Running

All jobs `cd` into the shared repo and `source env.sh`. That gives you:
- the training env (`twvp_train_activate`): a venv on scratch, read-only for you, which is fine
- the base model by local path `$TWVP_BASE_MODEL`: offline, no HF login needed
- your outputs in `/gscratch/scrubbed/$USER/cse455-twvp/{runs,wandb,logs}`: never in Jared's dirs

```bash
cd /gscratch/krishna/jaredwd/cse455-twvp
sbatch slurm/train_sft.sbatch smoke-$USER --max_train 256 --max_steps 20 --save_strategy no   # ~15 min
sbatch slurm/train_sft.sbatch RUN_NAME                       # full SFT on Objects365 (preemptible ckpt)
sbatch -A gpu-l40s-krishna -p gpu-l40s slurm/train_sft.sbatch RUN_NAME   # guaranteed GPUs
sbatch slurm/eval_count.sbatch /gscratch/scrubbed/$USER/cse455-twvp/runs/RUN_NAME/final \
       --data datasets/objects365/dev.jsonl --wandb-run-id <id from the W&B run URL>
squeue -u $USER; tail -f /gscratch/scrubbed/$USER/cse455-twvp/logs/twvp-sft_<jobid>.log
```
Full list of flags: `twvp/train/sft.py` (ScriptArgs) plus any `transformers.TrainingArguments` flag.
To add more data: `--train datasets/objects365/train.jsonl other.jsonl`. It must follow `docs/FORMAT.md`.

## Rules for the agent (Klone is shared)

- Nothing heavy on the login node: no python on data or models, no pip, no downloads. Use `sbatch`/`salloc`.
- Size threads from `$SLURM_CPUS_PER_TASK`, never `nproc`.
- Nothing big in `~` (10 GB quota) or under `/gscratch/krishna` (group disk is full).
  Data, checkpoints, caches and envs go to `/gscratch/scrubbed/$USER/`.
- Don't modify `datasets/objects365/*`, the shared env (`/gscratch/scrubbed/jaredwd/cse455-twvp/envs`),
  the model cache, or anyone's run dirs. Read-only use is fine.
- Don't `pip install` into the shared env. If a package is missing, ask Jared, or build your own venv on
  your scratch with `--system-site-packages` over `$TWVP_FALLBACK_ENV`.
- ckpt jobs get preempted. `train_sft.sbatch` requeues and resumes from the last checkpoint by itself.
- Scratch deletes files after ~21 days idle. Copy final checkpoints you want to keep, and push code to GitHub.
- Get your human's go-ahead before multi-hour or many-GPU runs.
- Log every decision and training run in `docs/NOTES.md` (it feeds the final report).
