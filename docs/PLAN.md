# Plan — Objects365 SFT data (Jared)

## Context
- Group reimplements the SFT stage of DeepSeek "Thinking with Visual Primitives" (TwVP) on Qwen3.5-4B.
- Jared's task this week: build Objects365 train + held-out eval sets. Teammates own Pixmo-Points, CountQA, RefSpatial.
- Decisions taken: private GitHub repo + code on group disk; teacher-LLM thinking traces now (paper-style); download only Objects365 subset + models.

## What the paper does for Objects365 (§2.3.4, §2.4.1, extracted from PDF)
- Objects365 feeds **coarse-grained counting** cold-start data (with OpenImages, CrowdHuman, VisDrone, etc.). ~10k counting samples total.
- Filter: not too dense; boxes large enough; high GT-box recall.
- MLLM writes thinking from image + boxes, 3 steps: intent analysis → **batch grounding** (all boxes in one list) → statistical summation.
- Strict verifier: every box in thinking = GT coords, syntax valid, count matches final answer.
- Format: `<|ref|>TARGET<|/ref|><|box|>[[x1,y1,x2,y2],...]<|/box|>`, ints 0–999, multi-instance sorted left→right. Points: `<|point|>[[x,y],...]<|/point|>`.
- Negatives with GT count 0 to curb hallucination.

## Our format (shared with Sahil's Pixmo set — put in docs/FORMAT.md)
- Plain-text tags, matching the proposal: `<ref>chair</ref><box>[[x1,y1,x2,y2],...]</box>`, `<point>[[x,y],...]</point>`.
- Coords: int, normalized 0–999 (`round(x / W * 999)`), boxes sorted by x1 then y1.
- Assistant: `<think>…</think>` + concise final response ("There are 7 chairs in the image."). User: plain question, 12 templates, no "think step by step" (paper style; changed 2026-11-04 from the proposal's `\boxed{N}` + "Think step by step.").
- JSONL, `messages` schema (works with TRL / LLaMA-Factory / ms-swift) + metadata: `id, source, task, image (abs path), width, height, category, answer, gt_boxes`.

## Layout
- Repo: `/gscratch/krishna/jaredwd/cse455-twvp` → private `github.com/jareddarlington/cse455-twvp` (GitHub is the durable copy; group disk 100% full).
- Big dirs symlinked to `/gscratch/scrubbed/jaredwd/cse455-twvp/{data,weights,outputs}`; `.gitignore` names them without trailing slash.
- `env.sh`: `HF_HOME=/gscratch/scrubbed/jaredwd/cse455-twvp/hf-cache`, paths, thread vars from Slurm.
```
README.md            team split, setup, layout
env.sh, setup_env.sh conda env `twvp` on scrubbed (torch, transformers>=5.2, vllm, pycocotools, pillow, pyarrow, hf_hub)
docs/PLAN.md         paper notes + data recipe (this plan)
docs/FORMAT.md       shared sample format
twvp/format.py       normalize/serialize/parse boxes+points
twvp/o365/candidates.py   annotations → filtered (image, category) candidates
twvp/o365/teacher.py      vLLM teacher prompt + generation
twvp/o365/verify.py       rule checker
twvp/o365/build.py        assemble train/eval JSONL
twvp/viz.py          draw boxes on a sample for review
scripts/download_objects365.sh, scripts/download_models.py
slurm/download.sbatch, slurm/candidates.sbatch, slurm/teacher.sbatch
tests/test_format.py, tests/test_verify.py
```

## Downloads (CPU sbatch job, not login node; one connection at a time; resumable `curl -C -`)
- Official host `dorc.ks3-cn-beijing.ksyun.com/data-set/2020Objects365数据集/` (verified reachable, HEAD 200):
  - `train/zhiyuan_objv2_train.tar.gz` 1.34 GB; `val/zhiyuan_objv2_val.json` 0.27 GB
  - train images `patch0–2` ~11.5 GB (~100k imgs) — subset, not the ~200 GB full set
  - val images: a few v2 patches (`val/images/v2/patch16…`, ~0.57 GB each) ~2 GB for held-out eval
- Models (HF, `token=False` — stored token is expired): `Qwen/Qwen3.5-4B` (~9 GB), teacher `Qwen/Qwen3.5-27B` (~55 GB).
- Total ~80 GB on scrubbed (2.9 TB free). Extract with `tar -m` — preserved old mtimes get swept within hours.
- `chmod g+rX` data dirs so krishna-group teammates can read.

## Construction recipe
1. **Candidates** (CPU job, ~64 GB mem to load train JSON): per (image, category) in downloaded patches.
   - Keep: no iscrowd box for that category; count 1–30; every box ≥ 0.1% image area and min side ≥ 12 px; image ≥ 256 px short side.
   - Balance: cap per category (~60) and flatten count distribution across bins {1, 2–3, 4–6, 7–10, 11–20, 21–30}.
   - Negatives ~10%: categories absent from the image but frequent in same scene type (co-occurrence), answer 0.
   - Target ~18k train candidates → ~12k after teacher + verify.
2. **Teacher** (vLLM, Qwen3.5-27B, 2× L40S TP=2): input = image with numbered GT boxes drawn + category + count + box list.
   - Writes intent analysis → grounding sentence containing literal `[[BOXES]]` placeholder → summation.
   - Also emits `MISSING: yes/no` — "are any {cat} visible but unboxed?" → drop yes (recall filter).
   - We substitute the exact GT `<ref>…</ref><box>…</box>` for the placeholder and append the concise final response ourselves.
3. **Verify**: one placeholder; no other coordinates; final count stated = N; no contradicting numbers; length bounds; parse round-trip.
4. **Splits**
   - `train.jsonl` from train patches (~12k).
   - `dev.jsonl` 500, held out by image from train patches (checkpoint monitoring).
   - `test.jsonl` 1,000 from val patches, stratified by count bin, ~10% zero-count. No CoT needed — question, answer, gt_boxes. Metrics: count EM, off-by-one, box F1@IoU0.5.
5. Small artifacts (JSONL, stats) copied to group disk + committed; images stay on scrubbed.

## Order of execution
1. Repo, symlinks, README/FORMAT/PLAN, `gh repo create --private`, push.
2. Submit download sbatch (CPU, `-A ckpt-cse -p ckpt`), env build in same/parallel CPU job.
3. Candidates job → stats + **one rendered sample sent to user** before anything expensive.
4. Teacher pilot 50 samples → send examples → full run only after user go-ahead (few GPU-hours).
5. Verify, build splits, commit, report counts.

## Verification
- `pytest tests/` (format round-trip, verifier rejects bad box/count).
- Spot-check: render 5 random train samples with parsed boxes overlaid; boxes land on the objects.
- Stats: count histogram, category coverage, teacher drop rate, verifier reject reasons.
- Load `train.jsonl` through Qwen3.5-4B processor/chat template once to confirm it tokenizes with the image.

## Caveats
- Home is 11 GB (over 10 GB quota) — pre-existing; nothing here writes to `~`.
- Scrubbed is swept after ~21 days idle; JSONL + code are the durable outputs, data is re-downloadable.
