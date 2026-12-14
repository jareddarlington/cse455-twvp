# Project notes: decisions and training log (source for the final report)

Append as you go. Newest entries at the bottom of each section. Put a date, who decided, why, and evidence (numbers, job ids, W&B links).
Paper = DeepSeek, *Thinking with Visual Primitives* (TwVP). Details in `docs/PLAN.md`; data format in `docs/FORMAT.md`.

## 1. Decisions

### Data format
| Date | Decision | Why / evidence |
|---|---|---|
| 2026-11-02 | Plain-text tags `<ref>..</ref><box>[[x1,y1,x2,y2],..]</box>`, `<point>[[x,y],..]</point>` | Paper uses special tokens `<\|ref\|>` etc. Plain text avoids resizing Qwen's vocab. Same syntax otherwise. |
| 2026-11-02 | Coords as ints 0–999, `round(x/W*999)`, multiple instances sorted left→right | Paper §2.3.4 ("unified formatting standard"). Points sorted by (x, y), our choice. |
| 2026-11-04 | Assistant = `<think>\n…\n</think>\n\n` + one concise sentence ("There are 7 umbrellas in the image.") | Paper: "thinking content and concise final response". Byte-identical to Qwen3.5's chat-template rendering, so no double think block (checked by `scripts/check_template.py`). |
| 2026-11-04 | Plain questions, 12 templates, no "think step by step" | The proposal's prompt was illustrative only. The paper has thinking on by default. |
| 2026-11-04 | Answer parsing via `twvp.format.parse_count`, not `\boxed{}` | Matches concise answers; also parses `\boxed{N}` from other datasets. |

### Objects365 data
| Date | Decision | Why / evidence |
|---|---|---|
| 2026-11-02 | Subset: train patches 0–1 (train/dev), val v2 patches 16–18 (test) | ~100k images instead of the full ~200 GB. Test images never seen in train. |
| 2026-11-02 | Filters: no crowd boxes, 1–30 instances, box ≥0.1% area & ≥12 px side, ≤150 per category, count-bin balancing, 10% co-occurrence negatives (count 0) | Paper: "not too dense, boxes large enough, high recall", plus negatives against hallucination. |
| 2026-11-02 | Teacher Qwen3.5-27B (vLLM, 1×A100-80GB) writes intent → batch grounding (`[[BOXES]]` placeholder) → tally; exact GT boxes substituted | Paper's 3-step recipe. Substitution makes every coordinate exact by construction. |
| 2026-11-03 | Rule verifier: one placeholder, no stray coordinates, sums correct, final count = N | Paper's "strict verifier". 15,532/18,000 train candidates passed. |
| 2026-11-03 | One-sided blind-count recall gate: drop only when the teacher counts MORE than GT | A symmetric gate (9,201 train) mostly dropped teacher undercounts where Objects365 was right. Final: train 14,683 / dev 466 / test 952, 261 categories. |
| 2026-11-04 | Published private HF dataset `jareddarlington/cse455-twvp-objects365` (images embedded) | Teammates can load without Klone paths. |
| — | Known limits: few 11+ samples; trace prose can mention objects Objects365 left unboxed | Spot-check, e.g. `o365_train_42614_38`. |

### Training setup
| Date | Decision | Why / evidence |
|---|---|---|
| 2026-11-05 | HF Trainer + FSDP (full_shard), full fine-tune of LLM + merger, ViT frozen | 4B fits on 4×L40S when sharded. Freezing the ViT is the common VLM-SFT default (to revisit). |
| 2026-11-05 | Loss on the assistant turn only, including `<|im_end|>` | Standard SFT; the model learns to stop. |
| 2026-11-05 | Images capped at ~1M px (`max_pixels=1048576`) for train and eval | Objects365 is ~640×512 (~330 visual tokens), so the cap rarely binds. Coordinates are normalized, so resizing doesn't change targets. |
| 2026-11-05 | Defaults: lr 1e-5 cosine, warmup 3%, wd 0, global batch 64, 2 epochs, bf16 | Typical VLM-SFT starting point; untuned. |
| 2026-11-05 | eval_loss on 2% of train held out by image; count accuracy / box F1 on dev/test via `twvp/eval/count.py` (vLLM, greedy, thinking on) | dev/test rows have no assistant turn, so loss can't be computed on them. |
| 2026-11-05 | W&B project `jaredwd-university-of-washington/cse455-twvp`; runs tagged with the Unix user | Shared tracking for Jared + Cassie. |
| open | Mixing with Pixmo-Points / general data (paper uses ~70/30 task/general) | Group decision pending. |

## 2. Training runs

One row per run. Copy the config from the W&B run page; results come from `eval_count` on dev/test.

| Date | Run (W&B) | Who | Data | Config changes vs defaults | GPUs / time | eval_loss | dev count acc | dev box F1 | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 2026-11-05 | [smoke](https://wandb.ai/jaredwd-university-of-washington/cse455-twvp/runs/5f2a0a43215b) | Jared | O365 256 rows | 20 steps (5 epochs of 256), eval every 10 | 2×A100-80GB, 7m56s (~15 s/step at batch 64) | 0.706 → 0.733 | — | — | pipeline check: train loss 1.47 → 0.26, overfits 256 rows as expected; job `42948241` |
| 2026-11-06 | [o365-v1](https://wandb.ai/jaredwd-university-of-washington/cse455-twvp/runs/4cf26b5ca1b8) | Jared | O365 train 14,683 (2% held out for eval_loss) | none (defaults: lr 1e-5 cosine, warmup 3%, batch 64, 2 epochs, ViT frozen) | 4×A100-80GB, 1h40m (450 steps, ~11.6 s/step) | 0.592 → 0.543 | **54.7%** (test **64.9%**) | 0.707 (test 0.769) | train loss 1.34 → 0.38; eval_loss fell every eval except one bump after epoch 1 (0.551 → 0.558). Dev: off-by-one 81.8%, MAE 0.86, zero-count 88%. Test: off-by-one 84.1%, MAE 0.71, zero-count 73%. 100% parse / think closed on both. Train job `42979629`, evals `43013433` (dev) `43013434` (test). Model at `runs/o365-v1/final`. |

## 3. Baselines

| Model | Eval set | Count acc | Off-by-one | Box F1@0.5 | Parse rate | Source |
|---|---|---|---|---|---|---|
| Qwen3.5-4B (base), 6k-token budget | O365 dev (466) | 26.2% | 37.1% | 0 (writes bare `[x1,y1,x2,y2]`, never our tags) | 45.7% | job `42950638`, `runs/eval_base_dev*.jsonl`. Only 46.1% of answers close `</think>` in 6,144 tokens; 46% of the unfinished ones are looping. Accuracy on answers that finish: ~57%. Zero-count accuracy 37%. With a 2,048-token budget: 22.5% acc, 36.7% finish. |
| Qwen3.5-4B (base), 6k-token budget | O365 test (952) | 45.3% | 52.6% | 0 | 57.5% | job `43013435`, `runs/eval_base_test*.jsonl`. 58.1% close `</think>`; accuracy on answers that finish ~79%. Zero-count accuracy 54%. Test is easier than dev for the base model (26.2% → 45.3%); compare models on the same split only. |
| Qwen3.5-4B (base) | CountQA | | | | | Angad |
| Qwen3.5-4B (base) | RefSpatial-Bench | | | | | Cassie |

## 4. Issues and fixes worth reporting
- 2026-11-03: the symmetric recall gate threw away correct data (see the data table above).
- 2026-11-03: 74 dev/test audits ran past the 128-token limit unparsed and were dropped.
- 2026-11-05: Klone GPFS has no per-user ACLs, so the shared repo is krishna-group-writable.
- 2026-11-05: transformers 5.17 changes: `--warmup_ratio` is gone (use float `--warmup_steps 0.03`), FSDP2 is the default (`--fsdp` + `fsdp_config.version=2`).
- 2026-11-05: FSDP activation checkpointing + the KV cache doubled attention keys on recompute and crashed the first backward. Fixed with `use_cache=False` in every training forward.
- 2026-11-05: FSDP saves the final model as one fp32 file (~20 GB, mode 600). `sft.py` rewrites it to bf16 (~10 GB) and makes it readable.
- 2026-11-05: `parse_count` returned None for any number followed by a period ("is 4.", "0."), because the regex meant to skip decimals was too strict. Fixed and tested. Baselines scored before this fix undercount accuracy; Angad's and Cassie's numbers may need a rescore.
- 2026-11-05: Count-eval rule: an answer with no `</think>` (ran out of tokens) is unparsed, i.e. wrong. Taking the first number in the whole text picked up coordinates (MAE 133).
- 2026-11-05: Base Qwen3.5-4B already grounds objects in its thinking with 0–1000 boxes, but untagged and very long (median ~17k chars when it doesn't finish). Our SFT targets are ~200 tokens with tagged boxes.
- 2026-11-05: throughput is ~15 s per 64-sample step on 2×A100, so one epoch of O365 (~225 steps) is ~1 h on 2×A100.
- 2026-11-07: eval jobs on ckpt-all with the GPU constraint `l40s|a100|h200|l40|a40` sat ~14 h pending (Resources) overnight on 2026-11-06; training the same day started within minutes. For a quick eval, krishna's own gpu-l40s partition is an alternative when it has free GPUs.
