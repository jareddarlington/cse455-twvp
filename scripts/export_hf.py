"""Push datasets/objects365/{train,dev,test}.jsonl to a private HF dataset with the images embedded.

Usage: python scripts/export_hf.py --repo jareddarlington/cse455-twvp-objects365 [--limit N] [--no-push]

Rows keep every field of the JSONL except the Klone-only absolute paths:
  image      -> HF Image feature (JPEG bytes), image_file = original filename
  messages   -> content-list format; the user turn's image item is {"type": "image"}
                (the picture is in the `image` column), the assistant turn is a one-item text list.
"""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "dev", "test")


def features():
    from datasets import Features, Image, Sequence, Value

    item = {"type": Value("string"), "text": Value("string")}
    return Features({
        "id": Value("string"), "source": Value("string"), "task": Value("string"), "split": Value("string"),
        "image": Image(), "image_file": Value("string"), "width": Value("int32"), "height": Value("int32"),
        "category": Value("string"), "answer": Value("int32"),
        "gt_boxes": Sequence(Sequence(Value("int32"), length=4)),
        "messages": [{"role": Value("string"), "content": [item]}],
    })


def convert_messages(messages):
    msgs = []
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            c = [{"type": "text", "text": c}]
        else:
            c = [{"type": "image", "text": None} if x["type"] == "image" else {"type": "text", "text": x["text"]}
                 for x in c]
        msgs.append({"role": m["role"], "content": c})
    return msgs


def convert(r: dict) -> dict:
    msgs = convert_messages(r["messages"])
    p = Path(r["image"])
    return {
        "id": r["id"], "source": r["source"], "task": r["task"], "split": r["split"],
        "image": {"bytes": p.read_bytes(), "path": p.name}, "image_file": p.name,
        "width": r["width"], "height": r["height"], "category": r["category"], "answer": r["answer"],
        "gt_boxes": r["gt_boxes"], "messages": msgs,
    }


def gen(path: str, limit: int):
    with open(path) as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            yield convert(json.loads(line))


CARD = """
# CSE 455 Group 2: Objects365 counting SFT data (TwVP-style)

Counting data with visual primitives for an SFT-only reimplementation of DeepSeek's
*Thinking with Visual Primitives* on Qwen3.5-4B. Built from Objects365 (train patches 0-1 for
train/dev, val v2 patches 16-18 for test). Code: github.com/jareddarlington/cse455-twvp (private).

![pipeline](o365_pipeline.png)

| split | rows | use |
|---|---|---|
| train | {train} | SFT: teacher reasoning (Qwen3.5-27B) with exact GT boxes substituted in |
| dev | {dev} | held-out train images, question + answer + GT boxes (no assistant turn) |
| test | {test} | Objects365 val images, question + answer + GT boxes (no assistant turn) |

## Format
- Boxes: `<ref>label</ref><box>[[x1,y1,x2,y2],...]</box>`, integers 0-999 (`round(x / W * 999)`), sorted left to right.
- Assistant turn: `<think>\\n...\\n</think>\\n\\n` + a concise answer (\"There are 7 umbrellas in the image.\"), exactly as Qwen3.5's chat template renders it.\n- Questions are plain (12 templates, no \"think step by step\"); thinking is the default mode, as in the paper.
- `messages` is in content-list format; `{{"type": "image"}}` marks where the `image` column goes.
- `gt_boxes` uses the same 0-999 coordinates. `answer` = number of GT boxes (0 = negative sample).

```python
from datasets import load_dataset
ds = load_dataset("{repo}")           # needs access to this private repo
ds["train"][0]["messages"]
```

## Construction (see figure)
1. One candidate per (image, category); drop crowd / tiny / reflected boxes, >30 instances, vague categories.
2. Balance over count bins, <=150 per category, 10% co-occurrence negatives.
3. Teacher blind count (image only): drop when it counts MORE than GT (beyond 10% for N > 5).
4. Train: teacher writes intent -> batch grounding (`[[BOXES]]` placeholder) -> tally; dev/test: teacher audits missing/wrong boxes.
5. Rule verifier (one placeholder, no stray coords, sums correct, final total = N), then exact GT boxes substituted.

Known limits: few high-count samples (11+); trace prose can mention objects that Objects365 left unboxed.
Images and annotations are from Objects365 and subject to its license.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default=str(ROOT / "datasets/objects365"))
    ap.add_argument("--repo", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()

    from datasets import Dataset, DatasetDict
    from huggingface_hub import DatasetCard, HfApi

    cache = os.environ.get("HF_DATASETS_CACHE")
    dd = DatasetDict({
        s: Dataset.from_generator(gen, features=features(), cache_dir=cache,
                                  gen_kwargs={"path": f"{a.in_dir}/{s}.jsonl", "limit": a.limit})
        for s in SPLITS
    })
    print(dd, flush=True)
    r = dd["train"][0]
    print(r["id"], r["image"].size, r["messages"][0]["content"], r["messages"][1]["content"][0]["text"][:80], flush=True)
    if a.no_push:
        return

    api = HfApi()
    api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
    dd.push_to_hub(a.repo, private=True, max_shard_size="500MB")
    api.upload_file(path_or_fileobj=str(ROOT / "docs/figures/o365_pipeline.png"), path_in_repo="o365_pipeline.png",
                    repo_id=a.repo, repo_type="dataset")
    api.upload_file(path_or_fileobj=f"{a.in_dir}/stats.json", path_in_repo="stats.json",
                    repo_id=a.repo, repo_type="dataset")
    card = DatasetCard.load(a.repo, repo_type="dataset")  # keep the YAML push_to_hub wrote
    card.text = CARD.format(repo=a.repo, **{s: f"{len(dd[s]):,}" for s in SPLITS})
    card.push_to_hub(a.repo, repo_type="dataset")
    print("pushed", f"https://huggingface.co/datasets/{a.repo}", flush=True)


if __name__ == "__main__":
    main()
