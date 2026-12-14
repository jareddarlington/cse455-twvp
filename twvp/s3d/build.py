"""Assemble final JSONL splits from candidates + teacher outputs.

  python -m twvp.s3d.build --cand-dir $S3D_DIR/candidates --out-dir $TWVP_ROOT/datasets/sunrgbd3d
train.jsonl has the assistant turn; dev/test have the question + answer + gt_boxes3d.
"""
from __future__ import annotations

import argparse
import collections
import json
import os

from twvp.s3d.verify import check_cot, check_counts


def _rows(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def row(c, split, text=None):
    o = c["objects"]
    r = {"id": c["id"], "source": "sunrgbd3d", "task": c["task"], "split": split, "image": c["image"],
         "width": c["width"], "height": c["height"],
         "category": c["plural"] if c["task"] == "ground" else " | ".join(x["name"] for x in o),
         "answer": c["answer"], "gt_boxes3d": [x["box3d"] for x in o], "gt_names": [x["name"] for x in o],
         "gt_boxes2d": [x["bbox2d"] for x in o], "K": c["K"],
         "messages": [{"role": "user", "content": [{"type": "image", "image": c["image"]},
                                                   {"type": "text", "text": c["question"]}]}]}
    if text:
        r["messages"].append({"role": "assistant", "content": text})
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--test-n", type=int, default=1000)
    ap.add_argument("--dev-n", type=int, default=500)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    blind = {r["id"]: r["raw"] for r in _rows(os.path.join(a.cand_dir, "teacher_count.jsonl"))}
    teach = {r["id"]: r["raw"] for r in _rows(os.path.join(a.cand_dir, "teacher_train.jsonl"))}
    stats = {}
    for split in ("train", "dev", "test"):
        cands = _rows(os.path.join(a.cand_dir, f"candidates_{split}.jsonl"))
        reasons, out = collections.Counter(), []
        for c in cands:
            ok, why = check_counts(c, blind)
            if not ok:
                reasons[why] += 1
                continue
            text = None
            if split == "train":
                if c["id"] not in teach:
                    reasons["no_teacher_output"] += 1
                    continue
                ok, why, text = check_cot(c, teach[c["id"]])
                if not ok:
                    reasons[why.split("=")[0]] += 1
                    continue
            reasons["kept"] += 1
            out.append(row(c, split, text))
        cap = {"test": a.test_n, "dev": a.dev_n}.get(split)
        if cap:
            out = out[:cap]
        with open(os.path.join(a.out_dir, f"{split}.jsonl"), "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        stats[split] = {"n": len(out), "candidates": len(cands), "outcomes": dict(reasons),
                        "tasks": dict(collections.Counter(r["task"] for r in out)),
                        "images": len({r["image"] for r in out})}
        print(split, json.dumps(stats[split]), flush=True)
    with open(os.path.join(a.out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)


if __name__ == "__main__":
    main()
