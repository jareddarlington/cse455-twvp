"""Assemble final JSONL splits from candidates + teacher outputs.

  python -m twvp.o365.build --cand-dir $O365_DIR/candidates --out-dir $TWVP_ROOT/datasets/objects365
Writes train.jsonl (with assistant CoT), dev.jsonl / test.jsonl (prompt + answer + gt_boxes), stats.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import os

from twvp.o365.prompts import question
from twvp.o365.verify import check_audit, check_blind_count, check_cot


def _rows(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def _user(c):
    return {"role": "user", "content": [{"type": "image", "image": c["image"]},
                                        {"type": "text", "text": question(c["id"], c["plural"])}]}


def _meta(c, split):
    return {"id": c["id"], "source": "objects365", "task": "count", "split": split,
            "image": c["image"], "width": c["width"], "height": c["height"],
            "category": c["plural"], "answer": c["count"], "gt_boxes": c["boxes"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--test-n", type=int, default=1000)
    ap.add_argument("--dev-n", type=int, default=500)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    stats = {}
    for split in ("train", "dev", "test"):
        cands = _rows(os.path.join(a.cand_dir, f"candidates_{split}.jsonl"))
        if not cands:
            continue
        mode = "cot" if split == "train" else "audit"
        teach = {r["id"]: r["raw"] for r in _rows(os.path.join(a.cand_dir, f"teacher_{split}.jsonl"))}
        blind = {r["id"]: r["raw"] for r in _rows(os.path.join(a.cand_dir, f"teacher_count_{split}.jsonl"))}
        reasons, out = collections.Counter(), []
        for c in cands:
            if c["id"] not in blind:
                reasons["no_blind_count"] += 1
                continue
            ok, why = check_blind_count(c, blind[c["id"]])
            if not ok:
                reasons[why] += 1
                continue
            if c["id"] not in teach:
                reasons["no_teacher_output"] += 1
                continue
            if mode == "cot":
                ok, why, text = check_cot(c, teach[c["id"]])
            else:
                (ok, why), text = check_audit(c, teach[c["id"]]), None
            reasons[why if not ok else "kept"] += 1
            if not ok:
                continue
            row = _meta(c, split)
            row["messages"] = [_user(c)] + ([{"role": "assistant", "content": text}] if text else [])
            out.append(row)
        cap = {"test": a.test_n, "dev": a.dev_n}.get(split)
        if cap:
            out = out[:cap]
        with open(os.path.join(a.out_dir, f"{split}.jsonl"), "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        hist = collections.Counter(r["answer"] for r in out)
        stats[split] = {"n": len(out), "candidates": len(cands), "outcomes": dict(reasons),
                        "count_hist": dict(sorted(hist.items())),
                        "categories": len({r["category"] for r in out})}
        print(split, json.dumps(stats[split]), flush=True)
    with open(os.path.join(a.out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)


if __name__ == "__main__":
    main()
