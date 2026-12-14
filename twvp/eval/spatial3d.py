"""3D-box eval on datasets/sunrgbd3d/{dev,test}.jsonl with vLLM (same decoding as twvp/eval/count.py).

  python -m twvp.eval.spatial3d --model RUN_DIR/final --data datasets/sunrgbd3d/test.jsonl [--limit N]

Per task:
  closer   : accuracy (first of the two object names in the final response)
  distance : within 25% (max(p/g, g/p) < 1.25) and median relative error
  height   : same as distance
  depth    : same as distance (centre distance from the camera)
  ground   : count accuracy; GT boxes recovered within 0.5 m (centre); median centre error, size
             log-ratio and heading error over matched boxes
  all      : `overall` = mean of the four task scores (closer acc, distance/height/depth within-25%, ground recall)
A response with no closed </think> scores 0.
"""
import argparse
import json
import math
import os
import re
import statistics

from twvp.eval.count import _vllm_msg
from twvp.format import final_response, parse_boxes3d
from twvp.s3d import geom

_NUM = re.compile(r"(\d+(?:\.\d+)?)")
_UNIT = re.compile(
    r"(\d+(?:\.\d+)?)(?:\s*(?:to|-|–|or)\s*(\d+(?:\.\d+)?))?\s*"
    r"(millimet\w*|mm|centimet\w*|cm|met(?:er|re)s?|m|inch(?:es)?|in|ft|feet|foot)\b", re.I)
_SCALE = {"mm": 0.001, "c": 0.01, "m": 1.0, "i": 0.0254, "f": 0.3048}


def parse_metres(f: str):
    """First number with a length unit (a range "30 to 40 cm" -> its midpoint), in metres.
    Falls back to the first bare number, read as metres."""
    m = _UNIT.search(f)
    if m:
        v = float(m.group(1)) if not m.group(2) else (float(m.group(1)) + float(m.group(2))) / 2
        u = m.group(3).lower()
        k = "mm" if u.startswith("mil") or u == "mm" else u[0]
        return v * _SCALE[k]
    m = _NUM.search(f)
    return float(m.group(1)) if m else None


def parse_choice(f: str, names):
    pos = [(f.lower().find(n.lower()), n) for n in names if n.lower() in f.lower()]
    return min(pos)[1] if pos else None


def boxes_of(text):
    try:
        fin = [b for _, bs in parse_boxes3d(final_response(text)) for b in bs]
        return fin or [b for _, bs in parse_boxes3d(text) for b in bs]
    except (ValueError, json.JSONDecodeError):
        return []


def match(pred, gt, thr=0.5):
    pairs = sorted((geom.centre_dist(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt))
    up, ug, out = set(), set(), []
    for d, i, j in pairs:
        if d > thr or i in up or j in ug:
            continue
        up.add(i); ug.add(j); out.append((pred[i], gt[j], d))
    return out


def score(r, text):
    closed = "</think>" in text
    f = final_response(text) if closed else ""
    t, s = r["task"], {"task": r["task"], "closed": closed}
    if t == "closer":
        s["pred"] = parse_choice(f, r["gt_names"])
        s["score"] = float(s["pred"] == r["answer"])
    elif t in ("distance", "height", "depth"):
        p = parse_metres(f)
        s["pred"] = p
        s["score"] = float(p is not None and p > 0 and max(p / r["answer"], r["answer"] / p) < 1.25)
        s["rel_err"] = abs(p - r["answer"]) / r["answer"] if p is not None else None
    else:
        pred = boxes_of(text) if closed else []
        gt = r["gt_boxes3d"]
        m = match(pred, gt)
        s.update(pred=len(pred), count_ok=len(pred) == len(gt), score=len(m) / len(gt),
                 centre=[d for _, _, d in m],
                 size=[abs(math.log(max(p[i], 1e-3) / g[i])) for p, g, _ in m for i in (3, 4, 5)],
                 yaw=[geom.yaw_err(p[8], g[8]) for p, g, _ in m])
    return s


def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else float("nan")


def metrics(scores, prefix):
    out = {}
    tasks = ("closer", "distance", "height", "depth", "ground")
    for t in tasks:
        ss = [s for s in scores if s["task"] == t]
        if not ss:
            continue
        out[f"{prefix}/{t}"] = sum(s["score"] for s in ss) / len(ss)
        out[f"{prefix}/{t}_n"] = len(ss)
        if t in ("distance", "height", "depth"):
            out[f"{prefix}/{t}_median_rel_err"] = _med([s["rel_err"] for s in ss])
        if t == "ground":
            out[f"{prefix}/ground_count_acc"] = sum(s["count_ok"] for s in ss) / len(ss)
            out[f"{prefix}/ground_centre_err_m"] = _med([d for s in ss for d in s["centre"]])
            out[f"{prefix}/ground_size_logratio"] = _med([d for s in ss for d in s["size"]])
            out[f"{prefix}/ground_yaw_err_deg"] = _med([d for s in ss for d in s["yaw"]])
    present = [out[f"{prefix}/{t}"] for t in tasks if f"{prefix}/{t}" in out]
    out[f"{prefix}/overall"] = sum(present) / len(present)
    out[f"{prefix}/think_closed"] = sum(s["closed"] for s in scores) / len(scores)
    out[f"{prefix}/n"] = len(scores)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="datasets/sunrgbd3d/test.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-pixels", type=int, default=1024 * 1024)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--out", default=None)
    ap.add_argument("--rescore", action="store_true", help="re-score an existing --out file without running the model")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data)]
    rows = rows[: a.limit] if a.limit else rows
    split = os.path.basename(a.data).split(".")[0]
    if a.rescore:
        texts = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(a.out)}
        rows = [r for r in rows if r["id"] in texts]
        preds = [texts[r["id"]] for r in rows]
        _write(a.out, rows, preds, split)
        return
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, max_model_len=a.max_tokens + 2048, limit_mm_per_prompt={"image": 1},
              gpu_memory_utilization=0.85, seed=0, enforce_eager=True, mm_processor_kwargs={"max_pixels": a.max_pixels})
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
    msgs = [[_vllm_msg(m) for m in r["messages"] if m["role"] == "user"] for r in rows]
    preds = [o.outputs[0].text for o in llm.chat(msgs, sp, use_tqdm=True)]
    preds = [p if "<think>" in p else "<think>\n" + p for p in preds]
    out = a.out or os.path.join(os.environ.get("TWVP_RUNS", "."),
                                f"eval3d_{os.path.basename(os.path.normpath(a.model))}_{split}.jsonl")
    _write(out, rows, preds, split)


def _write(out, rows, preds, split):
    scores = [score(r, p) for r, p in zip(rows, preds)]
    m = metrics(scores, split)
    print(json.dumps(m, indent=1), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        for r, p, s in zip(rows, preds, scores):
            f.write(json.dumps({"id": r["id"], "task": r["task"], "answer": r["answer"], "score": s, "text": p}) + "\n")
    json.dump(m, open(out.replace(".jsonl", "_metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
