"""Teacher VLM (vLLM, Qwen3.5-27B) over SUN RGB-D 3D-box candidates. Same shape as twvp/o365/teacher.py.

Stages (resumable: ids already in an output file are skipped):
  1. count : blind count of every category a candidate names, plain photo only
             -> teacher_count.jsonl (one row per image+category, shared across splits)
  2. gate  : verify.check_counts (one-sided: drop when the teacher sees MORE than are annotated)
  3. cot   : (train only) steps 1-2 of the reasoning with a [[BOXES]] placeholder -> teacher_train.jsonl
  python -m twvp.s3d.teacher --cand-dir $S3D_DIR/candidates --splits train dev test [--limit 50]
"""
from __future__ import annotations

import argparse
import json
import os

from PIL import Image, ImageDraw, ImageFont

from twvp.o365.teacher import _url
from twvp.s3d import prompts as P
from twvp.viz import COLORS

MAX_SIDE = 1024


def _load(path):
    im = Image.open(path).convert("RGB")
    s = MAX_SIDE / max(im.size)
    return (im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC), s) if s < 1 else (im, 1.0)


def outline(im, boxes, s, labels):
    im = im.copy()
    d = ImageDraw.Draw(im)
    lw = max(3, round(min(im.size) / 200))
    try:
        font = ImageFont.load_default(size=max(14, round(min(im.size) / 35)))
    except TypeError:
        font = ImageFont.load_default()
    for k, (b, t) in enumerate(zip(boxes, labels)):
        x1, y1, x2, y2 = (v * s for v in b)
        c = COLORS[k % len(COLORS)]
        d.rectangle([x1, y1, x2, y2], outline=c, width=lw)
        tb = d.textbbox((x1 + lw, y1 + lw), t, font=font)
        d.rectangle([tb[0] - 2, tb[1] - 2, tb[2] + 2, tb[3] + 2], fill=c)
        d.text((x1 + lw, y1 + lw), t, fill="white", font=font)
    return im


COLOR_NAMES = ["red", "green", "blue"]


def cot_prompt(c):
    im, s = _load(c["image"])
    o = c["objects"]
    if c["task"] == "ground":
        img = outline(im, [x["bbox2d"] for x in o], s, [str(k + 1) for k in range(len(o))])
        text = P.COT_GROUND.format(plural=c["plural"], singular=c["singular"], n=len(o), question=c["question"],
                                   placeholder=P.PLACEHOLDER)
    else:
        img = outline(im, [x["bbox2d"] for x in o], s, [str(k + 1) for k in range(len(o))])
        if len(o) == 1:
            legend = f"the {o[0]['name']} outlined in red and numbered 1"
            them, ex = "it is", f"Its 3D box is {P.PLACEHOLDER}."
        else:
            legend = f"the {o[0]['name']} outlined in red (1) and the {o[1]['name']} outlined in green (2)"
            them, ex = "they are", f"Their 3D boxes are {P.PLACEHOLDER}."
        text = P.COT_PAIR.format(legend=legend, question=c["question"], them=them, boxes_example=ex,
                                 placeholder=P.PLACEHOLDER)
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _url(img)}},
                                         {"type": "text", "text": text}]}]


def count_prompt(image, plural):
    im, _ = _load(image)
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _url(im)}},
                                         {"type": "text", "text": P.BLIND_COUNT.format(plural=plural)}]}]


def count_key(c, plural):
    return f"{c['split']}_{c['image_id']}_{plural}"


def _done(path):
    return {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()


def run(llm, items, out, max_tokens, temperature, chunk, label):
    """items: [(id, messages_fn)]"""
    from vllm import SamplingParams
    done = _done(out)
    todo = [x for x in items if x[0] not in done]
    print(f"[{label}] {out}: {len(items)} total, {len(todo)} to run", flush=True)
    sp = SamplingParams(temperature=temperature, top_p=0.9 if temperature > 0 else 1.0, max_tokens=max_tokens)
    with open(out, "a") as f:
        for i in range(0, len(todo), chunk):
            batch = todo[i: i + chunk]
            outs = llm.chat([fn() for _, fn in batch], sp, chat_template_kwargs={"enable_thinking": False},
                            use_tqdm=False)
            for (k, _), o in zip(batch, outs):
                f.write(json.dumps({"id": k, "raw": o.outputs[0].text}) + "\n")
            f.flush()
            print(f"[{label}] {min(i + chunk, len(todo))}/{len(todo)}", flush=True)


def main():
    from twvp.s3d.verify import check_counts
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand-dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    ap.add_argument("--model", default="Qwen/Qwen3.5-27B")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-model-len", type=int, default=8192)
    a = ap.parse_args()

    from vllm import LLM
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_model_len,
              limit_mm_per_prompt={"image": 1}, gpu_memory_utilization=0.90, seed=0, enforce_eager=True,
              mm_processor_kwargs={"max_pixels": MAX_SIDE * MAX_SIDE})
    D = a.cand_dir
    cands = {}
    for split in a.splits:
        rows = [json.loads(l) for l in open(os.path.join(D, f"candidates_{split}.jsonl"))]
        cands[split] = rows[: a.limit] if a.limit else rows
    cpath = os.path.join(D, "teacher_count.jsonl")
    items = {}
    for split in a.splits:
        for c in cands[split]:
            for plural in c["count_names"]:
                k = count_key(c, plural)
                items.setdefault(k, (k, (lambda im=c["image"], p=plural: count_prompt(im, p))))
    run(llm, list(items.values()), cpath, 8, 0.0, a.chunk, "count")
    blind = {json.loads(l)["id"]: json.loads(l)["raw"] for l in open(cpath)}
    for split in a.splits:
        gated = [c for c in cands[split] if check_counts(c, blind)[0]]
        print(f"[gate] {split}: {len(gated)}/{len(cands[split])} pass the blind count", flush=True)
        if split == "train":
            run(llm, [(c["id"], (lambda c=c: cot_prompt(c))) for c in gated],
                os.path.join(D, "teacher_train.jsonl"), 400, a.temperature, a.chunk, "cot")


if __name__ == "__main__":
    main()
