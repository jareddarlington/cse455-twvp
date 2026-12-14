"""Run the teacher VLM (vLLM) over candidates. One process, model loaded once.

Stages (per split, all resumable: ids already in an output file are skipped):
  1. count : blind count, original image only, no boxes or answer -> teacher_count_{split}.jsonl
  2. gate  : keep candidates whose GT count agrees with the blind count (verify.check_blind_count)
  3. cot   : (train) thinking traces for gated candidates -> teacher_{split}.jsonl
     audit : (dev/test) yes/no missing/wrong-box checks for gated candidates -> teacher_{split}.jsonl

  python -m twvp.o365.teacher --cand-dir $O365_DIR/candidates --splits train dev test [--limit 50]
Output rows: {id, mode, raw}.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os

from PIL import Image

from twvp.o365 import prompts as P
from twvp.viz import draw_boxes

MAX_SIDE = 1024


def _load(path: str) -> Image.Image:
    im = Image.open(path).convert("RGB")
    s = MAX_SIDE / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
    return im


def _url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def build_messages(c: dict, mode: str):
    im = _load(c["image"])
    q = P.question(c["id"], c["plural"])
    kw = dict(plural=c["plural"], singular=c["singular"], n=c["count"], question=q, placeholder=P.PLACEHOLDER)
    pos = c["count"] > 0
    if mode == "count":
        text, imgs = P.BLIND_COUNT.format(**kw), [im]
    elif mode == "cot":
        text = (P.COT_POSITIVE if pos else P.COT_NEGATIVE).format(**kw)
        imgs = [im, draw_boxes(im, c["boxes"])] if pos else [im]
    else:
        text = (P.AUDIT_POSITIVE if pos else P.AUDIT_NEGATIVE).format(**kw)
        imgs = [draw_boxes(im, c["boxes"])] if pos else [im]
    content = [{"type": "image_url", "image_url": {"url": _url(x)}} for x in imgs]
    content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]


def _done(path):
    return {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()


def run_stage(llm, cands, out, mode, chunk, temperature):
    from vllm import SamplingParams
    todo = [c for c in cands if c["id"] not in _done(out)]
    print(f"[{mode}] {out}: {len(cands)} total, {len(todo)} to run", flush=True)
    if not todo:
        return
    sp = SamplingParams(temperature=0.0 if mode != "cot" else temperature, top_p=0.9 if mode == "cot" else 1.0,
                        max_tokens={"cot": 900, "audit": 128, "count": 8}[mode])
    with open(out, "a") as f:
        for i in range(0, len(todo), chunk):
            batch = todo[i: i + chunk]
            msgs = [build_messages(c, mode) for c in batch]
            outs = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
            for c, o in zip(batch, outs):
                f.write(json.dumps({"id": c["id"], "mode": mode, "raw": o.outputs[0].text}) + "\n")
            f.flush()
            print(f"[{mode}] {min(i + chunk, len(todo))}/{len(todo)}", flush=True)


def main():
    from twvp.o365.verify import check_blind_count
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand-dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    ap.add_argument("--model", default="Qwen/Qwen3.5-27B")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="first N candidates per split (pilot)")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--compile", action="store_true",
                    help="allow torch.compile/CUDA graphs (needs a usable nvcc; default eager)")
    a = ap.parse_args()

    from vllm import LLM
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_model_len,
              limit_mm_per_prompt={"image": 2}, gpu_memory_utilization=0.90, seed=0,
              enforce_eager=not a.compile)
    D = a.cand_dir
    cands = {}
    for split in a.splits:
        rows = [json.loads(l) for l in open(os.path.join(D, f"candidates_{split}.jsonl"))]
        cands[split] = rows[: a.limit] if a.limit else rows
    # Stage 1 for every split first: cheap, and it decides what the expensive stage runs on.
    for split in a.splits:
        run_stage(llm, cands[split], os.path.join(D, f"teacher_count_{split}.jsonl"), "count", a.chunk, a.temperature)
    for split in a.splits:
        blind = {json.loads(l)["id"]: json.loads(l)["raw"] for l in open(os.path.join(D, f"teacher_count_{split}.jsonl"))}
        gated = [c for c in cands[split] if c["id"] in blind and check_blind_count(c, blind[c["id"]])[0]]
        print(f"[gate] {split}: {len(gated)}/{len(cands[split])} pass the blind count", flush=True)
        mode = "cot" if split == "train" else "audit"
        run_stage(llm, gated, os.path.join(D, f"teacher_{split}.jsonl"), mode, a.chunk, a.temperature)


if __name__ == "__main__":
    main()
