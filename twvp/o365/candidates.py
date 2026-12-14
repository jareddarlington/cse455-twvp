"""Objects365 annotations -> filtered, balanced (image, category) counting candidates.

Two stages (both CLI subcommands):
  subset  : load the full COCO-style JSON once (big), keep only images present on disk,
            write a compact JSON (images, annotations, categories). Run with plenty of RAM.
  select  : from the subset, apply quality filters, balance by count bin and category,
            add co-occurrence negatives, write candidates JSONL (+ stats JSON).

Run on a compute node. Example:
  python -m twvp.o365.candidates subset --ann $O365_DIR/annotations/zhiyuan_objv2_train.json \
      --images $O365_DIR/images/train --out $O365_DIR/subset_train.json
  python -m twvp.o365.candidates select --subset $O365_DIR/subset_train.json \
      --split train --n 18000 --holdout 600 --out $O365_DIR/candidates
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random

from twvp.format import norm_box, sort_boxes
from twvp.o365.names import phrase

BINS = [(1, 1), (2, 3), (4, 6), (7, 10), (11, 20), (21, 30)]
MAX_COUNT = BINS[-1][1]


def bin_of(n: int) -> int:
    for i, (lo, hi) in enumerate(BINS):
        if lo <= n <= hi:
            return i
    return -1


def jpeg_complete(path: str) -> bool:
    """SOI at the start and EOI near the end. Catches files truncated by failed writes
    (scrubbed has thrown sporadic EDQUOT mid-extraction)."""
    try:
        with open(path, "rb") as f:
            if f.read(2) != b"\xff\xd8":
                return False
            f.seek(-64, os.SEEK_END)
            return b"\xff\xd9" in f.read()
    except OSError:
        return False


def index_images(root: str) -> dict[str, str]:
    """basename -> absolute path, for every complete jpg under root."""
    idx, bad = {}, 0
    for dp, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg")):
                p = os.path.join(dp, f)
                if jpeg_complete(p):
                    idx[f] = p
                else:
                    bad += 1
    print(f"index {root}: {len(idx)} complete jpgs, {bad} truncated/unreadable skipped", flush=True)
    return idx


def cmd_subset(a):
    idx = index_images(a.images)
    print(f"{len(idx)} images on disk under {a.images}", flush=True)
    with open(a.ann) as f:
        d = json.load(f)
    print("loaded", {k: len(v) if isinstance(v, list) else type(v).__name__ for k, v in d.items()}, flush=True)
    imgs = []
    for im in d["images"]:
        p = idx.get(os.path.basename(im["file_name"]))
        if p:
            im = dict(im, path=p)
            imgs.append(im)
    keep = {im["id"] for im in imgs}
    anns = [an for an in d["annotations"] if an["image_id"] in keep]
    out = {"images": imgs, "annotations": anns, "categories": d["categories"]}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(f"wrote {a.out}: {len(imgs)} images, {len(anns)} annotations", flush=True)


def _stable(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def cmd_select(a):
    rng = random.Random(a.seed)
    with open(a.subset) as f:
        d = json.load(f)
    cats = {c["id"]: c["name"] for c in d["categories"]}
    phrases = {cid: phrase(n) for cid, n in cats.items()}
    by_img = collections.defaultdict(list)
    for an in d["annotations"]:
        by_img[an["image_id"]].append(an)
    images = {im["id"]: im for im in d["images"]}

    reasons = collections.Counter()
    pos = []  # eligible positive (image, cat) pairs
    present = {}  # image_id -> set(cat ids)
    cooc = collections.defaultdict(collections.Counter)
    for iid, anns in by_img.items():
        im = images[iid]
        W, H = im["width"], im["height"]
        groups = collections.defaultdict(list)
        for an in anns:
            groups[an["category_id"]].append(an)
        present[iid] = set(groups)
        cs = sorted(groups)
        for i in cs:
            for j in cs:
                if i != j:
                    cooc[i][j] += 1
        if min(W, H) < a.min_short_side:
            reasons["small_image"] += 1
            continue
        for cid, g in groups.items():
            if phrases[cid] is None:
                reasons["skip_category"] += 1; continue
            if any(an.get("iscrowd", 0) for an in g):
                reasons["crowd"] += 1; continue
            if any(an.get("isfake", 0) or an.get("isreflected", 0) for an in g):
                reasons["fake_or_reflected"] += 1; continue  # depictions/reflections: ambiguous to count
            if len(g) > MAX_COUNT:
                reasons["too_dense"] += 1; continue
            tiny = False
            for an in g:
                x, y, w, h = an["bbox"]
                if w * h < a.min_area_frac * W * H or min(w, h) < a.min_side_px:
                    tiny = True; break
            if tiny:
                reasons["tiny_box"] += 1; continue
            boxes = sort_boxes([norm_box(*_xyxy(an["bbox"]), W, H) for an in g])
            pos.append({"image_id": iid, "category_id": cid, "count": len(g), "boxes": boxes})
    print(f"{len(pos)} eligible positive pairs; rejects: {dict(reasons)}", flush=True)

    # Image-level holdout (dev) for the train split: disjoint images.
    img_ids = sorted({p["image_id"] for p in pos}, key=lambda i: _stable(f"{a.seed}:{i}"))
    hold = set(img_ids[: a.holdout_images]) if a.holdout else set()

    def balanced(pool, n, per_cat_cap):
        """One sample per image, per-category cap, count bins filled round-robin (water-filling:
        bins with little supply give their share to the others)."""
        rng.shuffle(pool)
        by_bin = collections.defaultdict(list)
        for p in pool:
            by_bin[bin_of(p["count"])].append(p)
        ptr = {b: 0 for b in range(len(BINS))}
        used_img, cat_n, out = set(), collections.Counter(), []
        active = [b for b in range(len(BINS)) if by_bin[b]]
        while len(out) < n and active:
            for b in list(active):
                if len(out) >= n:
                    break
                lst = by_bin[b]
                while ptr[b] < len(lst):
                    p = lst[ptr[b]]; ptr[b] += 1
                    if p["image_id"] in used_img or cat_n[p["category_id"]] >= per_cat_cap:
                        continue
                    used_img.add(p["image_id"]); cat_n[p["category_id"]] += 1
                    out.append(p)
                    break
                else:
                    active.remove(b)
        return out, used_img

    def negatives(n, exclude_imgs, img_pool):
        out = []
        pool = [i for i in img_pool if i not in exclude_imgs]
        rng.shuffle(pool)
        for iid in pool:
            if len(out) >= n:
                break
            pres = present.get(iid, set())
            score = collections.Counter()
            for c in pres:
                for c2, v in cooc[c].items():
                    if c2 not in pres and phrases.get(c2) is not None:
                        score[c2] += v
            top = [c for c, _ in score.most_common(10)]
            if not top:
                continue
            out.append({"image_id": iid, "category_id": rng.choice(top), "count": 0, "boxes": []})
        return out

    all_imgs = sorted(images, key=lambda i: _stable(f"neg:{a.seed}:{i}"))
    splits = {}
    if a.holdout:
        n_neg = round(a.holdout * a.neg_frac)
        dev_pos, dev_used = balanced([p for p in pos if p["image_id"] in hold], a.holdout - n_neg, a.cat_cap)
        dev_neg = negatives(n_neg, dev_used, [i for i in all_imgs if i in hold])
        splits["dev"] = dev_pos + dev_neg
    n_neg = round(a.n * a.neg_frac)
    main_pos, main_used = balanced([p for p in pos if p["image_id"] not in hold], a.n - n_neg, a.cat_cap)
    main_neg = negatives(n_neg, main_used | hold, all_imgs)
    splits[a.split] = main_pos + main_neg

    os.makedirs(a.out, exist_ok=True)
    stats = {"rejects": dict(reasons), "eligible_pos": len(pos)}
    for name, rows in splits.items():
        rng.shuffle(rows)
        path = os.path.join(a.out, f"candidates_{name}.jsonl")
        with open(path, "w") as f:
            for r in rows:
                im = images[r["image_id"]]
                sing, plur = phrases[r["category_id"]]
                f.write(json.dumps({
                    "id": f"o365_{name}_{r['image_id']}_{r['category_id']}",
                    "image": im["path"], "width": im["width"], "height": im["height"],
                    "image_id": r["image_id"], "category_id": r["category_id"],
                    "category": cats[r["category_id"]], "singular": sing, "plural": plur,
                    "count": r["count"], "boxes": r["boxes"],
                }) + "\n")
        bins = collections.Counter("0" if r["count"] == 0 else f"{BINS[bin_of(r['count'])][0]}-{BINS[bin_of(r['count'])][1]}" for r in rows)
        stats[name] = {"n": len(rows), "bins": dict(sorted(bins.items())),
                       "categories": len({r["category_id"] for r in rows}), "path": path}
        print(name, stats[name], flush=True)
    with open(os.path.join(a.out, f"stats_{a.split}.json"), "w") as f:
        json.dump(stats, f, indent=1)


def _xyxy(b):
    x, y, w, h = b
    return x, y, x + w, y + h


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("subset")
    s.add_argument("--ann", required=True); s.add_argument("--images", required=True); s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_subset)
    t = sub.add_parser("select")
    t.add_argument("--subset", required=True); t.add_argument("--split", required=True)
    t.add_argument("--out", required=True); t.add_argument("--n", type=int, required=True)
    t.add_argument("--holdout", type=int, default=0, help="dev samples from held-out images (train split only)")
    t.add_argument("--holdout-images", type=int, default=3000)
    t.add_argument("--neg-frac", type=float, default=0.10)
    t.add_argument("--cat-cap", type=int, default=150)
    t.add_argument("--min-short-side", type=int, default=256)
    t.add_argument("--min-area-frac", type=float, default=0.0004)
    t.add_argument("--min-side-px", type=int, default=10)
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(fn=cmd_select)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
