"""Omni3D SUN RGB-D annotations -> 3D-box question candidates (+ extract the images they need).

  python -m twvp.s3d.candidates --omni $S3D_DIR/raw/datasets/Omni3D --sunzip $S3D_DIR/raw/SUNRGBD.zip \
      --out $S3D_DIR/candidates --images $S3D_DIR/images

Omni3D train -> train + dev (dev held out by image); Omni3D test -> test.
Tasks (twvp/s3d/prompts.py): ground (all instances of a category), closer / distance (two objects that
are each the only one of their kind), height (one such object). Answers come from the quantised boxes
that appear in the reasoning, so the arithmetic in a trace always matches its own boxes.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import time
import zipfile

from twvp.o365.candidates import jpeg_complete
from twvp.s3d import geom
from twvp.s3d.prompts import NAMES, TASKS, question

MAX_GROUND = 6


def box2d(a, W, H):
    for k in ("bbox2D_tight", "bbox2D_trunc", "bbox2D_proj"):
        b = a.get(k)
        if b and min(b) > -1:
            x1, y1, x2, y2 = max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])
            if x2 > x1 and y2 > y1:
                return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
    return None


def objects_of(img, anns):
    """All annotations of whitelisted categories, with a quality flag each."""
    W, H = img["width"], img["height"]
    out = []
    for a in anns:
        if a["category_name"] not in NAMES:
            continue
        sing, plur = NAMES[a["category_name"]]
        o = {"name": sing, "plural": plur, "ok": False, "ok_ground": False}
        if a["valid3D"] and not a.get("behind_camera"):
            b, resid = geom.from_omni3d(a)
            bb = box2d(a, W, H)
            if resid < 0.02 and 0.3 < b[2] < 8 and bb:
                q = geom.quantize(b)
                area = (bb[2] - bb[0]) * (bb[3] - bb[1]) / (W * H)
                trunc, vis = a.get("truncation", -1), a.get("visibility", -1)
                o.update(box3d=q, bbox2d=bb, dist=round(geom.dist(q), 2))
                o["ok_ground"] = trunc < 0.5 and area >= 0.002
                o["ok"] = trunc < 0.4 and (vis < 0 or vis >= 0.2) and area >= 0.003
        out.append(o)
    return out


def _pub(o):
    return {k: o[k] for k in ("name", "plural", "box3d", "bbox2d", "dist")}


def tasks_for(img, objs, rng, per_task=1, per_ground=None):
    """-> {task: [candidate fields, ...]} with up to per_task questions of each task this image supports
    (different categories / objects / pairs each)."""
    by = collections.defaultdict(list)
    for o in objs:
        by[o["name"]].append(o)
    uniq = [os_[0] for os_ in by.values() if len(os_) == 1 and os_[0]["ok"]]
    rng.shuffle(uniq)
    out = collections.defaultdict(list)
    ground = [n for n, os_ in by.items() if len(os_) <= MAX_GROUND and all(o["ok_ground"] for o in os_)]
    rng.shuffle(ground)
    ground.sort(key=lambda n: len(by[n]) == 1)          # multi-instance categories first
    for n in ground[:per_ground or per_task]:
        os_ = sorted(by[n], key=lambda o: (o["box3d"][0], o["box3d"][2]))
        out["ground"].append({"objects": [_pub(o) for o in os_], "singular": n, "plural": os_[0]["plural"],
                              "answer": len(os_), "count_names": {os_[0]["plural"]: len(os_)}, "k": len(out["ground"])})
    pairs = [(a, b) for i, a in enumerate(uniq) for b in uniq[i + 1:]]
    rng.shuffle(pairs)
    for a, b in [p for p in pairs if abs(p[0]["dist"] - p[1]["dist"]) >= 0.4][:per_task]:
        if rng.random() < 0.5:
            a, b = b, a
        out["closer"].append({"objects": [_pub(a), _pub(b)], "answer": a["name"] if a["dist"] < b["dist"] else b["name"],
                              "count_names": {a["plural"]: 1, b["plural"]: 1}, "k": len(out["closer"])})
    used = {frozenset((x["objects"][0]["name"], x["objects"][1]["name"])) for x in out["closer"]}
    far = [p for p in pairs if geom.centre_dist(p[0]["box3d"], p[1]["box3d"]) >= 0.3]
    far.sort(key=lambda p: frozenset((p[0]["name"], p[1]["name"])) in used)   # prefer pairs not used above
    for a, b in far[:per_task]:
        out["distance"].append({"objects": [_pub(a), _pub(b)],
                                "answer": round(geom.centre_dist(a["box3d"], b["box3d"]), 2),
                                "count_names": {a["plural"]: 1, b["plural"]: 1}, "k": len(out["distance"])})
    tall = [o for o in uniq if 0.1 <= o["box3d"][4] <= 2.5][:per_task]
    for o in tall:
        out["height"].append({"objects": [_pub(o)], "answer": o["box3d"][4], "count_names": {o["plural"]: 1},
                              "k": len(out["height"])})
    hn = {o["name"] for o in tall}
    for o in sorted(uniq, key=lambda o: o["name"] in hn)[:per_task]:   # prefer objects not asked about above
        out["depth"].append({"objects": [_pub(o)], "answer": round(geom.dist(o["box3d"]), 2),
                             "count_names": {o["plural"]: 1}, "k": len(out["depth"])})
    return {k: v for k, v in out.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--omni", required=True, help="dir with SUNRGBD_{train,test}.json")
    ap.add_argument("--sunzip", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev-images", type=int, default=600)
    ap.add_argument("--test-n", type=int, default=1400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-task", type=int, default=3, help="max questions per task per train image")
    ap.add_argument("--per-ground", type=int, default=2, help="max ground questions per train image")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    zf = zipfile.ZipFile(a.sunzip)
    members = set(zf.namelist())
    stats = {}
    for src in ("train", "test"):
        d = json.load(open(os.path.join(a.omni, f"SUNRGBD_{src}.json")))
        anns = collections.defaultdict(list)
        for x in d["annotations"]:
            anns[x["image_id"]].append(x)
        rng = random.Random(a.seed)
        imgs = sorted(d["images"], key=lambda im: im["id"])
        rng.shuffle(imgs)
        for im in imgs:   # Omni3D writes some paths with "//"
            im["file_path"] = re.sub("/+", "/", im["file_path"])
        imgs = [im for im in imgs if im["file_path"] in members]
        per_img = []
        for im in imgs:
            t = tasks_for(im, objects_of(im, anns[im["id"]]), rng, a.per_task, a.per_ground)
            if t:
                per_img.append((im, t))
        if src == "train":
            groups = {"dev": per_img[: a.dev_images], "train": per_img[a.dev_images:]}
        else:
            groups = {"test": per_img}
        for split, items in groups.items():
            cands = []
            for k, (im, t) in enumerate(items):
                names = list(t)
                if split != "train":   # eval: one question per image, tasks round-robin to stay balanced
                    pref = TASKS[k % len(TASKS)]
                    names = [pref if pref in t else rng.choice(names)]
                for task in names:
                    for q in (t[task] if split == "train" else t[task][:1]):
                        c = {"id": f"s3d_{split}_{im['id']}_{task}{q.pop('k')}", "split": split, "task": task,
                             "image_id": im["id"], "src_path": im["file_path"],
                             "image": os.path.join(a.images, split, f"{im['id']}.jpg"),
                             "width": im["width"], "height": im["height"], "K": im["K"], **q}
                        c["question"] = question(c)
                        cands.append(c)
            if split == "test":
                cands = cands[: a.test_n]
            os.makedirs(os.path.join(a.images, split), exist_ok=True)
            t0, nx = time.time(), 0
            for c in cands:
                if not jpeg_complete(c["image"]):
                    nx += 1
                    with zf.open(c["src_path"]) as f, open(c["image"] + ".tmp", "wb") as g:
                        g.write(f.read())
                    os.replace(c["image"] + ".tmp", c["image"])
                    if nx % 500 == 0:
                        print(f"  extracted {nx} ({time.time() - t0:.0f}s)", flush=True)
            with open(os.path.join(a.out, f"candidates_{split}.jsonl"), "w") as f:
                for c in cands:
                    f.write(json.dumps(c) + "\n")
            st = {"n": len(cands), "images": len({c["image_id"] for c in cands}),
                  "tasks": dict(collections.Counter(c["task"] for c in cands)),
                  "ground_n": dict(sorted(collections.Counter(c["answer"] for c in cands if c["task"] == "ground").items())),
                  "names": dict(collections.Counter(o["name"] for c in cands for o in c["objects"]).most_common(15))}
            stats[split] = st
            print(split, json.dumps(st), flush=True)
    json.dump(stats, open(os.path.join(a.out, "candidates_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
