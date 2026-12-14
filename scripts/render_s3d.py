"""Render SUN RGB-D 3D-box samples: photo with projected GT boxes + question + assistant text.

  python scripts/render_s3d.py DATA.jsonl OUT_DIR [--ids a,b] [--n 4] [--no-text]
"""
import argparse, json, os, textwrap
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from twvp.s3d import geom

COL = [(230, 80, 60), (40, 150, 230), (60, 190, 90), (240, 170, 30), (170, 90, 220), (20, 190, 190)]
EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def font(sz):
    for p in ("/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def draw_boxes(im, K, boxes, w=3):
    d = ImageDraw.Draw(im)
    for i, b in enumerate(boxes):
        c = geom.corners(b)
        if (c[:, 2] <= 0.05).any():
            continue
        uv = geom.project(K, c)
        col = COL[i % len(COL)]
        for a, e in EDGES:
            d.line([tuple(uv[a]), tuple(uv[e])], fill=col, width=w)
        # front face (+z of object frame is k=1 corners 1,3,5,7) - mark bottom-front edge thicker
    return im


def render(r, out, text=True):
    im = Image.open(r["image"]).convert("RGB")
    draw_boxes(im, r["K"], r["gt_boxes3d"])
    if not text:
        im.save(out, quality=90); return
    W = max(im.width, 900)
    q = [m for m in r["messages"] if m["role"] == "user"][0]["content"]
    q = q if isinstance(q, str) else " ".join(x.get("text", "") for x in q if isinstance(x, dict))
    a = r["messages"][-1]["content"]
    f, fb = font(15), font(17)
    lines = ["Q: " + q.replace("<image>", "").strip(), ""]
    for para in a.split("\n"):
        lines += textwrap.wrap(para, width=int(W / 8.2)) or [""]
    H = im.height + 20 + 22 * len(lines) + 20
    can = Image.new("RGB", (W, H), "white")
    can.paste(im, ((W - im.width) // 2, 0))
    d = ImageDraw.Draw(can)
    y = im.height + 15
    for i, l in enumerate(lines):
        d.text((15, y), l, fill=(0, 0, 0) if i else (20, 60, 160), font=fb if i == 0 else f)
        y += 22
    can.save(out, quality=90)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--ids", default=""); ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--no-text", action="store_true")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.data)]
    if a.ids:
        want = a.ids.split(","); rows = [r for r in rows if r["id"] in want]
    else:
        rows = rows[: a.n]
    os.makedirs(a.out, exist_ok=True)
    for r in rows:
        p = os.path.join(a.out, r["id"] + ".jpg"); render(r, p, not a.no_text); print(p)
