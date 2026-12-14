"""Draw normalized boxes/points on an image for review."""
from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from twvp.format import COORD_MAX, denorm_box

COLORS = ["#ff3b30", "#34c759", "#007aff", "#ff9500", "#af52de", "#00c7be", "#ffcc00", "#ff2d55"]


def draw_boxes(img: Image.Image, boxes, numbered: bool = True, width: int | None = None) -> Image.Image:
    img = img.convert("RGB").copy()
    W, H = img.size
    d = ImageDraw.Draw(img)
    lw = width or max(2, round(min(W, H) / 250))
    try:
        font = ImageFont.load_default(size=max(12, round(min(W, H) / 40)))
    except TypeError:
        font = ImageFont.load_default()
    for k, b in enumerate(boxes):
        x1, y1, x2, y2 = denorm_box(b, W, H)
        c = COLORS[k % len(COLORS)]
        d.rectangle([x1, y1, x2, y2], outline=c, width=lw)
        if numbered:
            t = str(k + 1)
            tb = d.textbbox((x1, y1), t, font=font)
            d.rectangle([tb[0] - 2, tb[1] - 2, tb[2] + 2, tb[3] + 2], fill=c)
            d.text((x1, y1), t, fill="white", font=font)
    return img


def draw_points(img: Image.Image, points, r: int | None = None) -> Image.Image:
    img = img.convert("RGB").copy()
    W, H = img.size
    d = ImageDraw.Draw(img)
    r = r or max(3, round(min(W, H) / 120))
    for k, (x, y) in enumerate(points):
        px, py = x / COORD_MAX * W, y / COORD_MAX * H
        d.ellipse([px - r, py - r, px + r, py + r], fill=COLORS[k % len(COLORS)], outline="white")
    return img
