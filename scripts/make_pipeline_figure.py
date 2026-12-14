import json, re, sys, textwrap
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, '/gscratch/krishna/jaredwd/cse455-twvp')
from twvp.viz import draw_boxes
from twvp.format import parse_boxes

OUT = sys.argv[1]; PILOT = sys.argv[2]; TRAIN = sys.argv[3] if len(sys.argv) > 3 else None
SURF, INK, INK2, MUTED, RULE = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8984', '#e4e3df'
PH = {'data': '#2a78d6', 'teacher': '#eb6834', 'verify': '#1baf7a'}
F = '/usr/share/fonts/dejavu/'
def font(sz, w=''):
    name = {'': 'DejaVuSans.ttf', 'b': 'DejaVuSans-Bold.ttf', 'm': 'DejaVuSansMono.ttf', 'mb': 'DejaVuSansMono-Bold.ttf'}[w]
    return ImageFont.truetype(F + name, sz)

W, H = 2400, 1640
im = Image.new('RGB', (W, H), SURF); d = ImageDraw.Draw(im)

def text_block(x, y, lines, f, fill=INK, lh=None, maxw=None):
    lh = lh or int(f.size * 1.38)
    for ln in lines:
        if maxw:
            for sub in wrap(ln, f, maxw):
                d.text((x, y), sub, font=f, fill=fill); y += lh
        else:
            d.text((x, y), ln, font=f, fill=fill); y += lh
    return y

def wrap(s, f, maxw):
    words, out, cur = s.split(' '), [], ''
    for w_ in words:
        t = (cur + ' ' + w_).strip()
        if d.textlength(t, font=f) <= maxw: cur = t
        else: out.append(cur); cur = w_
    out.append(cur); return out

# title
d.text((40, 30), 'Objects365  →  counting SFT data with visual primitives', font=font(44, 'b'), fill=INK)
d.text((40, 90), 'CSE 455 Group 2 · SFT-stage reimplementation of Thinking with Visual Primitives (DeepSeek) · student Qwen3.5-4B, teacher Qwen3.5-27B', font=font(22), fill=INK2)

cards = [
 ('data', '1', 'Download subset', ['Objects365 v2, official host', 'train: patches 0–1', 'val: v2 patches 16–18', 'JPEG integrity check drops 491 images truncated by failed writes'],
  ['69,026 train images', '5,386 val images', '1.35M + 80k boxes']),
 ('data', '2', 'Filter pairs', ['one candidate per (image, category)', 'drop if any box is crowd (93.6k), tiny <0.04% area or <10 px (68.2k), a depiction or reflection, or >30 instances', 'drop vague / uncountable categories (31.4k): "Other *", rice, carpet…', 'fix raw names: Moniter → monitor'],
  ['306k eligible train pairs', '22.8k eligible val pairs']),
 ('data', '3', 'Balance & split', ['1 sample per image', '≤150 per category', 'count bins filled round-robin', '10% negatives: an absent category that often co-occurs with the scene → answer 0', 'dev = held-out train images'],
  ['train 18,000', 'dev 650 · test 1,300', '266 / 220 categories']),
 ('teacher', '4', 'Blind count', ['teacher sees the image only: no boxes, no answer', '"How many {objects}?" → one integer', 'drop only if it counts MORE than GT (beyond ±10% for N > 5)', 'catches under-annotated images; teacher undercounts are kept'],
  ['train 15,532 / 18,000 pass', 'test 1,115 / 1,300 pass']),
 ('teacher', '5', 'Write / audit', ['train: photo + numbered GT overlay → 3-step reasoning', 'intent → batch grounding with a [[BOXES]] placeholder → tally', 'dev/test: audit only (missing / wrong boxes?)', 'vLLM (eager), 1 GPU'],
  ['15,532 traces', '1\u00d7A100, ~4.7 GPU-h total']),
 ('verify', '6', 'Verify & assemble', ['flags clean · exactly one placeholder', 'no stray coordinates or leaked hints', 'a+b=c sums correct · final total = N', 'substitute exact GT boxes (0–999), sorted left→right', 'parse round-trip must equal GT'],
  ['train 14,683 · dev 466', 'test 952 · 261 categories']),
]
x0, y0, gap = 40, 150, 34
cw = (W - 2 * x0 - 5 * gap) // 6; chh = 560
fb, fs, fr = font(27, 'b'), font(19), font(20, 'b')
for k, (ph, n, title, body, res) in enumerate(cards):
    x = x0 + k * (cw + gap); c = PH[ph]
    d.rounded_rectangle([x, y0, x + cw, y0 + chh], 14, fill='white', outline=RULE, width=2)
    d.rounded_rectangle([x, y0, x + cw, y0 + 10], 5, fill=c)
    d.ellipse([x + 20, y0 + 30, x + 62, y0 + 72], fill=c)
    d.text((x + 41, y0 + 51), n, font=font(24, 'b'), fill='white', anchor='mm')
    d.text((x + 76, y0 + 36), title, font=fb, fill=INK)
    yy = y0 + 96
    for ln in body:
        sub = wrap(ln, fs, cw - 56)
        d.text((x + 22, yy), '•', font=fs, fill=MUTED)
        for s_ in sub:
            d.text((x + 42, yy), s_, font=fs, fill=INK2); yy += 26
        yy += 6
    ry = y0 + chh - 26 - 30 * len(res)
    d.line([x + 22, ry - 16, x + cw - 22, ry - 16], fill=RULE, width=2)
    for r_ in res:
        d.text((x + 22, ry), r_, font=fr if not r_.startswith('<') else font(18, 'mb'), fill=INK); ry += 30
    if k < 5:
        ax = x + cw + 5; ay = y0 + chh // 2
        d.line([ax, ay, ax + gap - 12, ay], fill=MUTED, width=4)
        d.polygon([(ax + gap - 10, ay), (ax + gap - 22, ay - 9), (ax + gap - 22, ay + 9)], fill=MUTED)
# phase labels under cards
py = y0 + chh + 14
for (ph, lab, a, b) in [('data', 'CPU: candidate selection (stdlib only)', 0, 2), ('teacher', 'GPU: Qwen3.5-27B teacher, one process', 3, 4), ('verify', 'CPU: rule verifier', 5, 5)]:
    xa = x0 + a * (cw + gap); xb = x0 + b * (cw + gap) + cw
    d.rounded_rectangle([xa, py, xb, py + 8], 4, fill=PH[ph])
    d.text((xa, py + 16), lab, font=font(19, 'b'), fill=INK2)

# bottom panels
by = py + 70; bh = H - by - 70
# panel A: count distribution of train candidates
pa = [40, by, 760, by + bh]
d.text((pa[0], by), 'Train candidates by GT count', font=font(26, 'b'), fill=INK)
d.text((pa[0], by + 36), '18,000 samples, before the teacher gates', font=font(19), fill=INK2)
bins = [('0', 1800), ('1', 5004), ('2–3', 5004), ('4–6', 3689), ('7–10', 1721), ('11–20', 704), ('21–30', 78)]
cx0, cy1, cx1, cy0 = pa[0] + 70, pa[3] - 60, pa[2] - 10, by + 110
mx = 6000
for t in [0, 2000, 4000, 6000]:
    yy = cy1 - (cy1 - cy0) * t / mx
    d.line([cx0, yy, cx1, yy], fill=RULE, width=1)
    d.text((cx0 - 10, yy), f'{t:,}', font=font(17), fill=MUTED, anchor='rm')
bw = (cx1 - cx0) / len(bins)
for i, (lab, v) in enumerate(bins):
    bx0 = cx0 + i * bw + 10; bx1 = cx0 + (i + 1) * bw - 10
    top = cy1 - (cy1 - cy0) * v / mx
    col = PH['data'] if lab != '0' else '#8fb6e8'
    d.rounded_rectangle([bx0, top, bx1, cy1], 4, fill=col)
    d.rectangle([bx0, cy1 - 4, bx1, cy1], fill=col)
    d.text(((bx0 + bx1) / 2, top - 8), f'{v:,}', font=font(17, 'b'), fill=INK, anchor='mb')
    d.text(((bx0 + bx1) / 2, cy1 + 12), lab, font=font(18), fill=INK2, anchor='mt')
d.line([cx0, cy1, cx1, cy1], fill=INK2, width=2)
d.text(((cx0 + cx1) / 2, cy1 + 40), 'objects of the asked category per image (0 = negative)', font=font(17), fill=MUTED, anchor='mt')

# panel B + C: example pilot sample
ok = json.load(open(PILOT)); r = next(x for x in ok if x['count'] == 27)
r['q'] = f"How many {r['plural']} ...?"
if TRAIN:  # show the sample exactly as it ships (current question + answer format)
    for l in open(TRAIN):
        if f'"{r["id"]}"' in l:
            t = json.loads(l); r['text'] = t['messages'][1]['content']; r['q'] = t['messages'][0]['content'][1]['text']
            break
pb = [800, by, 1500, by + bh]
d.text((pb[0], by), 'Example: input + exact GT boxes', font=font(26, 'b'), fill=INK)
d.text((pb[0], by + 36), f'"{r["q"]}"  GT = {r["count"]}', font=font(19), fill=INK2)
boxes = [b for _, bs in parse_boxes(r['text']) for b in bs]
th = draw_boxes(Image.open(r['image']), boxes, numbered=False, width=3)
avail_w, avail_h = pb[2] - pb[0], bh - 90
s = min(avail_w / th.width, avail_h / th.height); th = th.resize((round(th.width * s), round(th.height * s)))
im.paste(th, (pb[0], by + 80))

pc = [1540, by, 2360, by + bh]
d.text((pc[0], by), 'Example: assistant target the student learns', font=font(26, 'b'), fill=INK)
d.text((pc[0], by + 36), 'teacher prose + exact GT coordinates substituted by code', font=font(19), fill=INK2)
t = r['text']
m = re.search(r'<box>(\[\[.*?\]\])</box>', t); arr = json.loads(m.group(1))
short = json.dumps(arr[:3], separators=(',', ':'))[:-1] + ', … ' + f'({len(arr)} boxes)]'
t = t.replace(m.group(1), short)
fm = font(17, 'm'); yy = by + 100
lines = []
for para in t.split('\n'):
    lines += wrap(para, fm, pc[2] - pc[0] - 40) if para else ['']
d.rounded_rectangle([pc[0], by + 80, pc[2], by + 100 + 25 * len(lines) + 16], 12, fill='#f3f2ef', outline=RULE, width=2)
after = False
for para in t.split('\n'):
    after = after or para.startswith('</think>')
    for ln in wrap(para, fm, pc[2] - pc[0] - 40) if para else ['']:
        hl = ln.startswith('<think>') or ln.startswith('</think>') or after
        d.text((pc[0] + 20, yy), ln, font=font(17, 'mb') if hl else fm, fill=INK if hl else INK2); yy += 25
    if yy > pc[3] - 30: break

d.text((40, H - 44), 'Coordinates are integers 0–999 normalized by image size. Shared format with Pixmo-Points: docs/FORMAT.md. Built 2026-11-03 with a one-sided blind-count gate (drop only when the teacher counts more than GT).', font=font(18), fill=MUTED)
im.save(OUT, quality=92)
print(im.size)
