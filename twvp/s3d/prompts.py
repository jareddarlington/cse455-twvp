"""Category names, student questions, final responses and teacher prompts for SUN RGB-D 3D boxes."""
from __future__ import annotations

import hashlib

# Omni3D SUN RGB-D category -> (singular, plural). Synonyms map to one name so "the X" is unambiguous.
# Left out: vague or part-like labels (stationery, electronics, board, books, clothes, rack, tissues,
# computer: tower or monitor?, machine: dishwasher/washer/copier).
NAMES = {
    "chair": ("chair", "chairs"), "table": ("table", "tables"), "pillow": ("pillow", "pillows"),
    "desk": ("desk", "desks"), "cabinet": ("cabinet", "cabinets"), "bed": ("bed", "beds"),
    "bin": ("trash bin", "trash bins"), "sofa": ("sofa", "sofas"), "lamp": ("lamp", "lamps"),
    "box": ("box", "boxes"), "counter": ("counter", "counters"), "shelves": ("shelf", "shelves"),
    "bottle": ("bottle", "bottles"), "sink": ("sink", "sinks"), "drawers": ("dresser", "dressers"),
    "dresser": ("dresser", "dressers"), "night stand": ("nightstand", "nightstands"),
    "bag": ("bag", "bags"), "bookcase": ("bookcase", "bookcases"), "painting": ("picture", "pictures"),
    "picture": ("picture", "pictures"), "keyboard": ("keyboard", "keyboards"), "toilet": ("toilet", "toilets"),
    "printer": ("printer", "printers"), "cup": ("cup", "cups"), "television": ("television", "televisions"),
    "monitor": ("monitor", "monitors"), "potted plant": ("potted plant", "potted plants"),
    "refrigerator": ("refrigerator", "refrigerators"), "door": ("door", "doors"), "towel": ("towel", "towels"),
    "mirror": ("mirror", "mirrors"), "laptop": ("laptop", "laptops"), "curtain": ("curtain", "curtains"),
    "microwave": ("microwave", "microwaves"), "stove": ("stove", "stoves"), "phone": ("phone", "phones"),
    "oven": ("oven", "ovens"), "bathtub": ("bathtub", "bathtubs"), "blinds": ("window blind", "window blinds"),
    "fan": ("fan", "fans"), "speaker": ("speaker", "speakers"), "toaster": ("toaster", "toasters"),
    "kitchen pan": ("pan", "pans"), "bowl": ("bowl", "bowls"), "plates": ("plate", "plates"),
    "vase": ("vase", "vases"), "shoes": ("shoe", "shoes"),
}

TASKS = ("ground", "closer", "distance", "height", "depth")


def _pick(key: str, options):
    return options[int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % len(options)]


QUESTIONS = {
    "ground": ["Find every {S} and give its 3D bounding box.",
               "Give the 3D bounding box of each {S} in this image.",
               "Locate all the {P} in 3D.",
               "Where are the {P} in 3D? Give a 3D box for each one.",
               "Detect the {P} in this image with 3D bounding boxes.",
               "Output 3D bounding boxes for all {P}."],
    "closer": ["Which is closer to the camera, the {A} or the {B}?",
               "Is the {A} or the {B} nearer to the camera?",
               "Which one is closer to the viewer: the {A} or the {B}?",
               "Between the {A} and the {B}, which is closer to the camera?",
               "Which is nearer to where the photo was taken from, the {A} or the {B}?"],
    "distance": ["How far apart are the {A} and the {B}?",
                 "What is the distance between the {A} and the {B}?",
                 "Roughly how many meters separate the {A} and the {B}?",
                 "How far is the {A} from the {B}?",
                 "Estimate the distance between the {A} and the {B} in meters."],
    "height": ["How tall is the {A}?",
               "What is the height of the {A}?",
               "Roughly how tall is the {A} in meters?",
               "Estimate the height of the {A}.",
               "How high is the {A}, top to bottom?"],
    "depth": ["How far is the {A} from the camera?",
              "What is the distance from the camera to the {A}?",
              "How far away is the {A}?",
              "Roughly how many meters from the camera is the {A}?",
              "Estimate how far the {A} is from the viewer."],
}


def question(c: dict) -> str:
    o = c["objects"]
    kw = {"P": c.get("plural", ""), "S": c.get("singular", ""), "A": o[0]["name"] if o else "", "B": o[1]["name"] if len(o) > 1 else ""}
    return _pick(c["id"], QUESTIONS[c["task"]]).format(**kw)


PLACEHOLDER = "[[BOXES]]"

COT_GROUND = """You are writing training data for a vision-language model that learns to locate objects in 3D by writing 3D bounding boxes inside its reasoning.

The image is a photo with every {plural} outlined and numbered 1 to {n}. These outlines are known to be correct and complete.

The model will be asked: "{question}"

Write the first two steps of the model's reasoning, as if it sees only the plain photo and finds the objects itself. Number them "1." and "2.", one paragraph each, no titles or headings:
1. What the question asks and what counts as a {singular} here (1-2 sentences).
2. 1-3 sentences on where they are in the room (left/right, near/far, against a wall, next to what), then one sentence containing the literal token {placeholder} exactly once, where the list of 3D boxes goes (e.g. "Their 3D boxes are {placeholder}.").

Rules:
- Never mention outlines, numbers drawn on the photo, annotations, or that anything was given or marked.
- Write no digits, numbers, measurements or coordinates; {placeholder} stands in for them.
- Stop after step 2.
- At most 110 words.

Output exactly this format:
REASONING:
<the two steps>"""

COT_PAIR = """You are writing training data for a vision-language model that learns to answer spatial questions by first locating the objects with 3D bounding boxes inside its reasoning.

The image is a photo with {legend}. These outlines are known to be correct.

The model will be asked: "{question}"

Write the first two steps of the model's reasoning, as if it sees only the plain photo and finds the objects itself. Number them "1." and "2.", one paragraph each, no titles or headings:
1. What the question asks and which object(s) it needs (1-2 sentences).
2. 1-3 sentences on where {them} in the room (left/right, near/far, against a wall, next to what), then one sentence containing the literal token {placeholder} exactly once, where the 3D boxes go (e.g. "{boxes_example}").

Rules:
- Never mention outlines, colours of outlines, numbers drawn on the photo, or that anything was given or marked.
- Write no digits, numbers, measurements or coordinates, and do not answer the question yet.
- Stop after step 2.
- At most 110 words.

Output exactly this format:
REASONING:
<the two steps>"""

BLIND_COUNT = """How many {plural} are in this image? Count every one you can see, including partly visible ones.
Answer with a single integer and nothing else."""


def f1(v: float) -> str:
    return f"{v:.1f}"


def f2(v: float) -> str:
    return f"{v:.2f}"
