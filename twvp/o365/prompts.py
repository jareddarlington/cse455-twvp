"""Question templates (student-facing) and teacher prompts for Objects365 counting."""
from __future__ import annotations

import hashlib

# Plain questions, no "think step by step": as in the paper, thinking is the model's default mode,
# so the student must not learn to reason only when a trigger phrase is present.
QUESTION_TEMPLATES = [
    "How many {plural} are in this image?",
    "How many {plural} are there?",
    "How many {plural} can you see?",
    "Count the {plural} in this image.",
    "Count the number of {plural} in the picture.",
    "What is the number of {plural} in this image?",
    "How many {plural} are visible?",
    "Can you count the {plural} here?",
    "Tell me how many {plural} appear in this photo.",
    "How many {plural} does this image contain?",
    "Count all the {plural} you can find.",
    "What is the total number of {plural} in the scene?",
]


def question(sample_id: str, plural: str) -> str:
    k = int(hashlib.md5(sample_id.encode()).hexdigest()[:8], 16) % len(QUESTION_TEMPLATES)
    return QUESTION_TEMPLATES[k].format(plural=plural)


PLACEHOLDER = "[[BOXES]]"

COT_POSITIVE = """You are writing training data for a vision-language model that learns to count by marking objects with bounding boxes inside its reasoning.

Image 1 is a photo. Image 2 is the same photo with every {plural} outlined and numbered 1 to {n}. These {n} outlines are known to be correct.

The model will be asked: "{question}"

First, two checks on Image 2:
- MISSING: is any {singular} clearly visible in the photo but NOT outlined? (yes/no)
- WRONG: does any outline fail to contain a {singular}? (yes/no)

Then write the model's reasoning as if it sees only Image 1 and finds the objects itself. Use exactly three numbered steps, each starting with a short bold title:
1. What the question asks and what counts as a {singular} here (1-3 sentences).
2. Locate all of them at once: one sentence containing the literal token {placeholder} exactly once, where the full list of boxes goes (e.g. "Here they all are: {placeholder}."). Then 1-3 sentences on where they are in the scene (left/right, rows, foreground/background, groups).
3. Tally them and state the total, {n}. If you split the tally into groups, write it as "a + b = {n}" and make sure it adds up.

Rules:
- Never mention Image 2, outlines, numbers drawn on the photo, annotations, or that the answer was given.
- Write no coordinates; {placeholder} stands in for them.
- The total must be exactly {n}.
- At most 170 words.

Output exactly this format:
MISSING: <yes|no>
WRONG: <yes|no>
REASONING:
<the three steps>"""

COT_NEGATIVE = """You are writing training data for a vision-language model that learns to count objects and to say zero when none are present.

The image is a photo that is known to contain NO {plural}.

The model will be asked: "{question}"

First, one check:
- MISSING: can you actually see any {singular} in the photo? (yes/no)

Then write the model's reasoning. Use exactly three numbered steps, each starting with a short bold title:
1. What the question asks and what counts as a {singular} (1-2 sentences).
2. Scan the scene region by region, naming what is actually there, including anything that could be mistaken for a {singular}, and finding none (2-4 sentences).
3. Conclude the total is 0.

Rules:
- Never say the answer was given or that the photo was checked beforehand.
- Write no coordinates.
- At most 150 words.

Output exactly this format:
MISSING: <yes|no>
REASONING:
<the three steps>"""

AUDIT_POSITIVE = """The image shows a photo with every {plural} outlined and numbered 1 to {n}.
- MISSING: is any {singular} clearly visible but NOT outlined? (yes/no)
- WRONG: does any outline fail to contain a {singular}? (yes/no)
Output exactly:
MISSING: <yes|no>
WRONG: <yes|no>"""

AUDIT_NEGATIVE = """Look at the photo.
- MISSING: can you see any {singular} in it? (yes/no)
Output exactly:
MISSING: <yes|no>"""

BLIND_COUNT = """How many {plural} are in this image? Count every one you can see, including partly visible ones.
Answer with a single integer and nothing else."""
