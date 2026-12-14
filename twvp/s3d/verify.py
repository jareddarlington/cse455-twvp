"""Rule checks on teacher output; builds the assistant text with the exact GT 3D boxes and a computed step 3."""
from __future__ import annotations

import re

from twvp.format import NUM_WORDS, assistant_text, parse_boxes3d, ref_box3d
from twvp.s3d import geom
from twvp.s3d.prompts import PLACEHOLDER, _pick

_INT = re.compile(r"-?\d+")
_REASONING = re.compile(r"^\s*\**REASONING\**\s*:\s*\n?(.*)\Z", re.I | re.M | re.S)
BANNED = re.compile(
    r"outlin|numbered|annotat|\bmarked\b|highlight|\blabel|\bprovided\b|\bgiven\b|ground[ -]?truth|known to"
    r"|\bbox(es)? (is|are) (drawn|shown)|\bcolou?red (box|frame)|\bred (box|frame|rectangle)|\bgreen (box|frame|rectangle)",
    re.I)
COMPARE = re.compile(r"\b(closer|closest|nearer|nearest)\b", re.I)   # in step 2 only; step 1 restates the question


def count_tolerance(n: int) -> int:
    return 0 if n <= 5 else max(1, round(0.1 * n))


def check_counts(c: dict, blind: dict) -> tuple[bool, str]:
    """One-sided: drop only when the teacher counts MORE of a named category than are annotated
    (unannotated instances -> 'the lamp' is ambiguous, or a ground answer misses objects)."""
    from twvp.s3d.teacher import count_key
    for plural, n in c["count_names"].items():
        raw = blind.get(count_key(c, plural))
        if raw is None:
            return False, "no_blind_count"
        m = _INT.search(raw)
        if not m:
            return False, "blind_unparsed"
        if int(m.group(0)) - n > count_tolerance(n):
            return False, "blind_more"
    return True, "ok"


def grounding(c: dict) -> str:
    o = c["objects"]
    if c["task"] == "ground":
        return ref_box3d(c["singular"] if len(o) == 1 else c["plural"], [x["box3d"] for x in o])
    return " and ".join(ref_box3d(x["name"], [x["box3d"]]) for x in o)


def _m(v: float) -> str:
    s = f"{v:.2f}"
    return "0.00" if s == "-0.00" else s


def _sq(v: float) -> str:
    s = _m(v)
    return f"({s})²" if s.startswith("-") else f"{s}²"


def step3_and_final(c: dict) -> tuple[str, str]:
    o, key = c["objects"], c["id"]
    if c["task"] == "ground":
        n, P = len(o), c["plural"]
        word = NUM_WORDS[n] if n < len(NUM_WORDS) else str(n)
        label = c["singular"] if n == 1 else P
        if n == 1:
            s3 = _pick(key + "s3", [f"3. There is just one {label}, with its 3D box above.",
                                    f"3. I found one {label} and located it in 3D.",
                                    f"3. One {label}, located in 3D."])
            lead = _pick(key, [f"Here is the {label}:", f"I found one {label}:", f"3D box for the {label}:"])
        else:
            s3 = _pick(key + "s3", [f"3. That is {word} {label} in total, each with its 3D box above.",
                                    f"3. I found {word} {label}; every one has a 3D box.",
                                    f"3. {word.capitalize()} {label}, all located in 3D."])
            lead = _pick(key, [f"Here are the {n} {label}:", f"I found {n} {label}:", f"3D boxes for the {n} {label}:"])
        return s3, f"{lead} {grounding(c)}"
    A = o[0]["name"]
    if c["task"] == "closer":
        B = o[1]["name"]
        da, db = geom.dist(o[0]["box3d"]), geom.dist(o[1]["box3d"])
        win = A if da < db else B
        s3 = (f"3. The {A}'s centre is about {_m(da)} m from the camera and the {B}'s "
              f"is about {_m(db)} m, so the {win} is closer.")
        fin = _pick(key, [f"The {win} is closer to the camera.", f"The {win} is nearer.",
                          f"The {win} is closer."])
        return s3, fin
    if c["task"] == "distance":
        B = o[1]["name"]
        a, b = o[0]["box3d"], o[1]["box3d"]
        dx, dy, dz = (abs(a[i] - b[i]) for i in range(3))
        D = geom.centre_dist(a, b)
        s3 = (f"3. Between the two centres, Δx = {_m(dx)} m, Δy = {_m(dy)} m and "
              f"Δz = {_m(dz)} m, so the distance is √({_sq(dx)} + {_sq(dy)} + {_sq(dz)}) ≈ {_m(D)} m.")
        fin = _pick(key, [f"The {A} and the {B} are about {_m(D)} m apart.",
                          f"They are roughly {_m(D)} m apart.",
                          f"The distance between them is about {_m(D)} m."])
        return s3, fin
    if c["task"] == "depth":
        x, y, z = o[0]["box3d"][:3]
        D = geom.dist(o[0]["box3d"])
        s3 = (f"3. The centre is at x = {_m(x)}, y = {_m(y)}, z = {_m(z)} m, so its distance "
              f"from the camera is √({_sq(x)} + {_sq(y)} + {_sq(z)}) ≈ {_m(D)} m.")
        fin = _pick(key, [f"The {A} is about {_m(D)} m from the camera.", f"It is roughly {_m(D)} m away.",
                          f"The {A} is about {_m(D)} m away from the camera."])
        return s3, fin
    h = o[0]["box3d"][4]
    s3 = f"3. The box's vertical size is {_m(h)} m, so that is the {A}'s height."
    fin = _pick(key, [f"The {A} is about {_m(h)} m tall.", f"It is roughly {_m(h)} m tall.",
                      f"The {A}'s height is about {_m(h)} m."])
    return s3, fin


_TITLE = re.compile(r"^(?:\*\*[^*\n]{1,60}\*\*[:.]?|[A-Z]\w*(?: \w+){0,3}:)\s+")


_INTENT = re.compile(r"\b(question|asks?|need|requir|to (answer|do this|find|determine|estimate)|must|first)\b", re.I)


def _split_intent(p: str):
    """One paragraph -> [intent, locate]: leading sentences about the question vs the rest."""
    sents = [x for x in re.split(r"(?<=[.!?])\s+(?=[A-Z])", p.strip()) if x]
    k = 0
    while k < len(sents) - 1 and _INTENT.search(sents[k]) and PLACEHOLDER not in sents[k]:
        k += 1
    if k == 0 or k == len(sents):
        return None
    return [" ".join(sents[:k]), " ".join(sents[k:])]


def normalize_steps(r: str) -> str:
    """Teacher often drops the numbering or adds a title ("**Locate them:**", "Locate them:").
    Number two plain paragraphs/lines as 1./2. and strip leading titles, matching the O365 traces."""
    lines = [l.strip() for l in r.split("\n") if l.strip()]
    if lines and not re.match(r"^1\.\s", lines[0]):
        paras = [p.strip().replace("\n", " ") for p in re.split(r"\n\s*\n", r) if p.strip()]
        steps = paras if len(paras) == 2 else lines if len(lines) == 2 else None
        if steps is None and len(lines) == 1:
            steps = _split_intent(lines[0])
        if steps:
            lines = [f"{i}. {x}" for i, x in enumerate(steps, 1)]
    out = []
    for l in lines:
        mm = re.match(r"^(\d\.)\s+(.*)$", l)
        if mm:
            body = _TITLE.sub("", mm.group(2), count=1)
            l = f"{mm.group(1)} {body[:1].upper()}{body[1:]}"
        out.append(l)
    return "\n".join(out)


def check_cot(c: dict, raw: str) -> tuple[bool, str, str | None]:
    m = _REASONING.search(raw)
    r = normalize_steps((m.group(1) if m else raw).strip())
    if not re.match(r"^\s*1\.\s", r) or not re.search(r"^\s*2\.\s", r, re.M):
        return False, "steps", None
    if re.search(r"^\s*3\.\s", r, re.M):
        return False, "extra_step", None
    words = len(r.split())
    if not 15 <= words <= 150:
        return False, f"length={words}", None
    if BANNED.search(r):
        return False, f"banned:{BANNED.search(r).group(0).lower()}", None
    k = r.count(PLACEHOLDER)
    if k != 1:
        return False, f"placeholders={k}", None
    body = re.sub(r"^\s*[12]\.\s", "", r, flags=re.M).replace(PLACEHOLDER, "")
    body = re.sub(r"\b[23]-?D\b", "", body)   # "3D" is a word, not a number
    if re.search(r"\d", body) or "<box" in body or "<ref>" in body:
        return False, "numbers", None
    step2 = r[r.find("\n2."):] if "\n2." in r else r
    if c["task"] == "closer" and COMPARE.search(step2.replace(PLACEHOLDER, "")):
        return False, "answers_early", None
    s3, fin = step3_and_final(c)
    if len(c["objects"]) == 1:
        r = re.sub(r"\bTheir 3D boxes are " + re.escape(PLACEHOLDER), "Its 3D box is " + PLACEHOLDER, r)
        r = re.sub(r"\btheir 3D boxes are " + re.escape(PLACEHOLDER), "its 3D box is " + PLACEHOLDER, r)
    thinking = r.replace(PLACEHOLDER, grounding(c)) + "\n" + s3
    text = assistant_text(thinking, fin)
    got = [b for _, bs in parse_boxes3d(text.split("</think>")[0]) for b in bs]
    if got != [x["box3d"] for x in c["objects"]]:
        return False, "roundtrip_mismatch", None
    return True, "ok", text
