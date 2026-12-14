"""Rule-based checks on teacher outputs; builds the final assistant text with exact GT boxes."""
from __future__ import annotations

import re

from twvp.format import NUM_WORDS, assistant_text, count_response, parse_boxes, parse_count, ref_box
from twvp.o365.prompts import PLACEHOLDER

_FLAG = lambda name: re.compile(rf"^\s*\**{name}\**\s*:\s*\**\s*(yes|no)\b", re.I | re.M)
_MISSING, _WRONG = _FLAG("MISSING"), _FLAG("WRONG")
_REASONING = re.compile(r"^\s*\**REASONING\**\s*:\s*\n?(.*)\Z", re.I | re.M | re.S)

BANNED = re.compile(
    r"image\s*[12]\b|second image|first image|outlin|annotat|numbered|\bprovided\b|given (to me|answer)"
    r"|ground[ -]?truth|known to|was told|the answer is given|\bverified\b|bounding box(es)? (are|is) (shown|drawn)",
    re.I)
COORDS = re.compile(r"\[\s*\d+\s*,|\(\s*\d+\s*,\s*\d+\s*[,)]")
_NUM = re.compile(r"\b(\d+|" + "|".join(sorted(NUM_WORDS, key=len, reverse=True)) + r")\b", re.I)
_SUM = re.compile(r"((?:\d+\s*\+\s*)+\d+)\s*=\s*(\d+)")


def _to_int(tok: str) -> int:
    t = tok.lower()
    return int(t) if t.isdigit() else NUM_WORDS.index(t)


def parse_flags(raw: str) -> dict:
    out = {}
    for k, rx in (("missing", _MISSING), ("wrong", _WRONG)):
        m = rx.search(raw)
        out[k] = m.group(1).lower() if m else None
    m = _REASONING.search(raw)
    out["reasoning"] = m.group(1).strip() if m else None
    return out


def check_audit(cand: dict, raw: str) -> tuple[bool, str]:
    f = parse_flags(raw)
    if f["missing"] != "no":
        return False, f"missing={f['missing']}"
    if cand["count"] > 0 and f["wrong"] != "no":
        return False, f"wrong={f['wrong']}"
    return True, "ok"


def check_cot(cand: dict, raw: str) -> tuple[bool, str, str | None]:
    """-> (ok, reason, assistant_text). assistant_text has the exact GT boxes substituted."""
    n = cand["count"]
    ok, why = check_audit(cand, raw)
    if not ok:
        return False, why, None
    r = parse_flags(raw)["reasoning"]
    if not r:
        return False, "no_reasoning", None
    words = len(r.split())
    if not 30 <= words <= 260:
        return False, f"length={words}", None
    if BANNED.search(r):
        return False, f"banned:{BANNED.search(r).group(0).lower()}", None
    k = r.count(PLACEHOLDER)
    if k != (1 if n > 0 else 0):
        return False, f"placeholders={k}", None
    if "<box>" in r or "<ref>" in r or "<point>" in r or COORDS.search(r.replace(PLACEHOLDER, "")):
        return False, "stray_coords", None
    for terms, total in _SUM.findall(r):
        if sum(int(x) for x in terms.split("+")) != int(total):
            return False, "bad_arithmetic", None
    # The stated total: last number in the final step must equal n.
    tail = r[int(len(r) * 0.6):]
    nums = [_to_int(t) for t in _NUM.findall(tail)]
    if not nums or nums[-1] != n:
        return False, f"final_number={nums[-1] if nums else None}", None
    label = cand["singular"] if n == 1 else cand["plural"]
    thinking = r.replace(PLACEHOLDER, ref_box(label, cand["boxes"]))
    text = assistant_text(thinking, count_response(n, cand["singular"], cand["plural"], cand["id"]))
    if parse_count(text) != n:
        return False, "final_response_parse", None
    # Round-trip: boxes in the final text must be exactly the GT boxes.
    parsed = [b for _, bs in parse_boxes(text) for b in bs]
    if parsed != cand["boxes"]:
        return False, "roundtrip_mismatch", None
    return True, "ok", text


_INT = re.compile(r"-?\d+")


def count_tolerance(n: int) -> int:
    """Allowed |blind - gt|: exact up to 5, else 10% (at least 1)."""
    return 0 if n <= 5 else max(1, round(0.1 * n))


def check_blind_count(cand: dict, raw: str) -> tuple[bool, str]:
    """One-sided recall gate: the teacher counts without seeing boxes. Drop only when it sees MORE
    than GT (missing annotations). Teacher undercounts are the teacher's error (small / partly
    visible objects; GT was right in a random audit), so GT is trusted and the sample kept."""
    m = _INT.search(raw or "")
    if not m:
        return False, "blind_unparsed"
    t, n = int(m.group(0)), cand["count"]
    if t - n > count_tolerance(n):
        return False, "blind_more"
    return True, "ok"
