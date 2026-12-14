from twvp.format import parse_boxes
from twvp.o365.verify import check_audit, check_cot

CAND = {"id": "x", "count": 3, "singular": "chair", "plural": "chairs",
        "boxes": [[10, 10, 50, 50], [100, 10, 150, 60], [400, 300, 480, 420]]}

GOOD = """MISSING: no
WRONG: no
REASONING:
1. **What is asked** The question asks for the number of chairs in the room, counting any seat with a back.
2. **Finding the chairs** Scanning the whole room, here they all are: [[BOXES]]. Two sit side by side near the top left, and one stands alone in the lower right.
3. **Tally** Two chairs at the top plus one at the bottom: 2 + 1 = 3. The total is 3."""


def test_good_passes_and_boxes_exact():
    ok, why, text = check_cot(CAND, GOOD)
    assert ok, why
    assert [b for _, bs in parse_boxes(text) for b in bs] == CAND["boxes"]
    assert text.split("</think>\n\n")[1] in {"There are 3 chairs in the image.", "I count 3 chairs.",
                                               "The image contains 3 chairs."}


def test_rejects():
    cases = {
        "missing=yes": GOOD.replace("MISSING: no", "MISSING: yes"),
        "wrong=yes": GOOD.replace("WRONG: no", "WRONG: yes"),
        "placeholders=0": GOOD.replace("[[BOXES]]", "them"),
        "bad_arithmetic": GOOD.replace("2 + 1 = 3", "2 + 2 = 3"),
        "final_number=4": GOOD.replace("The total is 3.", "The total is 4."),
        "stray_coords": GOOD.replace("near the top left", "near [10, 20]"),
    }
    for want, raw in cases.items():
        ok, why, _ = check_cot(CAND, raw)
        assert not ok and why.startswith(want.split("=")[0]), (want, why)
    ok, why, _ = check_cot(CAND, GOOD.replace("Scanning", "Looking at image 2,"))
    assert not ok and why.startswith("banned")


def test_negative_and_audit():
    neg = dict(CAND, count=0, boxes=[])
    raw = """MISSING: no
REASONING:
1. **Goal** Count the chairs, meaning seats with a back for one person.
2. **Scan** The left side shows a sofa and a lamp, the center a rug and a coffee table, and the right a bookshelf. The sofa is not a chair.
3. **Conclusion** I find no chairs anywhere, so the total is 0."""
    ok, why, text = check_cot(neg, raw)
    assert ok, why
    assert "no chairs" in text.split("</think>")[1].lower()
    assert check_audit(CAND, "MISSING: no\nWRONG: no") == (True, "ok")
    assert check_audit(CAND, "MISSING: no\nWRONG: yes")[0] is False


def test_blind_count_gate():
    from twvp.o365.verify import check_blind_count
    c3, c20 = dict(CAND), dict(CAND, count=20)
    assert check_blind_count(c3, "3") == (True, "ok")
    assert check_blind_count(c3, "4")[1] == "blind_more"
    assert check_blind_count(c20, "22")[0] and not check_blind_count(c20, "23")[0]
    assert check_blind_count(c3, "1")[0] and check_blind_count(c20, "5")[0]  # undercounts kept
    assert check_blind_count(dict(CAND, count=0), "0")[0]
    assert check_blind_count(c3, "many")[1] == "blind_unparsed"
