import numpy as np

from twvp.format import parse_boxes3d, ref_box3d
from twvp.s3d import geom
from twvp.s3d.verify import check_cot, step3_and_final


def test_euler_roundtrip():
    for r, p, y in [(0, 20, 35), (-4, 12, -89), (3, 28, 0)]:
        assert np.allclose(geom.euler(geom.rot(r, p, y)), (r, p, y), atol=1e-6)


def test_yaw_canonical():
    r, p, y = geom.euler(geom.rot(2, 15, 120))
    assert -90 <= y < 90 and abs(y - (-60)) < 1e-6


def test_box3d_roundtrip():
    b = [0.57, -0.15, 3.0, 1.21, 0.75, 3.04, 0, 20, -12]
    assert parse_boxes3d(ref_box3d("table", [b])) == [("table", [b])]


def _cand(task):
    o = [{"name": "lamp", "plural": "lamps", "box3d": [0.5, -0.2, 2.0, 0.3, 0.6, 0.3, 0, 20, 10], "bbox2d": [1, 1, 5, 5]},
         {"name": "sofa", "plural": "sofas", "box3d": [-0.4, 0.3, 3.1, 2.0, 0.8, 0.9, 0, 20, -5], "bbox2d": [1, 1, 5, 5]}]
    return {"id": f"x_{task}", "task": task, "objects": o if task != "height" else o[:1],
            "answer": "lamp", "singular": "lamp", "plural": "lamps"}


def test_cot_ok_and_rejects():
    raw = ("REASONING:\n1. **Goal:** The question compares how far two objects are from the camera.\n"
           "2. **Locate:** The lamp stands on the right beside the window and the sofa sits along the back wall. "
           "Their 3D boxes are [[BOXES]].")
    ok, why, text = check_cot(_cand("closer"), raw)
    assert ok, why
    assert "the lamp is closer" in text and text.endswith(".")
    assert not check_cot(_cand("closer"), raw.replace("back wall", "back wall, closer to us"))[0]
    # restating the question in step 1 is fine; "farther back" is description, not an answer
    assert check_cot(_cand("closer"), raw.replace("compares how far", "asks which is closer:"))[0]
    assert check_cot(_cand("closer"), raw.replace("back wall", "back wall, farther back"))[0]
    # one paragraph, no numbering -> split into intent + locate
    one = ("REASONING:\nThe question asks how far apart the two objects are. "
           "The lamp stands on the right beside the window and the sofa sits along the back wall. "
           "Their 3D boxes are [[BOXES]].")
    ok, why, text = check_cot(_cand("distance"), one)
    assert ok, why
    assert "\n1. The question" in text and "\n2. The lamp" in text
    assert not check_cot(_cand("closer"), raw.replace("window", "window 2 m away"))[0]
    assert not check_cot(_cand("closer"), raw + " The outline shows it.")[0]
    assert not check_cot(_cand("distance"), raw.replace("[[BOXES]]", "here"))[0]
    assert check_cot(_cand("distance"), raw)[0]


def test_distance_math():
    s3, fin = step3_and_final(_cand("distance"))
    assert "≈ 1.51 m" in s3, s3
