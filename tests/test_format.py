from twvp.format import (assistant_text, box_f1, count_response, norm_box, parse_boxed_answer, parse_boxes, parse_count,
                         parse_points, point_tag, ref_box, sort_boxes)


def test_norm_box_bounds():
    assert norm_box(0, 0, 640, 480, 640, 480) == [0, 0, 999, 999]
    assert norm_box(-5, -5, 700, 500, 640, 480) == [0, 0, 999, 999]
    assert norm_box(320, 240, 320, 240, 640, 480) == [500, 500, 500, 500]


def test_roundtrip_boxes_and_points():
    boxes = sort_boxes([[500, 10, 600, 90], [10, 20, 30, 40]])
    assert boxes[0] == [10, 20, 30, 40]
    t = assistant_text("Here: " + ref_box("chairs", boxes) + " and " + point_tag([[1, 2], [3, 4]]),
                       "There are 2 chairs in the image.")
    assert parse_boxes(t) == [("chairs", boxes)]
    assert parse_points(t) == [[[1, 2], [3, 4]]]
    assert parse_count(t) == 2
    assert t.startswith("<think>\n") and "\n</think>\n\nThere are 2" in t


def test_count_response_parses():
    for n in (0, 1, 2, 17, 30):
        for k in "abcdefgh":
            assert parse_count(count_response(n, "chair", "chairs", k)) == n
    assert parse_count("<think>\n1 + 2 = 3\n</think>\n\n\\boxed{4}") == 4
    assert parse_count("<think>\nthere are 3\n</think>\n\nI see seven chairs.") == 7
    assert parse_count("There are no chairs.") == 0
    assert parse_count("unclear") is None


def test_box_f1():
    gt = [[0, 0, 100, 100], [200, 200, 300, 300]]
    assert box_f1(gt, gt) == (1.0, 1.0, 1.0)
    p, r, f = box_f1([[0, 0, 100, 100]], gt)
    assert (p, r) == (1.0, 0.5)
    assert box_f1([], []) == (1.0, 1.0, 1.0)


def test_parse_count_sentence_final_period():
    from twvp.format import parse_count
    assert parse_count("<think>\nx\n</think>\n\nThe total number of trucks is 4.") == 4
    assert parse_count("<think>\nx\n</think>\n\n0.") == 0
    assert parse_count("<think>\nx\n</think>\n\nThere are 12 cars.") == 12
    assert parse_count("<think>\nx\n</think>\n\nAbout 4.5 per row, 9 in total") == 9
