import json

from examples.closed_loop_draw import sketches as K


def test_a_sketch_becomes_fourteen_strokes_and_an_unknown_name_gives_none(tmp_path):
    square = [[[0, 255, 255, 0, 0], [0, 0, 255, 255, 0]]]
    (tmp_path / "box.ndjson").write_text(json.dumps({"recognized": True, "drawing": square}) + "\n")
    tok = K.find(tmp_path, "box").reshape(14, 5)
    assert (tok[:, 4] > 0).sum() >= 4 and abs(tok[:, :4]).max() <= 1
    assert K.find(tmp_path, "cloud") is None and K.find(tmp_path, "../box") is None and K.find(None, "box") is None
