# DRAW_REPEAT_SET: every other Auto round redraws one of a fixed set.
# Run: PYTHONPATH=. .venv/bin/python -m pytest examples/closed_loop_draw/test_interactive_repeat.py
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from examples.closed_loop_draw.interactive import DrawInteractiveApp


def _targets(n_rounds: int) -> list[bytes]:
    app = object.__new__(DrawInteractiveApp)
    app.H, app.W, app.C = 28, 28, 1
    return [app._auto_target(i).tobytes() for i in range(1, n_rounds + 1)]


def test_unset_every_round_is_new(monkeypatch):
    monkeypatch.delenv("DRAW_REPEAT_SET", raising=False)
    assert len(set(_targets(40))) == 40


def test_even_rounds_cycle_a_fixed_set_and_odd_rounds_are_new(monkeypatch):
    monkeypatch.setenv("DRAW_REPEAT_SET", "10")
    a, b = _targets(60), _targets(60)
    even, odd = a[1::2], a[0::2]
    assert even[:10] == even[10:20] == even[20:30] and len(set(even)) == 10      # visits 1, 2, 3
    assert len(set(odd)) == 30 and not set(odd) & set(even)
    assert even == b[1::2] and np.any(np.frombuffer(even[0], np.float32))      # the same set in another window


def test_a_control_run_follows_another_windows_drawings(monkeypatch, tmp_path):
    (tmp_path / "drawings").mkdir()
    for i in (1, 2):
        np.save(tmp_path / "drawings" / f"mine_{i}.npy", np.full((1, 1, 28, 28), i, np.float32))
    (tmp_path / "trace.jsonl").write_text('{"round_no": 1, "drawing": "mine_1"}\n{"fresh_result_for": 1}\n{"round_no": 2, "drawing": "mine_2"}\n{"round_no": 3, "dra')
    monkeypatch.setenv("DRAW_DRAWINGS_FROM", str(tmp_path))
    app = object.__new__(DrawInteractiveApp)
    assert [float(app._auto_target(i).mean()) for i in (1, 2)] == [1.0, 2.0]
    with pytest.raises(RuntimeError, match="no finished round 3"):
        app._auto_target(3)


def _listed(monkeypatch, tmp_path, round_no=None, **env):
    (tmp_path / "seeds").write_text("\n".join(str(1000 + k) for k in range(1, 201)))
    monkeypatch.setenv("DRAW_PICTURE_SEEDS", str(tmp_path / "seeds"))
    for k, v in env.items():
        monkeypatch.setenv(f"DRAW_PICTURE_SEEDS_{k}", str(v))
    app = object.__new__(DrawInteractiveApp)
    app.H, app.W, app.C = 28, 28, 1
    demo = SimpleNamespace(arm=SimpleNamespace(round_no=round_no))
    app._brain_demo, app._brain_log = lambda: demo, lambda s: None
    return app, demo


def test_picture_list_with_an_anchor_takes_the_line_from_the_saved_round_number(monkeypatch, tmp_path):
    app, demo = _listed(monkeypatch, tmp_path, round_no=849, ANCHOR=823)
    assert app._auto_target(1).tobytes() == app._random_target(1027).tobytes() and demo.list_line == 27
    assert app._auto_target(5).tobytes() == app._random_target(1027).tobytes()      # a stopped round: same number, same line


@pytest.mark.parametrize("round_no, env, says", [(None, {"SKIP": -5}, "no list line -4"), (800, {"ANCHOR": 823}, "no list line -22"), (1100, {"ANCHOR": 823}, "no picture for list line 278"), (850, {"ANCHOR": 823, "SKIP": 17}, "does not fit")])
def test_picture_list_stops_on_a_line_it_cannot_use(monkeypatch, tmp_path, round_no, env, says):
    app, _ = _listed(monkeypatch, tmp_path, round_no, **env)
    with pytest.raises(RuntimeError, match=says):
        app._auto_target(1)
