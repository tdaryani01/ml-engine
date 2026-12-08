# DRAW_REPEAT_SET: every other Auto round redraws one of a fixed set.
# Run: PYTHONPATH=. .venv/bin/python -m pytest examples/closed_loop_draw/test_interactive_repeat.py
from __future__ import annotations

import numpy as np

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
