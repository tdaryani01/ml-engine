"""Words <-> the numbers a teacher answers with. This sits on the source's side of the plug, outside the system, which only ever handles numbers.

One character is two numbers, each one of 7 levels from -0.9 to 0.9 (0.3 apart), so 49 symbols; 70 numbers hold 35 characters. Reading back takes the nearest
level of each number: an output that lands between two is read as the nearer one, and nothing is refused."""
from __future__ import annotations

import numpy as np

LEVELS = np.linspace(-0.9, 0.9, 7)
CHARS = "abcdefghijklmnopqrstuvwxyz0123456789 .,?!'-:"      # symbol 0 is the padding after the last character
PAD = 24      # the middle pair (0, 0), where a blank network already is
ORDER = [PAD] + [i for i in range(49) if i != PAD][: len(CHARS)]


def encode(text: str, size: int = 70) -> np.ndarray:
    t = " ".join(str(text).lower().split())
    if not t or len(t) > size // 2:
        raise ValueError(f"a reply is 1 to {size // 2} characters, got {len(t)}")
    bad = sorted(set(t) - set(CHARS))
    if bad:
        raise ValueError(f"characters that cannot be written: {''.join(bad)}")
    cells = [ORDER[1 + CHARS.index(c)] for c in t] + [PAD] * (size // 2 - len(t))
    return np.array([x for c in cells for x in (LEVELS[c // 7], LEVELS[c % 7])], dtype=np.float32)


def decode(tokens: np.ndarray) -> str:
    v = np.asarray(tokens, dtype=np.float64).reshape(-1, 2)
    i = np.abs(v[:, :, None] - LEVELS[None, None, :]).argmin(axis=2)
    symbols = [int(a) * 7 + int(b) for a, b in i]
    return "".join("" if s == PAD else (CHARS[ORDER.index(s) - 1] if s in ORDER else "#") for s in symbols)
