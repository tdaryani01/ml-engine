"""Names: asked by name with no picture, the system looks the name up; a name it was not taught it asks about through one plug, which answers in tokens.

Three parts, none of which knows what the tokens mean:
  ``Labels``      word <-> label number. It sits beside the plug, outside any one source, so a source can be swapped and taught names stay.
  ``Plug``        ``ask(word) -> tokens | None``. Checks what a source answers; a bad answer is the same as "I don't know".
  ``NameMemory``  two exact memories keyed by the label: the teacher's tokens, and apart from them the network's own result. No list, no picture, no round record.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.closed_loop.memory import MemoryModel


class Labels:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.words: dict[str, int] = json.loads(self.path.read_text()) if self.path.exists() else {}

    def label(self, word: str) -> int:
        if word not in self.words:
            self.words[word] = len(self.words)
            self.path.write_text(json.dumps(self.words))
        return self.words[word]


class Plug:
    """``source(word)`` returns a flat list of ``size`` numbers inside [low, high], or None."""

    def __init__(self, source: Callable[[str], Any], size: int, *, low: float = -1.0, high: float = 1.0) -> None:
        self.source, self.size, self.low, self.high = source, int(size), float(low), float(high)
        self.refused: str | None = None      # why the last answer was refused

    def ask(self, word: str) -> np.ndarray | None:
        self.refused = None
        try:
            answer = self.source(word)
            if answer is None:
                return None
            t = np.asarray(answer, dtype=np.float64)
        except (OSError, ValueError, TypeError) as e:
            self.refused = f"unreadable: {e}"
            return None
        if t.shape != (self.size,):
            self.refused = f"shape {t.shape}, not ({self.size},)"
        elif not np.all(np.isfinite(t)):
            self.refused = "not all finite"
        elif t.min() < self.low or t.max() > self.high:
            self.refused = f"outside [{self.low}, {self.high}]: {t.min():.3f} to {t.max():.3f}"
        return None if self.refused else t.astype(np.float32)


class NameMemory:
    """A name's key is a random vector fixed by its label; the write is the exact one (memory.py), so a name replaces only itself."""

    def __init__(self, size: int, *, width: int, scale: float, d_key: int, seed: int = 0) -> None:
        self.d_key = int(d_key)
        self.d_key = int(d_key)
        self.tokens = MemoryModel(d_key, size, width=width, scale=scale, seed=seed, exact=True)
        self.result = MemoryModel(d_key, size, width=width, scale=scale, seed=seed, exact=True)

    def vector(self, label: int) -> np.ndarray:
        return np.random.default_rng(1_000_003 + int(label)).standard_normal(self.d_key)

    def taught(self, label: int) -> bool:
        return self.tokens.covers(self.vector(label))

    def read(self, label: int) -> tuple[np.ndarray, np.ndarray] | None:
        if not self.taught(label):
            return None
        v = self.vector(label)
        return self.tokens.read(v), self.result.read(v)

    def write(self, label: int, tokens: np.ndarray, result: np.ndarray) -> None:
        v = self.vector(label)
        self.tokens.write(v, tokens)      # the teacher's, never the network's own output
        self.result.write(v, result)
