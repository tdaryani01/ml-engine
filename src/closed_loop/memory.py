"""Memory of what the network ended up putting out for a task. It takes the task and the output as two opaque vectors and knows nothing else.

One fixed random layer turns the task into a key ``h``; one trained matrix turns the key into the output. A write is the smallest change of the matrix that makes this
one pair come back exactly, so there is no step size, no step count and no stored pair: the pair is dropped after the write, and a later result for the same task
replaces the earlier one. Earlier pairs may fade as later ones are written; nothing here works against that. Never trained on a loss, reward or gradient of the task."""
from __future__ import annotations

import numpy as np


class MemoryModel:
    def __init__(self, d_task: int, d_out: int, *, width: int, scale: float = 1.0, seed: int = 0, dtype: type = np.float64) -> None:
        rng = np.random.default_rng(int(seed))
        self.width = int(width)      # 0 = no random layer: the key is the task vector itself
        if self.width:
            self.R = (rng.standard_normal((self.width, int(d_task))) * float(scale)).astype(np.float64)
            self.c = rng.uniform(-np.pi, np.pi, self.width)
        self.W = np.zeros((int(d_out), self.width or int(d_task)), dtype=dtype)
        self.writes = 0

    def _key(self, task: np.ndarray) -> np.ndarray:
        x = np.asarray(task, dtype=np.float64).reshape(-1)
        return np.cos(self.R @ x + self.c) if self.width else x

    def write(self, task: np.ndarray, output: np.ndarray) -> None:
        h = self._key(task)
        n = float(h @ h)
        if n == 0.0:
            return
        h = h.astype(self.W.dtype)
        self.W += np.outer(np.asarray(output, dtype=self.W.dtype).reshape(-1) - self.W @ h, h / self.W.dtype.type(n))
        self.writes += 1

    def read(self, task: np.ndarray) -> np.ndarray | None:
        """The memory's code for the output of this task, or None when nothing has been written yet."""
        if not self.writes:
            return None
        return (self.W @ self._key(task).astype(self.W.dtype)).astype(np.float32)
