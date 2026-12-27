"""Memory of what the network ended up putting out for a task. It takes the task and the output as two opaque vectors and knows nothing else.

One fixed random layer turns the task into a key ``h``; one trained matrix turns the key into the output. A write is the smallest change of the matrix that makes this
one pair come back exactly, so there is no step size, no step count and no stored pair: the pair is dropped after the write, and a later result for the same task
replaces the earlier one. Earlier pairs may fade as later ones are written. Never trained on a loss, reward or gradient of the task.

``exact=True`` (default off) changes the write so that earlier pairs do not fade: the matrix moves only along the part of the new key that no earlier key covers, so
what earlier keys read cannot change (recursive orthogonal projection). Besides the matrix it keeps two width x width matrices about which key directions are
covered and their inverse: fixed size, no tasks, no outputs, no list, no replay. LIMIT: a new task takes one direction, so it holds at most ``width`` distinct
tasks. When all are covered it STOPS WRITING (``write`` returns False, ``refused`` counts, one warning): a new task can no longer be told from an old one without
records, and writing anyway would damage what is stored."""
from __future__ import annotations

import warnings

import numpy as np

COVERED = 1e-10      # float64 rounding: a key whose uncovered part is this small a share of it is a key already covered


class MemoryModel:
    def __init__(self, d_task: int, d_out: int, *, width: int, scale: float = 1.0, seed: int = 0, dtype: type = np.float64, exact: bool = False) -> None:
        rng = np.random.default_rng(int(seed))
        self.width = int(width)      # 0 = no random layer: the key is the task vector itself
        if self.width:
            self.R = (rng.standard_normal((self.width, int(d_task))) * float(scale)).astype(np.float64)
            self.c = rng.uniform(-np.pi, np.pi, self.width)
        self.W = np.zeros((int(d_out), self.width or int(d_task)), dtype=dtype)
        self.writes = 0
        self.exact = bool(exact)
        if self.exact:
            w = self.W.shape[1]
            self.P = np.eye(w)      # projector onto the key directions not yet covered
            self.S = np.zeros((w, w))      # pseudo-inverse of the sum of h h^T over the keys that covered a new direction: S h is that key's own dual direction
            self.covered = 0
            self.refused = 0

    def _key(self, task: np.ndarray) -> np.ndarray:
        x = np.asarray(task, dtype=np.float64).reshape(-1)
        return np.cos(self.R @ x + self.c) if self.width else x

    def _write_exact(self, h: np.ndarray, output: np.ndarray) -> bool:
        if self.covered >= self.W.shape[1]:
            if not self.refused:
                warnings.warn(f"memory is full: all {self.W.shape[1]} key directions are covered; no more writes", RuntimeWarning, stacklevel=3)
            self.refused += 1
            return False
        p = self.P @ h
        n = float(h @ p)
        if n > COVERED * float(h @ h):      # a task not covered yet: its own direction
            d = p / n
            Sh = self.S @ h
            self.S += -np.outer(d, Sh) - np.outer(Sh, d) + (float(h @ Sh) + 1.0) * np.outer(d, d)
            self.P -= np.outer(p, p) / n
            self.covered += 1
        else:      # a task written before: its own dual direction, so only its pair changes
            d = self.S @ h
            d /= float(h @ d)
        kind = self.W.dtype      # a large float32 matrix stays float32: no float64 copy of it, and the update goes a block of rows at a time
        e = np.asarray(output, dtype=kind).reshape(-1) - self.W @ h.astype(kind)
        d = d.astype(kind)
        for a in range(0, len(e), 4096):
            self.W[a:a + 4096] += np.outer(e[a:a + 4096], d)
        self.writes += 1
        return True

    def covers(self, task: np.ndarray) -> bool:
        """Exact memory only: was this task written? Its key then lies wholly in the covered directions (no list of tasks is kept)."""
        if not self.exact:
            raise ValueError("covers() needs exact=True")
        h = self._key(task)
        return bool(self.writes) and float(h @ (self.P @ h)) <= COVERED * float(h @ h)

    def write(self, task: np.ndarray, output: np.ndarray) -> bool | None:
        h = self._key(task)
        n = float(h @ h)
        if n == 0.0:
            return
        if self.exact:
            return self._write_exact(h, output)
        h = h.astype(self.W.dtype)
        self.W += np.outer(np.asarray(output, dtype=self.W.dtype).reshape(-1) - self.W @ h, h / self.W.dtype.type(n))
        self.writes += 1

    def read(self, task: np.ndarray) -> np.ndarray | None:
        """The memory's code for the output of this task, or None when nothing has been written yet."""
        if not self.writes:
            return None
        return (self.W @ self._key(task).astype(self.W.dtype)).astype(np.float32)
