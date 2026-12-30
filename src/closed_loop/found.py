"""What it worked out itself, kept apart from what it was taught, in two exact memories of their own.

``pool`` holds each found reply with what it was worked out from; ``stamps`` holds a counter for every item some found reply used, moved whenever that
item is taught again or for the first time. A found reply whose counters moved is treated as absent. Taught always comes before found, and nothing
here ever writes to the taught memories."""
from __future__ import annotations

import os

import numpy as np

from src.closed_loop import skills as S

WIDTH = 1024      # picked: how many items each of the two memories holds (a found reply takes one, plus one for each thing it used)
KINDS = ("fact", "skill", "shapes", "found")      # what a found reply can have used
ABSENT, PRESENT = "absent", "present"


class Found:
    def __init__(self, *, width: int = WIDTH) -> None:
        self.pool, self.stamps = S.SkillMemory(width=width), S.SkillMemory(width=width)
        self.refused: list[str] = []
        self.dirty = False

    # -- counters
    def _count(self, kind: str, name: str) -> int | None:
        row = self.stamps._read(f"{kind}\0{name}")
        return None if row is None else row[0]

    def _set(self, kind: str, name: str, n: int) -> bool:
        ok = self.stamps._write(f"{kind}\0{name}", [n] + [0] * (S.ROW - 1))
        self.dirty |= ok
        if not ok:
            self.refused.append(self.stamps.refused[-1])
        return ok

    def use(self, run: dict, kind: str, name: str) -> None:
        """Note on the run that it used this item, with the counter as it is now. No room for a counter: the run's reply cannot be kept."""
        n = self._count(kind, name)
        if n is None:
            n = 0 if self._set(kind, name, 0) else None
        if n is None:
            run["unstamped"] = name
        elif [kind, name, n] not in run.setdefault("used", []):
            run["used"].append([kind, name, n])

    def changed(self, kind: str, name: str) -> None:
        """This item was taught (again, or for the first time). Only items some found reply used have a counter."""
        n = self._count(kind, name)
        if n is not None:
            self._set(kind, name, n + 1)

    # -- found replies
    def get(self, question: str, _seen: frozenset = frozenset()) -> str | None:
        try:      # a nearly full block can claim a key it never held: what comes back is junk, and junk is "not held"
            return self._get(question, _seen)
        except (ValueError, IndexError):
            return None

    def _get(self, question: str, _seen: frozenset) -> str | None:
        head = self.pool._read(f"found\0{question}")
        if head is None or question in _seen:
            return None
        ndeps, value = head[0], S.unpack_text(head[1:])
        for i in range(ndeps):
            row = self.pool._read(f"found\0{question}\0{i}")
            if row is None:
                return None
            kind, n, size = KINDS[row[0]], row[1], row[2]
            name = "".join(map(chr, row[3:3 + size]))
            if self._count(kind, name) != n:
                return None
            if kind == "found" and self.get(name, _seen | {question}) is None:
                return None
        return value

    def put(self, question: str, value: str, run: dict) -> bool:
        """Keep a reply worked out in ``run``. A reply already held and still good stays: the second one is dropped."""
        if self.get(question) is not None or run.get("unstamped") is not None:
            return False
        used = [u for u in run.get("used", ()) if not (u[0] == "found" and u[1] == question)]
        try:
            head = [len(used), *S.pack_text(value)][:S.ROW]
            deps = [[KINDS.index(kind), n, len(name), *map(ord, name)] for kind, name, n in used]
            if any(len(d) > S.ROW or any(c >= S.HOLE for c in d[3:]) for d in deps) or len(value) > S.ROW - 3:
                raise ValueError("too long")
        except ValueError:
            self.refused.append(f"{question!r} was worked out but does not fit one item: not kept")
            return False
        names = [f"found\0{question}"] + [f"found\0{question}\0{i}" for i in range(len(used))]
        new = sum(self.pool._read(k) is None for k in names)
        if new > self.pool.room():
            self.refused.append(f"the memory for what I worked out is full ({self.pool.used()} of {self.pool.size()}): {question!r} not kept")
            return False
        for name, row in zip(names[1:] + names[:1], deps + [head]):      # the head last
            if not self.pool._write(name, row + [0] * (S.ROW - len(row))):
                self.refused.append(self.pool.refused[-1])
                return False
        self.changed("found", question)
        self.dirty = True
        return True

    # -- on disk: the matrices only
    def grow(self, width: int) -> None:
        self.pool.grow(width)
        self.stamps.grow(width)

    def save(self, path) -> None:
        np.savez(f"{path}.tmp.npz", **self.pool.arrays("pool_"), **self.stamps.arrays("stamps_"))
        os.replace(f"{path}.tmp.npz", path)
        self.dirty = False

    def load(self, path) -> None:
        if os.path.exists(path):
            z = np.load(path)
            self.pool.restore(z, "pool_")
            self.stamps.restore(z, "stamps_")
