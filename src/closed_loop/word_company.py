"""Likeness of words from the company they keep. This is a statistic that accumulates, not a memory that returns what it was given: it is kept apart from
the exact memories and never changes what they return.

Every word has a fixed vector of +1 and -1 drawn from a hash of itself. Per word, three running sums of such vectors:
  goes   the other words of the same sentence. A question and its reply are each a sentence of their own.
  used   the word just before and the word just after (the two shifted opposite ways, so they stay apart), sentence ends marked.
  reply  for a word of a question, the words it was answered with. Kept, not used by either question yet.
Likeness of two words is the cosine of their sums. Nothing is learned and there is no threshold. Asking for the nearest words walks one row per word."""
from __future__ import annotations

import hashlib
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.closed_loop.skills import words as split

WIDTH = 2048      # picked: the sentence memory's width
SUMS = ("goes", "used", "reply")


@lru_cache(maxsize=None)
def fixed(word: str) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(("company:" + word).encode()).digest()[:8], "little")
    return (np.random.default_rng(seed).integers(0, 2, WIDTH) * 2 - 1).astype(np.float64)


def pieces(sentence: str) -> list[str]:
    """The words and numbers of a sentence; marks on their own are dropped."""
    return [w for w in split(sentence) if any(c.isalnum() for c in w)]


class WordCompany:
    def __init__(self) -> None:
        self.sums: dict[str, dict[str, np.ndarray]] = {}

    def _row(self, word: str) -> dict[str, np.ndarray]:
        if word not in self.sums:
            self.sums[word] = {s: np.zeros(WIDTH) for s in SUMS}
        return self.sums[word]

    def add(self, question: str, reply: str, *, weight=None, skip=frozenset()) -> None:
        """One stored sentence and its reply. ``weight(word)``: how much a company word counts (1 when None). ``skip``: words left out of ``goes``."""
        weigh = weight or (lambda _: 1.0)
        q, r = pieces(question), pieces(reply)
        for stream in (q, r):
            ends = ["<s>", *stream, "</s>"]
            for i, w in enumerate(stream):
                row = self._row(w)
                for u in stream:
                    if u != w and u not in skip:
                        row["goes"] += weigh(u) * fixed(u)
                before, after = ends[i], ends[i + 2]
                row["used"] += weigh(before) * np.roll(fixed(before), 1) + weigh(after) * np.roll(fixed(after), -1)
        for w in q:
            for u in r:
                if u != w:
                    self.sums[w]["reply"] += weigh(u) * fixed(u)

    def nearest(self, word: str, kind: str, n: int | None = None, among=None) -> list[tuple[str, float]]:
        """The words most like ``word`` by one of the sums, closest first; ties go in alphabetical order. Empty when the word has nothing there."""
        if word not in self.sums:
            return []
        v = self.sums[word][kind]
        if not v.any():
            return []
        others = sorted(w for w in (self.sums if among is None else among) if w != word and w in self.sums and self.sums[w][kind].any())
        if not others:
            return []
        m = np.stack([self.sums[w][kind] for w in others])
        like = m @ v / (np.linalg.norm(m, axis=1) * np.linalg.norm(v))
        order = np.argsort(-like, kind="stable")[:n]
        return [(others[i], float(like[i])) for i in order]

    def save(self, path: str | Path) -> None:
        names = sorted(self.sums)
        out = {s: np.asarray([self.sums[w][s] for w in names], np.float32).reshape(len(names), WIDTH) for s in SUMS}
        tmp = Path(path).with_suffix(".tmp.npz")
        np.savez(tmp, words=np.asarray(names, dtype=str), **out)
        os.replace(tmp, path)

    def load(self, path: str | Path) -> bool:
        if not Path(path).exists():
            return False
        z = np.load(path)
        self.sums = {str(w): {s: z[s][i].astype(np.float64) for s in SUMS} for i, w in enumerate(z["words"])}
        return True


def rebuild(facts: list[tuple[str, str]], *, rare: bool = False, skip_of=None) -> WordCompany:
    """A layer from a list of (sentence, reply). ``rare``: a company word counts log(sentences / sentences holding it), from these facts' own counts
    (so it can only be done by rebuilding: the weights change as more is heard). ``skip_of(sentence)``: words left out of that sentence's ``goes``."""
    weight = None
    if rare:
        streams = [set(pieces(t)) for f in facts for t in f]
        held: dict[str, int] = {}
        for s in streams:
            for w in s:
                held[w] = held.get(w, 0) + 1
        weight = lambda u: math.log(len(streams) / held[u]) if u in held else 1.0      # the end marks are in every sentence's ends: 1
    out = WordCompany()
    for q, r in facts:
        out.add(q, r, weight=weight, skip=skip_of(q) if skip_of else frozenset())
    return out
