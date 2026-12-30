"""Which held words share the most with a word, from what she was told about each one. Nothing is stored and no pair is taught: it is counted when asked.
A shared property counts for more the fewer words have it."""
from __future__ import annotations

import collections
import math
import re

ABOUT = re.compile(r"what (?:is|kind of thing is) (\w+)(?: usually)?\?")      # the two questions whose replies describe a thing
EMPTY = ("nothing", "no", "yes")


def properties(held: list[tuple[str, str]]) -> dict[str, set[str]]:
    about: dict[str, set[str]] = collections.defaultdict(set)
    for q, reply in held:
        m = ABOUT.fullmatch(q)
        if m and reply.lower() not in EMPTY:
            about[m[1]].update(w for w in re.findall(r"[a-z]+", reply.lower()) if w != m[1])
    return dict(about)


def alike(word: str, about: dict[str, set[str]], n: int = 3) -> list[tuple[str, list[str]]]:
    """[(other word, what both have)], closest first. ``n``: a picked number. Empty when nothing is held about the word."""
    if word not in about:
        return []
    df = collections.Counter(p for s in about.values() for p in s)
    weigh = lambda s: sum(math.log(len(about) / df[p]) for p in s)
    scored = [(weigh(about[word] & s) / (weigh(about[word] | s) or 1), other, sorted(about[word] & s))
              for other, s in about.items() if other != word and about[word] & s]
    return [(other, shared) for _, other, shared in sorted(scored, key=lambda t: (-t[0], t[1]))[:n]]
