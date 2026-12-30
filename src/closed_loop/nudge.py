"""Keeping HOW a nudged answer was reached, not the answer.

The teacher does not answer; it asks smaller questions the window already remembers, and says yes when the last reply is right. What is kept is that path.
One path alone is kept word for word. When a second path differs from a held one only in some words, those words become the blanks, a small question that
used an earlier reply takes that reply as a blank too, and the result is an ordinary skill. No word list and no rule about any topic is written here."""
from __future__ import annotations

import hashlib
import re

from src.closed_loop import skills as S

WORD = re.compile(r"(\w+(?:'\w+)*)")
MAX_NUDGES = 3      # a picked number


def _split(text: str) -> list[str]:
    return WORD.split(text)      # words at the odd places, everything between them at the even ones


def generalize(q1: str, path1: list, q2: str, path2: list) -> dict | None:
    """``path``: [(small question, reply), ...]. The skill (in the teacher's skill form) that walks both paths, or None."""
    a, b = _split(q1), _split(q2)
    if len(path1) != len(path2) or len(a) != len(b) or a[::2] != b[::2]:
        return None
    blanks: dict[tuple[str, str], str] = {}
    shape = list(a)
    for i in range(1, len(a), 2):
        if a[i] != b[i]:
            shape[i] = f"[{blanks.setdefault((a[i], b[i]), f'a{len(blanks)}')}]"
    if len(blanks) != 1:      # only the one thing asked about may be swapped: two sentences differing in more are two different questions
        return None
    lines, used = [], set()
    for n, ((s1, _), (s2, _)) in enumerate(zip(path1, path2)):
        x, y = _split(s1), _split(s2)
        if len(x) != len(y) or x[::2] != y[::2]:
            return None
        for i in range(1, len(x), 2):
            earlier = next((j for j in range(n - 1, -1, -1) if path1[j][1] == x[i] and path2[j][1] == y[i]), None)
            if earlier is not None:
                x[i] = f"[r{earlier}]"
            elif (x[i], y[i]) in blanks:
                used.add(blanks[(x[i], y[i])])
                x[i] = f"[{blanks[(x[i], y[i])]}]"
            elif x[i] != y[i]:
                return None
        lines.append(["recall", "".join(x), f"[r{n}]"])
    if used != set(blanks.values()):      # a blank no small question uses: the path does not depend on it
        return None
    shape_text = "".join(shape)
    name = "n" + hashlib.sha256(f"{shape_text}|{lines}".encode()).hexdigest()[:8]
    return {"skill": name, "slots": [*blanks.values(), *(f"r{n}" for n in range(len(lines)))],
            "lines": [*lines, ["stop", f"r{len(lines) - 1}"]], "shapes": [shape_text]}


def literal(q: str, path: list) -> dict:
    """One path kept word for word, in the same form: it takes only its own sentence."""
    lines = [["recall", s, f"[r{n}]"] for n, (s, _) in enumerate(path)]
    name = "p" + hashlib.sha256(f"{q}|{lines}".encode()).hexdigest()[:8]
    return {"skill": name, "slots": [f"r{n}" for n in range(len(lines))], "lines": [*lines, ["stop", f"r{len(lines) - 1}"]], "shapes": [q]}


def held(memory: S.SkillMemory, lookup):
    """The paths kept word for word, read back from the memory: (sentence, path). Replies are remembered again through ``lookup``, not stored here."""
    for name, cells in memory.shapes():
        q, path, n = "".join(map(chr, cells)), [], 0
        while (row := memory.line(name, n)) is not None:
            head, text, _ = S.unpack(row)
            if head[0] != S.RECALL:
                break
            s = "".join(map(chr, text))
            path.append((s, lookup(s)))
            n += 1
        if path and all(r is not None for _, r in path):
            yield q, path
