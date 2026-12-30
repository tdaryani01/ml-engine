"""Learning to build a sentence: two taught replies of the same make become a skill.

When two questions differ in one word, and their replies differ only where that word sits and where a word she already answers about it sits, what is
kept is how to build the reply: ask herself that, and put the words together. The words and the order come from the two replies she was taught; no
sentence pattern is written here."""
from __future__ import annotations

import hashlib

from src.closed_loop.nudge import _split


def _about(word: str, held: dict) -> dict:
    """The questions held about ``word``: question with [] in its place -> the first word of the reply."""
    out = {}
    for q, r in held.items():
        parts = _split(q)
        at = [i for i in range(1, len(parts), 2) if parts[i] == word]
        if len(at) == 1 and q.endswith("?") and (first := _split(r)[1:2]):
            parts[at[0]] = "[]"
            out["".join(parts)] = first[0]
    return out


def learn(q: str, reply: str, held: dict) -> dict | None:
    """``held``: every sentence she holds -> its reply. The skill that builds both this reply and an earlier one, or None."""
    a, r = _split(q), _split(reply)
    if len(r) < 5:      # a reply of one word is not a sentence
        return None
    for q2, reply2 in held.items():
        b, r2 = _split(q2), _split(reply2)
        if q2 == q or len(a) != len(b) or a[::2] != b[::2] or len(r) != len(r2) or r[::2] != r2[::2]:
            continue
        differ = [i for i in range(1, len(a), 2) if a[i] != b[i]]
        if len(differ) != 1:
            continue
        x, x2 = a[differ[0]], b[differ[0]]
        mine, theirs = _about(x, held), _about(x2, held)
        recalls, parts = [], [r[0]]      # parts: fixed text, or the name of a slot
        for i in range(1, len(r), 2):
            if (r[i], r2[i]) == (x, x2):
                parts.append("[a0]")
            elif r[i] == r2[i]:
                parts.append(r[i])
            else:
                fit = sorted(t for t, v in mine.items() if v == r[i] and theirs.get(t) == r2[i] and t != _blank(a, differ[0]))
                if not fit:
                    break
                recalls.append(fit[0])
                parts.append(f"[w{len(recalls) - 1}]")
            parts.append(r[i + 1])
        else:
            if recalls and "[a0]" in parts:
                return _skill(_blank(a, differ[0]).replace("[]", "[a0]"), recalls, parts)
    return None


def _blank(parts: list[str], at: int) -> str:
    return "".join("[]" if i == at else p for i, p in enumerate(parts))


def _skill(shape: str, recalls: list[str], parts: list[str]) -> dict:
    lines = []
    for n, t in enumerate(recalls):
        lines += [["recall", t.replace("[]", "[a0]"), f"[l{n}]"], ["take", f"l{n}", f"w{n}", "word", "front"], ["if_empty", f"w{n}", None]]
    text = ""
    for p in [*parts, None]:
        if p is not None and not p.startswith("["):
            text += p
            continue
        if text:
            lines += [["set", "t", text], ["put", "t", "out", "back"]]
            text = ""
        if p is not None:
            lines.append(["put", p[1:-1], "out", "back"])
    lines.append(["stop", "out"])
    for line in lines:
        if line[0] == "if_empty":
            line[2] = len(lines)
    lines += [["set", "out", "I have no idea yet."], ["stop", "out"]]
    name = "say" + hashlib.sha256(f"{shape}|{lines}".encode()).hexdigest()[:6]
    slots = ["a0", "out", "t", *(f"{k}{n}" for n in range(len(recalls)) for k in ("l", "w"))]
    return {"skill": name, "slots": slots, "lines": lines, "shapes": [shape]}
