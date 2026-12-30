"""The source's side of the plug for skills: a written skill <-> the numbers the system keeps. The system itself only ever sees numbers.

A skill file is {"slots": [names], "lines": [[move, ...], ...]}; its inputs fill the first slots; line numbers start at 0. Moves:
  ["set", slot, text]                      ["take", from, to, "char"|"word", "front"|"back"]      ["put", from, onto, "front"|"back"]
  ["recall", "words [slot] words", "reply shape [slot]"]                                           ["if_empty", slot, line]
  ["if_equal", slot, "[other]" or text, line]      ["do", skill, [[my slot, its input number]], my slot for what it says]      ["stop", slot]
  ["quiet", "words [slot] words", "reply shape [slot]"]      ["keep", "words [slot] words", slot]      ["pick", from, to, "word"|"number"]"""
from __future__ import annotations

import json
import re
from pathlib import Path

from src.closed_loop import skills as S


def _plain(text: str) -> list[int]:
    """Characters as numbers. From ``HOLE`` up a number means a slot, so such a character ("x" as a times sign, an accented letter) is refused."""
    if any(ord(c) >= S.HOLE for c in text):
        raise ValueError(f"not plain text: {text!r}")
    return [ord(c) for c in text]


def _text(text: str, slots: list[str]) -> list[int]:
    cells: list[int] = []
    for i, part in enumerate(re.split(r"\[(\w+)\]", text)):
        cells += [S.HOLE + slots.index(part)] if i % 2 else _plain(part)
    return cells


def assemble(skill: dict) -> list[list[int]]:
    names = skill["slots"]
    if len(names) > S.SLOTS:
        raise ValueError(f"at most {S.SLOTS} slots")
    n = names.index
    unit, end = {"char": S.CHAR, "word": S.WORD}, {"front": S.FRONT, "back": S.BACK}
    rows = []
    for line in skill["lines"]:
        move, *v = line
        if move == "set":
            row = S.pack([S.SET, n(v[0])], _text(v[1], names))
        elif move == "take":
            row = S.pack([S.TAKE, n(v[0]), n(v[1]), unit[v[2]], end[v[3]]])
        elif move == "put":
            row = S.pack([S.PUT, n(v[0]), n(v[1]), 0, end[v[2]]])
        elif move == "recall":
            row = S.pack([S.RECALL], _text(v[0], names), _text(v[1], names))
        elif move == "quiet":
            row = S.pack([S.QUIET], _text(v[0], names), _text(v[1], names))
        elif move == "keep":
            row = S.pack([S.KEEP, n(v[1])], _text(v[0], names))
        elif move == "pick":
            row = S.pack([S.PICK, n(v[0]), n(v[1]), {"word": S.WORD, "number": S.CHAR}[v[2]]])
        elif move == "if_empty":
            row = S.pack([S.IF_EMPTY, n(v[0]), 0, 0, 0, v[1]])
        elif move == "if_equal":
            other = re.fullmatch(r"\[(\w+)\]", v[1])
            row = S.pack([S.IF_EQUAL, n(v[0]), n(other[1]) if other else S.NO_SLOT, 0, 0, v[2]], [] if other else _text(v[1], names))
        elif move == "do":
            row = S.pack([S.DO, n(v[2])], _text(v[0], names), [x for mine, theirs in v[1] for x in (n(mine), theirs)])
        elif move == "stop":
            row = S.pack([S.STOP, n(v[0])])
        else:
            raise ValueError(f"no move called {move!r}")
        rows.append(row)
    return rows


def assemble_shapes(skill: dict, name: str) -> list[list[int]]:
    """{"shapes": ["what's [x] plus [y]?"]}: a hole is named by the slot it fills."""
    return [S.pack([0], _plain(name), _text(s.lower(), skill["slots"])) for s in skill.get("shapes", [])]


class SkillSource:
    """``<folder>/<name>.skill.json``: the third kind of answer the plug can give, a skill's lines."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)

    def __call__(self, name: str):
        p = self.folder / f"{name}.skill.json"
        return assemble(json.loads(p.read_text())) if p.exists() else None
