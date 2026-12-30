"""Skills: a fed list of lines kept in an exact memory under (skill name, line number), run on a scratchpad by a few general moves.

Nothing here knows what the text in a slot means. A line is ``ROW`` whole numbers: ``[move, a, b, unit, end, target, n1, text1..., n2, text2...]``.
In a text, a value of ``HOLE + k`` stands for slot k. An empty slot is ``None``. A run is plain data (a stack of frames), so it can pause on a missing
fact, be saved, and carry on from the same line. Facts heard during a run are held in the run and written to memory only if the run finishes."""
from __future__ import annotations

import hashlib
import os
import random
import re
from typing import Any

import numpy as np

from src.closed_loop.memory import MemoryModel
from src.closed_loop.names import Plug

ROW = 70      # numbers in one memory item, a skill line or a fact's reply
HOLE = 128      # a text value of HOLE + k stands for slot k
NO_SLOT = 255
SLOTS = 16
D_KEY, WIDTH, SCALE = 64, 1024, 2.0      # as the sentence memory
MAX_STEPS, MAX_SLOT, MAX_DEPTH = 500_000, 256, 32      # safety limits of one run: moves (called skills included), characters in a slot, skills inside skills
SET, TAKE, PUT, RECALL, IF_EMPTY, IF_EQUAL, DO, STOP, QUIET, KEEP, PICK = range(1, 12)
CHAR, WORD = 0, 1
FRONT, BACK = 0, 1


def pack(head: list[int], text1: list[int] = (), text2: list[int] = ()) -> list[int]:
    cells = list(head) + [0] * (6 - len(head)) + [len(text1), *text1, len(text2), *text2]
    if len(cells) > ROW:
        raise ValueError(f"a line holds {ROW} numbers, this one needs {len(cells)}")
    return cells + [0] * (ROW - len(cells))


def unpack(row: list[int]) -> tuple[list[int], list[int], list[int]]:
    n1 = row[6]
    n2 = row[7 + n1]
    return row[:6], row[7:7 + n1], row[8 + n1:8 + n1 + n2]


def pack_text(text: str) -> list[int]:
    cells = [ord(c) for c in text]
    if len(cells) >= ROW or any(c >= HOLE for c in cells):
        raise ValueError(f"a reply is at most {ROW - 1} plain characters")
    return [len(cells), *cells] + [0] * (ROW - 1 - len(cells))


def unpack_text(row: list[int]) -> str:
    return "".join(chr(c) for c in row[1:1 + row[0]])


class SkillMemory:
    """One exact memory for skill lines and facts, apart from every other memory. ``covers`` tells "not there" from an empty reply."""

    def __init__(self, *, width: int = WIDTH) -> None:
        self.model = MemoryModel(D_KEY, ROW, width=width, scale=SCALE, seed=7, exact=True)
        self.more: MemoryModel | None = None      # the second block, added when more room is wanted
        self.refused: list[str] = []      # every write that did not happen, and why
        self._seen: dict[str, list[int] | None] = {}      # reads since the last write: the memory answers the same until then
        self.found = None      # what was worked out from these items (src/closed_loop/found.py): told when one is taught, and what a run used

    @staticmethod
    def _key(name: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
        v = np.random.default_rng(seed).standard_normal(D_KEY)
        return v / np.linalg.norm(v)

    # A full memory is not rebuilt: a second block is added beside it. What is held stays where it is; only new items go to the new block.
    def grow(self, width: int) -> None:
        if self.more is None:
            self.more = MemoryModel(D_KEY, ROW, width=width, scale=SCALE, seed=8, exact=True)

    def _blocks(self) -> list[MemoryModel]:
        return [self.model] if self.more is None else [self.model, self.more]

    def _home(self, v: np.ndarray) -> MemoryModel | None:
        return next((m for m in self._blocks() if m.writes and m.covers(v)), None)

    def used(self) -> int:
        return sum(m.covered for m in self._blocks())

    def size(self) -> int:
        return sum(m.width for m in self._blocks())

    def room(self) -> int:
        """New items that still fit. A block's last direction is never used: once all are covered, covers() says yes to every key."""
        m = self._blocks()[-1]      # once a second block is there, the first takes no new items: it is nearly full and stays as it is
        return max(m.width - 1 - m.covered, 0)

    def _read(self, name: str) -> list[int] | None:
        if name not in self._seen:
            v = self._key(name)
            m = self._home(v)
            self._seen[name] = None if m is None else [int(round(float(x))) for x in m.read(v)]
        row = self._seen[name]
        return None if row is None else list(row)

    def _write(self, name: str, row: list[int]) -> bool:
        v = self._key(name)
        m = self._home(v) or (self._blocks()[-1] if self.room() >= 1 else None)
        if m is None:
            self.refused.append(f"memory is full ({self.used()} of {self.size()}): {name!r} not written")
            return False
        self._seen.clear()
        if not m.write(v, np.asarray(row, dtype=np.float64)):
            self.refused.append(f"the memory refused {name!r}")
            return False
        if self._read(name) != list(row):
            self.refused.append(f"{name!r} does not read back as written")
            return False
        return True

    # -- shapes: sentence patterns with holes, kept by number 0, 1, 2 ... in the same memory, so they are read without any list outside it
    def shapes(self) -> list[tuple[str, list[int]]]:
        out = []
        while (row := self._read(f"shape\0{len(out)}")) is not None:
            _, name, cells = unpack(row)
            out.append(("".join(map(chr, name)), cells))
        return out

    def learn_shape(self, row) -> bool:
        checked = Plug(lambda _: row, ROW, low=0, high=255).ask("shape")
        if checked is None:
            self.refused.append(f"a shape is not {ROW} numbers from 0 to 255")
            return False
        row = [int(round(float(x))) for x in checked]
        _, name, cells = unpack(row)
        if not any(c < HOLE and chr(c).strip() for c in cells):
            self.refused.append("a shape needs at least one fixed word, or it would take every sentence: not written")
            return False
        held = self.shapes()
        if ("".join(map(chr, name)), cells) in held:
            return True
        ok = self._write(f"shape\0{len(held)}", row)
        if ok and self.found is not None:
            self.found.changed("shapes", "")
        return ok

    # -- on disk: the matrices only, like the other memories
    def arrays(self, stem: str = "") -> dict:
        out = {}
        for tag, m in zip(("", "more_"), self._blocks()):
            out.update({f"{stem}{tag}{k}": getattr(m, k) for k in ("W", "P", "S", "writes", "covered")})
        return out

    def restore(self, z, stem: str = "") -> None:
        if z[f"{stem}P"].shape[0] != self.model.width:      # the file says how wide it was made
            self.model = MemoryModel(D_KEY, ROW, width=z[f"{stem}P"].shape[0], scale=SCALE, seed=7, exact=True)
        if f"{stem}more_P" in z:
            self.grow(z[f"{stem}more_P"].shape[0])
        for tag, m in zip(("", "more_"), self._blocks()):
            m.W[...], m.P[...], m.S[...] = (z[f"{stem}{tag}{k}"] for k in ("W", "P", "S"))
            m.writes, m.covered = int(z[f"{stem}{tag}writes"]), int(z[f"{stem}{tag}covered"])
        self._seen.clear()

    def save(self, path) -> None:
        tmp = f"{path}.tmp.npz"
        np.savez(tmp, **self.arrays())
        os.replace(tmp, path)

    def load(self, path) -> None:
        if os.path.exists(path):
            self.restore(np.load(path))

    def line(self, skill: str, n: int) -> list[int] | None:
        return self._read(f"line\0{skill}\0{n}")

    def fact(self, sentence: str) -> str | None:
        row = self._read(f"fact\0{sentence}")
        return None if row is None else unpack_text(row)

    def teach(self, sentence: str, reply: str) -> bool:
        old = self.fact(sentence)
        ok = self._write(f"fact\0{sentence}", pack_text(reply))
        if ok and old != reply and self.found is not None:
            self.found.changed("fact", sentence)
        return ok

    def learn(self, skill: str, rows: list) -> bool:
        """A whole skill or none of it. A shorter skill taught over a longer one leaves the old extra lines behind."""
        checked = [Plug(lambda _, r=r: r, ROW, low=0, high=255).ask(skill) for r in rows]
        if not rows or any(r is None for r in checked):
            self.refused.append(f"skill {skill!r}: a line is not {ROW} numbers from 0 to 255")
            return False
        keys = [self._key(f"line\0{skill}\0{n}") for n in range(len(rows))]
        new = sum(self._home(k) is None for k in keys)
        if new > self.room():
            self.refused.append(f"memory has room for {self.room()} more items, skill {skill!r} needs {new}: not written")
            return False
        lines = [[int(round(float(x))) for x in r] for r in checked]
        differs = any(self.line(skill, n) != row for n, row in enumerate(lines))
        ok = all([self._write(f"line\0{skill}\0{n}", row) for n, row in enumerate(lines)])
        if differs and self.found is not None:
            self.found.changed("skill", skill)
        return ok


def words(sentence: str) -> list[str]:
    """A sentence in pieces: words, and each other mark on its own ("85?" is "85", "?"). A full stop, ? or ! at the very end is left out."""
    out = re.findall(r"\w+(?:'\w+)*|\[\w+\]|[^\w\s]", sentence.lower())
    while out and out[-1] in ".?!":
        out.pop()
    return out


def match(memory: SkillMemory, sentence: str) -> list[tuple[str, dict[int, str]]]:
    """The skills whose shape the sentence fits best, with what each hole took (one word each). Fixed words must be the same; the shape with most of
    them wins. More than one answer is an exact tie: the caller asks."""
    said, fits = words(sentence), []
    for skill, cells in memory.shapes():
        shape = words("".join(f" [{c - HOLE}] " if c >= HOLE else chr(c) for c in cells))
        if len(shape) != len(said):
            continue
        holes = [(re.fullmatch(r"\[(\d+)\]", s), w) for s, w in zip(shape, said)]
        if all(h or s == w for (h, w), s in zip(holes, shape)):
            fits.append((sum(h is None for h, _ in holes), skill, {int(h[1]): w for h, w in holes if h}))
    best = max((f[0] for f in fits), default=0)
    out: list[tuple[str, dict[int, str]]] = []
    for n, skill, inputs in fits:
        if n == best and (skill, inputs) not in out:
            out.append((skill, inputs))
    return out


def _frame(skill: str, inputs: dict[int, str | None], out: int = NO_SLOT) -> dict:
    slots: list[str | None] = [None] * SLOTS
    for k, v in inputs.items():
        slots[int(k)] = v or None
    return {"skill": skill, "line": 0, "slots": slots, "out": out}


def start(skill: str, inputs: list[str] | dict[int, str]) -> dict:
    """A new run. ``inputs``: what goes in which slot (a list fills slots 0, 1, ...)."""
    given = inputs if isinstance(inputs, dict) else dict(enumerate(inputs))
    return {"stack": [_frame(skill, given)], "steps": 0, "heard": {}, "recalls": []}


def pick(seed, n: int, size: int) -> int:
    """The ``n``th pick of a run: a whole number below ``size``. The same run picks the same again after a pause."""
    return random.Random(f"{seed}:{n}").randrange(size)


class _Stop(Exception):
    pass


def _piece(s: str, unit: int, end: int) -> tuple[str, str]:
    """(the piece taken, what is left)."""
    if unit == CHAR:
        return (s[0], s[1:]) if end == FRONT else (s[-1], s[:-1])
    words = s.split()
    if not words:
        return "", ""
    taken = words.pop(0 if end == FRONT else -1)
    return taken, " ".join(words)


def _fill(text: list[int], slots: list) -> str:
    out = []
    for c in text:
        if c >= HOLE:
            if slots[c - HOLE] is None:
                raise _Stop(f"the recall needs slot {c - HOLE}, which is empty")
            out.append(slots[c - HOLE])
        else:
            out.append(chr(c))
    return "".join(out)


def _fit(shape: list[int], reply: str) -> dict[int, str]:
    """Slots filled from the reply by the shape's fixed words; no position in the reply is assumed."""
    holes = [c - HOLE for c in shape if c >= HOLE]
    if len(set(holes)) != len(holes) or any(a >= HOLE and b >= HOLE for a, b in zip(shape, shape[1:])):
        raise _Stop("a reply shape may not have two holes side by side or one slot twice")
    found = re.fullmatch("".join("(.+?)" if c >= HOLE else re.escape(chr(c)) for c in shape), reply, flags=re.DOTALL)
    if found is None:
        raise _Stop(f"the reply {reply!r} does not fit the line's reply shape")
    return dict(zip(holes, found.groups()))


def _move(memory: SkillMemory, run: dict) -> dict | None:
    """One line. Returns a report when the run ends or pauses, else None."""
    frame = run["stack"][-1]
    slots, row = frame["slots"], memory.line(frame["skill"], frame["line"])
    if row is None:
        raise _Stop("there is no such line in memory")
    if memory.found is not None:
        memory.found.use(run, "skill", frame["skill"])
    (op, a, b, unit, end, target), text1, text2 = unpack(row)
    goto = frame["line"] + 1
    if op == SET:
        slots[a] = "".join(map(chr, text1)) or None
    elif op == TAKE:
        piece, rest = ("", "") if slots[a] is None else _piece(slots[a], unit, end)
        slots[a], slots[b] = rest or None, piece or None
    elif op == PUT:
        joined = (slots[a] or "") + (slots[b] or "") if end == FRONT else (slots[b] or "") + (slots[a] or "")
        if len(joined) > MAX_SLOT:
            raise _Stop(f"safety limit: a slot would hold more than {MAX_SLOT} characters")
        slots[b] = joined or None
    elif op == RECALL:
        sentence = _fill(text1, slots)
        reply = memory.fact(sentence)
        if reply is None:
            reply = run["heard"].get(sentence)
        if reply is None:
            return {"state": "ask", "question": sentence, "shape": "".join("[...]" if c >= HOLE else chr(c) for c in text2),
                    "skill": frame["skill"], "line": frame["line"], "slots": list(slots)}
        for k, v in _fit(text2, reply).items():
            slots[k] = v
        run["recalls"].append([sentence, reply, sentence in run["heard"]])      # for whoever watches
        if memory.found is not None:
            memory.found.use(run, "fact", sentence)
            if sentence in run.get("found", ()):
                memory.found.use(run, "found", sentence)
    elif op == QUIET:      # recall without asking: nothing held empties the slots
        sentence = _fill(text1, slots)
        reply = memory.fact(sentence)
        if reply is None:
            reply = run["heard"].get(sentence)
        fitted = {c - HOLE: None for c in text2 if c >= HOLE} if reply is None else _fit(text2, reply)
        for k, v in fitted.items():
            slots[k] = v
        if reply is not None and memory.found is not None:
            memory.found.use(run, "fact", sentence)
    elif op == KEEP:      # written with the heard facts, only if the run finishes
        if slots[a] is not None:
            run["heard"][_fill(text1, slots)] = slots[a]
    elif op == PICK:      # one word of a slot, or one whole number below the number in it
        held = (slots[a] or "").split()
        size = len(held) if unit == WORD else int(held[0]) if len(held) == 1 and held[0].isdigit() else 0
        if not size:
            slots[b] = None
        else:
            n = run["picks"] = run.get("picks", 0) + 1
            chosen = pick(run.get("seed", 0), n, size)
            slots[b] = held[chosen] if unit == WORD else str(chosen)
    elif op == IF_EMPTY:
        goto = target if slots[a] is None else goto
    elif op == IF_EQUAL:
        other = ("".join(map(chr, text1)) or None) if b == NO_SLOT else slots[b]
        goto = target if slots[a] == other else goto
    elif op == DO:
        if len(run["stack"]) >= MAX_DEPTH:
            raise _Stop(f"safety limit: more than {MAX_DEPTH} skills inside each other")
        inputs = {text2[i + 1]: slots[text2[i]] for i in range(0, len(text2), 2)}
        run["stack"].append(_frame("".join(map(chr, text1)), inputs, out=a))
        return None      # the caller moves on when the called skill stops
    elif op == STOP:
        value = slots[a]
        done = run["stack"].pop()
        if not run["stack"]:
            return {"state": "done", "value": value}
        run["stack"][-1]["slots"][done["out"]] = value
        run["stack"][-1]["line"] += 1
        return None
    else:
        raise _Stop(f"no move numbered {op}")
    frame["line"] = goto
    return None


def gap(memory: SkillMemory, report: dict) -> tuple[list[int], str] | None:
    """The question a run paused on, as its line's text and the one word put into it. None when the line has no hole, or more than one."""
    row = memory.line(report["skill"], report["line"])
    _, text, _ = unpack(row)
    holes = [c - HOLE for c in text if c >= HOLE]
    word = report["slots"][holes[0]] if len(holes) == 1 else None
    return None if word is None else (text, word)


def filled(text: list[int], word: str) -> str:
    """A line's one-hole text with ``word`` in the hole."""
    return "".join(word if c >= HOLE else chr(c) for c in text)


def step_on(memory: SkillMemory, run: dict) -> dict[str, Any]:
    """Run until it says something ("done"), needs a fact ("ask") or is stopped ("failed"). Facts are written only on "done"."""
    while True:
        where = run["stack"][-1]
        at = {"skill": where["skill"], "line": where["line"], "slots": list(where["slots"])}
        try:
            if run["steps"] >= MAX_STEPS:
                raise _Stop(f"safety limit: {MAX_STEPS} moves in one run")
            report = _move(memory, run)
        except (_Stop, IndexError) as e:
            return {"state": "failed", "reason": str(e), **at}
        if report is None or report["state"] != "ask":
            run["steps"] += 1
        if report is None:
            continue
        if report["state"] == "done":
            before = len(memory.refused)
            kept = 0
            for sentence, reply in run["heard"].items():
                if sentence in run.get("held", ()):
                    continue
                before_count = None if memory.found is None else memory.found._count("fact", sentence)
                if memory.teach(sentence, reply):
                    kept += 1
                    for u in run.get("used", ()):      # the reply used is the one now taught: its counter moves with it
                        if u[:2] == ["fact", sentence] and u[2] == before_count:
                            u[2] = memory.found._count("fact", sentence)
            report.update(steps=run["steps"], learned=kept, not_written=memory.refused[before:])
        return report


def answer(run: dict, report: dict, source) -> str | None:
    """Ask the source about the question the run paused on. It gets the whole report (question, shape, skill, line, slots) and answers with ``ROW`` numbers,
    checked by the plug. Returns why there is no usable answer (the run stays paused), or None: the run then goes on from the same line."""
    plug = Plug(source, ROW, low=0, high=HOLE - 1)
    row = plug.ask(report)
    if row is None:
        return plug.refused or "the source does not know"
    run["heard"][report["question"]] = unpack_text([int(round(float(x))) for x in row])
    return None
