"""Name a thing from three words that go with it, by walking her own facts, with a "check another clue" step she may or may not use.

usage: python -m examples.closed_loop_draw.clues real_facts.json

Given: the ways back (links) and one more step, "ask form F about the current word; go on only if clue J is in the reply, else start again".
Hers to find, by trial and score: whether to check at all, which sentence to ask, which clue, how many times, in what order. Useless choices
(wrong sentence, re-checking the clue she started from) stay in.

Written before the first run. Every fact stays in memory; only the QUESTIONS are split (find / check / test), ladder forced into test.
Expect: the kept route is "back usually, check usually clue 2, check usually clue 3" (order of the checks free), over 90% on new things,
and ladder right. Without checks: about 10-20%. Triples taken from three different things: she should mostly find no answer."""
from __future__ import annotations

import collections
import json
import random
import sys

from examples.closed_loop_draw.links import hear_words
from examples.closed_loop_draw.skill_codec import assemble, assemble_shapes
from src.closed_loop import skills as S

NAMES = ["usually", "kind", "means", "same as"]
OPS = [(w, f, 0) for w in "fb" for f in range(4)] + [("c", f, j) for f in range(4) for j in range(3)]
LONGEST, WALKS, SPLITS = 4, 1500, 5      # picked
ASKED = "what is {}, {} and {}?"


def load(path: str) -> dict:
    data = json.load(open(path))
    heard = {(f, t): r for f, t, r in data["facts"]}
    links = collections.defaultdict(list)
    for (f, t), words in heard.items():
        for w in words:
            links[f, w].append(t)
    return {"forms": data["forms"], "heard": heard, "links": links, "things": sorted(t for (f, t), r in heard.items() if f == 0 and len(r) == 3)}


def chances(w: dict, route, clues) -> dict[str, float]:
    """How often one try ends on each word; the tries that fail a check are missing from the total."""
    at = {clues[0]: 1.0}
    for way, form, j in route:
        nxt: dict[str, float] = collections.defaultdict(float)
        for cur, p in at.items():
            if way == "c":
                if clues[j] in w["heard"].get((form, cur), []):
                    nxt[cur] += p
                continue
            to = (w["heard"] if way == "f" else w["links"]).get((form, cur), [])
            for u in to:
                nxt[u] += p / len(to)
        at = nxt
    return at


def answers(w: dict, route, clues) -> dict[str, float]:
    at = chances(w, route, clues)
    total = sum(at.values())
    return {u: p / total for u, p in at.items()} if total else {}


def score(w: dict, route, questions) -> float:
    return sum(answers(w, route, c).get(x, 0.0) for x, c in questions) / len(questions)


def has_all(w: dict, thing: str, clues) -> bool:
    return all(c in w["heard"].get((0, thing), []) for c in clues)


def true_score(w: dict, route, questions) -> float:
    """Right when the thing named really has all three words."""
    return sum(sum(p for u, p in answers(w, route, c).items() if has_all(w, u, c)) for _, c in questions) / len(questions)


def split(w: dict, seed: int) -> tuple[list, list, list]:
    rng = random.Random(f"split:{seed}")
    things = [t for t in w["things"] if t != "ladder"]
    rng.shuffle(things)
    asked = [(t, rng.sample(w["heard"][0, t], 3)) for t in things + ["ladder"]]
    n = len(asked) // 3
    return asked[:n], asked[n:2 * n], asked[2 * n:]


def discover(w: dict, find, check, seed: int) -> dict:
    rng = random.Random(f"walk:{seed}")
    found = set()
    for x, clues in find:
        for _ in range(WALKS):
            route = tuple(rng.choice(OPS) for _ in range(rng.randint(1, LONGEST)))
            cur = clues[0]
            for way, form, j in route:
                if way == "c":
                    if clues[j] not in w["heard"].get((form, cur), []):
                        cur = None
                else:
                    to = (w["heard"] if way == "f" else w["links"]).get((form, cur), [])
                    cur = rng.choice(to) if to else None
                if cur is None:
                    break
            if cur == x:
                found.add(route)
    ranked = sorted(((round(score(w, r, find), 9), -len(r), rng.random(), r) for r in sorted(found)), reverse=True)
    plain = [r for *_, r in ranked if all(op[0] != "c" for op in r)]
    return {"route": ranked[0][3], "plain": plain[0] if plain else None, "candidates": len(found), "checked": score(w, ranked[0][3], check)}


def said(route) -> str:
    return ", ".join(f"check {NAMES[f]} clue {j + 1}" if way == "c" else f"{'forward' if way == 'f' else 'back'} {NAMES[f]}" for way, f, j in route)


def in_turn(forms: list[str], route, name: str = "name-it") -> dict:
    """A route of one step back and then checks: the things that have clue 1 are tried once each, in the order learned, counted with her own
    "add" skill; "nothing" when none is left. So she stops by herself, with no picked number of tries."""
    form = route[0][1]
    lines: list[list] = [["set", "k", "0"], ["set", "step", "1"], ["quiet", f"count {form} [a]", "[n]"], ["if_empty", "n", 0]]
    none = [3]      # lines that jump to "nothing"
    again = len(lines)
    none.append(len(lines))
    lines += [["if_equal", "k", "[n]", 0], ["quiet", f"link {form} [a] [k]", "[cur]"], ["do", "add", [["k", 0], ["step", 1]], "k"]]
    for _, f, j in route[1:]:
        lines.append(["quiet", forms[f].format("[cur]"), "[rest]"])
        top = len(lines)
        lines += [["if_empty", "rest", again], ["take", "rest", "one", "word", "front"],
                  ["if_equal", "one", f"[{'abc'[j]}]", top + 4], ["if_equal", "one", "[one]", top]]
    lines.append(["stop", "cur"])
    for i in none:
        lines[i][-1] = len(lines)
    lines += [["set", "cur", "nothing"], ["stop", "cur"]]
    return {"skill": name, "slots": ["a", "b", "c", "cur", "step", "n", "k", "rest", "one"],
            "shapes": [ASKED.format("[a]", "[b]", "[c]")], "lines": lines}


def as_skill(forms: list[str], route, name: str = "name-it") -> dict:
    """The route as ordinary skill lines. Slots a, b, c are the clues. A failed step goes back to the start and picks again."""
    if route[0][0] == "b" and all(way == "c" for way, _, _ in route[1:]):
        return in_turn(forms, route, name)
    lines: list[list] = [["set", "cur", ""], ["put", "a", "cur", "back"]]
    for i, (way, form, j) in enumerate(route):
        if way == "c":      # is clue j one of the words said about cur?
            lines.append(["quiet", forms[form].format("[cur]"), "[rest]"])
            top = len(lines)
            lines += [["if_empty", "rest", 0], ["take", "rest", "one", "word", "front"],
                      ["if_equal", "one", f"[{'abc'[j]}]", top + 4], ["if_equal", "one", "[one]", top]]
            continue
        if way == "f":
            lines += [["quiet", forms[form].format("[cur]"), "[rest]"], ["pick", "rest", "nxt", "word"]]
        else:
            lines += [["quiet", f"count {form} [cur]", "[n]"], ["if_empty", "n", 0], ["pick", "n", "k", "number"],
                      ["quiet", f"link {form} [cur] [k]", "[nxt]"]]
        lines += [["set", "cur", ""], ["put", "nxt", "cur", "back"], ["if_empty", "cur", 0]]
    lines.append(["stop", "cur"])
    return {"skill": name, "slots": ["a", "b", "c", "cur", "nxt", "n", "k", "rest", "one"][:S.SLOTS],
            "shapes": [ASKED.format("[a]", "[b]", "[c]")], "lines": lines}


def teach(memory, w: dict, route) -> None:
    used = {form for _, form, _ in route}
    for (form, thing), reply in w["heard"].items():
        if form in used:
            assert hear_words(memory, w["forms"], form, thing, reply), memory.refused[-1:]
    skill = as_skill(w["forms"], route)
    assert memory.learn(skill["skill"], assemble(skill)), memory.refused[-1:]
    for row in assemble_shapes(skill, skill["skill"]):
        assert memory.learn_shape(row)


def run_it(memory, clues, seed: int) -> str:
    run = S.start("name-it", list(clues))
    run["seed"] = seed
    report = S.step_on(memory, run)
    return report["value"] if report["state"] == "done" else f"no answer ({report['reason'].split(':')[0]})"


def main(path: str) -> None:
    w = load(path)
    print(f"{len(w['things'])} things with three words")
    got = []
    for seed in range(SPLITS):
        find, check, test = split(w, seed)
        d = discover(w, find, check, seed)
        d["test"], d["test_plain"] = true_score(w, d["route"], test), true_score(w, d["plain"], test) if d["plain"] else 0.0
        got.append(d)
        print(f"split {seed}: {said(d['route'])} | new things {d['test']:.0%}, best without a check {d['test_plain']:.0%}"
              f" | {d['candidates']} candidates", flush=True)
    route = got[0]["route"]
    memory = S.SkillMemory()
    memory.grow(3072)
    teach(memory, w, route)
    test = split(w, 0)[2]
    real = [run_it(memory, c, i) for i, (_, c) in enumerate(test)]
    print(f"in her runner, {len(test)} new questions: {sum(has_all(w, u, c) for u, (_, c) in zip(real, test))} right")
    for clues in (["tall", "long", "wooden"], ["wooden", "long", "tall"], ["long", "wooden", "tall"], ["wooden", "long", "hard"],
                  ["small", "wooden", "sweet"]):
        said_ = collections.Counter(run_it(memory, clues, i) for i in range(10))
        print(f"  {ASKED.format(*clues)}  {dict(said_)}  (has all three: {[t for t in w['things'] if has_all(w, t, clues)]})")
    rng = random.Random("mixed")
    mixed = []
    while len(mixed) < 40:
        c = [rng.choice(w["heard"][0, t]) for t in rng.sample(w["things"], 3)]
        if len(set(c)) == 3 and not any(has_all(w, t, c) for t in w["things"]):
            mixed.append(c)
    out = [run_it(memory, c, i) for i, c in enumerate(mixed)]
    print(f"40 triples nothing has: {sum(o.startswith('no answer') for o in out)} no answer; others {[o for o in out if not o.startswith('no answer')][:5]}")


if __name__ == "__main__":
    main(sys.argv[1])
