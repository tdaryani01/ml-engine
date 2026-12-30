"""The cover-and-guess walk on her real facts. Replies are often several words: a forward step takes one of them, and each word gets its own way back.

usage: python -m examples.closed_loop_draw.cover_real real_facts.json

Written before the first run. Target "what kind of thing is X?": expect a route through "usually" (usually f, usually b, kind f), right on 40-60% of
new things against about 30% for the commonest word. Target "what is X usually?": expect little or nothing kept."""
from __future__ import annotations

import collections
import json
import random
import sys

from examples.closed_loop_draw.links import hear_words
from examples.closed_loop_draw.skill_codec import assemble, assemble_shapes
from examples.closed_loop_draw.links import as_word_skill
from src.closed_loop import skills as S

NAMES = ["usually", "kind", "means", "same as"]
WALKS = 300      # picked
SPLITS, SHUFFLES = 10, 30


def world(facts: dict, target: int, seed: int, shuffle: bool = False) -> dict:
    rng = random.Random(f"{target}:{seed}:{shuffle}")
    things = sorted(t for f, t in facts if f == target)
    if shuffle:      # the covered replies change owners: nothing should predict them any more
        replies = [facts[target, t] for t in things]
        rng.shuffle(replies)
        facts = {**facts, **{(target, t): r for t, r in zip(things, replies)}}
    rng.shuffle(things)
    n = len(things) // 3
    test, find, check = things[:n], things[n:2 * n], things[2 * n:]
    heard = {k: v for k, v in facts.items() if not (k[0] == target and k[1] in test)}
    links = collections.defaultdict(list)
    for (f, t), words in heard.items():
        for w in words:
            links[f, w].append(t)
    return {"seed": seed, "target": target, "facts": facts, "heard": heard, "links": links, "find": find, "check": check, "test": test}


def step(w: dict, form: int, way: str, cur: str, covered: str) -> list[str]:
    if way == "f":
        return [] if (form, cur) == (w["target"], covered) else w["heard"].get((form, cur), [])
    return [t for t in w["links"].get((form, cur), []) if (form, t) != (w["target"], covered)]


def chances(w: dict, route, x: str) -> dict[str, float]:
    at = {x: 1.0}
    for form, way in route:
        nxt: dict[str, float] = collections.defaultdict(float)
        for cur, p in at.items():
            to = step(w, form, way, cur, x)
            for u in to:
                nxt[u] += p / len(to)
        at = nxt
    return at


def score(w: dict, route, things: list[str]) -> float:
    """One walk: right when it ends on a word of the covered reply."""
    return sum(sum(p for u, p in chances(w, route, x).items() if u in w["facts"][w["target"], x]) for x in things) / len(things)


def commonest(w: dict, things: list[str]) -> float:
    got = 0.0
    for x in things:
        seen = collections.Counter(u for (f, t), r in w["heard"].items() if f == w["target"] and t != x for u in r)
        best = [u for u, n in seen.items() if n == max(seen.values())]
        got += sum(u in w["facts"][w["target"], x] for u in best) / len(best)
    return got / len(things)


def discover(w: dict, routes: list) -> dict:
    rng = random.Random(f"walk:{w['seed']}")
    found = set()
    for x in w["find"]:
        for _ in range(WALKS):
            route, cur = rng.choice(routes), x
            for form, way in route:
                to = step(w, form, way, cur, x)
                cur = rng.choice(to) if to else None
                if cur is None:
                    break
            if cur in w["facts"][w["target"], x]:
                found.add(route)
    scored = sorted(((round(score(w, r, w["find"]), 9), -len(r), rng.random(), r) for r in sorted(found)), reverse=True)
    if not scored:
        return {"route": None, "margin": -1.0, "test": 0.0, "commonest": commonest(w, w["test"]), "candidates": 0}
    best = scored[0][3]
    return {"route": best, "candidates": len(found), "margin": score(w, best, w["check"]) - commonest(w, w["check"]),
            "test": score(w, best, w["test"]), "commonest": commonest(w, w["test"])}


def as_she_would(w: dict, forms: list[str], route) -> tuple[int, int]:
    memory = S.SkillMemory()
    memory.grow(3072)
    used = {form for form, _ in route}      # only what the route reads: all of it would not fit the memory
    for (form, thing), reply in w["heard"].items():
        if form not in used:
            continue
        assert hear_words(memory, forms, form, thing, reply), memory.refused[-1:]
    skill = as_word_skill(forms, list(route), forms[w["target"]], "guess")
    assert memory.learn(skill["skill"], assemble(skill)), memory.refused[-1:]
    for row in assemble_shapes(skill, skill["skill"]):
        assert memory.learn_shape(row)
    same = 0
    for i, x in enumerate(w["test"]):
        run = S.start(skill["skill"], [x])
        run["seed"] = i
        report = S.step_on(memory, run)
        cur, picks = x, 0
        for form, way in route:
            to = step(w, form, way, cur, x) if cur else []
            if to:
                picks += 1
                cur = to[S.pick(i, picks, len(to))]
            else:
                cur = None
        same += report["state"] == "done" and report["value"] == (cur or "nothing")
    return same, len(w["test"])


def said(route) -> str:
    return ", ".join(f"{NAMES[f]} {way}" for f, way in route)


def main(path: str) -> None:
    data = json.load(open(path))
    facts = {(f, t): r for f, t, r in data["facts"]}
    moves = [(f, way) for f in range(len(data["forms"])) for way in "fb"]
    routes = [(a,) for a in moves] + [(a, b) for a in moves for b in moves] + [(a, b, c) for a in moves for b in moves for c in moves]
    for target in [int(a) for a in sys.argv[2:]] or (1, 0):
        bar = sorted(discover(world(facts, target, i, shuffle=True), routes)["margin"] for i in range(SHUFFLES))[-2]      # picked: one shuffle may pass
        print(f"== covering '{data['forms'][target]}'  keep bar from {SHUFFLES} shuffled copies: {bar:+.0%}", flush=True)
        got = [discover(world(facts, target, i), routes) for i in range(SPLITS)]
        for i, d in enumerate(got):
            print(f"  split {i}: {'keeps' if d['margin'] > bar else 'drops'} {said(d['route'])} | new things {d['test']:.0%} vs commonest {d['commonest']:.0%}"
                  f" | {d['candidates']} candidates")
        kept = [d for d in got if d["margin"] > bar]
        print(f"  kept {len(kept)} of {SPLITS} | mean on new things {sum(d['test'] for d in got) / SPLITS:.0%} vs commonest {sum(d['commonest'] for d in got) / SPLITS:.0%}"
              f" | routes: {collections.Counter(said(d['route']) for d in got).most_common(3)}")
        if kept:
            print("  in her runner: %d of %d same" % as_she_would(world(facts, target, got.index(kept[0])), data["forms"], kept[0]["route"]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
