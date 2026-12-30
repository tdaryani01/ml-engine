"""Cover something she was told, let her guess it by walking from there, keep the route that works as a skill. Made-up words only.

usage: python -m examples.closed_loop_draw.cover_guess [copies]

Written before the first run.
Worlds (60 things, facts: eat, live, friend; eat is the one covered):
  A  hidden families share eat and live; friend is anyone         expect: keeps  live f, live b, eat f
  B  a thing eats what its friend eats                            expect: keeps  friend f, eat f
  C  nothing predicts eat                                         expect: keeps nothing
40 things are learned (20 to find routes, 20 to decide whether to keep), 20 more are told everything but eat and scored once.
Keep a route if it beats guessing the commonest word on the 20 deciding things by more than the most any of 30 separate C worlds reached.
Pass: in A and B the kept route beats commonest and random wandering on the 20 new things in 9 of 10; the expected route in 8 of 10; A's route is no
better than commonest in B; C keeps nothing in 9 of 10. A's score on new things should be well under 100%: a walk can land on another untold thing."""
from __future__ import annotations

import collections
import random
import sys

from examples.closed_loop_draw.links import as_skill, hear
from examples.closed_loop_draw.skill_codec import assemble, assemble_shapes
from src.closed_loop import skills as S

FORMS = ["what does {} eat?", "where does {} live?", "who is {}'s friend?"]
EAT, LIVE, FRIEND = 0, 1, 2
NAMES = ["eat", "live", "friend"]
STEPS = [(f, w) for f in range(3) for w in "fb"]
ROUTES = [(a,) for a in STEPS] + [(a, b) for a in STEPS for b in STEPS] + [(a, b, c) for a in STEPS for b in STEPS for c in STEPS]
WALKS = 200      # picked: random walks tried from each covered sentence
SHARED, FRIENDLY = ((LIVE, "f"), (LIVE, "b"), (EAT, "f")), ((FRIEND, "f"), (EAT, "f"))


def made_up(rng, n: int) -> list[str]:
    out: list[str] = []
    while len(out) < n:
        w = "".join(rng.choice("bdfgklmnprstvz") + rng.choice("aeiou") for _ in range(2)) + rng.choice("bdgkmnp")
        if w not in out:
            out.append(w)
    return out


def world(kind: str, seed: int) -> dict:
    rng = random.Random(f"{kind}:{seed}")
    words = made_up(rng, 72)
    things, foods, places = words[:60], words[60:66], words[66:]
    rng.shuffle(things)
    learned, test = things[:40], things[40:]
    facts: dict[tuple[int, str], str] = {}
    family = {t: i % 6 for i, t in enumerate(things)}
    for t in things:
        facts[LIVE, t] = places[family[t]] if kind == "A" else rng.choice(places)
        facts[EAT, t] = foods[family[t]] if kind == "A" else rng.choice(foods)
        facts[FRIEND, t] = rng.choice([u for u in learned if u != t])
    if kind == "B":
        anchors = learned[:]
        rng.shuffle(anchors)
        anchors = anchors[:12]
        for i, a in enumerate(anchors):
            facts[EAT, a] = foods[i % 6]
            facts[FRIEND, a] = anchors[(i + 6) % 12]      # the other anchor that eats the same
        for t in things:
            if t not in anchors:
                facts[FRIEND, t] = rng.choice(anchors)
                facts[EAT, t] = facts[EAT, facts[FRIEND, t]]
    order = learned[:]
    rng.shuffle(order)
    heard = {k: v for k, v in facts.items() if k[0] != EAT or k[1] in learned}
    links = collections.defaultdict(list)
    for (f, t), r in heard.items():
        links[f, r].append(t)
    return {"seed": seed, "things": things, "facts": facts, "heard": heard, "links": links, "find": order[:20], "check": order[20:], "test": test}


def step(w: dict, form: int, way: str, cur: str, covered: str) -> list[str]:
    """Where one step can go, each as likely as the others. The covered fact and its way back are not there."""
    if way == "f":
        r = None if (form, cur) == (EAT, covered) else w["heard"].get((form, cur))
        return [] if r is None else [r]
    return [t for t in w["links"].get((form, cur), []) if (form, t) != (EAT, covered)]


def chances(w: dict, route, x: str) -> dict[str, float]:
    """Exactly how often one walk of ``route`` from ``x`` ends on each word."""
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
    return sum(chances(w, route, x).get(w["facts"][EAT, x], 0.0) for x in things) / len(things)


def commonest(w: dict, things: list[str], rng) -> float:
    got = 0.0
    for x in things:
        seen = collections.Counter(v for (f, t), v in w["heard"].items() if f == EAT and t != x)
        best = [v for v, n in seen.items() if n == max(seen.values())]
        got += (w["facts"][EAT, x] in best) / len(best)
    return got / len(things)


def discover(w: dict) -> dict:
    """Routes that once landed on a covered word are the candidates; the best on the finding things, shortest among equals."""
    rng = random.Random(f"walk:{w['seed']}")
    found = set()
    for x in w["find"]:
        for _ in range(WALKS):
            route, cur = rng.choice(ROUTES), x
            for form, way in route:
                to = step(w, form, way, cur, x)
                cur = rng.choice(to) if to else None
                if cur is None:
                    break
            if cur == w["facts"][EAT, x]:
                found.add(route)
    scored = sorted(((round(score(w, r, w["find"]), 9), -len(r), rng.random(), r) for r in sorted(found)), reverse=True)
    best = scored[0][3]
    return {"route": best, "candidates": len(found), "tied": sum(s[:2] == scored[0][:2] for s in scored),
            "margin": score(w, best, w["check"]) - commonest(w, w["check"], rng),
            "test": score(w, best, w["test"]), "commonest": commonest(w, w["test"], rng),
            "random": sum(score(w, r, w["test"]) for r in ROUTES) / len(ROUTES)}


def as_she_would(w: dict, route) -> tuple[int, int]:
    """The kept route as skill lines in a real memory, run by the skill runner on the new things. (runs that match the stand-in, runs)."""
    memory = S.SkillMemory()
    for (form, thing), reply in w["heard"].items():
        assert hear(memory, FORMS, form, thing, reply), memory.refused[-1:]
    skill = as_skill(FORMS, list(route), FORMS[EAT], "guess-eat")
    assert memory.learn(skill["skill"], assemble(skill)), memory.refused[-1:]
    for row in assemble_shapes(skill, skill["skill"]):
        assert memory.learn_shape(row)
    same = 0
    for i, x in enumerate(w["test"]):
        (name, inputs), = S.match(memory, FORMS[EAT].format(x))
        run = S.start(name, inputs)
        run["seed"] = i
        report = S.step_on(memory, run)
        cur, picks = x, 0
        for form, way in route:
            to = step(w, form, way, cur, x) if cur else []
            if way == "b" and to:
                picks += 1
                cur = to[S.pick(i, picks, len(to))]
            else:
                cur = to[0] if to else None
        same += report["state"] == "done" and report["value"] == (cur or "nothing")
    return same, len(w["test"])


def said(route) -> str:
    return ", ".join(f"{NAMES[f]} {w}" for f, w in route)


def main(copies: int) -> None:
    bar = max(discover(world("C", 1000 + i))["margin"] for i in range(30))
    print(f"keep bar (most a world with nothing in it reached over commonest): {bar:+.0%}")
    in_b = []
    for kind in "ABC":
        for i in range(copies):
            w = world(kind, i)
            d = discover(w)
            kept = d["margin"] > bar
            line = f"{kind}{i}: {'keeps ' + said(d['route']) if kept else 'keeps nothing'}  ({d['candidates']} candidates, {d['tied']} tied)"
            if kept:
                line += f" | new things {d['test']:.0%}, commonest {d['commonest']:.0%}, random {d['random']:.0%}"
                if i == 0:
                    line += " | in her runner: %d of %d same" % as_she_would(w, d["route"])
            print(line, flush=True)
        if kind == "B":
            in_b = [(score(w, SHARED, w["test"]), commonest(w, w["test"], random.Random(0))) for w in (world("B", i) for i in range(copies))]
    print("A's route in B (route, commonest): " + "  ".join(f"{a:.0%}/{c:.0%}" for a, c in in_b))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
