"""First test (design section 9). usage: run.py WEIGHTS.npz SKILLS.npz SEED OUTDIR on|off"""
import hashlib, sys, time, json
from collections import Counter
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent), str(here.parents[2])]
import loop as L
import math_world as M
from skill_codec import assemble
from src.closed_loop import skills as S

weights, skills_path, seed, out, switch = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
log = open(out / f"seed{seed}_{switch}.txt", "w")
t0 = time.time()
def say(x):
    print(x, file=log, flush=True)

memory, pool = M.held_skills(skills_path)
say(f"seed {seed}, loop {switch}. HER POOL (frozen, both tasks): {pool}\nexcluded: {M.EXCLUDED}")
run_skill = M.skill_runner(memory)
world = M.MathWorld(weights, seed)
fillers = L.Fillers(pool, run_skill)
TAGS = ("number game", "take-away")
learners = [L.Learner(tag, world, fillers, say) for tag in TAGS]
for l in learners:
    l.warm_up()
if switch == "on":
    while not all(l.done for l in learners):
        for l in learners:
            if not l.done:
                l.step()
                say(f"    ({time.time() - t0:.0f}s, {l.new} new games used on {l.tag})")


def compile_skill(tag, hyp):
    """The hypothesis as her own skill lines. Slots: what she can notice."""
    slots = ["tag", "w1", "w2", "shown0", "shown1", "last", "out"]
    lines = []
    def jump(to):
        return ["if_equal", "out", "[out]", to]
    for (depth, key), f in sorted(hyp.items(), key=lambda kv: -kv[0][0]):
        tests = [("tag", key[0])]
        words = key[1]
        tests.append(("w1", words[-1] if words else None))
        if depth == 2:
            tests.append(("w2", words[-2] if len(words) > 1 else None))
        body = []
        if f[0] == "say":
            body = [["set", "out", f[1]]]
        elif f[0] == "copy":
            body = [["put", f[1], "out", "back"]]      # out is empty here, so out becomes the value
        else:
            body = [["do", f[1], [[n, i] for i, n in enumerate(f[2])], "out"]]
        body.append(["stop", "out"])
        start = len(lines)
        end = start + 2 * len(tests) + len(body)
        for k, (slot, want) in enumerate(tests):
            here_ = start + 2 * k
            if want is None:      # must be empty
                lines += [["if_empty", slot, here_ + 2], jump(end)]
            else:
                lines += [["if_equal", slot, want, here_ + 2], jump(end)]
        lines += body
    lines.append(["stop", "out"])
    return {"slots": slots, "lines": lines}


def skill_speaker(name, tag_of_skill):
    def speak(tag, shown, history):
        if tag != tag_of_skill:
            return None
        words = [w for _, w in history]
        given = {0: tag, 1: words[-1] if words else "", 2: words[-2] if len(words) > 1 else "", 3: shown[0], 4: shown[1],
                 5: history[-1][0] if history else ""}
        rep = S.step_on(memory, S.start(name, given))
        return rep.get("value") if rep["state"] == "done" else None
    return speak


def measure(games):
    n = len(games)
    guesses = sum(len(g["turns"]) for g in games) / n
    first = 100 * sum(g["solved"] and len(g["turns"]) == 1 for g in games) / n
    solved = 100 * sum(g["solved"] for g in games) / n
    return guesses, first, solved


named = {}
for l in learners:
    say(f"\n== END [{l.tag}]: {l.tries} ideas tried, {l.new} new games. Held hypothesis:")
    if not l.hyp:
        say("   nothing")
        continue
    for (depth, key), f in l.hyp.items():
        say(f"   situation tag={key[0]!r} last answers={list(key[1])}: {L.show(f)}")
    _, games = l.play(200, l.hyp)
    share = sum(t[2] == "hypothesis" for g in games for t in g["turns"]) / sum(len(g["turns"]) for g in games)
    say(f"   share of choices it makes (200 new games): {share:.2f}")
    if share < L.KEEP_SHARE:
        say(f"   NOT A SKILL: below the share of {L.KEEP_SHARE}")
    spec = compile_skill(l.tag, l.hyp)
    name = "n" + hashlib.sha256(json.dumps(spec).encode()).hexdigest()[:8]
    assert memory.learn(name, assemble(spec)), memory.refused
    check = world.new_cases(l.tag, 200)
    a = world.play(check, L.speaker(l.hyp, fillers), replay=True)
    b = world.play(check, skill_speaker(name, l.tag), replay=True)
    same = sum([t[:3] for t in x["turns"]] == [t[:3] for t in y["turns"]] for x, y in zip(a, b))
    say(f"   written into her memory as skill {name} ({len(spec['lines'])} lines); plays the same as the hypothesis in {same} of 200 games")
    say("   lines: " + json.dumps(spec["lines"]))
    named[l.tag] = (name, share >= L.KEEP_SHARE)

say("\n== TEST: the same new cases with the skill and with it taken out (the control); problems and ranges not used in forming")
for tag, ranges in (("number game", ((0, 50), (20, 80), (0, 100))), ("take-away", ((None, None),))):
    for lo, hi in ranges:
        cases = world.test_cases(tag, 500, lo, hi)
        base = world.play(cases, lambda *a: None)
        label = f"{tag}" + (f" {lo} to {hi}" + (" (never practised or formed on)" if (lo, hi) in M.UNSEEN else "") if lo is not None else "")
        g, f, s = measure(base)
        say(f"  {label}: without  guesses {g:.2f}, first guess right {f:.1f}%, solved {s:.1f}%")
        if tag in named:
            with_it = world.play(cases, skill_speaker(named[tag][0], tag), replay=True)
            g, f, s = measure(with_it)
            turns = [t for x in with_it for t in x["turns"]]
            spoke = [t for t in turns if t[2] == "hypothesis"]
            differ = sum(t[0] != t[3] for t in spoke)
            say(f"  {label}: with     guesses {g:.2f}, first guess right {f:.1f}%, solved {s:.1f}%; skill made {len(spoke)} of {len(turns)} choices, "
                f"{differ} of them unlike what the weights would have said")
            say(f"      e.g. {[(t[0], t[1], t[2], 'weights:' + t[3]) for t in with_it[0]['turns']]} shown {with_it[0]['shown']}")
say(f"\nworld: {world.new_games} new games, {world.replays} replays; {len(fillers.seen)} different held-skill runs; {time.time() - t0:.0f}s")
say("DONE")
