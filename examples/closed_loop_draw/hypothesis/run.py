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
    """The hypothesis as her own skill lines. It is handed her record of this game as one text ("said answer said answer ...") and takes pieces from it."""
    slots = ["tag", "rec", "shown0", "shown1", "out", "tmp", "x", "p", "q", "u", "v", "w"]
    lines, labels = [], {}

    def jump(to):
        lines.append(["if_equal", "out", "[out]", to])

    def copy(src, dst):
        lines.append(["set", dst, ""])
        lines.append(["put", src, dst, "back"])

    def piece(name, dst, miss):
        if name.startswith("shown"):
            copy(name, dst)
        else:
            copy("rec", "tmp")
            if name.startswith("said"):
                for _ in range(2 * (int(name[4:]) - 1)):
                    lines.append(["take", "tmp", "x", "word", "front"])
                lines.append(["take", "tmp", dst, "word", "front"])
            else:
                for _ in range(2 * (int(name[4:] or 1) - 1) + 1):
                    lines.append(["take", "tmp", "x", "word", "back"])
                lines.append(["take", "tmp", dst, "word", "back"])
        lines.append(["if_empty", dst, miss])

    def work(f, dst, spare, miss):
        if f[0] == "say":
            lines.append(["set", dst, f[1]])
        elif f[0] == "copy":
            piece(f[1], dst, miss)
        else:
            args, rest = [], list(spare)
            for n in f[2]:
                a = rest.pop(0)
                if isinstance(n, str):
                    piece(n, a, miss)
                else:
                    work(n, a, rest, miss)
                args.append(a)
            lines.append(["do", f[1], [[a, i] for i, a in enumerate(args)], dst])
            lines.append(["if_empty", dst, miss])

    for n, ((depth, key), f) in enumerate(sorted(hyp.items(), key=lambda kv: -kv[0][0])):
        miss = f"next{n}"
        lines.append(["if_equal", "tag", key[0], len(lines) + 2])
        jump(miss)
        words = key[1]
        if not words:
            lines.append(["if_empty", "rec", len(lines) + 2])
            jump(miss)
        else:
            copy("rec", "tmp")
            for w in reversed(words):
                lines.append(["take", "tmp", "x", "word", "back"])
                lines.append(["if_equal", "x", w, len(lines) + 2])
                jump(miss)
                lines.append(["take", "tmp", "x", "word", "back"])
        work(f, "out", ["p", "q", "u", "v", "w"], "end")
        lines.append(["stop", "out"])
        labels[miss] = len(lines)
    labels["end"] = len(lines)
    lines.append(["set", "out", ""])
    lines.append(["stop", "out"])
    for line in lines:
        if isinstance(line[-1], str) and line[-1] in labels and line[0] in ("if_equal", "if_empty"):
            line[-1] = labels[line[-1]]
    return {"slots": slots, "lines": lines}


def skill_speaker(name, tag_of_skill):
    def speak(tag, shown, history):
        if tag != tag_of_skill:
            return None
        # a slot holds 256 characters, a long game does not fit: the skill is handed the places it can name (the first nine and the last three)
        kept = history if len(history) <= L.FRONT_PIECES + L.BACK_PIECES else history[:L.FRONT_PIECES] + history[-L.BACK_PIECES:]
        rec = " ".join(f"{s} {w}" for s, w in kept)
        rep = S.step_on(memory, S.start(name, {0: tag, 1: rec, 2: shown[0], 3: shown[1]}))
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
    say(f"\n== END [{l.tag}]: {l.tries} ideas tried, {l.to_new} got past replay into new games, {l.held_up} held up, {l.builds} ideas were built on a held one, {l.new} new games. Held hypothesis:")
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
            say(f"      e.g. {[(t[0], t[1], t[2], 'weights:' + t[3]) for t in with_it[0]['turns'][:6]]} shown {with_it[0]['shown']}")
say(f"\nworld: {world.new_games} new games, {world.replays} replays; {fillers.scorings} filler scorings against her record; {len(fillers.seen)} different held-skill runs; {time.time() - t0:.0f}s")
say(f"kept-back guard: {M.CHECKED}")
say(f"safety stop at {M.SAFETY} guesses hit in {world.stopped} games" if M.GUESSES is None else f"limit of {M.GUESSES} guesses")
say("DONE")
