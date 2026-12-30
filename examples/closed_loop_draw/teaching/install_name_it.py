import json, sys, random
from examples.closed_loop_draw import clues as C
from examples.closed_loop_draw.skill_codec import assemble
from src.closed_loop import skills as S
w = C.load(sys.argv[2])
m = S.SkillMemory(); m.load(sys.argv[1])
route = (("b", 0, 0), ("c", 0, 1), ("c", 0, 2))      # the route she kept on all five splits
skill = C.in_turn(w["forms"], route)
assert m.learn(skill["skill"], assemble(skill)), m.refused[-1:]
m.save(sys.argv[1])
if len(sys.argv) > 3:
    asked = [(t, random.Random(t).sample(w["heard"][0, t], 3)) for t in w["things"]]
    out = [C.run_it(m, c, 0) for _, c in asked]
    print(f"{len(asked)} questions with an answer: {sum(C.has_all(w, o, c) for o, (_, c) in zip(out, asked))} right")
    rng, mixed = random.Random("mixed"), []
    while len(mixed) < 40:
        c = [rng.choice(w["heard"][0, t]) for t in rng.sample(w["things"], 3)]
        if len(set(c)) == 3 and not any(C.has_all(w, t, c) for t in w["things"]):
            mixed.append(c)
    mixed += [["blorp", "tall", "long"]]
    import collections, time
    t0 = time.time()
    print("questions with none:", collections.Counter(C.run_it(m, c, 0) for c in mixed), f"{(time.time() - t0) / len(mixed):.1f} s each")
out = C.run_it(m, ["tall", "long", "wooden"], 0)
print("ladder test:", out)
sys.exit(0 if out == "ladder" else 1)
