"""Skills step 2 through the window's own loop (no screen), on a COPY of its memories: it writes into the folder it is given. argv: that folder.
The test teacher stands where the teacher session stands."""
import json
import random
import sys
from pathlib import Path

from examples.closed_loop_draw import fresh_window as F
from examples.closed_loop_draw.names_window import Talk
from examples.closed_loop_draw.skill_codec import assemble, assemble_shapes
from examples.closed_loop_draw.test_skills import SKILLS, teacher, unused_sum
from src.closed_loop import skills as S

F.bootstrap_im2col_gemm_runtime()
state = Path(sys.argv[1])
if (state / "names.npz").exists() and "window_state_" in str(state):
    raise SystemExit("this writes into the folder: give it a copy")
chat: list = []
asks: list = []


def new_talk() -> Talk:
    return Talk(json.loads((state / "session.json").read_text()), state, json.loads((state / "stall_gap.json").read_text()), lambda who, text: chat.append((who, text)))


def skill(name: str, *shapes: str, lines: bool = True) -> dict:
    d = json.loads((SKILLS / f"{name}.skill.json").read_text())
    return {"skill": name, "slots": d["slots"], "shapes": list(shapes or d["shapes"]), **({"lines": d["lines"]} if lines else {})}


def reply(talk: Talk, d: dict) -> None:
    (talk.drop / f"{talk.ask_name}.json").write_text(json.dumps(d))
    talk.tick()


def drive(talk: Talk, sentence: str, answer: dict | None = None) -> str:
    """Type a sentence and answer what is asked; give back what it said. ``answer``: for the first question that is not a column fact."""
    start = len(chat)
    talk.heard(sentence)
    for _ in range(2000):
        if talk.waiting:
            asks.append((talk.drop / f"{talk.ask_name}.question.txt").read_text().splitlines()[0])
            if talk.kind == "fact":
                reply(talk, {"say": teacher(talk.asked["question"])})
            else:
                reply(talk, answer or {"dont_know": True})
                answer = None
        elif talk.steps is not None:
            talk.tick()
        else:
            break
    said = [t for who, t in chat[start:] if who == "System says"]
    return said[-1] if said else ""


def show(start: int) -> None:
    for who, t in chat[start:]:
        if "boundary" not in t:
            print(f"   {who}: {t}")


talk = new_talk()
held = [w[4:] for w, i in talk.system.labels.words.items() if w.startswith("say:") and talk.speech.names.taught(i)]
probe = S.SkillMemory()
for row in assemble_shapes(skill("add", "what's [x] plus [y]?", "[x] + [y]"), "add"):
    probe.learn_shape(row)
shadow = [s for s in held if S.match(probe, s)]
numbers = [s for s in shadow if all(v.isdigit() for v in S.match(probe, s)[0][1].values())]
print(f"== held {len(held)} sentences; an add shape would also fit {len(shadow)}, {len(numbers)} of them with two numbers; e.g. {shadow[:6]}")

print("== b. a typed sum, nothing taught")
n = len(chat)
print("  ", repr(drive(talk, "what's 47 plus 85?", skill("add", "what's [x] plus [y]?"))))
show(n)
rng, right, tried = random.Random(5), 0, 0
for digits in (2, 4, 8, 20):
    for _ in range(5):
        while True:
            x, y = unused_sum(rng, digits, rng.randint(1, digits))
            if f"what's {x} plus {y}?" not in held:
                break
        tried += 1
        right += drive(talk, f"what's {x} plus {y}?") == str(int(x) + int(y))
print(f"   typed sums never seen: {right} of {tried} right")
print(f"   a held sum is still answered from memory, not by the skill: {not talk._route(numbers[0])}" if numbers else "   no held sum fits")

print("== c. a second shape, then a second skill")
for sentence, answer in (("58 + 67", skill("add", "[x] + [y]", lines=False)), ("say circle backwards", skill("reverse"))):
    n = len(chat)
    print("  ", repr(drive(talk, sentence, answer)))
    show(n)
print("  ", repr(drive(talk, "say banana backwards")))

print("== d. two shapes that tie")
drive(talk, "please mirror plum", skill("reverse", "please mirror [w]", lines=False))
for row in assemble_shapes(skill("add", "[x] mirror plum", lines=False), "add"):
    talk.skills.learn_shape(row)
n = len(chat)
print("  ", repr(drive(talk, "please mirror plum", {"use": "reverse"})))
show(n)

print("== e. fits no shape, not known")
n = len(chat)
drive(talk, "what colour is a quiet zeppelin?")
show(n)

print("== a sentence of the same shape that is not about numbers")
n = len(chat)
talk.heard("what's red plus blue?")
while talk.waiting:
    reply(talk, {"dont_know": True})
show(n)

print("== a second sentence while a run waits (empty skill memory, so that it has to ask)")
kept, talk.skills = talk.skills, S.SkillMemory()
add = skill("add")
talk.skills.learn("add", assemble({"slots": add["slots"], "lines": add["lines"]}))
for row in assemble_shapes(add, "add"):
    talk.skills.learn_shape(row)
n = len(chat)
talk.heard("what's 47 plus 85?")
talk.heard("what's 11 plus 11?")
show(n)
while talk.waiting:
    reply(talk, {"say": teacher(talk.asked["question"])})
print("   the first run still ended with", repr(chat[-1][1]))
talk.skills = kept
talk.skills.save(state / "skills.npz")

print("== f. restart")
talk = new_talk()
asks.clear()
print("  ", [drive(talk, s) for s in ("what's 47 plus 85?", "58 + 67", "say circle backwards")], "questions asked:", len(asks))
print(f"   skill memory used {talk.skills.model.covered} of {talk.skills.model.width}; refused: {talk.skills.refused}")
