"""Skills, step 1. The test teacher answers only the one-column fact it is asked; all the walking is the system's."""
import json
import random
from pathlib import Path

import pytest

from examples.closed_loop_draw.skill_codec import SkillSource, assemble, assemble_shapes
from src.closed_loop import skills as S

SKILLS = Path(__file__).parent / "skills"
KEPT = {(2, 7), (3, 5), (6, 4), (8, 3), (9, 6)}      # the owner's own test sums, never used here
COLUMNS = [(a, b, c) for a in range(10) for b in range(10) for c in (0, 1) if (a, b) not in KEPT and (b, a) not in KEPT]


def column_fact(a: int, b: int, c: int) -> tuple[str, str]:
    return f"add {a} and {b} carry {c}", f"write {(a + b + c) % 10} carry {(a + b + c) // 10}"


def teacher(question: str) -> str:
    w = question.split()
    return column_fact(int(w[1]), int(w[3]), int(w[5]))[1]


def learned(*names: str, memory: S.SkillMemory | None = None) -> S.SkillMemory:
    m = memory or S.SkillMemory()
    for n in names:
        assert m.learn(n, SkillSource(SKILLS)(n)), m.refused
    return m


def as_source(reply):
    """A sentence -> reply function, put behind the plug: it is handed the run's report and answers in numbers."""
    return lambda report: S.pack_text(reply(report["question"]))


def drive(memory, skill, inputs, source=None):
    """The plug's side: answer what is asked, through saved-and-reloaded run state, until the run ends."""
    run, asked = S.start(skill, inputs), []
    while True:
        r = S.step_on(memory, run)
        if r["state"] != "ask" or source is None:
            return r, asked
        asked.append(r["question"])
        run = json.loads(json.dumps(run))      # nothing but plain data has to survive the pause
        assert S.answer(run, r, as_source(source)) is None


def unused_sum(rng: random.Random, n: int, m: int) -> tuple[str, str]:
    """Two numbers of n and m digits whose columns never use a kept pair."""
    while True:
        x, y = (str(rng.randrange(10 ** (k - 1) if k > 1 else 0, 10 ** k)) for k in (n, m))
        width = max(n, m)
        if not any((int(a), int(b)) in KEPT or (int(b), int(a)) in KEPT for a, b in zip(x.zfill(width), y.zfill(width))):
            return x, y


def test_asks_for_column_facts_as_it_meets_them():
    m = learned("add")
    r, asked = drive(m, "add", ["47", "85"], teacher)
    assert (r["value"], asked) == ("132", ["add 7 and 5 carry 0", "add 4 and 8 carry 1"])
    assert m.fact("add 7 and 5 carry 0") == "write 2 carry 1" and m.fact("add 1 and 1 carry 0") is None


def test_sums_it_never_saw_with_the_source_off():
    m, rng = learned("add"), random.Random(1)
    for c in COLUMNS:
        assert m.teach(*column_fact(*c))
    pairs = [unused_sum(rng, n, rng.randint(1, n)) for n in (2, 4, 8, 20) for _ in range(5)] + [("999", "1"), ("1", "999")]
    for x, y in pairs:
        r, _ = drive(m, "add", [x, y])
        assert r.get("value") == str(int(x) + int(y)), (x, y, r)


def test_a_wrong_line_and_a_wrong_fact_give_the_predicted_wrong_answers():
    broken = json.loads((SKILLS / "add.skill.json").read_text())
    broken["lines"][10] = ["if_equal", "c", "[c]", 0]      # back to "carry is 0": every carry is lost, the last one too
    m = S.SkillMemory()
    assert m.learn("add", assemble(broken))
    for x, y, predicted in (("47", "85", "22"), ("999", "1", "990")):
        assert drive(m, "add", [x, y], teacher)[0]["value"] == predicted
    m = learned("add")
    assert m.teach("add 7 and 5 carry 0", "write 3 carry 1")
    assert drive(m, "add", ["47", "85"], teacher)[0]["value"] == "133"


def test_other_skills_need_no_new_move():
    m = learned("reverse", "command")
    assert drive(m, "reverse", ["circle"])[0]["value"] == "elcric"
    assert drive(m, "command", ["back cat"])[0]["value"] == "tac"
    assert drive(m, "command", ["say cat"])[0]["value"] == "cat"


@pytest.mark.parametrize("name, why", [("forever", f"safety limit: {S.MAX_STEPS} moves"), ("grow", "safety limit: a slot")])
def test_a_run_that_does_not_end_is_stopped_and_reported(name, why):
    r, _ = drive(learned(name), name, [])
    assert r["state"] == "failed" and why in r["reason"] and r["skill"] == name and "line" in r and "slots" in r


def test_a_reply_that_does_not_fit_stops_the_run_and_nothing_is_kept():
    m = learned("add")
    held = m.model.covered
    r, _ = drive(m, "add", ["47", "85"], lambda q: "write 2 carry 1" if "7 and 5" in q else "banana")
    assert r["state"] == "failed" and "does not fit" in r["reason"] and (r["skill"], r["line"]) == ("add", 8)
    assert m.model.covered == held and m.fact("add 7 and 5 carry 0") is None


def test_every_stored_line_reads_back_and_an_empty_reply_is_not_nothing():
    m = learned("add", "reverse", "command")
    for name in ("add", "reverse", "command"):
        rows = SkillSource(SKILLS)(name)
        assert [m.line(name, n) for n in range(len(rows))] == rows and m.line(name, len(rows)) is None
    assert m.teach("say nothing", "") and m.fact("say nothing") == "" and m.fact("never said") is None


def test_a_full_memory_reports_the_refusal_and_keeps_what_it_has():
    m = S.SkillMemory(width=8)
    assert all(m.teach(f"s{i}", f"r{i}") for i in range(7))
    assert not m.teach("s7", "r7") and "full" in m.refused[-1]
    assert not m.learn("reverse", SkillSource(SKILLS)("reverse")) and m.line("reverse", 0) is None
    assert m.fact("s7") is None and [m.fact(f"s{i}") for i in range(7)] == [f"r{i}" for i in range(7)]
    assert m.teach("s0", "new") and m.fact("s0") == "new"


def test_a_bad_reply_is_refused_at_the_plug_and_the_run_stays_paused():
    m, run, seen = learned("add"), S.start("add", ["47", "85"]), []
    held = m.model.covered
    r = S.step_on(m, run)
    assert S.answer(run, r, lambda rep: seen.append(rep) or S.pack_text(teacher(rep["question"]))) is None
    assert (seen[0]["skill"], seen[0]["line"]) == ("add", 8) and seen[0]["slots"][3:5] == ["7", "5"]
    r = S.step_on(m, run)
    for bad in ("write \u00e9 carry 1", "x" * 70):
        assert "unreadable" in S.answer(run, r, as_source(lambda q: bad))
    assert S.answer(run, r, lambda rep: None) and S.step_on(m, run)["question"] == r["question"] and m.model.covered == held
    assert S.answer(run, r, as_source(teacher)) is None
    assert S.step_on(m, run)["value"] == "132"


def test_only_facts_really_written_are_counted():
    m = learned("add", memory=S.SkillMemory(width=20))      # 18 lines: room for one fact
    r, _ = drive(m, "add", ["47", "85"], teacher)
    assert (r["value"], r["learned"], len(r["not_written"])) == ("132", 1, 1)


def test_a_pause_inside_a_called_skill_resumes_there():
    m = learned("add", "pair")
    r, asked = drive(m, "pair", ["47 85"], teacher)
    assert (r["value"], len(asked)) == ("132", 2)
    run = S.start("pair", ["47 85"])
    first = S.step_on(learned("add", "pair"), run)
    assert (first["skill"], first["line"], len(run["stack"])) == ("add", 8, 2)


def shaped(memory, name, *shapes):
    d = json.loads((SKILLS / f"{name}.skill.json").read_text())
    for row in assemble_shapes({"slots": d["slots"], "shapes": shapes or d["shapes"]}, name):
        assert memory.learn_shape(row), memory.refused


def test_a_sentence_fits_a_shape_and_most_fixed_words_wins_a_tie_is_left_open():
    m = learned("add", "reverse")
    shaped(m, "add")
    shaped(m, "add", "[x] + [y]")
    shaped(m, "reverse")
    assert S.match(m, "what's 47 plus 85?") == [("add", {0: "47", 1: "85"})] == S.match(m, "47+85")
    assert S.match(m, "say circle backwards") == [("reverse", {0: "circle"})]
    assert not S.match(m, "what's 2 plus 2 plus 3?") and not S.match(m, "draw me something")
    shaped(m, "add", "[x] and [y]")
    shaped(m, "reverse", "[w] and water")
    assert S.match(m, "salt and water") == [("reverse", {0: "salt"})]      # two fixed words beat one
    shaped(m, "reverse", "say [w] plus")
    shaped(m, "add", "say [x] plus")
    assert sorted(n for n, _ in S.match(m, "say two plus")) == ["add", "reverse"]
    before = len(m.shapes())
    shaped(m, "add", "[x] + [y]")
    assert len(m.shapes()) == before
    assert not m.learn_shape(assemble_shapes({"slots": ["x", "y"], "shapes": ["[x] [y]"]}, "add")[0]) and "fixed word" in m.refused[-1]


def test_skills_shapes_and_facts_survive_a_save_and_load(tmp_path):
    m = learned("add")
    shaped(m, "add")
    assert drive(m, "add", ["47", "85"], teacher)[0]["value"] == "132"
    m.save(tmp_path / "skills.npz")
    again = S.SkillMemory()
    again.load(tmp_path / "skills.npz")
    assert S.match(again, "what's 47 plus 85?") and drive(again, "add", ["47", "85"])[0]["value"] == "132"


def test_a_character_that_would_read_as_a_slot_is_refused():
    for skill in ({"slots": ["x", "y"], "shapes": ["[x] \u00d7 [y]"]},):
        with pytest.raises(ValueError, match="not plain text"):
            assemble_shapes(skill, "times")
    with pytest.raises(ValueError, match="not plain text"):
        assemble({"slots": ["a"], "lines": [["set", "a", "caf\u00e9"]]})


def test_the_reply_shape_in_a_question_shows_no_slot_numbers():
    r = S.step_on(learned("add"), S.start("add", ["47", "85"]))
    assert r["shape"] == "write [...] carry [...]"
