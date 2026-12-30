from examples.closed_loop_draw.links import as_skill, file_back, hear
from examples.closed_loop_draw.skill_codec import assemble, assemble_shapes
from src.closed_loop import skills as S

FORMS = ["what does {} eat?", "where does {} live?"]


def _memory():
    m = S.SkillMemory()
    for form, thing, reply in [(0, "bim", "moss"), (1, "bim", "cave"), (1, "dak", "cave")]:
        assert hear(m, FORMS, form, thing, reply)
    return m


def _run(m, skill, word, seed=0):
    assert m.learn(skill["skill"], assemble(skill))
    run = S.start(skill["skill"], [word])
    run["seed"] = seed
    return S.step_on(m, run)


def test_a_route_goes_forward_back_and_forward():
    m = _memory()
    skill = as_skill(FORMS, [(1, "f"), (1, "b"), (0, "f")], FORMS[0], "r1")
    got = {_run(m, skill, "dak", seed)["value"] for seed in range(30)}
    assert got == {"moss", "nothing"}      # the walk may pick bim (eats moss) or dak itself (not told)
    for row in assemble_shapes(skill, "r1"):
        assert m.learn_shape(row)
    assert S.match(m, "what does dak eat?") == [("r1", {0: "dak"})]


def test_a_missing_fact_does_not_stop_to_ask():
    report = _run(_memory(), as_skill(FORMS, [(0, "f")], FORMS[0], "r2"), "zzz")
    assert report["state"] == "done" and report["value"] == "nothing"


def test_keep_writes_only_when_the_run_ends():
    m = _memory()
    report = _run(m, {"skill": "k", "slots": ["x", "y"], "lines": [["set", "y", "red"], ["keep", "what is [x]?", "y"], ["stop", "y"]]}, "sky")
    assert report["value"] == "red" and m.fact("what is sky?") == "red"


def test_a_way_back_is_filed_once_even_when_the_fact_is_already_held():
    m = S.SkillMemory()
    assert m.teach("what is bim usually?", "tall long")      # held already, with no way back yet
    assert file_back(m, "what is bim usually?", "tall long") is True
    assert file_back(m, "what is bim usually?", "Tall, long.") is None
    assert file_back(m, "what is dak usually?", "long") is True
    assert m.fact("count 0 long") == "2" and m.fact("link 0 long 1") == "dak" and m.fact("count 0 tall") == "1"
    assert file_back(m, "what does bim mean?", "moss") is None
