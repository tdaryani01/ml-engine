from examples.closed_loop_draw.skill_codec import assemble, assemble_shapes
from src.closed_loop import compose as C
from src.closed_loop import skills as S

HELD = {"what is snow usually?": "cold", "what is fire usually?": "hot", "what is cow usually?": "big",
        "tell me about snow": "snow is cold.", "tell me about fire": "fire is hot."}


def _say(memory, sentence):
    run = S.start(*S.match(memory, sentence)[0])
    report = S.step_on(memory, run)
    while report["state"] == "ask" and report["question"] in HELD:
        run["heard"][report["question"]] = HELD[report["question"]]
        report = S.step_on(memory, run)
    return report


def test_two_taught_sentences_become_a_way_to_build_a_third():
    skill = C.learn("tell me about fire", HELD["tell me about fire"], HELD)
    memory = S.SkillMemory()
    assert memory.learn(skill["skill"], assemble({"slots": skill["slots"], "lines": skill["lines"]}))
    assert all(memory.learn_shape(row) for row in assemble_shapes(skill, skill["skill"]))
    assert _say(memory, "tell me about cow")["value"] == "cow is big."
    assert _say(memory, "tell me about zeb")["state"] == "ask"      # nothing known about it: she asks, she does not make it up


def test_one_taught_sentence_is_not_enough():
    held = {k: v for k, v in HELD.items() if k != "tell me about snow"}
    assert C.learn("tell me about fire", held["tell me about fire"], held) is None
