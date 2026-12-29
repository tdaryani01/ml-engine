import json
from pathlib import Path

from examples.closed_loop_draw.skill_codec import assemble, assemble_shapes
from src.closed_loop import skills as S

HERE = Path(__file__).with_name("skills")


def memory(facts):
    m = S.SkillMemory()
    for name in ("is", "kind"):
        d = json.loads((HERE / f"{name}.skill.json").read_text())
        assert m.learn(name, assemble(d))
        for row in assemble_shapes(d, name):
            assert m.learn_shape(row)
    for q, r in facts.items():
        assert m.teach(q, r)
    return m


def walk(m, sentence):
    (skill, inputs), = S.match(m, sentence)
    run = S.start(skill, inputs)
    return S.step_on(m, run)


FACTS = {"what is ice usually?": "hard cold", "what is the opposite of hot?": "cold", "what is the opposite of soft?": "hard",
         "what kind of thing is dog?": "animal", "what kind of thing is animal?": "thing", "what kind of thing is thing?": "nothing",
         "what is animal never?": "plant tool", "what is dog never?": "nothing", "what is thing never?": "nothing", "what is rose never?": "nothing",
         "what kind of thing is rose?": "flower", "what kind of thing is flower?": "plant", "what kind of thing is plant?": "thing", "what is flower never?": "nothing",
         "what is plant never?": "animal",
         **{f"what means the same as {w}?": "nothing" for w in ("cold", "hot", "wet", "dim")}}


def test_is_walks_facts_to_yes_and_no_and_otherwise_asks_the_whole_question():
    m = memory(FACTS)
    assert walk(m, "is ice cold?")["value"] == "yes"
    assert walk(m, "is ice hot?")["value"] == "no"
    m.teach("what is the opposite of wet?", "dry")
    r = walk(m, "is ice wet?")
    assert (r["state"], r["question"]) == ("ask", "is ice wet?")


def test_kind_walks_up_and_a_missing_fact_is_a_one_word_gap():
    m = memory(FACTS)
    assert walk(m, "is a dog an animal?")["value"] == "yes"
    assert walk(m, "is a dog a thing?")["value"] == "yes"
    assert walk(m, "is a dog a fruit?")["question"] == "what kind of thing is fruit?"      # the other chain is walked too, for an exclusion
    m.teach("what kind of thing is fruit?", "nothing")
    assert walk(m, "is a dog a fruit?")["question"] == "is a dog a fruit?"
    r = walk(m, "is a cat an animal?")
    text, word = S.gap(m, r)
    assert (r["question"], word, S.filled(text, "dog")) == ("what kind of thing is cat?", "cat", "what kind of thing is dog?")


def test_a_word_that_means_the_same_counts_and_one_that_only_comes_near_does_not():
    m = memory(FACTS)
    m.teach("what is mouse usually?", "small grey")
    m.teach("what means the same as tiny?", "little small")
    assert walk(m, "is mouse tiny?")["value"] == "yes"
    m.teach("what means the same as shallow?", "nothing")
    m.teach("what is the opposite of shallow?", "deep")
    assert walk(m, "is mouse shallow?")["question"] == "is mouse shallow?"      # not known either way, so it asks


def test_opposites_are_a_list():
    m = memory(FACTS)
    m.teach("what is the opposite of dim?", "bright dark")
    m.teach("what is lamp usually?", "warm bright")
    assert walk(m, "is lamp dim?")["value"] == "no"


def test_kind_says_no_only_from_an_exclusion_up_the_chains():
    m = memory(FACTS)
    assert walk(m, "is a dog a plant?")["value"] == "no"
    assert walk(m, "is a dog a flower?")["value"] == "no"      # flower is a plant, and an animal is never a plant
    assert walk(m, "is a rose an animal?")["value"] == "no"
    m.teach("what is animal never?", "nothing")
    assert walk(m, "is a dog a plant?")["question"] == "is a dog a plant?"


def test_two_facts_that_are_nothing_never_make_an_answer():
    m = memory(FACTS)
    m.teach("what is glass usually?", "nothing")
    m.teach("what is the opposite of clear?", "nothing")
    m.teach("what means the same as clear?", "nothing")
    r = walk(m, "is glass clear?")
    assert r["state"] == "ask" and r["question"] == "is glass clear?"
