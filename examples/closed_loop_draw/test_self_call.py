"""A skill that calls itself, hand-written, on the runner as it is: each call takes the first word and passes the rest on in a slot."""
import pytest

from examples.closed_loop_draw.skill_codec import assemble
from src.closed_loop import skills as S

REVERSE = {"slots": ["list", "w", "out", "sp"], "lines": [
    ["take", "list", "w", "word", "front"], ["if_empty", "w", 7], ["do", "reverse", [["list", 0]], "out"],
    ["if_empty", "out", 6], ["set", "sp", " "], ["put", "sp", "out", "back"], ["put", "w", "out", "back"], ["stop", "out"]]}
FOREVER = {"slots": ["list", "out"], "lines": [["do", "forever", [["list", 0]], "out"], ["stop", "out"]]}


def run(skill, name, text):
    m = S.SkillMemory()
    assert m.learn(name, assemble(skill)), m.refused
    r = S.start(name, [text])
    return S.step_on(m, r), r


def words(n):
    return " ".join(f"w{i}" for i in range(n))


@pytest.mark.parametrize("n", [0, 1, 5, 31])
def test_a_scan_that_calls_itself(n):
    r, state = run(REVERSE, "reverse", words(n))
    assert r["state"] == "done", r
    assert (r["value"] or "") == " ".join(reversed(words(n).split()))


@pytest.mark.parametrize("skill,name,text", [(REVERSE, "reverse", words(32)), (FOREVER, "forever", "a b")])
def test_it_stops_cleanly_at_the_depth_limit(skill, name, text):
    r, state = run(skill, name, text)
    assert r["state"] == "failed" and "skills inside each other" in r["reason"]
    assert state["heard"] == {}
