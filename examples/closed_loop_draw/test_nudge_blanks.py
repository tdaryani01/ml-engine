from src.closed_loop import nudge as N


def test_only_the_thing_asked_about_can_be_swapped_never_the_words_of_the_question():
    path = lambda w: [(f"what kind of thing is {w}?", "fruit")]
    assert N.generalize("tell me about plum", path("plum"), "tell me about pear", path("pear"))["shapes"] == ["tell me about [a0]"]
    same = [("what means the same as banana?", "nothing")]
    other = [("what is the opposite of banana?", "nothing")]
    assert N.generalize("what means the same as banana", same, "what is the opposite of banana", other) is None
