from examples.closed_loop_draw.alike import alike, properties

HELD = [("what is plum usually?", "juicy purple sweet"), ("what is melon usually?", "juicy sweet"), ("what is ice usually?", "cold hard"),
        ("what kind of thing is plum?", "fruit"), ("what kind of thing is melon?", "fruit"), ("is plum cold?", "no")]


def test_the_closest_word_is_the_one_that_shares_most_and_says_what():
    assert alike("plum", properties(HELD))[0] == ("melon", ["fruit", "juicy", "sweet"])


def test_nothing_held_means_no_answer():
    assert alike("moon", properties(HELD)) == []
