from examples.closed_loop_draw import game_rule as R


def test_the_search_finds_a_rule_as_good_as_the_best_play_and_it_holds_on_a_range_never_seen():
    formula, got = R.search(4.89, 0, 50)
    assert got < 4.89
    assert R.average(formula, 0, 1000) < 9.0
    assert R.search(1.0, 0, 50) is None
    assert R.as_skill(formula)["lines"][-1][0] == "stop"
