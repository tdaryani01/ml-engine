import numpy as np

from examples.closed_loop_draw.number_game import Guesser


def test_it_learns_to_find_the_number_in_fewer_tries_and_keeps_what_it_learned(tmp_path):
    g = Guesser(tmp_path / "g.npz")
    before, _ = g.measure()
    rng = np.random.default_rng(1)
    for _ in range(4000):
        g.play(int(rng.integers(0, 51)))
    after, worst = g.measure()
    assert after < 5.3 < before and worst <= 8
    g.save()
    assert Guesser(tmp_path / "g.npz").measure()[0] < 5.3
