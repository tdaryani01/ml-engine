import numpy as np
import pytest

from examples.closed_loop_draw.env import require_scorable
from examples.closed_loop_draw.goal import DrawGoal, TokenGoal
from src.closed_loop.names import Labels, NameMemory, Plug


def test_plug_passes_good_tokens_and_treats_bad_ones_as_unknown():
    for answer, good in (([0.5] * 4, True), (None, False), ([0.5] * 3, False), ([2.0] * 4, False), ([float("nan")] * 4, False), ("circle", False)):
        assert (Plug(lambda w: answer, 4).ask("x") is not None) == good, answer


def test_names_are_exact_reteaching_replaces_only_itself_and_tokens_are_kept_apart(tmp_path):
    labels = Labels(tmp_path / "labels.json")
    m = NameMemory(10, width=256, scale=1.0, d_key=16)
    rng = np.random.default_rng(0)
    T, R = rng.uniform(-1, 1, (20, 10)), rng.uniform(-1, 1, (20, 10))
    for i in range(20):
        assert not m.taught(labels.label(f"w{i}"))
        m.write(labels.label(f"w{i}"), T[i], R[i])
    assert not m.taught(labels.label("never"))
    new = rng.uniform(-1, 1, 10)
    m.write(labels.label("w3"), new, R[3])
    for i in range(20):
        tokens, result = m.read(labels.label(f"w{i}"))
        np.testing.assert_allclose(tokens, new if i == 3 else T[i], atol=1e-4)
        np.testing.assert_allclose(result, R[i], atol=1e-4)
    assert Labels(tmp_path / "labels.json").words == labels.words


def test_nothing_to_score_is_refused():
    ids = np.zeros(1, dtype=np.int64)
    for goal in (None, DrawGoal(ids, None)):
        with pytest.raises(ValueError, match="nothing to score"):
            require_scorable(goal)
    require_scorable(DrawGoal(ids, np.zeros((1, 1, 4, 4))))
    require_scorable(TokenGoal(ids, np.zeros((1, 2, 5))))
    require_scorable(np.zeros((1, 1, 4, 4)))


def test_only_draw_requests_become_names():
    from examples.closed_loop_draw.names_window import read_name
    assert read_name("draw a circle") == "circle" and read_name("Please draw me the Big  Circle!") == "big circle" and read_name("draw square please") == "square"
    for bad in ("circle", "what is a circle?", "draw", "draw ../x", "draw a circle and then a square, please, and also tell me about it at great length"):
        assert read_name(bad) is None, bad


def test_words_to_numbers_and_back():
    import numpy as np, pytest
    from examples.closed_loop_draw.say_codec import decode, encode
    for t in ("draw a circle", "i am your kid, still learning", "x" * 35, "yes!"):
        y = encode(t)
        assert y.shape == (70,) and np.abs(y).max() <= 0.9001 and decode(y) == t and decode(y + 0.14) == t
    for bad in ("", "x" * 36, "a ~ b"):
        with pytest.raises(ValueError):
            encode(bad)


def test_say_has_its_own_network_and_memories():
    import numpy as np
    from examples.closed_loop_draw.say_codec import decode, encode
    from examples.closed_loop_draw.speech import Speech
    sp = Speech(70, 28)
    assert sp.guess("hello") is None      # nothing learned: no try
    def round_(sentence, tokens):
        steps = sp.token_steps(sentence, tokens)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value
    taught = (("who are you?", "i am a child who is learning"), ("make me something round", "draw a circle"), ("circle please", "draw a circle"))
    for label, (sentence, text) in enumerate(taught):
        net, out, _ = round_(sentence, encode(text))
        sp.store(sentence, label, encode(text), net, out)
    for sentence, text in taught:      # from memory alone
        assert decode(sp.start(sentence).forward(sp.key(sentence))) == text
    assert sp.guess("who am i?").shape == (70,)


def test_word_key_puts_shared_words_close():
    from src.closed_loop.word_key import word_key
    a, b, c = (word_key(t, 64) for t in ("what colour is a cat?", "what colour is a cow?", "how do you add?"))
    assert a @ b > a @ c and (word_key("take 2 from 5", 64) != word_key("take 5 from 2", 64)).any()
