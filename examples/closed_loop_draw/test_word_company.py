import numpy as np

from src.closed_loop import word_company as C

FACTS = [("ice is cold.", "yes, ice feels very cold."), ("snow is cold.", "yes."), ("the sun is hot.", "yes, it keeps us warm."), ("what's 2 plus 3?", "5")]


def same(a, b):
    assert sorted(a.sums) == sorted(b.sums)
    for w in a.sums:
        for k in C.SUMS:
            np.testing.assert_array_equal(a.sums[w][k], b.sums[w][k])


def test_adding_one_by_one_equals_a_rebuild_and_survives_saving(tmp_path):
    live = C.WordCompany()
    for q, r in FACTS:
        live.add(q, r)
    same(live, C.rebuild(FACTS))
    live.save(tmp_path / "company.npz")
    again = C.WordCompany()
    assert again.load(tmp_path / "company.npz")
    same(live, again)


def test_reply_words_are_not_sentence_company_and_skipped_words_leave_goes():
    L = C.rebuild([("alpha beta", "gamma delta")])
    np.testing.assert_array_equal(L.sums["alpha"]["goes"], C.fixed("beta"))
    np.testing.assert_array_equal(L.sums["alpha"]["reply"], C.fixed("gamma") + C.fixed("delta"))
    assert not C.rebuild([("alpha beta", "x")], skip_of=lambda q: {"beta"}).sums["alpha"]["goes"].any()


def test_nearest_is_the_word_with_the_same_company():
    L = C.rebuild(FACTS)
    assert L.nearest("ice", "used", 1)[0][0] in ("snow", "sun")
    assert L.nearest("never", "goes") == [] and L.nearest("ice", "goes", 3, among=["snow"])[0][0] == "snow"
