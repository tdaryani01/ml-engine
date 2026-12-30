from src.closed_loop import skills as S


def test_a_full_memory_gets_more_room_without_moving_what_it_holds(tmp_path):
    m = S.SkillMemory(width=8)
    for i in range(7):
        assert m.teach(f"q{i}", f"a{i}")
    assert not m.teach("q7", "a7")
    m.grow(16)
    assert all(m.teach(f"q{i}", f"a{i}") for i in range(7, 20))
    assert m.teach("q0", "changed")
    m.save(tmp_path / "m.npz")
    again = S.SkillMemory(width=8)
    again.load(tmp_path / "m.npz")
    assert [again.fact(f"q{i}") for i in range(20)] == ["changed", *(f"a{i}" for i in range(1, 20))]
    assert again.fact("never heard") is None and again.used() == 20
