from examples.closed_loop_draw.test_steps import FACTS, memory, walk
from src.closed_loop import skills as S
from src.closed_loop.found import Found


def setup():
    m = memory(FACTS)
    f = m.found = Found()
    return m, f


def work_out(m, f, q):
    """A run of the skill that fits, its reply kept as found."""
    (skill, inputs), = S.match(m, q)
    run = S.start(skill, inputs)
    f.use(run, "fact", q)
    f.use(run, "shapes", "")
    r = S.step_on(m, run)
    assert r["state"] == "done", r
    return f.put(q, r["value"], run), r["value"]


def used(f, *items):
    run = {}
    for kind, name in items:
        f.use(run, kind, name)
    return run


def test_a_forced_found_reply_never_changes_a_taught_one():
    m, f = setup()
    assert f.put("what is ice usually?", "soft", used(f))
    assert m.fact("what is ice usually?") == "hard cold"
    assert walk(m, "is ice cold?")["value"] == "yes"


def test_between_two_unconfirmed_the_first_stays():
    m, f = setup()
    assert f.put("is ice nice?", "yes", used(f))
    assert not f.put("is ice nice?", "no", used(f))
    assert f.get("is ice nice?") == "yes"


def test_a_taught_change_makes_a_found_grandchild_unusable():
    m, f = setup()
    assert f.put("b?", "yes", used(f, ("fact", "what is ice usually?")))
    run = used(f, ("fact", "b?"), ("found", "b?"))
    assert f.put("c?", "yes", run) and f.get("c?") == "yes"
    m.teach("what is ice usually?", "hard cold white")
    assert f.get("b?") is None and f.get("c?") is None


def test_teaching_a_missing_fact_makes_a_reply_that_relied_on_its_absence_unusable():
    m, f = setup()
    assert f.put("q?", "yes", used(f, ("fact", "what is snow never?")))
    m.teach("what is snow never?", "hot")
    assert f.get("q?") is None
    assert f.put("q?", "no", used(f)) and f.get("q?") == "no"      # a stale reply can be replaced


def test_a_skill_run_is_kept_and_goes_stale_with_what_it_read():
    m, f = setup()
    kept, value = work_out(m, f, "is ice hot?")
    assert kept and value == "no" and f.get("is ice hot?") == "no"
    m.teach("what is ice usually?", "hard cold")      # the same reply again moves nothing
    assert f.get("is ice hot?") == "no"
    m.teach("what is the opposite of hot?", "cool")
    assert f.get("is ice hot?") is None


def test_a_taught_skill_or_shape_makes_replies_stale():
    m, f = setup()
    work_out(m, f, "is ice hot?")
    f.changed("skill", "is")
    assert f.get("is ice hot?") is None


def test_a_full_pool_refuses_and_says_so():
    f = Found(width=8)
    kept = [f.put(f"q{i}?", "yes", {}) for i in range(10)]
    assert kept.count(True) == 7 and "full" in f.refused[-1]
    assert all(f.get(f"q{i}?") == "yes" for i in range(7))


def test_it_survives_a_save(tmp_path):
    m, f = setup()
    work_out(m, f, "is ice hot?")
    f.save(tmp_path / "found.npz")
    g = Found()
    g.load(tmp_path / "found.npz")
    assert g.get("is ice hot?") == "no"
