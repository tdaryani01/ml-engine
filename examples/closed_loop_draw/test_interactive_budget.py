from types import SimpleNamespace

from examples.closed_loop_draw.interactive import DrawInteractiveApp as App


def _app(kind="kept", phase="kept run", spent=320):
    a = App.__new__(App)
    store = SimpleNamespace(last_boundary=lambda: 21, get=lambda k: (k, 0.00123, None))
    a.brain_demo = SimpleNamespace(stage={"kind": kind}, phase=phase, kept_store=store, _prog={"k": 21, "spent": spent, "budget": 800})
    return a


def test_the_trainer_canvas_names_boundary_and_budget_used():
    assert _app()._trainer_fit_label() == "fit 0.00123\nboundary 21\nused 320 of 800 traj."


def test_a_side_run_keeps_the_trainers_own_fit_named_as_its_own():
    assert _app("trial", "trial of rate_cut (a side run, not the kept run)")._trainer_fit_label() == "trainer's own: fit 0.00123\nboundary 21\nused 320 of 800 traj."


def test_no_budget_before_the_first_boundary():
    assert _app("prepare", "", 0)._budget_used() == ""
