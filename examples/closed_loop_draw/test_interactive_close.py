# Window closed mid-round: the widgets are gone (tk.TclError on every call), the round in flight must go on and end without raising.
# Run: PYTHONPATH=. .venv/bin/python -m pytest examples/closed_loop_draw/test_interactive_close.py
from __future__ import annotations

import tkinter as tk

from examples.closed_loop_draw.interactive import DrawInteractiveApp


class _Widget:
    """A widget that works while the window is open and raises what Tk raised at 05:27 on 2026-11-27 once it is closed."""

    def __init__(self, app):
        self.app = app

    def __getattr__(self, name):
        def call(*a, **k):
            if self.app._closing:
                raise tk.TclError('invalid command name ".!frame.!button2"')
        return call

    def __setitem__(self, k, v):
        if self.app._closing:
            raise tk.TclError("dead")


def _app():
    app = object.__new__(DrawInteractiveApp)
    app.busy = False
    app._closing = False
    app._stop_requested = False
    for n in ("btn_draw", "btn_train", "btn_warm", "btn_brain", "btn_sweep", "btn_cont", "btn_stop", "entry", "log_box", "progress", "status_var", "root"):
        setattr(app, n, _Widget(app))
    app.sketch = type("S", (), {"use_btn": _Widget(app)})()
    app._pump = lambda: None
    return app


def test_round_in_flight_finishes_after_the_window_is_closed():
    app = _app()
    done = []

    def round_():
        app._closing = True                     # what _on_close does while the round runs
        app._brain_log("saves of the round")
        app._set_progress(0.5)
        done.append("saved")

    DrawInteractiveApp._run_action(app, round_)   # the finally block runs on a closed window: must not raise
    assert done == ["saved"] and app.busy is False


def test_error_after_close_is_printed_not_raised(capsys):
    app = _app()

    def boom():
        app._closing = True
        raise RuntimeError("round broke")

    DrawInteractiveApp._run_action(app, boom)
    assert "round broke" in capsys.readouterr().out and app.busy is False


def test_canvas_and_target_writes_skip_the_dead_widgets():
    import numpy as np
    app = _app()
    app.im_canvas = app.im_target = app.mpl_canvas = _Widget(app)
    app._closing = True
    x = np.zeros((1, 3, 4, 4), dtype=np.float32)
    app._show_canvas(x)
    app._show_target(x)


def test_a_scheduled_callback_is_cancelled_on_close_and_does_not_run_after_it():
    app = _app()
    cancelled = []
    app.root = type("R", (), {"after_cancel": lambda self, i: cancelled.append(i), "destroy": lambda self: None})()
    app.app = type("A", (), {"close": lambda self: None})()
    app._after_ids = ["after#1"]
    ran = []
    app._on_close()
    assert cancelled == ["after#1"] and app._closing
    app._run_action(lambda: ran.append(1))          # the callback fired anyway before the cancel took effect
    assert ran == []


def test_closing_the_window_stops_auto_after_the_round_in_flight():
    app = _app()
    app.auto_var = type("V", (), {"get": lambda self: (_ for _ in ()).throw(tk.TclError("dead")) if app._closing else True, "set": lambda self, v: None})()
    app.custom_target = None
    rounds = []

    class Demo:
        def try_drawing(self, shape, name, resume=False):
            rounds.append(name)
            app._on_close_flag()          # the window is closed while this round runs
            return {"ratio": 1.0}

    app._on_close_flag = lambda: setattr(app, "_closing", True)
    app._brain_demo = lambda: Demo()
    app._random_target = lambda: None
    app._show_target = lambda t: None
    app._drawing_name = lambda: "mine_x"
    app._save_drawing = lambda n: None
    app.brain_auto()
    assert rounds == ["mine_x"]          # exactly the round in flight; no second round, no widget call after the close


def test_the_canvas_title_says_whose_picture_it_is():
    import numpy as np

    class Ax:
        def __init__(self):
            self.t = "Canvas (model)"

        def get_title(self):
            return self.t

        def set_title(self, t, **k):
            self.t = t

        def set_xlabel(self, x, **k):
            self.x = x

    class Im:
        def set_data(self, d):
            pass

    app = _app()
    app.ax_canvas, app.im_canvas = Ax(), Im()
    app.mpl_canvas = type("C", (), {"draw_idle": lambda self: None})()
    app.brain_demo = type("D", (), {"phase": "carried model"})()
    x = np.zeros((1, 3, 4, 4), dtype=np.float32)
    app._show_canvas(x)
    assert app.ax_canvas.t == "Canvas (carried model)"
    app.brain_demo.phase = "fresh comparison model"
    app._show_canvas(x)
    assert app.ax_canvas.t == "Canvas (fresh comparison model)"
    app.brain_demo = None      # the plain window: its own model
    app._show_canvas(x)
    assert app.ax_canvas.t == "Canvas (model)" and app.ax_canvas.x == ""
    kept = {2: (2, 0.00123456, None)}
    store = type("S", (), {"last_boundary": lambda self: max(kept, default=0), "get": lambda self, k: kept.get(k)})()
    app.brain_demo = type("D", (), {"phase": "carried model", "kept_store": store})()
    app._show_canvas(x)
    assert app.ax_canvas.x == "fit 0.00123\nboundary 2"      # the trainer's live picture carries its last measured fit
    kept.clear()      # a new round: nothing measured yet, the old number does not stay
    app._show_canvas(x)
    assert app.ax_canvas.x == ""


# --- --brain c4: the fresh comparison model beside the trainer's, and the stage header ---
import numpy as np


class _Var:
    def __init__(self, v=""):
        self.v = v

    def get(self):
        return self.v

    def set(self, v):
        self.v = v


class _Im:
    def set_data(self, a):
        self.a = a


class _Note:
    visible = True

    def set_visible(self, v):
        self.visible = v


class _Ax:
    def __init__(self):
        self.title, self.xlabel = "", ""

    def set_title(self, t, **k):
        self.title = t

    def set_xlabel(self, t, **k):
        self.xlabel = t


def _pair_app(stage=None):
    app = _app()
    app.header_var = _Var()
    app.ax_canvas, app.ax_fresh = _Ax(), _Ax()
    app.im_canvas, app.im_fresh = _Im(), _Im()
    app.fresh_note = _Note()
    app.mpl_canvas = _Widget(app)
    app.H = app.W = 28
    app.brain_demo = type("D", (), {"stage": stage, "header_text": lambda self: "Round 3 · stage 3 of 3: fresh comparison model (yardstick), boundary 2 of 80"})()
    return app


def test_pair_shows_both_canvases_and_both_fits_and_says_when_the_trainer_run_is_held():
    app = _pair_app()
    kept = (4, 0.0123, np.full((28, 28), 0.5))
    DrawInteractiveApp._show_pair(app, {"k": 6, "fresh_fit": 0.02, "fresh": np.ones((28, 28)), "kept": kept, "own": 60, "kept_last": 4, "carried_round": True})
    assert "held" in app.ax_canvas.title and "carried" in app.ax_canvas.title and app.fresh_note.visible is False and app.ax_fresh.title.startswith("Fresh model")
    assert app.ax_canvas.xlabel.startswith("fit 0.01230\n") and app.ax_fresh.xlabel.startswith("fit 0.02000\n")
    assert int(app.im_canvas.a.max()) == 127 and int(app.im_fresh.a.max()) == 255
    assert app.header_var.get().startswith("Round 3")
    DrawInteractiveApp._show_pair(app, {"k": 3, "fresh_fit": 0.02, "fresh": np.ones((28, 28)), "kept": kept, "own": 30, "kept_last": 4, "carried_round": False})
    assert "held" not in app.ax_canvas.title
    DrawInteractiveApp._show_pair(app, {"k": 3, "fresh_fit": 0.02, "fresh": np.ones((28, 28)), "kept": kept, "own": 30, "kept_last": 4, "carried_round": True, "went_on": "fresh"})
    assert "fresh start" in app.ax_canvas.title and "carried" not in app.ax_canvas.title


def test_session_ticks_do_not_draw_while_the_fresh_model_trains_and_the_header_survives_a_closed_window():
    app = _pair_app({"kind": "fresh"})
    assert DrawInteractiveApp._pair_mode(app) is True
    app._canvas_title = lambda: "x"
    DrawInteractiveApp._show_canvas(app, np.zeros((1, 1, 28, 28)))      # returns before touching the (absent) kept-run image
    app._closing = True
    app.header_var = type("V", (), {"get": lambda s: "", "set": lambda s, v: (_ for _ in ()).throw(tk.TclError("dead"))})()
    DrawInteractiveApp._refresh_header(app)                               # must not raise
    app.brain_demo = None
    DrawInteractiveApp._refresh_header(app)
    app.ax_fresh = object()
    DrawInteractiveApp._clear_fresh(app)                                  # closed: returns before touching a widget


def test_the_fresh_panel_says_what_it_waits_for_until_the_first_pair():
    app = _pair_app()
    DrawInteractiveApp._clear_fresh(app)
    assert app.fresh_note.visible is True and app.ax_fresh.title == "Fresh model"
    DrawInteractiveApp._show_pair(app, {"k": 1, "fresh_fit": 0.02, "fresh": np.ones((28, 28)), "kept": None, "own": 10})
    assert app.fresh_note.visible is False
    DrawInteractiveApp._clear_fresh(app)
    assert app.fresh_note.visible is True


# --- the fresh comparison model in the background: what the window hands the worker ---
def test_the_worker_spec_is_a_snapshot_of_the_drawing_and_the_config(tmp_path):
    import json as _json
    from examples.closed_loop_draw.commands import resolve_command

    app = _app()
    app.cfg = {"closed_loop": {"canvas": (1, 28, 28)}, "optimization": {"seed": 3}}
    app.brain_args = {"state_dir": str(tmp_path), "tm_root": "/tm"}
    app.custom_target = np.full((1, 1, 28, 28), 0.5, dtype=np.float32)
    sp = DrawInteractiveApp._fresh_spec(app, resolve_command("sketch")[0], 2100, 1)
    _json.dumps(sp)      # goes into the job file
    app.custom_target[:] = 0.0      # the pad changes after the round: the worker's copy does not
    assert float(np.load(sp["target_npy"]).mean()) == 0.5 and sp["seed"] == 2100 and sp["tm_root"] == "/tm"
    assert DrawInteractiveApp._fresh_spec(app, 99, 2101, 1)["target_npy"] is None      # a stock shape has no pad target


def test_an_older_training_manager_without_the_background_comparison_gets_no_extra_arguments():
    app = _app()

    class Old:
        class BrainDemo:
            def __init__(self, a, b):
                pass

    assert DrawInteractiveApp._fresh_kwargs(app, Old) == {}


def test_a_finished_background_comparison_puts_its_picture_number_and_round_in_the_panel_and_the_next_try_keeps_it():
    app = _pair_app()
    app._last_pair = None
    kept = (4, 0.0123, np.full((28, 28), 0.5))
    DrawInteractiveApp._show_pair(app, {"k": 6, "fresh_fit": 0.02, "fresh": np.ones((28, 28)), "kept": kept, "own": 60, "kept_last": 4, "round": 127, "finished": True})
    assert "round 127" in app.ax_fresh.title and app.ax_fresh.xlabel.startswith("fit 0.02000\n") and int(app.im_fresh.a.max()) == 255 and app.fresh_note.visible is False
    DrawInteractiveApp._clear_fresh(app)      # the next try starts: the last finished comparison stays
    assert "round 127" in app.ax_fresh.title and int(app.im_fresh.a.max()) == 255


def test_the_reach_line_shows_each_models_trajectories_and_the_trainers_trial_cost():
    from examples.closed_loop_draw.interactive import DrawInteractiveApp as App

    p = {"reach": {"level": 0.001, "trainer": 90, "fresh": 120, "beside": 310, "total": 240, "whole": 0.714}}
    assert App._reach_label(p, "trainer") == "\nwithin 10% at 90 traj. (240 with trials)\nwhole run 0.71x fresh"
    assert App._reach_label(p, "fresh") == "\nwithin 10% at 120 traj."
    assert App._reach_label({}, "fresh") == ""      # an older Training Manager, or a comparison still running
