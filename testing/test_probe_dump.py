"""P42 (src/probe_dump.py): the forward probe of the validation inputs rides the ledger's extra_metrics (default on, ML_PROBE_FORWARD=0 off), through the engine's own forward pass, and a fit's losses are bit-equal with it on or off."""
from __future__ import annotations

import sys

import numpy as np
import pytest

from src import probe_dump as P


def test_off_values_switch_it_off_and_bad_settings_fail_at_the_start(monkeypatch):
    for off in ("0", "false", "off", "No"):
        monkeypatch.setenv(P.ENV, off)
        assert not P.enabled()
        P.maybe_probe(lambda a: (_ for _ in ()).throw(AssertionError("must not run")), np.zeros((3, 2)))
        assert P.drain() == {}
    monkeypatch.setenv(P.ENV, "1")
    assert P.enabled()
    for k, v in (("ML_PROBE_SD", "abc"), ("ML_PROBE_SD", "-1"), ("ML_PROBE_SEED", "x"), ("ML_PROBE_SEED", "-3")):
        monkeypatch.setenv(k, v)
        with pytest.raises(ValueError):
            P.check_env()
        monkeypatch.delenv(k)
    P.maybe_probe(lambda a: a, None)
    assert P.drain() == {}      # no validation inputs: nothing to probe, no error


def test_a_failing_forward_never_reaches_the_training_step(monkeypatch):
    monkeypatch.setenv(P.ENV, "1")
    P.maybe_probe(lambda a: (_ for _ in ()).throw(RuntimeError("boom")), np.zeros((3, 2)))
    assert P.drain() == {}


def test_a_real_fit_reports_the_probe_in_its_step_documents_and_its_losses_are_bit_equal_with_it_off(monkeypatch, tmp_path):
    from src.launcher.payload import SupervisedFitSpec
    from src.launcher.runner import run_me_fit

    rng = np.random.default_rng(0)
    x = rng.normal(size=(256, 4))
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(int)
    data = tmp_path / "t.csv"
    data.write_text("a,b,c,d,y\n" + "\n".join(",".join(f"{v:.6f}" for v in r) + f",{k}" for r, k in zip(x, y)) + "\n")

    def fit(sub):
        w = tmp_path / sub
        w.mkdir()
        spec = SupervisedFitSpec(model_type="binary_classification", data_path=str(data), num_classes=1, hidden_layers=(8,), feature_names=("a", "b", "c", "d"), learning_rate=0.01, batch_size=32, epochs=3, patience=None, seed=1, checkpoint_every=40, num_threads=1)
        snaps = list(run_me_fit(spec, work_dir=w, should_stop=lambda: False, checkpoint_path=None, base_traj=0, python=sys.executable, max_wall_s=300))
        return [(s["train_loss"], s["loss"]) for s in snaps], [s.get("extra_metrics", {}) for s in snaps]
    monkeypatch.delenv(P.ENV, raising=False)
    on_l, on_e = fit("on")
    monkeypatch.setenv(P.ENV, "0")
    off_l, off_e = fit("off")
    got = [e for e in on_e if "probe_median_movement" in e]
    assert got and all(e["probe_median_movement"] > 0 for e in got)
    assert on_l == off_l and not any("probe_median_movement" in e for e in off_e)      # bit-equal losses; nothing reported when off
