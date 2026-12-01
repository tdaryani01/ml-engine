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


def test_the_settings_are_parsed_once_at_fit_start_and_reused_by_every_probe(monkeypatch):
    monkeypatch.setenv("ML_PROBE_SD", "12")
    P.check_env()
    seen = []
    import src.probe_forward as PF
    monkeypatch.setattr(PF, "probe_forward", lambda predict, X, sd, seed: seen.append((sd, seed)) or {"median_movement": 1.0, "moves_vs_spread": 1.0})
    monkeypatch.setenv("ML_PROBE_SD", "bad")      # changed after the start: the fit keeps what it parsed
    P.maybe_probe(lambda a: a, np.zeros((3, 2)))
    P.maybe_probe(lambda a: a, np.zeros((3, 2)))
    assert seen == [(12.0, 0), (12.0, 0)]
    monkeypatch.setenv("ML_PROBE_FORWARD", "0")
    P.check_env()      # off: nothing kept
    assert P._PARSED is None


def _inprocess_fit(tmp, clip_sd, monkeypatch):
    """A real small fit in this process on data with extreme values. Returns (the arrays the MODEL's forward received while the validation loss was read, the arrays it received during the probe)."""
    import os

    import pandas as pd

    from config.constants import EngineBackend, ModelType
    from config.schema import LedgerSettings
    from src.controller import ModelController
    from src.data.in_memory_provider import InMemoryDataProvider
    from src.data.tabular_loader import TabularCSVLoader

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    X[::25, 0] = 1000.0      # far outside any clip
    y = ((X[:, 1] + X[:, 2]) > 0).astype(int)
    csv = os.path.join(tmp, "d.csv")
    pd.DataFrame({"a": X[:, 0], "b": X[:, 1], "c": X[:, 2], "target": y}).to_csv(csv, index=False)
    loader = TabularCSVLoader(csv, ["a", "b", "c"], 0.7, 0.15, ModelType.BINARY_CLASSIFICATION, 1)
    provider = InMemoryDataProvider(loader=loader, batch_size=16, epochs=1, normalize_features=True, clip_sd=clip_sd)
    ctl = ModelController(data_provider=provider, learning_rate=0.01)
    ctl.initialize_network_from_dimensions(input_dim=3, output_dim=1, model_type=ModelType.BINARY_CLASSIFICATION, hidden_layers=[4], optimizer_name="adam", backend=EngineBackend.NUMPY)
    where, loss_in, probe_in = ["loss"], [], []
    real_predict = ctl.model.predict
    ctl.model.predict = lambda A, *a, **k: ((loss_in if where[-1] == "loss" else probe_in).append(np.array(A, copy=True)), real_predict(A, *a, **k))[1]
    real_probe = P.maybe_probe

    def tagged(predict, Xv):
        where.append("probe")
        try:
            return real_probe(predict, Xv)
        finally:
            where.append("loss")

    monkeypatch.setattr(P, "maybe_probe", tagged)
    ctl.fit(steps=provider.recomment_steps(), source_mode=None, model_type=ModelType.BINARY_CLASSIFICATION, early_stopping_enabled=False, patience=3, min_delta=1e-3,
            ledger_settings=LedgerSettings(enabled=True, path="ledger", checkpoint_every_steps=5, restore_checkpoint_path=None, run_config={"optimization": {"seed": 1}}),
            output_dir=tmp, training_manager=None, model_id="a1b")
    return loss_in, probe_in


def test_the_probe_forward_receives_the_clipped_inputs_the_loss_forward_received(monkeypatch, tmp_path):
    """Behavioural: a real fit, the input clip on, data with values far outside it. Every array the model's forward gets, for the validation loss AND for the probe (including its pushed copies), is within the clip bound, and the probe's unpushed pass equals what the validation loss received. With the clip off the probe's forward gets values outside that bound."""
    monkeypatch.delenv(P.ENV, raising=False)
    (tmp_path / "on").mkdir(), (tmp_path / "off").mkdir()
    loss_on, probe_on = _inprocess_fit(str(tmp_path / "on"), 1.0, monkeypatch)
    assert loss_on and probe_on
    assert all(float(np.abs(a).max()) <= 1.0 + 1e-9 for a in (*loss_on, *probe_on))      # clipped on both
    base = np.concatenate(probe_on[: max(1, len(probe_on) // 2)])      # the probe reads the unpushed inputs first, then the pushed ones
    assert any(np.array_equal(base[: len(v)], v) for v in loss_on)      # its unpushed pass starts with the very rows the validation loss was predicted from
    loss_off, probe_off = _inprocess_fit(str(tmp_path / "off"), None, monkeypatch)
    assert max(float(np.abs(a).max()) for a in probe_off) > 1.0      # without the clip the probe's forward gets values outside the bound: the bound above is the clip's doing


def test_the_fallback_parse_happens_once_not_on_every_probe(monkeypatch):
    """No fit start (``check_env`` never called): the first probe parses and stores, the later ones reuse."""
    import src.probe_forward as PF

    monkeypatch.setattr(P, "_PARSED", None)
    parses = []
    real = P._settings
    monkeypatch.setattr(P, "_settings", lambda: (parses.append(1), real())[1])
    monkeypatch.setattr(PF, "probe_forward", lambda predict, X, sd, seed: {"median_movement": 1.0, "moves_vs_spread": 1.0})
    monkeypatch.delenv(P.ENV, raising=False)
    for _ in range(3):
        P.maybe_probe(lambda a: a, np.zeros((3, 2)))
    assert len(parses) == 1
