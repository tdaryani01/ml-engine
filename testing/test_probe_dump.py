"""ML_PROBE_FORWARD (src/probe_dump.py, P42): off by default; with it set a real tabular fit writes the probe of its own validation inputs through the model's own forward pass, and a fit's losses are bit-equal with it on or off."""
from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.constants import EngineBackend, ModelType
from src import probe_dump
from src.controller import ModelController
from src.data.in_memory_provider import InMemoryDataProvider
from src.data.tabular_loader import TabularCSVLoader


def _fit(tmp: str) -> list[float]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = ((X[:, 0] + X[:, 1] + rng.normal(0, 0.3, size=200)) > 0).astype(int)
    csv = os.path.join(tmp, "d.csv")
    pd.DataFrame({"f1": X[:, 0], "f2": X[:, 1], "target": y}).to_csv(csv, index=False)
    np.random.seed(5)
    loader = TabularCSVLoader(csv, ["f1", "f2"], 0.7, 0.15, ModelType.BINARY_CLASSIFICATION, 1)
    provider = InMemoryDataProvider(loader=loader, batch_size=16, epochs=3, normalize_features=True)
    ctl = ModelController(data_provider=provider, learning_rate=0.05)
    ctl.initialize_network_from_dimensions(input_dim=2, output_dim=1, model_type=ModelType.BINARY_CLASSIFICATION, hidden_layers=[8], optimizer_name="adam", backend=EngineBackend.NUMPY)
    ctl.fit(steps=provider.recomment_steps(), source_mode=None, model_type=ModelType.BINARY_CLASSIFICATION, early_stopping_enabled=False, patience=3, min_delta=1e-3, ledger_settings=None, output_dir=tmp, training_manager=None, model_id="probe-dump")
    return list(ctl.val_history)


def test_nothing_is_written_or_run_when_the_variable_is_unset(tmp_path, monkeypatch):
    monkeypatch.delenv(probe_dump.ENV, raising=False)
    probe_dump.maybe_probe(lambda a: (_ for _ in ()).throw(AssertionError("predict must not be called")), np.zeros((3, 2)))
    assert list(tmp_path.iterdir()) == []


def test_a_real_fit_writes_the_probe_of_its_validation_inputs_and_its_losses_are_bit_equal_with_it_on_or_off(tmp_path, monkeypatch):
    monkeypatch.delenv(probe_dump.ENV, raising=False)
    with tempfile.TemporaryDirectory() as a:
        off = _fit(a)
    f = tmp_path / "p.json"
    monkeypatch.setenv(probe_dump.ENV, str(f))
    monkeypatch.setenv("ML_PROBE_SD", "17.5")
    with tempfile.TemporaryDirectory() as b:
        on = _fit(b)
    r = json.loads(f.read_text())
    assert on == off and len(on) == 3      # bit-equal losses: the probe only reads
    assert r["sd"] == 17.5 and r["rows"] > 0 and r["non_finite_rows"] == 0 and r["median_movement"] > 0.0 and sorted(p.name for p in tmp_path.iterdir()) == ["p.json"]


def test_off_values_do_not_enable_the_probe_and_bad_settings_fail_at_the_start(tmp_path, monkeypatch):
    import pytest
    monkeypatch.chdir(tmp_path)
    for off in ("0", "false", "", "off", "No"):
        monkeypatch.setenv(probe_dump.ENV, off)
        probe_dump.maybe_probe(lambda a: (_ for _ in ()).throw(AssertionError("must not run")), np.zeros((3, 2)))
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setenv(probe_dump.ENV, str(tmp_path / "p.json"))
    for k, v in (("ML_PROBE_SD", "abc"), ("ML_PROBE_SD", "-1"), ("ML_PROBE_SEED", "x")):
        monkeypatch.setenv(k, v)
        with pytest.raises(ValueError):
            probe_dump.check_env()
        monkeypatch.delenv(k)
    probe_dump.maybe_probe(lambda a: a, None)      # no validation inputs: nothing to probe, no error
    assert not (tmp_path / "p.json").exists()
