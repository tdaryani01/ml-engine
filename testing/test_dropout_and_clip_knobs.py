"""The dropout and the input-clip values: the number in the config is the number in force, and the checkpoint's knobs say it. Absent = what ran before."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.config_loader import parse_tm_production_config
from src.checkpoint_knobs import knobs_from_config
from src.launcher.payload import build_pipeline_payload
from testing.test_launcher import _spec


def test_the_config_value_is_the_value_in_force_on_the_model_and_the_provider(tmp_path) -> None:
    payload = build_pipeline_payload(_spec(tmp_path, p_dropout=0.25, clip_sd=5.0), work_dir=tmp_path / "w")
    cfg = parse_tm_production_config(payload, profile="pipeline")
    assert cfg.architecture.p_dropout == 0.25 and cfg.ingestion.input_clip_sd == 5.0


def test_the_knobs_carry_both_only_when_set(tmp_path) -> None:
    plain = knobs_from_config(build_pipeline_payload(_spec(tmp_path), work_dir=tmp_path / "w"))
    assert "p_dropout" not in plain and "input_clip_sd" not in plain
    on = knobs_from_config(build_pipeline_payload(_spec(tmp_path, p_dropout=0.25, clip_sd=5.0), work_dir=tmp_path / "w"))
    assert on["p_dropout"] == 0.25 and on["input_clip_sd"] == 5.0
    assert {k: v for k, v in on.items() if k not in ("p_dropout", "input_clip_sd")} == plain


def test_a_config_without_the_keys_gives_the_knobs_of_before() -> None:
    assert set(knobs_from_config({"optimization": {"seed": 1}})) == {"learning_rate", "seed", "batch_size", "epochs_full_dataset", "optimizer",
                                                                      "early_stopping_enabled", "patience", "min_delta", "checkpoint_every"}


def test_the_pipelines_own_dropout_stays_when_the_spec_has_none_and_the_spec_wins_when_it_has_one(tmp_path) -> None:
    spec = _spec(tmp_path)
    spec.pipeline["architecture"]["p_dropout"] = 0.4
    assert build_pipeline_payload(spec, work_dir=tmp_path / "w")["architecture"]["p_dropout"] == 0.4
    import dataclasses

    spec = dataclasses.replace(spec, p_dropout=0.1)
    assert build_pipeline_payload(spec, work_dir=tmp_path / "w")["architecture"]["p_dropout"] == 0.1
