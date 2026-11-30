"""The dropout and the input-clip values: the number in the config is the number in force, and the checkpoint's knobs say it. Absent = what ran before."""
from __future__ import annotations

import copy
import dataclasses
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.config_loader import parse_tm_production_config
from src.checkpoint_knobs import knobs_from_config
from src.launcher.payload import build_pipeline_payload
from testing.test_launcher import _spec


def _payload(tmp_path, **kw):
    return build_pipeline_payload(_spec(tmp_path, **kw), work_dir=tmp_path / "w")


def test_the_config_value_is_the_value_in_force(tmp_path) -> None:
    cfg = parse_tm_production_config(_payload(tmp_path, p_dropout=0.25, clip_sd=5.0), profile="pipeline")
    assert cfg.architecture.p_dropout == 0.25 and cfg.ingestion.input_clip_sd == 5.0


def test_dropout_alone_and_clip_alone(tmp_path) -> None:
    d = parse_tm_production_config(_payload(tmp_path, p_dropout=0.3), profile="pipeline")
    assert d.architecture.p_dropout == 0.3 and d.ingestion.input_clip_sd is None
    c = parse_tm_production_config(_payload(tmp_path, clip_sd=4.0), profile="pipeline")
    assert c.ingestion.input_clip_sd == 4.0 and c.architecture.p_dropout == 0.0


def test_the_pipelines_own_dropout_stays_when_the_spec_has_none_and_the_spec_wins_including_zero(tmp_path) -> None:
    spec = _spec(tmp_path)
    spec.pipeline["architecture"]["p_dropout"] = 0.4
    assert build_pipeline_payload(spec, work_dir=tmp_path / "w")["architecture"]["p_dropout"] == 0.4
    assert build_pipeline_payload(dataclasses.replace(spec, p_dropout=0.1), work_dir=tmp_path / "w")["architecture"]["p_dropout"] == 0.1
    assert build_pipeline_payload(dataclasses.replace(spec, p_dropout=0.0), work_dir=tmp_path / "w")["architecture"]["p_dropout"] == 0.0      # a request for no dropout overrides the pipeline's 0.4


def test_the_knobs_name_what_the_config_names_and_nothing_else(tmp_path) -> None:
    sent = copy.deepcopy(_spec(tmp_path).pipeline)      # the config TM sends is what the checkpoint stores; this one names neither knob
    sent["architecture"].pop("p_dropout", None)
    sent.get("ingestion", {}).pop("input_clip_sd", None)
    k = knobs_from_config(sent)
    assert "p_dropout" not in k and "input_clip_sd" not in k
    both = copy.deepcopy(sent)
    both["architecture"]["p_dropout"] = 0.25
    both.setdefault("ingestion", {})["input_clip_sd"] = 5.0
    on = knobs_from_config(both)
    assert on["p_dropout"] == 0.25 and on["input_clip_sd"] == 5.0
    assert {a: b for a, b in on.items() if a not in ("p_dropout", "input_clip_sd")} == k
    only_clip = copy.deepcopy(sent)
    only_clip.setdefault("ingestion", {})["input_clip_sd"] = 3.0
    assert "p_dropout" not in knobs_from_config(only_clip) and knobs_from_config(only_clip)["input_clip_sd"] == 3.0
    zero = copy.deepcopy(sent)
    zero["architecture"]["p_dropout"] = 0.0
    assert knobs_from_config(zero)["p_dropout"] == 0.0      # an explicit 0.0 is recorded, as init_seed and batch_seed are


def test_an_mhsa_model_records_no_dropout(tmp_path) -> None:
    mhsa = copy.deepcopy(_spec(tmp_path).pipeline)
    mhsa["architecture"].update({"model_type": "mhsa", "p_dropout": 0.2})
    assert "p_dropout" not in knobs_from_config(mhsa)


def test_a_config_without_the_keys_gives_the_knobs_of_before() -> None:
    assert set(knobs_from_config({"optimization": {"seed": 1}})) == {"learning_rate", "seed", "batch_size", "epochs_full_dataset", "optimizer",
                                                                      "early_stopping_enabled", "patience", "min_delta", "checkpoint_every"}
