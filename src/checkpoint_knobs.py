"""The small hyperparameters stored beside a checkpoint's model state and config."""

from __future__ import annotations

from typing import Any


def knobs_from_config(cfg: dict[str, Any]) -> dict[str, Any]:
    opt = dict(cfg.get("optimization") or {})
    ledger = dict(cfg.get("ledger") or {})
    knobs = {
        "learning_rate": opt.get("learning_rate"),
        "seed": opt.get("seed"),
        "batch_size": opt.get("batch_size"),
        "epochs_full_dataset": opt.get("epochs_full_dataset"),
        "optimizer": opt.get("optimizer"),
        "early_stopping_enabled": opt.get("early_stopping_enabled"),
        "patience": opt.get("patience"),
        "min_delta": opt.get("min_delta"),
        "checkpoint_every": ledger.get("checkpoint_every_steps", ledger.get("checkpoint_every")),
    }
    for key in ("init_seed", "batch_seed"):  # data design A4: written only when set, so a run without them stores the bytes it always did
        if opt.get(key) is not None:
            knobs[key] = opt[key]
    # Dropout and the input clip: written only when the config names them (an explicit 0.0 is recorded), so a run without them stores the bytes it always did.
    # Dropout is not recorded for an mhsa model: it has none (mhsa_network.py drops the argument), so a number there would be a value that is not in force.
    arch = cfg.get("architecture") or {}
    if arch.get("p_dropout") is not None and arch.get("model_type") != "mhsa":
        knobs["p_dropout"] = float(arch["p_dropout"])
    clip = (cfg.get("ingestion") or {}).get("input_clip_sd")
    if clip is not None:
        knobs["input_clip_sd"] = float(clip)
    return knobs
