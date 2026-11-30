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
    # Dropout and the input clip: written only when set (dropout above 0, a clip given), so a run without them stores the bytes it always did.
    p_dropout = (cfg.get("architecture") or {}).get("p_dropout")
    if p_dropout:
        knobs["p_dropout"] = float(p_dropout)
    clip = (cfg.get("ingestion") or {}).get("input_clip_sd")
    if clip is not None:
        knobs["input_clip_sd"] = float(clip)
    return knobs
