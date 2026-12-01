"""P42 (TM design line 391) on the tabular engine: the forward probe of ``probe_forward``, written out on request.

With ``ML_PROBE_FORWARD=<path>`` set, at the end of every epoch's validation pass the engine pushes the validation inputs ``ML_PROBE_SD`` (default 17.5, the design's 15 to 20) standard deviations along a random direction (``ML_PROBE_SEED``, default 0) through the model's OWN forward pass (the one the validation loss was just computed with) and writes ``<path>`` (json, the ``probe_forward`` result), overwriting the previous epoch's. It only READS: the model and the inputs are untouched and the probe's generator is its own, so a run's losses are bit-equal with it on or off. Off by default (the variable unset): nothing runs and the code path is one dictionary lookup."""
from __future__ import annotations

import json
import os

ENV = "ML_PROBE_FORWARD"
_OFF = ("", "0", "false", "no", "off")


def _path() -> str | None:
    v = os.environ.get(ENV, "").strip()
    return None if v.lower() in _OFF else v


def check_env() -> None:
    """Called at the start of a fit: with the probe on, a bad ``ML_PROBE_SD`` / ``ML_PROBE_SEED`` is a clear error now, not in the middle of the fit."""
    if _path() is None:
        return
    try:
        sd = float(os.environ.get("ML_PROBE_SD", "17.5"))
        int(os.environ.get("ML_PROBE_SEED", "0"))
    except ValueError as e:
        raise ValueError(f"{ENV} is on but ML_PROBE_SD / ML_PROBE_SEED is not a number: {e}") from e
    if not (sd > 0 and sd < float("inf")):
        raise ValueError(f"ML_PROBE_SD must be a positive number, got {sd!r}")


def maybe_probe(predict, X) -> None:
    path = _path()
    if not path or X is None:
        return
    from src.probe_forward import probe_forward

    check_env()
    r = probe_forward(predict, X, sd=float(os.environ.get("ML_PROBE_SD", "17.5")), seed=int(os.environ.get("ML_PROBE_SEED", "0")))
    tmp = path + ".part"
    with open(tmp, "w") as f:
        json.dump(r, f)
    os.replace(tmp, path)
