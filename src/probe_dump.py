"""P42 (TM design line 391, 8a): "a probe for the hidden cause" on the engine's own forward pass, riding the ledger's ``extra_metrics`` beside the gradient statistics and the loss zigzag.

At the end of every epoch's validation pass the validation inputs are pushed ``ML_PROBE_SD`` (default 17.5, the design's 15 to 20) standard deviations along one random direction (``ML_PROBE_SEED``, default 0) through the model's OWN forward pass (the one the validation loss was just computed with), and how far the output moved is kept; the ledger's ``step.metrics`` document drains it:
  probe_moves_vs_spread   the median output movement over the spread of the model's outputs on the unpushed rows (None-safe: absent when the spread is zero)
  probe_median_movement   the median output movement
It only READS (the model and the inputs are untouched; the probe has its own generator), so a run's losses are bit-equal with it on or off. ``ML_PROBE_FORWARD=0`` (or false, off, no) switches it off: the plumbing switch a replay uses. A failure inside the probe never reaches the training step."""
from __future__ import annotations

import math
import os
import threading

ENV = "ML_PROBE_FORWARD"
_OFF = ("0", "false", "off", "no", "none")
KEYS = ("probe_moves_vs_spread", "probe_median_movement")


def enabled() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in _OFF


_PARSED: tuple[float, int] | None = None      # the settings of the fit in progress, parsed and validated once at its start


def check_env() -> None:
    """Called at the start of a fit: parses and validates ``ML_PROBE_SD`` / ``ML_PROBE_SEED`` ONCE (a bad value is a clear error now, not in the middle of the fit) and keeps the parsed values; every probe of the fit reuses them."""
    global _PARSED
    _PARSED = _settings() if enabled() else None


def _settings() -> tuple[float, int]:
    """(sd, seed) from the environment, parsed and validated (called once per fit, by ``check_env``)."""
    try:
        sd = float(os.environ.get("ML_PROBE_SD", "17.5"))
        seed = int(os.environ.get("ML_PROBE_SEED", "0"))
    except ValueError as e:
        raise ValueError(f"ML_PROBE_SD / ML_PROBE_SEED is not a number: {e}") from e
    if not (0 < sd < float("inf")):
        raise ValueError(f"ML_PROBE_SD must be a positive number, got {sd!r}")
    if seed < 0:
        raise ValueError(f"ML_PROBE_SEED must be >= 0, got {seed}")
    return sd, seed


class _Last:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.v: dict[str, float] = {}


_LAST = _Last()


def maybe_probe(predict, X) -> None:
    """The probe of this epoch's validation inputs (no-op when switched off or without inputs). Never raises into the training step."""
    if not enabled() or X is None:
        return
    try:
        from src.probe_forward import probe_forward

        global _PARSED
        if _PARSED is None:      # no fit start ran (``check_env`` not called): parse once here and keep it, so every path parses once
            _PARSED = _settings()
        sd, seed = _PARSED
        r = probe_forward(predict, X, sd=sd, seed=seed)
        v = {"probe_median_movement": r["median_movement"], "probe_moves_vs_spread": r["moves_vs_spread"]}
        with _LAST._lock:
            _LAST.v = {k: float(x) for k, x in v.items() if x is not None and math.isfinite(x)}
    except Exception:  # noqa: BLE001
        pass


def drain() -> dict[str, float]:
    with _LAST._lock:
        out, _LAST.v = _LAST.v, {}
        return out
