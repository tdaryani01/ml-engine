"""P42 (TM design line 391) on the tabular engine: the forward probe of ``probe_forward``, written out on request.

With ``ML_PROBE_FORWARD=<path>`` set, at the end of every epoch's validation pass the engine pushes the validation inputs ``ML_PROBE_SD`` (default 17.5, the design's 15 to 20) standard deviations along a random direction (``ML_PROBE_SEED``, default 0) through the model's OWN forward pass (the one the validation loss was just computed with) and writes ``<path>`` (json, the ``probe_forward`` result), overwriting the previous epoch's. It only READS: the model and the inputs are untouched and the probe's generator is its own, so a run's losses are bit-equal with it on or off. Off by default (the variable unset): nothing runs and the code path is one dictionary lookup."""
from __future__ import annotations

import json
import os

ENV = "ML_PROBE_FORWARD"


def maybe_probe(predict, X) -> None:
    path = os.environ.get(ENV)
    if not path:
        return
    from src.probe_forward import probe_forward

    r = probe_forward(predict, X, sd=float(os.environ.get("ML_PROBE_SD", "17.5")), seed=int(os.environ.get("ML_PROBE_SEED", "0")))
    tmp = path + ".part"
    with open(tmp, "w") as f:
        json.dump(r, f)
    os.replace(tmp, path)
