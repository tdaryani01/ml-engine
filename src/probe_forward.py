"""P42 (TM design line 391, 8a): a probe for the hidden cause. "A probe that pushes validation inputs 15 to 20 sd along a random direction and reads how far the output moves, through the engine's own forward pass."

The forward pass is the model's own ``predict`` (never a hand-made one: the earlier hand-made pass failed its check on cpu_act, 21 to 45 times off). The input is pushed in STANDARDISED feature space, so "sd" means the training part's standard deviations (the same ones the engine's input clip reads). Weight decay stays at its default; this probe changes nothing in the model and writes nothing; it is read-only.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

SD_LOW, SD_HIGH = 15.0, 20.0      # the design's range


def probe_forward(predict: Callable[[np.ndarray], np.ndarray], X: np.ndarray, *, mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None, sd: float = 17.5, seed: int = 0, n_directions: int = 1) -> dict:
    """Push every row of ``X`` ``sd`` standard deviations along a random unit direction (per direction, in standardised space) and read how far the model's output moves.

    ``predict``: the model's own forward pass, (n, ...) -> (n, k). ``mean`` / ``std``: the training part's per-feature numbers (default: ``X``'s own, the validation part, when the caller has none). Returns the per-row movement (L2 norm of the output change, averaged over the directions), its median and mean, the output's own spread on the unpushed rows (so "how far" can be read against it), and a ``moves_vs_spread`` ratio. Deterministic in ``seed``. Rows with a non-finite output are counted, not hidden.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim < 2 or X.shape[0] < 1:
        raise ValueError("X must be (n, features...) with at least one row")
    if not (np.isfinite(sd) and sd > 0):
        raise ValueError(f"sd must be a positive number, got {sd!r}")
    flat = X.reshape(X.shape[0], -1)
    m = flat.mean(0) if mean is None else np.asarray(mean, dtype=np.float64).reshape(-1)
    s = flat.std(0) if std is None else np.asarray(std, dtype=np.float64).reshape(-1)
    s = np.where(s > 0, s, 1.0)
    base = np.asarray(predict(X.astype(np.float32)), dtype=np.float64).reshape(X.shape[0], -1)
    rng = np.random.default_rng(int(seed))
    moves = np.zeros(X.shape[0])
    for _ in range(max(1, int(n_directions))):
        d = rng.standard_normal(flat.shape[1])
        d /= np.linalg.norm(d)
        pushed = ((flat - m) / s + sd * d) * s + m      # +sd sd along d in standardised space, back to the input's own units
        out = np.asarray(predict(pushed.reshape(X.shape).astype(np.float32)), dtype=np.float64).reshape(X.shape[0], -1)
        moves += np.linalg.norm(out - base, axis=1)
    moves /= max(1, int(n_directions))
    ok = np.isfinite(moves)
    spread = float(np.linalg.norm(base.std(0))) if base.shape[0] > 1 else float("nan")
    med = float(np.median(moves[ok])) if ok.any() else float("nan")
    return {"sd": float(sd), "seed": int(seed), "n_directions": int(max(1, n_directions)), "rows": int(X.shape[0]), "non_finite_rows": int((~ok).sum()), "movement": moves.tolist(), "median_movement": med, "mean_movement": float(moves[ok].mean()) if ok.any() else float("nan"),
            "output_spread": spread, "moves_vs_spread": (med / spread) if spread and np.isfinite(spread) and spread > 0 else None}
