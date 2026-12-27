"""Memory -> starting weights. The memory model holds no weights; the network's own projection turns the memory's code (the end output of a task) into a change of
the blank weights, and the round starts there. The projection is taught one round at a time, by the same exact write as the memory model: (this round's end output)
-> (this round's end weights minus blank, cut to rank RANK in every block). Both are drawing-agnostic: a task vector, an output vector, weight blocks."""
from __future__ import annotations

import copy

import numpy as np

from src.closed_loop.memory import MemoryModel

RANK = 4                      # the fork's memory tests: 4 rank-1 pieces per block 2.4 boundaries against 8.1 from blank, 1 piece 3.2
WIDTH, SCALE = 1024, 2.0      # measured on collected rounds (error / size of the change for writes 64-128 rounds old: width 64 about 1.2, 256 0.65, 1024 0.32)
# the optimiser-part copies of blocks the model state already holds: the same weights a second time
ALIAS = {"s|adapter_W": "e|adapter|W", "s|adapter_b": "e|adapter|b", "s|act_W": "e|action_embed|W", "s|act_b": "e|action_embed|b", "s|cond": "e|conditioning|embeddings"}


def _array(fork, name: str) -> np.ndarray:
    parts = name.split("|")
    return fork.state[parts[1]] if parts[0] == "s" else fork.extra[parts[1]][parts[2]]


def names(fork) -> list[str]:
    """Every trainable block once: the model's own state, and the goal adapter (which the state does not carry)."""
    out = [f"s|{k}" for k, v in fork.state.items() if isinstance(v, np.ndarray) and v.dtype.kind == "f" and not k.startswith("opt_")]
    return out + [f"e|goal_adapter|{k}" for k in ("W", "b") if "goal_adapter" in fork.extra]


def cut(v: np.ndarray, rank: int = RANK) -> np.ndarray:
    m = v.reshape(v.shape[0], -1)
    u, w, z = np.linalg.svd(m, full_matrices=False)
    return ((u[:, :rank] * w[:rank]) @ z[:rank]).reshape(v.shape)


def change(blank, end) -> np.ndarray:
    """``end`` minus ``blank`` (two forks), cut to RANK per block, flat."""
    return np.concatenate([cut(_array(end, n) - _array(blank, n)).ravel() for n in names(blank)]).astype(np.float32)


def start_from(session, blank, flat: np.ndarray) -> None:
    """Put the session at blank + ``flat``."""
    f = copy.deepcopy(blank)
    p = 0
    for n in names(blank):
        v = _array(f, n)
        d = flat[p : p + v.size].reshape(v.shape)
        p += v.size
        for name in (n, ALIAS.get(n)):
            if name is not None:
                t = _array(f, name)
                t += d.astype(t.dtype)
    if p != flat.size:
        raise ValueError(f"change has {flat.size} numbers, the model {p}")
    session.restore(f)


EXACT_WIDTH = 4096      # about 1.4 GB of float32 for 86,837 numbers per change, plus two 4096 x 4096 matrices


def projection(d_code: int, size: int, *, seed: int, exact: bool = False, scale: float = SCALE) -> MemoryModel:
    """``exact``: the second step writes like the exact memory (memory.py), so later rounds do not wear away earlier ones; EXACT_WIDTH distinct codes at most."""
    return MemoryModel(d_code, size, width=EXACT_WIDTH if exact else WIDTH, scale=scale, seed=seed, dtype=np.float32, exact=exact)
