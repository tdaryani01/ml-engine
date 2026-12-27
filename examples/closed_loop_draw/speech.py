"""The say action's side of the names window: its own network and its own memories. The drawing network, its canvas and its memories are not touched."""
from __future__ import annotations

import numpy as np

from examples.closed_loop_draw import fresh_window as F
from examples.closed_loop_draw import memory_run as M
from src.closed_loop.memory import MemoryModel
from src.closed_loop.names import NameMemory
from src.closed_loop.reply_net import ReplyNet

D_KEY, D_HIDDEN, SEED, WIDTH, PROJ_SCALE = 64, 128, 1, 1024, 0.5


class Speech:
    def __init__(self, n_tok: int, gap: int) -> None:
        self.n_tok, self.gap = int(n_tok), int(gap)
        self.names = NameMemory(self.n_tok, width=WIDTH, scale=M.EXACT_SCALE, d_key=D_KEY)
        self.project: MemoryModel | None = None

    def blank(self) -> ReplyNet:
        return ReplyNet(D_KEY, D_HIDDEN, self.n_tok, seed=SEED)

    def key(self, label: int) -> np.ndarray:
        return np.random.default_rng(3_000_003 + label).standard_normal(D_KEY)

    def start(self, code) -> ReplyNet:
        net = self.blank()
        if code is not None and self.project is not None:
            net.set_flat(net.flat() + self.project.read(code))
        return net

    def token_steps(self, label: int, tokens: np.ndarray, code):
        """One boundary per step, ending as a drawing round by name does. Yields (curve, outputs); returns (net, outputs, curve)."""
        net, key = self.start(code), self.key(label)
        dist = lambda a: float(np.sqrt(np.mean((a - tokens) ** 2)))
        out = net.forward(key)
        curve, stall = [dist(out)], 0
        best = curve[0]
        yield curve, out
        while len(curve) <= F.BOUNDARIES and stall < self.gap:
            for _ in range(F.STEPS):
                net.step(key, tokens, F.RATE)
            out = net.forward(key)
            curve.append(dist(out))
            if curve[-1] < best:
                best, stall = curve[-1], 0
            else:
                stall += 1
            yield curve, out
        return net, out, curve

    def store(self, label: int, tokens: np.ndarray, net: ReplyNet, out: np.ndarray) -> None:
        self.names.write(label, tokens, out)      # latest replaces
        moved = net.flat() - self.blank().flat()
        if self.project is None:
            self.project = MemoryModel(self.n_tok, moved.size, width=WIDTH, scale=PROJ_SCALE, seed=SEED + 1, dtype=np.float32, exact=True)
        self.project.write(out, moved)
