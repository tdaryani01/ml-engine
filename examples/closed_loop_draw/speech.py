"""The say action's side of the names window: its own network and its own memories. The drawing network, its canvas and its memories are not touched."""
from __future__ import annotations

import numpy as np

from examples.closed_loop_draw import fresh_window as F
from examples.closed_loop_draw import memory_run as M
from src.closed_loop.memory import MemoryModel
from src.closed_loop.names import NameMemory
from src.closed_loop.reply_net import ReplyNet
from src.closed_loop.word_key import word_key

D_KEY, D_HIDDEN, SEED, WIDTH, PROJ_SCALE = 64, 128, 1, 2048, 2.0      # picked numbers, not measured well; WIDTH = how many sentences it holds


class Speech:
    def __init__(self, n_tok: int, gap: int) -> None:
        self.n_tok, self.gap = int(n_tok), int(gap)
        self.names = NameMemory(self.n_tok, width=WIDTH, scale=M.EXACT_SCALE, d_key=D_KEY)
        self.project: MemoryModel | None = None
        self.key_size, self.proj_scale = D_KEY, PROJ_SCALE      # how the weight memory was made: needed to load it

    def blank(self) -> ReplyNet:
        return ReplyNet(D_KEY, D_HIDDEN, self.n_tok, seed=SEED)

    def key(self, sentence: str) -> np.ndarray:
        return word_key(sentence, D_KEY)      # from the words, so a sentence never heard starts near the ones that share its words

    def start(self, sentence: str) -> ReplyNet:
        net = self.blank()
        if self.project is not None:
            net.set_flat(net.flat() + self.project.read(self.key(sentence)))
        return net

    def guess(self, sentence: str) -> np.ndarray | None:
        """Its own try at a sentence it was never taught: the numbers it puts out now. None while it has learned nothing."""
        return None if self.project is None else self.start(sentence).forward(self.key(sentence))

    def token_steps(self, sentence: str, tokens: np.ndarray):
        """One boundary per step, ending as a drawing round by name does. Yields (curve, outputs); returns (net, outputs, curve)."""
        net, key = self.start(sentence), self.key(sentence)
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

    def store(self, sentence: str, label: int, tokens: np.ndarray, net: ReplyNet, out: np.ndarray) -> None:
        self.names.write(label, tokens, out)      # latest replaces
        moved = net.flat() - self.blank().flat()
        if self.project is None:
            self.project = MemoryModel(D_KEY, moved.size, width=WIDTH, scale=PROJ_SCALE, seed=SEED + 1, dtype=np.float32, exact=True)
        self.project.write(self.key(sentence), moved)
