"""A small network for an action that is a list of numbers and nothing else: a key vector in, the numbers out. It touches no environment: nothing is rendered or
fed back. It knows nothing of what the key or the numbers stand for. One tanh layer, linear output, Adam."""
from __future__ import annotations

import numpy as np


class ReplyNet:
    def __init__(self, d_in: int, d_hidden: int, d_out: int, *, seed: int, beta1: float = 0.9, beta2: float = 0.95) -> None:
        rng = np.random.default_rng(seed)
        self.p = [rng.standard_normal((d_in, d_hidden)) / np.sqrt(d_in), np.zeros(d_hidden), rng.standard_normal((d_hidden, d_out)) * 0.01, np.zeros(d_out)]
        self.beta1, self.beta2, self.t = beta1, beta2, 0
        self.m = [np.zeros_like(a) for a in self.p]
        self.v = [np.zeros_like(a) for a in self.p]

    def flat(self) -> np.ndarray:
        return np.concatenate([a.ravel() for a in self.p])

    def set_flat(self, x: np.ndarray) -> None:
        i = 0
        for a in self.p:
            a[...] = x[i:i + a.size].reshape(a.shape)
            i += a.size

    def forward(self, key: np.ndarray) -> np.ndarray:
        W1, b1, W2, b2 = self.p
        return (np.tanh(key @ W1 + b1) @ W2 + b2).astype(np.float32)

    def step(self, key: np.ndarray, want: np.ndarray, lr: float) -> None:
        """One step down the mean squared distance of the outputs to ``want``."""
        W1, b1, W2, b2 = self.p
        h = np.tanh(key @ W1 + b1)
        d_out = 2.0 * (h @ W2 + b2 - want) / want.size
        d_h = (W2 @ d_out) * (1.0 - h * h)
        self.t += 1
        for a, g, m, v in zip(self.p, (np.outer(key, d_h), d_h, np.outer(h, d_out), d_out), self.m, self.v):
            m[...] = self.beta1 * m + (1 - self.beta1) * g
            v[...] = self.beta2 * v + (1 - self.beta2) * g * g
            a -= lr * (m / (1 - self.beta1 ** self.t)) / (np.sqrt(v / (1 - self.beta2 ** self.t)) + 1e-8)
