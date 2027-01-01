"""A policy with a small inner state (a GRU): carried from turn to turn inside a game, cleared when the game starts. Nothing says what goes in it."""
import numpy as np
from src.closed_loop.demonstration_options import MlpActor

def sig(v): return 1.0 / (1.0 + np.exp(-v))

class GruActor(MlpActor):      # Adam and saving come from MlpActor, which works over self.params
    def __init__(self, obs_dim, action_dim, hidden, *, seed=0, dtype=np.float32):
        rng = np.random.default_rng(seed)
        self.action_dim, self.hidden, self.dtype = int(action_dim), int(hidden), dtype
        r = lambda a, b: (rng.standard_normal((a, b)) * np.sqrt(1.0 / a)).astype(dtype)
        p = {}
        for g in "zrc":
            p["W" + g], p["U" + g], p["b" + g] = r(obs_dim, hidden), r(hidden, hidden), np.zeros((1, hidden), dtype)
        p["W2"], p["b2"] = r(hidden, action_dim), np.zeros((1, action_dim), dtype)
        self.params = p
        self._g = {k: np.zeros_like(v) for k, v in p.items()}; self._m = {k: np.zeros_like(v) for k, v in p.items()}; self._v = {k: np.zeros_like(v) for k, v in p.items()}
        self._t = 0; self._cache = []
    def reset(self, batch_size, goal, max_steps):
        self._cache = []
        self.h = np.zeros((batch_size, self.hidden), self.dtype); self.carry = np.zeros_like(self.h)
    def act(self, obs):
        p = self.params; x = np.ascontiguousarray(obs, dtype=self.dtype); h = self.h
        z = sig(x @ p["Wz"] + h @ p["Uz"] + p["bz"]); r = sig(x @ p["Wr"] + h @ p["Ur"] + p["br"])
        c = np.tanh(x @ p["Wc"] + (r * h) @ p["Uc"] + p["bc"])
        self.h = (1 - z) * h + z * c
        self._cache.append((x, h, z, r, c, self.h))
        return self.h @ p["W2"] + p["b2"]
    def accumulate_grads(self, t, d_action):      # called last turn first, so what later turns need from the state arrives in self.carry
        p, G = self.params, self._g
        x, h, z, r, c, new = self._cache[t - 1]
        dA = np.asarray(d_action, dtype=self.dtype)
        G["W2"] += new.T @ dA; G["b2"] += dA.sum(0, keepdims=True)
        g = dA @ p["W2"].T + self.carry
        back = g * (1 - z)
        dc = g * z * (1 - c * c)
        G["Wc"] += x.T @ dc; G["Uc"] += (r * h).T @ dc; G["bc"] += dc.sum(0, keepdims=True)
        drh = dc @ p["Uc"].T
        back += drh * r
        dr = drh * h * r * (1 - r)
        G["Wr"] += x.T @ dr; G["Ur"] += h.T @ dr; G["br"] += dr.sum(0, keepdims=True)
        dz = g * (c - h) * z * (1 - z)
        G["Wz"] += x.T @ dz; G["Uz"] += h.T @ dz; G["bz"] += dz.sum(0, keepdims=True)
        self.carry = back + dr @ p["Ur"].T + dz @ p["Uz"].T
