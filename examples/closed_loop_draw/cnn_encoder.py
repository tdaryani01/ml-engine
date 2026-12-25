# examples/closed_loop_draw/cnn_encoder.py
"""CNN-as-UpstreamEncoder wrapper (app layer)."""
from __future__ import annotations

import copy

import numpy as np

from src.cnn_network import CNNNetwork
from src.training_cache import ForwardCache, new_forward_cache


class CnnUpstreamEncoder:
    """
    Wraps a CNNNetwork as a closed-loop UpstreamEncoder.

    ``encode`` runs a training forward and returns the network output.
    Multi-step BPTT stashes one ForwardCache per encode (``backward_at``).
    """

    def __init__(self, cnn: CNNNetwork) -> None:
        self.cnn = cnn
        self._caches: list[ForwardCache] = []
        self._out_dim: int | None = None
        self.own_memory = False                       # True: each encode keeps its own copy of the output and cache (otherwise the steps share one buffer and backward uses the last step's values for all)
        self.input_grads: dict[int, np.ndarray] | None = None      # a dict: backward_at adds d(loss)/d(observation) of its step here
        self.clip_sd: float | None = None      # DrawSession.set_input_clip: the observation is clipped at this many sd around its mean (None = off, as before)

    @property
    def out_dim(self) -> int:
        if self._out_dim is None:
            raise RuntimeError("encode once before reading out_dim")
        return int(self._out_dim)

    def clip(self, obs: np.ndarray) -> np.ndarray:
        """The input clip (DrawSession.set_input_clip), the one place it is applied: ``encode`` (training and every evaluation rollout) and the probe's forward both go through it."""
        obs = np.ascontiguousarray(obs, dtype=np.float32)
        if self.clip_sd is not None:
            m, sd = float(obs.mean()), float(obs.std())
            if sd > 0.0:
                obs = np.ascontiguousarray(np.clip(obs, m - self.clip_sd * sd, m + self.clip_sd * sd), dtype=np.float32)
        return obs

    def encode(self, obs: np.ndarray) -> np.ndarray:
        obs = self.clip(obs)
        cache = new_forward_cache(len(self.cnn.layers), len(self.cnn._dense_w_indices))
        out = self.cnn._forward(obs, training=True, cache=cache)
        if self.own_memory:
            out, cache = np.array(out, copy=True), copy.deepcopy(cache)
        self._caches.append(cache)
        self._out_dim = int(out.shape[1])
        return np.ascontiguousarray(out, dtype=np.float32)

    def backward(self, dV: np.ndarray) -> None:
        if not self._caches:
            raise RuntimeError("backward without encode")
        self.backward_at(len(self._caches) - 1, dV)

    def backward_at(self, step_idx: int, dV: np.ndarray) -> None:
        cache = self._caches[step_idx]
        if self.input_grads is None:
            self.cnn.accumulate_grads_from_delta(cache, dV)
            return
        layer = self.cnn.layers[0]
        backward, got = layer.backward, []

        def keep(*a, **k):
            r = backward(*a, **k)
            got.append(None if r is None else np.array(r, copy=True))
            return r

        had = "backward" in vars(layer)
        layer.backward = keep
        try:
            self.cnn.accumulate_grads_from_delta(cache, dV)
        finally:
            if had:
                layer.backward = backward
            else:
                del layer.backward
        if len(got) != 1 or got[0] is None:
            raise RuntimeError("the encoder's first layer gave no input gradient")
        self.input_grads[step_idx] = self.input_grads.get(step_idx, 0) + got[0]

    def zero_grad(self) -> None:
        self.cnn.zero_pending_grads()
        self._caches.clear()

    def apply_pending(self, lr: float) -> None:
        self.cnn.apply_pending_grads(float(lr))
        self._caches.clear()
