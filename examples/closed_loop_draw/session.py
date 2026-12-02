# examples/closed_loop_draw/session.py
"""A headless draw training session: the pieces a controller needs (train n trajectories, score a held-out shape with no updates, fork and restore the whole
training state, change the rate) with no window and no network. The window (interactive.py) and the Training Manager's brain controller call the same functions.

``val`` is a no-update rollout on a held-out stock shape, scored as ``src.closed_loop.fit`` scores it (the terminal loss), so a draw run's validation means
what it means for every closed-loop fit. The draw rollout has no sampling noise (``BackpropFeedback``): the same weights give the same val, so ``val(k)`` is the
mean of k identical rollouts and ``k`` buys nothing; the spread between runs comes from the seed (the initial weights), not from the rollout.

``fork``/``restore`` copy EVERYTHING that decides the next update: the weights and Adam moments of the MHSA (``capture_state``) plus the adapters', the conditioning
bank's and the CNN optimiser's moments and step counters, which ``capture_state`` does not carry. A restore followed by the same trajectories gives the same losses. ``fork`` refuses (TypeError) a part whose moments sit in a container it would silently skip; ``restore`` refuses (ValueError) a moment list whose length or None slots changed since the fork.
Tests: test_session.py. The guards run on stand-in parts (no kernels, no assets); the exact-trajectory tests need the native kernels and are skipped where they are not built. The ml CI collects testing/, not examples/: the guards are in testing/test_closed_loop_draw_session_guards.py (they run in CI); the exact-trajectory tests here do not.
"""
from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from examples.closed_loop_draw.assemble import assemble, load_config
from examples.closed_loop_draw.commands import STOCK_COMMAND_IDS, load_command_target, resolve_command
from examples.closed_loop_draw.goal import DrawGoal
from src.closed_loop.fit import terminal_loss
from src.closed_loop.state import capture_state, restore_state

_PLAIN = (int, float, bool, np.integer, np.floating)

# the model shape a session may be built with (schema_template keys read by assemble.make_mhsa / make_cnn): a shape is fixed for the life of a session, a new shape is a new session
SHAPE_KEYS = frozenset({"d_model", "num_heads", "num_layers", "ffn_mult", "dense_head", "spatial_pipeline"})


@dataclass
class Fork:
    """One copy of the whole training state (opaque to callers)."""
    state: dict[str, np.ndarray]
    extra: dict[str, dict[str, Any]]


_STATE_ATTRS = {"adapter": ("W", "b", "_mW", "_vW", "_mb", "_vb", "_t"), "action_embed": ("W", "b", "_mW", "_vW", "_mb", "_vb", "_t"), "goal_adapter": ("W", "b", "_mW", "_vW", "_mb", "_vb", "_t"), "conditioning": ("embeddings", "_m", "_v", "_t")}      # the weights and Adam state of the small modules; NOT their forward caches (``_last_x``) or gradients


def _holds_arrays(v: Any) -> bool:
    """True for a container (dict, list, tuple) with an array anywhere inside: a moment store that ``_copyable`` would silently skip."""
    if isinstance(v, np.ndarray):
        return True
    if isinstance(v, dict):
        v = list(v.values())
    return isinstance(v, (list, tuple)) and any(_holds_arrays(x) for x in v)


def _copyable(v: Any) -> bool:
    if isinstance(v, np.ndarray) or isinstance(v, _PLAIN):
        return True
    return isinstance(v, list) and all(x is None or isinstance(x, np.ndarray) for x in v)


class DrawSession:
    def __init__(self, cfg: dict[str, Any] | str | Path, *, seed: int, train_command: int, val_command: int, lr: float | None = None, train_target: np.ndarray | None = None, weight_decay: float | None = None, batch_size: int | None = None, shape: dict[str, Any] | None = None, dropout: float | None = None, input_clip_sd: float | None = None) -> None:
        self.cfg = copy.deepcopy(load_config(cfg) if isinstance(cfg, (str, Path)) else cfg)      # always a copy: the setters below write into it, and the caller's dict must not change
        if weight_decay is not None or batch_size is not None or shape:      # the window's setup knobs (design 4c (1), (4), (9), 13, 13a)
            if weight_decay is not None:
                self.cfg.setdefault("optimization", {})["weight_decay"] = float(weight_decay)
            if batch_size is not None:
                self.cfg.setdefault("closed_loop", {})["batch_size"] = int(batch_size)
            if shape:
                st = self.cfg.setdefault("schema_template", {})
                bad = sorted(set(shape) - SHAPE_KEYS)
                if bad:
                    raise ValueError(f"unknown shape key(s) {bad}: the model shape is {sorted(SHAPE_KEYS)}")
                st.update(shape)
        if train_command == val_command and train_target is None:
            raise ValueError("the validation shape must differ from the training shape (only a drawing of one's own is validated on itself: what you want matched is the drawing)")
        sketch = resolve_command("sketch")[0]
        if train_target is not None and train_command != sketch:
            raise ValueError("a custom train_target goes with the sketch command")
        if (train_command not in STOCK_COMMAND_IDS and train_target is None) or (val_command not in STOCK_COMMAND_IDS and val_command != train_command):
            raise ValueError("train_command and val_command must be stock commands (the training shape may be the sketch command with its own train_target)")
        self.seed, self.train_command, self.val_command = int(seed), int(train_command), int(val_command)
        self.app = assemble(self.cfg, seed=self.seed)
        self.lr = float(lr if lr is not None else self.app.lr)
        if dropout is not None:      # the window's setting acts (design 4c (4): dropout on/off and tighter input clipping, acted on between runs)
            self.set_dropout(dropout)
        if input_clip_sd is not None:
            self.set_input_clip(input_clip_sd)
        self.trained = 0
        self.tick = None            # optional callback ``tick(kind)`` after each train trajectory (kind 'train') and each val rollout ('val'): the window pumps its events there; it may raise to stop the run
        self._ids = {c: np.full(self.app.batch_size, c, dtype=np.int64) for c in (self.train_command, self.val_command)}
        C, H, W = (int(x) for x in self.cfg["closed_loop"]["canvas"])
        self._target = {c: load_command_target(c, batch_size=self.app.batch_size, height=H, width=W, channels=C) for c in self._ids if c != sketch or train_target is None}
        if train_target is not None:      # the user's own drawing: (1, C, H, W), the training shape of this session
            self._target[sketch] = np.repeat(np.asarray(train_target, dtype=np.float32), self.app.batch_size, axis=0)

    def _goal(self, command: int) -> DrawGoal:
        return DrawGoal(command_ids=self._ids[command], target=self._target[command])

    def train(self, n: int) -> list[float]:
        """n update trajectories on the training shape at the current rate; the terminal loss of each."""
        out = []
        for _ in range(int(n)):
            out.append(terminal_loss(self.app.trainer.rollout_train(goal=self._goal(self.train_command), lr=self.lr, apply_updates=True)))
            self.trained += 1
            if self.tick is not None:
                self.tick("train")
        return out

    @contextlib.contextmanager
    def _evaluating(self):
        """Dropout is off while a loss is READ (val, fit, canvas): a regulariser of the training step, never of a measurement. The no-update rollouts still run the training forward (its caches feed the backward pass), so the probability itself is set to zero for the read and restored on exit, errors included. The input clip is applied in training and evaluation alike: every forward the session makes (rollouts, the probe) goes through ``CnnUpstreamEncoder.clip``."""
        cnn = getattr(self.app, "cnn", None)
        old = getattr(cnn, "p_dropout", None)
        if old is not None:
            cnn.p_dropout = 0.0
        try:
            yield
        finally:
            if old is not None:
                cnn.p_dropout = old

    def val(self, k: int = 1) -> float:
        """Mean terminal loss of k no-update rollouts on the held-out shape (identical rollouts: the draw has no sampling noise)."""
        vals = []
        with self._evaluating():
            for _ in range(max(1, int(k))):
                vals.append(terminal_loss(self.app.trainer.rollout_train(goal=self._goal(self.val_command), lr=self.lr, apply_updates=False)))
                if self.tick is not None:
                    self.tick("val")
        return float(np.mean(vals))

    def fit(self) -> float:
        """Terminal loss of one no-update rollout on the TRAINING shape's own target: the fit to the trained drawing, NOT held out (the draw is deterministic, one fixed target, no sampling). The draw test is judged on this; ``val`` (the ring-next shape) stays as a recorded column."""
        with self._evaluating():
            v = terminal_loss(self.app.trainer.rollout_train(goal=self._goal(self.train_command), lr=self.lr, apply_updates=False))
        if self.tick is not None:
            self.tick("val")
        return float(v)

    def fit_of_canvas(self, value: float | None = None) -> float:
        """The same loss ``fit`` reports, for a constant canvas: ``value`` everywhere, or (None) the mean of the training shape's target. 0.0 is the blank canvas (what an untrained model nearly draws; the level check's chance); None is the average canvas. Scored by the session's own loss at its terminal step; no rollout, no weights touched."""
        tgt = self._target[self.train_command]
        canvas = np.full_like(tgt, float(np.mean(tgt)) if value is None else float(value))
        loss = self.app.trainer.loss_fn
        return float(loss.step_loss(canvas, self._goal(self.train_command), int(self.cfg["closed_loop"]["max_steps"]) - 1))

    def fit_of_mean_canvas(self) -> float:
        """The fit of a constant canvas at the mean of the training shape's target (design 11a's reference candidate; see ``fit_of_canvas``)."""
        return self.fit_of_canvas(None)

    def canvas(self) -> np.ndarray:
        """What the model draws now for the training shape: the last frame of an inference rollout, (1, C, H, W). Does not touch the weights or the optimiser. The goal carries the training target, as the scored rollouts' goal does (``fit``): with ``closed_loop.target_conditioning`` the model sees the target image, and a goal without it would make this the picture of a different drawing than the one ``fit`` scores (without target conditioning the target is not read and the canvas is what it was)."""
        with self._evaluating():
            frames = self.app.trainer.rollout_eval(goal=DrawGoal(command_ids=self._ids[self.train_command][:1], target=self._target[self.train_command][:1])).extras["frames"]
        return frames[-1]

    def probe(self, sd: float = 17.5, seed: int = 0) -> dict[str, Any]:
        """P42 (TM design 8a): ``src.probe_forward`` on this session's own CNN forward pass (``app.cnn.predict``, the engine's, never a hand-made one), over the observations of an inference rollout on the held-out shape. Read-only: weights, optimiser and the session's state are untouched."""
        from src.probe_forward import probe_forward

        enc = self.app.encoder
        with self._evaluating():
            frames = self.app.trainer.rollout_eval(goal=self._goal(self.val_command)).extras["frames"]
            X = np.concatenate([np.asarray(f, dtype=np.float32) for f in frames], axis=0)
            return probe_forward(lambda a: self.app.cnn.predict(enc.clip(a)), X, sd=sd, seed=seed)      # the same clip as in training, then the engine's own predict

    def target(self) -> np.ndarray:
        return self._target[self.train_command][:1]

    def _parts(self) -> dict[str, Any]:
        a = self.app
        return {"adapter": a.adapter, "action_embed": a.action_embed, "conditioning": a.conditioning, "goal_adapter": getattr(a, "goal_adapter", None), "cnn_opt": getattr(a.cnn, "optimizer", None)}

    def fork(self) -> Fork:
        extra = {}
        for name, o in self._parts().items():
            if o is None:
                continue
            kept = {}
            for k, v in vars(o).items():
                if name in _STATE_ATTRS and k not in _STATE_ATTRS[name]:
                    continue
                if _copyable(v):
                    kept[k] = copy.deepcopy(v)
                elif _holds_arrays(v):
                    raise TypeError(f"{name}.{k} holds arrays in a {type(v).__name__}: fork() copies plain arrays, scalars and lists of arrays only, so its moments would not be restored; extend _copyable")
            extra[name] = kept
        return Fork(capture_state(self.app.actor), extra)

    def restore(self, f: Fork) -> None:
        for k, v in f.state.items():      # a fork is of one model shape: a session built with another shape cannot take it
            cur = self.app.actor and capture_state(self.app.actor).get(k)
            if cur is not None and getattr(cur, "shape", None) != getattr(v, "shape", None):
                raise ValueError(f"restore: {k} has shape {getattr(v, 'shape', None)} in the fork and {getattr(cur, 'shape', None)} in this session (a different model shape)")
        restore_state(self.app.actor, f.state)
        for name, o in self._parts().items():
            if o is None:
                continue
            for k, v in f.extra[name].items():
                cur = getattr(o, k, None)
                if cur is None or (isinstance(cur, list) and not cur and v):      # a fresh session: the optimiser creates its moment arrays on its first step, so they do not exist yet (found on the real engine, 2026-11-25): take the stored ones
                    setattr(o, k, copy.deepcopy(v))
                elif isinstance(cur, np.ndarray):
                    cur[...] = v
                elif isinstance(cur, list):
                    if len(cur) != len(v) or any((d is None) != (x is None) for d, x in zip(cur, v)):
                        raise ValueError(f"restore: {name}.{k} changed shape since the fork ({len(v)} slots then, {len(cur)} now, or a slot became None)")
                    for dst, src in zip(cur, v):
                        if dst is not None:
                            dst[...] = src
                else:
                    setattr(o, k, copy.deepcopy(v))

    @property
    def weight_decay(self) -> float:
        return float((self.cfg.get("optimization") or {}).get("weight_decay") or 0.0)

    def set_weight_decay(self, wd: float) -> None:
        """Change the L2 penalty (the engine's ``lam_l2``) of the MHSA and the CNN for the next update; both read it at every update (``mhsa_network._apply_grads``, ``cnn_network``). Weights and moments are untouched."""
        wd = float(wd)
        if not wd >= 0.0:
            raise ValueError(f"weight decay must be a number >= 0, got {wd!r}")
        self.cfg.setdefault("optimization", {})["weight_decay"] = wd
        for part in (self.app.mhsa, self.app.cnn):
            part.lam_l2 = wd

    @property
    def l1(self) -> float:
        return float((self.cfg.get("regularization") or {}).get("l1") or 0.0)

    def set_l1(self, l1: float) -> None:
        """Change the L1 penalty (the engine's ``lam_l1``) for the next update. Only the CNN reads it (``cnn_network`` adds ``lam_l1 / m * sign(w)`` to its gradients and ``lam_l1`` to its cost); the MHSA's gradient has no L1 term in the engine (its ``lam_l1`` is stored and unused), so the knob reaches the CNN only, as dropout does. Weights and moments are untouched; 0 = off, the default."""
        l1 = float(l1)
        if not l1 >= 0.0:
            raise ValueError(f"L1 must be a number >= 0, got {l1!r}")
        self.cfg.setdefault("regularization", {})["l1"] = l1
        self.app.cnn.lam_l1 = l1

    def grad_stats(self) -> dict[str, float]:
        """The gradient statistics of the update steps since the last call, then reset (``grad_norm_mean``, ``grad_norm_var``, ``update_weight_ratio``; only what was observed; empty when switched off or no step ran). The engine's accumulator is one per process: a caller reads it after each ``train(n)`` it wants a boundary for."""
        from src import grad_stats

        return grad_stats.drain()

    @property
    def batch_size(self) -> int:
        return int(self.app.batch_size)

    def set_batch_size(self, b: int) -> None:
        """Change the batch (trajectories per update) for the next train and val call: the targets are rebuilt at the new batch; weights and moments are untouched."""
        b = int(b)
        if b < 1:
            raise ValueError(f"batch size must be >= 1, got {b}")
        self.cfg.setdefault("closed_loop", {})["batch_size"] = b
        self._ids = {c: np.full(b, c, dtype=np.int64) for c in self._ids}
        for c in self._target:
            self._target[c] = np.repeat(self._target[c][:1], b, axis=0)

    @property
    def dropout(self) -> float:
        return float((self.cfg.get("regularization") or {}).get("dropout") or 0.0)

    def set_dropout(self, p: float) -> None:
        """Dropout on the CNN's hidden dense layers (``CNNNetwork.p_dropout``, read at every training forward; 0 = off). The MHSA has none (``mhsa_network`` fixes ``p_dropout=0.0``), so the knob reaches the CNN only; a CNN with no hidden dense layer (no ``dense_head``) has nothing to drop, and the call then changes nothing. Weights and moments are untouched."""
        p = float(p)
        if not (0.0 <= p < 1.0):
            raise ValueError(f"dropout must be a number in [0, 1), got {p!r}")
        self.cfg.setdefault("regularization", {})["dropout"] = p
        self.app.cnn.p_dropout = p

    @property
    def input_clip_sd(self) -> float | None:
        v = (self.cfg.get("ingestion") or {}).get("input_clip_sd")
        return None if v is None else float(v)

    def set_input_clip(self, sd: float | None) -> None:
        """Clip what the CNN sees (the canvas it is shown) at ``sd`` standard deviations of that observation around its mean, per call (None = off, the default). The same knob the data engine calls ``input_clip_sd``, applied to the draw's only input."""
        if sd is not None:
            sd = float(sd)
            if not (sd > 0.0 and np.isfinite(sd)):
                raise ValueError(f"input clip must be a positive number of sd (or None for off), got {sd!r}")
        self.cfg.setdefault("ingestion", {})["input_clip_sd"] = sd
        enc = getattr(self.app, "encoder", None)
        if enc is not None:
            enc.clip_sd = sd

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)

    def close(self) -> None:
        self.app.close()


def build_brain_session(cfg: dict, seed: int, train_command: int, val_command: int, train_target: Any = None) -> "DrawSession":
    """The brain window's session (one place for the window and the background worker of the fresh comparison model, so the two cannot differ): the model sees the drawing it is asked for (``target_conditioning``), and the per-boundary ring-next rollout is skipped (a recorded column only, nothing reads it)."""
    import copy

    cfg = copy.deepcopy(cfg)
    cfg["closed_loop"]["target_conditioning"] = True
    s = DrawSession(cfg, seed=seed, train_command=train_command, val_command=val_command, train_target=train_target)
    s.record_ring = False
    return s
