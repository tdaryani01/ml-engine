"""BackpropFeedback plus the path it leaves out: stroke -> canvas -> what the model sees before the NEXT stroke.

``BackpropFeedback`` carries d(loss)/d(canvas) back through the canvas only. Here the gradient that reaches the encoder's input at each step is added to that carry,
so an earlier stroke is also told how its mark changed the strokes after it. Needs ``encoder.own_memory`` (each step's own cache)."""
from __future__ import annotations

from typing import Any

import numpy as np

from examples.closed_loop_draw.env import require_scorable
from src.closed_loop.trainer import RolloutResult


class StrokePathFeedback:
    def __init__(self, encoder: Any) -> None:
        if not encoder.own_memory:
            raise ValueError("learn_stroke_path needs own_stroke_memory: without it every step's backward uses the last step's cache")
        self.encoder = encoder

    def run(self, trainer: Any, *, goal: Any, lr: float, apply_updates: bool = True) -> RolloutResult:
        trainer.actor.zero_grad()
        frames, actions, step_losses, total = trainer._forward(goal, score=True)
        aux_loss, d_aux = trainer.env.aux_loss()
        total += float(aux_loss)
        carry = np.zeros_like(frames[trainer.max_steps], dtype=np.float32)
        seen: dict[int, np.ndarray] = {}
        self.encoder.input_grads = seen
        try:
            for t in range(trainer.max_steps, 0, -1):
                i = t - 1
                d_after = trainer.loss_fn.step_obs_grad(frames[t], goal, i) + carry
                dA, carry = trainer.env.step_backward(i, d_after)
                if d_aux is not None:
                    dA = dA + d_aux[i]
                trainer.actor.accumulate_grads(t, dA)
                if i in seen:      # every later step has been back-propagated, so the sum for observation i is complete
                    carry = carry + seen[i].reshape(carry.shape).astype(np.float32)
        finally:
            self.encoder.input_grads = None
        trainer.actor.backward_done()
        if apply_updates:
            trainer.actor.apply_updates(lr)
        extras: dict[str, Any] = {"step_losses": step_losses, "frames": frames}
        if aux_loss:
            extras["aux_loss"] = float(aux_loss)
        return RolloutResult(total_loss=float(total), actions=actions, seq_lens=trainer._seq_lens(), extras=extras)


class TokenPathFeedback:
    """The same path as ``StrokePathFeedback`` (output -> canvas -> what is seen before the next output), scored by the distance of the outputs to the goal's tokens.
    The loss is the mean squared difference of ``demonstration_options.step_action_loss``; nothing of the canvas is scored."""

    def __init__(self, encoder: Any) -> None:
        if not encoder.own_memory:
            raise ValueError("TokenPathFeedback needs own_stroke_memory")
        self.encoder = encoder

    def run(self, trainer: Any, *, goal: Any, lr: float, apply_updates: bool = True) -> RolloutResult:
        require_scorable(goal)
        if getattr(goal, "tokens", None) is None:
            raise ValueError("nothing to score: a token round needs tokens")
        trainer.actor.zero_grad()
        frames, actions, _, _ = trainer._forward(goal, score=False)
        d = [np.asarray(a, np.float32) - goal.tokens[:, t] for t, a in enumerate(actions)]
        carry = np.zeros_like(frames[trainer.max_steps], dtype=np.float32)
        seen: dict[int, np.ndarray] = {}
        self.encoder.input_grads = seen
        try:
            for t in range(trainer.max_steps, 0, -1):
                i = t - 1
                dA, carry = trainer.env.step_backward(i, carry)
                trainer.actor.accumulate_grads(t, dA + (2.0 * d[i] / d[i].size).astype(np.float32))
                if i in seen:
                    carry = carry + seen[i].reshape(carry.shape).astype(np.float32)
        finally:
            self.encoder.input_grads = None
        trainer.actor.backward_done()
        if apply_updates:
            trainer.actor.apply_updates(lr)
        return RolloutResult(total_loss=float(np.mean([x ** 2 for x in d])), actions=actions, seq_lens=trainer._seq_lens(), extras={"frames": frames})
