# examples/closed_loop_draw/assemble.py
"""Build closed-loop draw stack from a config dict (app layer)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from config.constants import EngineBackend
from examples.closed_loop_draw.actor import DrawActor
from examples.closed_loop_draw.cnn_encoder import CnnUpstreamEncoder
from examples.closed_loop_draw.stroke_path import StrokePathFeedback
from examples.closed_loop_draw.env import CanvasReconstructionLoss, SoftCanvasEnv
from examples.closed_loop_draw.targets import target_circle
from src.closed_loop import (
    ClosedLoopTrainer,
    ConditioningBank,
    LinearAdapter,
    TokenInterleaver,
)
from src.model_factory import ModelFactory


@dataclass
class DrawApp:
    trainer: ClosedLoopTrainer
    cnn: Any
    mhsa: Any
    encoder: CnnUpstreamEncoder
    adapter: LinearAdapter
    action_embed: LinearAdapter
    conditioning: ConditioningBank
    env: SoftCanvasEnv
    loss_fn: CanvasReconstructionLoss
    actor: DrawActor
    cfg: dict[str, Any]
    goal_adapter: Any = None            # only with closed_loop.target_conditioning: a learned map from the pooled target image to the goal embedding (the model sees WHICH drawing it is asked for, not only the command id)

    @property
    def max_steps(self) -> int:
        return int(self.cfg["closed_loop"]["max_steps"])

    @property
    def batch_size(self) -> int:
        return int(self.cfg["closed_loop"]["batch_size"])

    @property
    def lr(self) -> float:
        return float(self.cfg["optimization"]["learning_rate"])

    def close(self) -> None:
        rt = getattr(self.mhsa, "_contract_runtime", None)
        if rt is not None:
            rt.close()
            self.mhsa._contract_runtime = None


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return cfg


def _schema_template(cfg: dict[str, Any]) -> dict[str, Any]:
    """TM-authoritative dynamic dims (top-level or under ``architecture``)."""
    template = cfg.get("schema_template")
    if isinstance(template, dict):
        return template
    arch = cfg.get("architecture")
    if isinstance(arch, dict) and isinstance(arch.get("schema_template"), dict):
        return arch["schema_template"]
    return {}


def _default_spatial_pipeline(in_channels: int) -> list[dict[str, Any]]:
    return [
        {
            "type": "conv",
            "in_channels": in_channels,
            "out_channels": 4,
            "kernel_size": 5,
            "stride": 1,
            "pad": 2,
        },
        {"type": "relu"},
        {"type": "pool", "pool_size": 2, "stride": 2},
        {
            "type": "conv",
            "in_channels": 4,
            "out_channels": 8,
            "kernel_size": 5,
            "stride": 1,
            "pad": 2,
        },
        {"type": "relu"},
        {"type": "pool", "pool_size": 2, "stride": 2},
        {"type": "flatten"},
    ]


def _weight_decay(cfg: dict[str, Any]) -> float:
    """``optimization.weight_decay`` (an L2 penalty, which the engine calls lam_l2; the launcher reads the same key, ``src/launcher/payload.py``): 0.0 when absent, so a config without it builds the model it always did."""
    return float((cfg.get("optimization") or {}).get("weight_decay") or 0.0)


def make_cnn(cfg: dict[str, Any], *, seed: int = 0):
    # schema_template (TM authority) wins; legacy cnn_encoder keys are fallback.
    st = _schema_template(cfg)
    ce = cfg.get("cnn_encoder", {})
    shape = list(
        st["input_shape"]
        if st.get("input_shape") is not None
        else ce.get("input_shape", cfg["closed_loop"]["canvas"])
    )
    feature_dim = int(ce.get("feature_dim", 16))
    pipeline = (
        st.get("spatial_pipeline")
        or ce.get("spatial_pipeline")
        or _default_spatial_pipeline(int(shape[0]))
    )
    dense_head = list(
        st["dense_head"]
        if st.get("dense_head") is not None
        else ce.get("dense_head", [])
    )
    np.random.seed(seed)
    return ModelFactory.create_model(
        "cnn",
        layer_sizes=[feature_dim],
        backend=EngineBackend.NATIVE,
        optimizer="adam",
        task_type="regression",
        lam_l1=0.0,
        lam_l2=_weight_decay(cfg),
        p_dropout=0.0,
        contract_list_enabled=False,
        cnn_config={
            "input_shape": shape,
            "spatial_pipeline": pipeline,
            "dense_head": dense_head,
        },
    )


def make_mhsa(cfg: dict[str, Any], *, seed: int = 1):
    cl = cfg["closed_loop"]
    # schema_template (TM authority) wins; legacy `mhsa` keys are fallback.
    st = _schema_template(cfg)
    mh = cfg.get("mhsa", {})
    max_steps = int(cl["max_steps"])

    def _pick(name: str, legacy_default: Any) -> Any:
        if st.get(name) is not None:
            return st[name]
        return mh.get(name, legacy_default)

    action_dim = int(_pick("action_dim", 4))
    if cl.get("stroke_ink", False):      # the one switch: a stroke is its two ends and its ink
        if action_dim != 4:
            raise ValueError(f"closed_loop.stroke_ink adds the fifth number to a 4-number stroke; action_dim is {action_dim}, leave it at 4")
        action_dim = 5
    # The interleaver fixes the emitted sequence length; max_seq_len must cover it.
    required_T = TokenInterleaver.seq_len(max_steps) + int(cl.get("memory_tokens", 0))      # memory tokens sit in front
    provided_T = (
        st.get("max_seq_len")
        if st.get("max_seq_len") is not None
        else mh.get("max_seq_len")
    )
    max_seq_len = (
        max(required_T, int(provided_T)) if provided_T is not None else required_T
    )
    np.random.seed(seed)
    return ModelFactory.create_model(
        "mhsa",
        layer_sizes=[action_dim],
        backend=EngineBackend.NATIVE,
        optimizer="adam",
        mhsa_config={
            "d_model": int(_pick("d_model", 32)),
            "num_heads": int(_pick("num_heads", 4)),
            "max_seq_len": max_seq_len,
            "action_dim": action_dim,
            "ffn_mult": int(_pick("ffn_mult", 2)),
            "num_layers": int(_pick("num_layers", 1)),
            "use_pos_encoding": bool(_pick("use_pos_encoding", False)),
            "use_input_proj": bool(_pick("use_input_proj", False)),
        },
        contract_list_enabled=True,
        lam_l2=_weight_decay(cfg),
        lam_l1=0.0,
    )


def make_target(cfg: dict[str, Any], batch_size: int | None = None) -> np.ndarray:
    from examples.closed_loop_draw.commands import ALIASES, COMMANDS, load_command_target

    cl = cfg["closed_loop"]
    C, H, W = (int(x) for x in cl["canvas"])
    B = int(batch_size if batch_size is not None else cl["batch_size"])
    tgt = cl.get("target", {})
    kind = str(tgt.get("kind", "stock")).lower()

    if kind == "procedural_circle":
        return target_circle(
            batch_size=B,
            height=H,
            width=W,
            channels=C,
            radius=float(tgt.get("radius", 0.55)),
            edge_soft=float(tgt.get("edge_soft", tgt.get("sigma", 0.08))),
        )

    if kind in COMMANDS.values():
        cid = next(i for i, n in COMMANDS.items() if n == kind)
    elif kind in ALIASES:
        cid = ALIASES[kind]
    else:
        cid = int(cl.get("command_id", 0))
    return load_command_target(cid, batch_size=B, height=H, width=W, channels=C)



def assemble(cfg: dict[str, Any], *, seed: int = 0) -> DrawApp:
    """Wire CNN encoder + adapters + MHSA + canvas env into a ClosedLoopTrainer."""
    cl = cfg["closed_loop"]
    C, H, W = (int(x) for x in cl["canvas"])
    cnn = make_cnn(cfg, seed=seed)
    mhsa = make_mhsa(cfg, seed=seed + 1)
    # Keep action-head logits small so tanh starts near 0 (avoids ±1 saturation).
    mhsa.weights[-1] *= float(cfg.get("closed_loop", {}).get("action_head_scale", 0.1))
    encoder = CnnUpstreamEncoder(cnn)

    probe = np.zeros((1, C, H, W), dtype=np.float32)
    V0 = encoder.encode(probe)
    d_in = int(V0.shape[1])
    encoder.zero_grad()

    adapter = LinearAdapter(d_in, mhsa.d_model, seed=seed + 2)
    action_embed = LinearAdapter(mhsa.action_dim, mhsa.d_model, seed=seed + 3)
    conditioning = ConditioningBank(
        num_commands=int(cl.get("num_commands", 2)),
        d_model=mhsa.d_model,
        seed=seed + 4,
    )
    goal_adapter = None
    if bool(cl.get("target_conditioning", False)):
        pool = int(cl.get("target_pool", 7))
        goal_adapter = LinearAdapter(C * pool * pool, mhsa.d_model, seed=seed + 5)
    env = SoftCanvasEnv(
        height=H,
        width=W,
        channels=C,
        sigma=float(cl.get("sigma", 0.1)),
        action_scale=float(cl.get("action_scale", 0.85)),
        continuity_weight=float(cl.get("continuity_weight", 0.0)),
        stroke_ink=bool(cl.get("stroke_ink", False)), ink_cost=float(cl.get("stroke_ink_cost", 0.0)),
    )
    loss_fn = CanvasReconstructionLoss(
        terminal_only=bool(cl.get("terminal_loss", True)),
        max_steps=int(cl["max_steps"]),
        kind=str(cl.get("loss_kind", "balanced")),
        fg_alpha=float(cl.get("fg_alpha", 15.0)),
        fg_thresh=float(cl.get("fg_thresh", 0.05)),
        blur_sigmas=cl.get("loss_blur_sigmas", None),
        blur_weights=cl.get("loss_blur_weights", None),
        blur_weights_end=cl.get("loss_blur_weights_end", None),
        edt_weight=float(cl.get("loss_edt_weight", 0.0)),
        edt_sym_weight=float(cl.get("loss_edt_sym_weight", 0.0)),
        edt_soft_tau=float(cl.get("loss_edt_soft_tau", 2.0)),
    )
    # Domain adapter implementing the generic Actor protocol. From Phase 2 the
    # trainer talks ONLY to actor / env / loss_fn.
    actor = DrawActor(
        mhsa=mhsa,
        encoder=encoder,
        adapter=adapter,
        action_embed=action_embed,
        conditioning=conditioning,
        goal_adapter=goal_adapter,
        target_pool=int(cl.get("target_pool", 7)),
    )
    trainer = ClosedLoopTrainer(
        actor=actor,
        env=env,
        loss_fn=loss_fn,
        max_steps=int(cl["max_steps"]),
    )
    # four switches, all off by default (an old config runs as before)
    actor.interleaver.number_amp = float(cl.get("stroke_number_amp", 0.0))
    encoder.own_memory = bool(cl.get("own_stroke_memory", False))
    env.erase_on_full = bool(cl.get("erase_on_full", False))
    env.move_on_full = bool(cl.get("move_on_full", False))
    if int(cl.get("memory_tokens", 0)) > 0:      # the reader of a memory code; the code is the size of the network's end output (all its actions of one pass)
        actor.add_reader(int(cl["max_steps"]) * mhsa.action_dim, int(cl["memory_tokens"]))
    if cl.get("adam_beta2") is not None:      # Adam's second memory, on every part that learns
        for opt in (actor.mhsa.optimizer, actor.adapter, actor.action_embed, actor.conditioning, actor.goal_adapter, encoder.cnn.optimizer, actor.reader):
            if opt is None:
                continue
            opt.beta2 = float(cl["adam_beta2"])
    if cl.get("learn_stroke_path", False):
        trainer.feedback = StrokePathFeedback(encoder)
    app = DrawApp(
        trainer=trainer,
        cnn=cnn,
        mhsa=mhsa,
        encoder=encoder,
        adapter=adapter,
        action_embed=action_embed,
        conditioning=conditioning,
        env=env,
        loss_fn=loss_fn,
        actor=actor,
        cfg=cfg,
        goal_adapter=goal_adapter,
    )

    # Deferred import avoids the assemble <-> draw_checkpoint cycle.
    def _checkpoint_blob(version: int, val_loss: float) -> bytes:
        from examples.closed_loop_draw.draw_checkpoint import build_checkpoint_blob

        return build_checkpoint_blob(
            app,
            version=int(version),
            cfg=cfg,
            lr=float(cfg.get("optimization", {}).get("learning_rate", 0.0)),
            val_loss=val_loss,
        )

    actor.checkpoint_fn = _checkpoint_blob
    return app


__all__ = [
    "DrawApp",
    "assemble",
    "load_config",
    "make_cnn",
    "make_mhsa",
    "make_target",
]
