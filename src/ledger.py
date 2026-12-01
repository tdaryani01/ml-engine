# src/ledger.py
"""Append-only training ledger: documents, pluggable store, replay."""
from __future__ import annotations

import logging
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Protocol

import numpy as np

from src.training_session import TrainStepResult

_log = logging.getLogger(__name__)

# Document type constants
STEP_COMMAND = "step.command"
STEP_RESULT = "step.result"
STEP_CONSOLIDATED = "step.consolidated"
STEP_METRICS = "step.metrics"
STEP_COMPLETE = "step.complete"
CHECKPOINT = "checkpoint"
# Fit contract: one document per fit saying HOW it ended (es_trip | success), so a ledger
# reader (the execution engine) needs neither logs nor process state.
RUN_END = "run.end"
BRANCH_FORK = "branch.fork"
REWIND = "rewind"
PATH_RECORD = "path.record"

VERDICT_HEALTHY = "HEALTHY"
VERDICT_SUSPECT = "SUSPECT"
VERDICT_OVERFIT = "OVERFIT"


@dataclass
class BatchRef:
    """Canonical batch identity (Q5): UUID assigned at fetch time."""

    batch_id: str
    data_version: int = 1
    epoch: int = 0
    batch_idx: int = 0

    @classmethod
    def new(cls, epoch: int = 0, batch_idx: int = 0, data_version: int = 1) -> BatchRef:
        return cls(batch_id=str(uuid.uuid4()), data_version=data_version, epoch=epoch, batch_idx=batch_idx)

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "data_version": self.data_version,
            "epoch": self.epoch,
            "batch_idx": self.batch_idx,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BatchRef:
        return cls(
            batch_id=str(d["batch_id"]),
            data_version=int(d.get("data_version", 1)),
            epoch=int(d.get("epoch", 0)),
            batch_idx=int(d.get("batch_idx", 0)),
        )


@dataclass
class LedgerDocument:
    doc_type: str
    branch_id: str
    model_instance_id: str
    architecture_id: str
    body: dict[str, Any]
    lsn: int | None = None
    version: int | None = None
    step_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "lsn": self.lsn,
            "doc_type": self.doc_type,
            "branch_id": self.branch_id,
            "model_instance_id": self.model_instance_id,
            "architecture_id": self.architecture_id,
            "version": self.version,
            "step_id": self.step_id,
            "body": self.body,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LedgerDocument:
        return cls(
            lsn=d.get("lsn"),
            doc_type=str(d["doc_type"]),
            branch_id=str(d["branch_id"]),
            model_instance_id=str(d["model_instance_id"]),
            architecture_id=str(d["architecture_id"]),
            version=d.get("version"),
            step_id=d.get("step_id"),
            body=dict(d["body"]),
        )


@dataclass
class LedgerConfig:
    consolidate_every: int = 1
    checkpoint_every_steps: int = 50
    checkpoint_on_local_best: bool = True
    checkpoint_on_fork: bool = True
    keep_last_k_checkpoints: int = 20
    contract_list_enabled: bool = False  # Phase F: off until grad/benchmark parity
    native_async_submit: bool = False  # Independent of ledger I/O; see config.yaml ledger
    thin_steps: bool = False  # step documents without gradient arrays (config.schema.LedgerSettings.thin_steps)
    store_backend: str = "file_streaming"  # file_streaming | file_sync | noop | cache | queue | redis
    flush_stall_threshold: int = 64



from src.ledger_wire import (
    _pack_body,
    pack_checkpoint_body,
    pack_document,
    pack_step_complete_body,
    pack_step_result,
    unpack_document,
)


def train_step_result_to_body(result: TrainStepResult) -> dict[str, Any]:
    """In-memory step.result body — raw arrays, no wire encoding."""
    return {"_result": result}


class ThinStepError(RuntimeError):
    """A step document written under ``ledger.thin_steps`` carries no gradients; replaying it would apply nothing and leave wrong weights."""


def _replayable(result: TrainStepResult) -> TrainStepResult:
    if not result.grad_weights:
        raise ThinStepError(f"step {result.step_id} has no gradient arrays (written with ledger.thin_steps): the journal cannot be replayed; restore from a checkpoint instead")
    return result


def train_step_result_from_body(body: dict[str, Any]) -> TrainStepResult:
    if "_result" in body:
        return body["_result"]
    raise ValueError("step.result body missing _result")


def document_to_bytes(doc: LedgerDocument) -> bytes:
    if doc.doc_type == STEP_RESULT:
        result = train_step_result_from_body(doc.body)
        body_bytes = pack_step_result(result)
    elif doc.doc_type == STEP_COMPLETE:
        body_bytes = pack_step_complete_body(doc.body)
    elif doc.doc_type == CHECKPOINT:
        body_bytes = pack_checkpoint_body(doc.body)
    else:
        body_bytes = _pack_body(doc.doc_type, doc.body)
    return pack_document(
        doc_type=doc.doc_type,
        branch_id=doc.branch_id,
        model_instance_id=doc.model_instance_id,
        architecture_id=doc.architecture_id,
        body=body_bytes,
        lsn=doc.lsn,
        version=doc.version,
        step_id=doc.step_id,
    )


def document_from_bytes(data: bytes) -> LedgerDocument:
    parsed = unpack_document(data)
    body = parsed["body"]
    if parsed["doc_type"] == STEP_RESULT:
        body = {"_result": parsed["body"]["_result"]}
    elif parsed["doc_type"] == STEP_COMPLETE:
        body = parsed["body"]
    return LedgerDocument(
        lsn=parsed["lsn"],
        doc_type=parsed["doc_type"],
        branch_id=parsed["branch_id"],
        model_instance_id=parsed["model_instance_id"],
        architecture_id=parsed["architecture_id"],
        version=parsed["version"],
        step_id=parsed["step_id"],
        body=body,
    )



def _restore_exact(dst: Any, src: Any, name: str, *, hint: str) -> None:
    """Copy a checkpoint array into a model array of exactly the same shape."""
    src_shape = tuple(np.shape(src))
    dst_shape = tuple(np.shape(dst))
    if src_shape != dst_shape:
        raise ValueError(
            f"restore_model_checkpoint: {name} shape mismatch — checkpoint "
            f"{src_shape} vs model {dst_shape} (expected {hint}). The checkpoint "
            "was trained with a different input_dim / d_model; rebuild the model "
            "with the checkpoint's geometry or start fresh."
        )
    try:
        dst[...] = src
    except ValueError as exc:  # dtype / read-only / exotic broadcast failures
        raise ValueError(
            f"restore_model_checkpoint: could not restore {name} "
            f"{src_shape} into model {dst_shape}: {exc}"
        ) from exc


def capture_model_checkpoint(model: Any, version: int, val_loss: float | None = None) -> dict[str, Any]:
    """Capture an owned checkpoint snapshot safe from later bank reuse."""
    opt = model.optimizer
    body: dict[str, Any] = {
        "version": version,
        "weights": [np.copy(a) for a in model.weights],
        "biases": [np.copy(a) for a in model.biases],
        "gammas": None,
        "betas": None,
        "optimizer": {
            "type": type(opt).__name__,
            "t": int(getattr(opt, "t", 0)),
            "beta1": float(getattr(opt, "beta1", 0.9)),
            "beta2": float(getattr(opt, "beta2", 0.999)),
            "eps": float(getattr(opt, "eps", 1e-8)),
            "ms_w": (
                [np.copy(a) for a in opt.ms_w] if getattr(opt, "ms_w", None) else None
            ),
            "vs_w": (
                [np.copy(a) for a in opt.vs_w] if getattr(opt, "vs_w", None) else None
            ),
            "ms_b": (
                [np.copy(a) for a in opt.ms_b] if getattr(opt, "ms_b", None) else None
            ),
            "vs_b": (
                [np.copy(a) for a in opt.vs_b] if getattr(opt, "vs_b", None) else None
            ),
            "ms_g": (
                [np.copy(a) for a in opt.ms_g] if getattr(opt, "ms_g", None) else None
            ),
            "vs_g": (
                [np.copy(a) for a in opt.vs_g] if getattr(opt, "vs_g", None) else None
            ),
            "ms_beta": (
                [np.copy(a) for a in opt.ms_beta]
                if getattr(opt, "ms_beta", None)
                else None
            ),
            "vs_beta": (
                [np.copy(a) for a in opt.vs_beta]
                if getattr(opt, "vs_beta", None)
                else None
            ),
        },
        "val_loss": val_loss,
        "is_local_best": False,
    }
    if hasattr(model, "gammas"):
        values = getattr(model, "gammas", None)
        body["gammas"] = [np.copy(a) for a in values] if values else None
    if hasattr(model, "betas"):
        values = getattr(model, "betas", None)
        body["betas"] = [np.copy(a) for a in values] if values else None
    # Optional MHSA input projection [input_dim, d_model]. None → passthrough
    # (older blobs remain loadable; models without a projection stay untouched).
    w_in = getattr(model, "W_in", None)
    if w_in is not None:
        body["W_in"] = np.copy(w_in)
        b_in = getattr(model, "b_in", None)
        body["b_in"] = np.copy(b_in) if b_in is not None else None
        body["input_dim"] = int(getattr(model, "input_dim", 0) or 0)
        ms_w_in = getattr(model, "_ms_W_in", None)
        vs_w_in = getattr(model, "_vs_W_in", None)
        body["ms_W_in"] = np.copy(ms_w_in) if ms_w_in is not None else None
        body["vs_W_in"] = np.copy(vs_w_in) if vs_w_in is not None else None
    else:
        body["W_in"] = None
        body["b_in"] = None
    return body


_BEST_KINDS = (("weights", "best_w"), ("biases", "best_b"), ("gammas", "best_g"), ("betas", "best_beta"))


def best_to_state(best: dict[str, Any]) -> dict[str, Any]:
    """The best weights of a stopped run as the named arrays a checkpoint body already carries (``state``); None kinds are left out."""
    return {f"{prefix}{i}": np.copy(a) for kind, prefix in _BEST_KINDS for i, a in enumerate(best.get(kind) or [])}


def best_from_state(state: dict[str, Any]) -> dict[str, Any]:
    """Inverse of ``best_to_state``: lists of arrays per kind, None where the run had none."""
    out: dict[str, Any] = {}
    for kind, prefix in _BEST_KINDS:
        found = [state[f"{prefix}{i}"] for i in range(len(state)) if f"{prefix}{i}" in state]
        out[kind] = found or None
    return out


def restore_model_checkpoint(model: Any, body: dict[str, Any]) -> None:
    """Hydrate model weights and Adam state from a checkpoint body."""
    weights = body["weights"] or []
    biases = body["biases"] or []
    for i, w in enumerate(weights):
        model.weights[i][...] = w
    for i, b in enumerate(biases):
        model.biases[i][...] = b
    if body.get("gammas") and hasattr(model, "gammas"):
        for i, g in enumerate(body["gammas"] or []):
            model.gammas[i][...] = g
    if body.get("betas") and hasattr(model, "betas"):
        for i, b in enumerate(body["betas"] or []):
            model.betas[i][...] = b
    # MHSA input projection: only when the target model has one (older blobs
    # omit W_in → direct passthrough, model keeps its initialized projection).
    ckpt_w_in = body.get("W_in")
    model_w_in = getattr(model, "W_in", None)
    if ckpt_w_in is not None and model_w_in is None:
        # The checkpoint was trained with an input projection this model lacks
        # (input_dim == d_model and use_input_proj off): those weights are lost.
        _log.warning(
            "restore_model_checkpoint: checkpoint has W_in %s (input_dim=%s) but "
            "the target model has no input projection — W_in/b_in DROPPED. "
            "Rebuild the model with input_dim=%s to keep them.",
            tuple(np.shape(ckpt_w_in)),
            body.get("input_dim"),
            body.get("input_dim") or (np.shape(ckpt_w_in)[0] if np.ndim(ckpt_w_in) else "?"),
        )
    elif ckpt_w_in is not None:
        # Explicit shape checks: NumPy would otherwise broadcast a compatible
        # but wrong shape silently, or fail with a bare broadcast error.
        _restore_exact(model_w_in, ckpt_w_in, "W_in", hint="[input_dim, d_model]")
        ckpt_b_in = body.get("b_in")
        model_b_in = getattr(model, "b_in", None)
        if ckpt_b_in is not None and model_b_in is not None:
            _restore_exact(model_b_in, ckpt_b_in, "b_in", hint="[1, d_model]")
        for attr, key in (("_ms_W_in", "ms_W_in"), ("_vs_W_in", "vs_W_in")):
            cur = getattr(model, attr, None)
            saved = body.get(key)
            if cur is None or saved is None:
                continue
            if tuple(np.shape(cur)) != tuple(np.shape(saved)):
                _log.warning(
                    "restore_model_checkpoint: %s shape %s != model %s — Adam "
                    "moment reset to zero for W_in",
                    key,
                    tuple(np.shape(saved)),
                    tuple(np.shape(cur)),
                )
                continue
            cur[...] = saved
    if hasattr(model, "_sync_restored_weights"):
        model._sync_restored_weights()

    opt = model.optimizer
    o = body["optimizer"]
    opt.t = int(o["t"])
    if hasattr(opt, "beta1"):
        opt.beta1 = float(o.get("beta1", opt.beta1))
    if hasattr(opt, "beta2"):
        opt.beta2 = float(o.get("beta2", opt.beta2))
    if hasattr(opt, "eps"):
        opt.eps = float(o.get("eps", opt.eps))
    opt._setup_done = True
    opt.ms_w = o.get("ms_w") or [np.zeros_like(w) for w in model.weights]
    opt.vs_w = o.get("vs_w") or [np.zeros_like(w) for w in model.weights]
    opt.ms_b = o.get("ms_b") or [np.zeros_like(b) for b in model.biases]
    opt.vs_b = o.get("vs_b") or [np.zeros_like(b) for b in model.biases]
    opt.ms_g = o.get("ms_g")
    opt.vs_g = o.get("vs_g")
    opt.ms_beta = o.get("ms_beta")
    opt.vs_beta = o.get("vs_beta")


class LedgerStore(Protocol):
    def push(self, doc: LedgerDocument) -> int: ...
    def begin_flush(self) -> bool: ...
    def try_reap_flush(self) -> bool: ...
    def has_flush_pending(self) -> bool: ...
    def queue_pending(self) -> bool: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...
    def get(self, lsn: int) -> LedgerDocument: ...
    def scan(self, from_lsn: int = 1, to_lsn: int | None = None) -> Iterator[LedgerDocument]: ...
    def head_lsn(self) -> int: ...
    def put_checkpoint(self, doc: LedgerDocument) -> None: ...
    def get_checkpoint(self, branch_id: str, version: int) -> LedgerDocument | None: ...


@dataclass
class TrainingLedger:
    """High-level ledger: branch head, step documents, checkpoints, replay."""

    store: LedgerStore
    branch_id: str = "main"
    model_instance_id: str = "default"
    architecture_id: str = "unknown"
    version: int = 0
    frozen: bool = False
    _best_val_loss: float = field(default=float("inf"), repr=False)
    # The run config this ledger's checkpoints belong to (set once by the controller); stored in every checkpoint.
    run_config: dict[str, Any] | None = field(default=None, repr=False)
    # What the data under this run is (the split seed, later the hash of the row lists); written into every checkpoint's knobs beside the config, and checked when a fit restores one.
    data_identity: dict[str, Any] | None = field(default=None, repr=False)
    # Called as export_sidecar(model, path) after each checkpoint is stored, to write the archive src/export_pytorch.py reads beside it (the checkpoint itself has no input scaling or batch-norm statistics). A failure here never fails a fit.
    export_sidecar: Any = field(default=None, repr=False)

    def _envelope(
        self,
        doc_type: str,
        body: dict[str, Any],
        version: int | None = None,
        step_id: int | None = None,
        model_instance_id: str | None = None,
    ) -> LedgerDocument:
        return LedgerDocument(
            doc_type=doc_type,
            branch_id=self.branch_id,
            model_instance_id=model_instance_id or self.model_instance_id,
            architecture_id=self.architecture_id,
            body=body,
            version=version,
            step_id=step_id,
        )

    
    def push(self, doc: LedgerDocument) -> int:
        if self.frozen:
            raise RuntimeError(f"Branch {self.branch_id!r} is frozen")
        return self.store.push(doc)

    
    def push_step_command(
        self,
        step_id: int,
        base_version: int,
        batch_ref: BatchRef,
        lr: float,
        m_samples: int,
        scheduler_epoch: int = 0,
    ) -> int:
        body = {
            "step_id": step_id,
            "base_version": base_version,
            "batch_ref": batch_ref.to_dict(),
            "lr": float(lr),
            "m_samples": int(m_samples),
            "scheduler_epoch": int(scheduler_epoch),
        }
        return self.push(self._envelope(STEP_COMMAND, body, step_id=step_id))

    
    def push_step_result(self, result: TrainStepResult) -> int:
        return self.push(self._envelope(STEP_RESULT, {"_result": result}, step_id=result.step_id))

    
    def push_step_consolidated(self, step_id: int, version: int, optimizer_t: int) -> int:
        body = {"step_id": step_id, "version": version, "optimizer_t": optimizer_t}
        return self.push(self._envelope(STEP_CONSOLIDATED, body, version=version, step_id=step_id))

    
    def push_step_metrics(
        self,
        step_id: int,
        version: int,
        train_loss: float,
        val_loss: float | None = None,
        verdict: str = VERDICT_HEALTHY,
        train_by_source: dict[str, Any] | None = None,
        extra_metrics: dict[str, float] | None = None,
        n_train: int | None = None,
    ) -> int:
        gap = None
        if val_loss is not None:
            gap = float(val_loss - train_loss)
        is_best = False
        if val_loss is not None and val_loss < self._best_val_loss:
            self._best_val_loss = float(val_loss)
            is_best = True
        body = {
            "step_id": step_id,
            "version": version,
            "train_loss": float(train_loss),
            "val_loss": val_loss,
            "train_val_gap": gap,
            "verdict": verdict,
            "is_local_best_val": is_best,
        }
        if n_train is not None and int(n_train) > 0:
            # The training rows the fit draws from (the pool, the same on every step and every stretch): the consumer's n_train fact. Absent = the family cannot say; never a guess.
            body["n_train"] = int(n_train)
        from src import grad_stats      # the gradient statistics of the steps since the last boundary ride the same channel, for every family and caller

        from src import step_loss_stats      # the zigzag of the per-step training losses rides the same channel (src/step_loss_stats.py)

        from src import clip_stats      # the clipped-cell counts of a provider with the clip on: only the first document after it was built gets them

        from src import recordings      # the pilots' per-epoch recordings (src/recordings.py): nothing unless the run sets them

        from src import probe_dump      # P42: the forward probe of the validation inputs rides the same channel

        drained = {**grad_stats.drain(), **step_loss_stats.drain(), **clip_stats.drain(), **probe_dump.drain(), **recordings.drain()}
        if drained:
            extra_metrics = {**(extra_metrics or {}), **drained}
        if extra_metrics:
            # Named numbers a family wants shown beside the losses (a preference model's accuracy, a router's arrival rate).
            body["extra_metrics"] = {str(k): float(v) for k, v in extra_metrics.items() if v is not None and float(v) == float(v)}
        if train_by_source:
            # Per-feed train losses (live / rehearsal / golden / ...): a chart can show which feed drives the loss.
            body["train_by_source"] = {
                str(k): float(v["log_loss"] if isinstance(v, dict) else v)
                for k, v in train_by_source.items()
                if (v.get("log_loss") if isinstance(v, dict) else v) is not None
            }
        return self.push(self._envelope(STEP_METRICS, body, version=version, step_id=step_id))

    def push_run_end(self, body: dict[str, Any]) -> int:
        """Fit-contract terminal document: ``reason`` (es_trip | success), best version/val, epochs."""
        return self.push(self._envelope(RUN_END, dict(body), version=self.version))

    def _metrics_body(
        self,
        step_id: int,
        version: int,
        train_loss: float,
        val_loss: float | None = None,
        verdict: str = VERDICT_HEALTHY,
    ) -> dict[str, Any]:
        gap = None
        if val_loss is not None:
            gap = float(val_loss - train_loss)
        is_best = False
        if val_loss is not None and val_loss < self._best_val_loss:
            self._best_val_loss = float(val_loss)
            is_best = True
        return {
            "step_id": step_id,
            "version": version,
            "train_loss": float(train_loss),
            "val_loss": val_loss,
            "train_val_gap": gap,
            "verdict": verdict,
            "is_local_best_val": is_best,
        }

    def push_step_complete(
        self,
        *,
        step_id: int,
        base_version: int,
        batch_ref: BatchRef,
        lr: float,
        m_samples: int,
        result: TrainStepResult,
        version: int,
        optimizer_t: int,
        train_loss: float,
        val_loss: float | None = None,
        verdict: str = VERDICT_HEALTHY,
        scheduler_epoch: int = 0,
        model_instance_id: str | None = None,
        thin: bool = False,
    ) -> int:
        """One journal record per batch (command + result + consolidated + metrics). ``thin``: the result keeps step id, loss and sample count and no gradient arrays."""
        if thin:
            result = TrainStepResult(step_id=result.step_id, loss=result.loss, grad_weights=[], grad_biases=[], m_samples=result.m_samples, weights_applied=result.weights_applied)
        command = {
            "step_id": step_id,
            "base_version": base_version,
            "batch_ref": batch_ref.to_dict(),
            "lr": float(lr),
            "m_samples": int(m_samples),
            "scheduler_epoch": int(scheduler_epoch),
        }
        consolidated = {"step_id": step_id, "version": version, "optimizer_t": optimizer_t}
        metrics = self._metrics_body(step_id, version, train_loss, val_loss, verdict)
        body = {
            "command": command,
            "_result": result,
            "consolidated": consolidated,
            "metrics": metrics,
        }
        return self.push(
            self._envelope(
                STEP_COMPLETE,
                body,
                version=version,
                step_id=step_id,
                model_instance_id=model_instance_id,
            )
        )

    
    def push_checkpoint(
        self,
        model: Any,
        version: int,
        val_loss: float | None = None,
        is_local_best: bool = False,
        model_instance_id: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int:
        """``extra`` keys are written into the body after the model's capture: the stop-state marker ``continuation``, or, for the best weights a
        continued run starts its ledger with, the ``weights`` themselves (then no export archive is written, it would show the other weights)."""
        body = capture_model_checkpoint(model, version, val_loss=val_loss)
        body["is_local_best"] = is_local_best
        body.update(extra or {})
        if self.run_config:
            from src.checkpoint_knobs import knobs_from_config

            body["config"] = self.run_config
            body["knobs"] = {**knobs_from_config(self.run_config), **(self.data_identity or {})}
        doc = self._envelope(
            CHECKPOINT,
            body,
            version=version,
            step_id=version,
            model_instance_id=model_instance_id,
        )
        lsn = self.push(doc)
        self.store.put_checkpoint(doc)
        if "weights" not in (extra or {}):
            self._write_export_sidecar(model, version)
        return lsn

    def _write_export_sidecar(self, model: Any, version: int) -> None:
        path_for = getattr(self.store, "_checkpoint_path", None)
        if self.export_sidecar is None or path_for is None:
            return
        try:
            self.export_sidecar(model, str(Path(path_for(self.branch_id, version)).with_suffix(".export.npz")))
        except Exception as exc:  # noqa: BLE001 - the export archive is a convenience; the checkpoint is already stored
            _log.warning("export archive for version %s not written: %s", version, exc)

    def push_checkpoint_state(
        self,
        state: dict[str, Any],
        version: int,
        val_loss: float | None = None,
        is_local_best: bool = False,
        model_instance_id: str | None = None,
    ) -> int:
        """A checkpoint for a model that is not a plain network: its state is named arrays (plus config and knobs)."""
        body: dict[str, Any] = {
            "version": version, "val_loss": val_loss, "is_local_best": is_local_best,
            "weights": [], "biases": [], "gammas": None, "betas": None,
            "optimizer": {"type": "none", "t": 0, "beta1": 0.0, "beta2": 0.0, "eps": 0.0,
                          **{k: None for k in ("ms_w", "vs_w", "ms_b", "vs_b", "ms_g", "vs_g", "ms_beta", "vs_beta")}},
            "state": {k: np.array(v, copy=True) for k, v in state.items()},
        }
        if self.run_config:
            from src.checkpoint_knobs import knobs_from_config

            body["config"] = self.run_config
            body["knobs"] = {**knobs_from_config(self.run_config), **(self.data_identity or {})}
        doc = self._envelope(CHECKPOINT, body, version=version, step_id=version, model_instance_id=model_instance_id)
        lsn = self.push(doc)
        self.store.put_checkpoint(doc)
        return lsn

    def scan_session(
        self, session_id: str, doc_type: str | None = None
    ) -> Iterator[LedgerDocument]:
        """Yield documents tagged with this session (model_instance_id)."""
        for doc in self.store.scan():
            if doc.model_instance_id != session_id:
                continue
            if doc_type is not None and doc.doc_type != doc_type:
                continue
            yield doc

    def session_head_version(self, session_id: str) -> int:
        """Highest ledger version seen on docs for this session_id."""
        head = 0
        for doc in self.scan_session(session_id):
            if doc.version is not None:
                head = max(head, int(doc.version))
            body_v = doc.body.get("version") if isinstance(doc.body, dict) else None
            if body_v is not None:
                head = max(head, int(body_v))
        return head

    def latest_checkpoint_for_session(self, session_id: str) -> LedgerDocument | None:
        """Most recent checkpoint document tagged with session_id."""
        best: LedgerDocument | None = None
        best_v = -1
        for doc in self.scan_session(session_id, CHECKPOINT):
            v = int(
                doc.version
                if doc.version is not None
                else doc.body.get("version", -1)
            )
            if v > best_v:
                best_v = v
                best = doc
        return best

    def restore_session_checkpoint(
        self,
        model: Any,
        session_id: str,
        version: int | None = None,
    ) -> LedgerDocument:
        """
        Restore model weights from a session-tagged checkpoint.

        Does not rewind the shared ledger.version (other sessions may be ahead).
        """
        if version is None:
            doc = self.latest_checkpoint_for_session(session_id)
            if doc is None:
                raise KeyError(f"No checkpoint for session={session_id!r}")
        else:
            doc = None
            for candidate in self.scan_session(session_id, CHECKPOINT):
                v = int(
                    candidate.version
                    if candidate.version is not None
                    else candidate.body.get("version", -1)
                )
                if v == int(version):
                    doc = candidate
                    break
            if doc is None:
                raise KeyError(
                    f"No checkpoint for session={session_id!r} version={version}"
                )
        restore_model_checkpoint(model, doc.body)
        return doc

    def replay_session_apply_from_version(
        self,
        session: Any,
        session_id: str,
        from_version: int,
        to_version: int,
        default_lr: float,
    ) -> None:
        """Apply stored step.complete records for one session in (from_version, to_version]."""
        for doc in self.scan_session(session_id, STEP_COMPLETE):
            result = train_step_result_from_body(doc.body)
            ver = int(doc.version if doc.version is not None else result.step_id)
            if ver <= from_version or ver > to_version:
                continue
            lr = float(doc.body.get("command", {}).get("lr", default_lr))
            session.apply_step(_replayable(result), lr)

    def fork_branch(self, new_branch_id: str, parent_version: int, reason: str, settings_delta: dict[str, Any] | None = None) -> TrainingLedger:
        parent_lsn = self.store.head_lsn()
        body = {
            "parent_branch_id": self.branch_id,
            "parent_version": parent_version,
            "parent_lsn": parent_lsn,
            "new_branch_id": new_branch_id,
            "reason": reason,
            "settings_delta": settings_delta or {},
            "checkpoint_version": parent_version,
        }
        self.push(self._envelope(BRANCH_FORK, body, version=parent_version))
        cp = self.store.get_checkpoint(self.branch_id, parent_version)
        if cp is not None:
            child_cp = LedgerDocument(
                doc_type=CHECKPOINT,
                branch_id=new_branch_id,
                model_instance_id=self.model_instance_id,
                architecture_id=self.architecture_id,
                body=cp.body,
                version=parent_version,
                step_id=parent_version,
            )
            self.store.put_checkpoint(child_cp)
        self.frozen = True
        child = TrainingLedger(
            store=self.store,
            branch_id=new_branch_id,
            model_instance_id=self.model_instance_id,
            architecture_id=self.architecture_id,
            version=parent_version,
        )
        child._best_val_loss = self._best_val_loss
        child.run_config = self.run_config          # a forked branch's checkpoints carry the config and keep getting an export archive
        child.export_sidecar = self.export_sidecar
        child.data_identity = self.data_identity
        return child

    def scan_branch(self, doc_type: str | None = None) -> Iterator[LedgerDocument]:
        for doc in self.store.scan():
            if doc.branch_id != self.branch_id:
                continue
            if doc_type is not None and doc.doc_type != doc_type:
                continue
            yield doc

    def replay_apply_from_version(
        self,
        session: Any,
        from_version: int,
        to_version: int,
        default_lr: float,
    ) -> None:
        """Apply stored step records for (from_version, to_version] via apply_step."""
        complete = list(self.scan_branch(STEP_COMPLETE))
        if complete:
            for doc in complete:
                result = train_step_result_from_body(doc.body)
                if result.step_id <= from_version or result.step_id > to_version:
                    continue
                lr = float(doc.body["command"]["lr"])
                session.apply_step(_replayable(result), lr)
            return

        lr_by_step: dict[int, float] = {}
        for doc in self.scan_branch(STEP_COMMAND):
            lr_by_step[int(doc.body["step_id"])] = float(doc.body["lr"])

        for doc in self.scan_branch(STEP_RESULT):
            result = train_step_result_from_body(doc.body)
            if result.step_id <= from_version or result.step_id > to_version:
                continue
            lr = lr_by_step.get(result.step_id, default_lr)
            session.apply_step(result, lr)

    def restore_checkpoint(self, model: Any, version: int) -> LedgerDocument:
        doc = self.store.get_checkpoint(self.branch_id, version)
        if doc is None:
            raise KeyError(f"No checkpoint for branch={self.branch_id!r} version={version}")
        restore_model_checkpoint(model, doc.body)
        self.version = version
        return doc


# Re-export store implementations (avoid circular import at module load).
from src.ledger_store import (  # noqa: E402
    FileLedgerStore,
    LedgerStore as LedgerStoreBackend,
    NoopLedgerStore,
    StreamingFileLedgerStore,
    SyncFileLedgerStore,
    create_ledger_store,
)
