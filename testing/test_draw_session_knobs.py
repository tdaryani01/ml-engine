# testing/test_draw_session_knobs.py
"""The window's setup knobs on ``DrawSession`` (weight decay, batch size, model shape; TM design 4c (1), (4), (9), 13, 13a), on stand-in parts: no native kernels, no assets, so they run in the ml CI suite.
The real-engine check (the knob reaches the model that trains) is the last test; it is skipped where the kernels are not built."""
from __future__ import annotations

import copy
import types

import numpy as np
import pytest

from examples.closed_loop_draw import assemble as A
from examples.closed_loop_draw import session as S

CFG = {"closed_loop": {"canvas": [1, 4, 4], "batch_size": 2, "max_steps": 3}, "optimization": {"learning_rate": 0.001}}


def _build(monkeypatch, cfg=CFG, **kw):
    seen = {}

    def fake_assemble(c, seed=0):
        seen["cfg"] = c
        class App:      # batch_size is a property of the config, as on the real DrawApp
            cfg, lr = c, 0.001
            mhsa, cnn = types.SimpleNamespace(lam_l2=0.0), types.SimpleNamespace(lam_l2=0.0)
            batch_size = property(lambda self: int(self.cfg["closed_loop"]["batch_size"]))

        return App()

    monkeypatch.setattr(S, "assemble", fake_assemble)
    monkeypatch.setattr(S, "load_command_target", lambda c, batch_size, height, width, channels: np.full((batch_size, channels, height, width), float(c), dtype=np.float32))
    a, b = sorted(S.STOCK_COMMAND_IDS)[:2]
    return S.DrawSession(cfg, seed=0, train_command=a, val_command=b, **kw), seen


def test_knobs_go_into_a_copy_of_the_config_and_the_callers_config_is_unchanged(monkeypatch):
    before = copy.deepcopy(CFG)
    s, seen = _build(monkeypatch, weight_decay=0.01, batch_size=4, shape={"d_model": 64, "num_layers": 2})
    assert CFG == before and seen["cfg"] is s.cfg
    assert s.cfg["optimization"]["weight_decay"] == 0.01 and s.cfg["closed_loop"]["batch_size"] == 4
    assert s.cfg["schema_template"] == {"d_model": 64, "num_layers": 2}
    assert s.batch_size == 4 and all(len(v) == 4 for v in s._ids.values()) and all(t.shape[0] == 4 for t in s._target.values())


def test_no_knob_is_the_session_it_always_was(monkeypatch):
    s, seen = _build(monkeypatch)
    assert s.cfg == CFG and s.cfg is not CFG and s.weight_decay == 0.0 and s.batch_size == 2


def test_an_unknown_shape_key_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="unknown shape key"):
        _build(monkeypatch, shape={"width": 3})


def test_set_weight_decay_reaches_both_models_and_refuses_a_bad_value(monkeypatch):
    s, _ = _build(monkeypatch)
    s.set_weight_decay(0.05)
    assert s.app.mhsa.lam_l2 == 0.05 and s.app.cnn.lam_l2 == 0.05 and s.weight_decay == 0.05
    for bad in (-1.0, float("nan")):
        with pytest.raises(ValueError):
            s.set_weight_decay(bad)
    assert s.app.mhsa.lam_l2 == 0.05


def test_set_batch_size_rebuilds_the_targets_and_refuses_zero(monkeypatch):
    s, _ = _build(monkeypatch)
    s.set_batch_size(5)
    assert s.batch_size == 5 and all(len(v) == 5 for v in s._ids.values()) and all(t.shape[0] == 5 for t in s._target.values())
    with pytest.raises(ValueError):
        s.set_batch_size(0)


def test_assemble_reads_the_weight_decay_key():
    assert A._weight_decay({}) == 0.0 and A._weight_decay({"optimization": {}}) == 0.0 and A._weight_decay({"optimization": {"weight_decay": 0.02}}) == 0.02


def test_real_engine_weight_decay_changes_the_trajectory():
    cfg = A.load_config("examples/closed_loop_draw/config_draw_smoke.yaml")
    try:
        a = S.DrawSession(cfg, seed=3, train_command=sorted(S.STOCK_COMMAND_IDS)[0], val_command=sorted(S.STOCK_COMMAND_IDS)[1])
        b = S.DrawSession(cfg, seed=3, train_command=sorted(S.STOCK_COMMAND_IDS)[0], val_command=sorted(S.STOCK_COMMAND_IDS)[1], weight_decay=5.0)
    except FileNotFoundError as e:
        if "conv_kernels" not in str(e):
            raise
        pytest.skip(f"engine not built: {e}")
    try:
        la, lb = a.train(2), b.train(2)
        assert a.app.mhsa.lam_l2 == 0.0 and b.app.mhsa.lam_l2 == 5.0 and not np.allclose(la, lb, rtol=1e-6, atol=0.0)
    finally:
        a.close()
        b.close()


def test_real_engine_shape_batch_and_mid_run_weight_decay():
    cfg = A.load_config("examples/closed_loop_draw/config_draw_smoke.yaml")
    ids = sorted(S.STOCK_COMMAND_IDS)
    try:
        base = S.DrawSession(cfg, seed=3, train_command=ids[0], val_command=ids[1])
        s = S.DrawSession(cfg, seed=3, train_command=ids[0], val_command=ids[1], shape={"d_model": 16}, batch_size=1)
    except FileNotFoundError as e:
        if "conv_kernels" not in str(e):
            raise
        pytest.skip(f"engine not built: {e}")
    try:
        assert s.app.mhsa.d_model == 16 and base.app.mhsa.d_model == int(cfg.get("mhsa", {}).get("d_model", 32)) != 16
        assert s.batch_size == 1 and base.batch_size == int(cfg["closed_loop"]["batch_size"])
        l1 = s.train(1)
        s.set_weight_decay(0.5)
        s.set_batch_size(2)
        l2 = s.train(1)
        assert len(l1) == len(l2) == 1 and all(np.isfinite(l1 + l2)) and s.app.mhsa.lam_l2 == 0.5 and s.batch_size == 2
    finally:
        base.close()
        s.close()


def test_setters_never_write_into_the_callers_config(monkeypatch):
    before = copy.deepcopy(CFG)
    s, _ = _build(monkeypatch)
    s.set_weight_decay(0.3)
    s.set_batch_size(7)
    assert CFG == before and s.cfg is not CFG


def test_restore_refuses_a_fork_of_another_model_shape(monkeypatch):
    a, _ = _build(monkeypatch)
    monkeypatch.setattr(S, "capture_state", lambda actor: dict(actor))
    monkeypatch.setattr(S, "restore_state", lambda actor, st: None)
    a.app.actor = {"w": np.zeros((4, 4))}
    a._parts = lambda: {}
    f = S.Fork(state={"w": np.zeros((8, 8))}, extra={})
    with pytest.raises(ValueError, match="different model shape"):
        a.restore(f)
    a.restore(S.Fork(state={"w": np.zeros((4, 4))}, extra={}))


def test_set_dropout_reaches_the_cnn_and_refuses_a_bad_value(monkeypatch):
    s, seen = _build(monkeypatch)
    s.app.cnn.p_dropout = 0.0
    s.set_dropout(0.3)
    assert s.app.cnn.p_dropout == 0.3 and s.dropout == 0.3 and seen["cfg"]["regularization"]["dropout"] == 0.3
    for bad in (-0.1, 1.0, float("nan")):
        with pytest.raises(ValueError):
            s.set_dropout(bad)
    assert s.app.cnn.p_dropout == 0.3


def test_set_input_clip_reaches_the_encoder_and_none_is_off(monkeypatch):
    s, _ = _build(monkeypatch)
    s.app.encoder = types.SimpleNamespace(clip_sd=None)
    s.set_input_clip(4.0)
    assert s.app.encoder.clip_sd == 4.0 and s.input_clip_sd == 4.0
    s.set_input_clip(None)
    assert s.app.encoder.clip_sd is None and s.input_clip_sd is None
    for bad in (0.0, -1.0, float("inf")):
        with pytest.raises(ValueError):
            s.set_input_clip(bad)


def test_the_encoder_clips_at_sd_around_the_mean_and_off_is_the_input_it_always_was():
    from examples.closed_loop_draw.cnn_encoder import CnnUpstreamEncoder
    seen = []
    cnn = types.SimpleNamespace(layers=[], _dense_w_indices=[], _forward=lambda obs, training, cache: (seen.append(obs.copy()), np.zeros((obs.shape[0], 2), dtype=np.float32))[1])
    enc = CnnUpstreamEncoder(cnn)
    obs = np.zeros((1, 1, 4, 4), dtype=np.float32); obs[0, 0, 0, 0] = 100.0
    enc.encode(obs)
    assert seen[-1].max() == 100.0
    enc.clip_sd = 1.0
    enc.encode(obs)
    assert seen[-1].max() < 100.0 and seen[-1].max() == pytest.approx(obs.mean() + obs.std(), rel=1e-5)


def test_real_engine_dropout_and_clip_are_reachable_on_a_built_session():
    cfg = A.load_config("examples/closed_loop_draw/config_draw_smoke.yaml")
    ids = sorted(S.STOCK_COMMAND_IDS)
    try:
        s = S.DrawSession(cfg, seed=3, train_command=ids[0], val_command=ids[1], dropout=0.2, input_clip_sd=5.0)
    except FileNotFoundError as e:
        if "conv_kernels" not in str(e):
            raise
        pytest.skip(f"engine not built: {e}")
    try:
        assert s.app.cnn.p_dropout == 0.2 and s.app.encoder.clip_sd == 5.0
        s.train(1)
    finally:
        s.close()


def _real_session(**kw):
    cfg = A.load_config("examples/closed_loop_draw/config_draw_smoke.yaml")
    cfg["cnn_encoder"]["dense_head"] = [16]      # a hidden dense layer: dropout only reaches hidden dense layers (the smoke config has none)
    ids = sorted(S.STOCK_COMMAND_IDS)
    try:
        return S.DrawSession(cfg, seed=3, train_command=ids[0], val_command=ids[1], **kw), cfg
    except FileNotFoundError as e:
        if "conv_kernels" not in str(e):
            raise
        pytest.skip(f"engine not built: {e}")


def test_real_engine_dropout_acts_in_the_training_step_and_is_off_while_a_loss_is_read():
    s0, _ = _real_session()
    s1, _ = _real_session(dropout=0.9)
    try:
        l0, l1 = s0.train(1), s1.train(1)
        assert l0 != l1      # the same seed and data: only dropout differs, and the training step feels it
        v = [s1.val() for _ in range(3)]
        f = [s1.fit() for _ in range(2)]
        assert len(set(v)) == 1 and len(set(f)) == 1      # a measurement is not a dropout draw: identical reads
        assert s1.app.cnn.p_dropout == 0.9 and s1.dropout == 0.9      # restored after the read
        c = s1.canvas()
        assert s1.app.cnn.p_dropout == 0.9 and np.array_equal(c, s1.canvas())
    finally:
        s0.close(); s1.close()


def test_real_engine_clip_applies_in_the_training_step_and_to_the_read_alike():
    s0, _ = _real_session()
    s1, _ = _real_session(input_clip_sd=0.01)
    try:
        assert s0.val() != s1.val()      # an almost-flat clipped observation is a different forward than the unclipped one, in the read too
        assert s0.train(1) != s1.train(1)
    finally:
        s0.close(); s1.close()


def test_real_engine_the_callers_config_dict_is_never_mutated_by_the_setters():
    import copy
    s, cfg = _real_session()
    try:
        before = copy.deepcopy(cfg)
        s.set_dropout(0.3)
        s.set_input_clip(4.0)
        assert cfg == before and s.cfg["regularization"]["dropout"] == 0.3 and s.cfg["ingestion"]["input_clip_sd"] == 4.0
    finally:
        s.close()


def test_real_engine_probe_reads_the_cnns_own_forward_and_changes_nothing():
    s, _ = _real_session(dropout=0.5)
    try:
        s.train(1)
        before = [w.copy() for w in s.app.cnn.weights]
        v0 = s.val()
        r = s.probe(sd=17.5, seed=1)
        assert r["rows"] >= 1 and r["non_finite_rows"] == 0 and r["median_movement"] > 0.0 and r == s.probe(sd=17.5, seed=1)      # deterministic in the seed
        assert all(np.array_equal(a, b) for a, b in zip(before, s.app.cnn.weights)) and s.val() == v0 and s.app.cnn.p_dropout == 0.5
    finally:
        s.close()


def test_real_engine_clip_reaches_the_forward_in_training_evaluation_and_the_probe_alike():
    s, _ = _real_session(input_clip_sd=0.5)
    try:
        enc, cnn = s.app.encoder, s.app.cnn
        outs, fed = [], []
        oc, of = enc.clip, cnn._forward
        enc.clip = lambda a: (outs.append(oc(a)), outs[-1])[1]
        cnn._forward = lambda X, *a, **k: (fed.append(np.array(X, copy=True)), of(X, *a, **k))[1]
        raw = None
        for name, run in (("train", lambda: s.train(1)), ("val", s.val), ("canvas", s.canvas), ("probe", lambda: s.probe(sd=17.5, seed=0))):
            outs.clear(); fed.clear()
            run()
            assert outs and len(outs) == len(fed), name      # the clip ran once per forward in this context
            assert all(np.array_equal(o, f) for o, f in zip(outs, fed)), name      # and what the engine's forward got IS the clipped input
        # the clip is not a no-op: a pushed probe batch would otherwise reach the forward 17.5 sd out
        assert max(float(np.abs(f - f.mean()).max() / max(f.std(), 1e-12)) for f in fed) < 10.0
    finally:
        s.close()


def test_real_engine_a_step_after_an_evaluation_read_equals_the_same_step_without_the_read_with_dropout_on():
    a, _ = _real_session(dropout=0.5)
    b, _ = _real_session(dropout=0.5)
    try:
        np.random.seed(11); a.train(1)
        np.random.seed(11); b.train(1)
        a.val(); a.fit(); a.canvas(); a.probe()
        assert a.app.cnn.p_dropout == 0.5 and a.dropout == 0.5      # the reads restored the setting
        np.random.seed(12); la = a.train(1)
        np.random.seed(12); lb = b.train(1)
        assert la == lb and all(np.array_equal(x, y) for x, y in zip(a.app.cnn.weights, b.app.cnn.weights))      # the read leaks nothing into the next gradients, dropout masks included
    finally:
        a.close(); b.close()


def test_set_l1_reaches_the_cnn_only_and_refuses_a_bad_value(monkeypatch):
    s, _ = _build(monkeypatch)
    s.app.cnn.lam_l1 = 0.0
    s.app.mhsa.lam_l1 = 0.0
    assert s.l1 == 0.0
    s.set_l1(0.02)
    assert s.app.cnn.lam_l1 == 0.02 and s.l1 == 0.02 and s.app.mhsa.lam_l1 == 0.0      # the MHSA's gradient has no L1 term in the engine
    for bad in (-1.0, float("nan")):
        with pytest.raises(ValueError):
            s.set_l1(bad)
    assert s.l1 == 0.02


def test_session_grad_stats_drains_the_steps_since_the_last_call(monkeypatch):
    from src import grad_stats

    s, _ = _build(monkeypatch)
    grad_stats.drain()
    grad_stats.STATS.observe(4.0, 1.0, 100.0)
    out = s.grad_stats()
    assert out["grad_norm_mean"] == 2.0 and out["update_weight_ratio"] == 0.1
    assert s.grad_stats() == {}                           # reset by the read


def test_real_engine_a_train_reports_the_three_gradient_numbers_one_observation_per_step_and_the_weights_do_not_change(monkeypatch):
    from src import grad_stats

    a, _ = _real_session()
    b, _ = _real_session()
    grad_stats.drain()
    la = a.train(3)
    got = a.grad_stats()
    assert set(got) == {"grad_norm_mean", "grad_norm_var", "update_weight_ratio"} and all(np.isfinite(v) for v in got.values())      # the adapter and the embeddings join the MHSA and the CNN
    assert a.grad_stats() == {}
    monkeypatch.setenv("ML_GRAD_STATS", "0")
    lb = b.train(3)
    monkeypatch.delenv("ML_GRAD_STATS")
    assert np.array_equal(la, lb)                         # observing changes nothing the run computes (same seed, same losses)
    assert b.grad_stats() == {}
    a.close()
    b.close()


def test_real_engine_l1_changes_the_cnn_trajectory_and_zero_is_the_session_it_was():
    a, _ = _real_session()
    b, _ = _real_session()
    c, _ = _real_session()
    c.set_l1(0.0)
    b.set_l1(5.0)
    la, lb, lc = a.train(2), b.train(2), c.train(2)
    assert np.array_equal(la, lc) and not np.allclose(la, lb, rtol=1e-6, atol=0.0)
    for s in (a, b, c):
        s.close()
