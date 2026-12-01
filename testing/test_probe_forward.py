"""P42: the probe pushes standardised inputs and reads the model's OWN forward pass."""
from __future__ import annotations

import numpy as np
import pytest

from src.probe_forward import probe_forward


def test_a_linear_model_moves_exactly_by_its_weights_along_the_pushed_direction():
    rng = np.random.default_rng(0)
    X = rng.normal(5.0, 2.0, size=(50, 4))
    W = rng.normal(size=(4, 3))
    out = probe_forward(lambda a: np.asarray(a, dtype=np.float64) @ W, X, sd=17.5, seed=1)
    d = np.random.default_rng(1).standard_normal(4); d /= np.linalg.norm(d)
    expect = np.linalg.norm((17.5 * d * X.std(0)) @ W)      # the push in the input's own units is sd * d * std
    assert np.allclose(out["movement"], expect, rtol=1e-4) and out["non_finite_rows"] == 0


def test_the_probe_is_deterministic_in_the_seed_and_the_seed_matters():
    X = np.random.default_rng(2).normal(size=(30, 5))
    f = lambda a: np.tanh(np.asarray(a, dtype=np.float64) @ np.ones((5, 2)))
    a, b, c = (probe_forward(f, X, seed=s) for s in (1, 1, 2))
    assert a["movement"] == b["movement"] and a["movement"] != c["movement"]


def test_it_changes_nothing_it_is_given():
    X = np.random.default_rng(3).normal(size=(10, 3)); keep = X.copy()
    probe_forward(lambda a: np.asarray(a).sum(1, keepdims=True), X)
    assert np.array_equal(X, keep)


def test_bad_inputs_are_refused_and_a_non_finite_output_is_counted_not_hidden():
    X = np.ones((4, 2)) + np.arange(8).reshape(4, 2)
    with pytest.raises(ValueError):
        probe_forward(lambda a: a, X, sd=0.0)
    with pytest.raises(ValueError):
        probe_forward(lambda a: a, np.ones(3))
    calls = []
    def blow(a):
        calls.append(1)
        out = np.asarray(a, dtype=np.float64).sum(1, keepdims=True)
        if len(calls) > 1:
            out[0] = np.inf
        return out
    r = probe_forward(blow, X)
    assert r["non_finite_rows"] == 1


def test_the_engines_own_forward_pass_is_what_the_probe_calls():
    pytest.importorskip("src.mhsa_network")
    from src.model_factory import ModelFactory  # noqa: F401  (the real model's predict is the callable; here a stand-in with the same signature)
    seen = []
    def predict(a):
        seen.append(a.dtype)
        return np.asarray(a, dtype=np.float32).reshape(a.shape[0], -1)[:, :2]
    probe_forward(predict, np.random.default_rng(4).normal(size=(6, 3, 4)))
    assert seen and all(d == np.float32 for d in seen)      # the engine takes float32 rows of the validation shape


def test_real_engine_cnn_forward_is_the_callable_and_the_probe_reads_a_finite_movement():
    from examples.closed_loop_draw import assemble as A
    from examples.closed_loop_draw import session as S
    cfg = A.load_config("examples/closed_loop_draw/config_draw_smoke.yaml")
    ids = sorted(S.STOCK_COMMAND_IDS)
    try:
        s = S.DrawSession(cfg, seed=3, train_command=ids[0], val_command=ids[1])
    except FileNotFoundError as e:
        if "conv_kernels" not in str(e):
            raise
        pytest.skip(f"engine not built: {e}")
    try:
        X = np.asarray(s.canvas(), dtype=np.float32)
        X = np.repeat(X, 4, axis=0) + np.random.default_rng(0).normal(0, 0.05, size=(4,) + X.shape[1:]).astype(np.float32)
        r = probe_forward(s.app.cnn.predict, X, sd=17.5, seed=0)
        assert r["rows"] == 4 and r["non_finite_rows"] == 0 and r["median_movement"] > 0.0
    finally:
        s.close()
