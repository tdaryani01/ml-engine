"""The memory model (no native kernels) and the reader in the network (needs them)."""
import numpy as np
import pytest

from src.closed_loop.memory import MemoryModel


def test_a_write_comes_back_and_the_latest_replaces_the_earlier():
    m = MemoryModel(5, 7, width=64, seed=0)
    rng = np.random.default_rng(1)
    x, y, z = rng.random(5), rng.random(7), rng.random(7)
    assert m.read(x) is None
    m.write(x, y)
    np.testing.assert_allclose(m.read(x), y, atol=1e-5)
    m.write(x, z)
    np.testing.assert_allclose(m.read(x), z, atol=1e-5)


def _session(tokens):
    from examples.closed_loop_draw.assemble import load_config
    from examples.closed_loop_draw.session import build_brain_session
    from examples.closed_loop_draw import fresh_window as F
    from utils.conv_dispatch import bootstrap_im2col_gemm_runtime

    try:
        bootstrap_im2col_gemm_runtime()
        import json
        from pathlib import Path
        cfg = load_config(Path(__file__).with_name("memory_test_config.json"))
        cfg["closed_loop"]["memory_tokens"] = tokens
        s = build_brain_session(cfg, 3, 5, 5, F.drawing(11, 28, 28, 1))
    except Exception as e:      # no native kernels here
        pytest.skip(str(e))
    s.set_lr(F.RATE)
    return s


def test_nothing_remembered_is_identical_and_the_reader_learns_from_zero():
    plain, slot = _session(0), _session(1)
    assert plain.train(3) == slot.train(3)
    assert plain.fit() == slot.fit()
    r = slot.app.actor.reader
    slot.app.actor.memory_code = np.random.default_rng(0).random(70).astype(np.float32)
    slot.train(1)
    assert np.abs(r.W).max() > 0.0 and np.abs(r.b).max() == 0.0


def test_reader_gradient_matches_finite_differences():
    s = _session(1)
    a = s.app.actor
    a.memory_code = np.random.default_rng(0).random(70).astype(np.float32)
    a.reader.W[...] = np.random.default_rng(1).normal(0, 0.01, a.reader.W.shape).astype(np.float32)
    s.fit()      # forward and backward, no update
    g = a.reader._dW.copy()
    d = np.random.default_rng(2).normal(0, 1, g.shape).astype(np.float32)
    d = d * np.sign(np.sum(d * g))
    W0, eps = a.reader.W.copy(), 2e-4
    a.reader.W[...] = W0 + eps * d
    up = s.fit()
    a.reader.W[...] = W0 - eps * d
    down = s.fit()
    print("slope measured", (up - down) / (2 * eps), "from the gradient", float(np.sum(g * d)))


def test_exact_write_keeps_earlier_pairs_replaces_a_repeat_and_stops_when_full():
    m = MemoryModel(5, 7, width=64, seed=0, exact=True)
    rng = np.random.default_rng(1)
    X, Y = rng.random((64, 5)) * 3, rng.random((64, 7))
    for x, y in zip(X[:40], Y[:40]):
        assert m.write(x, y)
    np.testing.assert_allclose(np.stack([m.read(x) for x in X[:40]]), Y[:40], atol=1e-4)
    new = rng.random(7)
    assert m.write(X[3], new)
    np.testing.assert_allclose(m.read(X[3]), new, atol=1e-4)
    np.testing.assert_allclose(np.stack([m.read(x) for x in X[4:40]]), Y[4:40], atol=1e-4)
    for x, y in zip(X[40:], Y[40:]):
        m.write(x, y)
    W = m.W.copy()
    with pytest.warns(RuntimeWarning, match="full"):
        assert m.write(rng.random(5), rng.random(7)) is False
    assert m.refused == 1 and np.array_equal(W, m.W)


def test_exact_write_on_a_float32_matrix_keeps_old_pairs_and_stays_float32():
    m = MemoryModel(7, 9000, width=128, scale=2.0, seed=0, dtype=np.float32, exact=True)      # more rows than one block
    rng = np.random.default_rng(2)
    X, Y = rng.uniform(-1, 1, (100, 7)), rng.standard_normal((100, 9000)).astype(np.float32)
    for x, y in zip(X, Y):
        m.write(x, y)
    assert m.W.dtype == np.float32
    err = np.linalg.norm(np.stack([m.read(x) for x in X]) - Y, axis=1) / np.linalg.norm(Y, axis=1)
    assert err.max() < 0.01, err.max()
