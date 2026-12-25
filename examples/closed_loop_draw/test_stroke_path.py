"""The four switches: off by default, the stroke number, and (where the native kernels are built) the per-stroke gradient against finite differences."""
import numpy as np
import pytest

from examples.closed_loop_draw.stroke_path import StrokePathFeedback
from src.closed_loop.interleaver import TokenInterleaver


def _tokens(amp):
    il = TokenInterleaver(8)
    il.number_amp = amp
    return il.build(np.zeros((1, 8), np.float32), [np.zeros((1, 8), np.float32)] * 3, [np.zeros((1, 8), np.float32)] * 2)


def test_number_is_off_by_default():
    assert TokenInterleaver(8).number_amp == 0.0
    assert not _tokens(0.0).any()


def test_number_tells_every_token_apart():
    X = _tokens(3.0)[0]
    assert len({tuple(np.round(row, 5)) for row in X}) == len(X)
    assert X[0, 1] == pytest.approx(3.0)      # place 0: sin 0, cos 1


def test_stroke_path_needs_own_memory():
    class Enc:
        own_memory = False
    with pytest.raises(ValueError):
        StrokePathFeedback(Enc())


def test_gradient_matches_finite_differences():
    pytest.importorskip("utils.conv_dispatch")
    from examples.closed_loop_draw.session import DrawSession
    from examples.closed_loop_draw.assemble import load_config
    from utils.conv_dispatch import bootstrap_im2col_gemm_runtime
    bootstrap_im2col_gemm_runtime()
    cfg = load_config(__file__.replace("test_stroke_path.py", "config_draw_interactive_ink.yaml"))
    cfg["closed_loop"].update(stroke_number_amp=3.0, own_stroke_memory=True, learn_stroke_path=True, continuity_weight=0.0)
    try:
        s = DrawSession(cfg, seed=1, train_command=0, val_command=1, lr=0.0005)
        for _ in range(3):
            s.train(10)
    except (OSError, RuntimeError, FileNotFoundError) as e:
        pytest.skip("native kernels not available: %s" % e)
    tr = s.app.trainer
    a = tr.actor
    goal = s._goal(s.train_command)
    got, k = {}, [tr.max_steps]
    back = a.mhsa.backward_from_dA

    def rec(X, dA, **kw):
        got[k[0]] = np.array(dA, np.float64)
        k[0] -= 1
        return back(X, dA, **kw)

    a.mhsa.backward_from_dA = rec
    tr.feedback.run(tr, goal=goal, lr=0.0, apply_updates=False)
    a.mhsa.backward_from_dA = back
    predict = a.mhsa.predict

    def loss(step, delta):
        n = [0]

        def nudged(X):
            n[0] += 1
            A = np.array(predict(X), np.float32)
            return A + delta if n[0] == step else A

        a.mhsa.predict = nudged
        tr.actor.zero_grad()
        out = tr._forward(goal, score=True)
        tr.actor.zero_grad()
        a.mhsa.predict = predict
        return out[3] + tr.env.aux_loss()[0]

    for step in (1, tr.max_steps):
        g = got[step]
        u = (g / np.linalg.norm(g)).astype(np.float32)
        fd = (loss(step, 1e-3 * u) - loss(step, -1e-3 * u)) / 2e-3
        assert fd == pytest.approx(np.linalg.norm(g), rel=0.03)
