"""closed_loop.stroke_ink: a stroke carries its own ink, so a spare one can leave none."""
import numpy as np
import pytest

from examples.closed_loop_draw.env import SoftCanvasEnv
from examples.closed_loop_draw.soft_renderer import soft_stroke

A = np.array([[-0.5, -0.3, 0.4, 0.2, -0.4], [0.1, 0.6, 0.15, 0.61, 0.5]], dtype=np.float32)      # a line and a dot


def _env(**kw):
    env = SoftCanvasEnv(height=28, width=28, sigma=0.06, stroke_ink=True, **kw)
    env.reset(2)
    return env


def test_ink_scales_the_stroke_and_is_not_scaled_by_action_scale():
    env = _env(action_scale=0.85)
    out = env.step(A)[:, 0]
    full, _ = soft_stroke(A[:, :4] * 0.85, height=28, width=28, sigma=0.06)
    ink = 1 - ((1 - A[:, 4]) / 2) ** 4
    np.testing.assert_allclose(out, full * ink[:, None, None], rtol=1e-6)
    silent = _env()
    assert silent.step(np.array([[0, 0, 0.5, 0.5, -1.0]] * 2, dtype=np.float32)).max() == 0.0


@pytest.mark.parametrize("column", range(5))
def test_the_gradient_matches_the_numbers(column):
    weight = np.random.default_rng(0).random((2, 1, 28, 28)).astype(np.float32) * 0.01

    def loss(a):
        return float((_env().step(a).astype(np.float64) * weight).sum())

    env = _env()
    env.step(A)
    dA, _ = env.step_backward(0, weight)
    h = 1e-3
    for row in range(2):
        up, down = A.copy(), A.copy()
        up[row, column] += h
        down[row, column] -= h
        numeric = (loss(up) - loss(down)) / (float(up[row, column]) - float(down[row, column]))
        assert dA[row, column] == pytest.approx(numeric, rel=0.03, abs=2e-4)


def test_the_number_of_columns_must_match_the_switch():
    with pytest.raises(ValueError, match="stroke_ink"):
        _env().step(A[:, :4])
    plain = SoftCanvasEnv()
    plain.reset(2)
    with pytest.raises(ValueError, match="stroke_ink"):
        plain.step(A)


def test_the_ink_cost_and_its_gradient_match_the_numbers():
    def cost(a):
        env = _env(ink_cost=0.01)
        env.step(a)
        return env.aux_loss()

    value, dA = cost(A)
    assert value == pytest.approx(0.01 * float((1 - ((1 - A[:, 4]) / 2) ** 4).mean()), rel=1e-6)
    h = 1e-3
    for row in range(2):
        up, down = A.copy(), A.copy()
        up[row, 4] += h
        down[row, 4] -= h
        numeric = (cost(up)[0] - cost(down)[0]) / (float(up[row, 4]) - float(down[row, 4]))
        assert dA[0][row, 4] == pytest.approx(numeric, rel=0.01)
    assert not np.any(dA[0][:, :4])
