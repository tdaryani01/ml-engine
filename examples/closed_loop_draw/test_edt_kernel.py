import numpy as np

from examples.closed_loop_draw.env import CanvasReconstructionLoss


def _direct(loss, c):
    H, W = c.shape
    tau = float(loss.edt_soft_tau) / (float(np.hypot(H, W)) + 1e-8)
    return np.exp(-loss._pairwise_dist(H, W) / tau)


def test_kernel_is_kept_and_equals_a_fresh_build():
    loss = CanvasReconstructionLoss(edt_sym_weight=1.0, edt_soft_tau=2.0)
    c = np.random.default_rng(0).random((12, 12))
    first, second = loss._soft_edt_plane(c)[2], loss._soft_edt_plane(c)[2]
    assert first is second
    assert np.array_equal(first, _direct(loss, c))


def test_kernel_is_rebuilt_when_size_or_temperature_changes():
    loss = CanvasReconstructionLoss(edt_sym_weight=1.0, edt_soft_tau=2.0)
    for shape, tau in (((12, 12), 2.0), ((8, 8), 2.0), ((8, 8), 4.0), ((12, 12), 2.0)):
        loss.edt_soft_tau = tau
        c = np.ones(shape)
        assert np.array_equal(loss._soft_edt_plane(c)[2], _direct(loss, c))
