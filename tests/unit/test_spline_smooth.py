"""PRD 9 stage 6: smoothing and key reduction."""

import numpy as np

from sam3roto.splines.smooth import interpolate_keys, reduce_keys, smooth


def _linear(t: int = 50, n: int = 8) -> np.ndarray:
    base = np.random.default_rng(0).random((n, 6)) * 100
    vel = np.random.default_rng(1).random((n, 6))
    return base[None] + np.arange(t)[:, None, None] * vel[None]


def test_smooth_preserves_quadratic_motion() -> None:
    t = np.arange(40)[:, None, None]
    shapes = np.ones((40, 4, 6)) * 5 + 0.3 * t + 0.01 * t**2
    np.testing.assert_allclose(smooth(shapes), shapes, atol=1e-9)


def test_smooth_reduces_jitter_and_skips_frames() -> None:
    clean = _linear()
    noisy = clean + np.random.default_rng(2).normal(0, 0.5, clean.shape)
    out = smooth(noisy, skip={10, 30})
    assert np.std(out - clean) < 0.75 * np.std(noisy - clean)
    np.testing.assert_array_equal(out[[10, 30]], noisy[[10, 30]])


def test_smooth_short_sequence_untouched() -> None:
    s = _linear(t=4)
    np.testing.assert_array_equal(smooth(s), s)


def test_rdp_linear_motion_keeps_ends_only() -> None:
    assert reduce_keys(_linear(), tol=0.5) == [0, 49]


def test_rdp_error_within_tolerance() -> None:
    rng = np.random.default_rng(3)
    walk = np.cumsum(rng.normal(0, 0.4, (120, 10, 6)), axis=0)
    for tol in (0.25, 0.5, 1.0):
        keys = reduce_keys(walk, tol)
        assert keys[0] == 0 and keys[-1] == 119
        rebuilt = interpolate_keys({k: walk[k] for k in keys}, 0, 119)
        err = np.linalg.norm((rebuilt - walk).reshape(120, -1, 2), axis=2).max()
        assert err <= tol + 1e-9


def test_rdp_keeps_forced_frames() -> None:
    assert 20 in reduce_keys(_linear(), tol=0.5, keep={20})


def test_rdp_step_keeps_both_sides() -> None:
    s = np.zeros((30, 3, 6))
    s[15:] += 10.0
    keys = reduce_keys(s, tol=0.5)
    assert 14 in keys and 15 in keys
