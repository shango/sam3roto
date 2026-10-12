"""Stage 4 tracker internals (PRD 9) and spline solve throughput (NFR-05)."""

import numpy as np
import pytest
from scipy import ndimage
from spline_bench import Case, run

from sam3roto.splines.flow import sample
from sam3roto.splines.track import signed_distance


def _full_signed_distance(soft: np.ndarray) -> np.ndarray:
    inside = soft >= 0.5
    d_in = np.asarray(ndimage.distance_transform_edt(inside))
    d_out = np.asarray(ndimage.distance_transform_edt(~inside))
    return np.where(inside, 0.5 - d_in, d_out - 0.5)


def _disc(h: int, w: int, cx: float, cy: float, r: float) -> np.ndarray:
    yy, xx = np.mgrid[:h, :w]
    return (np.hypot(xx - cx, yy - cy) <= r).astype(np.float32)


@pytest.mark.parametrize(("cx", "cy"), [(300.0, 200.0), (20.0, 15.0)])  # middle, at a corner
def test_cropped_signed_distance_matches_full_frame_near_the_edge(cx: float, cy: float) -> None:
    """FR-SPL-03: the cropped distance field is exact where control points live."""
    mask = _disc(400, 600, cx, cy, 60)
    full = _full_signed_distance(mask)
    gy, gx = np.gradient(full)
    sd = signed_distance(mask)
    ang = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    for radius in (40.0, 57.0, 60.0, 63.0, 80.0):
        pts = np.c_[cx + radius * np.cos(ang), cy + radius * np.sin(ang)]
        pts = pts[(pts >= 1).all(axis=1) & (pts[:, 0] < 598) & (pts[:, 1] < 398)]
        np.testing.assert_allclose(sd.at(pts), sample(full, pts), atol=1e-4)
        g = sd.grad(pts)
        np.testing.assert_allclose(g[:, 0], sample(gx, pts), atol=1e-4)
        np.testing.assert_allclose(g[:, 1], sample(gy, pts), atol=1e-4)
    assert sd.d.size < mask.size / 4  # cropped, not full frame


def test_signed_distance_of_empty_mask_is_positive() -> None:
    sd = signed_distance(np.zeros((50, 80), np.float32))
    assert (sd.at(np.array([[10.0, 10.0], [70.0, 40.0]])) > 0).all()


@pytest.mark.slow
def test_spline_solve_throughput_at_2k() -> None:
    """NFR-05: at least 10 frames/s per 32-point shape at 2K, flow precomputed (shared)."""
    r = run(Case("car", "rotate", True, 24, width=2048, height=1080))
    assert r.points <= 32
    assert r.fps >= 10.0, f"{r.fps:.1f} fps"
