"""PRD 9 stage 5 (FR-SPL-03): re-key frames keep point order and blend smoothly."""

from collections.abc import Callable
from functools import cache

import cv2
import numpy as np
import pytest
from make_synthetic import ShotSpec, make_shot

from sam3roto.splines import rekey
from sam3roto.splines.bezier import signed_area
from sam3roto.splines.fit import FitSettings, contour_from_mask, fit_shape
from sam3roto.splines.flow import dense_flow
from sam3roto.splines.metrics import fit_iou
from sam3roto.splines.rekey import BLEND, align, ordered_projection, reverse, track_with_rekeys
from sam3roto.splines.track import HandleModel, track


def _shape() -> np.ndarray:
    shot = make_shot(ShotSpec(shape="car", frames=1, width=320, height=240, radius=80))
    return fit_shape(contour_from_mask(shot.coverage[0]), FitSettings())


@pytest.mark.parametrize("shift", [0, 1, 5, 11])
@pytest.mark.parametrize("flip", [False, True])
def test_align_recovers_order(shift: int, flip: bool) -> None:
    """Cyclic shift test: a refit never changes point order."""
    tracked = _shape()
    refit = np.roll(tracked, shift, axis=0) + np.random.default_rng(shift).normal(
        0, 0.3, tracked.shape
    )
    if flip:
        refit = reverse(refit)
    out = align(refit, tracked)
    assert np.abs(out[:, :2] - tracked[:, :2]).max() < 1.5
    assert signed_area(out[:, :2]) > 0


def test_reverse_swaps_handles() -> None:
    s = _shape()
    r = reverse(s)
    np.testing.assert_array_equal(reverse(r), s)
    np.testing.assert_array_equal(r[0, 2:4], s[-1, 4:6])


@cache
def _rotate_shot() -> tuple[list[np.ndarray], Callable[[int, int], np.ndarray]]:
    spec = ShotSpec(shape="car", motion="rotate", frames=40, width=480, height=320, radius=70)
    shot = make_shot(spec)
    gray = [
        cv2.cvtColor(np.clip(p * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        for p in shot.plates
    ]

    @cache
    def flows(a: int, b: int) -> np.ndarray:
        return dense_flow(gray[a], gray[b])

    return [m.astype(np.float32) for m in shot.coverage], flows


def test_track_with_rekey_rotate() -> None:
    masks, flows = _rotate_shot()
    key = fit_shape(contour_from_mask(masks[0]), FitSettings())
    res = track_with_rekeys(key, 0, [25], masks, flows, FitSettings())
    assert res.shapes.shape == (40, len(key), 6)  # no topology change
    assert fit_iou(res.shapes[25], masks[25]) > 0.97
    # Blending leaves no jump: frame-to-frame point motion stays near the true motion.
    step = np.linalg.norm(np.diff(res.shapes[:, :, :2], axis=0), axis=2).max()
    assert step < 3.0
    assert res.rekey_frames == [25]
    assert res.relaid == []  # the refit kept every point


def test_no_blend_into_a_relaid_rekey(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decision 0008 approval 5: a re-key whose refit lost point identity is a clean cut.

    Blending two unrelated point layouts cut across the ELOT0191 person (fit IoU 0.757).
    """
    masks, flows = _rotate_shot()
    key = fit_shape(contour_from_mask(masks[0]), FitSettings())
    monkeypatch.setattr(rekey, "FALLBACK_TOL", -1.0)  # every refit falls back
    res = track_with_rekeys(key, 0, [25], masks, flows, FitSettings())
    assert res.relaid == [25]
    base = track(key, 0, masks, flows).shapes
    np.testing.assert_allclose(res.shapes[25 - BLEND : 25], base[25 - BLEND : 25])
    assert fit_iou(res.shapes[25], masks[25]) > 0.97


def _circle(n: int = 400, r: float = 100.0) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[200 + r * np.cos(a), 200 + r * np.sin(a)]


def test_ordered_projection_keeps_point_order() -> None:
    """Decision 0008: nearest samples came out of order at 8 of 12 ELOT0191 person re-keys
    (a point on a moved arm lands on the body edge), and then no handles could be fitted."""
    contour = _circle()
    idx0 = np.arange(0, 400, 25)  # 16 points in contour order
    pts = contour[idx0].copy()
    pts[5] = contour[idx0[8]] + 0.5  # nearest sample now lies three points further on
    idx = ordered_projection(pts, contour)
    assert idx is not None
    steps = (np.roll(idx, -1) - idx) % len(contour)
    assert steps.sum() == len(contour) and steps.min() >= 3  # one turn, in order
    keep = [i for i in range(16) if i != 5]
    np.testing.assert_array_equal(idx[keep], idx0[keep])  # the others stay where they were
    assert idx0[4] < idx[5] < idx0[6]


def test_refit_keeps_identity_when_a_full_refit_is_no_better() -> None:
    """Decision 0008: with fewer points than the outline needs, even a full refit misses by
    more than 4x fit_tol (the person at 32 points: 8 to 28 px), so every re-key fell back."""
    k = np.arange(24)
    r = np.where(k % 2 == 0, 120.0, 60.0)  # 12 spikes, far more than 8 points can follow
    star = np.c_[200 + r * np.cos(k * np.pi / 12), 200 + r * np.sin(k * np.pi / 12)]
    m = np.zeros((400, 400), np.uint8)
    cv2.fillPoly(m, [np.round(star).astype(np.int32)], 1)
    soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0)
    fit = FitSettings(max_points=8)
    key = fit_shape(contour_from_mask(soft), fit)
    assert rekey.max_contour_error(key, contour_from_mask(soft)) > 4.0 * fit.fit_tol
    shape, same = rekey.refit(key, soft, HandleModel(key), fit)
    assert same
    assert np.linalg.norm(shape[:, :2] - key[:, :2], axis=1).max() < 2.0
