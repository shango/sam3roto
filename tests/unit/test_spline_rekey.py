"""PRD 9 stage 5 (FR-SPL-03): re-key frames keep point order and blend smoothly."""

from functools import cache

import cv2
import numpy as np
import pytest
from make_synthetic import ShotSpec, make_shot

from sam3roto.splines.bezier import signed_area
from sam3roto.splines.fit import FitSettings, contour_from_mask, fit_shape
from sam3roto.splines.flow import dense_flow
from sam3roto.splines.metrics import fit_iou
from sam3roto.splines.rekey import align, reverse, track_with_rekeys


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


def test_track_with_rekey_rotate() -> None:
    spec = ShotSpec(shape="car", motion="rotate", frames=40, width=480, height=320, radius=70)
    shot = make_shot(spec)
    gray = [
        cv2.cvtColor(np.clip(p * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        for p in shot.plates
    ]
    masks = [m.astype(np.float32) for m in shot.coverage]

    @cache
    def flows(a: int, b: int) -> np.ndarray:
        return dense_flow(gray[a], gray[b])

    key = fit_shape(contour_from_mask(masks[0]), FitSettings())
    res = track_with_rekeys(key, 0, [25], masks, flows, FitSettings())
    assert res.shapes.shape == (40, len(key), 6)  # no topology change
    assert fit_iou(res.shapes[25], masks[25]) > 0.97
    # Blending leaves no jump: frame-to-frame point motion stays near the true motion.
    step = np.linalg.norm(np.diff(res.shapes[:, :, :2], axis=0), axis=2).max()
    assert step < 3.0
    assert res.rekey_frames == [25]
