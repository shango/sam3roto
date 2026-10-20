"""PRD 9 stage 3: key-frame fit (FR-SPL-01, FR-SPL-06)."""

import numpy as np
import pytest
from make_synthetic import ShotSpec, make_shot

from sam3roto.splines.bezier import evaluate, rasterize, signed_area
from sam3roto.splines.fit import FitSettings, contour_from_mask, fit_shape


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / (a | b).sum())


def _shot(shape: str):
    return make_shot(ShotSpec(shape=shape, frames=1, width=320, height=240, radius=80))


@pytest.mark.parametrize("shape", ["star", "blob", "car"])
def test_fit_accuracy_and_orientation(shape: str) -> None:
    shot = _shot(shape)
    cov = shot.coverage[0]
    s = fit_shape(contour_from_mask(cov), FitSettings(max_points=32, fit_tol=1.0))
    assert 3 <= len(s) <= 32
    assert signed_area(s[:, :2]) > 0, "clockwise in y-down plate coordinates"
    raster = rasterize(s, *cov.shape) >= 0.5
    assert _iou(raster, shot.masks[0]) > 0.98
    # Every outline sample within ~fit_tol of the curve.
    curve = evaluate(s, 256)
    gt = shot.outline[0]
    d = np.min(np.linalg.norm(gt[:, None, :] - curve[None, :, :], axis=2), axis=1)
    assert np.percentile(d, 99) < 1.5


def test_star_corners_become_anchors() -> None:
    shot = _shot("star")
    s = fit_shape(contour_from_mask(shot.coverage[0]), FitSettings())
    tips = shot.outline[0][::72]  # the 10 polygon vertices of the dense star outline
    d = np.min(np.linalg.norm(tips[:, None, :] - s[None, :, :2], axis=2), axis=1)
    assert d.max() < 2.0
    # Corners are cusps: in/out handles are not collinear at a star tip.
    i = int(np.argmin(np.linalg.norm(s[:, :2] - tips[0], axis=1)))
    vin, vout = s[i, 0:2] - s[i, 2:4], s[i, 4:6] - s[i, 0:2]
    cos = vin @ vout / (np.linalg.norm(vin) * np.linalg.norm(vout))
    assert cos < 0.9


def test_max_points_respected() -> None:
    shot = _shot("blob")
    s = fit_shape(contour_from_mask(shot.coverage[0]), FitSettings(max_points=6, fit_tol=0.01))
    assert len(s) == 6


def _ragged_dome() -> np.ndarray:
    """A smooth dome over a ragged base: many corners on one side, none on the other (B4:
    a person cut by the frame, with SAM noise where the legs meet the seat)."""
    import cv2

    m = np.zeros((400, 400), np.uint8)
    cv2.circle(m, (200, 220), 150, 1, -1)
    m[300:] = 0
    teeth = [[x, 300] for x in range(68, 333, 12)]
    poly = [[68, 300]] + [p for x, _ in teeth for p in ([x + 6, 312], [x + 12, 300])]
    cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0)


def test_corners_do_not_use_up_the_point_budget() -> None:
    # B4: with more corners than points, the fit kept every k-th corner and gave the smooth
    # dome no point at all (IoU 0.88 on the ELOT0191 person at 32 points).
    soft = _ragged_dome()
    s = fit_shape(contour_from_mask(soft), FitSettings(max_points=16))
    assert len(s) == 16
    fit, mask = rasterize(s, *soft.shape) >= 0.5, soft >= 0.5
    assert _iou(fit, mask) > 0.97  # was 0.92; 16 points cannot follow 22 teeth
    assert _iou(fit[:290], mask[:290]) > 0.985  # the dome itself (was 0.92)


def test_exact_point_count() -> None:
    """Stage 5 refits ask for the tracked shape's point count."""
    shot = _shot("blob")
    c = contour_from_mask(shot.coverage[0])
    assert len(fit_shape(c, FitSettings(fit_tol=5.0), exact_points=13)) == 13
    assert len(fit_shape(c, FitSettings(fit_tol=0.01, max_points=32), exact_points=9)) == 9


def test_contour_is_largest_and_subpixel() -> None:
    m = np.zeros((100, 100), np.float32)
    m[20:60, 30:80] = 1.0
    m[80:83, 5:8] = 1.0  # small speck, ignored
    c = contour_from_mask(m)
    assert c[:, 0].min() == pytest.approx(29.5, abs=0.01)
    assert c[:, 1].max() == pytest.approx(59.5, abs=0.01)
    assert signed_area(c) > 0


def _full_frame_contour(soft: np.ndarray, level: float = 0.5) -> np.ndarray:
    from skimage.measure import find_contours

    from sam3roto.splines.fit import resample_closed

    best = max(find_contours(np.pad(soft.astype(np.float64), 1), level), key=len)
    xy = best[:, ::-1] - 1.0
    xy = xy[:-1] if np.allclose(xy[0], xy[-1]) else xy
    return resample_closed(xy if signed_area(xy) > 0 else xy[::-1])


@pytest.mark.parametrize("offset", [(0, 0), (-150, -110)])  # middle, cut by the frame corner
def test_cropped_contour_matches_full_frame(offset: tuple[int, int]) -> None:
    """Contour extraction on the mask's bounding box gives the full-frame result."""
    cov = np.roll(_shot("car").coverage[0], offset, axis=(1, 0))
    if offset != (0, 0):
        cov[:, 160:] = 0  # drop the wrapped copies: only the top-left corner piece is left
        cov[120:, :] = 0
    np.testing.assert_allclose(contour_from_mask(cov), _full_frame_contour(cov), atol=1e-9)


def test_coverage_iou_matches_full_frame_raster() -> None:
    from sam3roto.splines.bezier import coverage_iou

    shot = _shot("star")
    s = fit_shape(contour_from_mask(shot.coverage[0]), FitSettings())
    for dx, dy in [(0.0, 0.0), (3.3, -2.1), (-140.0, -100.0)]:  # last one partly off frame
        moved = s + np.tile([dx, dy], 3)
        full = _iou(rasterize(moved, 240, 320) >= 0.5, shot.coverage[0] >= 0.5)
        assert coverage_iou(moved, shot.coverage[0]) == pytest.approx(full, abs=1e-12)


def _straight(points: list[tuple[float, float]]) -> np.ndarray:
    """Closed polygon as a shape: every handle on its anchor."""
    p = np.asarray(points, np.float64)
    return np.hstack([p, p, p])


@pytest.mark.parametrize("shape", ["star", "car", "blob", "big", "bowtie", "speck"])
def test_band_raster_matches_full_raster(shape: str) -> None:
    """NFR-05 (decision 0008 approval 4): the band-limited 4x raster behind `coverage_iou` is
    the whole-plate raster pixel for pixel, also where the plate's borders and corners cut
    the shape and wherever the box or tiles end."""
    from sam3roto.splines.bezier import _covered

    h, w, k = 240, 320, 1
    if shape == "bowtie":  # self-crossing: even-odd fill
        s = _straight([(30.2, 20.7), (290.4, 200.1), (290.9, 30.3), (20.6, 210.8)])
    elif shape == "speck":  # smaller than the band
        s = _straight([(100.3, 100.2), (102.1, 100.6), (101.4, 102.9)])
    else:
        cov = _shot("blob" if shape == "big" else shape).coverage[0]
        s = fit_shape(contour_from_mask(cov), FitSettings())
        if shape == "big":  # long edges, many tiles
            h, w, k = 1440, 1920, 6
            s = s * k
    for dx, dy in [(0, 0), (0.37, -1.71), (-150, 0), (150, 0), (0, -110), (0, 110), (-140, -100)]:
        moved = s + np.tile([dx * k, dy * k], 3)
        full = rasterize(moved, h, w) >= 0.5
        for x0, y0, x1, y1 in [(0, 0, w, h), (40 * k, 30 * k, 300 * k, 200 * k), (0, 0, 64, 70)]:
            got = _covered(moved, h, w, (x0, y0, x1, y1))
            np.testing.assert_array_equal(got, full[y0:y1, x0:x1])
