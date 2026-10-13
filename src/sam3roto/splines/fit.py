"""Key-frame fit (PRD 9, stage 3).

Sub-pixel contour at the 0.5 level, corner detection on curvature, then piecewise cubic
Beziers between corners with Schneider's algorithm ("An Algorithm for Automatically
Fitting Digitized Curves", Graphics Gems, 1990), splitting until the max error is at most
`fit_tol` or the shape reaches `max_points`. Points run clockwise in plate coordinates.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.measure import find_contours

from sam3roto.splines.bezier import cubic, signed_area

SAMPLE_PX = 1.0  # contour resampling step
TANGENT_PX = 3.0  # neighbourhood for tangent estimates
CORNER_WINDOW_PX = 4.0
CORNER_SPACING_PX = 8.0
SMOOTH_SIGMA_PX = 1.5  # contour smoothing between corners, removes 1-2 px mask jitter


@dataclass(frozen=True)
class FitSettings:
    max_points: int = 32
    fit_tol: float = 1.0  # px
    corner_k: float = np.deg2rad(50.0)  # turning angle that makes a corner


def resample_closed(poly: np.ndarray, step: float = SAMPLE_PX) -> np.ndarray:
    closed = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(round(s[-1] / step), 8)
    t = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], axis=1)


def contour_from_mask(soft: np.ndarray, level: float = 0.5) -> np.ndarray:
    """Largest closed contour of a soft mask as (M, 2) x, y, clockwise, ~1 px spacing."""
    above = soft >= level
    rows, cols = np.flatnonzero(above.any(axis=1)), np.flatnonzero(above.any(axis=0))
    if not len(rows):
        raise ValueError("mask has no contour")
    # Crop to the region above `level` plus a 1 px ring: every crossing is inside it.
    y0, x0 = max(int(rows[0]) - 1, 0), max(int(cols[0]) - 1, 0)
    crop = soft[y0 : int(rows[-1]) + 2, x0 : int(cols[-1]) + 2]
    padded = np.pad(np.asarray(crop, dtype=np.float64), 1)
    contours = find_contours(padded, level)
    if not contours:
        raise ValueError("mask has no contour")
    best = max(contours, key=lambda c: abs(signed_area(c[:, ::-1])))
    xy = best[:, ::-1] - 1.0 + (x0, y0)  # (row, col) -> (x, y), undo padding and crop
    if np.allclose(xy[0], xy[-1]):
        xy = xy[:-1]
    if signed_area(xy) < 0:
        xy = xy[::-1]
    return resample_closed(xy)


def _corners(c: np.ndarray, settings: FitSettings) -> list[int]:
    return sorted(_corners_by_strength(c, settings))


def _corners_by_strength(c: np.ndarray, settings: FitSettings) -> list[int]:
    """Contour indices of corners, strongest turning angle first."""
    n = len(c)
    k = max(1, round(CORNER_WINDOW_PX / SAMPLE_PX))
    a = np.roll(c, k, axis=0) - c
    b = np.roll(c, -k, axis=0) - c
    cos = np.einsum("ij,ij->i", a, b) / (
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
    )
    turning = np.pi - np.arccos(np.clip(cos, -1.0, 1.0))
    spacing = round(CORNER_SPACING_PX / SAMPLE_PX)
    order = np.argsort(-turning)
    picked: list[int] = []
    for i in order:
        if turning[i] < settings.corner_k:
            break
        if all(min(abs(i - j), n - abs(i - j)) >= spacing for j in picked):
            picked.append(int(i))
    return picked


def smooth_between_corners(c: np.ndarray, corners: list[int], sigma: float) -> np.ndarray:
    """Gaussian-smooth each run between corners (corners stay put; closed if none)."""
    if sigma <= 0:
        return c
    n = len(c)
    if not corners:
        return ndimage.gaussian_filter1d(c, sigma / SAMPLE_PX, axis=0, mode="wrap")
    out = c.copy()
    for k, a in enumerate(corners):
        b = corners[(k + 1) % len(corners)]
        idx = np.arange(a, a + ((b - a) % n or n) + 1) % n
        run = c[idx]
        if len(run) > 4:
            sm = ndimage.gaussian_filter1d(run, sigma / SAMPLE_PX, axis=0, mode="nearest")
            out[idx[1:-1]] = sm[1:-1]
    return out


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _run(c: np.ndarray, i: int, j: int) -> np.ndarray:
    """Contour samples from index i to j inclusive, walking forward cyclically."""
    n = len(c)
    if j <= i:
        j += n
    return c[np.arange(i, j + 1) % n]


def _chord_params(pts: np.ndarray) -> np.ndarray:
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(pts))


def _generate(pts: np.ndarray, u: np.ndarray, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    """Least-squares handle lengths for fixed endpoints and tangent directions."""
    p0, p3 = pts[0], pts[-1]
    b1 = 3 * (1 - u) ** 2 * u
    b2 = 3 * (1 - u) * u**2
    a1, a2 = b1[:, None] * t1, b2[:, None] * t2
    base = cubic(np.array([p0, p0, p3, p3]), u)
    rhs = pts - base
    c = np.array([[np.sum(a1 * a1), np.sum(a1 * a2)], [np.sum(a1 * a2), np.sum(a2 * a2)]])
    x = np.array([np.sum(a1 * rhs), np.sum(a2 * rhs)])
    seg = np.linalg.norm(p3 - p0)
    det = c[0, 0] * c[1, 1] - c[0, 1] ** 2
    if abs(det) > 1e-12:
        al = (x[0] * c[1, 1] - x[1] * c[0, 1]) / det
        ar = (c[0, 0] * x[1] - c[0, 1] * x[0]) / det
    else:
        al = ar = seg / 3
    if al < 1e-6 * seg or ar < 1e-6 * seg or max(al, ar) > 2 * seg:
        al = ar = seg / 3
    return np.array([p0, p0 + al * t1, p3 + ar * t2, p3])


def _reparam(ctrl: np.ndarray, pts: np.ndarray, u: np.ndarray) -> np.ndarray:
    """One Newton-Raphson step towards each sample's closest parameter."""
    q = cubic(ctrl, u)
    p1 = 3 * np.diff(ctrl, axis=0)  # first-derivative control points (3, 2)
    p2 = 2 * np.diff(p1, axis=0)  # (2, 2)
    mt = 1 - u
    q1 = (mt**2)[:, None] * p1[0] + (2 * mt * u)[:, None] * p1[1] + (u**2)[:, None] * p1[2]
    q2 = mt[:, None] * p2[0] + u[:, None] * p2[1]
    diff = q - pts
    num = np.sum(diff * q1, axis=1)
    den = np.sum(q1 * q1, axis=1) + np.sum(diff * q2, axis=1)
    step = np.where(np.abs(den) > 1e-12, num / np.where(den == 0, 1, den), 0.0)
    out = np.clip(u - step, 0.0, 1.0)
    out[0], out[-1] = 0.0, 1.0
    return np.maximum.accumulate(out)


def _fit_run(pts: np.ndarray, t1: np.ndarray, t2: np.ndarray) -> tuple[np.ndarray, float, int]:
    """Best single cubic for a run; returns (ctrl, max error, index of max error)."""
    if len(pts) < 3:
        ctrl = _generate(np.vstack([pts[0], pts[-1]]), np.array([0.0, 1.0]), t1, t2)
        return ctrl, 0.0, len(pts) // 2
    u = _chord_params(pts)
    ctrl = _generate(pts, u, t1, t2)
    for _ in range(6):
        u = _reparam(ctrl, pts, u)
        ctrl = _generate(pts, u, t1, t2)
    err = np.linalg.norm(cubic(ctrl, u) - pts, axis=1)
    i = int(np.argmax(err[1:-1])) + 1
    return ctrl, float(err[i]), i


def _tangents(c: np.ndarray, idx: int, corner: bool) -> tuple[np.ndarray, np.ndarray]:
    """(incoming, outgoing) unit tangents at contour index idx, along the contour."""
    n = len(c)
    k = max(1, round(TANGENT_PX / SAMPLE_PX))
    ahead, behind = c[(idx + k) % n] - c[idx], c[idx] - c[(idx - k) % n]
    if corner:
        return _unit(behind), _unit(ahead)
    t = _unit(c[(idx + k) % n] - c[(idx - k) % n])
    return t, t


def fit_shape(
    contour: np.ndarray, settings: FitSettings, exact_points: int | None = None
) -> np.ndarray:
    """Fit a closed contour (clockwise, ~1 px spacing). Returns an (N, 6) shape."""
    n = len(contour)
    target_max = exact_points or settings.max_points
    by_strength = _corners_by_strength(contour, settings)
    corner_idx = sorted(by_strength)
    contour = smooth_between_corners(contour, corner_idx, SMOOTH_SIGMA_PX)
    # At most half the points are corners, the strongest, so smooth runs still get points
    # (B4: a ragged edge took the whole budget and left a person's head with none).
    cap = min(target_max, max(4, target_max // 2))
    if len(corner_idx) > cap:
        corner_idx = sorted(by_strength[:cap])
    corners = set(corner_idx)
    anchors = list(corner_idx)
    # A closed shape needs at least 4 anchors; add them in the largest gaps.
    while len(anchors) < min(4, target_max):
        if not anchors:
            anchors = [0]
            continue
        gaps = [((anchors[(k + 1) % len(anchors)] - a) % n or n, k) for k, a in enumerate(anchors)]
        gap, k = max(gaps)
        anchors.insert(k + 1, (anchors[k] + gap // 2) % n)
        anchors = sorted(anchors)

    def fit_all(anchors: list[int]) -> list[tuple[np.ndarray, float, int]]:
        out = []
        for k, a in enumerate(anchors):
            b = anchors[(k + 1) % len(anchors)]
            _, t_out = _tangents(contour, a, a in corners)
            t_in, _ = _tangents(contour, b, b in corners)
            out.append(_fit_run(_run(contour, a, b), t_out, -t_in))
        return out

    fits = fit_all(anchors)
    while True:
        errs = [f[1] for f in fits]
        if exact_points is None and (max(errs) <= settings.fit_tol or len(anchors) >= target_max):
            break
        if exact_points is not None and len(anchors) >= exact_points:
            break
        lengths = [((anchors[(k + 1) % len(anchors)] - a) % n or n) for k, a in enumerate(anchors)]
        # Split the worst segment; once all fit, split the longest (exact-count mode).
        splittable = [k for k in range(len(anchors)) if lengths[k] >= 4]
        if not splittable:
            break
        if max(errs[k] for k in splittable) > settings.fit_tol:
            k = max(splittable, key=lambda k: errs[k])
            at = (anchors[k] + fits[k][2]) % n
        else:
            k = max(splittable, key=lambda k: lengths[k])
            at = (anchors[k] + lengths[k] // 2) % n
        anchors = sorted({*anchors, at})
        fits = fit_all(anchors)
    if exact_points is not None and len(anchors) > exact_points:
        raise ValueError(f"cannot fit {exact_points} points: shape has {len(anchors)} corners")
    shape = np.zeros((len(anchors), 6))
    for k, (ctrl, _, _) in enumerate(fits):
        nxt = (k + 1) % len(anchors)
        shape[k, 0:2] = ctrl[0]
        shape[k, 4:6] = ctrl[1]
        shape[nxt, 2:4] = ctrl[2]
    return shape
