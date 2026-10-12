"""Re-key frames (PRD 9, stage 5, FR-SPL-03).

At an artist-marked frame the shape is refitted with the same point count where possible,
aligned to the tracked shape by the best cyclic shift and direction (never by index), and
tracking restarts from it. The re-key frame is exactly the refit; the 5 frames before it
blend from the old track into the new one, and frames after it use only the new track
(blending the old, drifted track back in would undo the re-key).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from sam3roto.splines.bezier import evaluate
from sam3roto.splines.fit import FitSettings, _corners, contour_from_mask, fit_shape
from sam3roto.splines.track import HandleModel, TrackSettings, track

BLEND = 5
CORNER_SNAP_PX = 6.0
FALLBACK_TOL = 4.0  # x fit_tol; beyond this the outline really changed, refit fully


def reverse(shape: np.ndarray) -> np.ndarray:
    """Same curve traversed the other way: reversed order, in and out handles swapped."""
    r = shape[::-1].copy()
    r[:, 2:4], r[:, 4:6] = shape[::-1, 4:6], shape[::-1, 2:4]
    return r


def align(refit: np.ndarray, tracked: np.ndarray) -> np.ndarray:
    """Cyclic shift and direction of `refit` closest to `tracked` (sum of squared distances).

    With different point counts only the start point is chosen (nearest to tracked[0]).
    """
    best, best_cost = refit, np.inf
    for cand in (refit, reverse(refit)):
        if len(cand) != len(tracked):
            k = int(np.argmin(np.linalg.norm(cand[:, :2] - tracked[0, :2], axis=1)))
            shifted = np.roll(cand, -k, axis=0)
            cost = float(np.sum((shifted[0, :2] - tracked[0, :2]) ** 2))
            cost += 0.0 if cand is refit else 1e-9  # prefer original direction on ties
        else:
            costs = [
                np.sum((np.roll(cand, -k, axis=0)[:, :2] - tracked[:, :2]) ** 2)
                for k in range(len(cand))
            ]
            k = int(np.argmin(costs))
            shifted, cost = np.roll(cand, -k, axis=0), float(costs[k])
        if cost < best_cost:
            best, best_cost = shifted, cost
    return best


def max_contour_error(shape: np.ndarray, contour: np.ndarray) -> float:
    """Largest distance from a contour sample to the curve, px."""
    curve = evaluate(shape, 64)
    d = np.min(np.linalg.norm(contour[:, None, :] - curve[None, :, :], axis=2), axis=1)
    return float(d.max())


def refit(tracked: np.ndarray, soft: np.ndarray, hm: HandleModel, fit: FitSettings) -> np.ndarray:
    """Refit at a re-key frame, keeping each point's identity where possible.

    Corner points snap to the nearest detected corner, smooth points project onto the new
    contour, and handles are refitted against it. Schneider's own anchor placement would
    move points up to tens of pixels along the outline (they go where the error is worst),
    which shows up as sliding. Falls back to a full refit aligned by cyclic shift and
    direction when the identity-preserving fit misses the contour by more than 4x fit_tol.
    """
    contour = contour_from_mask(soft)
    pts = tracked[:, :2]
    corners = contour[_corners(contour, fit)] if not hm.smooth.all() else np.zeros((0, 2))
    new = np.empty_like(pts)
    for i, p in enumerate(pts):
        if not hm.smooth[i] and len(corners):
            d = np.linalg.norm(corners - p, axis=1)
            if d.min() <= CORNER_SNAP_PX:
                new[i] = corners[np.argmin(d)]
                continue
        new[i] = contour[np.argmin(np.linalg.norm(contour - p, axis=1))]
    shape = hm.handles(new, contour)
    if max_contour_error(shape, contour) <= FALLBACK_TOL * fit.fit_tol:
        return shape
    return align(fit_shape(contour, fit, exact_points=len(tracked)), tracked)


@dataclass
class RekeyResult:
    shapes: np.ndarray  # (T, N, 6) when the point count is constant
    predictions: np.ndarray
    rekey_frames: list[int]
    needs_key: list[int] = field(default_factory=list)


def track_with_rekeys(
    key_shape: np.ndarray,
    key: int,
    rekeys: Sequence[int],
    masks: Sequence[np.ndarray],
    flows: Callable[[int, int], np.ndarray],
    fit: FitSettings,
    settings: TrackSettings | None = None,
) -> RekeyResult:
    """Track from `key`, refitting at each re-key frame (frame indices into `masks`)."""
    t_count = len(masks)
    base = track(key_shape, key, masks, flows, settings)
    shapes, preds = base.shapes.copy(), base.predictions.copy()
    flags = set(base.needs_key)
    hm = HandleModel(key_shape)
    used: list[int] = []
    # Forward re-keys chain from the key frame outward, then backward ones.
    after = sorted(r for r in rekeys if r > key)
    before = sorted((r for r in rekeys if r < key), reverse=True)
    for chain, step in ((after, 1), (before, -1)):
        for r in chain:
            new_key = refit(shapes[r], masks[r], hm, fit)
            # Track from r over [r - BLEND, end of this direction].
            lo = r - BLEND if step == 1 else 0
            hi = t_count - 1 if step == 1 else r + BLEND
            lo, hi = max(lo, 0), min(hi, t_count - 1)
            sub = track(
                new_key,
                r - lo,
                masks[lo : hi + 1],
                lambda a, b, lo=lo: flows(a + lo, b + lo),
                settings,
            )
            flags = {f for f in flags if (f - r) * step < 0} | {f + lo for f in sub.needs_key}
            for t in range(lo, hi + 1):
                d = (t - r) * step  # distance past the re-key in its direction
                if d < -BLEND:
                    continue
                w = 1.0 if d >= 0 else (d + BLEND) / BLEND
                shapes[t] = (1 - w) * shapes[t] + w * sub.shapes[t - lo]
                preds[t] = (1 - w) * preds[t] + w * sub.predictions[t - lo]
            used.append(r)
    return RekeyResult(shapes, preds, sorted(used), sorted(flags))
