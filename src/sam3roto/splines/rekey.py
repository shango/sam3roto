"""Re-key frames (PRD 9, stage 5, FR-SPL-03).

At an artist-marked frame the shape is refitted with the same point count where possible,
aligned to the tracked shape by the best cyclic shift and direction (never by index), and
tracking restarts from it. The re-key frame is exactly the refit; the 5 frames before it
blend from the old track into the new one, and frames after it use only the new track
(blending the old, drifted track back in would undo the re-key). A refit that could not keep
every point's identity is not blended into: interpolating two unrelated point layouts cuts
across the shape (decision 0008, the ELOT0191 person).
"""

from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field

import numpy as np

from sam3roto.splines.bezier import evaluate
from sam3roto.splines.fit import FitSettings, _corners, contour_from_mask, fit_shape
from sam3roto.splines.track import HandleModel, TrackSettings, track

BLEND = 5
CORNER_SNAP_PX = 6.0
FALLBACK_TOL = 4.0  # x fit_tol; below this the identity refit is always kept
# Above it the identity refit is still kept unless a full refit with the same point count
# misses the outline by less than 1/FALLBACK_RATIO as much (decision 0008: at 32 points even
# a full refit of the ELOT0191 person misses by 8 to 28 px, so every re-key fell back).
FALLBACK_RATIO = 2.0
MIN_STEP = 3  # contour samples between anchors (as `track._contour_runs` needs)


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


def ordered_projection(pts: np.ndarray, contour: np.ndarray) -> np.ndarray | None:
    """Contour sample index for each point, in the contour's cyclic order and at least
    `MIN_STEP` apart, with the least summed square root of distance (dynamic programming).

    Nearest samples alone come out of order where the outline changed shape (a point on a
    moved arm lands on the body edge: 8 of 12 ELOT0191 person re-keys), and then no handles
    can be fitted. The cost is concave so that a point which cannot keep its place takes the
    whole move instead of dragging its neighbours along. The point closest to the contour
    keeps its nearest sample and starts the walk. None when the contour is too short.
    """
    n, m = len(pts), len(contour)
    if m < n * MIN_STEP:
        return None
    dist = np.linalg.norm(contour[None] - pts[:, None], axis=2)  # (n, m)
    start = int(np.argmin(dist.min(axis=1)))
    order = (start + np.arange(n)) % n
    cols = (int(np.argmin(dist[start])) + np.arange(m)) % m  # contour unrolled from there
    cost = np.sqrt(dist[order][:, cols])
    dp = np.full((n, m), np.inf)
    back = np.zeros((n, m), np.int64)
    dp[0, 0] = cost[0, 0]
    at = np.arange(m)
    for k in range(1, n):
        best = np.minimum.accumulate(dp[k - 1])
        arg = np.maximum.accumulate(np.where(dp[k - 1] <= best, at, 0))
        dp[k, MIN_STEP:] = cost[k, MIN_STEP:] + best[:-MIN_STEP]
        back[k, MIN_STEP:] = arg[:-MIN_STEP]
    u = np.zeros(n, np.int64)
    u[-1] = int(np.argmin(dp[-1, : m - MIN_STEP + 1]))  # MIN_STEP before the start again
    if not np.isfinite(dp[-1, u[-1]]):
        return None
    for k in range(n - 1, 0, -1):
        u[k - 1] = back[k, u[k]]
    idx = np.empty(n, np.int64)
    idx[order] = cols[u]
    return idx


def refit(
    tracked: np.ndarray, soft: np.ndarray, hm: HandleModel, fit: FitSettings
) -> tuple[np.ndarray, bool]:
    """Refit at a re-key frame, keeping each point's identity where possible.

    Points project onto the new contour in order (`ordered_projection`), corner points snap
    to a detected corner within `CORNER_SNAP_PX` where that keeps the order, and handles are
    refitted against the contour. Schneider's own anchor placement would move points up to
    tens of pixels along the outline (they go where the error is worst), which shows up as
    sliding. Falls back to a full refit aligned by cyclic shift and direction only when the
    identity refit misses the contour by more than 4x fit_tol and by more than
    `FALLBACK_RATIO` times the full refit's miss. Returns the shape and whether every point
    kept its identity.
    """
    contour = contour_from_mask(soft)
    pts = tracked[:, :2]
    n, m = len(pts), len(contour)

    def full() -> np.ndarray:
        return align(fit_shape(contour, fit, exact_points=n), tracked)

    idx = ordered_projection(pts, contour)
    if idx is None:
        return full(), False
    corner_idx = np.asarray(_corners(contour, fit) if not hm.smooth.all() else [], np.int64)
    for i in np.flatnonzero(~hm.smooth) if len(corner_idx) else []:
        d = np.linalg.norm(contour[corner_idx] - pts[i], axis=1)
        j, lo, hi = int(corner_idx[np.argmin(d)]), idx[i - 1], idx[(i + 1) % n]
        a, b = (j - lo) % m, (hi - j) % m
        if d.min() <= CORNER_SNAP_PX and a >= MIN_STEP and b >= MIN_STEP and a + b < m:
            idx[i] = j
    shape = hm.handles(contour[idx], contour)
    err = max_contour_error(shape, contour)
    if err <= FALLBACK_TOL * fit.fit_tol:
        return shape, True
    other = full()
    if err <= FALLBACK_RATIO * max_contour_error(other, contour):
        return shape, True
    return other, False


@dataclass
class RekeyResult:
    shapes: np.ndarray  # (T, N, 6) when the point count is constant
    predictions: np.ndarray
    rekey_frames: list[int]
    needs_key: list[int] = field(default_factory=list)
    relaid: list[int] = field(default_factory=list)  # re-keys whose points were laid out anew


def track_with_rekeys(
    key_shape: np.ndarray,
    key: int,
    rekeys: Sequence[int],
    masks: Sequence[np.ndarray],
    flows: Callable[[int, int], np.ndarray],
    fit: FitSettings,
    settings: TrackSettings | None = None,
    pool: Executor | None = None,
) -> RekeyResult:
    """Track from `key`, refitting at each re-key frame (frame indices into `masks`)."""
    t_count = len(masks)
    base = track(key_shape, key, masks, flows, settings, pool=pool)
    shapes, preds = base.shapes.copy(), base.predictions.copy()
    flags = set(base.needs_key)
    hm = HandleModel(key_shape)
    used: list[int] = []
    relaid: list[int] = []
    # Forward re-keys chain from the key frame outward, then backward ones.
    after = sorted(r for r in rekeys if r > key)
    before = sorted((r for r in rekeys if r < key), reverse=True)
    for chain, step in ((after, 1), (before, -1)):
        for r in chain:
            new_key, same_points = refit(shapes[r], masks[r], hm, fit)
            if not same_points:
                relaid.append(r)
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
                pool=pool,
            )
            flags = {f for f in flags if (f - r) * step < 0} | {f + lo for f in sub.needs_key}
            for t in range(lo, hi + 1):
                d = (t - r) * step  # distance past the re-key in its direction
                if d < -BLEND or (d < 0 and not same_points):
                    continue
                w = 1.0 if d >= 0 else (d + BLEND) / BLEND
                shapes[t] = (1 - w) * shapes[t] + w * sub.shapes[t - lo]
                preds[t] = (1 - w) * preds[t] + w * sub.predictions[t - lo]
            used.append(r)
    return RekeyResult(shapes, preds, sorted(used), sorted(flags), sorted(relaid))
