"""Window restarts without `add_mask` (decisions 0006 item 2 and 0007). No torch: CPU-tested.

SAM 3.1 has no `add_mask`, so a window starts each carried click object from clicks placed
at the most interior points of its mask on the restart frame: up to 3 spread-apart
distance-transform maxima in the largest piece, plus one click in every other piece big
enough to matter (an occluder can split an object in two). B2 measured mean IoU 0.9993
against an unbroken run for a person. Small parts can come back as the larger whole (B3:
a headrest came back with its seat), so `correction_click` adds clicks at the centre of
the largest remaining error, as in SAM's own interactive training, until the restart
frame matches. Text objects restart by re-running the text and matching detections to
the carried masks (`match_detections`).

An object resting on or touching another one can come back as its neighbour, or with it
(ELOT0138: a butcher block on an island). So every other object's mask on the restart frame
also takes part (decision 0010 item 1): `neighbour_clicks` puts a negative click inside each
neighbour near the object, and a correction inside any neighbour is always negative.
"""

import cv2
import numpy as np

MAIN_CLICKS = 3
MAX_EXTRA_PIECES = 5
MIN_RADIUS = 1.0  # px; thinner than this is not a usable click target
EXTRA_MIN_RADIUS = 2.0
EXTRA_MIN_AREA = 0.01  # fraction of the largest piece's area
SPREAD = 1.5  # next click at least this many inscribed radii away
# Neighbours closer than this (fraction of the frame's long edge) get a negative click;
# about 41 px on 2048 model frames. Provisional until the ELOT0138 rerun (decision 0010).
NEIGHBOUR_MARGIN = 0.02


def seed_points(mask: np.ndarray) -> list[tuple[float, float]]:
    """Positive clicks (x, y) in mask pixels that reproduce `mask`. Empty mask -> []."""
    m = np.ascontiguousarray(mask, dtype=np.uint8)
    if not m.any():
        return []
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    order = sorted(range(1, n), key=lambda k: -int(stats[k, cv2.CC_STAT_AREA]))
    main = order[0]
    pts: list[tuple[float, float]] = []
    d = np.where(labels == main, dist, 0.0).astype(np.float32)
    for _ in range(MAIN_CLICKS):
        y, x = np.unravel_index(int(np.argmax(d)), d.shape)
        r = float(d[y, x])
        if r <= MIN_RADIUS:
            break
        pts.append((float(x), float(y)))
        cv2.circle(d, (int(x), int(y)), round(r * SPREAD), 0.0, -1)
    if not pts:  # a thin sliver: click its most interior pixel anyway
        y, x = np.unravel_index(int(np.argmax(d)), d.shape)
        pts.append((float(x), float(y)))
    main_area = int(stats[main, cv2.CC_STAT_AREA])
    extra = 0
    for k in order[1:]:
        if extra == MAX_EXTRA_PIECES:
            break
        if stats[k, cv2.CC_STAT_AREA] < EXTRA_MIN_AREA * main_area:
            break  # sorted by area: the rest are smaller
        d = np.where(labels == k, dist, 0.0)
        y, x = np.unravel_index(int(np.argmax(d)), d.shape)
        if d[y, x] > EXTRA_MIN_RADIUS:
            pts.append((float(x), float(y)))
            extra += 1
    return pts


def neighbour_clicks(
    mask: np.ndarray, neighbours: list[np.ndarray], margin_px: float
) -> list[tuple[float, float]]:
    """Negative clicks (x, y) for an object restarting from `mask`: one at the most interior
    point of each neighbour's own pixels (outside `mask`) for every neighbour that comes
    within `margin_px` of `mask`, in the order of `neighbours`."""
    m = np.ascontiguousarray(mask, dtype=np.uint8)
    if not m.any():
        return []
    gap = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)  # distance to the object
    out: list[tuple[float, float]] = []
    for nb in neighbours:
        own = np.asarray(nb, bool) & ~mask.astype(bool)
        if not own.any() or float(gap[own].min()) > margin_px:
            continue
        dist = cv2.distanceTransform(own.astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
        if dist[y, x] > MIN_RADIUS:
            out.append((float(x), float(y)))
    return out


def correction_click(
    target: np.ndarray, got: np.ndarray, avoid: np.ndarray | None = None
) -> tuple[tuple[float, float], int] | None:
    """Next click to turn `got` into `target`: the most interior point of the largest
    error region, positive (1) if SAM missed it, negative (0) if SAM added it, and always
    negative inside `avoid` (the neighbours' masks). None when the errors are only edge
    slivers (no point deeper than `EXTRA_MIN_RADIUS`)."""
    best: tuple[float, tuple[float, float], int] | None = None
    for err, label in ((target & ~got, 1), (got & ~target, 0)):
        if not err.any():
            continue
        dist = cv2.distanceTransform(np.ascontiguousarray(err, np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
        r = float(dist[y, x])
        if r > EXTRA_MIN_RADIUS and (best is None or r > best[0]):
            best = (r, (float(x), float(y)), label)
    if best is None:
        return None
    (x, y), label = best[1], best[2]
    if avoid is not None and avoid[int(y), int(x)]:
        label = 0
    return (x, y), label


def interior_radii(mask: np.ndarray, pts: list[tuple[float, float]]) -> list[float]:
    """Each point's distance to the edge of `mask` (0 outside it): the radius of the
    largest circle around it that stays inside the mask."""
    m = np.ascontiguousarray(mask, dtype=np.uint8)
    if not pts or not m.any():
        return [0.0] * len(pts)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    h, w = m.shape
    return [float(dist[min(max(int(y), 0), h - 1), min(max(int(x), 0), w - 1)]) for x, y in pts]


def keep_seed_clicks(
    seed: list[tuple[float, float]],
    labels: list[int],
    radii: list[float],
    artist: list[tuple[float, float]],
    artist_labels: list[int],
) -> tuple[list[tuple[float, float]], list[int]]:
    """Seed clicks that do not contradict the artist (decision 0012 item 3). A correction
    starts from the mask on screen; an artist's negative click inside the circle a seed
    positive stands for (its interior radius) says that part is not the object, so that
    seed click is dropped. Negative seed clicks always stay."""
    negs = [p for p, lab in zip(artist, artist_labels, strict=True) if lab == 0]
    out_pts: list[tuple[float, float]] = []
    out_labels: list[int] = []
    for (x, y), lab, r in zip(seed, labels, radii, strict=True):
        if lab == 1 and any((x - nx) ** 2 + (y - ny) ** 2 <= r * r for nx, ny in negs):
            continue
        out_pts.append((x, y))
        out_labels.append(lab)
    return out_pts, out_labels


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.count_nonzero(a | b)
    return 1.0 if union == 0 else np.count_nonzero(a & b) / union


def match_detections(
    carried: dict[str, np.ndarray], detections: dict[int, np.ndarray], min_iou: float = 0.5
) -> dict[str, int]:
    """Give each carried object the detection overlapping its mask most (IoU >= `min_iou`),
    each detection at most once, best pairs first."""
    pairs = sorted(
        ((mask_iou(m, d), obj, det) for obj, m in carried.items() for det, d in detections.items()),
        key=lambda p: (-p[0], p[1], p[2]),
    )
    out: dict[str, int] = {}
    used: set[int] = set()
    for score, obj, det in pairs:
        if score < min_iou:
            break
        if obj not in out and det not in used:
            out[obj] = det
            used.add(det)
    return out
