"""Closed cubic Bezier shapes.

A shape is an (N, 6) float array, one row per control point: `[x, y, in_x, in_y, out_x,
out_y]` with absolute handle positions, plate pixels, origin top-left, y down (the `.rbj`
point layout). Segment i runs from point i (out handle) to point i+1 (in handle).
"""

import cv2
import numpy as np


def signed_area(poly: np.ndarray) -> float:
    """Shoelace area. Positive means clockwise on screen (y down)."""
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def segments(shape: np.ndarray) -> np.ndarray:
    """(N, 4, 2) control polygons P0, P1, P2, P3 per segment."""
    nxt = np.roll(shape, -1, axis=0)
    return np.stack([shape[:, 0:2], shape[:, 4:6], nxt[:, 2:4], nxt[:, 0:2]], axis=1)


def cubic(ctrl: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Evaluate cubic(s). ctrl (..., 4, 2), t (M,) -> (..., M, 2)."""
    t = t[:, None]
    mt = 1.0 - t
    b = np.stack([mt**3, 3 * mt**2 * t, 3 * mt * t**2, t**3], axis=0)  # (4, M, 1)
    return np.einsum("kmi,...kd->...md", b, ctrl)


def evaluate(shape: np.ndarray, per_segment: int = 32) -> np.ndarray:
    """Closed polyline sampling the shape, (N * per_segment, 2)."""
    t = np.linspace(0.0, 1.0, per_segment, endpoint=False)
    return cubic(segments(shape), t).reshape(-1, 2)


SHIFT = 4  # fillPoly fixed point: 1/16 px


def _fixed(shape: np.ndarray, ss: int) -> np.ndarray:
    """The rendered polygon in fillPoly fixed point at `ss`x, plate origin, int32.

    Rendering a region is the plate raster moved by a whole number of pixels: the points are
    rounded once, here, and only ever shifted by integers.
    """
    poly = evaluate(shape, 48)
    return np.round(((poly + 0.5) * ss - 0.5) * (1 << SHIFT)).astype(np.int32)


def rasterize(
    shape: np.ndarray,
    height: int,
    width: int,
    supersample: int = 4,
    origin: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Anti-aliased coverage (H, W) float32 in 0..1, rendered at `supersample`x.

    `origin` is the plate pixel (x, y) at the top-left of the rendered region.
    """
    ss = supersample
    big = np.zeros((height * ss, width * ss), np.uint8)
    pts = _fixed(shape, ss) - np.asarray(origin, np.int32) * (ss << SHIFT)
    cv2.fillPoly(big, [pts], 255, cv2.LINE_8, shift=SHIFT)
    small = cv2.resize(big, (width, height), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32) / 255.0


BAND_PX = 3  # beyond this from the polygon a pixel's 4x4 samples are all in or all out
TILE_PX = 64  # 4x tiles along the outline
FAR = 1 << 28  # fixed-point x right of any canvas: where outline pieces are closed


def _pieces(p: np.ndarray, keep: np.ndarray) -> list[np.ndarray]:
    """Runs of consecutive kept edges of the closed polygon `p` (edge i runs from point i to
    i + 1), each closed through x = `FAR`: a fill draws nothing there, and every row crossed
    by a kept edge sees the same crossings in the same order as with the whole polygon."""
    if keep.all():
        return [p]
    n = len(p)
    starts = np.flatnonzero(keep & ~np.roll(keep, 1))
    ends = np.flatnonzero(keep & ~np.roll(keep, -1))
    if len(ends) and ends[0] < starts[0]:
        ends = np.roll(ends, -1)  # the last run wraps around the start of the polygon
    out = []
    for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
        run = p[np.arange(s, e + 2 + (n if e < s else 0)) % n]
        far = np.array([[FAR, run[-1, 1]], [FAR, run[0, 1]]], np.int32)
        out.append(np.concatenate([run, far]))
    return out


def _covered(
    shape: np.ndarray, height: int, width: int, box: tuple[int, int, int, int]
) -> np.ndarray:
    """`rasterize(shape, height, width) >= 0.5` on `box` (x0, y0, x1, y1), bool, rendering at
    4x only along the outline (decision 0008 approval 4).

    Pixels farther than `BAND_PX` from the polygon have all 16 samples on one side, so a 1x
    fill (which tests pixel centres) gets them right. Tiles near it are rendered at 4x exactly
    as on the whole plate: fillPoly is exact under integer shifts; OpenCV draws every edge as
    a Bresenham line too, which starts elsewhere when clipped, so a canvas reaches the longest
    edge beyond its tile and stops at the plate border where the whole raster does; a canvas
    gets only the edges on its rows (`_pieces`), so it costs the outline, not the shape.
    """
    ss, one = 4, 1 << SHIFT
    x0, y0, x1, y1 = box
    out = np.zeros((y1 - y0, x1 - x0), np.uint8)
    pts1 = _fixed(shape, 1) - np.array([x0, y0], np.int32) * one
    cv2.fillPoly(out, [pts1], 1, cv2.LINE_8, shift=SHIFT)
    p = _fixed(shape, ss)
    nxt = np.roll(p, -1, axis=0)
    row = (p[:, 1] + one // 2) >> SHIFT  # 4x row each point is filled from
    r_lo, r_hi = np.minimum(row, np.roll(row, -1)), np.maximum(row, np.roll(row, -1))
    margin = int(np.abs(nxt - p).max()) // one + 3  # 4x px
    # Tiles (box-relative) within BAND_PX of an edge: grow each edge's box, mark its tiles.
    poly = evaluate(shape, 48) - (x0, y0)
    lo = np.minimum(poly, np.roll(poly, -1, axis=0)) - BAND_PX
    hi = np.maximum(poly, np.roll(poly, -1, axis=0)) + BAND_PX
    t = TILE_PX
    n_ty, n_tx = -(-(y1 - y0) // t), -(-(x1 - x0) // t)
    on = (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < x1 - x0) & (lo[:, 1] < y1 - y0)
    top = np.array([n_tx - 1, n_ty - 1])
    t_lo = np.clip(np.floor(lo[on] / t).astype(np.int64), 0, top)
    t_hi = np.clip(np.floor(hi[on] / t).astype(np.int64), 0, top)
    band = np.zeros((n_ty, n_tx), bool)
    reach = (t_hi - t_lo).max(axis=0, initial=0)
    for dy in range(int(reach[1]) + 1):
        for dx in range(int(reach[0]) + 1):
            tt = t_lo + np.array([dx, dy])
            ok = (tt <= t_hi).all(axis=1)
            band[tt[ok, 1], tt[ok, 0]] = True
    for ty in np.flatnonzero(band.any(axis=1)).tolist():
        ya, yb = y0 + ty * t, min(y0 + (ty + 1) * t, y1)  # plate rows of this tile row
        ca, cb = max(ya * ss - margin, 0), min(yb * ss + margin, height * ss)  # canvas, 4x
        pieces = _pieces(p, (r_hi >= ca - 1) & (r_lo <= cb))
        if not pieces:  # no edge on these rows: the 1x fill is exact
            continue
        cols = np.flatnonzero(band[ty])
        cut = np.flatnonzero(np.diff(cols) > 1)
        runs = zip(np.r_[0, cut + 1].tolist(), np.r_[cut, len(cols) - 1].tolist(), strict=True)
        for i, j in runs:
            xa, xb = x0 + int(cols[i]) * t, min(x0 + (int(cols[j]) + 1) * t, x1)
            da, db = max(xa * ss - margin, 0), min(xb * ss + margin, width * ss)
            canvas = np.zeros((cb - ca, db - da), np.uint8)
            shift = np.array([da, ca], np.int32) * one
            cv2.fillPoly(canvas, [q - shift for q in pieces], 255, cv2.LINE_8, shift=SHIFT)
            tile = canvas[ya * ss - ca : yb * ss - ca, xa * ss - da : xb * ss - da]
            small = cv2.resize(tile, (xb - xa, yb - ya), interpolation=cv2.INTER_AREA)
            out[ya - y0 : yb - y0, xa - x0 : xb - x0] = small >= 128  # coverage >= 0.5
    return out.view(bool)


def coverage_iou(shape: np.ndarray, mask: np.ndarray) -> float:
    """IoU of the shape rasterised at 4x on the plate (`rasterize` coverage >= 0.5) vs `mask`
    >= 0.5.

    The curve lies inside the hull of its control points, so only their box is rendered; the
    mask's pixels outside it count once, in the union.
    """
    h, w = mask.shape
    m = mask >= 0.5
    m_count = int(np.count_nonzero(m))
    pts = shape.reshape(-1, 2)
    x0 = max(int(np.floor(pts[:, 0].min())) - 1, 0)
    y0 = max(int(np.floor(pts[:, 1].min())) - 1, 0)
    x1 = min(int(np.ceil(pts[:, 0].max())) + 2, w)
    y1 = min(int(np.ceil(pts[:, 1].max())) + 2, h)
    if x1 <= x0 or y1 <= y0:
        return 0.0 if m_count else 1.0
    r = _covered(shape, h, w, (x0, y0, x1, y1))
    inter = int(np.count_nonzero(r & m[y0:y1, x0:x1]))
    union = int(np.count_nonzero(r)) + m_count - inter
    return inter / union if union else 1.0
