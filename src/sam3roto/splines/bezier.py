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
    poly = evaluate(shape, 48) - np.asarray(origin, np.float64)
    big = np.zeros((height * ss, width * ss), np.uint8)
    pts = np.round(((poly + 0.5) * ss - 0.5) * 16).astype(np.int32)
    cv2.fillPoly(big, [pts], 255, cv2.LINE_8, shift=4)
    small = cv2.resize(big, (width, height), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32) / 255.0


def coverage_iou(shape: np.ndarray, mask: np.ndarray) -> float:
    """IoU of the shape rasterised at 4x vs `mask` >= 0.5, over their joint bounding box.

    The curve lies inside the hull of its control points, so nothing outside the box of the
    points, handles and mask can contribute.
    """
    h, w = mask.shape
    ys, xs = np.nonzero(mask >= 0.5)
    pts = shape.reshape(-1, 2)
    x0 = int(np.floor(min(pts[:, 0].min(), xs.min(initial=w)))) - 1
    y0 = int(np.floor(min(pts[:, 1].min(), ys.min(initial=h)))) - 1
    x1 = int(np.ceil(max(pts[:, 0].max(), xs.max(initial=0)))) + 2
    y1 = int(np.ceil(max(pts[:, 1].max(), ys.max(initial=0)))) + 2
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:
        return 1.0
    r = rasterize(shape, y1 - y0, x1 - x0, origin=(x0, y0)) >= 0.5
    m = mask[y0:y1, x0:x1] >= 0.5
    union = (r | m).sum()
    return float((r & m).sum() / union) if union else 1.0
