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


def rasterize(shape: np.ndarray, height: int, width: int, supersample: int = 4) -> np.ndarray:
    """Anti-aliased coverage (H, W) float32 in 0..1, rendered at `supersample`x."""
    ss = supersample
    poly = evaluate(shape, 48)
    big = np.zeros((height * ss, width * ss), np.uint8)
    pts = np.round(((poly + 0.5) * ss - 0.5) * 16).astype(np.int32)
    cv2.fillPoly(big, [pts], 255, cv2.LINE_8, shift=4)
    small = cv2.resize(big, (width, height), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32) / 255.0
