"""Flow-compensated temporal smoothing of soft masks (PRD 9 stage 1 step 4, decision 0008
approval 2).

SAM 3.1's edges flicker by a fraction of a pixel from frame to frame, even on objects that do
not move (0.2 to 0.3 px on ELOT0138), and the tracker's normal snap follows the flicker, so
every frame comes out as a key. Each frame's soft mask is replaced by a weighted mean of its
neighbours' masks within `radius` frames, each warped into the frame along the chained dense
flow: real motion is kept and noise that is not correlated over time averages out.

Only a band is computed (decision 0008 approval 4): a pixel whose warped samples can only land
where every frame in the window agrees with this frame's thresholded mask keeps its own value,
so the thresholded result is the same as smoothing every pixel, and the soft values near every
edge and every change are exactly the same.
"""

from collections.abc import Callable, Sequence
from concurrent.futures import Executor

import cv2
import numpy as np

from sam3roto.splines.parallel import pmap

Flows = Callable[[int, int], np.ndarray]
REPLICATE = cv2.BORDER_REPLICATE
_COLS = 1024  # remap needs maps under 32767 px a side: band pixels go in rows of this width
_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def tent_weights(radius: int) -> np.ndarray:
    """Weights for offsets 0..radius, falling linearly to 1 / (radius + 1) at the edge."""
    return 1.0 - np.arange(radius + 1, dtype=np.float32) / (radius + 1)


def _sample(src: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """`src` bilinearly sampled at the (rows, _COLS) positions px, py."""
    return cv2.remap(src, px, py, cv2.INTER_LINEAR, borderMode=REPLICATE)


def temporal_smooth(
    masks: Sequence[np.ndarray], flows: Flows, radius: int, pool: Executor | None = None
) -> list[np.ndarray]:
    """Soft masks (T of (H, W) float32), each the tent-weighted mean of the masks within
    `radius` frames warped into it. `flows(a, b)` is the (H, W, 2) flow from frame a to its
    neighbour b in mask pixels. The window is cut at the ends of the range. Frames are
    smoothed on the pool if any (`flows` is then called from its threads)."""
    if radius <= 0 or len(masks) < 2:
        return [np.asarray(m, np.float32) for m in masks]
    n = len(masks)
    ms = [np.asarray(m, np.float32) for m in masks]
    inside = pmap(pool, lambda m: (m >= 0.5).astype(np.uint8), ms)
    wt = tent_weights(radius)

    def axis_max(pair: tuple[int, int]) -> tuple[float, float]:
        f = flows(*pair)
        return float(np.abs(f[..., 0]).max()), float(np.abs(f[..., 1]).max())

    pairs = [(a, a + s) for a in range(n) for s in (1, -1) if 0 <= a + s < n]
    reach = dict(zip(pairs, pmap(pool, axis_max, pairs), strict=True))  # largest |flow| per axis

    def max_flow(a: int, b: int) -> tuple[float, float]:
        return reach[a, b]

    def one(t: int) -> np.ndarray:
        # How far a pixel can move along the chained flow, per axis, in either direction.
        rx = ry = 0.0
        for step in (1, -1):
            sx = sy = 0.0
            for d in range(1, radius + 1):
                a, b = t + step * (d - 1), t + step * d
                if not 0 <= b < n:
                    break
                fx, fy = max_flow(a, b)
                sx, sy = sx + fx, sy + fy
            rx, ry = max(rx, sx), max(ry, sy)
        # Pixels next to this frame's edge or to any change within the window...
        changed = np.asarray(cv2.morphologyEx(inside[t], cv2.MORPH_GRADIENT, _CROSS), np.uint8)
        for b in range(max(0, t - radius), min(n, t + radius + 1)):
            if b != t:
                changed |= inside[b] ^ inside[t]
        # ...widened by the reach plus 2 px (bilinear taps and rounding).
        kx, ky = 2 * (int(np.ceil(rx)) + 2) + 1, 2 * (int(np.ceil(ry)) + 2) + 1
        band = cv2.dilate(changed, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)))
        ys, xs = np.nonzero(band)
        res = ms[t].copy()
        if len(xs):
            k = len(xs)
            rows = -(-k // _COLS)
            gx = np.zeros(rows * _COLS, np.float32)
            gy = np.zeros(rows * _COLS, np.float32)
            gx[:k], gy[:k] = xs, ys
            gx, gy = gx.reshape(rows, _COLS), gy.reshape(rows, _COLS)
            acc = wt[0] * _sample(ms[t], gx, gy)
            total = float(wt[0])
            for step in (1, -1):
                # Where each pixel of frame t is in frame t + step * d: follow the flow one
                # frame at a time, sampling each flow at the position reached so far.
                px, py = gx.copy(), gy.copy()
                for d in range(1, radius + 1):
                    a, b = t + step * (d - 1), t + step * d
                    if not 0 <= b < n:
                        break
                    f = _sample(flows(a, b), px, py)
                    px += f[..., 0]
                    py += f[..., 1]
                    acc += wt[d] * _sample(ms[b], px, py)
                    total += float(wt[d])
            res[ys, xs] = (acc / total).astype(np.float32).ravel()[:k]
        return res

    return pmap(pool, one, range(n))
