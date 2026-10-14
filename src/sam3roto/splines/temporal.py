"""Flow-compensated temporal smoothing of soft masks (PRD 9 stage 1 step 4, decision 0008
approval 2).

SAM 3.1's edges flicker by a fraction of a pixel from frame to frame, even on objects that do
not move (0.2 to 0.3 px on ELOT0138), and the tracker's normal snap follows the flicker, so
every frame comes out as a key. Each frame's soft mask is replaced by a weighted mean of its
neighbours' masks within `radius` frames, each warped into the frame along the chained dense
flow: real motion is kept and noise that is not correlated over time averages out.
"""

from collections.abc import Callable, Sequence

import cv2
import numpy as np

Flows = Callable[[int, int], np.ndarray]
REPLICATE = cv2.BORDER_REPLICATE


def tent_weights(radius: int) -> np.ndarray:
    """Weights for offsets 0..radius, falling linearly to 1 / (radius + 1) at the edge."""
    return 1.0 - np.arange(radius + 1, dtype=np.float32) / (radius + 1)


def temporal_smooth(masks: Sequence[np.ndarray], flows: Flows, radius: int) -> list[np.ndarray]:
    """Soft masks (T of (H, W) float32), each the tent-weighted mean of the masks within
    `radius` frames warped into it. `flows(a, b)` is the (H, W, 2) flow from frame a to its
    neighbour b in mask pixels. The window is cut at the ends of the range."""
    if radius <= 0 or len(masks) < 2:
        return [np.asarray(m, np.float32) for m in masks]
    n = len(masks)
    h, w = masks[0].shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    wt = tent_weights(radius)
    out = []
    for t in range(n):
        acc = wt[0] * masks[t].astype(np.float32)
        total = float(wt[0])
        for step in (1, -1):
            # Where each pixel of frame t is in frame t + step * d: follow the flow one frame at
            # a time, sampling each flow at the position reached so far.
            px, py = gx.copy(), gy.copy()
            for d in range(1, radius + 1):
                a, b = t + step * (d - 1), t + step * d
                if not 0 <= b < n:
                    break
                f = cv2.remap(flows(a, b), px, py, cv2.INTER_LINEAR, borderMode=REPLICATE)
                px += f[..., 0]
                py += f[..., 1]
                m = masks[b].astype(np.float32)
                acc += wt[d] * cv2.remap(m, px, py, cv2.INTER_LINEAR, borderMode=REPLICATE)
                total += float(wt[d])
        out.append((acc / total).astype(np.float32))
    return out
