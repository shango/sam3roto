"""Smoothing and key reduction (PRD 9, stage 6).

RDP over time on the whole shape follows rotobot-nuke (MIT); ported, not a dependency.
"""

from collections.abc import Iterable, Mapping

import numpy as np
from scipy.signal import savgol_filter

WINDOW = 5
ORDER = 2


def smooth(shapes: np.ndarray, skip: Iterable[int] = ()) -> np.ndarray:
    """Savitzky-Golay (window 5, order 2) on every coordinate's trajectory, (T, N, 6).

    Frames in `skip` (re-key frames, shape births) keep their unsmoothed values.
    """
    if len(shapes) < WINDOW:
        return shapes.copy()
    out = np.asarray(savgol_filter(shapes, WINDOW, ORDER, axis=0, mode="interp"))
    for t in skip:
        if 0 <= t < len(shapes):
            out[t] = shapes[t]
    return out


def _point_error(shapes: np.ndarray, a: int, b: int) -> tuple[float, int]:
    """Max distance (px) of any point or handle from linear interpolation over (a, b)."""
    if b - a < 2:
        return 0.0, a
    w = np.linspace(0.0, 1.0, b - a + 1)[1:-1, None, None]
    interp = shapes[a][None] * (1 - w) + shapes[b][None] * w
    d = np.linalg.norm((shapes[a + 1 : b] - interp).reshape(b - a - 1, -1, 2), axis=2)
    per_frame = d.max(axis=1)
    i = int(np.argmax(per_frame))
    return float(per_frame[i]), a + 1 + i


def reduce_keys(shapes: np.ndarray, tol: float, keep: Iterable[int] = ()) -> list[int]:
    """Ramer-Douglas-Peucker over time; returns kept frame indices (first and last always)."""
    t = len(shapes)
    if t <= 2:
        return list(range(t))
    kept = {0, t - 1, *(k for k in keep if 0 <= k < t)}
    stack = list(zip(sorted(kept)[:-1], sorted(kept)[1:], strict=True))
    while stack:
        a, b = stack.pop()
        err, i = _point_error(shapes, a, b)
        if err > tol:
            kept.add(i)
            stack += [(a, i), (i, b)]
    return sorted(kept)


def interpolate_keys(keys: Mapping[int, np.ndarray], first: int, last: int) -> np.ndarray:
    """Linear interpolation between kept keys, as a host would, (last - first + 1, N, 6)."""
    frames = sorted(keys)
    out = np.empty((last - first + 1, *keys[frames[0]].shape))
    for t in range(first, last + 1):
        j = np.searchsorted(frames, t)
        if j < len(frames) and frames[j] == t:
            out[t - first] = keys[t]
        elif j == 0:
            out[t - first] = keys[frames[0]]
        elif j == len(frames):
            out[t - first] = keys[frames[-1]]
        else:
            a, b = frames[j - 1], frames[j]
            w = (t - a) / (b - a)
            out[t - first] = keys[a] * (1 - w) + keys[b] * w
    return out
