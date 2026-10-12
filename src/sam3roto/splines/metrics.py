"""Stability metrics (PRD 9)."""

import numpy as np

from sam3roto.splines.bezier import rasterize
from sam3roto.splines.track import tangents


def tangential_slide(points: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """|component of (actual - flow prediction) along the unit tangent|, (T, N) px."""
    t = np.stack([tangents(p) for p in predictions])
    return np.abs(np.einsum("tnd,tnd->tn", points - predictions, t))


def slide_vs_ground_truth(points: np.ndarray, outline: np.ndarray, key: int) -> np.ndarray:
    """Tangential error against ground-truth material points, (T, N) px.

    Each control point is bound at the key frame to the nearest GT outline sample (a
    material point); its GT position at frame t is that same sample's position.
    """
    j = np.argmin(np.linalg.norm(outline[key][None] - points[key][:, None], axis=2), axis=1)
    m = outline.shape[1]
    gt = outline[:, j]
    tan = outline[:, (j + 1) % m] - outline[:, (j - 1) % m]
    tan /= np.linalg.norm(tan, axis=2, keepdims=True) + 1e-12
    return np.abs(np.einsum("tnd,tnd->tn", points - gt, tan))


def fit_iou(shape: np.ndarray, mask: np.ndarray) -> float:
    """IoU of the spline rasterised at 4x supersampling vs the cleaned mask."""
    r = rasterize(shape, *mask.shape, supersample=4) >= 0.5
    m = mask >= 0.5
    return float((r & m).sum() / max((r | m).sum(), 1))


def key_density(kept_keys: int, frames: int) -> float:
    """Kept keys per shape per 100 frames."""
    return 100.0 * kept_keys / max(frames, 1)
