"""Dense optical flow (PRD 9, stage 4 step 1): OpenCV DIS, PRESET_MEDIUM."""

import cv2
import numpy as np
from scipy import ndimage


def dense_flow(gray0: np.ndarray, gray1: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Flow from frame 0 to frame 1 as (H, W, 2) in plate pixels.

    Inputs are uint8 grayscale model frames. `scale` is model px per plate px; the flow is
    resized to plate resolution and its vectors divided by `scale`.
    """
    dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    h, w = gray0.shape
    flow = dis.calc(gray0, gray1, np.zeros((h, w, 2), np.float32))  # output buffer
    if scale != 1.0:
        size = (round(w / scale), round(h / scale))
        flow = cv2.resize(flow, size, interpolation=cv2.INTER_LINEAR) / scale
    return flow


def sample(field: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear samples of an (H, W) or (H, W, C) field at (M, 2) x, y points."""
    coords = [pts[:, 1], pts[:, 0]]
    if field.ndim == 2:
        return ndimage.map_coordinates(field, coords, order=1, mode="nearest")
    return np.stack(
        [
            ndimage.map_coordinates(field[..., c], coords, order=1, mode="nearest")
            for c in range(field.shape[2])
        ],
        axis=-1,
    )
