"""Mask cleanup (PRD 9, stage 1)."""

import cv2
import numpy as np


def upscale(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Model-resolution binary mask to a soft plate-resolution mask.

    Nearest-neighbour upscale, then a 1 px Gaussian so the 0.5 contour is sub-pixel. The
    logits path (bilinear on logits) replaces this once the adapter stores logits.
    """
    m = mask.astype(np.float32)
    if m.shape != (height, width):
        m = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
    return cv2.GaussianBlur(m, (0, 0), 1.0)


def cleanup(
    soft: np.ndarray, area_min: float = 0.0002, hole_min: float = 0.0002, radius: int = 1
) -> np.ndarray:
    """Open then close, drop specks, fill small holes. Returns a soft mask.

    `area_min` and `hole_min` are fractions of the frame area (0.02% default).
    """
    binary = (soft >= 0.5).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    total = binary.size
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < area_min * total:
            binary[labels == i] = 0
    holes = (1 - binary).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    h, w = binary.shape
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches_edge = x == 0 or y == 0 or x + bw == w or y + bh == h
        if not touches_edge and area < hole_min * total:
            binary[labels == i] = 1
    cleaned = binary.astype(np.float32)
    # Keep the original soft edge where the cleanup did not change the pixel.
    unchanged = binary == (soft >= 0.5)
    return np.where(unchanged, soft, cleaned).astype(np.float32)
