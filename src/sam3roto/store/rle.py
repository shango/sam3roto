"""COCO RLE encode/decode via pycocotools (PRD 8)."""

import numpy as np
from pycocotools import mask as cocomask


def encode(mask: np.ndarray) -> bytes:
    """Binary (H, W) mask to compressed COCO RLE counts."""
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
    rle = cocomask.encode(np.asfortranarray(mask.astype(np.uint8)))
    return rle["counts"]  # type: ignore[index]


def decode(counts: bytes, h: int, w: int) -> np.ndarray:
    return cocomask.decode({"size": [h, w], "counts": counts}).astype(bool)  # type: ignore[arg-type]
