"""Mask logits (PRD 8): the blob in `masks.logits`, and turning logits into masks.

Blob layout before zstd compression: magic `S3LG`, format version (uint8), height and
width (uint16 little-endian each), then height x width float16 values in row order. The
version byte is bumped (with a reader for the old one) if the layout ever changes.

SAM 3.1 upsamples its low-resolution logits bilinearly (half-pixel centres, PyTorch
`align_corners=False`) and keeps logit > 0. OpenCV's INTER_LINEAR uses the same sampling,
so `upsample` reproduces upstream's masks, and a probability threshold `thr` (PRF-R09)
becomes the logit cut `log(thr / (1 - thr))`.
"""

import math
import struct

import cv2
import numpy as np
import zstandard

MAGIC = b"S3LG"
VERSION = 1
_HEADER = struct.Struct("<4sBHH")
_LEVEL = 3
F16_MAX = 65504.0


def encode(logits: np.ndarray) -> bytes:
    """(H, W) logits to a compressed blob. Values beyond float16 range are clipped."""
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2-D, got shape {logits.shape}")
    h, w = logits.shape
    data = np.clip(logits, -F16_MAX, F16_MAX).astype("<f2").tobytes()
    header = _HEADER.pack(MAGIC, VERSION, h, w)
    return zstandard.ZstdCompressor(level=_LEVEL).compress(header + data)


def decode(blob: bytes) -> np.ndarray:
    """Compressed blob to (H, W) float32 logits."""
    raw = zstandard.ZstdDecompressor().decompress(blob)
    magic, version, h, w = _HEADER.unpack_from(raw)
    if magic != MAGIC:
        raise ValueError("not a sam3roto logits blob")
    if version != VERSION:
        raise ValueError(f"logits blob version {version} is newer than this app ({VERSION})")
    a = np.frombuffer(raw, "<f2", count=h * w, offset=_HEADER.size)
    return a.reshape(h, w).astype(np.float32)


def logit(thr: float) -> float:
    """Probability threshold to the logit cut it means."""
    if not 0.0 < thr < 1.0:
        raise ValueError(f"threshold must be in (0, 1), got {thr}")
    return math.log(thr / (1.0 - thr))


def upsample(logits: np.ndarray, height: int, width: int) -> np.ndarray:
    """Bilinear resize of logits that cover the whole frame, as SAM 3.1 does."""
    a = np.asarray(logits, np.float32)
    if a.shape == (height, width):
        return a
    return cv2.resize(a, (width, height), interpolation=cv2.INTER_LINEAR)


def to_mask(logits: np.ndarray, height: int, width: int, thr: float = 0.5) -> np.ndarray:
    """Binary mask at (height, width) where the upsampled probability exceeds `thr`."""
    return upsample(logits, height, width) > logit(thr)


def coverage(logits: np.ndarray, height: int, width: int, thr: float = 0.5) -> np.ndarray:
    """Soft coverage (PRD 10.1 option a): sigmoid of the upsampled logits, shifted so the
    0.5 coverage contour sits on the `thr` mask edge."""
    z = upsample(logits, height, width) - logit(thr)
    return (1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))).astype(np.float32)
