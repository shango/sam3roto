"""COCO RLE encode (pycocotools) and decode (numpy) (PRD 8).

Decode is our own, exactly pycocotools' result: pycocotools holds the GIL for its whole
decode (about 4 to 7 ms for a 2048x1152 mask), so the UI's overlay workers kept its thread
waiting at every Qt call (NFR-01). Here the counts string (about 1 KB) is parsed with small
numpy calls and the pixels are filled by one `cumsum`, which runs without the GIL.
"""

import numpy as np
from pycocotools import mask as cocomask


def encode(mask: np.ndarray) -> bytes:
    """Binary (H, W) mask to compressed COCO RLE counts."""
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
    rle = cocomask.encode(np.asfortranarray(mask.astype(np.uint8)))
    return rle["counts"]  # type: ignore[index]


def run_lengths(counts: bytes) -> np.ndarray:
    """The run lengths in compressed COCO RLE counts (pycocotools `rleFrString`): each value
    is 5-bit groups as characters from '0' (0x20 set: more follow; 0x10 in the last group:
    negative), and from the fourth on each is a delta to the run two before it."""
    b = np.frombuffer(counts, np.uint8).astype(np.int64) - 48
    last = (b & 0x20) == 0  # the last character of each value
    starts = np.flatnonzero(np.r_[True, last[:-1]])
    pos = np.arange(b.size) - starts[np.cumsum(np.r_[0, last[:-1]])]
    x = np.add.reduceat((b & 0x1F) << (5 * pos), starts) if b.size else b
    ends = np.flatnonzero(last)
    neg = (b[ends] & 0x10) != 0
    x[neg] |= np.left_shift(-1, 5 * (pos[ends][neg] + 1))  # sign-extend
    runs = x.copy()
    runs[1::2] = np.cumsum(x[1::2])
    runs[2::2] = np.cumsum(x[2::2])
    return runs


def decode(counts: bytes, h: int, w: int) -> np.ndarray:
    """Compressed COCO RLE counts to a binary (H, W) mask (column-major runs, zeros first;
    Fortran-ordered, as pycocotools returns it)."""
    if h * w == 0:
        return np.zeros((h, w), bool)
    ends = np.cumsum(run_lengths(counts))
    if ends.size == 0 or ends[-1] != h * w or (np.diff(ends, prepend=0) < 0).any():
        raise ValueError(f"RLE counts do not describe a {h}x{w} mask")
    flips = np.zeros(h * w, np.int8)
    np.add.at(flips, ends[0:-1:2], 1)  # a run of ones starts
    np.add.at(flips, ends[1:-1:2], -1)  # and ends
    return np.cumsum(flips, dtype=np.int8).view(np.bool_).reshape(w, h).T
