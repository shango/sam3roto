"""Contour tracks (PRD 9, stage 2).

Every connected component and every hole is a contour. Contours are matched frame to frame
by IoU after warping with flow (match if IoU > 0.5). When an occluder splits a shape, the
pieces fail the IoU test, so the shape ends and each piece is born as a fresh shape fitted
to its own outline (a fixed-topology shape cannot follow half of itself). An unmatched
contour starts a new
shape; a shape whose contour disappears ends. Holes become separate shapes in the same
layer with mode "subtract".
"""

from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from sam3roto.splines.parallel import pmap

MATCH_IOU = 0.5
Mode = Literal["add", "subtract"]


@dataclass
class Region:
    mode: Mode
    mask: np.ndarray  # (H, W) bool


@dataclass
class RegionTrack:
    mode: Mode
    first: int
    masks: dict[int, np.ndarray] = field(default_factory=dict)  # frame index -> bool mask

    @property
    def last(self) -> int:
        return max(self.masks)


def regions(soft: np.ndarray, min_area: int = 1) -> list[Region]:
    """Components (add) and enclosed holes (subtract) of a mask."""
    binary = (soft >= 0.5).astype(np.uint8)
    out: list[Region] = []
    n, labels = cv2.connectedComponents(binary, connectivity=8)
    for i in range(1, n):
        m = labels == i
        if m.sum() >= min_area:
            out.append(Region("add", m))
    n, labels = cv2.connectedComponents(1 - binary, connectivity=4)
    border = set(
        np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])).tolist()
    )
    for i in range(1, n):
        if i in border:
            continue
        m = labels == i
        if m.sum() >= min_area:
            out.append(Region("subtract", m))
    return out


def _warp(mask: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Move a region by its median flow (robust for matching; shapes are tracked later)."""
    if not mask.any():
        return mask
    # One channel at a time: a boolean gather from the (H, W, 2) flow is about 15x slower.
    dx, dy = (np.median(flow[..., c][mask]) for c in (0, 1))
    m = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    h, w = mask.shape
    moved = cv2.warpAffine(mask.view(np.uint8), m, (w, h), flags=cv2.INTER_NEAREST)
    return moved.view(bool)


def _match_score(a: np.ndarray, b: np.ndarray) -> int:
    """Overlap in px if IoU > MATCH_IOU, else 0 (ranks candidate pairs)."""
    inter = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)
    return int(inter) if union and inter / union > MATCH_IOU else 0


def track_regions(
    masks: Sequence[np.ndarray],
    flows: Callable[[int, int], np.ndarray],
    min_area: int = 1,
    pool: Executor | None = None,
) -> list[RegionTrack]:
    """Region tracks over frame indices 0..T-1 (each frame's regions on the pool if any)."""
    done: list[RegionTrack] = []
    live: list[RegionTrack] = []
    found = pmap(pool, lambda soft: regions(soft, min_area), masks)
    for t, cur in enumerate(found):
        if live:
            flow = flows(t - 1, t)
            warped = [_warp(tr.masks[t - 1], flow) for tr in live]
        else:
            warped = []
        pairs = sorted(
            (
                (_match_score(w, r.mask), i, j)
                for i, w in enumerate(warped)
                for j, r in enumerate(cur)
                if r.mode == live[i].mode
            ),
            reverse=True,
        )
        used_live: set[int] = set()
        used_cur: set[int] = set()
        for score, i, j in pairs:
            if not score or i in used_live or j in used_cur:
                continue
            live[i].masks[t] = cur[j].mask
            used_live.add(i)
            used_cur.add(j)
        nxt = []
        for i, tr in enumerate(live):
            (nxt if i in used_live else done).append(tr)
        for j, r in enumerate(cur):
            if j not in used_cur:
                nxt.append(RegionTrack(r.mode, t, {t: r.mask}))
        live = nxt
    return done + live
