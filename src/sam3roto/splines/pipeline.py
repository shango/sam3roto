"""Spline job for one object: stages 2 to 6 of PRD 9 (FR-SPL-01..06).

Inputs are the object's cleaned soft masks at plate resolution, one per frame index, and a
flow callback. Output is one solved shape per contour track.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from sam3roto.splines.contours import Mode, track_regions
from sam3roto.splines.fit import FitSettings, contour_from_mask, fit_shape
from sam3roto.splines.metrics import fit_iou, key_density, tangential_slide
from sam3roto.splines.rekey import track_with_rekeys
from sam3roto.splines.smooth import reduce_keys, smooth
from sam3roto.splines.temporal import temporal_smooth
from sam3roto.splines.track import TrackSettings

Flows = Callable[[int, int], np.ndarray]


@dataclass(frozen=True)
class SplineJobSettings:
    """Per-object settings (FR-SPL-06) plus solver weights."""

    max_points: int = 32
    fit_tol: float = 1.0
    key_tol: float = 1.0
    smoothing: bool = True
    # Stage 1 step 4: flow-compensated mean of the soft masks within this many frames each
    # side (decision 0008 approvals 2 and 6); 0 is off.
    temporal_radius: int = 2
    track: TrackSettings = field(default_factory=TrackSettings)


@dataclass
class SolvedShape:
    id: str
    mode: Mode
    first: int  # frame index
    last: int
    point_count: int
    keys: dict[int, np.ndarray]  # kept frame index -> (N, 6)
    needs_key: list[int]
    metrics: dict[str, float]


def _region_soft(soft: np.ndarray, region: np.ndarray, mode: Mode) -> np.ndarray:
    """The shape's own soft mask: the region with its soft edge, holes inverted."""
    near = cv2.dilate(region.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    src = soft if mode == "add" else 1.0 - soft
    return np.where(near, src, 0.0).astype(np.float32)


def solve_object(
    obj: str,
    masks: Sequence[np.ndarray],
    flows: Flows,
    key: int,
    rekeys: Sequence[int] = (),
    settings: SplineJobSettings | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    frame_area: int | None = None,
) -> list[SolvedShape]:
    """`frame_area` is the plate's pixel count when `masks` are crops of it, so regions
    smaller than 0.02% of the frame (PRD 9 stage 1) are dropped as on the full plate."""
    st = settings or SplineJobSettings()
    fit = FitSettings(max_points=st.max_points, fit_tol=st.fit_tol)
    min_area = max(16, int(0.0002 * (frame_area or masks[0].size)))
    raw = masks  # fit IoU is measured against the masks as given, never the smoothed ones
    if st.temporal_radius > 0:
        masks = temporal_smooth(masks, flows, st.temporal_radius)
    tracks = track_regions(masks, flows, min_area)
    tracks.sort(key=lambda t: (t.mode != "add", t.first))
    out: list[SolvedShape] = []
    for k, tr in enumerate(tracks):
        if cancelled and cancelled():
            raise InterruptedError
        lo, hi = tr.first, tr.last
        sub = [_region_soft(masks[t], tr.masks[t], tr.mode) for t in range(lo, hi + 1)]
        # The object's key frame if this shape exists there; otherwise the shape's largest
        # frame, so shapes born as slivers (entering frame, emerging from an occluder) are
        # fitted where their outline is complete and tracked outward from there.
        if lo <= key <= hi:
            k_idx = key - lo
        else:
            k_idx = max(range(hi - lo + 1), key=lambda i: int(tr.masks[lo + i].sum()))
        rk = [r - lo for r in rekeys if lo <= r <= hi and r - lo != k_idx]
        key_shape = fit_shape(contour_from_mask(sub[k_idx]), fit)

        def sub_flows(a: int, b: int, lo: int = lo) -> np.ndarray:
            return flows(a + lo, b + lo)

        res = track_with_rekeys(key_shape, k_idx, rk, sub, sub_flows, fit, st.track)
        shapes = smooth(res.shapes, skip={0, k_idx, *rk}) if st.smoothing else res.shapes
        kept = reduce_keys(shapes, st.key_tol, keep=rk)
        if raw is not masks:
            sub = [_region_soft(raw[t], tr.masks[t], tr.mode) for t in range(lo, hi + 1)]
        ious = np.array([fit_iou(s, m) for s, m in zip(shapes, sub, strict=True)])
        slide = tangential_slide(shapes[:, :, :2], res.predictions)
        out.append(
            SolvedShape(
                id=f"{obj}_s{k}",
                mode=tr.mode,
                first=lo,
                last=hi,
                point_count=len(key_shape),
                keys={lo + t: shapes[t] for t in kept},
                needs_key=[lo + t for t in res.needs_key],
                metrics={
                    "slide_mean": float(slide.mean()),
                    "slide_p95": float(np.percentile(slide, 95)),
                    "iou_mean": float(ious.mean()),
                    "iou_min": float(ious.min()),
                    "key_density": key_density(len(kept), hi - lo + 1),
                    "topology_churn": 0.0,
                },
            )
        )
        if progress:
            progress(k + 1, len(tracks))
    return out
