"""Spline stability bench on synthetic shots (PRD 9 metrics, PRD 14 stability tests).

uv run python tools/spline_bench.py            # all motions, clean and SAM-like noise
"""

import argparse
import time
from dataclasses import dataclass
from functools import cache

import cv2
import numpy as np
from make_synthetic import MOTIONS, ShotSpec, make_shot

from sam3roto.io.model_input import compute_gain, to_model_uint8
from sam3roto.splines.cleanup import cleanup
from sam3roto.splines.fit import FitSettings, contour_from_mask, fit_shape
from sam3roto.splines.flow import dense_flow
from sam3roto.splines.metrics import fit_iou, slide_vs_ground_truth, tangential_slide
from sam3roto.splines.pipeline import SolvedShape, SplineJobSettings, solve_object
from sam3roto.splines.track import TrackResult, TrackSettings, track


@dataclass
class Case:
    shape: str
    motion: str
    noise: bool
    frames: int = 40
    key: int = 0
    seed: int = 0
    width: int = 480
    height: int = 320


@dataclass
class Result:
    case: Case
    points: int
    gt_slide_p95: float
    gt_slide_mean: float
    flow_slide_p95: float
    iou_mean: float
    iou_min: float
    needs_key: int
    fps: float
    track: TrackResult


def run(case: Case, settings: TrackSettings | None = None) -> Result:
    spec = ShotSpec(
        shape=case.shape,
        motion=case.motion,
        frames=case.frames,
        width=case.width,
        height=case.height,
        radius=70 * case.height / 320,
        sam_noise=case.noise,
        seed=case.seed,
    )
    shot = make_shot(spec)
    gain = compute_gain(list(shot.plates[:: max(1, case.frames // 24)]))
    gray = [cv2.cvtColor(to_model_uint8(p, gain, 0.8), cv2.COLOR_RGB2GRAY) for p in shot.plates]
    src = shot.noisy_masks if case.noise else shot.coverage
    masks = [
        cleanup(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0))
        if case.noise
        else m.astype(np.float32)
        for m in src
    ]

    @cache
    def flows(a: int, b: int) -> np.ndarray:
        return dense_flow(gray[a], gray[b])

    key = case.key if shot.visible[case.key].all() else int(np.argmax(shot.visible.all(axis=1)))
    case.key = key
    key_shape = fit_shape(contour_from_mask(masks[key]), FitSettings())
    # Flow is per shot, shared by all shapes and cached on disk (PRD 8), so NFR-05 times the
    # solve alone.
    for t in range(key, case.frames - 1):
        flows(t, t + 1)
    for t in range(key, 0, -1):
        flows(t, t - 1)
    t0 = time.perf_counter()
    tr = track(key_shape, key, masks, flows, settings)
    dt = time.perf_counter() - t0
    pts = tr.shapes[:, :, :2]
    vis = shot.visible.all(axis=1)  # frames where the whole outline is unoccluded
    gt = slide_vs_ground_truth(pts, shot.outline, case.key)[vis]
    fl = tangential_slide(pts, tr.predictions)
    ious = np.array([fit_iou(s, m) for s, m in zip(tr.shapes, masks, strict=True)])
    return Result(
        case,
        len(key_shape),
        float(np.percentile(gt, 95)),
        float(gt.mean()),
        float(np.percentile(fl, 95)),
        float(ious.mean()),
        float(ious.min()),
        len(tr.needs_key),
        (case.frames - 1) / dt,
        tr,
    )


UHD_AREA = 3840 * 2160


def solve_case(
    case: Case,
    radius: float | None = None,
    settings: SplineJobSettings | None = None,
    workers: int = 1,
) -> tuple[float, list[SolvedShape]]:
    """NFR-05 for the whole spline job (`solve_object`: smoothing, region tracks, fit, track,
    smoothing, key reduction, metrics) on one shot treated as a crop of a UHD plate, flow
    precomputed for every neighbouring pair (shared per shot, PRD 8), on `workers` threads.
    Returns frames/s and the solved shapes."""
    spec = ShotSpec(
        shape=case.shape,
        motion=case.motion,
        frames=case.frames,
        width=case.width,
        height=case.height,
        radius=radius if radius is not None else 70 * case.height / 320,
        sam_noise=case.noise,
        seed=case.seed,
    )
    shot = make_shot(spec)
    gain = compute_gain(list(shot.plates[:: max(1, case.frames // 24)]))
    gray = [cv2.cvtColor(to_model_uint8(p, gain, 0.8), cv2.COLOR_RGB2GRAY) for p in shot.plates]
    src = shot.noisy_masks if case.noise else shot.coverage
    masks = [cleanup(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0)) for m in src]
    pairs = {(t, t + s): None for t in range(case.frames) for s in (1, -1)}
    flow = {(a, b): dense_flow(gray[a], gray[b]) for a, b in pairs if 0 <= b < case.frames}
    t0 = time.perf_counter()
    shapes = solve_object(
        "bench",
        masks,
        lambda a, b: flow[a, b],
        case.key,
        settings=settings,
        frame_area=UHD_AREA,
        workers=workers,
    )
    return (case.frames - 1) / (time.perf_counter() - t0), shapes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="car")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--size", default="480x320", help="WxH, e.g. 2048x1080 for NFR-05")
    a = ap.parse_args()
    width, height = (int(v) for v in a.size.split("x"))
    print(
        f"{'motion':10} {'noise':5} {'N':>3} {'gt95':>6} {'gtmean':>6} {'flow95':>6} "
        f"{'iou':>6} {'ioumin':>6} {'flag':>4} {'fps':>5}"
    )
    for motion in MOTIONS:
        for noise in (False, True):
            r = run(Case(a.shape, motion, noise, a.frames, width=width, height=height))
            print(
                f"{motion:10} {noise!s:5} {r.points:3d} {r.gt_slide_p95:6.2f} "
                f"{r.gt_slide_mean:6.2f} {r.flow_slide_p95:6.2f} {r.iou_mean:6.3f} "
                f"{r.iou_min:6.3f} {r.needs_key:4d} {r.fps:5.1f}"
            )


if __name__ == "__main__":
    main()
