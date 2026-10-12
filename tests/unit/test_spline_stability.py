"""PRD 14 spline stability tests: the most important tests in the repo."""

import tomllib
from functools import cache
from pathlib import Path

import cv2
import numpy as np
import pytest
from make_synthetic import ShotSpec, make_shot
from spline_bench import Case, run

from sam3roto.splines.flow import dense_flow
from sam3roto.splines.pipeline import solve_object
from sam3roto.splines.smooth import interpolate_keys

T = tomllib.loads((Path(__file__).parents[1] / "thresholds.toml").read_text())


@pytest.mark.parametrize("noise", [False, True])
def test_static_slide(noise: bool) -> None:
    r = run(Case("car", "static", noise, 40))
    limit = T["slide"]["static_noise_slide_p95" if noise else "static_slide_p95"]
    assert r.gt_slide_p95 < limit


@pytest.mark.parametrize("shape", ["car", "star", "blob"])
@pytest.mark.parametrize("noise", [False, True])
def test_rotate_slide_against_material_points(shape: str, noise: bool) -> None:
    r = run(Case(shape, "rotate", noise, 40))
    limit = T["slide"]["rotate_noise_slide_p95" if noise else "rotate_slide_p95"]
    assert r.gt_slide_p95 < limit, f"{shape} p95 {r.gt_slide_p95:.2f}"
    assert r.track.shapes.shape[1] == r.points  # no point-count change


@pytest.mark.parametrize("motion", ["static", "translate", "rotate", "scale", "wobble"])
@pytest.mark.parametrize("noise", [False, True])
@pytest.mark.parametrize("shape", ["car", "blob", "star"])
def test_fit_iou(shape: str, motion: str, noise: bool, request: pytest.FixtureRequest) -> None:
    if noise and shape == "star" and motion == "wobble":
        reason = "known gap: thin sharp tips, non-rigid, 2 px jitter (BUILD_PLAN A9 notes)"
        request.applymarker(pytest.mark.xfail(strict=True, reason=reason))
    r = run(Case(shape, motion, noise, 40))
    assert r.iou_mean > T["fit"]["iou_mean"] and r.iou_min > T["fit"]["iou_min"], (
        f"{r.iou_mean:.3f}/{r.iou_min:.3f}"
    )


def _pipeline(motion: str, frames: int = 30):
    shot = make_shot(
        ShotSpec(shape="car", motion=motion, frames=frames, width=480, height=320, radius=70)
    )
    gray = [
        cv2.cvtColor(np.clip(p * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        for p in shot.plates
    ]
    masks = [c.astype(np.float32) for c in shot.coverage]

    @cache
    def flows(a: int, b: int) -> np.ndarray:
        return dense_flow(gray[a], gray[b])

    key = int(np.argmax(shot.visible.all(axis=1)))
    return shot, masks, solve_object("obj_0001", masks, flows, key)


def test_enter_is_a_birth_with_good_fit() -> None:
    _, _, shapes = _pipeline("enter")
    assert shapes[0].first > 0  # born when it appears
    main = max(shapes, key=lambda s: s.last - s.first)
    assert main.last == 29 and main.metrics["iou_mean"] > T["fit"]["iou_mean"], main.metrics


OCCLUSION_GAP = (
    "known gap: an occluder's edge moves with the occluder, not the object, but the flow "
    "prior and inside sampling follow the object. The drift guard flags it (next test)."
)


@pytest.mark.xfail(strict=True, reason=OCCLUSION_GAP)
def test_occlusion_fit_iou() -> None:
    _, _, shapes = _pipeline("occlusion")
    assert all(s.metrics["iou_mean"] > T["fit"]["iou_mean"] for s in shapes)


def test_occlusion_bad_frames_are_flagged() -> None:
    """PRD 9 drift guard: frames the tracker cannot fit are marked "needs key", never silent."""
    from sam3roto.splines.bezier import rasterize

    _, masks, shapes = _pipeline("occlusion")
    assert len(shapes) >= 2  # the split ends a shape and starts others
    rebuilt = {s.id: interpolate_keys(s.keys, s.first, s.last) for s in shapes}
    for t, m in enumerate(masks):
        live = [s for s in shapes if s.first <= t <= s.last]
        union = np.zeros(m.shape, bool)
        for s in live:
            union |= rasterize(rebuilt[s.id][t - s.first], *m.shape) >= 0.5
        target = m >= 0.5
        iou = (union & target).sum() / max((union | target).sum(), 1)
        if iou < 0.80:
            assert any(t in s.needs_key for s in live), (t, round(float(iou), 3))


def test_keys_rebuild_within_key_tol() -> None:
    _, _, shapes = _pipeline("translate", 30)
    s = shapes[0]
    assert s.first == 0 and s.last == 29 and s.metrics["topology_churn"] == 0
    assert 0 in s.keys and 29 in s.keys and len(s.keys) < 30
    assert interpolate_keys(s.keys, s.first, s.last).shape == (30, s.point_count, 6)
