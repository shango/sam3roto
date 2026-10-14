"""PRD 9 stage 1 step 4: flow-compensated temporal smoothing of soft masks, and handle carry
in stage 4 step 5 (FR-SPL-01, decision 0008 approval 2)."""

from functools import cache

import cv2
import numpy as np
from make_synthetic import ShotSpec, make_shot
from scipy import ndimage

from sam3roto.splines.cleanup import cleanup
from sam3roto.splines.pipeline import SplineJobSettings, solve_object
from sam3roto.splines.temporal import temporal_smooth
from sam3roto.splines.track import TrackSettings

SIZE = 160


def _disk(cx: float, cy: float, wobble: np.ndarray | None = None, r: float = 40.0) -> np.ndarray:
    """Soft disk with a 1 px linear edge; `wobble` adds (K, 2) cosine, sine terms to the
    radius as SAM-like low-frequency edge flicker."""
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)
    dx, dy = x - cx, y - cy
    rad = np.full_like(dx, r)
    if wobble is not None:
        th = np.arctan2(dy, dx)
        for k, (a, b) in enumerate(wobble, start=1):
            rad += a * np.cos(k * th) + b * np.sin(k * th)
    return np.clip(0.5 + rad - np.hypot(dx, dy), 0.0, 1.0).astype(np.float32)


def _edge_radius(m: np.ndarray, rays: int = 64) -> np.ndarray:
    """Where the 0.5 level crosses each of `rays` rays from the centre (80, 80), in px."""
    th = np.linspace(0, 2 * np.pi, rays, endpoint=False)
    r = np.arange(30.0, 50.0, 0.02)
    xs = 80.0 + np.cos(th)[:, None] * r[None]
    ys = 80.0 + np.sin(th)[:, None] * r[None]
    v = ndimage.map_coordinates(m, [ys.ravel(), xs.ravel()], order=1).reshape(rays, -1)
    return r[np.argmax(v < 0.5, axis=1)]


def _still(a: int, b: int) -> np.ndarray:
    return np.zeros((SIZE, SIZE, 2), np.float32)


def _centroid(m: np.ndarray) -> np.ndarray:
    y, x = np.mgrid[0 : m.shape[0], 0 : m.shape[1]]
    return np.array([(x * m).sum(), (y * m).sum()]) / m.sum()


def test_radius_zero_leaves_masks_unchanged() -> None:
    masks = [_disk(80.0, 80.0, np.full((3, 2), 0.2 * t)) for t in range(4)]
    for a, b in zip(temporal_smooth(masks, _still, 0), masks, strict=True):
        np.testing.assert_array_equal(a, b)


def test_edge_flicker_on_a_static_object_averages_out() -> None:
    rng = np.random.default_rng(0)
    masks = [_disk(80.0, 80.0, rng.normal(0, 0.25, (6, 2))) for _ in range(30)]
    out = temporal_smooth(masks, _still, 2)
    raw = np.array([_edge_radius(m) for m in masks[2:-2]])
    smooth = np.array([_edge_radius(m) for m in out[2:-2]])
    # Edge position spread over time, per ray: a tent over 5 frames keeps about half.
    assert smooth.std(axis=0).mean() < 0.6 * raw.std(axis=0).mean()
    # No bias: on average over time the edge stays where SAM's edges were.
    assert np.abs(smooth.mean(axis=0) - raw.mean(axis=0)).max() < 0.1


def test_motion_is_followed_without_lag() -> None:
    v = np.array([1.5, -0.75], np.float32)  # px per frame
    masks = [_disk(50.0 + v[0] * t, 100.0 + v[1] * t) for t in range(12)]

    def flows(a: int, b: int) -> np.ndarray:
        return np.broadcast_to((b - a) * v, (SIZE, SIZE, 2)).astype(np.float32)

    out = temporal_smooth(masks, flows, 3)
    for t in (0, 5, 11):  # both cut ends and the middle
        assert np.abs(_centroid(out[t]) - _centroid(masks[t])).max() < 0.02
        assert np.abs(out[t] - masks[t]).mean() < 0.002


def test_window_is_cut_and_renormalised_at_the_ends() -> None:
    ones = [np.ones((SIZE, SIZE), np.float32) for _ in range(5)]
    for m in temporal_smooth(ones, _still, 3):
        np.testing.assert_allclose(m, 1.0, atol=1e-6)


@cache
def _noisy_car(motion: str) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """SAM-like noisy masks of a synthetic car, its exact flow and ground-truth outline."""
    spec = ShotSpec(
        shape="car", motion=motion, frames=30, width=480, height=320, radius=70, sam_noise=True
    )
    shot = make_shot(spec)
    masks = [cleanup(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0)) for m in shot.noisy_masks]
    return masks, shot.outline, shot.points


def _solve(motion: str, radius: int, carry: float):
    masks, _, pts = _noisy_car(motion)
    h, w = masks[0].shape
    # Ground-truth flow from the material points' similarity motion between frames.
    flows: dict[tuple[int, int], np.ndarray] = {}

    def flow(a: int, b: int) -> np.ndarray:
        if (a, b) not in flows:
            m, _ = cv2.estimateAffinePartial2D(pts[a], pts[b])
            ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
            fx = m[0, 0] * xs + m[0, 1] * ys + m[0, 2] - xs
            fy = m[1, 0] * xs + m[1, 1] * ys + m[1, 2] - ys
            flows[(a, b)] = np.stack([fx, fy], axis=-1).astype(np.float32)
        return flows[(a, b)]

    st = SplineJobSettings(temporal_radius=radius, track=TrackSettings(handle_carry_px=carry))
    (shape,) = solve_object("obj_0001", masks, flow, 15, (), st)
    return shape


def test_smoothing_and_handle_carry_cut_keys_and_keep_the_fit() -> None:
    for motion in ("static", "translate"):
        base = _solve(motion, 0, 0.0)
        both = _solve(motion, 2, 0.25)
        assert len(both.keys) < 0.8 * len(base.keys), (motion, len(base.keys), len(both.keys))
        # Fit IoU is measured against the unsmoothed masks.
        assert both.metrics["iou_mean"] >= base.metrics["iou_mean"] - 0.005, motion
        assert both.metrics["iou_min"] > 0.93, motion


def test_handle_carry_keeps_smooth_anchors_g1() -> None:
    shape = _solve("translate", 2, 0.25)

    def cosines(k: np.ndarray) -> np.ndarray:
        v_in, v_out = k[:, 2:4] - k[:, :2], k[:, 4:6] - k[:, :2]
        return -np.einsum("ij,ij->i", v_in, v_out) / (
            np.linalg.norm(v_in, axis=1) * np.linalg.norm(v_out, axis=1) + 1e-12
        )

    # Smooth anchors are taken from the first frame, which key reduction always keeps (the
    # topology key frame itself may be reduced away, PRD 9 stage 6). Every anchor smooth there
    # keeps collinear handles on every kept key (corners may be anything).
    smooth = cosines(shape.keys[min(shape.keys)]) > 0.995
    assert smooth.sum() >= 4
    for k in shape.keys.values():
        assert (cosines(k)[smooth] > 0.99).all()
