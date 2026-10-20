"""Stage 4 tracker internals (PRD 9) and spline solve throughput (NFR-05)."""

import os
import tomllib
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage
from spline_bench import Case, run, solve_case

from sam3roto.splines.flow import sample
from sam3roto.splines.track import ECC_MAX_PX, FRAME_PAD, register_silhouette, signed_distance


def _full_signed_distance(soft: np.ndarray) -> np.ndarray:
    """Full-frame reference; beyond the plate is outside the mask (B4: frame-cut outlines)."""
    p = FRAME_PAD
    inside = np.pad(soft >= 0.5, p)
    d_in = np.asarray(ndimage.distance_transform_edt(inside))
    d_out = np.asarray(ndimage.distance_transform_edt(~inside))
    return np.where(inside, 0.5 - d_in, d_out - 0.5)[p:-p, p:-p]


def _disc(h: int, w: int, cx: float, cy: float, r: float) -> np.ndarray:
    yy, xx = np.mgrid[:h, :w]
    return (np.hypot(xx - cx, yy - cy) <= r).astype(np.float32)


@pytest.mark.parametrize(("cx", "cy"), [(300.0, 200.0), (20.0, 15.0)])  # middle, at a corner
def test_cropped_signed_distance_matches_full_frame_near_the_edge(cx: float, cy: float) -> None:
    """FR-SPL-03: the cropped distance field is exact where control points live."""
    mask = _disc(400, 600, cx, cy, 60)
    full = _full_signed_distance(mask)
    gy, gx = np.gradient(full)
    sd = signed_distance(mask)
    ang = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    for radius in (40.0, 57.0, 60.0, 63.0, 80.0):
        pts = np.c_[cx + radius * np.cos(ang), cy + radius * np.sin(ang)]
        pts = pts[(pts >= 1).all(axis=1) & (pts[:, 0] < 598) & (pts[:, 1] < 398)]
        np.testing.assert_allclose(sd.at(pts), sample(full, pts), atol=1e-4)
        g = sd.grad(pts)
        np.testing.assert_allclose(g[:, 0], sample(gx, pts), atol=1e-4)
        np.testing.assert_allclose(g[:, 1], sample(gy, pts), atol=1e-4)
    assert sd.d.size < mask.size / 4  # cropped, not full frame


def test_signed_distance_of_empty_mask_is_positive() -> None:
    sd = signed_distance(np.zeros((50, 80), np.float32))
    assert (sd.at(np.array([[10.0, 10.0], [70.0, 40.0]])) > 0).all()


@pytest.mark.slow
def test_spline_solve_throughput_at_2k() -> None:
    """NFR-05: at least 10 frames/s per 32-point shape at 2K, flow precomputed (shared)."""
    r = run(Case("car", "rotate", True, 24, width=2048, height=1080))
    assert r.points <= 32
    assert r.fps >= 10.0, f"{r.fps:.1f} fps"


@pytest.mark.slow
def test_spline_job_throughput_person_sized_at_uhd() -> None:
    """NFR-05 at UHD (decision 0008 item 8): the whole spline job on a person-sized shape in a
    UHD crop, with threads in the solve, keeps the speed measured on the dev box."""
    gate = tomllib.loads((Path(__file__).parents[1] / "thresholds.toml").read_text())["speed"]
    case = Case("blob", "wobble", True, 24, key=12, width=1800, height=2048)
    fps, shapes = solve_case(case, radius=750, workers=min(8, os.cpu_count() or 1))
    assert len(shapes) == 1 and shapes[0].point_count <= 32
    assert fps >= gate["uhd_person_fps"], f"{fps:.2f} frames/s"


@pytest.mark.parametrize("size", [200, 1400])  # registered at full size, and downscaled
def test_register_silhouette_recovers_an_affine_warp(size: int) -> None:
    """B4 silhouette prior (decision 0008): key-frame mask registered to a moved mask."""
    import cv2

    h, w = size + 200, size + 300
    key = np.zeros((h, w), np.float32)
    pts = np.array([[0.2, 0.1], [0.8, 0.15], [0.95, 0.6], [0.6, 0.95], [0.1, 0.7]]) * size + 100
    cv2.fillPoly(key, [np.round(pts).astype(np.int32)], 1.0)
    ang, s = np.deg2rad(3.0), 1.02
    a = s * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    centre = pts.mean(axis=0)
    t = centre - a @ centre + [12.3 * size / 200, -7.1 * size / 200]
    truth = np.c_[a, t]
    moved = cv2.warpAffine(key, truth, (w, h))
    first = np.eye(2, 3)  # the tracker warm-starts from the previous frame; here: none
    got, iou = register_silhouette(key, moved, first)
    err = np.linalg.norm(pts @ got[:, :2].T + got[:, 2] - (pts @ a.T + t), axis=1)
    assert err.max() < (0.3 if size <= ECC_MAX_PX else 0.8), err
    assert iou > 0.98
