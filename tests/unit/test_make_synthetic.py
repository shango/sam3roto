"""PRD 14: synthetic shot generator ground truth is self-consistent."""

from pathlib import Path

import numpy as np
import pytest
from make_synthetic import MOTIONS, SHAPES, ShotSpec, make_shot, write_shot
from scipy import ndimage

from sam3roto.io.exr import read_rgb
from sam3roto.io.sequence import scan

SMALL = {"frames": 12, "width": 320, "height": 200, "radius": 50.0}


def _edge_distance(mask: np.ndarray) -> np.ndarray:
    """Distance in px from each pixel to the mask boundary."""
    inside = np.asarray(ndimage.distance_transform_edt(mask))
    outside = np.asarray(ndimage.distance_transform_edt(~mask))
    return np.minimum(inside, outside)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("motion", MOTIONS)
def test_points_lie_on_mask_edge(shape: str, motion: str) -> None:
    shot = make_shot(ShotSpec(shape=shape, motion=motion, **SMALL))
    for t in (0, len(shot.masks) - 1):
        d = _edge_distance(shot.masks[t])
        pts, vis = shot.points[t], shot.visible[t]
        px = np.round(pts[vis]).astype(int)
        assert np.all(d[px[:, 1], px[:, 0]] <= 1.5), (shape, motion, t)


def test_rotation_ground_truth() -> None:
    spec = ShotSpec(shape="car", motion="rotate", **SMALL)
    shot = make_shot(spec)
    c = np.array([spec.width / 2, spec.height / 2])
    a = np.deg2rad(5.0)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    np.testing.assert_allclose((shot.points[0] - c) @ rot.T + c, shot.points[5], atol=1e-3)


def test_static_area_constant() -> None:
    shot = make_shot(ShotSpec(motion="static", **SMALL))
    areas = shot.masks.sum(axis=(1, 2))
    assert areas.min() == areas.max() > 0


def test_sam_noise_is_close_but_different() -> None:
    shot = make_shot(ShotSpec(shape="blob", sam_noise=True, **SMALL))
    for gt, noisy in zip(shot.masks, shot.noisy_masks, strict=True):
        iou = (gt & noisy).sum() / (gt | noisy).sum()
        assert 0.9 < iou < 1.0


def test_enter_and_occlusion_visibility() -> None:
    enter = make_shot(ShotSpec(motion="enter", **SMALL))
    assert not enter.visible[0].any() and enter.visible[-1].all()
    occ = make_shot(ShotSpec(motion="occlusion", frames=24, width=320, height=200, radius=50))
    assert (~occ.visible).any(axis=1).sum() >= 3


def test_highlights_and_dark_plates() -> None:
    hot = make_shot(ShotSpec(peak=50.0, **SMALL))
    assert hot.plates.max() > 25.0
    dark = make_shot(ShotSpec(exposure=0.01, **SMALL))
    assert dark.plates.max() < 0.02


def test_write_shot(tmp_path: Path) -> None:
    shot = make_shot(ShotSpec(frames=3, width=64, height=48, radius=15))
    pattern = write_shot(shot, tmp_path)
    seq = scan(str(pattern))
    assert seq.frames == (1001, 1002, 1003)
    rgb = read_rgb(seq.path(1002))
    np.testing.assert_allclose(rgb, shot.plates[1], rtol=2e-3, atol=1e-4)
    gt = np.load(tmp_path / "gt.npz")
    assert gt["points"].shape == (3, 32, 2)
