"""Spline job on cropped masks and on objects cut by the frame edge (FR-SPL-01, PRD 9
stages 1 to 4)."""

import numpy as np

from sam3roto.splines.fit import contour_from_mask
from sam3roto.splines.pipeline import solve_object
from sam3roto.splines.track import signed_distance


def _masks(frames: int = 3) -> list[np.ndarray]:
    m = np.zeros((200, 200), np.float32)
    m[40:140, 40:140] = 1.0  # the object
    m[170:180, 170:180] = 1.0  # a 100 px speck
    return [m.copy() for _ in range(frames)]


def _still(a: int, b: int) -> np.ndarray:
    return np.zeros((200, 200, 2), np.float32)


def test_min_area_defaults_to_the_mask_area() -> None:
    shapes = solve_object("obj_0001", _masks(), _still, 1)
    assert len(shapes) == 2  # 0.02% of 200x200 is under 100 px: the speck is a shape


def _cut_by_frame_edge(frames: int = 6) -> list[np.ndarray]:
    m = np.zeros((200, 200), np.float32)
    m[60:140, :90] = 1.0  # an object cut by the left edge of the plate
    return [m.copy() for _ in range(frames)]


def test_frame_edge_is_an_edge_of_the_distance_field() -> None:
    # B4: contour_from_mask runs an outline cut by the frame along x = -0.5; the distance
    # field must agree, or those points read as deep inside the mask.
    m = _cut_by_frame_edge(1)[0]
    contour = contour_from_mask(m)
    on_border = contour[contour[:, 0] < 0]
    assert len(on_border) > 50
    assert np.abs(signed_distance(m).at(contour)).max() < 0.6


def test_object_cut_by_frame_edge_needs_no_key() -> None:
    shapes = solve_object("obj_0001", _cut_by_frame_edge(), _still, 2)
    assert len(shapes) == 1
    assert shapes[0].needs_key == []
    assert shapes[0].metrics["iou_min"] > 0.98


def test_frame_area_sets_min_area_for_crops() -> None:
    # A 200x200 crop of a UHD plate: 0.02% of the plate is 1659 px, so the speck goes.
    shapes = solve_object("obj_0001", _masks(), _still, 1, frame_area=3840 * 2160)
    assert len(shapes) == 1
    assert shapes[0].point_count >= 4
