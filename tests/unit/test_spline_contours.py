"""PRD 9 stage 2: contour tracks (components, holes, births, deaths)."""

import numpy as np

from sam3roto.splines.contours import regions, track_regions


def _frame(boxes: list[tuple[int, int, int, int]], holes=()) -> np.ndarray:
    m = np.zeros((100, 160), np.float32)
    for x0, y0, x1, y1 in boxes:
        m[y0:y1, x0:x1] = 1.0
    for x0, y0, x1, y1 in holes:
        m[y0:y1, x0:x1] = 0.0
    return m


def _zero_flow(a: int, b: int) -> np.ndarray:
    return np.zeros((100, 160, 2), np.float32)


def test_regions_components_and_holes() -> None:
    m = _frame([(10, 10, 60, 60), (100, 20, 140, 50)], holes=[(25, 25, 40, 40)])
    r = regions(m)
    assert sorted((x.mode, int(x.mask.sum())) for x in r) == [
        ("add", 1200),
        ("add", 2275),
        ("subtract", 225),
    ]


def test_hole_touching_edge_is_not_a_hole() -> None:
    m = _frame([(0, 0, 160, 100)], holes=[(0, 40, 20, 60)])
    assert [x.mode for x in regions(m)] == ["add"]


def test_split_birth_and_death() -> None:
    whole = _frame([(20, 20, 120, 60)])
    split = _frame([(20, 20, 70, 60), (85, 20, 120, 60)])  # occluder splits the object
    masks = [whole, whole, split, split, whole, np.zeros_like(whole)]
    tracks = track_regions(masks, _zero_flow)
    spans = sorted((t.first, t.last) for t in tracks)
    # The split ends the shape (each piece has IoU <= 0.5 with the whole); both pieces are
    # born, and the re-merged whole is born again.
    assert spans == [(0, 1), (2, 3), (2, 3), (4, 4)]
    assert all(t.mode == "add" for t in tracks)


def test_moving_region_matched_with_flow() -> None:
    masks = [_frame([(10 + 30 * t, 20, 40 + 30 * t, 50)]) for t in range(4)]

    def flow(a: int, b: int) -> np.ndarray:
        f = np.zeros((100, 160, 2), np.float32)
        f[..., 0] = 30.0 * (b - a)
        return f

    assert [(t.first, t.last) for t in track_regions(masks, flow)] == [(0, 3)]
    # Without flow the 30 px jump breaks the match (IoU 0).
    assert len(track_regions(masks, _zero_flow)) == 4
