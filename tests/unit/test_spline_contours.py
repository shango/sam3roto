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


def _warp_reference(mask: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """`contours._warp` as first written: median over a (K, 2) gather."""
    import cv2

    if not mask.any():
        return mask
    dx, dy = np.median(flow[mask], axis=0)
    m = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    h, w = mask.shape
    return cv2.warpAffine(mask.astype(np.uint8), m, (w, h), flags=cv2.INTER_NEAREST).astype(bool)


def test_warp_matches_reference() -> None:
    """NFR-05: the faster per-channel median moves regions exactly as before (odd and even
    pixel counts, ties, moves off the frame)."""
    from sam3roto.splines.contours import _warp

    rng = np.random.default_rng(3)
    for k in range(12):
        mask = np.zeros((100, 160), bool)
        mask[20 : 41 + k, 30 : 70 + 3 * k] = True
        move = np.array([13.3 * k - 60.0, 30.0 - 9.1 * k])
        flow = (rng.normal(0.0, 4.0 + 10 * (k % 3), (100, 160, 2)) + move).astype(np.float32)
        if k % 4 == 0:  # many equal values around the median
            flow = np.round(flow)
        got, ref = _warp(mask, flow), _warp_reference(mask, flow)
        assert got.dtype == bool
        np.testing.assert_array_equal(got, ref)
