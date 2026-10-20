"""PRD 7 chunking, decision 0006 item 2: window restarts seed SAM 3.1 with interior clicks;
decision 0010 item 1: neighbouring objects give negative clicks; decision 0012 item 3: a
correction starts from those clicks and the artist's negatives drop the ones they contradict."""

import itertools

import cv2
import numpy as np

from sam3roto.engine.seeding import (
    MAIN_CLICKS,
    correction_click,
    interior_radii,
    keep_seed_clicks,
    match_detections,
    neighbour_clicks,
    seed_points,
)


def _inside(mask: np.ndarray, pts: list[tuple[float, float]]) -> bool:
    return all(mask[int(y), int(x)] for x, y in pts)


def test_empty_mask_gives_no_clicks() -> None:
    assert seed_points(np.zeros((50, 80), bool)) == []


def test_disc_gets_spread_interior_clicks() -> None:
    m = np.zeros((200, 300), np.uint8)
    cv2.ellipse(m, (150, 100), (120, 60), 0, 0, 360, 1, -1)
    pts = seed_points(m.astype(bool))
    assert 1 <= len(pts) <= MAIN_CLICKS
    assert _inside(m.astype(bool), pts)
    # The first click is on the most interior ridge (the major axis); the others keep
    # their distance.
    assert abs(pts[0][1] - 100) <= 2 and abs(pts[0][0] - 150) <= 60
    for a, b in itertools.pairwise(pts):
        assert np.hypot(a[0] - b[0], a[1] - b[1]) > 30


def test_occluder_split_object_gets_a_click_per_piece() -> None:
    """An occluder cuts the object in two: both pieces must be seeded."""
    m = np.zeros((200, 400), bool)
    m[50:150, 40:360] = True
    m[:, 170:200] = False  # occluder
    pts = seed_points(m)
    left = [p for p in pts if p[0] < 170]
    right = [p for p in pts if p[0] >= 200]
    assert left and right
    assert len(pts) <= MAIN_CLICKS + 1
    assert _inside(m, pts)


def test_specks_and_slivers_are_not_seeded() -> None:
    m = np.zeros((200, 300), bool)
    m[40:160, 40:200] = True
    m[10:13, 250:253] = True  # 9 px speck, under 1% of the main piece
    m[100, 220:290] = True  # 1 px thick line: no usable interior
    pts = seed_points(m)
    assert all(40 <= x < 200 and 40 <= y < 160 for x, y in pts)


def test_thin_object_still_gets_one_click() -> None:
    m = np.zeros((100, 100), bool)
    m[50, 10:90] = True
    pts = seed_points(m)
    assert len(pts) == 1 and _inside(m, pts)


def test_deterministic() -> None:
    rng = np.random.default_rng(3)
    m = cv2.GaussianBlur(rng.random((240, 320)).astype(np.float32), (0, 0), 12) > 0.5
    assert seed_points(m) == seed_points(m.copy())


def test_correction_click_targets_largest_error() -> None:
    target = np.zeros((100, 200), bool)
    target[20:80, 20:80] = True
    got = target.copy()
    got[20:80, 100:180] = True  # SAM grabbed a neighbour: negative click there
    (x, y), label = correction_click(target, got)  # type: ignore[misc]
    assert label == 0 and 100 <= x < 180 and 20 <= y < 80
    got = target.copy()
    got[30:70, 30:70] = False  # SAM missed the middle: positive click there
    (x, y), label = correction_click(target, got)  # type: ignore[misc]
    assert label == 1 and 30 <= x < 70 and 30 <= y < 70


def test_correction_click_ignores_edge_slivers() -> None:
    target = np.zeros((100, 100), bool)
    target[20:80, 20:80] = True
    got = np.zeros_like(target)
    got[21:81, 20:80] = True  # one pixel shift: only slivers
    assert correction_click(target, got) is None


def test_match_detections_best_pairs_once() -> None:
    """Decision 0007: a text window restart relabels detections by mask IoU >= 0.5."""
    a = np.zeros((50, 100), bool)
    a[10:40, 5:35] = True
    b = np.zeros_like(a)
    b[10:40, 60:90] = True
    near_a = np.roll(a, 2, axis=1)
    dets = {7: b, 3: near_a, 9: np.roll(b, 40, axis=0)}  # 9 is elsewhere
    assert match_detections({"obj_a": a, "obj_b": b}, dets) == {"obj_a": 3, "obj_b": 7}
    # A detection serves one object; a carried object with no overlap gets none.
    assert match_detections({"x": a, "y": a.copy()}, {1: a}) in ({"x": 1}, {"y": 1})
    assert match_detections({"x": a}, {1: b}) == {}


def _block_on_island() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A block resting on an island (they touch), and a far-away object."""
    block = np.zeros((200, 300), bool)
    block[60:100, 120:180] = True
    island = np.zeros_like(block)
    island[100:180, 40:260] = True
    far = np.zeros_like(block)
    far[10:40, 10:40] = True
    return block, island, far


def test_neighbour_clicks_one_inside_each_touching_neighbour() -> None:
    """Decision 0010 item 1: one negative click at the most interior point of each
    neighbour within the margin; neighbours further away give none."""
    block, island, far = _block_on_island()
    pts = neighbour_clicks(block, [island, far], margin_px=10)
    assert len(pts) == 1 and _inside(island, pts)
    _, y = pts[0]
    assert abs(y - 140) <= 2  # the island's most interior row
    # A larger margin reaches the far object too; the order follows `neighbours`.
    pts = neighbour_clicks(block, [island, far], margin_px=200)
    assert len(pts) == 2 and _inside(island, pts[:1]) and _inside(far, pts[1:])


def test_neighbour_clicks_skip_overlap_and_slivers() -> None:
    """Only the neighbour's own pixels count: a mask that overlaps the object is clicked
    outside it, and a neighbour with no usable interior outside the object gives none."""
    block, island, _ = _block_on_island()
    overlapping = np.zeros_like(block)
    overlapping[60:100, 150:240] = True  # shares 150:180 with the block
    pts = neighbour_clicks(block, [overlapping], margin_px=5)
    assert len(pts) == 1 and pts[0][0] >= 180 and _inside(overlapping, pts)
    inside = block.copy()  # entirely covered by the object
    sliver = np.zeros_like(block)
    sliver[100, 120:180] = True  # 1 px line touching the block
    assert neighbour_clicks(block, [inside, sliver], margin_px=5) == []
    assert neighbour_clicks(np.zeros_like(block), [island], margin_px=5) == []


def test_correction_inside_a_neighbour_is_negative() -> None:
    """Decision 0010 item 1: a correction that lands inside a neighbour's mask is negative,
    even where the stored masks overlap and SAM's answer lacks it."""
    target = np.zeros((100, 200), bool)
    target[20:80, 20:120] = True
    got = target.copy()
    got[20:80, 60:120] = False  # SAM lost the right half
    (x, y), label = correction_click(target, got)  # type: ignore[misc]
    assert label == 1 and 60 <= x < 120
    neighbour = np.zeros_like(target)
    neighbour[20:80, 60:180] = True  # the right half is also the neighbour's
    (x, y), label = correction_click(target, got, avoid=neighbour)  # type: ignore[misc]
    assert label == 0 and neighbour[int(y), int(x)]


def test_artist_negatives_drop_the_seed_clicks_they_contradict() -> None:
    """A leaked piece seeded with its own positive click: the artist's negative anywhere in
    that piece's inscribed circle drops it; the body's clicks and negatives stay."""
    m = np.zeros((100, 200), np.uint8)
    cv2.circle(m, (60, 50), 30, 1, -1)  # the object
    cv2.rectangle(m, (150, 35), (179, 64), 1, -1)  # a leak, 30 px square
    seed = seed_points(m.astype(bool))
    radii = interior_radii(m.astype(bool), seed)
    leak = [p for p in seed if p[0] > 140]
    assert len(leak) == 1 and radii[seed.index(leak[0])] >= 14
    labels = [1] * len(seed)
    seed_neg = [(5.0, 5.0)]  # a neighbour negative, never dropped
    pts, labs = keep_seed_clicks(
        [*seed, *seed_neg], [*labels, 0], [*radii, 0.0], [(158.0, 44.0)], [0]
    )
    assert leak[0] not in pts and (5.0, 5.0) in pts and labs[-1] == 0
    assert len(pts) == len(seed)  # only the leak's click went
    # A positive artist click, or a negative outside every circle, drops nothing.
    assert keep_seed_clicks(seed, labels, radii, [(158.0, 44.0)], [1])[0] == seed
    assert keep_seed_clicks(seed, labels, radii, [(120.0, 90.0)], [0])[0] == seed
    assert interior_radii(m.astype(bool), [(0.0, 0.0)]) == [0.0]
