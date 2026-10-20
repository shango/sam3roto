"""NFR-05: threads inside one spline solve never change its result (NFR-09)."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from sam3roto.splines.parallel import Ahead, pmap
from sam3roto.splines.pipeline import solve_object


def _ring_shot(frames: int = 12) -> tuple[list[np.ndarray], np.ndarray]:
    """A ring (outline plus hole) moving right and down, soft edges, slight wobble."""
    masks = []
    for t in range(frames):
        m = np.zeros((160, 240), np.float32)
        c = (70 + 3.0 * t, 75 + 1.5 * t)
        cv2.ellipse(
            m,
            (round(c[0] * 16), round(c[1] * 16)),
            (50 * 16, 40 * 16 + 8 * t),
            0,
            0,
            360,
            1.0,
            -1,
            cv2.LINE_8,
            4,
        )
        cv2.circle(m, (round(c[0] * 16), round(c[1] * 16)), 15 * 16, 0.0, -1, cv2.LINE_8, 4)
        masks.append(cv2.GaussianBlur(m, (0, 0), 1.0))
    move = np.zeros((160, 240, 2), np.float32)
    move[..., 0], move[..., 1] = 3.0, 1.5
    return masks, move


def test_workers_do_not_change_the_solve() -> None:
    masks, move = _ring_shot()

    def flows(a: int, b: int) -> np.ndarray:
        return move * (b - a)

    one = solve_object("obj_0001", masks, flows, 5, rekeys=(9,))
    four = solve_object("obj_0001", masks, flows, 5, rekeys=(9,), workers=4)
    assert [s.mode for s in one] == ["add", "subtract"]
    assert len(one) == len(four)
    for a, b in zip(one, four, strict=True):
        assert (a.id, a.mode, a.first, a.last, a.needs_key) == (
            b.id,
            b.mode,
            b.first,
            b.last,
            b.needs_key,
        )
        assert a.keys.keys() == b.keys.keys()
        for f in a.keys:
            np.testing.assert_array_equal(a.keys[f], b.keys[f])
        assert a.metrics == b.metrics


def test_pmap_keeps_order() -> None:
    with ThreadPoolExecutor(4) as pool:
        assert pmap(pool, lambda x: x * x, range(50)) == [x * x for x in range(50)]
    assert pmap(None, str, [1, 2]) == ["1", "2"]


def test_ahead_yields_in_order_and_hands_on_errors() -> None:
    def items(fail: bool):
        for i in range(20):
            if fail and i == 7:
                raise ValueError("producer failed")
            yield i

    with ThreadPoolExecutor(2) as pool:
        assert list(Ahead(pool, items(False))) == list(range(20))
        got = []
        with pytest.raises(ValueError, match="producer failed"):
            for x in Ahead(pool, items(True)):
                got.append(x)
        assert got == list(range(7))
    assert list(Ahead(None, items(False))) == list(range(20))
