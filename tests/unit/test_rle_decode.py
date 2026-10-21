"""Mask RLE decode in numpy (PRD 8 format unchanged; NFR-01).

`rle.decode` must give exactly what pycocotools gives for every compressed COCO RLE string,
and must leave the GIL to the UI thread while overlay workers decode (pycocotools held it
for its whole decode, 4 to 15 ms per 2048x1152 mask)."""

import threading
import time

import numpy as np
import pytest
from pycocotools import mask as cocomask

from sam3roto.store import rle


def _coco(counts: bytes, h: int, w: int) -> np.ndarray:
    return cocomask.decode({"size": [h, w], "counts": counts}).astype(bool)  # type: ignore[arg-type]


def _masks() -> list[np.ndarray]:
    rng = np.random.default_rng(7)
    out = [
        np.zeros((5, 7), bool),
        np.ones((5, 7), bool),  # starts with ones: a zero-length first run
        np.eye(9, dtype=bool),
        np.ones((1, 1), bool),
        np.zeros((1, 1), bool),
        np.ones((1, 40), bool),
        np.zeros((300, 1), bool),
    ]
    big = np.zeros((1152, 2048), bool)  # long runs: counts of several 5-bit groups
    big[100:900, 300:1700] = True
    out.append(big)
    for _ in range(150):
        h, w = (int(v) for v in rng.integers(1, 260, 2))
        out.append(rng.random((h, w)) < rng.random())  # noise: many short runs, negative deltas
        yy, xx = np.mgrid[:h, :w]
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(1, max(h, w))
        out.append((xx - cx) ** 2 + (yy - cy) ** 2 < r * r)
    return out


def test_decode_matches_pycocotools_exactly() -> None:
    for m in _masks():
        counts = rle.encode(m)
        got, want = rle.decode(counts, *m.shape), _coco(counts, *m.shape)
        assert got.dtype == np.bool_ and got.shape == m.shape
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(got, m)
        assert got.flags.f_contiguous == want.flags.f_contiguous  # same layout as before


def test_decode_refuses_counts_that_do_not_fit_the_size() -> None:
    counts = rle.encode(np.ones((4, 4), bool))
    with pytest.raises(ValueError, match="4x5"):
        rle.decode(counts, 4, 5)
    assert rle.decode(b"", 0, 0).shape == (0, 0)


def test_decode_leaves_the_gil_to_the_ui_thread() -> None:
    """NFR-01: three threads decoding 2048x1152 masks barely delay a 1 ms sleep on this
    thread (each wake-up has to take the GIL back)."""
    m = np.zeros((1152, 2048), bool)
    m[200:950, 400:1500] = True
    m[500:600, ::7] = False  # some texture: several hundred runs
    counts = rle.encode(m)
    stop = threading.Event()

    def work() -> None:
        while not stop.is_set():
            rle.decode(counts, 1152, 2048)

    threads = [threading.Thread(target=work, daemon=True) for _ in range(3)]
    for t in threads:
        t.start()
    waits = []
    try:
        time.sleep(0.1)
        end = time.perf_counter() + 1.0
        while time.perf_counter() < end:
            t0 = time.perf_counter()
            time.sleep(0.001)
            waits.append(time.perf_counter() - t0)
    finally:
        stop.set()
        for t in threads:
            t.join()
    assert np.percentile(waits, 99) < 0.004, np.percentile(waits, 99)  # pycocotools: ~0.007
