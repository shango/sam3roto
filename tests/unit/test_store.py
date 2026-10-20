"""PRD 8: masks.sqlite versioning, job undo, cleanup, RLE, logits; PRF-R09 threshold."""

from pathlib import Path

import numpy as np
import pytest
import zstandard

from sam3roto.store import logits, rle
from sam3roto.store.masks import MaskStore


def _mask(h: int = 30, w: int = 40, x0: int = 5) -> np.ndarray:
    m = np.zeros((h, w), bool)
    m[5:20, x0 : x0 + 10] = True
    return m


def test_rle_roundtrip() -> None:
    m = np.random.default_rng(0).random((37, 53)) > 0.6
    np.testing.assert_array_equal(rle.decode(rle.encode(m), 37, 53), m)


@pytest.fixture
def store(tmp_path: Path):
    s = MaskStore(tmp_path / "masks.sqlite")
    yield s
    s.close()


def test_versions_and_current(store: MaskStore) -> None:
    j1 = store.start_job("prompt")
    assert store.put_frame(1001, {"obj_0001": _mask()}, "prompt", j1) == {"obj_0001": 1}
    j2 = store.start_job("propagate")
    store.put_frame(1001, {"obj_0001": _mask(x0=8)}, "propagate", j2, {"obj_0001": 0.9})
    store.put_frame(1002, {"obj_0001": _mask(x0=9), "obj_0002": _mask()}, "propagate", j2)
    rec = store.get("obj_0001", 1001)
    assert rec is not None and rec.version == 2 and rec.score == pytest.approx(0.9)
    np.testing.assert_array_equal(rec.mask, _mask(x0=8))
    assert store.frames("obj_0001") == [1001, 1002]
    assert store.objects() == ["obj_0001", "obj_0002"]
    assert store.current_versions() == {"obj_0001": {1001: 2, 1002: 1}, "obj_0002": {1002: 1}}


def test_undo_job_restores_previous_version(store: MaskStore) -> None:
    j1 = store.start_job("prompt")
    store.put_frame(1001, {"a": _mask()}, "prompt", j1)
    j2 = store.start_job("propagate")
    store.put_frame(1001, {"a": _mask(x0=8)}, "propagate", j2)
    store.put_frame(1002, {"a": _mask(x0=9)}, "propagate", j2)
    assert store.undo_job(j2) == 2
    rec = store.get("a", 1001)
    assert rec is not None and rec.version == 1
    assert store.get("a", 1002) is None
    assert store.job_status(j2) == "undone"


def test_cleanup_keeps_last_three(store: MaskStore) -> None:
    j = store.start_job("prompt")
    for _ in range(5):
        store.put_frame(1, {"a": _mask()}, "prompt", j)
    assert store.cleanup(keep=3) == 2
    vs = [r[0] for r in store.db.execute("SELECT version FROM masks ORDER BY version")]
    assert vs == [3, 4, 5]


def test_stale_flag(store: MaskStore) -> None:
    j = store.start_job("prompt")
    store.put_frame(1, {"a": _mask()}, "prompt", j)
    store.mark_stale()
    rec = store.get("a", 1)
    assert rec is not None and rec.stale


def test_second_connection_reads_while_open(tmp_path: Path) -> None:
    writer = MaskStore(tmp_path / "m.sqlite")
    reader = MaskStore(tmp_path / "m.sqlite")
    writer.put_frame(1, {"a": _mask()}, "prompt", writer.start_job("prompt"))
    assert reader.get("a", 1) is not None
    writer.close()
    reader.close()


def test_ui_reader_reads_and_never_writes(tmp_path: Path) -> None:
    """PRD 4 and 8: the engine is the only writer; the UI reads through its own read-only
    connection, also after the engine closed the WAL database, and while it writes."""
    import sqlite3

    path = tmp_path / "m.sqlite"
    assert MaskStore.reader(path) is None  # nothing written yet
    writer = MaskStore(path)
    writer.put_frame(1, {"a": _mask()}, "prompt", writer.start_job("prompt"))
    reader = MaskStore.reader(path)
    assert reader is not None and reader.get("a", 1) is not None
    writer.put_frame(2, {"a": _mask()}, "prompt", writer.start_job("prompt"))
    assert reader.frames("a") == [1, 2]
    with pytest.raises(sqlite3.OperationalError):
        reader.mark_stale()
    reader.close()
    writer.close()
    again = MaskStore.reader(path)  # the engine has closed: no -wal or -shm left
    assert again is not None and again.frames("a") == [1, 2]
    again.close()


def test_frame_states_and_frame_masks_use_current_versions(store: MaskStore) -> None:
    """Timeline strips (PRD 11) and overlays read one query each."""
    j = store.start_job("propagate")
    store.put_frame(1, {"a": _mask(), "b": np.zeros((30, 40), bool)}, "propagate", j)
    store.put_frame(2, {"a": _mask(x0=8)}, "propagate", j)
    store.mark_stale()
    store.put_frame(2, {"a": _mask(x0=9)}, "prompt", store.start_job("prompt"))
    states = store.frame_states()
    assert states == {"a": {1: (150, True), 2: (150, False)}, "b": {1: (0, True)}}
    assert store.frame_states(["b"]) == {"b": {1: (0, True)}}
    got = store.frame_masks(2, ["a", "b", "c"])
    assert list(got) == ["a"]
    np.testing.assert_array_equal(got["a"], _mask(x0=9))


def test_bad_source(store: MaskStore) -> None:
    with pytest.raises(ValueError):
        store.put_frame(1, {"a": _mask()}, "magic", "j")


# Logits (PRD 8: float16, zstd) --------------------------------------------------


def test_logits_blob_roundtrip_float16() -> None:
    a = np.random.default_rng(1).normal(0, 4, (288, 288)).astype(np.float32)
    a[0, 0] = 1e6  # beyond float16: clipped, not inf
    b = logits.decode(logits.encode(a))
    assert b.shape == a.shape and b.dtype == np.float32
    assert b[0, 0] == logits.F16_MAX
    np.testing.assert_allclose(b[1:], a[1:], rtol=1e-3, atol=1e-3)


def test_logits_blob_rejects_newer_version() -> None:
    raw = logits._HEADER.pack(logits.MAGIC, logits.VERSION + 1, 1, 1) + b"\x00\x00"
    with pytest.raises(ValueError, match="newer"):
        logits.decode(zstandard.ZstdCompressor().compress(raw))
    with pytest.raises(ValueError, match="not a"):
        logits.decode(zstandard.ZstdCompressor().compress(b"XXXX" + raw[4:]))


def test_put_frame_with_logits(store: MaskStore) -> None:
    lg = np.linspace(-5, 5, 12 * 16, dtype=np.float32).reshape(12, 16)
    j = store.start_job("propagate")
    store.put_frame(1, {"a": _mask(), "b": _mask(x0=9)}, "propagate", j, None, {"a": lg})
    rec = store.get("a", 1, logits=True)
    assert rec is not None and rec.logits is not None
    np.testing.assert_allclose(rec.logits, lg, atol=1e-2)
    plain = store.get("a", 1)
    assert plain is not None and plain.logits is None
    other = store.get("b", 1, logits=True)
    assert other is not None and other.logits is None


def _bilinear_half_pixel(a: np.ndarray, h: int, w: int) -> np.ndarray:
    """Reference for PyTorch F.interpolate(mode='bilinear', align_corners=False)."""

    def coords(n_out: int, n_in: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.clip((np.arange(n_out) + 0.5) * n_in / n_out - 0.5, 0, n_in - 1)
        i0 = np.floor(x).astype(int)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, x - i0

    y0, y1, fy = coords(h, a.shape[0])
    x0, x1, fx = coords(w, a.shape[1])
    top = a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx
    bot = a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx
    return top * (1 - fy[:, None]) + bot * fy[:, None]


def test_upsample_matches_sam_bilinear() -> None:
    """The engine and export reproduce SAM 3.1's own logits-to-mask upsampling."""
    a = np.random.default_rng(2).normal(0, 3, (9, 9)).astype(np.float32)
    up = logits.upsample(a, 36, 64)
    np.testing.assert_allclose(up, _bilinear_half_pixel(a, 36, 64), atol=1e-4)
    np.testing.assert_array_equal(logits.to_mask(a, 36, 64), up > 0)


def test_threshold_and_coverage_agree() -> None:
    """PRF-R09: the coverage 0.5 contour sits on the thresholded mask edge."""
    assert logits.logit(0.5) == 0.0
    a = np.random.default_rng(4).normal(0, 3, (16, 16)).astype(np.float32)
    for thr in (0.3, 0.5, 0.7):
        m = logits.to_mask(a, 50, 80, thr)
        cov = logits.coverage(a, 50, 80, thr)
        np.testing.assert_array_equal(cov > 0.5, m)
        assert cov.dtype == np.float32 and 0.0 <= cov.min() and cov.max() <= 1.0
    assert logits.to_mask(a, 50, 80, 0.3).sum() > logits.to_mask(a, 50, 80, 0.7).sum()
    with pytest.raises(ValueError):
        logits.logit(1.0)
