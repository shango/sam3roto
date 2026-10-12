"""PRD 8: masks.sqlite versioning, job undo, cleanup, RLE."""

from pathlib import Path

import numpy as np
import pytest

from sam3roto.store import rle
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


def test_bad_source(store: MaskStore) -> None:
    with pytest.raises(ValueError):
        store.put_frame(1, {"a": _mask()}, "magic", "j")
