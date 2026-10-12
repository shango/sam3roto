"""FR-PRJ-01: sequence patterns, frame range, gaps."""

from pathlib import Path

import pytest

from sam3roto.io.sequence import SequenceError, scan, split_pattern


def _touch(folder: Path, frames: list[int]) -> None:
    for f in frames:
        (folder / f"plate.{f:04d}.exr").write_bytes(b"")
    (folder / "plate.notes.txt").write_bytes(b"")


def test_split_pattern() -> None:
    assert split_pattern("d/plate.####.exr") == ("d/plate.", ".exr", 4)
    assert split_pattern("d/plate.%04d.exr") == ("d/plate.", ".exr", 4)
    with pytest.raises(SequenceError):
        split_pattern("d/plate.exr")


@pytest.mark.parametrize("token", ["####", "%04d"])
def test_scan_range(tmp_path: Path, token: str) -> None:
    _touch(tmp_path, list(range(1001, 1011)))
    seq = scan(str(tmp_path / f"plate.{token}.exr"))
    assert (seq.first, seq.last, len(seq.frames)) == (1001, 1010, 10)
    assert seq.path(1005) == tmp_path / "plate.1005.exr"


def test_gaps_refused_unless_held(tmp_path: Path) -> None:
    _touch(tmp_path, [1001, 1002, 1005])
    pattern = str(tmp_path / "plate.####.exr")
    with pytest.raises(SequenceError, match="2 missing frame"):
        scan(pattern)
    seq = scan(pattern, allow_gaps=True)
    assert seq.gaps == [1003, 1004]
    assert seq.resolve(1004, hold_missing=True) == tmp_path / "plate.1002.exr"


def test_no_frames(tmp_path: Path) -> None:
    with pytest.raises(SequenceError, match="no frames"):
        scan(str(tmp_path / "plate.####.exr"))
