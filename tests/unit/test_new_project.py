"""FR-PRJ-01, FR-COL-02: creating a project and recomputing its shot-wide exposure."""

from pathlib import Path

import pytest

from sam3roto.io.exr import data_size, read_rgb
from sam3roto.io.model_input import compute_gain
from sam3roto.io.new_project import create_project, shot_gain
from sam3roto.io.sequence import scan


def test_recompute_matches_creation_and_follows_w_and_ev(ui_shot: Path, tmp_path: Path) -> None:
    proj = create_project(str(ui_shot / "plate" / "plate.####.exr"), tmp_path / "a.s3r")
    g = proj.color.gain
    assert g is not None
    assert shot_gain(proj.plate, proj.color.w, proj.color.ev) == g
    assert shot_gain(proj.plate, 0.45, 0.0) == pytest.approx(g / 2)  # w scales the base
    assert shot_gain(proj.plate, 0.9, -1.0) == pytest.approx(g / 2)


def test_exposure_reads_frames_in_parallel_with_progress(ui_shot: Path, tmp_path: Path) -> None:
    """Decision 0015 item 1: the sampled frames are read several at a time, with progress,
    and give the same gain to the bit as reading them one at a time."""
    pattern = str(ui_shot / "plate" / "plate.####.exr")
    seen: list[tuple[int, int]] = []
    proj = create_project(pattern, tmp_path / "a.s3r", progress=lambda d, t: seen.append((d, t)))
    seq = scan(pattern)
    frames = [read_rgb(seq.path(f)) for f in range(seq.first, seq.last + 1)]
    assert proj.color.gain == compute_gain(frames)
    assert seen == [(d, len(frames)) for d in range(1, len(frames) + 1)]
    assert shot_gain(proj.plate, 0.9, 0.0, workers=1) == proj.color.gain


def test_data_size_is_what_read_rgb_returns(ui_shot: Path) -> None:
    path = next((ui_shot / "plate").glob("*.exr"))
    h, w = read_rgb(path).shape[:2]
    assert data_size(path) == (w, h)
