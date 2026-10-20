"""FR-PRJ-01, FR-COL-02: creating a project and recomputing its shot-wide exposure."""

from pathlib import Path

import pytest

from sam3roto.io.new_project import create_project, shot_gain


def test_recompute_matches_creation_and_follows_w_and_ev(ui_shot: Path, tmp_path: Path) -> None:
    proj = create_project(str(ui_shot / "plate" / "plate.####.exr"), tmp_path / "a.s3r")
    g = proj.color.gain
    assert g is not None
    assert shot_gain(proj.plate, proj.color.w, proj.color.ev) == g
    assert shot_gain(proj.plate, 0.45, 0.0) == pytest.approx(g / 2)  # w scales the base
    assert shot_gain(proj.plate, 0.9, -1.0) == pytest.approx(g / 2)
