"""B4, decision 0008: spline gates on real SAM 3.1 masks (PRD 14, M5 exit).

Slow (about 2 minutes per object) and only where `plates/` holds the projects, which are
never in git: ELOT0191 (`ELOT0191_b3mix.s3r`) and ELOT0138 (`ELOT0138.s3r`) from B3 and B4.
"""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
T = tomllib.loads((ROOT / "tests" / "thresholds.toml").read_text(encoding="utf-8"))["real"]
# (project, object, last frame or None for the whole shot)
RIGID = [
    ("ELOT0191_b3mix.s3r", "obj_0003", None),  # headrest 3: textureless, moving with the camera
    ("ELOT0138.s3r", "obj_0003", None),  # refrigerator
    ("ELOT0138.s3r", "obj_0004", None),  # microwave, cut by the frame edge
    # Pressure cooker: from the 1212 window restart SAM's mask leaks into the shelf below (an
    # engine problem, decision 0008 item 6), so the gate stops at 1211 until decision 0010
    # (neighbour negatives at click restarts) is built; then it covers the whole shot again.
    ("ELOT0138.s3r", "obj_0006", 1211),
]


@pytest.mark.slow
@pytest.mark.parametrize(("project", "obj", "last"), RIGID)
def test_rigid_objects_on_real_shots(
    project: str, obj: str, last: int | None, tmp_path: Path
) -> None:
    proj = ROOT / "plates" / project
    if not (proj / "masks.sqlite").exists():
        pytest.skip(f"plates/{project} is not on this machine")
    out = tmp_path / obj
    # Whole-object KLT anchors: a rigid object's corners all move together, and a local radius
    # leaves textureless objects (headrest 3) with too few corners to measure every frame.
    cmd = [sys.executable, str(ROOT / "tools" / "spline_real.py"), str(proj), obj]
    cmd += ["--anchor-radius", "0"]
    if last is not None:
        cmd += ["--last", str(last)]
    subprocess.run([*cmd, "--out", str(out)], check=True, cwd=ROOT, capture_output=True)
    shapes = json.loads((out / "report.json").read_text(encoding="utf-8"))["shapes"]
    s = shapes[0]
    assert len(shapes) == 1, [x["id"] for x in shapes]  # no holes or specks on a rigid object
    assert s["needs_key"] <= T["rigid_needs_key"], s
    assert s["iou_mean"] >= T["rigid_iou_mean"] and s["iou_min"] >= T["rigid_iou_min"], s
    assert s["measured"] >= T["rigid_ref_measured"], s
    assert s["ref_slide_p95"] <= T["rigid_ref_slide_p95"], s
