"""Nuke round trip (PRD 14, M6 exit, decision 0011): load the exported `.nk` in `nuke -t`,
render each object's Clamp and the Merge, and compare with the app's own raster of the `.rbj`
shapes: IoU at least 0.99, no alpha outside 0..1.

Needs a Nuke 15+ license: `NUKE_EXE` is the Nuke executable (for example
`C:/Program Files/Nuke15.1v3/Nuke15.1.exe`), optional `NUKE_FLAGS` (for example `--nc`).
Run with `uv run pytest -m nuke tests/hosts`.

Covers what the CPU tests cannot: the y flip (an L-shaped object), tangent sides, a hole
that opens mid-shot (`minus` plus lifetime), linear in-betweens (keys three frames apart).
"""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import OpenImageIO as oiio
import pytest
from roundtrip_shot import IOU_MIN, SHOT, H, W, check_frames, expected, export_roundtrip_shot, iou

pytestmark = pytest.mark.nuke

NUKE_SCRIPT = r"""
import sys
import nuke

nk, out, frames = sys.argv[1], sys.argv[2], [int(f) for f in sys.argv[3].split(",")]
nuke.nodePaste(nk)
targets = [n for n in nuke.allNodes() if n.Class() in ("Clamp", "Merge2")]
for node in targets:
    w = nuke.nodes.Write(file=out + "/" + node.name() + ".####.exr", file_type="exr")
    w["channels"].setValue("alpha")
    w["datatype"].setValue("32 bit float")
    w.setInput(0, node)
    for f in frames:
        nuke.execute(w, f, f)
"""


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    return export_roundtrip_shot(tmp_path_factory)


def _read(path: Path) -> np.ndarray:
    buf = oiio.ImageBuf(str(path))
    roi = oiio.ROI(0, W, 0, H, 0, 1, 0, buf.nchannels)  # display window; zero outside data
    px = buf.get_pixels(oiio.FLOAT, roi)
    assert px is not None, buf.geterror()
    names = list(buf.spec().channelnames)
    return px[..., names.index("A")] if "A" in names else px[..., -1]


def test_nk_renders_like_the_app(exported: tuple[Path, dict], tmp_path: Path) -> None:
    exe = os.environ.get("NUKE_EXE")
    if not exe:
        pytest.skip("set NUKE_EXE to a Nuke 15+ executable")
    out, doc = exported
    frames = check_frames(doc)
    script = tmp_path / "render.py"
    script.write_text(NUKE_SCRIPT, encoding="utf-8")
    flags = shlex.split(os.environ.get("NUKE_FLAGS", ""))
    cmd = [
        exe,
        *flags,
        "-t",
        str(script),
        str(out / f"{SHOT}.nk"),
        str(tmp_path),
        ",".join(map(str, frames)),
    ]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    for f in frames:
        want = expected(doc, f)
        for name, cov in want.items():
            got = _read(tmp_path / f"{SHOT}_{name}_clamp.{f:04d}.exr")
            assert got.min() >= 0.0 and got.max() <= 1.0, (name, f)
            assert iou(got, cov) >= IOU_MIN, (name, f, iou(got, cov))
        merged = _read(tmp_path / f"{SHOT}_roto_merge1.{f:04d}.exr")
        assert iou(merged, np.maximum(*want.values())) >= IOU_MIN, f
    print(sys.version)  # keep the run's interpreter in the log
