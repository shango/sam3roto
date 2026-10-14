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
from make_synthetic import ShotSpec, make_shot, write_shot

from sam3roto.cli import create_project
from sam3roto.export import rbj
from sam3roto.export.shot import ExportSettings, export_shot
from sam3roto.splines import storage
from sam3roto.splines.bezier import rasterize
from sam3roto.splines.pipeline import SolvedShape
from sam3roto.splines.smooth import interpolate_keys

pytestmark = pytest.mark.nuke
W, H, FRAMES = 200, 120, 7
IOU_MIN = 0.99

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


def _poly(pts: list[tuple[float, float]]) -> np.ndarray:
    """Straight segments: each handle a third of the way to its neighbour."""
    p = np.asarray(pts, float)
    prev, nxt = np.roll(p, 1, axis=0), np.roll(p, -1, axis=0)
    return np.concatenate([p, p + (prev - p) / 3, p + (nxt - p) / 3], axis=1)


def _ell(dx: float) -> np.ndarray:
    """An L, clockwise on screen: tall bar on the left, foot to the right at the bottom."""
    pts = [(20, 20), (40, 20), (40, 70), (80, 70), (80, 90), (20, 90)]
    return _poly([(x + dx, y) for x, y in pts])


def _square(x0: float, y0: float, s: float) -> np.ndarray:
    return _poly([(x0, y0), (x0 + s, y0), (x0 + s, y0 + s), (x0, y0 + s)])


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    shot = tmp_path_factory.mktemp("plate")
    pattern = write_shot(make_shot(ShotSpec(frames=FRAMES, width=W, height=H, radius=20)), shot)
    folder = tmp_path_factory.mktemp("proj") / "nk010.s3r"
    proj = create_project(str(pattern), folder)
    ell, ring = proj.add_object("ell"), proj.add_object("ring")
    proj.layer_order = [ell.id, ring.id]
    proj.save(folder)
    n, f0 = FRAMES, proj.plate.first
    ell_keys = {0: _ell(0), 3: _ell(9), 6: _ell(12)}
    storage.save(
        folder, ell.id, [SolvedShape(f"{ell.id}_s0", "add", 0, n - 1, 6, ell_keys, [], {})], f0
    )
    outer = {0: _square(110, 20, 70), n - 1: _square(116, 26, 70)}
    hole = {3: _square(130, 40, 20), n - 1: _square(136, 46, 24)}
    ring_shapes = [
        SolvedShape(f"{ring.id}_s0", "add", 0, n - 1, 4, outer, [], {}),
        SolvedShape(f"{ring.id}_s1", "subtract", 3, n - 1, 4, hole, [], {}),
    ]
    storage.save(folder, ring.id, ring_shapes, f0)
    out = tmp_path_factory.mktemp("export")
    export_shot(folder, ExportSettings(out_dir=out, crypto=False, alpha=False))
    return out, rbj.load(out / "nk010.rbj")


def _expected(doc: dict, frame: int) -> dict[str, np.ndarray]:
    """The app's raster of each layer at `frame` (the `.rbj` measures from the plate corner;
    `rasterize` centres pixels on whole numbers, hence the -0.5)."""
    out = {}
    for layer in doc["layers"]:
        cov = np.zeros((H, W), np.float32)
        for s in sorted(layer["shapes"], key=lambda s: s["mode"] != "add"):
            if not s["first"] <= frame <= s["last"]:
                continue
            keys = {k["frame"]: np.asarray(k["points"]) - 0.5 for k in s["keys"]}
            r = rasterize(interpolate_keys(keys, frame, frame)[0], H, W)
            cov = np.maximum(cov, r) if s["mode"] == "add" else cov * (1.0 - r)
        out[layer["name"]] = cov
    return out


def _read(path: Path) -> np.ndarray:
    buf = oiio.ImageBuf(str(path))
    roi = oiio.ROI(0, W, 0, H, 0, 1, 0, buf.nchannels)  # display window; zero outside data
    px = buf.get_pixels(oiio.FLOAT, roi)
    assert px is not None, buf.geterror()
    names = list(buf.spec().channelnames)
    return px[..., names.index("A")] if "A" in names else px[..., -1]


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ma, mb = a >= 0.5, b >= 0.5
    return float((ma & mb).sum() / max((ma | mb).sum(), 1))


def test_nk_renders_like_the_app(exported: tuple[Path, dict], tmp_path: Path) -> None:
    exe = os.environ.get("NUKE_EXE")
    if not exe:
        pytest.skip("set NUKE_EXE to a Nuke 15+ executable")
    out, doc = exported
    f0 = doc["plate"]["first"]
    frames = [f0, f0 + 1, f0 + 3, f0 + 4, f0 + 6]  # keys, an in-between, before/after the hole
    script = tmp_path / "render.py"
    script.write_text(NUKE_SCRIPT, encoding="utf-8")
    flags = shlex.split(os.environ.get("NUKE_FLAGS", ""))
    cmd = [
        exe,
        *flags,
        "-t",
        str(script),
        str(out / "nk010.nk"),
        str(tmp_path),
        ",".join(map(str, frames)),
    ]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    for f in frames:
        want = _expected(doc, f)
        for name, cov in want.items():
            got = _read(tmp_path / f"nk010_{name}_clamp.{f:04d}.exr")
            assert got.min() >= 0.0 and got.max() <= 1.0, (name, f)
            assert _iou(got, cov) >= IOU_MIN, (name, f, _iou(got, cov))
        merged = _read(tmp_path / f"nk010_roto_merge1.{f:04d}.exr")
        assert _iou(merged, np.maximum(*want.values())) >= IOU_MIN, f
    print(sys.version)  # keep the run's interpreter in the log
