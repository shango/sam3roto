"""Silhouette round trip (PRD 14, M6 exit, FR-EXP-05): run headless Silhouette
(`-cmd -xscript`, the same mode the Silhouette MCP server uses offline), make a session the
size of the plate, import the exported `.rbj` with the action, read every shape back with
`evalPath` and its opacity, and compare with the app's own raster: IoU at least 0.99.

Needs Silhouette 2025 or later: `SFX_EXE` is the Silhouette executable, optional `SFX_FLAGS`
(default `-cmd`). Run with `uv run pytest -m silhouette tests/hosts`.

Covers what the CPU tests cannot: world space and the y direction (an L-shaped object),
absolute handles, session time, linear in-betweens of path keys (keys three frames apart),
lifetime through opacity. Not covered: whether a Subtract hole cuts only its own layer when
rendered (decision 0011 item 3). Check that in B6 through the MCP server's `render_frame`.
"""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from roundtrip_shot import (
    IOU_MIN,
    SHOT,
    check_frames,
    expected,
    export_roundtrip_shot,
    iou,
    layer_raster,
)

pytestmark = pytest.mark.silhouette
HOSTS = Path(__file__).resolve().parents[2] / "hosts" / "silhouette"

# Runs inside Silhouette. The new session starts on the host's default start frame, so the
# `.rbj` frames are shifted onto it first and the readback is keyed by the original frames.
SFX_SCRIPT = r"""
import json
import os
import sys

sys.path.insert(0, os.environ["SAM3ROTO_HOSTS"])
import fx
from sam3roto_sfx import action, convert

doc = convert.load(os.environ["SAM3ROTO_RBJ"])
plate = doc["plate"]
session = fx.Session(
    label="sam3roto_roundtrip",
    width=plate["width"],
    height=plate["height"],
    pixelAspect=plate["pixel_aspect"],
    duration=plate["last"] - plate["first"] + 1,
    frameRate=plate["fps"],
)
fx.activeProject().addItem(session)
shift = session.startFrame - plate["first"]
for item in [plate] + [s for layer in doc["layers"] for s in layer["shapes"]]:
    item["first"] += shift
    item["last"] += shift
for layer in doc["layers"]:
    for s in layer["shapes"]:
        for k in s["keys"]:
            k["frame"] += shift
shifted = os.environ["SAM3ROTO_OUT"] + ".rbj"
with open(shifted, "w") as f:
    json.dump(doc, f)
node = action.import_file(shifted, session)

frames = [int(f) for f in os.environ["SAM3ROTO_FRAMES"].split(",")]
layers = []
for layer in node.property("objects").value:
    shapes = []
    for shape in layer.property("objects").value:
        paths, opacity = {}, {}
        for f in frames:
            t = f + shift - session.startFrame
            pts = shape.evalPath(t).points
            paths[f] = [[[p.x, p.y] for p in tri[:3]] for tri in pts]
            opacity[f] = shape.property("opacity").getValue(t)
        subtract = shape.blendMode == fx.Blend_Subtract
        shapes.append({"label": shape.label, "subtract": subtract, "paths": paths,
                       "opacity": opacity})
    layers.append({"label": layer.label, "shapes": shapes})
with open(os.environ["SAM3ROTO_OUT"], "w") as f:
    json.dump({"start": session.startFrame, "layers": layers}, f)
"""


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    return export_roundtrip_shot(tmp_path_factory)


def _points(tris: list[list[list[float]]], plate: dict) -> np.ndarray:
    """(in, point, out) world-space triples back to `.rbj` points `[x, y, in_x, in_y, out_x,
    out_y]` with the Scripting Guide's conversion."""
    w, h = plate["width"], plate["height"]
    aspect = w / h * plate["pixel_aspect"]
    rows = []
    for tri in tris:
        (ix, iy), (x, y), (ox, oy) = (((wx / aspect + 0.5) * w, (wy + 0.5) * h) for wx, wy in tri)
        rows.append([x, y, ix, iy, ox, oy])
    return np.asarray(rows)


def test_silhouette_import_matches_the_app(exported: tuple[Path, dict], tmp_path: Path) -> None:
    exe = os.environ.get("SFX_EXE")
    if not exe:
        pytest.skip("set SFX_EXE to a Silhouette 2025+ executable")
    out, doc = exported
    frames = check_frames(doc)
    script = tmp_path / "import_rbj.py"
    script.write_text(SFX_SCRIPT, encoding="utf-8")
    result = tmp_path / "readback.json"
    env = dict(
        os.environ,
        SAM3ROTO_HOSTS=str(HOSTS),
        SAM3ROTO_RBJ=str(out / f"{SHOT}.rbj"),
        SAM3ROTO_OUT=str(result),
        SAM3ROTO_FRAMES=",".join(map(str, frames)),
    )
    flags = shlex.split(os.environ.get("SFX_FLAGS", "-cmd"))
    cmd = [exe, *flags, "-xscript", str(script)]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
    assert run.returncode == 0 and result.exists(), run.stdout + run.stderr
    back = json.loads(result.read_text(encoding="utf-8"))
    plate = doc["plate"]
    got = {la["label"]: la["shapes"] for la in back["layers"]}
    assert sorted(got) == sorted(la["name"] for la in doc["layers"])
    for f in frames:
        for name, want in expected(doc, f).items():
            alive = [
                (s["subtract"], {f: _points(s["paths"][str(f)], plate)})
                for s in got[name]
                if s["opacity"][str(f)] >= 50.0
            ]
            have = layer_raster(alive, f)
            assert iou(have, want) >= IOU_MIN, (name, f, iou(have, want))
    print(sys.version)  # keep the run's interpreter in the log
