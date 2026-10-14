"""The synthetic export both host round trips load (PRD 14, M6 exit): an L-shaped object (y flip,
tangent sides, keys three frames apart for linear in-betweens) and a square with a hole that
opens mid-shot (holes, lifetime), plus the app's own raster of the `.rbj` to compare with."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from make_synthetic import ShotSpec, make_shot, write_shot

from sam3roto.cli import create_project
from sam3roto.export import rbj
from sam3roto.export.shot import ExportSettings, export_shot
from sam3roto.splines import storage
from sam3roto.splines.bezier import rasterize
from sam3roto.splines.pipeline import SolvedShape
from sam3roto.splines.smooth import interpolate_keys

SHOT = "rt010"
W, H, FRAMES = 200, 120, 7
IOU_MIN = 0.99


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


def export_roundtrip_shot(factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    """Export folder (`{SHOT}.rbj`, `{SHOT}.nk`) and the loaded `.rbj` document."""
    shot = factory.mktemp("plate")
    pattern = write_shot(make_shot(ShotSpec(frames=FRAMES, width=W, height=H, radius=20)), shot)
    folder = factory.mktemp("proj") / f"{SHOT}.s3r"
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
    out = factory.mktemp("export")
    export_shot(folder, ExportSettings(out_dir=out, crypto=False, alpha=False))
    return out, rbj.load(out / f"{SHOT}.rbj")


def check_frames(doc: dict[str, Any]) -> list[int]:
    """Keys, an in-between, and the frames either side of the hole opening."""
    f0 = doc["plate"]["first"]
    return [f0, f0 + 1, f0 + 2, f0 + 3, f0 + 4, f0 + 6]


def expected(doc: dict[str, Any], frame: int) -> dict[str, np.ndarray]:
    """The app's raster of each layer at `frame` (the `.rbj` measures from the plate corner;
    `rasterize` centres pixels on whole numbers, hence the -0.5)."""
    out = {}
    for layer in doc["layers"]:
        out[layer["name"]] = layer_raster(
            [
                (s["mode"] == "subtract", {k["frame"]: np.asarray(k["points"]) for k in s["keys"]})
                for s in layer["shapes"]
                if s["first"] <= frame <= s["last"]
            ],
            frame,
        )
    return out


def layer_raster(shapes: list[tuple[bool, dict[int, np.ndarray]]], frame: int) -> np.ndarray:
    """Union of the outlines minus the holes, each shape interpolated linearly to `frame`;
    `shapes` are (subtract, {frame: points in `.rbj` form}) for the shapes alive at `frame`."""
    cov = np.zeros((H, W), np.float32)
    for subtract, keys in sorted(shapes, key=lambda s: s[0]):
        shape = interpolate_keys({f: k - 0.5 for f, k in keys.items()}, frame, frame)[0]
        r = rasterize(shape, H, W)
        cov = cov * (1.0 - r) if subtract else np.maximum(cov, r)
    return cov


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ma, mb = a >= 0.5, b >= 0.5
    return float((ma & mb).sum() / max((ma | mb).sum(), 1))
