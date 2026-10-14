"""`.rbj` spline file (PRD 10.3, FR-EXP-03): writer, schema validation, golden snapshot
(PRD 14), frame range (FR-EXP-07), layer order (FR-EXP-06)."""

import copy
import json
import os
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import pytest
from make_synthetic import ShotSpec, make_shot, write_shot

from sam3roto import __version__
from sam3roto.cli import create_project
from sam3roto.cli import main as cli_main
from sam3roto.core.project import Project
from sam3roto.export import rbj
from sam3roto.export.shot import MANIFEST_NAME, ExportSettings, export_shot
from sam3roto.splines import storage
from sam3roto.splines.pipeline import SolvedShape
from sam3roto.splines.smooth import interpolate_keys

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "fixtures" / "rbj_v1" / "sh010.rbj"
W, H, FRAMES = 160, 100, 6


def _square(x0: float, y0: float, s: float) -> np.ndarray:
    """Clockwise on screen (y down), handles a third of the way along each side."""
    p = np.array([[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s]], float)
    prev, nxt = np.roll(p, 1, axis=0), np.roll(p, -1, axis=0)
    return np.concatenate([p, p + (prev - p) / 3, p + (nxt - p) / 3], axis=1)


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """car (front): outer shape plus a hole that opens on frame index 2; person: one shape
    keyed on 0, 3 and 5; tree: no splines (no layer)."""
    shot = tmp_path_factory.mktemp("plate")
    pattern = write_shot(make_shot(ShotSpec(frames=FRAMES, width=W, height=H, radius=20)), shot)
    folder = tmp_path_factory.mktemp("proj") / "sh010.s3r"
    proj = create_project(str(pattern), folder)
    car, person, tree = (proj.add_object(n) for n in ("car", "person", "tree"))
    proj.layer_order = [car.id, person.id, tree.id]
    proj.save(folder)
    n = FRAMES
    outer = {t: _square(20 + 2 * t, 20, 60) for t in range(n)}
    hole = {2: _square(40, 40, 10), n - 1: _square(44.25, 40, 12.5)}
    storage.save(
        folder,
        car.id,
        [
            SolvedShape(f"{car.id}_s0", "add", 0, n - 1, 4, outer, [], {}),
            SolvedShape(f"{car.id}_s1", "subtract", 2, n - 1, 4, hole, [], {}),
        ],
        proj.plate.first,
    )
    keys = {0: _square(100, 30, 30), 3: _square(103.5, 31, 30), 5: _square(108, 33.123456, 28)}
    storage.save(
        folder,
        person.id,
        [SolvedShape(f"{person.id}_s0", "add", 0, n - 1, 4, keys, [], {})],
        proj.plate.first,
    )
    return folder


def _normalized(doc: dict[str, Any]) -> dict[str, Any]:
    doc = copy.deepcopy(doc)
    doc["source"]["app_version"] = "X"
    return doc


def test_schema_is_valid_json_schema() -> None:
    jsonschema.Draft202012Validator.check_schema(rbj.schema())


def test_rbj_golden_snapshot(project: Path, tmp_path: Path) -> None:
    """PRD 14: schema validation plus a stable snapshot of a synthetic export. Regenerate
    after an intended change with SAM3ROTO_UPDATE_GOLDEN=1 and review the diff."""
    path = tmp_path / "sh010.rbj"
    doc = rbj.write(project, path)
    assert doc["source"] == {"app": "sam3roto", "app_version": __version__, "model": "sam3.1"}
    text = path.read_text(encoding="utf-8").replace(__version__, "X", 1)
    if os.environ.get("SAM3ROTO_UPDATE_GOLDEN"):
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(text, encoding="utf-8", newline="\n")
    assert text == GOLDEN.read_text(encoding="utf-8")
    assert rbj.load(path) == doc


def test_rbj_content(project: Path, tmp_path: Path) -> None:
    doc = rbj.write(project, tmp_path / "a.rbj")
    proj = Project.load(project)
    assert doc["coords"] == "pixels_top_left_y_down"
    assert doc["plate"] == {
        "width": W, "height": H, "pixel_aspect": 1.0,
        "first": proj.plate.first, "last": proj.plate.last, "fps": 24.0,
    }  # fmt: skip
    car, person = doc["layers"]  # tree has no splines
    assert [car["name"], person["name"]] == ["car", "person"]
    assert [car["order"], person["order"]] == [1, 2]  # front first (FR-EXP-06)
    assert car["color"] == proj.objects[0].color
    outer, hole = car["shapes"]
    assert (outer["mode"], hole["mode"]) == ("add", "subtract")
    first = proj.plate.first
    assert (hole["first"], hole["last"]) == (first + 2, proj.plate.last)
    assert [k["frame"] for k in person["shapes"][0]["keys"]] == [first, first + 3, first + 5]
    pts = person["shapes"][0]["keys"][2]["points"]
    assert pts[0][:2] == [108.5, 33.6235]  # 4 decimals, measured from the plate corner
    # Internal splines centre pixels on whole numbers; the file measures from the corner.
    assert np.allclose(np.array(outer["keys"][1]["points"]), _square(22, 20, 60) + 0.5)


def test_rbj_layer_order_follows_project(project: Path, tmp_path: Path) -> None:
    folder = tmp_path / "re.s3r"
    proj = Project.load(project)
    proj.layer_order = list(reversed(proj.layer_order))  # tree, person, car
    proj.save(folder)
    for o in proj.objects[:2]:
        src = project / "splines" / f"{o.id}.json"
        (folder / "splines").mkdir(exist_ok=True)
        (folder / "splines" / src.name).write_bytes(src.read_bytes())
    doc = rbj.build(folder)
    assert [(lay["name"], lay["order"]) for lay in doc["layers"]] == [("person", 1), ("car", 2)]


def test_rbj_frame_range_clips_and_keys_both_ends(project: Path, tmp_path: Path) -> None:
    """FR-EXP-07 range: shapes are clipped, and keyed at both ends of the range with the
    value a host's linear interpolation would give, so the host shows the same shape."""
    proj = Project.load(project)
    f0 = proj.plate.first
    doc = rbj.write(project, tmp_path / "r.rbj", f0 + 1, f0 + 4)
    assert (doc["plate"]["first"], doc["plate"]["last"]) == (f0 + 1, f0 + 4)
    (person,) = doc["layers"][1]["shapes"]
    assert [k["frame"] for k in person["keys"]] == [f0 + 1, f0 + 3, f0 + 4]
    src = storage.load(project / "splines" / f"{proj.objects[1].id}.json")["shapes"][0]
    keys = {k["frame"]: np.asarray(k["points"]) for k in src["keys"]}
    for k in person["keys"]:
        expect = interpolate_keys(keys, k["frame"], k["frame"])[0] + 0.5
        np.testing.assert_allclose(k["points"], expect, atol=5e-5)
    hole = doc["layers"][0]["shapes"][1]
    assert (hole["first"], hole["last"]) == (f0 + 2, f0 + 4)
    # A range where the hole does not exist yet drops it.
    doc = rbj.build(project, f0, f0 + 1)
    assert [s["mode"] for s in doc["layers"][0]["shapes"]] == ["add"]
    with pytest.raises(ValueError, match="outside the plate"):
        rbj.build(project, f0 - 1, f0 + 1)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("rbj_version",), 2, "rbj_version"),
        (("coords",), "pixels_bottom_left_y_up", "coords"),
        (("layers", 0, "color"), "red", "color"),
        (("layers", 0, "shapes", 0, "mode"), "intersect", "mode"),
        (("layers", 0, "shapes", 0, "keys", 0, "points", 0), [1.0, 2.0], "points/0"),
        (("layers", 0, "shapes", 0, "point_count"), 5, "has 4 points"),
        (("layers", 1, "name"), "car", "duplicate name"),
        (("layers", 1, "shapes", 0, "id"), lambda d: d["layers"][0]["shapes"][0]["id"], "dupl"),
        (("layers", 1, "shapes", 0, "keys", 1, "frame"), lambda d: d["plate"]["first"], "incr"),
        (("layers", 1, "shapes", 0, "first"), lambda d: d["plate"]["first"] + 1, "at first"),
        (("layers", 1, "shapes", 0, "last"), lambda d: d["plate"]["last"] + 1, "outside the"),
        (("layers", 0, "extra"), 1, "Additional properties"),
    ],
)
def test_rbj_validation_rejects(
    project: Path, path: tuple[str | int, ...], value: Any, message: str
) -> None:
    doc = rbj.build(project)
    rbj.validate(doc)
    node: Any = doc
    for p in path[:-1]:
        node = node[p]
    node[path[-1]] = value(doc) if callable(value) else value
    with pytest.raises(rbj.RbjError, match=message):
        rbj.validate(doc)


def test_rbj_load_refuses_other_versions(tmp_path: Path) -> None:
    path = tmp_path / "x.rbj"
    path.write_text(json.dumps({"rbj_version": 2}), encoding="utf-8")
    with pytest.raises(rbj.RbjError, match="unsupported rbj_version 2"):
        rbj.load(path)


def test_shot_export_writes_rbj_and_manifest(project: Path, tmp_path: Path) -> None:
    out = tmp_path / "x"
    manifest = export_shot(project, ExportSettings(out_dir=out, crypto=False, alpha=False))
    m = json.loads(manifest.read_text(encoding="utf-8"))
    assert m["export_manifest_version"] == 2
    assert m["files"]["rbj"] == "sh010.rbj"
    assert rbj.load(out / "sh010.rbj")["layers"][0]["name"] == "car"
    export_shot(project, ExportSettings(out_dir=tmp_path / "y", rbj=False))
    m = json.loads((tmp_path / "y" / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert m["files"]["rbj"] is None and not (tmp_path / "y" / "sh010.rbj").exists()


def test_cli_export_rbj_only(project: Path, tmp_path: Path) -> None:
    out = tmp_path / "c"
    assert cli_main(["export", str(project), "--out", str(out), "--no-crypto", "--no-alpha"]) == 0
    assert (out / "sh010.rbj").exists() and not list(out.glob("*.exr"))
