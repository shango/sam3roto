"""Nuke `.nk` Roto script (PRD 10.4, FR-EXP-04, decision 0011): structure, coordinates, linear
keys, holes, lifetime, golden snapshot. The script is parsed back with a small brace parser
and decoded to plate coordinates; the host round trip itself is `tests/hosts` (`-m nuke`)."""

import json
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_rbj import project  # noqa: F401  (module fixture: synthetic project with splines)

from sam3roto import __version__
from sam3roto.cli import main as cli_main
from sam3roto.export import nuke, rbj
from sam3roto.export.shot import ExportSettings, export_shot

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "fixtures" / "nk_v1" / "sh010.nk"


def parse(text: str) -> list[Any]:
    """Words, double-quoted strings and brace groups (nested lists); `#` comment lines skipped."""
    text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    stack: list[list[Any]] = [[]]
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
        elif c == "{":
            stack.append([])
            i += 1
        elif c == "}":
            done = stack.pop()
            stack[-1].append(done)
            i += 1
        elif c == '"':
            j = text.index('"', i + 1)
            stack[-1].append(text[i + 1 : j])
            i = j + 1
        else:
            j = i
            while j < n and not text[j].isspace() and text[j] not in "{}":
                j += 1
            stack[-1].append(text[i:j])
            i = j
    assert len(stack) == 1, "unbalanced braces"
    return stack[0]


def fl(tok: str) -> float:
    if tok.startswith("x"):
        return struct.unpack(">f", bytes.fromhex(tok[1:]))[0]
    return float(tok)


def nodes(text: str) -> list[tuple[str, dict[str, Any]]]:
    toks = parse(text)
    assert toks[:3] == ["version", "15.0", "v1"]
    out = []
    for cls, body in zip(toks[3::2], toks[4::2], strict=True):
        knobs = dict(zip(body[::2], body[1::2], strict=True))
        out.append((cls, knobs))
    return out


def curvegroups(knobs: dict[str, Any]) -> list[list[Any]]:
    (tree,) = knobs["curves"]  # the knob value wraps the tree
    assert tree[0] == ["v", "x3f99999a"] and tree[1] == ["f", "0"]
    layer = tree[2][1]
    assert layer[:3] == ["layer", "Root", ["f", "2097152"]]
    return [g for g in layer[4:] if g[0] == "curvegroup"]


def decode(group: list[Any], height: float) -> dict[str, Any]:
    """A curvegroup back to `.rbj` form: frames, points [x, y, in, out] y down, attributes."""
    name, flag, kind, views, _t, attrs = group[1:]
    assert (flag, kind) == ("512", "bezier")
    cc, feather = views
    assert feather == "idem" and cc[0] == "cc" and cc[1] == ["f", "8192"] and cc[2][0] == "p"
    cps = cc[2][1:]
    assert len(cps) % 3 == 0
    frames: list[int] | None = None
    keys: dict[int, list[list[float]]] = {}
    for left, centre, right in zip(cps[0::3], cps[1::3], cps[2::3], strict=True):
        assert centre[2] == "1" and len(left) == len(right) == 2
        curves = [left[0], left[1], centre[0], centre[1], right[0], right[1]]
        for c in curves:
            assert all(k[2:] == ["0", "0", "0", "0", "2"] for k in c), "linear keys"
        times = [int(fl(k[0])) for k in curves[2]]
        assert all([int(fl(k[0])) for k in c] == times for c in curves)
        frames = frames or times
        for i, t in enumerate(times):
            lx, ly, x, y, rx, ry = (fl(c[i][1]) for c in curves)
            keys.setdefault(t, []).append(
                [x, height - y, x + lx, height - y - ly, x + rx, height - y - ry]
            )
    a = dict(zip(attrs[1::2], attrs[2::2], strict=True))
    assert attrs[0] == "a"
    return {"name": name, "frames": frames, "keys": keys, "attrs": a}


def test_nk_float() -> None:
    assert [nuke.nk_float(v) for v in (0.0, -0.0, 1.0, 200.0, -10.0, 0.5)] == [
        "0", "0", "1", "x43480000", "xc1200000", "x3f000000",
    ]  # fmt: skip
    assert fl(nuke.nk_float(1234.5678)) == pytest.approx(1234.5678, abs=1e-4)


def test_node_names_are_valid_and_unique() -> None:
    taken: set[str] = set()
    assert nuke.node_name("my car #2", taken) == "my_car__2"
    assert nuke.node_name("2cars", taken) == "obj_2cars"
    assert nuke.node_name("my car #2", taken) == "my_car__2_2"
    assert nuke.node_name("", taken) == "obj"


def test_nk_nodes_one_roto_per_object(project: Path) -> None:  # noqa: F811
    doc = rbj.build(project)
    found = nodes(nuke.build(doc, "sh010"))
    assert [c for c, _ in found] == ["Roto", "Clamp", "Roto", "Clamp", "Merge2"]
    car, car_clamp, person, _, merge = (k for _, k in found)
    assert (car["name"], person["name"]) == ("sh010_car", "sh010_person")
    assert car["inputs"] == "0" and car["output"] == "alpha" and car["label"] == "car"
    assert car["format"] == "160 100 0 0 160 100 1 sam3roto_160x100"
    assert car["tile_color"] == "0x" + doc["layers"][0]["color"][1:].lower() + "ff"
    assert car_clamp["channels"] == "alpha" and car_clamp["name"] == "sh010_car_clamp"
    assert (merge["inputs"], merge["operation"]) == ("2", "max")


def test_nk_shapes_decode_to_the_rbj(project: Path) -> None:  # noqa: F811
    """y flip by plate height, relative tangents, a key per kept frame, all linear."""
    doc = rbj.build(project)
    h = doc["plate"]["height"]
    found = nodes(nuke.build(doc, "sh010"))
    rotos = [k for c, k in found if c == "Roto"]
    for layer, knobs in zip(doc["layers"], rotos, strict=True):
        decoded = [decode(g, h) for g in curvegroups(knobs)]
        assert len(decoded) == len(layer["shapes"])
        for s in layer["shapes"]:
            p0 = np.asarray(s["keys"][0]["points"][0][:2])
            d = min(decoded, key=lambda d: np.abs(d["keys"][d["frames"][0]][0][:2] - p0).sum())
            assert d["frames"] == [k["frame"] for k in s["keys"]]
            for k in s["keys"]:
                np.testing.assert_allclose(d["keys"][k["frame"]], k["points"], atol=2e-3)


def test_nk_holes_lifetime_and_stacking(project: Path) -> None:  # noqa: F811
    doc = rbj.build(project)
    h, f0 = doc["plate"]["height"], doc["plate"]["first"]
    car = next(k for c, k in nodes(nuke.build(doc, "sh010")) if c == "Roto")
    hole, outer = (decode(g, h) for g in curvegroups(car))  # index 0 draws on top
    assert hole["name"] == "sh010_car_hole1" and outer["name"] == "sh010_car_shape2"
    assert fl(hole["attrs"]["bm"]) == 12 and "bm" not in outer["attrs"]
    assert [fl(hole["attrs"][k]) for k in ("ltt", "ltn", "ltm")] == [4, f0 + 2, f0 + 5]
    assert "ltt" not in outer["attrs"]  # spans the whole export range
    r, g, b = (int(doc["layers"][0]["color"][i : i + 2], 16) / 255 for i in (1, 3, 5))
    assert [fl(outer["attrs"][k]) for k in ("ro", "go", "bo")] == pytest.approx([r, g, b])
    # A range that starts after the hole opens: the hole now spans it, so no lifetime.
    sub = rbj.build(project, f0 + 2, f0 + 5)
    car = next(k for c, k in nodes(nuke.build(sub, "sh010")) if c == "Roto")
    assert all("ltt" not in decode(g, h)["attrs"] for g in curvegroups(car))


def test_nk_golden_snapshot(project: Path, tmp_path: Path) -> None:  # noqa: F811
    """Regenerate after an intended change with SAM3ROTO_UPDATE_GOLDEN=1 and review the diff."""
    doc = rbj.build(project)
    text = nuke.write(doc, tmp_path / "sh010.nk", "sh010").replace(__version__, "X", 1)
    if os.environ.get("SAM3ROTO_UPDATE_GOLDEN"):
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(text, encoding="utf-8", newline="\n")
    assert text == GOLDEN.read_text(encoding="utf-8")


def test_shot_export_writes_nk(project: Path, tmp_path: Path) -> None:  # noqa: F811
    out = tmp_path / "x"
    manifest = export_shot(project, ExportSettings(out_dir=out, crypto=False, alpha=False))
    m = json.loads(manifest.read_text(encoding="utf-8"))
    assert m["files"]["nk"] == "sh010.nk" and m["files"]["rbj"] == "sh010.rbj"
    assert (out / "sh010.nk").read_text(encoding="utf-8") == nuke.build(
        rbj.load(out / "sh010.rbj"), "sh010"
    )
    export_shot(
        project, ExportSettings(out_dir=tmp_path / "y", crypto=False, alpha=False, rbj=False)
    )
    assert (tmp_path / "y" / "sh010.nk").exists() and not (tmp_path / "y" / "sh010.rbj").exists()
    assert cli_main(["export", str(project), "--out", str(tmp_path / "z"), "--no-crypto",
                     "--no-alpha", "--no-nk"]) == 0  # fmt: skip
    assert not (tmp_path / "z" / "sh010.nk").exists()
