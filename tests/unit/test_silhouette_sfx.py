"""Silhouette importer action (PRD 10.5, FR-EXP-05, decision 0011): the pure conversion and
the action driven through a fake `fx` module that records what it is asked to build. The host
round trip itself is `tests/hosts` (`-m silhouette`)."""

import importlib
import json
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import sam3roto_sfx
from sam3roto_sfx import convert

from sam3roto.export import rbj

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "fixtures" / "rbj_v1" / "sh010.rbj"


def guide_to_pixels(wx: float, wy: float, plate: dict[str, Any]) -> tuple[float, float]:
    """World to image as the Scripting Guide writes it ("Silhouette Coordinate System"),
    kept separate from `convert.to_world` so the test checks it."""
    w, h = plate["width"], plate["height"]
    aspect = w / h * plate["pixel_aspect"]
    return (wx / aspect + 0.5) * w, (wy + 0.5) * h


# --- a fake `fx` -------------------------------------------------------------------------


class Point:
    def __init__(self, x: float, y: float) -> None:
        self.x, self.y = float(x), float(y)


class Color:
    def __init__(self, r: float, g: float, b: float, a: float = 1.0) -> None:
        self.rgba = (r, g, b, a)


class Property:
    def __init__(self, name: str, value: Any = None) -> None:
        self.name, self.value, self.constant = name, value, True
        self.keys: dict[int, Any] = {}
        self.objects: list[Any] = []

    def addObjects(self, objects: list[Any]) -> None:
        self.objects.extend(objects)


class ShapePath:
    def __init__(self) -> None:
        self.points: list[Any] = []
        self.closed = False


class PropertyEditor:
    """Values are copied at `setValue` (the importer reuses one path object for every key)."""

    def __init__(self, prop: Property) -> None:
        self.prop, self.pending = prop, []

    def setValue(self, value: Any, time: int) -> None:
        if isinstance(value, ShapePath):
            value = {
                "closed": value.closed,
                "points": [tuple((p.x, p.y) for p in tri) for tri in value.points],
            }
        self.pending.append((time, value))

    def execute(self) -> None:
        for time, value in self.pending:
            if self.prop.constant and self.prop.name != "path":
                raise AssertionError(f"{self.prop.name} keyed while constant")
            self.prop.keys[time] = value
        self.pending = []


class Item:
    def __init__(self) -> None:
        self.label = ""
        self.props: dict[str, Property] = {"objects": Property("objects")}

    def property(self, name: str) -> Property:
        return self.props[name]


class Shape(Item):
    Bezier = "bezier"

    def __init__(self, kind: str) -> None:
        super().__init__()
        assert kind == Shape.Bezier
        self.blendMode = "add"
        self.props["path"] = Property("path")
        self.props["opacity"] = Property("opacity", 100.0)

    def createPath(self, time: int) -> ShapePath:
        self.props["path"].keys[time] = {"closed": False, "points": []}  # "sets a key"
        return ShapePath()


class Layer(Item):
    def __init__(self) -> None:
        super().__init__()
        self.color: Color | None = None


class Node(Item):
    def __init__(self, kind: str) -> None:
        super().__init__()
        self.kind = kind


class Session:
    def __init__(self, size=(160, 100), pixel_aspect=1.0, start=1001, duration=6) -> None:
        self.size, self.pixelAspect = size, pixel_aspect
        self.startFrame, self.duration = start, duration
        self.nodes: list[Node] = []

    def addNode(self, node: Node) -> None:
        self.nodes.append(node)


class Action:
    def __init__(self, label: str) -> None:
        self.label = label


def make_fx(session: Session | None) -> ModuleType:
    """The parts of `fx` the importer uses; `fx.calls` records the module-level calls."""
    fx = ModuleType("fx")
    calls: list[tuple[str, Any]] = []
    fx.__dict__.update({cls.__name__: cls for cls in (Point, Color, PropertyEditor, Shape)})
    fx.__dict__.update({cls.__name__: cls for cls in (Layer, Node, Action)})
    fx.__dict__.update(
        calls=calls,
        Blend_Add="add",
        Blend_Subtract="subtract",
        activeSession=lambda: session,
        displayError=lambda msg, title=None: calls.append(("displayError", msg)),
        getInput=lambda **kw: None,
    )
    for name in ("addAction", "beginUndo", "endUndo", "activate"):
        fx.__dict__[name] = lambda *a, _n=name: calls.append((_n, a))
    return fx


@pytest.fixture
def load_action(monkeypatch: pytest.MonkeyPatch):
    """`sam3roto_sfx.action` bound to a fresh fake `fx` for the given session."""

    def load(session: Session | None) -> tuple[ModuleType, ModuleType]:
        fx = make_fx(session)
        monkeypatch.setitem(sys.modules, "fx", fx)
        action = importlib.reload(importlib.import_module("sam3roto_sfx.action"))
        return fx, action

    return load


def decode(node: Node, start: int, plate: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """What the fake recorded, back in `.rbj` form: frames and [x, y, in_x, in_y, out_x,
    out_y] per point, plate pixels."""
    out = {}
    for layer in node.property("objects").objects:
        shapes = []
        for shape in layer.property("objects").objects:
            keys = {}
            for time, value in shape.property("path").keys.items():
                assert value["closed"], shape.label
                rows = []
                for tin, pt, tout in value["points"]:
                    x, y = guide_to_pixels(pt[0], pt[1], plate)
                    ix, iy = guide_to_pixels(tin[0], tin[1], plate)
                    ox, oy = guide_to_pixels(tout[0], tout[1], plate)
                    rows.append([x, y, ix, iy, ox, oy])
                keys[time + start] = np.asarray(rows)
            opacity = shape.property("opacity")
            shapes.append(
                {
                    "label": shape.label,
                    "mode": shape.blendMode,
                    "keys": keys,
                    "opacity": None if opacity.constant else dict(opacity.keys),
                }
            )
        out[layer.label] = shapes
    return out


# --- pure conversion ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("w", "h", "pa"), [(1920, 1080, 1.0), (1440, 1080, 4 / 3), (160, 100, 2.0)]
)
def test_world_space_follows_the_scripting_guide(w: int, h: int, pa: float) -> None:
    """FR-EXP-05: corners at (+-aspect/2, +-0.5), centre at 0, y down, exact round trip."""
    plate = convert.Plate(w, h, pa, 1, 1)
    aspect = w / h * pa
    assert convert.to_world(0, 0, plate) == pytest.approx((-aspect / 2, -0.5))
    assert convert.to_world(w, h, plate) == pytest.approx((aspect / 2, 0.5))
    assert convert.to_world(w / 2, h / 2, plate) == pytest.approx((0.0, 0.0))
    assert convert.to_world(0, h, plate)[1] > convert.to_world(0, 0, plate)[1]  # y down
    d = {"width": w, "height": h, "pixel_aspect": pa}
    for x, y in [(0.5, 0.5), (w - 0.5, 17.25), (123.4567, h - 0.5)]:
        assert guide_to_pixels(*convert.to_world(x, y, plate), d) == pytest.approx((x, y), abs=1e-9)


def test_plan_order_times_and_lifetime() -> None:
    """FR-EXP-05: layers back to front (the front object is added last, so it lands on top),
    outline before its hole, session-relative times, opacity keys only for a shape that does
    not span the export."""
    doc = convert.load(str(GOLDEN))
    p = convert.plan(doc, start=1001, node_label="sh010")
    assert p.node_label == "sh010"
    assert [la.label for la in p.layers] == ["person", "car"]
    person, car = p.layers
    assert [s.label for s in car.shapes] == ["car_shape1", "car_hole2"]
    outline, hole = car.shapes
    assert (outline.subtract, hole.subtract) == (False, True)
    assert [t for t, _ in outline.keys] == [0, 1, 2, 3, 4, 5]
    assert [t for t, _ in person.shapes[0].keys] == [0, 3, 5]
    assert outline.opacity == [] and person.shapes[0].opacity == []
    assert hole.opacity == [(1, 0.0), (2, 100.0), (5, 100.0)]  # opens on 1003, runs to the end
    assert car.color == pytest.approx((0xE6 / 255, 0x9F / 255, 0x00 / 255))
    # (in, point, out) per point, as Silhouette's Bezier path tuples
    tin, pt, tout = outline.keys[0][1][0]
    plate = convert.plate_of(doc)
    first = doc["layers"][0]["shapes"][0]["keys"][0]["points"][0]
    assert pt == convert.to_world(first[0], first[1], plate)
    assert tin == convert.to_world(first[2], first[3], plate)
    assert tout == convert.to_world(first[4], first[5], plate)


def test_lifetime_keys_cover_both_ends() -> None:
    plate = convert.Plate(10, 10, 1.0, 1001, 1010)
    assert convert._lifetime(1003, 1007, plate, 1001) == [
        (1, 0.0),
        (2, 100.0),
        (6, 100.0),
        (7, 0.0),
    ]
    assert convert._lifetime(1001, 1004, plate, 1001) == [(0, 100.0), (3, 100.0), (4, 0.0)]
    assert convert._lifetime(1001, 1010, plate, 1001) == []


def _broken(doc: dict[str, Any], change: str) -> Any:
    shape = doc["layers"][0]["shapes"][1]
    if change == "version":
        doc["rbj_version"] = 2
    elif change == "coords":
        doc["coords"] = "nuke"
    elif change == "points":
        shape["keys"][0]["points"].pop()
    elif change == "short_point":
        shape["keys"][0]["points"][0] = [1.0, 2.0]
    elif change == "order":
        shape["keys"].reverse()
    elif change == "outside":
        shape["last"] = shape["keys"][-1]["frame"] = 2000
    elif change == "colour":
        doc["layers"][0]["color"] = "red"
    elif change == "missing":
        del doc["plate"]
    elif change == "list":
        return [doc]
    return doc


@pytest.mark.parametrize(
    "change",
    ["version", "coords", "points", "short_point", "order", "outside", "colour", "missing", "list"],
)
def test_check_rejects_broken_files(change: str) -> None:
    doc = json.loads(GOLDEN.read_text(encoding="utf-8"))
    with pytest.raises(convert.RbjError):
        convert.check(_broken(doc, change))


def test_check_accepts_what_the_app_writes() -> None:
    convert.check(rbj.load(GOLDEN))


def test_load_refuses_non_json(tmp_path: Path) -> None:
    bad = tmp_path / "bad.rbj"
    bad.write_text("not json", encoding="utf-8")
    with pytest.raises(convert.RbjError, match="not a JSON file"):
        convert.load(str(bad))


def test_session_problems() -> None:
    plate = convert.Plate(1920, 1080, 1.0, 1001, 1100)
    assert convert.session_problems(plate, (1920, 1080), 1.0, 1001, 100) == []
    assert convert.session_problems(plate, (960, 540), 1.0, 1001, 100) == []  # proxy size
    assert convert.session_problems(plate, (1920, 1080), 1.0, 990, 200) == []  # longer
    (size,) = convert.session_problems(plate, (2048, 1080), 1.0, 1001, 100)
    assert "2048x1080" in size and "1920x1080" in size
    (frames,) = convert.session_problems(plate, (1920, 1080), 1.0, 1, 100)
    assert "1001-1100" in frames and "1-100" in frames
    assert len(convert.session_problems(plate, (1920, 1080), 2.0, 1, 50)) == 2


# --- the action through a fake fx --------------------------------------------------------


def test_import_rebuilds_every_key(load_action, tmp_path: Path) -> None:
    """FR-EXP-05: every key comes back from Silhouette's world space to the `.rbj` points
    within 1e-9 px, at its frame; holes are Subtract; one undo step; one Roto node."""
    session = Session(start=1001, duration=6)
    fx, action = load_action(session)
    path = tmp_path / "sh010.rbj"
    shutil.copy(GOLDEN, path)
    node = action.import_file(str(path), session)
    assert session.nodes == [node] and node.kind == "RotoNode" and node.label == "sh010"
    assert [c[0] for c in fx.calls] == ["beginUndo", "endUndo"]
    doc = rbj.load(GOLDEN)
    got = decode(node, session.startFrame, doc["plate"])
    assert list(got) == ["person", "car"]
    for layer in doc["layers"]:
        shapes = {s["label"]: s for s in got[layer["name"]]}
        assert len(shapes) == len(layer["shapes"])
        for s in layer["shapes"]:
            (match,) = [
                g
                for g in shapes.values()
                if g["mode"] == s["mode"] and sorted(g["keys"]) == [k["frame"] for k in s["keys"]]
            ]
            for k in s["keys"]:
                np.testing.assert_allclose(match["keys"][k["frame"]], k["points"], atol=1e-9)
    car = got["car"]
    assert [s["label"] for s in car] == ["car_shape1", "car_hole2"]
    assert car[1]["mode"] == "subtract" and car[0]["mode"] == "add"


@pytest.mark.parametrize("interp", ["hold", "linear"])
def test_lifetime_shows_a_shape_only_in_its_range(load_action, interp: str) -> None:
    """A hole that opens on 1003 is invisible on 1001 and 1002 and fully on from 1003 on,
    whether Silhouette holds or interpolates opacity between keys."""
    session = Session(start=1001, duration=6)
    _, action = load_action(session)
    node = action.import_file(str(GOLDEN), session)
    got = decode(node, 1001, rbj.load(GOLDEN)["plate"])
    keys = got["car"][1]["opacity"]
    times = sorted(keys)
    for f in range(1001, 1007):
        t = f - 1001
        if t <= times[0]:
            v = keys[times[0]]
        elif t >= times[-1]:
            v = keys[times[-1]]
        else:
            j = next(i for i, k in enumerate(times) if k >= t)
            a, b = times[j - 1], times[j]
            if interp == "hold":
                v = keys[b] if t == b else keys[a]
            else:
                v = keys[a] + (keys[b] - keys[a]) * (t - a) / (b - a)
        assert v == (100.0 if f >= 1003 else 0.0), (f, v)
    assert got["car"][0]["opacity"] is None  # spans the export: no keys at all


def test_import_into_a_session_with_its_own_start_frame(load_action) -> None:
    """Session time is relative to the session's start frame."""
    session = Session(start=990, duration=40)
    _, action = load_action(session)
    node = action.import_file(str(GOLDEN), session)
    person = decode(node, 990, rbj.load(GOLDEN)["plate"])["person"][0]
    assert sorted(person["keys"]) == [1001, 1004, 1006]
    shape = node.property("objects").objects[0].property("objects").objects[0]
    assert sorted(shape.property("path").keys) == [11, 14, 16]


def test_execute_reports_a_mismatched_session_and_builds_nothing(load_action) -> None:
    session = Session(start=1, duration=6)
    fx, action = load_action(session)
    action.ImportRbj().execute(str(GOLDEN))
    assert session.nodes == []
    ((kind, msg),) = fx.calls
    assert kind == "displayError" and "1001-1006" in msg


def test_execute_reports_a_missing_file(load_action, tmp_path: Path) -> None:
    fx, action = load_action(Session())
    action.ImportRbj().execute(str(tmp_path / "nope.rbj"))
    assert [c[0] for c in fx.calls] == ["displayError"]


def test_execute_imports_and_activates(load_action) -> None:
    session = Session()
    fx, action = load_action(session)
    action.ImportRbj().execute(str(GOLDEN))
    assert [c[0] for c in fx.calls] == ["beginUndo", "endUndo", "activate"]
    assert fx.calls[-1][1] == (session.nodes[0],)


def test_cancelled_dialog_does_nothing(load_action, monkeypatch: pytest.MonkeyPatch) -> None:
    fx, action = load_action(Session())
    monkeypatch.setattr(action, "_ask_path", lambda: "")
    action.ImportRbj().execute()
    assert fx.calls == []


def test_package_registers_the_action_inside_silhouette(load_action) -> None:
    fx, _ = load_action(None)
    importlib.reload(sam3roto_sfx)
    ((kind, (act,)),) = fx.calls
    assert kind == "addAction" and act.label == "SAM 3 Roto|Import .rbj..."
    with pytest.raises(AssertionError, match="session"):
        act.available()
