"""Silhouette action "SAM 3 Roto|Import .rbj..." (PRD 10.5, FR-EXP-05).

Creates one Roto node in the active session with a layer per object and a Bezier shape per
`.rbj` shape, keyed on the file's keys; holes are Subtract shapes; a shape that does not span
the export is hidden outside its range with opacity keys. All of it is one undo step.

API calls follow the Boris FX Scripting Guide (Node, Layer, Shape, ShapePath, Property,
Session, Action) and Tokgan's importer (MIT, `samhodge-aiml/tokgan_silhouette_import`: a fresh
PropertyEditor per path key). Unverified until the B6 round trip: Bezier handles as absolute
world positions, linear in-betweens of path keys, object add order (see `convert.plan`), and
whether a Subtract shape stays inside its layer (decision 0011 item 3).

Runs inside Silhouette's embedded Python: standard library and `fx` only (Qt only for the
file dialog, if Silhouette's bindings are there), Python 3.7 syntax.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

import fx  # pyright: ignore[reportMissingImports]

from . import convert

MENU = "SAM 3 Roto|Import .rbj..."
UNDO = "Import SAM 3 Roto .rbj"
TITLE = "SAM 3 Roto"


def import_file(path: str, session: Any) -> Any:
    """Import a `.rbj` into `session`; returns the new Roto node. Raises `convert.RbjError`
    (a ValueError) or OSError without touching the session."""
    doc = convert.load(path)
    plate = convert.plate_of(doc)
    problems = convert.session_problems(
        plate,
        session.size,
        session.pixelAspect,
        session.startFrame,
        session.duration,
    )
    if problems:
        raise convert.RbjError("\n".join(problems))
    name = os.path.splitext(os.path.basename(path))[0]
    plan = convert.plan(doc, session.startFrame, name)
    fx.beginUndo(UNDO)
    try:
        node = build(plan, session)
    finally:
        fx.endUndo()
    return node


def build(plan: convert.ImportPlan, session: Any) -> Any:
    """The Roto node for `plan`, added to `session`."""
    node = fx.Node("RotoNode")
    node.label = plan.node_label
    session.addNode(node)
    for lp in plan.layers:
        layer = fx.Layer()
        layer.label = lp.label
        _set_color(layer, lp.color)
        node.property("objects").addObjects([layer])
        for sp in lp.shapes:
            layer.property("objects").addObjects([_shape(sp)])
    return node


def _shape(sp: convert.ShapePlan) -> Any:
    shape = fx.Shape(fx.Shape.Bezier)
    shape.label = sp.label
    if sp.subtract:
        shape.blendMode = fx.Blend_Subtract
    path = shape.createPath(sp.keys[0][0])
    path.closed = True
    prop = shape.property("path")
    for time, points in sp.keys:
        path.points = [(fx.Point(*i), fx.Point(*p), fx.Point(*o)) for i, p, o in points]
        editor = fx.PropertyEditor(prop)
        editor.setValue(path, time)
        editor.execute()
    if sp.opacity:
        opacity = shape.property("opacity")
        opacity.constant = False
        editor = fx.PropertyEditor(opacity)
        for time, value in sp.opacity:
            editor.setValue(value, time)
        editor.execute()
    return shape


def _set_color(obj: Any, rgb: tuple[float, float, float]) -> None:
    """Layer colour is cosmetic and `Object.color` is writable only on some objects, so a
    refusal is logged rather than failing the import."""
    try:
        obj.color = fx.Color(rgb[0], rgb[1], rgb[2], 1.0)
    except Exception as e:
        print(f"{TITLE}: layer colour not set ({e})")


def _ask_path() -> str:
    """A file dialog through Silhouette's Qt bindings, or a text field if there are none."""
    for qt in ("PySide6", "PySide2"):
        try:
            widgets = importlib.import_module(qt + ".QtWidgets")
        except ImportError:
            continue
        path, _ = widgets.QFileDialog.getOpenFileName(
            None, "Import SAM 3 Roto splines", "", "SAM 3 Roto splines (*.rbj)"
        )
        return path
    result = fx.getInput(title=TITLE, fields=[{"id": "path", "label": ".rbj file", "value": ""}])
    return result["path"].strip().strip('"') if result else ""


class ImportRbj(fx.Action):
    def __init__(self) -> None:
        fx.Action.__init__(self, MENU)

    def available(self) -> None:
        assert fx.activeSession() is not None, "Open the session made from the plate first"

    def execute(self, path: str | None = None) -> None:
        path = path or _ask_path()
        if not path:
            return
        try:
            node = import_file(path, fx.activeSession())
        except (OSError, ValueError) as e:
            fx.displayError(str(e), title=TITLE)
            return
        fx.activate(node)
        print(f"{TITLE}: imported {path}")


def register() -> None:
    fx.addAction(ImportRbj())
