"""`.rbj` v1 to Silhouette objects, without `fx` (PRD 10.5, FR-EXP-05), so CPU tests cover it.

Silhouette's world space (Scripting Guide, "Silhouette Coordinate System"): origin at the
session centre, y down, one unit is the session height, x scaled by the pixel aspect. With
`aspect = width / height * pixel_aspect` the guide converts world to image as
`x = (wx / aspect + 0.5) * width`, `y = (wy + 0.5) * height`, measured from the image corner,
which is how `.rbj` measures (decision 0011 item 1). So no half-pixel terms here.

Property times are session-relative: `time = frame - session.startFrame`.

Runs inside Silhouette's embedded Python: standard library only, Python 3.7 syntax.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

RBJ_VERSION = 1
COORDS = "pixels_top_left_y_down"
OPACITY_ON = 100.0
OPACITY_OFF = 0.0
ASPECT_TOL = 1e-4  # relative; a proxy-size session with the plate's aspect lines up exactly


class RbjError(ValueError):
    """A file this importer cannot use (not `.rbj` v1, or broken)."""


@dataclass(frozen=True)
class Plate:
    width: int
    height: int
    pixel_aspect: float
    first: int
    last: int

    @property
    def aspect(self) -> float:
        return self.width / self.height * self.pixel_aspect


@dataclass
class ShapePlan:
    label: str
    subtract: bool
    # (session time, [(in_tangent, point, out_tangent)]) in world space, absolute handles
    keys: list[tuple[int, list[tuple[tuple[float, float], ...]]]]
    # (session time, opacity) for the shape's lifetime; empty when it spans the export
    opacity: list[tuple[int, float]]


@dataclass
class LayerPlan:
    label: str
    color: tuple[float, float, float]
    shapes: list[ShapePlan]  # in the order they are added to the layer


@dataclass
class ImportPlan:
    node_label: str
    plate: Plate
    layers: list[LayerPlan]  # in the order they are added to the node


def load(path: str) -> dict:
    """Read a `.rbj` file and check it (`check`)."""
    with open(path, encoding="utf-8") as f:
        try:
            doc = json.load(f)
        except ValueError as e:
            raise RbjError(f"{path} is not a JSON file: {e}") from e
    check(doc)
    return doc


def check(doc: object) -> None:
    """Raise `RbjError` unless `doc` looks like `.rbj` v1. The app validates every file it
    writes against the full schema; this catches the wrong file or a hand-edited one."""
    if not isinstance(doc, dict) or doc.get("rbj_version") != RBJ_VERSION:
        version = doc.get("rbj_version") if isinstance(doc, dict) else None
        raise RbjError(f"not a .rbj version {RBJ_VERSION} file (rbj_version {version!r})")
    if doc.get("coords") != COORDS:
        raise RbjError(f"coords must be {COORDS!r}, not {doc.get('coords')!r}")
    try:
        plate = plate_of(doc)
        for layer in doc["layers"]:
            _rgb(layer["color"])
            if not isinstance(layer["name"], str) or not isinstance(layer["order"], int):
                raise RbjError("layers need a name and an order")
            for s in layer["shapes"]:
                where = f"{layer['name']}/{s['id']}"
                if s["kind"] != "bezier" or s["mode"] not in ("add", "subtract"):
                    raise RbjError(f"{where}: unsupported kind or mode")
                frames = [k["frame"] for k in s["keys"]]
                if not frames or frames != sorted(set(frames)):
                    raise RbjError(f"{where}: key frames must increase")
                if frames[0] != s["first"] or frames[-1] != s["last"]:
                    raise RbjError(f"{where}: keys must start at first and end at last")
                if not plate.first <= s["first"] <= s["last"] <= plate.last:
                    raise RbjError(f"{where}: range {s['first']}-{s['last']} outside the plate")
                for k in s["keys"]:
                    pts = k["points"]
                    if len(pts) != s["point_count"] or any(len(p) != 6 for p in pts):
                        raise RbjError(f"{where}: frame {k['frame']} has bad points")
    except RbjError:
        raise
    except (KeyError, TypeError, ValueError) as e:
        raise RbjError(f"broken .rbj file ({type(e).__name__}: {e})") from e


def plate_of(doc: dict) -> Plate:
    p = doc["plate"]
    plate = Plate(
        int(p["width"]), int(p["height"]), float(p["pixel_aspect"]), int(p["first"]), int(p["last"])
    )
    if plate.width < 1 or plate.height < 1 or plate.pixel_aspect <= 0 or plate.first > plate.last:
        raise RbjError("plate: bad size, pixel aspect or frame range")
    return plate


def to_world(x: float, y: float, plate: Plate) -> tuple[float, float]:
    """Plate pixels from the top-left corner, y down, to Silhouette world space."""
    return (x / plate.width - 0.5) * plate.aspect, y / plate.height - 0.5


def session_problems(
    plate: Plate, size: tuple[int, int], pixel_aspect: float, start: int, duration: int
) -> list[str]:
    """Reasons the session cannot take this `.rbj`: shapes are placed in world space, which
    follows the session's frame, and keyed in session time."""
    problems = []
    sw, sh = size
    aspect = sw / sh * pixel_aspect
    if abs(aspect / plate.aspect - 1.0) > ASPECT_TOL:
        problems.append(
            f"The session is {sw}x{sh} (pixel aspect {pixel_aspect:g}) but the .rbj plate is "
            f"{plate.width}x{plate.height} (pixel aspect {plate.pixel_aspect:g}). "
            "Import into a session made from the same plate."
        )
    end = start + duration - 1
    if plate.first < start or plate.last > end:
        problems.append(
            f"The .rbj covers frames {plate.first}-{plate.last} but the session covers "
            f"{start}-{end}. Set the session's start frame to match the plate."
        )
    return problems


def _rgb(color: str) -> tuple[float, float, float]:
    if len(color) != 7 or color[0] != "#":
        raise RbjError(f"bad colour {color!r}")
    r, g, b = (int(color[i : i + 2], 16) / 255.0 for i in (1, 3, 5))
    return r, g, b


def _area(points: list[list[float]]) -> float:
    n = len(points)
    return 0.5 * abs(
        sum(
            points[i][0] * points[(i + 1) % n][1] - points[(i + 1) % n][0] * points[i][1]
            for i in range(n)
        )
    )


def _lifetime(first: int, last: int, plate: Plate, start: int) -> list[tuple[int, float]]:
    """Opacity keys that hide a shape outside first..last. Both ends are keyed on, so the
    result is the same whether Silhouette holds or interpolates opacity."""
    if (first, last) == (plate.first, plate.last):
        return []
    keys = []
    if first > plate.first:
        keys.append((first - 1 - start, OPACITY_OFF))
    keys.append((first - start, OPACITY_ON))
    keys.append((last - start, OPACITY_ON))
    if last < plate.last:
        keys.append((last + 1 - start, OPACITY_OFF))
    return keys


def plan(doc: dict, start: int, node_label: str) -> ImportPlan:
    """What to build for a checked `.rbj` in a session starting at frame `start`.

    Add order (unverified until the B6 round trip, decision 0011 item 3): Silhouette puts a
    new object at the top of its parent's list, and the top draws over the rest, as a shape
    drawn in the UI does. So layers go back to front (the front object ends on top), and a
    layer's shapes go largest first: an outline, then a hole above it, then an island inside
    the hole above that. Holes are Subtract shapes.
    """
    plate = plate_of(doc)
    layers = []
    for layer in sorted(doc["layers"], key=lambda la: -la["order"]):
        name = layer["name"]
        shapes = []
        ordered = sorted(layer["shapes"], key=lambda s: -_area(s["keys"][0]["points"]))
        for k, s in enumerate(ordered):
            subtract = s["mode"] == "subtract"
            keys = []
            for key in s["keys"]:
                pts = [
                    (
                        to_world(p[2], p[3], plate),
                        to_world(p[0], p[1], plate),
                        to_world(p[4], p[5], plate),
                    )
                    for p in key["points"]
                ]
                keys.append((key["frame"] - start, pts))
            shapes.append(
                ShapePlan(
                    label=f"{name}_{'hole' if subtract else 'shape'}{k + 1}",
                    subtract=subtract,
                    keys=keys,
                    opacity=_lifetime(s["first"], s["last"], plate, start),
                )
            )
        layers.append(LayerPlan(label=name, color=_rgb(layer["color"]), shapes=shapes))
    return ImportPlan(node_label=node_label, plate=plate, layers=layers)
