"""`.rbj` spline file (PRD 10.3, FR-EXP-03): every object's splines in one JSON file.

Built from the solved shapes in `splines/<obj>.json` and the project (names, colours, layer
order, plate). Plate pixels measured from the plate's top-left corner (pixel (i, j) is centred
on (i + 0.5, j + 0.5); decision 0011 item 1), y down, absolute handles; layer `order` 1 is the
front layer (`Project.layer_order` is front to back). Every written file is validated against
`schemas/rbj_v1.schema.json` and the rules JSON Schema cannot express (`validate`).
"""

import json
import re
from functools import cache
from importlib import resources
from itertools import pairwise
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np

from sam3roto import __version__
from sam3roto.core.atomic import write_text_atomic
from sam3roto.core.project import Project
from sam3roto.splines import storage
from sam3roto.splines.smooth import interpolate_keys

RBJ_VERSION = 1
COORDS = "pixels_top_left_y_down"
SCHEMA = "rbj_v1.schema.json"
DECIMALS = 4  # 1e-4 px, as `splines/<obj>.json`
# Internal splines centre pixel i on i (mask arrays, `splines.bezier.rasterize`); `.rbj`
# measures from the plate's corner, as Nuke and Silhouette do (decision 0011 item 1).
TO_CORNER = 0.5
_NUMBERS = re.compile(r"\[\s*(-?[0-9][-0-9.eE+]*(?:,\s*-?[0-9][-0-9.eE+]*)*)\s*\]")


class RbjError(ValueError):
    """A `.rbj` document that breaks the format (schema or cross-field rules)."""


@cache
def schema() -> dict[str, Any]:
    """The JSON Schema: packaged as `sam3roto/schemas/` in the wheel, `schemas/` in the repo."""
    packaged = resources.files("sam3roto").joinpath("schemas", SCHEMA)
    if packaged.is_file():
        return json.loads(packaged.read_text(encoding="utf-8"))
    repo = Path(__file__).resolve().parents[3] / "schemas" / SCHEMA
    return json.loads(repo.read_text(encoding="utf-8"))


def validate(doc: dict[str, Any]) -> None:
    """Raise `RbjError` unless `doc` is a valid `.rbj` v1 document."""
    errors = sorted(
        jsonschema.Draft202012Validator(schema()).iter_errors(doc), key=lambda e: list(e.path)
    )
    if errors:
        e = errors[0]
        where = "/".join(str(p) for p in e.path) or "(root)"
        raise RbjError(f"{where}: {e.message}")
    plate = doc["plate"]
    if plate["first"] > plate["last"]:
        raise RbjError("plate: first after last")
    for what in ("id", "name", "order"):
        seen = [layer[what] for layer in doc["layers"]]
        if len(set(seen)) != len(seen):
            raise RbjError(f"layers: duplicate {what}")
    shape_ids: set[str] = set()
    for layer in doc["layers"]:
        for s in layer["shapes"]:
            where = f"layers/{layer['id']}/shapes/{s['id']}"
            if s["id"] in shape_ids:
                raise RbjError(f"{where}: duplicate shape id")
            shape_ids.add(s["id"])
            if not plate["first"] <= s["first"] <= s["last"] <= plate["last"]:
                raise RbjError(f"{where}: range {s['first']}-{s['last']} outside the plate")
            frames = [k["frame"] for k in s["keys"]]
            if frames[0] != s["first"] or frames[-1] != s["last"]:
                raise RbjError(f"{where}: keys must start at first and end at last")
            if any(b <= a for a, b in pairwise(frames)):
                raise RbjError(f"{where}: key frames must increase")
            for k in s["keys"]:
                if len(k["points"]) != s["point_count"]:
                    raise RbjError(f"{where}: frame {k['frame']} has {len(k['points'])} points")


def _shape(s: dict[str, Any], first: int, last: int) -> dict[str, Any] | None:
    """One stored shape clipped to [first, last], keyed at both ends of its clipped range."""
    lo, hi = max(s["first"], first), min(s["last"], last)
    if lo > hi:
        return None
    keys = {k["frame"]: np.asarray(k["points"], np.float64) for k in s["keys"]}
    frames = sorted(f for f in keys if lo <= f <= hi)
    out: dict[int, np.ndarray] = {f: keys[f] for f in frames}
    for end in (lo, hi):  # a host interpolates linearly between keys, as interpolate_keys
        if end not in out:
            out[end] = interpolate_keys(keys, end, end)[0]
    return {
        "id": s["id"],
        "kind": "bezier",
        "closed": True,
        "mode": s["mode"],
        "point_count": s["point_count"],
        "first": lo,
        "last": hi,
        "keys": [
            {"frame": f, "points": np.round(out[f] + TO_CORNER, DECIMALS).tolist()}
            for f in sorted(out)
        ],
    }


def build(folder: Path, first: int | None = None, last: int | None = None) -> dict[str, Any]:
    """The `.rbj` document for a project: one layer per object with splines, front first."""
    proj = Project.load(folder)
    p = proj.plate
    first = p.first if first is None else first
    last = p.last if last is None else last
    if not p.first <= first <= last <= p.last:
        raise ValueError(f"frame range {first}-{last} is outside the plate {p.first}-{p.last}")
    objects = {o.id: o for o in proj.objects}
    order = [i for i in proj.layer_order if i in objects]
    order += [i for i in objects if i not in order]
    layers = []
    for oid in order:
        path = folder / "splines" / f"{oid}.json"
        if not path.exists():
            continue
        shapes = [_shape(s, first, last) for s in storage.load(path)["shapes"]]
        o = objects[oid]
        layers.append(
            {
                "id": oid,
                "name": o.name,
                "color": o.color,
                "order": len(layers) + 1,
                "shapes": [s for s in shapes if s is not None],
            }
        )
    return {
        "rbj_version": RBJ_VERSION,
        "source": {
            "app": "sam3roto",
            "app_version": __version__,
            "model": proj.model.get("name", "sam3.1"),
        },
        "plate": {
            "width": p.width,
            "height": p.height,
            "pixel_aspect": p.pixel_aspect,
            "first": first,
            "last": last,
            "fps": p.fps,
        },
        "coords": COORDS,
        "layers": layers,
    }


def write(
    folder: Path, path: Path, first: int | None = None, last: int | None = None
) -> dict[str, Any]:
    """Build, validate and atomically write the project's `.rbj`; returns the document."""
    doc = build(folder, first, last)
    save(doc, path)
    return doc


def save(doc: dict[str, Any], path: Path) -> None:
    """Validate a document and write it atomically."""
    validate(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, dumps(doc))


def dumps(doc: dict[str, Any]) -> str:
    """Indented JSON with each point (an array of numbers) on one line."""
    text = json.dumps(doc, indent=2, ensure_ascii=False)
    text = _NUMBERS.sub(lambda m: "[" + ", ".join(re.split(r",\s*", m.group(1))) + "]", text)
    return text + "\n"


def load(path: Path) -> dict[str, Any]:
    """Read and validate a `.rbj` file."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("rbj_version") != RBJ_VERSION:
        version = doc.get("rbj_version") if isinstance(doc, dict) else None
        raise RbjError(f"{path}: unsupported rbj_version {version!r}")
    validate(doc)
    return doc
