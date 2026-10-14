"""Nuke `.nk` Roto script (PRD 10.4, FR-EXP-04, decision 0011), generated from a validated
`.rbj` document so the two files always agree.

One Roto node per object (Nuke's roto has no boolean subtract: a `minus` hole cuts everything
drawn below it in the same node and goes negative past its outline), a Clamp (alpha 0 to 1)
after each, and a chain of Merge (max) nodes for the combined matte. Curves follow the Roto
serialisation grammar of the NDK guide (`ndkdevguide/advanced/rotoformat.html`); where the
grammar leaves a choice, the values are the ones Nuke 17.1 itself writes (decision 0011 item 5).
Points are `(x, height - y)` because the `.rbj` measures from the plate's top-left corner;
handles become tangents relative to their point; every key interpolates linearly.
"""

import re
import struct
from pathlib import Path
from typing import Any

from sam3roto.core.atomic import write_text_atomic

NK_VERSION = "version 15.0 v1"  # FR-EXP-04: Nuke 15 and later
TREE_VERSION = "x3f99999a"  # curve tree format 1.2, as Nuke writes it
ROOT_LAYER_FLAG = 2097152
SHAPE_FLAG = 512  # eRenderableFlag, as Nuke writes for a new shape
CURVE_FLAG = 8192  # eRelativeTangentFlag: tangents are offsets from their point
INTERP_LINEAR = 2  # per key; Nuke's unset default (256) interpolates cubic (decision 0011)
BLEND_MINUS = 12  # `bm` index of "minus" (measured on Nuke 17.1)
LIFETIME_RANGE = 4  # `ltt` "frame range": Lifetime menu order all, start, single, end, range
COLUMN = 110  # node graph spacing
_NAME = re.compile(r"[^A-Za-z0-9_]")


def nk_float(v: float) -> str:
    """A float32 in Nuke's curve notation: `0`, `1`, or `x` plus its 8 hex bits (big endian)."""
    f = struct.unpack(">f", struct.pack(">f", float(v)))[0]
    if f == 0.0:
        return "0"  # also folds -0.0
    if f == 1.0:
        return "1"
    return "x" + struct.pack(">f", f).hex()


def node_name(name: str, taken: set[str]) -> str:
    """A unique Nuke node or shape name (letters, digits, underscore; not starting with a
    digit), recorded in `taken`."""
    base = _NAME.sub("_", name) or "obj"
    if base[0].isdigit():
        base = "obj_" + base
    out, n = base, 1
    while out in taken:
        n += 1
        out = f"{base}_{n}"
    taken.add(out)
    return out


def _curve(times: list[float], values: list[float]) -> str:
    """An animated curve in the grammar's explicit form: every key with time, value, both
    tangents (0) and linear interpolation."""
    keys = " ".join(
        f"{{{nk_float(t)} {nk_float(v)} 0 0 0 0 {INTERP_LINEAR}}}"
        for t, v in zip(times, values, strict=True)
    )
    return "{" + keys + "}"


def _area(points: list[list[float]]) -> float:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    n = len(points)
    return 0.5 * abs(sum(xs[i] * ys[(i + 1) % n] - xs[(i + 1) % n] * ys[i] for i in range(n)))


def _shape(
    s: dict[str, Any], name: str, height: float, rgb: tuple[float, ...], span: tuple[int, int]
) -> str:
    keys = s["keys"]
    times = [float(k["frame"]) for k in keys]
    rows = []
    for i in range(s["point_count"]):
        pts = [k["points"][i] for k in keys]
        x = [p[0] for p in pts]
        y = [height - p[1] for p in pts]
        left = (
            _curve(times, [p[2] - p[0] for p in pts]),
            _curve(times, [p[1] - p[3] for p in pts]),  # (h - in_y) - (h - y)
        )
        right = (
            _curve(times, [p[4] - p[0] for p in pts]),
            _curve(times, [p[1] - p[5] for p in pts]),
        )
        rows.append(f"      {{{left[0]} {left[1]}}}")
        rows.append(f"      {{{_curve(times, x)} {_curve(times, y)} 1}}")
        rows.append(f"      {{{right[0]} {right[1]}}}")
    first = keys[0]["points"]
    cx = sum(p[0] for p in first) / len(first)
    cy = height - sum(p[1] for p in first) / len(first)
    attrs = [f"ro {nk_float(rgb[0])}", f"go {nk_float(rgb[1])}", f"bo {nk_float(rgb[2])}", "ao 1"]
    if s["mode"] == "subtract":
        attrs.append(f"bm {nk_float(BLEND_MINUS)}")
    if (s["first"], s["last"]) != span:
        attrs.append(
            f"ltt {nk_float(LIFETIME_RANGE)} ltn {nk_float(s['first'])} ltm {nk_float(s['last'])}"
        )
    body = "\n".join(rows)
    return (
        f"    {{curvegroup {name} {SHAPE_FLAG} bezier\n"
        f"     {{{{cc\n"
        f"       {{f {CURVE_FLAG}}}\n"
        f"       {{p\n{body}}}}}\n"
        f"      idem}}\n"
        f"     {{t {nk_float(cx)} {nk_float(cy)}}}\n"
        f"     {{a {' '.join(attrs)}}}}}"
    )


def _rgb(color: str) -> tuple[float, float, float]:
    return tuple(int(color[i : i + 2], 16) / 255.0 for i in (1, 3, 5))  # type: ignore[return-value]


def _roto(layer: dict[str, Any], name: str, plate: dict[str, Any], x: int) -> str:
    w, h, pa = plate["width"], plate["height"], plate["pixel_aspect"]
    span = (plate["first"], plate["last"])
    rgb = _rgb(layer["color"])
    taken: set[str] = set()
    # Index 0 of a layer draws on top and a `minus` shape cuts only what is below it, so
    # shapes go smallest first: a hole above its outline, an island above its hole.
    shapes = sorted(layer["shapes"], key=lambda s: _area(s["keys"][0]["points"]))
    groups = []
    for k, s in enumerate(shapes):
        kind = "hole" if s["mode"] == "subtract" else "shape"
        groups.append(_shape(s, node_name(f"{name}_{kind}{k + 1}", taken), h, rgb, span))
    fmt = f"sam3roto_{w}x{h}" + ("" if pa == 1.0 else f"_pa{pa:g}".replace(".", "p"))
    tile = "0x" + layer["color"][1:].lower() + "ff"
    curves = (
        f"{{{{{{v {TREE_VERSION}}}\n"
        f"  {{f 0}}\n"
        f"  {{n\n"
        f"   {{layer Root\n"
        f"    {{f {ROOT_LAYER_FLAG}}}\n"
        f"    {{t {nk_float(w / 2)} {nk_float(h / 2)}}}\n" + "\n".join(groups) + "}}}}"
    )
    return (
        "Roto {\n"
        " inputs 0\n"
        " output alpha\n"
        f" curves {curves}\n"
        f' format "{w} {h} 0 0 {w} {h} {pa:g} {fmt}"\n'
        f" name {name}\n"
        f' label "{layer["name"]}"\n'
        f" tile_color {tile}\n"
        f" xpos {x}\n"
        " ypos 0\n"
        "}\n"
        "Clamp {\n"
        " channels alpha\n"
        f" name {name}_clamp\n"
        f" tile_color {tile}\n"
        f" xpos {x}\n"
        " ypos 80\n"
        "}\n"
    )


def build(doc: dict[str, Any], shot: str) -> str:
    """The `.nk` script for a validated `.rbj` document."""
    plate = doc["plate"]
    lines = [
        f"# SAM 3 Roto {doc['source']['app_version']}: {shot}, plate {plate['width']}x"
        f"{plate['height']}, frames {plate['first']}-{plate['last']}.",
        "# Open, File > Import Script, or paste into Nuke 15 or later. One Roto node per object",
        "# (holes cut only their own object), a Clamp each, and a Merge (max) of all of them.",
        NK_VERSION,
    ]
    taken: set[str] = set()
    names = [node_name(f"{shot}_{layer['name']}", taken) for layer in doc["layers"]]
    # Front layer first, left to right; each Merge takes the chain so far and the next Clamp.
    for i, (layer, name) in enumerate(zip(doc["layers"], names, strict=True)):
        lines.append(_roto(layer, name, plate, i * COLUMN).rstrip("\n"))
        if i:
            lines.append(
                "Merge2 {\n"
                " inputs 2\n"
                " operation max\n"
                f" name {node_name(f'{shot}_roto_merge{i}', taken)}\n"
                f" xpos {i * COLUMN}\n"
                f" ypos {160 + 40 * i}\n"
                "}"
            )
    return "\n".join(lines) + "\n"


def write(doc: dict[str, Any], path: Path, shot: str) -> str:
    """Write the `.nk` for a validated `.rbj` document; returns the text."""
    text = build(doc, shot)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, text)
    return text
