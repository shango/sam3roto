"""Shot export (PRD 10): Cryptomatte and per-object alpha sequences, the `.rbj` spline file,
the Nuke `.nk` Roto script and `export_manifest.json`.

Reads the current mask (or spline) versions, applies holdouts and layer order, and writes to
`<project>/exports/` unless another folder is given.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from sam3roto.core.atomic import write_json_atomic
from sam3roto.core.project import Project
from sam3roto.export import nuke, rbj
from sam3roto.export.alpha import write_alpha
from sam3roto.export.cryptomatte import LAYER, apply_holdouts, resolve_layers, write_frame
from sam3roto.io.exr import Window
from sam3roto.io.model_input import ColorParams, transform_hash
from sam3roto.splines import storage
from sam3roto.splines.bezier import rasterize
from sam3roto.splines.cleanup import cleanup, upscale
from sam3roto.splines.smooth import interpolate_keys
from sam3roto.store import logits
from sam3roto.store.masks import MaskStore

# 2 (A10): `files.rbj` and `files.nk`. Written for traceability only, never read back, so no
# migration.
EXPORT_MANIFEST_VERSION = 2
MANIFEST_NAME = "export_manifest.json"

# PRD 10.1 coverage sources: (a) sigmoid of the upsampled logits (default; a frame stored
# without logits falls back to (b)), (b) cleaned mask, (c) rasterised splines.
Coverage = Literal["logits", "mask", "splines"]


@dataclass(frozen=True)
class ExportSettings:
    crypto: bool = True
    alpha: bool = True
    coverage: Coverage = "logits"
    mask_threshold: float = 0.5  # PRF-R09: logits coverage is 0.5 on the thresholded edge
    layer: str = LAYER
    first: int | None = None  # plate frame range, default the whole plate
    last: int | None = None
    out_dir: Path | None = None  # default <project>/exports
    # FR-EXP-07 tokens: {shot}, {layer}, {object}, {frame}.
    crypto_template: str = "{shot}_{layer}.{frame:04d}.exr"
    alpha_template: str = "{shot}_{object}.{frame:04d}.exr"
    # PRD 10.3 and 10.4: all objects with solved splines in one `.rbj` and one Nuke script
    # (decision 0011); skipped when no object has splines.
    rbj: bool = True
    rbj_template: str = "{shot}.rbj"
    nk: bool = True
    nk_template: str = "{shot}.nk"


def _windows(proj: Project) -> tuple[Window, Window]:
    p = proj.plate
    full = (0, 0, p.width - 1, p.height - 1)
    data = tuple(p.data_window) if p.data_window else full
    disp = tuple(p.display_window) if p.display_window else full
    return data, disp  # type: ignore[return-value]


class _SplineCoverage:
    """Per-frame coverage from `splines/<obj>.json`: add shapes unioned, subtract shapes cut."""

    def __init__(self, folder: Path, obj: str) -> None:
        path = folder / "splines" / f"{obj}.json"
        self.shapes: list[tuple[str, int, np.ndarray]] = []
        if not path.exists():
            return
        for s in storage.load(path)["shapes"]:
            keys = {k["frame"]: np.asarray(k["points"], np.float64) for k in s["keys"]}
            self.shapes.append(
                (s["mode"], s["first"], interpolate_keys(keys, s["first"], s["last"]))
            )

    def frame(self, frame: int, h: int, w: int) -> np.ndarray:
        cov = np.zeros((h, w), np.float32)
        for mode, first, shapes in sorted(self.shapes, key=lambda s: s[0] != "add"):
            if 0 <= frame - first < len(shapes):
                r = rasterize(shapes[frame - first], h, w)
                cov = np.maximum(cov, r) if mode == "add" else cov * (1.0 - r)
        return cov


def export_shot(
    folder: Path,
    settings: ExportSettings | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Path:
    """Write the export and return the path of its `export_manifest.json`."""
    st = settings or ExportSettings()
    proj = Project.load(folder)
    names = {o.id: o.name for o in proj.objects}
    if len(set(names.values())) != len(names):
        raise ValueError("object names must be unique for export (PRD 10.1)")
    holdouts = {o.id: list(o.holdouts) for o in proj.objects}
    first = proj.plate.first if st.first is None else st.first
    last = proj.plate.last if st.last is None else st.last
    out = st.out_dir or folder / "exports"
    shot = folder.stem
    data_win, disp_win = _windows(proj)
    x0, y0, x1, y1 = data_win
    h, w = y1 - y0 + 1, x1 - x0 + 1
    aspect = proj.plate.pixel_aspect

    store = MaskStore(folder / "masks.sqlite")
    try:
        versions = store.current_versions(names)
        splines = {o: _SplineCoverage(folder, o) for o in names} if st.coverage == "splines" else {}
        total = last - first + 1
        frames = range(first, last + 1) if st.crypto or st.alpha else range(0)
        for i, f in enumerate(frames):
            if cancelled and cancelled():
                raise InterruptedError
            cov: dict[str, np.ndarray] = {}
            for o in names:
                if st.coverage == "splines":
                    cov[o] = splines[o].frame(f, h, w)
                    continue
                rec = store.get(o, f, logits=st.coverage == "logits")
                if rec is None:
                    cov[o] = np.zeros((h, w), np.float32)
                elif rec.logits is not None:
                    cov[o] = logits.coverage(rec.logits, h, w, st.mask_threshold)
                else:
                    cov[o] = cleanup(upscale(rec.mask, h, w))
            held = apply_holdouts(cov, holdouts)
            if st.alpha:
                for o, name in names.items():
                    path = out / st.alpha_template.format(shot=shot, object=name, frame=f)
                    write_alpha(path, held[o], data_win, disp_win, aspect)
            if st.crypto:
                path = out / st.crypto_template.format(shot=shot, layer=st.layer, frame=f)
                resolved = resolve_layers(held, proj.layer_order) if held else {}
                write_frame(path, st.layer, names, resolved, data_win, disp_win, aspect)
            if progress:
                progress(i + 1, total)
    finally:
        store.close()

    c = proj.color
    th = (
        transform_hash(
            proj.plate.pattern,
            proj.plate.first,
            proj.plate.last,
            proj.plate.rgb_source,
            ColorParams(c.w, c.ev, c.knee, c.long_edge),
            c.gain,
        )
        if c.gain is not None
        else None
    )
    rbj_name = nk_name = None
    if (st.rbj or st.nk) and any((folder / "splines" / f"{o}.json").exists() for o in names):
        doc = rbj.build(folder, first, last)
        rbj.validate(doc)  # the `.nk` is generated from the same validated document
        if st.rbj:
            rbj_name = st.rbj_template.format(shot=shot)
            rbj.save(doc, out / rbj_name)
        if st.nk:
            nk_name = st.nk_template.format(shot=shot)
            nuke.write(doc, out / nk_name, shot)
    manifest: dict[str, Any] = {
        "export_manifest_version": EXPORT_MANIFEST_VERSION,
        "created": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "app_version": proj.app_version,
        "model": proj.model,
        "transform_hash": th,
        "shot": shot,
        "plate": proj.plate.pattern,
        "frames": [first, last],
        "coverage_source": st.coverage,
        "layer": st.layer if st.crypto else None,
        "layer_order": proj.layer_order,
        "files": {
            "cryptomatte": st.crypto_template if st.crypto else None,
            "alpha": st.alpha_template if st.alpha else None,
            "rbj": rbj_name,
            "nk": nk_name,
        },
        "objects": [
            {
                "id": o.id,
                "name": o.name,
                "holdouts": list(o.holdouts),
                "mask_versions": {
                    str(f): v
                    for f, v in sorted(versions.get(o.id, {}).items())
                    if first <= f <= last
                },
            }
            for o in proj.objects
        ],
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / MANIFEST_NAME
    write_json_atomic(path, manifest)
    return path
