"""Cryptomatte EXR writer (PRD 10.1, FR-EXP-01, FR-EXP-06).

Layer `CryptoObject`, channels `CryptoObject00..02.RGBA`: 6 rank pairs, R and B hold IDs, G
and A hold coverage. All FLOAT, ZIP. Layout and metadata follow the Psyop Cryptomatte
specification (BSD-3, https://github.com/Psyop/Cryptomatte).
"""

import json
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from sam3roto.export.murmur import id_float, mmh3_32
from sam3roto.io.exr import ExrChannels, Window, write_exr

LAYER = "CryptoObject"
RANKS = 6


def float_bits(f: float) -> int:
    return struct.unpack("<I", struct.pack("<f", f))[0]


def layer_key(layer: str) -> str:
    """First 7 hex digits of the layer name's hash: the `cryptomatte/<key>/` prefix."""
    return f"{mmh3_32(layer.encode('utf-8')):08x}"[:7]


def metadata(layer: str, names: Sequence[str]) -> dict[str, str]:
    """Header attributes. The manifest maps each name to the 8-digit hex of its pixel
    float's bits (the hash after the exponent fix): Nuke's gizmo reinterprets these bits
    directly, so a raw hash would not match for names that need the fix (decision 0003)."""
    key = f"cryptomatte/{layer_key(layer)}"
    manifest = {n: f"{float_bits(id_float(n)):08x}" for n in names}
    return {
        f"{key}/name": layer,
        f"{key}/hash": "MurmurHash3_32",
        f"{key}/conversion": "uint32_to_float32",
        f"{key}/manifest": json.dumps(manifest, separators=(",", ":")),
    }


def apply_holdouts(
    coverage: Mapping[str, np.ndarray], holdouts: Mapping[str, Sequence[str]]
) -> dict[str, np.ndarray]:
    """FR-LAY-04: "A minus B" is A * (1 - B), with B's own coverage (a stencil; equal to
    subtraction on hard edges). This is what per-object alpha gets (PRD 10.2)."""
    out: dict[str, np.ndarray] = {}
    for obj, cov in coverage.items():
        c = np.clip(cov, 0.0, 1.0).astype(np.float32)
        for h in holdouts.get(obj, ()):
            if h in coverage:
                c = c * (1.0 - np.clip(coverage[h], 0.0, 1.0))
        out[obj] = c
    return out


def resolve_layers(
    coverage: Mapping[str, np.ndarray], layer_order: Sequence[str]
) -> dict[str, np.ndarray]:
    """FR-LAY-05: overlaps resolve front to back. Each object keeps only what the objects in
    front of it leave uncovered, so coverage sums to at most 1. Objects missing from
    `layer_order` go to the back in the order given."""
    order = [o for o in layer_order if o in coverage]
    order += [o for o in coverage if o not in order]
    remaining = np.ones(next(iter(coverage.values())).shape, np.float32)
    out: dict[str, np.ndarray] = {}
    for obj in order:
        c = np.clip(coverage[obj], 0.0, 1.0).astype(np.float32) * remaining
        remaining = remaining - c
        out[obj] = c
    return out


def resolve_coverage(
    coverage: Mapping[str, np.ndarray],
    layer_order: Sequence[str],
    holdouts: Mapping[str, Sequence[str]],
) -> dict[str, np.ndarray]:
    """Holdouts, then layer order: the coverage Cryptomatte stores (PRD 10.1)."""
    return resolve_layers(apply_holdouts(coverage, holdouts), layer_order)


def encode_ranks(
    ids: np.ndarray, coverage: np.ndarray, layer: str = LAYER
) -> dict[str, np.ndarray]:
    """Per pixel, the top `RANKS` (id, coverage) pairs by coverage, in rank order.

    `ids` (K,) float32 IDs and `coverage` (K, H, W). Ties keep the input order. Ranks with no
    coverage hold id 0 and coverage 0.
    """
    k, h, w = coverage.shape
    if k < RANKS:
        coverage = np.concatenate([coverage, np.zeros((RANKS - k, h, w), coverage.dtype)])
        ids = np.concatenate([ids, np.zeros(RANKS - k, np.float32)])
    order = np.argsort(-coverage, axis=0, kind="stable")[:RANKS]
    cov = np.take_along_axis(coverage, order, axis=0).astype(np.float32)
    rid = np.where(cov > 0, ids.astype(np.float32)[order], np.float32(0.0))
    out: dict[str, np.ndarray] = {}
    for r in range(RANKS):
        name = f"{layer}{r // 2:02d}"
        id_c, cov_c = ("R", "G") if r % 2 == 0 else ("B", "A")
        out[f"{name}.{id_c}"] = rid[r]
        out[f"{name}.{cov_c}"] = cov[r]
    return out


def write_frame(
    path: Path,
    layer: str,
    names: Mapping[str, str],
    coverage: Mapping[str, np.ndarray],
    data_window: Window,
    display_window: Window,
    pixel_aspect: float = 1.0,
    attributes: Mapping[str, str] | None = None,
) -> None:
    """One Cryptomatte frame. `names` maps object id to its frozen export name; `coverage`
    (already resolved) maps object id to an (H, W) array matching the data window."""
    objs = [o for o in names if o in coverage]
    ids = np.array([id_float(names[o]) for o in objs], np.float32)
    x0, y0, x1, y1 = data_window
    stack = (
        np.stack([coverage[o] for o in objs])
        if objs
        else np.zeros((0, y1 - y0 + 1, x1 - x0 + 1), np.float32)
    )
    channels = encode_ranks(ids, stack, layer)
    attrs = {**metadata(layer, list(names.values())), **(attributes or {})}
    write_exr(
        path,
        ExrChannels(channels, dict.fromkeys(channels, "float")),
        data_window,
        display_window,
        pixel_aspect,
        attrs,
        compression="zip",
    )
