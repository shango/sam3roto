"""PRD 10.1 Cryptomatte EXR (FR-EXP-01, FR-EXP-06)."""

import json
import struct
from pathlib import Path

import numpy as np
import OpenImageIO as oiio
import pytest
from decode_crypto import decode

from sam3roto.export.cryptomatte import (
    RANKS,
    encode_ranks,
    layer_key,
    metadata,
    resolve_coverage,
    write_frame,
)
from sam3roto.export.murmur import hash_to_float, id_float, mmh3_32


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", 0x00000000),
        ("foo", 0xF6A5C420),
        ("hello", 0x248BFA47),
        ("The quick brown fox jumps over the lazy dog", 0x2E4FF723),
    ],
)
def test_murmur3_x86_32_reference_vectors(text: str, expected: int) -> None:
    assert mmh3_32(text.encode("utf-8")) == expected


def test_id_float_hashes_utf8_bytes() -> None:
    assert id_float("caf\u00e9") == hash_to_float(mmh3_32(b"caf\xc3\xa9"))


def _bits(f: float) -> int:
    return struct.unpack("<I", struct.pack("<f", f))[0]


def test_id_float_keeps_bits_and_fixes_exponent() -> None:
    """uint32_to_float32: flip bit 23 when the exponent is all 0 or all 1."""
    name = "car_1"
    h = mmh3_32(name.encode())
    if (h >> 23) & 0xFF not in (0, 255):
        assert _bits(id_float(name)) == h
    # Find names whose raw hash has a degenerate exponent; the stored float must be normal.
    bad = [f"obj{i}" for i in range(5000) if (mmh3_32(f"obj{i}".encode()) >> 23) & 0xFF in (0, 255)]
    assert bad
    for n in bad:
        f = id_float(n)
        assert np.isfinite(f) and f != 0.0
        assert _bits(f) == mmh3_32(n.encode()) ^ (1 << 23)


def test_layer_key_and_metadata() -> None:
    names = ["car_1", "person"]
    md = metadata("CryptoObject", names)
    key = layer_key("CryptoObject")
    assert key == f"{mmh3_32(b'CryptoObject'):08x}"[:7]
    assert md[f"cryptomatte/{key}/name"] == "CryptoObject"
    assert md[f"cryptomatte/{key}/hash"] == "MurmurHash3_32"
    assert md[f"cryptomatte/{key}/conversion"] == "uint32_to_float32"
    manifest = json.loads(md[f"cryptomatte/{key}/manifest"])
    assert manifest == {n: f"{_bits(id_float(n)):08x}" for n in names}


def test_manifest_matches_pixels_for_exponent_fixed_names(tmp_path: Path) -> None:
    """Nuke reads manifest hex as float bits: names needing the fix must still match."""
    name = next(
        f"obj{i}" for i in range(5000) if (mmh3_32(f"obj{i}".encode()) >> 23) & 0xFF in (0, 255)
    )
    cov = {"o": np.ones((2, 2), np.float32)}
    path = tmp_path / "c.exr"
    write_frame(path, "CryptoObject", {"o": name}, cov, (0, 0, 1, 1), (0, 0, 1, 1))
    np.testing.assert_array_equal(decode(path)[name], cov["o"])


def test_layer_order_front_to_back_and_holdouts() -> None:
    """FR-LAY-04/05: front objects take coverage first; holdouts are A * (1 - B)."""
    a = np.array([[1.0, 0.5, 0.0]], np.float32)
    b = np.array([[1.0, 1.0, 1.0]], np.float32)
    c = np.array([[0.0, 1.0, 1.0]], np.float32)
    out = resolve_coverage({"a": a, "b": b, "c": c}, ["a", "b", "c"], {"c": ["a"]})
    np.testing.assert_allclose(out["a"], a)
    np.testing.assert_allclose(out["b"], [[0.0, 0.5, 1.0]])  # behind a
    np.testing.assert_allclose(out["c"], [[0.0, 0.0, 0.0]])  # behind a and b
    total = np.sum(list(out.values()), axis=0)
    assert (total <= 1.0 + 1e-6).all()
    # Holdout only: c minus a, no layer occlusion when c is in front.
    out = resolve_coverage({"a": a, "c": c}, ["c", "a"], {"c": ["a"]})
    np.testing.assert_allclose(out["c"], [[0.0, 0.5, 1.0]])
    np.testing.assert_allclose(out["a"], [[1.0, 0.25, 0.0]])


def test_rank_packing_keeps_top_six_by_coverage() -> None:
    rng = np.random.default_rng(0)
    k = 8
    raw = rng.random((k, 4, 5)).astype(np.float32)
    covs = raw / raw.sum(axis=0) * 0.99
    ids = np.array([id_float(f"o{i}") for i in range(k)], np.float32)
    ch = encode_ranks(ids, covs)
    assert len(ch) == 4 * (RANKS // 2)
    order = np.argsort(-covs, axis=0, kind="stable")
    for r in range(RANKS):
        layer, (ci, cc) = f"CryptoObject{r // 2:02d}", ("RG", "BA")[r % 2]
        np.testing.assert_array_equal(ch[f"{layer}.{ci}"], ids[order[r]])
        np.testing.assert_allclose(
            ch[f"{layer}.{cc}"], np.take_along_axis(covs, order[r][None], 0)[0]
        )


def test_zero_coverage_ranks_are_empty() -> None:
    covs = np.zeros((2, 3, 3), np.float32)
    covs[0, 1, 1] = 1.0
    ch = encode_ranks(np.array([id_float("a"), id_float("b")], np.float32), covs)
    assert ch["CryptoObject00.R"][0, 0] == 0.0 and ch["CryptoObject00.G"][0, 0] == 0.0
    assert ch["CryptoObject00.B"][1, 1] == 0.0 and ch["CryptoObject00.A"][1, 1] == 0.0


def _soft_disc(h: int, w: int, cx: float, cy: float, r: float) -> np.ndarray:
    yy, xx = np.mgrid[:h, :w]
    return np.clip(r + 0.5 - np.hypot(xx - cx, yy - cy), 0.0, 1.0).astype(np.float32)


def test_written_file_decodes_to_source_coverage(tmp_path: Path) -> None:
    """PRD 10.1 acceptance: decoder rebuilds every matte within 1e-6; FLOAT, ZIP, windows."""
    h, w = 60, 90
    cov = {
        "car_1": _soft_disc(h, w, 30, 30, 20),
        "person": _soft_disc(h, w, 45, 30, 18),
        "tree": _soft_disc(h, w, 60, 25, 25),
    }
    names = {"car_1": "car_1", "person": "person", "tree": "tree"}
    resolved = resolve_coverage(cov, ["person", "car_1", "tree"], {})
    data_win, disp_win = (2, 3, 91, 62), (0, 0, 99, 69)
    path = tmp_path / "shot_CryptoObject.1001.exr"
    write_frame(path, "CryptoObject", names, resolved, data_win, disp_win, pixel_aspect=2.0)

    mattes = decode(path)
    assert set(mattes) == set(names.values())
    for obj, m in resolved.items():
        np.testing.assert_allclose(mattes[names[obj]], m, atol=1e-6)

    spec = oiio.ImageInput.open(str(path)).spec()
    assert spec.get_string_attribute("compression") == "zip"
    assert all(str(f) == "float" for f in spec.channelformats) or str(spec.format) == "float"
    assert sorted(spec.channelnames) == sorted(
        f"CryptoObject{i:02d}.{c}" for i in range(3) for c in "RGBA"
    )
    assert (spec.x, spec.y, spec.width, spec.height) == (2, 3, 90, 60)
    assert (spec.full_x, spec.full_y, spec.full_width, spec.full_height) == (0, 0, 100, 70)
    assert spec.get_float_attribute("PixelAspectRatio") == 2.0
