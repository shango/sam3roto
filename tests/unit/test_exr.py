"""FR-PRJ-02, FR-PRJ-03: EXR metadata and RGB source selection."""

from pathlib import Path

import numpy as np
import OpenImageIO as oiio
import pytest

from sam3roto.io.exr import ExrChannels, probe, read_rgb, write_exr, write_rgb


def test_rgb_roundtrip_half(tmp_path: Path) -> None:
    rgb = np.random.default_rng(0).random((12, 20, 3)).astype(np.float32) * 50
    p = tmp_path / "a.exr"
    write_rgb(p, rgb)
    out = read_rgb(p)
    assert out.shape == (12, 20, 3) and out.dtype == np.float32
    np.testing.assert_allclose(out, rgb.astype(np.float16), rtol=1e-3)


@pytest.mark.parametrize("fmt", ["half", "float"])
def test_uniform_channel_format_is_written(tmp_path: Path, fmt: str) -> None:
    """All channels the same format: the file stores that format (alpha is HALF, PRD 10.2)."""
    a = np.zeros((2, 3), np.float32)
    win = (0, 0, 2, 1)
    write_exr(tmp_path / "u.exr", ExrChannels({"A": a}, {"A": fmt}), win, win)
    spec = oiio.ImageInput.open(str(tmp_path / "u.exr")).spec()
    assert str(spec.format) == fmt


def test_per_channel_formats_and_windows(tmp_path: Path) -> None:
    p = tmp_path / "b.exr"
    a = np.full((4, 6), 1.0 / 3.0, dtype=np.float32)
    write_exr(
        p,
        ExrChannels({"id": a, "A": a}, {"id": "float", "A": "half"}),
        data_window=(10, 20, 15, 23),
        display_window=(0, 0, 99, 49),
        pixel_aspect=2.0,
        attributes={"cryptomatte/abc1234/name": "CryptoObject"},
    )
    info = probe(p)
    part = info.first
    assert part.data_window == (10, 20, 15, 23)
    assert part.display_window == (0, 0, 99, 49)
    assert part.pixel_aspect == 2.0
    inp = oiio.ImageInput.open(str(p))
    spec = inp.spec()
    fmts = dict(zip(spec.channelnames, [str(t) for t in spec.channelformats], strict=True))
    assert fmts == {"id": "float", "A": "half"}
    assert spec.getattribute("cryptomatte/abc1234/name") == "CryptoObject"
    assert spec.getattribute("compression") == "zip"
    # OpenEXR stores channels sorted by name, so look them up by name.
    pixels = np.asarray(inp.read_image(0, 0, 0, spec.nchannels, "float")).reshape(-1, 2)
    inp.close()
    assert pixels[0, list(spec.channelnames).index("id")] == np.float32(1.0 / 3.0)


def _write_multipart(path: Path) -> None:
    specs = []
    for name, chans in (
        ("beauty", ("R", "G", "B")),
        ("aovs", ("diffuse.R", "diffuse.G", "diffuse.B", "Z")),
    ):
        s = oiio.ImageSpec(4, 2, len(chans), "float")
        s.channelnames = chans
        s.attribute("name", name)
        specs.append(s)
    out = oiio.ImageOutput.create(str(path))
    assert out.open(str(path), tuple(specs))
    for i, s in enumerate(specs):
        if i:
            assert out.open(str(path), s, "AppendSubimage")
        data = np.arange(s.nchannels, dtype=np.float32) + 10 * i
        assert out.write_image(np.broadcast_to(data, (2, 4, s.nchannels)).copy())
    out.close()


def test_multipart_sources(tmp_path: Path) -> None:
    p = tmp_path / "mp.exr"
    _write_multipart(p)
    info = probe(p)
    assert [pt.name for pt in info.parts] == ["beauty", "aovs"]
    assert info.rgb_sources() == ["R,G,B", "aovs:diffuse.R,diffuse.G,diffuse.B"]
    assert read_rgb(p)[0, 0].tolist() == [0.0, 1.0, 2.0]
    assert read_rgb(p, "aovs:diffuse.R,diffuse.G,diffuse.B")[0, 0].tolist() == [10.0, 11.0, 12.0]
    with pytest.raises(KeyError):
        read_rgb(p, "R,G,X")
