"""EXR read and write through OpenImageIO (FR-PRJ-02, FR-PRJ-03).

Windows are (x0, y0, x1, y1), inclusive, in plate pixels with origin top-left and y down,
the same convention as `project.json`.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import OpenImageIO as oiio

Window = tuple[int, int, int, int]
RGB_DEFAULT = "R,G,B"


@dataclass(frozen=True)
class PartInfo:
    name: str
    channels: tuple[str, ...]
    data_window: Window
    display_window: Window
    pixel_aspect: float


@dataclass(frozen=True)
class ExrInfo:
    parts: tuple[PartInfo, ...]

    @property
    def first(self) -> PartInfo:
        return self.parts[0]

    def rgb_sources(self) -> list[str]:
        """Selectable RGB sources: `R,G,B` style for part 0, `<part>:<layer>.R,...` otherwise."""
        out = []
        for i, part in enumerate(self.parts):
            for layer in _rgb_layers(part.channels):
                names = ",".join(f"{layer}{c}" for c in "RGB")
                out.append(names if i == 0 else f"{part.name}:{names}")
        return out


@dataclass
class ExrChannels:
    """Channels to write. `formats` maps channel name to 'half' or 'float' (default 'half')."""

    data: Mapping[str, np.ndarray]
    formats: Mapping[str, str] = field(default_factory=dict)


def _rgb_layers(channels: tuple[str, ...]) -> list[str]:
    """Layer prefixes ('' or 'diffuse.') that have R, G and B channels."""
    names = set(channels)
    prefixes = {c[:-1] for c in channels if c.endswith(("R", "G", "B"))}
    return sorted(p for p in prefixes if all(f"{p}{c}" in names for c in "RGB"))


def _windows(spec: oiio.ImageSpec) -> tuple[Window, Window]:
    data = (spec.x, spec.y, spec.x + spec.width - 1, spec.y + spec.height - 1)
    disp = (
        spec.full_x,
        spec.full_y,
        spec.full_x + spec.full_width - 1,
        spec.full_y + spec.full_height - 1,
    )
    return data, disp


def _open(path: Path) -> oiio.ImageInput:
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise OSError(f"cannot open {path}: {oiio.geterror()}")
    return inp


def probe(path: Path) -> ExrInfo:
    """Read header metadata of every part."""
    inp = _open(path)
    try:
        parts = []
        sub = 0
        while inp.seek_subimage(sub, 0):
            spec = inp.spec()
            data, disp = _windows(spec)
            parts.append(
                PartInfo(
                    name=str(spec.getattribute("name") or f"part{sub}"),
                    channels=tuple(spec.channelnames),
                    data_window=data,
                    display_window=disp,
                    pixel_aspect=float(spec.getattribute("PixelAspectRatio") or 1.0),
                )
            )
            sub += 1
        return ExrInfo(tuple(parts))
    finally:
        inp.close()


def data_size(path: Path, rgb_source: str = RGB_DEFAULT) -> tuple[int, int]:
    """Width and height of what `read_rgb` returns: the data window of the source's part,
    from the header alone."""
    part_name = rgb_source.rpartition(":")[0]
    for i, part in enumerate(probe(path).parts):
        if (not part_name and i == 0) or part.name == part_name:
            x0, y0, x1, y1 = part.data_window
            return x1 - x0 + 1, y1 - y0 + 1
    raise KeyError(f"{path}: no part named {part_name!r}")


def read_rgb(path: Path, rgb_source: str = RGB_DEFAULT, fmt: str = "float") -> np.ndarray:
    """Read the data window of the chosen RGB source as (H, W, 3) float32 or float16."""
    part_name, _, names = rgb_source.rpartition(":")
    wanted = names.split(",")
    inp = _open(path)
    try:
        sub = 0
        while inp.seek_subimage(sub, 0):
            spec = inp.spec()
            this_name = str(spec.getattribute("name") or f"part{sub}")
            if (not part_name and sub == 0) or this_name == part_name:
                chans = list(spec.channelnames)
                missing = [c for c in wanted if c not in chans]
                if missing:
                    raise KeyError(f"{path}: channels {missing} not in {chans}")
                pixels = inp.read_image(sub, 0, 0, spec.nchannels, fmt)
                if pixels is None:
                    raise OSError(f"cannot read {path}: {inp.geterror()}")
                pixels = np.asarray(pixels).reshape(spec.height, spec.width, spec.nchannels)
                return np.ascontiguousarray(pixels[..., [chans.index(c) for c in wanted]])
            sub += 1
        raise KeyError(f"{path}: no part named {part_name!r}")
    finally:
        inp.close()


def write_exr(
    path: Path,
    channels: ExrChannels,
    data_window: Window,
    display_window: Window,
    pixel_aspect: float = 1.0,
    attributes: Mapping[str, str] | None = None,
    compression: str = "zip",
) -> None:
    """Write a single-part scanline EXR. Arrays are (H, W) matching the data window."""
    names = list(channels.data)
    x0, y0, x1, y1 = data_window
    w, h = x1 - x0 + 1, y1 - y0 + 1
    for n, a in channels.data.items():
        if a.shape != (h, w):
            raise ValueError(f"channel {n} shape {a.shape} != data window {(h, w)}")
    fmts = [channels.formats.get(n, "half") for n in names]
    # OIIO ignores `channelformats` when they are all equal, so a uniform format must be the
    # spec's own format.
    uniform = len(set(fmts)) == 1
    spec = oiio.ImageSpec(w, h, len(names), fmts[0] if uniform else "float")
    spec.channelnames = tuple(names)
    if not uniform:
        spec.channelformats = tuple(oiio.TypeDesc(f) for f in fmts)
    spec.x, spec.y = x0, y0
    fx0, fy0, fx1, fy1 = display_window
    spec.full_x, spec.full_y = fx0, fy0
    spec.full_width, spec.full_height = fx1 - fx0 + 1, fy1 - fy0 + 1
    spec.attribute("compression", compression)
    spec.attribute("PixelAspectRatio", float(pixel_aspect))
    for k, v in (attributes or {}).items():
        spec.attribute(k, v)
    pixels = np.stack([np.asarray(channels.data[n], dtype=np.float32) for n in names], axis=-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = oiio.ImageOutput.create(str(path))
    if out is None:
        raise OSError(f"cannot create {path}: {oiio.geterror()}")
    try:
        if not out.open(str(path), spec):
            raise OSError(f"cannot open {path} for write: {out.geterror()}")
        if not out.write_image(pixels):
            raise OSError(f"cannot write {path}: {out.geterror()}")
    finally:
        out.close()


def write_rgb(path: Path, rgb: np.ndarray, fmt: str = "half") -> None:
    """Convenience: write (H, W, 3) linear RGB with matching data and display windows."""
    h, w = rgb.shape[:2]
    win = (0, 0, w - 1, h - 1)
    data = {c: rgb[..., i] for i, c in enumerate("RGB")}
    write_exr(path, ExrChannels(data, dict.fromkeys(data, fmt)), win, win)
