"""Pure-Python Cryptomatte decoder (PRD 10.1 acceptance test, and for checking deliveries).

Rebuilds each object's matte from a Cryptomatte EXR using only its header metadata and
pixels. It deliberately does not import the writer, so it checks the file, not the code.

uv run python tools/decode_crypto.py shot_CryptoObject.1001.exr
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np
import OpenImageIO as oiio


def _hex_to_id(hex_hash: str) -> np.float32:
    """Manifest hex (raw hash) to the pixel float, with the uint32_to_float32 exponent fix."""
    h = int(hex_hash, 16)
    if (h >> 23) & 0xFF in (0, 255):
        h ^= 1 << 23
    return np.float32(struct.unpack("<f", struct.pack("<I", h))[0])


def decode(path: Path, layer: str | None = None) -> dict[str, np.ndarray]:
    """{object name: (H, W) coverage over the data window} for one Cryptomatte layer."""
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise OSError(f"cannot open {path}: {oiio.geterror()}")
    try:
        spec = inp.spec()
        attrs = {a.name: a.value for a in spec.extra_attribs}
        keys = {k.split("/")[1] for k in attrs if k.startswith("cryptomatte/")}
        key = next(
            (k for k in sorted(keys) if layer is None or attrs[f"cryptomatte/{k}/name"] == layer),
            None,
        )
        if key is None:
            raise KeyError(f"{path}: no cryptomatte layer {layer or ''}")
        name = str(attrs[f"cryptomatte/{key}/name"])
        if attrs.get(f"cryptomatte/{key}/hash") != "MurmurHash3_32":
            raise ValueError("unsupported hash")
        if attrs.get(f"cryptomatte/{key}/conversion") != "uint32_to_float32":
            raise ValueError("unsupported conversion")
        manifest: dict[str, str] = json.loads(str(attrs[f"cryptomatte/{key}/manifest"]))
        pixels = np.asarray(inp.read_image(0, 0, 0, spec.nchannels, "float"))
        pixels = pixels.reshape(spec.height, spec.width, spec.nchannels)
    finally:
        inp.close()
    chans = list(spec.channelnames)
    pairs = []
    for i in range(100):
        rank = f"{name}{i:02d}"
        if f"{rank}.R" not in chans:
            break
        for id_c, cov_c in (("R", "G"), ("B", "A")):
            pairs.append((chans.index(f"{rank}.{id_c}"), chans.index(f"{rank}.{cov_c}")))
    out: dict[str, np.ndarray] = {}
    for obj, hex_hash in manifest.items():
        target = _hex_to_id(hex_hash)
        matte = np.zeros((spec.height, spec.width), np.float32)
        for id_i, cov_i in pairs:
            matte += np.where(pixels[..., id_i] == target, pixels[..., cov_i], 0.0)
        out[obj] = matte
    return out


def main() -> None:
    for name, matte in decode(Path(sys.argv[1])).items():
        print(f"{name:30} coverage sum {matte.sum():12.2f}  max {matte.max():.4f}")


if __name__ == "__main__":
    main()
