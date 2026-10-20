"""Model-input color transform (PRD section 6).

Turns scene-linear sRGB plate pixels into the display-referred 8-bit sRGB frames
SAM receives. Pure numpy, no global state. The plate data is never modified.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

JPEG_QUALITY = 95
SAMPLE_FRAMES = 24
GAIN_MIN = 2.0**-8
GAIN_MAX = 2.0**8
REC709_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
# PRD 6 parameter table: the artist controls' ranges (the Color tab reads them too).
COLOR_RANGES = {"w": (0.5, 1.0), "ev": (-4.0, 4.0), "knee": (0.5, 0.95)}


@dataclass(frozen=True)
class ColorParams:
    """Artist controls stored in the `project.json` color block."""

    w: float = 0.9  # exposure target, 0.5 to 1.0
    ev: float = 0.0  # exposure offset, -4 to +4
    knee: float = 0.8  # rolloff knee, 0.5 to 0.95
    long_edge: int = 2048  # long-edge cap in px

    def __post_init__(self) -> None:
        for name, (lo, hi) in COLOR_RANGES.items():
            v = getattr(self, name)
            if not lo <= v <= hi:
                raise ValueError(f"{name} must be in [{lo:g}, {hi:g}], got {v}")
        if self.long_edge < 1024:
            raise ValueError(f"long_edge must be at least 1024, got {self.long_edge}")


def sanitize(rgb: np.ndarray) -> np.ndarray:
    """Step 1: non-finite values become 0, negatives clamp to 0."""
    out = np.nan_to_num(rgb.astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(out, 0.0, out=out)
    return out


def sample_frame_indices(frame_count: int, n: int = SAMPLE_FRAMES) -> list[int]:
    """Up to `n` frame indices spread evenly across the shot, first and last included."""
    if frame_count <= n:
        return list(range(frame_count))
    return sorted({round(i) for i in np.linspace(0, frame_count - 1, n)})


def compute_gain(frames: Sequence[np.ndarray], w: float = 0.9, ev: float = 0.0) -> float:
    """Step 2: shot-wide gain from the 99th percentile of Rec.709 luminance.

    `frames` are the sampled plate frames (H, W, 3). Returns g including the 2^ev offset.
    """
    lum = np.concatenate([(sanitize(f) @ REC709_LUMA).ravel() for f in frames])
    p99 = float(np.percentile(lum, 99))
    base = GAIN_MAX if p99 <= 0.0 else float(np.clip(w / p99, GAIN_MIN, GAIN_MAX))
    return base * 2.0**ev


def rescale_gain(gain: float, old_ev: float, new_ev: float) -> float:
    """The gain for a new exposure offset without reading frames (decision 0013 item 3):
    2^ev multiplies after the clamp, so this equals `compute_gain` at `new_ev`."""
    return gain * 2.0 ** (new_ev - old_ev)


def rolloff(v: np.ndarray, knee: float) -> np.ndarray:
    """Step 3: values above the knee compress smoothly toward 1."""
    span = 1.0 - knee
    over = np.maximum(v - knee, 0.0)
    return np.where(v <= knee, v, knee + span * (1.0 - np.exp(-over / span)))


def srgb_encode(v: np.ndarray) -> np.ndarray:
    """Step 4a: piecewise IEC 61966-2-1 transfer function."""
    v = np.asarray(v, dtype=np.float32)
    lin = 12.92 * v
    gam = 1.055 * np.power(np.maximum(v, 0.0031308), 1.0 / 2.4) - 0.055
    return np.where(v <= 0.0031308, lin, gam)


def to_model_uint8(rgb: np.ndarray, gain: float, knee: float) -> np.ndarray:
    """Steps 1 to 4: linear plate RGB (H, W, 3) to the uint8 sRGB frame SAM receives."""
    v = rolloff(sanitize(rgb) * np.float32(gain), knee)
    return np.round(np.clip(srgb_encode(v), 0.0, 1.0) * 255.0).astype(np.uint8)


def model_lut(gain: float, knee: float) -> np.ndarray:
    """Steps 1 to 4 tabulated for every float16 bit pattern: (65536,) uint8.

    For a fixed gain and knee the transform is per channel, so a half plate maps exactly
    through this table; float32 plates are rounded to half first (error far below 1/255).
    `to_model_uint8` stays the reference implementation.
    """
    every_half = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)
    return to_model_uint8(every_half, gain, knee)


def apply_lut(rgb: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Fast path of `to_model_uint8` using a table from `model_lut`."""
    half = rgb if rgb.dtype == np.float16 else rgb.astype(np.float16)
    return lut[half.view(np.uint16)]


def model_scale(width: int, height: int, long_edge: int) -> float:
    """Scale from plate pixels to model-frame pixels (<= 1, never upscales)."""
    return min(1.0, long_edge / max(width, height))


def transform_hash(
    plate_pattern: str,
    first: int,
    last: int,
    rgb_source: str,
    params: ColorParams,
    gain: float,
) -> str:
    """SHA-1 identifying a model-frame cache folder (PRD 6)."""
    payload = {
        "plate": plate_pattern,
        "first": first,
        "last": last,
        "rgb_source": rgb_source,
        "params": asdict(params),
        "gain": gain,
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
