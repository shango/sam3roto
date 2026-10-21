"""FR-COL-01: model-input color transform matches reference values to 1/255."""

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest

from sam3roto.io.model_input import (
    COLOR_RANGES,
    GAIN_MAX,
    GAIN_MIN,
    REC709_LUMA,
    ColorParams,
    GainMeter,
    apply_lut,
    compute_gain,
    model_lut,
    model_scale,
    rescale_gain,
    rolloff,
    sample_frame_indices,
    sanitize,
    srgb_encode,
    to_model_uint8,
    transform_hash,
)


def test_sanitize_nonfinite_and_negative() -> None:
    x = np.array([np.nan, np.inf, -np.inf, -0.5, 0.25], dtype=np.float32)
    assert sanitize(x).tolist() == [0.0, 0.0, 0.0, 0.0, 0.25]


def test_sanitize_does_not_modify_input() -> None:
    x = np.array([-1.0, np.nan], dtype=np.float32)
    sanitize(x)
    assert x[0] == -1.0 and np.isnan(x[1])


@pytest.mark.parametrize(
    ("linear", "encoded"),
    [
        (0.0, 0.0),
        (0.0031308, 0.04045),
        (0.18, 0.4613561),
        (0.5, 0.7353570),
        (1.0, 1.0),
    ],
)
def test_srgb_encode_reference(linear: float, encoded: float) -> None:
    assert float(srgb_encode(np.array(linear))) == pytest.approx(encoded, abs=1e-5)


def test_rolloff_identity_below_knee_and_bounded_above() -> None:
    v = np.linspace(0, 0.8, 50)
    np.testing.assert_allclose(rolloff(v, 0.8), v)
    hi = rolloff(np.array([0.81, 1.0, 5.0, 50.0, 1e6]), 0.8)
    assert np.all(np.diff(hi) >= 0) and np.all(hi < 1.0 + 1e-12) and np.all(hi > 0.8)


def test_rolloff_is_c1_at_knee() -> None:
    k, eps = 0.8, 1e-6
    slope = (rolloff(np.array(k + eps), k) - rolloff(np.array(k), k)) / eps
    assert float(slope) == pytest.approx(1.0, abs=1e-4)


def test_gain_maps_p99_to_target() -> None:
    frame = np.full((10, 10, 3), 2.0, dtype=np.float32)
    assert compute_gain([frame], w=0.9) == pytest.approx(0.45)
    assert compute_gain([frame], w=0.9, ev=1.0) == pytest.approx(0.9)


def test_gain_clamps() -> None:
    dark = np.full((4, 4, 3), 1e-6, dtype=np.float32)
    bright = np.full((4, 4, 3), 1e6, dtype=np.float32)
    black = np.zeros((4, 4, 3), dtype=np.float32)
    assert compute_gain([dark]) == GAIN_MAX
    assert compute_gain([bright]) == GAIN_MIN
    assert compute_gain([black]) == GAIN_MAX


def test_gain_uses_rec709_luminance() -> None:
    # Pure green at 1.0 has Y = 0.7152.
    frame = np.zeros((4, 4, 3), dtype=np.float32)
    frame[..., 1] = 1.0
    assert compute_gain([frame], w=0.9) == pytest.approx(0.9 / 0.7152, rel=1e-5)


def test_to_model_uint8_reference_values() -> None:
    # gain 1, knee 0.8: 0.18 -> 118, 0.5 -> 188, 0 -> 0, huge -> 255, nan -> 0.
    rgb = np.array([[[0.18, 0.5, 0.0], [1e9, np.nan, -3.0]]], dtype=np.float32)
    out = to_model_uint8(rgb, gain=1.0, knee=0.8)
    assert out.dtype == np.uint8
    assert out.tolist() == [[[118, 188, 0], [255, 0, 0]]]


def test_to_model_uint8_rolloff_above_knee() -> None:
    # v = 1.0, k = 0.8: v' = 0.8 + 0.2 * (1 - e^-1) = 0.926424; sRGB -> 0.966935 -> 246.57 -> 247.
    out = to_model_uint8(np.full((1, 1, 3), 1.0, dtype=np.float32), gain=1.0, knee=0.8)
    assert out[0, 0].tolist() == [247, 247, 247]


def test_sample_frame_indices() -> None:
    assert sample_frame_indices(5) == [0, 1, 2, 3, 4]
    idx = sample_frame_indices(300)
    assert len(idx) == 24 and idx[0] == 0 and idx[-1] == 299


def test_model_scale_never_upscales() -> None:
    assert model_scale(4096, 2160, 2048) == 0.5
    assert model_scale(1920, 1080, 2048) == 1.0


def test_color_params_ranges() -> None:
    with pytest.raises(ValueError):
        ColorParams(knee=0.99)
    with pytest.raises(ValueError):
        ColorParams(ev=5)


def test_color_ranges_are_declared_once() -> None:
    """PRD 6 table; the Color tab reads its limits from here (FR-COL-02)."""
    assert COLOR_RANGES == {"w": (0.5, 1.0), "ev": (-4.0, 4.0), "knee": (0.5, 0.95)}
    for name, (lo, hi) in COLOR_RANGES.items():
        for ok in (lo, hi):
            kw: dict[str, Any] = {name: ok}
            ColorParams(**kw)
        with pytest.raises(ValueError):
            kw = {name: hi + 0.01}
            ColorParams(**kw)


@pytest.mark.parametrize(("old", "new"), [(0.0, 1.0), (0.5, -1.25), (-4.0, 4.0), (2.0, 2.0)])
def test_ev_change_rescales_the_gain_exactly(old: float, new: float) -> None:
    """FR-COL-02, decision 0013 item 3: EV multiplies after the clamp, so a new EV needs no
    frames read, also when the base gain is clamped."""
    rng = np.random.default_rng(3)
    for frame in (rng.random((8, 8, 3)).astype(np.float32), np.zeros((4, 4, 3), np.float32)):
        g = compute_gain([frame], 0.9, old)
        assert rescale_gain(g, old, new) == pytest.approx(
            compute_gain([frame], 0.9, new), rel=1e-12
        )


def test_transform_hash_changes_with_params() -> None:
    a = transform_hash("p.####.exr", 1001, 1100, "R,G,B", ColorParams(), 1.0)
    b = transform_hash("p.####.exr", 1001, 1100, "R,G,B", ColorParams(ev=1.0), 1.0)
    assert a != b and len(a) == 40
    assert a == transform_hash("p.####.exr", 1001, 1100, "R,G,B", ColorParams(), 1.0)


@pytest.mark.parametrize(("gain", "knee"), [(1.0, 0.8), (0.37, 0.5), (12.0, 0.95)])
def test_lut_matches_reference_for_half(gain: float, knee: float) -> None:
    """FR-COL-01: the fast path is exact for half plates."""
    every = np.arange(65536, dtype=np.uint16).view(np.float16).reshape(256, 256, 1)
    rgb = np.repeat(every, 3, axis=2)
    ref = to_model_uint8(rgb.astype(np.float32), gain, knee)
    np.testing.assert_array_equal(apply_lut(rgb, model_lut(gain, knee)), ref)


def test_lut_within_one_step_for_float32() -> None:
    """FR-COL-01: float32 plates through the table stay within 1/255 of the reference."""
    rng = np.random.default_rng(1)
    rgb = rng.lognormal(-2.0, 2.0, (200, 300, 3)) * rng.choice([-1, 1], (200, 300, 3))
    rgb = rgb.astype(np.float32)
    rgb[0, 0] = [np.nan, np.inf, -np.inf]
    ref = to_model_uint8(rgb, 1.3, 0.8).astype(int)
    fast = apply_lut(rgb, model_lut(1.3, 0.8)).astype(int)
    assert np.abs(fast - ref).max() <= 1


def _numpy_gain(frames: list[np.ndarray], w: float = 0.9, ev: float = 0.0) -> float:
    """Step 2 as `compute_gain` was first written: every luminance value at once."""
    lum = np.concatenate([(sanitize(f) @ REC709_LUMA).ravel() for f in frames])
    p99 = float(np.percentile(lum, 99))
    base = GAIN_MAX if p99 <= 0.0 else float(np.clip(w / p99, GAIN_MIN, GAIN_MAX))
    return base * 2.0**ev


def _pixels(frames: list[np.ndarray]) -> int:
    return sum(f.shape[0] * f.shape[1] for f in frames)


@pytest.mark.parametrize("seed", range(12))
def test_gain_meter_p99_is_numpy_percentile_to_the_bit(seed: int) -> None:
    """FR-COL-01, decision 0015 item 1: frames merged one at a time, in any order, keeping
    only the brightest 1%, give exactly np.percentile's P99 (ties, zeros, bad values)."""
    rng = np.random.default_rng(seed)
    frames = []
    for _ in range(int(rng.integers(1, 7))):
        shape = (int(rng.integers(1, 60)), int(rng.integers(1, 70)), 3)
        frames.append(rng.lognormal(-2.0, 1.5, shape).astype(np.float32))
    if seed % 2:  # many ties
        frames = [np.round(f * 4) / 4 for f in frames]
    if seed % 3 == 0:
        frames[0][0, 0] = [np.nan, -1.0, np.inf]
    meter = GainMeter(_pixels(frames))
    for i in rng.permutation(len(frames)):
        meter.add(frames[i])
    lum = np.concatenate([(sanitize(f) @ REC709_LUMA).ravel() for f in frames])
    assert meter.p99() == float(np.percentile(lum, 99))
    assert meter.gain(0.9, 0.5) == _numpy_gain(frames, 0.9, 0.5)


@pytest.mark.parametrize("shape", [(1, 1, 3), (1, 2, 3), (3, 1, 3), (101, 1, 3)])
def test_gain_meter_tiny_frames(shape: tuple[int, int, int]) -> None:
    rng = np.random.default_rng(1)
    frame = rng.random(shape, dtype=np.float32)
    meter = GainMeter(shape[0] * shape[1])
    meter.add(frame)
    assert meter.gain() == _numpy_gain([frame])


def test_gain_meter_large_frames_from_threads() -> None:
    """Decision 0015 item 1: the reading threads add frames as they finish."""
    rng = np.random.default_rng(3)
    frames = [rng.lognormal(-1.0, 1.0, (240, 320, 3)).astype(np.float32) for _ in range(8)]
    meter = GainMeter(_pixels(frames))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(meter.add, frames))
    assert meter.gain() == _numpy_gain(frames)
    assert compute_gain(frames) == _numpy_gain(frames)


def test_gain_meter_needs_every_pixel_it_was_promised() -> None:
    meter = GainMeter(10)
    meter.add(np.ones((2, 3, 3), np.float32))
    with pytest.raises(ValueError, match="6 of 10"):
        meter.p99()
    with pytest.raises(ValueError, match="more than"):
        meter.add(np.ones((2, 3, 3), np.float32))
