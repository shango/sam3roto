"""PERFORMANCE 4 to 8: the control schema and the presets."""

import re

import pytest

from sam3roto.perf import presets
from sam3roto.perf.schema import (
    CONTROLS,
    GROUPS,
    MODES,
    PRESETS,
    control,
    for_mode,
    unavailable,
)


def test_every_control_is_fully_described() -> None:
    """FR-PRF-02: label, help, range, apply, level, group, and a valid Balanced value."""
    assert len({c.key for c in CONTROLS}) == len(CONTROLS)
    assert len({c.id for c in CONTROLS}) == len(CONTROLS)
    for c in CONTROLS:
        assert re.fullmatch(r"PRF-(G|R|S|M|3[VGRFM])\d\d(\.[a-z]+)?", c.id), c.id
        assert re.fullmatch(r"[a-z][a-z0-9_]*", c.key), c.key
        assert c.label and c.help.endswith("."), c.key
        assert c.range_text, c.key
        assert c.apply in ("live", "next_job", "restart")
        assert c.level in ("machine", "project")
        assert c.mode in ("shared", *MODES)
        assert c.group in GROUPS
        assert c.validate(c.default) == c.default, c.key
        if c.kind in ("int", "float"):
            assert c.lo is not None and c.hi is not None and c.lo <= c.hi, c.key


def test_user_facing_text_has_no_em_dashes() -> None:
    """Working agreement 8."""
    for c in CONTROLS:
        assert "\u2014" not in c.label + c.help + c.range_text, c.key


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("preset", PRESETS)
def test_every_preset_has_a_valid_value_for_every_control(mode: str, preset: str) -> None:
    """FR-PRF-01."""
    values = presets.preset_values(mode, preset)
    assert set(values) == {c.key for c in for_mode(mode)}
    for key, value in values.items():
        assert control(key).validate(value) == value


def test_modes_show_their_controls_plus_shared() -> None:
    roto, three_d = for_mode("roto"), for_mode("3d")
    assert {c.mode for c in roto} == {"shared", "roto"}
    assert {c.mode for c in three_d} == {"shared", "3d"}
    assert {c.key for c in roto} & {c.key for c in three_d} == {
        c.key for c in CONTROLS if c.mode == "shared"
    }
    with pytest.raises(ValueError):
        for_mode("paint")


def test_preset_tables_match_performance_8() -> None:
    p = presets.preset_values
    assert p("roto", "balanced")["chunk_len"] == 200 and p("roto", "low_vram")["chunk_len"] == 80
    assert p("roto", "fast")["store_logits"] is False and p("roto", "fast")["solver_max_nfev"] == 25
    assert p("roto", "quality")["max_objects"] == 32
    assert p("3d", "quality")["views"] == 12 and p("3d", "fast")["geometry_model"] == "off"
    assert p("3d", "low_vram")["geometry_model"] == "da3_small"
    for mode in MODES:  # torch.compile stays off until measured on Windows
        assert not any(p(mode, preset)["compile"] for preset in PRESETS)


def test_low_vram_forces_exclusive_residency() -> None:
    for mode in MODES:
        assert presets.preset_values(mode, "low_vram")["gpu_residency"] == "exclusive"
    assert presets.preset_values("3d", "low_vram")["unload_geometry"] is True


def test_unavailable_preset_values_fall_back_to_balanced() -> None:
    """PERFORMANCE 8: Quality uses a baked UV texture if available, else vertex color."""
    assert presets.preset_values("3d", "quality", set())["color_output"] == "vertex"
    assert presets.preset_values("3d", "quality", {"baked_uv"})["color_output"] == "baked_uv"


def test_capability_gating_reasons() -> None:
    """FR-PRF-03."""
    fa3 = control("use_fa3")
    assert "Hopper" in (unavailable(fa3, True, set()) or "")
    assert unavailable(fa3, True, {"fa3"}) is None
    geo = control("geometry_model")
    assert "approval" in (unavailable(geo, "da3_large", set()) or "")
    assert unavailable(geo, "da3_base", set()) is None
    assert unavailable(control("matte_chunk_frames"), 121, set()) is not None


@pytest.mark.parametrize(
    ("key", "good", "bad"),
    [
        ("store_logits", [True, False], [1, "on", None]),
        ("chunk_len", [40, 200, 500], [39, 501, 200.0, True, "200"]),
        ("mask_threshold", [0.3, 0.5, 0.7, 1 - 0.5], [0.29, 0.71, "0.5", float("nan")]),
        ("flow_quality", ["fast", "medium"], ["slow", 1]),
        ("texture_size", [512, 4096], [1000, "1024", 1024.0]),
        ("matte_chunk_frames", [25, 121, 33], [120, 24, 129]),
        ("geometry_res", [336, 504, 1008], [500, 1022]),
        ("matte_max_size", ["1280x704", "1920x1088", "32x32"], ["1280x700", "2048x704", "1280", 5]),
        ("solver_max_nfev", [0, 10, 500], [5, 501, -1]),
        ("seed", [-1, 0, 42], [-2]),
        ("cache_root", ["", "D:/cache"], [3]),
    ],
)
def test_validate(key: str, good: list[object], bad: list[object]) -> None:
    c = control(key)
    for v in good:
        c.validate(v)
    for v in bad:
        with pytest.raises(ValueError):
            c.validate(v)


@pytest.mark.parametrize(
    ("key", "text", "value"),
    [
        ("store_logits", "off", False),
        ("store_logits", "On", True),
        ("chunk_len", "120", 120),
        ("mask_threshold", "0.45", 0.45),
        ("vram_reserve_gb", "2", 2.0),
        ("flow_quality", "fast", "fast"),
        ("texture_size", "2048", 2048),
        ("matte_max_size", "1920x1088", "1920x1088"),
        ("cache_root", "D:/fast cache", "D:/fast cache"),
        ("PRF-R02", "80", 80),
    ],
)
def test_cli_parse_every_field_type(key: str, text: str, value: object) -> None:
    """FR-PRF-11: `--set key=value` for every field type, by key or PRF ID."""
    assert control(key).parse(text) == value


@pytest.mark.parametrize(
    ("key", "text"),
    [
        ("chunk_len", "abc"),
        ("chunk_len", "1e3"),
        ("store_logits", "maybe"),
        ("mask_threshold", "x"),
    ],
)
def test_cli_parse_refuses_bad_text(key: str, text: str) -> None:
    with pytest.raises(ValueError, match=key):
        control(key).parse(text)


def test_unknown_setting() -> None:
    with pytest.raises(KeyError):
        control("turbo")
