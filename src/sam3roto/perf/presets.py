"""Preset tables (PERFORMANCE 8, FR-PRF-01): `presets.toml`, checked against the schema."""

import tomllib
from functools import cache
from importlib import resources
from typing import Any

from sam3roto.perf.schema import MODES, PRESETS, Control, control, for_mode, unavailable

# Low VRAM always forces these, whatever the overrides say (PERFORMANCE 8).
FORCED: dict[str, dict[str, Any]] = {
    "low_vram": {"gpu_residency": "exclusive", "unload_geometry": True}
}


@cache
def tables() -> dict[str, dict[str, dict[str, Any]]]:
    """mode -> preset -> the values that differ from Balanced (the schema defaults)."""
    text = resources.files("sam3roto.perf").joinpath("presets.toml").read_text(encoding="utf-8")
    raw = tomllib.loads(text)
    if unknown := set(raw) - set(MODES):
        raise ValueError(f"presets.toml: unknown modes {sorted(unknown)}")
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for mode in MODES:
        if unknown := set(raw.get(mode, {})) - set(PRESETS):
            raise ValueError(f"presets.toml: unknown presets {sorted(unknown)} in {mode}")
        out[mode] = {}
        for preset in PRESETS:
            table = raw.get(mode, {}).get(preset)
            if table is None:
                raise ValueError(f"presets.toml: missing [{mode}.{preset}]")
            values = {}
            for key, value in table.items():
                c = control(key)
                if c.mode not in ("shared", mode):
                    raise ValueError(f"presets.toml: {key} is a {c.mode} control, not {mode}")
                values[key] = c.validate(value)
            out[mode][preset] = values
    return out


def check_preset(preset: str) -> None:
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {', '.join(PRESETS)}, not {preset!r}")


def preset_value(mode: str, preset: str, c: Control, capabilities: set[str] | None = None) -> Any:
    """A control's value in a preset. With `capabilities`, a value the worker cannot use
    falls back to Balanced (Quality's baked UV texture is vertex color until C0's baker)."""
    check_preset(preset)
    forced = FORCED.get(preset, {})
    if c.key in forced:
        return forced[c.key]
    value = tables()[mode][preset].get(c.key, c.default)
    if capabilities is not None and unavailable(c, value, capabilities):
        return c.default
    return value


def preset_values(mode: str, preset: str, capabilities: set[str] | None = None) -> dict[str, Any]:
    """Every control the mode shows, at the preset's values."""
    return {c.key: preset_value(mode, preset, c, capabilities) for c in for_mode(mode)}
