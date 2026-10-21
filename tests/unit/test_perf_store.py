"""PERFORMANCE 2: machine settings, effective settings, presets, snapshots (FR-PRF-01, 06, 09)."""

import tomllib
from pathlib import Path
from typing import Any

import pytest

from sam3roto.core.project import PlateInfo, Project
from sam3roto.perf import store
from sam3roto.perf.presets import preset_values
from sam3roto.perf.schema import Control, for_mode
from sam3roto.perf.snapshot import settings_hash, snapshot
from sam3roto.perf.store import MachineSettings, effective, load_machine, save_machine


def _project() -> Project:
    return Project(PlateInfo("D:/sh010/plate.####.exr", 1001, 1120, 2048, 1152))


def test_machine_settings_roundtrip(tmp_path: Path) -> None:
    ms = MachineSettings()
    ms.presets["roto"] = "fast"
    ms.overrides.update(loader_threads=8, cache_root="D:/fast cache", vram_reserve_gb=2.0)
    ms.gpu_profile = "rtx_a4500"
    save_machine(ms, tmp_path / "settings.toml")
    back = load_machine(tmp_path / "settings.toml")
    assert back.to_dict() == ms.to_dict() and back.problems == []


def test_missing_file_gives_defaults(tmp_path: Path) -> None:
    ms = load_machine(tmp_path / "nope.toml")
    assert ms.presets == {"roto": "balanced", "3d": "balanced"} and ms.overrides == {}


def test_unknown_keys_from_a_newer_app_are_preserved(tmp_path: Path) -> None:
    """PERFORMANCE 2: unknown keys are preserved on save, never dropped."""
    path = tmp_path / "settings.toml"
    path.write_text(
        "schema_version = 1\n"
        "future_flag = true\n"
        '[presets]\nroto = "quality"\n'
        '[overrides]\nloader_threads = 2\nhologram_mode = "on"\n'
        "[telemetry_free_section]\nnested = { a = 1 }\n",
        encoding="utf-8",
    )
    ms = load_machine(path)
    ms.overrides["overlay_hz"] = 60
    save_machine(ms, path)
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    assert raw["future_flag"] is True and raw["telemetry_free_section"] == {"nested": {"a": 1}}
    assert raw["overrides"] == {"loader_threads": 2, "hologram_mode": "on", "overlay_hz": 60}
    assert raw["presets"]["roto"] == "quality"


def test_migration_chain_runs_and_keeps_unknown_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """PERFORMANCE 2 and working agreement 3: machine settings migrate v1 to vN."""

    def v1_to_v2(d: dict[str, Any]) -> dict[str, Any]:
        d = dict(d, schema_version=2)
        d["overrides"] = {
            ("loader_threads" if k == "threads" else k): v for k, v in d["overrides"].items()
        }
        return d

    monkeypatch.setattr(store, "SETTINGS_VERSION", 2)
    monkeypatch.setattr(store, "MIGRATIONS", {1: v1_to_v2})
    ms = MachineSettings.from_dict({"schema_version": 1, "overrides": {"threads": 6}, "x": [1]})
    assert ms.version == 2 and ms.overrides == {"loader_threads": 6} and ms.extra == {"x": [1]}


def test_a_newer_file_keeps_its_version() -> None:
    assert MachineSettings.from_dict({"schema_version": 7}).to_dict()["schema_version"] == 7


def test_bad_values_are_dropped_with_a_reason() -> None:
    ms = MachineSettings.from_dict(
        {"presets": {"roto": "ludicrous"}, "overrides": {"loader_threads": 99, "chunk_len": 80}}
    )
    assert ms.presets["roto"] == "balanced" and ms.overrides == {}
    assert len(ms.problems) == 3 and any("project setting" in p for p in ms.problems)


def test_effective_levels_and_precedence() -> None:
    p, ms = _project(), MachineSettings()
    assert effective("roto", p, ms) == preset_values("roto", "balanced")
    p.performance["roto"].overrides["chunk_len"] = 120  # output-affecting: from the project
    ms.overrides["loader_threads"] = 8  # speed-only: from the machine
    e = effective("roto", p, ms, job={"PRF-R12": 4})
    assert (e["chunk_len"], e["loader_threads"], e["recondition_every"]) == (120, 8, 4)
    # A preset for one job replaces both levels' presets, under the overrides.
    e = effective("roto", p, ms, job_preset="low_vram")
    assert (e["chunk_len"], e["max_objects"], e["long_edge"]) == (120, 8, 1536)


def test_project_keeps_its_settings_on_another_machine() -> None:
    """PERFORMANCE 2: output-affecting values travel with the project, speed-only do not."""
    p = _project()
    p.performance["roto"].preset = "quality"
    here, there = MachineSettings(), MachineSettings()
    here.presets["roto"] = "quality"
    there.presets["roto"] = "fast"
    a, b = effective("roto", p, here), effective("roto", p, there)
    assert a["chunk_len"] == b["chunk_len"] == 300  # project preset: quality
    assert effective("roto", p, MachineSettings())["proxy_resolution"] == "half"  # balanced
    assert (a["proxy_resolution"], b["proxy_resolution"]) == ("full", "half")  # machine preset


def test_low_vram_forced_values_beat_overrides() -> None:
    ms = MachineSettings(presets={"roto": "low_vram", "3d": "low_vram"})
    ms.overrides.update(gpu_residency="keep_loaded", unload_geometry=False)
    assert effective("roto", None, ms)["gpu_residency"] == "exclusive"
    assert effective("3d", None, ms)["unload_geometry"] is True


def test_preset_roundtrip_select_edit_reset() -> None:
    """FR-PRF-01 and FR-PRF-09: select a preset, edit, reset, equals the preset."""
    p, ms = _project(), MachineSettings()
    store.select_preset("roto", "fast", p, ms)
    fast = effective("roto", p, ms)
    assert fast == preset_values("roto", "fast") and not store.is_custom("roto", p, ms)
    store.set_value("roto", "chunk_len", 64, p, ms)
    store.set_value("roto", "overlay_hz", 15, p, ms)
    assert store.is_custom("roto", p, ms) and effective("roto", p, ms)["chunk_len"] == 64
    store.reset("roto", p, ms, group="Shared")  # per group: only overlay_hz goes back
    e = effective("roto", p, ms)
    assert (e["chunk_len"], e["overlay_hz"]) == (64, 30)
    store.reset("roto", p, ms)
    assert effective("roto", p, ms) == fast and not store.is_custom("roto", p, ms)


def test_set_value_checks_mode_level_and_range() -> None:
    p, ms = _project(), MachineSettings()
    with pytest.raises(ValueError):
        store.set_value("roto", "views", 4, p, ms)  # a 3D control
    with pytest.raises(ValueError):
        store.set_value("roto", "chunk_len", 9999, p, ms)
    with pytest.raises(ValueError):
        store.set_value("roto", "chunk_len", 100, None, ms)  # project level, no project


def _other(c: Control, v: Any) -> Any:
    """A different valid value of the same control."""
    if c.kind == "bool":
        return not v
    if c.choices:
        return next(x for x in c.choices if x != v)
    if c.kind == "size":
        return "640x352"
    if c.kind == "path":
        return v + "/other"
    assert c.lo is not None and c.hi is not None
    if v in c.special:
        return int(c.lo) if c.kind == "int" else float(c.lo)
    step = c.multiple_of or (1 if c.kind == "int" else (c.hi - c.lo) / 10)
    cand = v + step if v + step <= c.hi else v - step
    return int(cand) if c.kind == "int" else float(cand)


@pytest.mark.parametrize("mode", ["roto", "3d"])
def test_snapshot_hash(mode: str) -> None:
    """FR-PRF-06: stable for equal settings, changes for any output-affecting field only."""
    base = preset_values(mode, "balanced")
    h = settings_hash(mode, base)
    assert settings_hash(mode, dict(reversed(list(base.items())))) == h
    assert settings_hash("3d" if mode == "roto" else "roto", base) != h
    for c in for_mode(mode):
        if len(c.choices) == 1:  # ref_view_strategy until C0 lists the other options
            continue
        changed = dict(base, **{c.key: c.validate(_other(c, base[c.key]))})
        assert (settings_hash(mode, changed) != h) == c.output_affecting, c.key


def test_snapshot_contents() -> None:
    s = preset_values("roto", "balanced")
    snap = snapshot("roto", s, {"app": "1.1.0", "torch": "2.10.0+cu128"})
    assert snap["snapshot_version"] == 1 and snap["settings"] == s
    assert snap["settings_hash"] == settings_hash("roto", s)
    assert snap["versions"] == {"app": "1.1.0", "torch": "2.10.0+cu128"}
