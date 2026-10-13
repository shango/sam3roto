"""Machine settings and effective settings (PERFORMANCE 2, FR-PRF-01, FR-PRF-09).

Machine-level controls live in `%LOCALAPPDATA%\\SAM3Roto\\settings.toml`, with the preset
chosen per mode; project-level (output-affecting) controls live in `project.json`'s
`performance` block. A project opened on another machine keeps its own values and takes
the speed-only ones from that machine. "Custom" is not stored: a mode is Custom when it has
overrides on top of its preset.
"""

import os
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sam3roto.core.atomic import write_text_atomic
from sam3roto.core.project import ModePerformance, Project
from sam3roto.perf.presets import FORCED, check_preset, preset_value
from sam3roto.perf.schema import MODES, Control, control, for_mode
from sam3roto.perf.toml_write import dumps

SETTINGS_VERSION = 1
# settings.toml migrations, N -> N + 1 (working agreement 3); none yet.
MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {}
_KNOWN_TOP = ("schema_version", "presets", "gpu", "overrides")


def app_data_dir() -> Path:
    """`%LOCALAPPDATA%\\SAM3Roto` (on the Linux dev box: ~/.local/share/SAM3Roto)."""
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path.home() / ".local" / "share") / "SAM3Roto"


def settings_path() -> Path:
    return app_data_dir() / "settings.toml"


@dataclass
class MachineSettings:
    presets: dict[str, str] = field(default_factory=lambda: dict.fromkeys(MODES, "balanced"))
    overrides: dict[str, Any] = field(default_factory=dict)  # machine-level keys
    gpu_profile: str = ""  # profile name in perf/profiles; empty: detect from the GPU
    extra: dict[str, Any] = field(default_factory=dict)  # top-level keys from a newer app
    version: int = SETTINGS_VERSION
    problems: list[str] = field(default_factory=list)  # values dropped on load, with reasons

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.version,
            "presets": dict(self.presets),
            "gpu": {"profile": self.gpu_profile},
            "overrides": dict(self.overrides),
            **self.extra,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "MachineSettings":
        d = _migrate(dict(d))
        ms = cls(version=max(int(d.get("schema_version", 1)), SETTINGS_VERSION))
        for mode, preset in dict(d.get("presets", {})).items():
            try:
                check_preset(preset)
            except ValueError as e:
                ms.problems.append(f"presets.{mode}: {e}")
                continue
            ms.presets[mode] = preset
        ms.gpu_profile = str(dict(d.get("gpu", {})).get("profile", ""))
        for key, value in dict(d.get("overrides", {})).items():
            try:
                c = control(key)
            except KeyError:
                ms.overrides[key] = value  # from a newer app: kept, never dropped
                continue
            try:
                if c.level != "machine":
                    raise ValueError(f"{key} is a project setting")
                ms.overrides[key] = c.validate(value)
            except ValueError as e:
                ms.problems.append(str(e))
        ms.extra = {k: v for k, v in d.items() if k not in _KNOWN_TOP}
        return ms


def _migrate(d: dict[str, Any]) -> dict[str, Any]:
    v = int(d.get("schema_version", 1))
    while v < SETTINGS_VERSION:
        d = MIGRATIONS[v](d)
        v = int(d["schema_version"])
    return d  # a newer file is read as far as this app understands it, and kept


def load_machine(path: Path | None = None) -> MachineSettings:
    path = path or settings_path()
    if not path.exists():
        return MachineSettings()
    try:
        return MachineSettings.from_dict(tomllib.loads(path.read_text(encoding="utf-8")))
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"{path}: {e}") from None


def save_machine(ms: MachineSettings, path: Path | None = None) -> None:
    path = path or settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, dumps(ms.to_dict()))


def _mode_perf(project: Project | None, mode: str) -> ModePerformance:
    if project is None:
        return ModePerformance()
    return project.performance.setdefault(mode, ModePerformance())


def _overrides(c: Control, mode: str, project: Project | None, ms: MachineSettings) -> dict:
    return _mode_perf(project, mode).overrides if c.output_affecting else ms.overrides


def effective(
    mode: str,
    project: Project | None,
    ms: MachineSettings,
    capabilities: set[str] | None = None,
    job: Mapping[str, Any] | None = None,
    job_preset: str | None = None,
) -> dict[str, Any]:
    """Every control of `mode` at the value a job uses: job override (CLI `--set`), else the
    level's override, else its preset (`job_preset`, the CLI `--preset`, replaces both
    levels' presets). Low VRAM's forced values always win."""
    job = {control(k).key: control(k).validate(v) for k, v in (job or {}).items()}
    if job_preset is not None:
        check_preset(job_preset)
    out: dict[str, Any] = {}
    for c in for_mode(mode):
        preset = job_preset or (
            _mode_perf(project, mode).preset if c.output_affecting else ms.presets[mode]
        )
        over = _overrides(c, mode, project, ms)
        if c.key in FORCED.get(preset, {}):
            out[c.key] = FORCED[preset][c.key]
        elif c.key in job:
            out[c.key] = job[c.key]
        elif c.key in over:
            try:
                out[c.key] = c.validate(over[c.key])
            except ValueError:  # an invalid project value falls back to its preset
                out[c.key] = preset_value(mode, preset, c, capabilities)
        else:
            out[c.key] = preset_value(mode, preset, c, capabilities)
    return out


def set_value(
    mode: str, key: str, value: Any, project: Project | None, ms: MachineSettings
) -> None:
    """Store an edited control at its level; the mode becomes Custom."""
    c = control(key)
    if c.mode not in ("shared", mode):
        raise ValueError(f"{c.key} is a {c.mode} setting, not {mode}")
    if c.output_affecting and project is None:
        raise ValueError(f"{c.key} is stored in the project; open a project first")
    _overrides(c, mode, project, ms)[c.key] = c.validate(value)


def select_preset(mode: str, preset: str, project: Project | None, ms: MachineSettings) -> None:
    """FR-PRF-01: every control of the mode goes to the preset's value."""
    check_preset(preset)
    if project is not None:
        _mode_perf(project, mode).preset = preset
    ms.presets[mode] = preset
    reset(mode, project, ms)


def reset(
    mode: str, project: Project | None, ms: MachineSettings, group: str | None = None
) -> None:
    """FR-PRF-09: back to the preset, for one group or the whole mode."""
    for c in for_mode(mode):
        if group is None or c.group == group:
            if project is not None or not c.output_affecting:
                _overrides(c, mode, project, ms).pop(c.key, None)


def is_custom(mode: str, project: Project | None, ms: MachineSettings) -> bool:
    keys = {c.key for c in for_mode(mode)}
    project_over = _mode_perf(project, mode).overrides if project is not None else {}
    return bool(keys & (set(project_over) | set(ms.overrides)))
