"""Project model and its project file (PRD 8; schema 2 additions: PRD_3D 8, PERFORMANCE 2).

A project is a folder holding its project file, `<name>.s3r` (JSON), beside `prompts.jsonl`,
`masks.sqlite` and the caches (decision 0016, schema 3). Projects from before keep the same
JSON in `project.json`; they open as they are and are converted in place (`convert_layout`).
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sam3roto import __version__
from sam3roto.core.atomic import write_json_atomic

SCHEMA_VERSION = 3
PROJECT_EXT = ".s3r"
OLD_FILE = "project.json"  # the project file of schema 1 and 2 projects

# Colour-vision-deficiency friendly overlay palette (PRD 12, Accessibility). Okabe-Ito.
PALETTE = ("#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7")

MODES = ("roto", "3d")
PLATE_KINDS = ("exr_sequence", "image_sequence", "movie")
SOURCE_COLORSPACES = ("lin_srgb", "srgb_display")  # PRD 6 path, or resize only
VIEW_MODES = ("multi", "single")  # FR-3D-RC-08
SCALE_AXES = ("height", "width", "depth")  # FR-3D-EX-05
PIVOTS = ("bottom_center", "center", "origin")


def _choice(value: Any, allowed: tuple[str, ...], what: str) -> None:
    if value not in allowed:
        raise ValueError(f"{what} must be one of {', '.join(allowed)}, not {value!r}")


@dataclass
class SplineSettings:
    max_points: int = 32
    fit_tol: float = 1.0
    key_tol: float = 1.0  # decision 0008 approval 8 (PRD 9)
    smoothing: bool = True


@dataclass
class ObjectInfo:
    id: str
    name: str
    color: str
    visible: bool = True
    locked: bool = False
    holdouts: list[str] = field(default_factory=list)
    key_frame: int | None = None
    rekey_frames: list[int] = field(default_factory=list)
    spline: SplineSettings = field(default_factory=SplineSettings)


@dataclass
class PlateInfo:
    pattern: str
    first: int
    last: int
    width: int
    height: int
    pixel_aspect: float = 1.0
    data_window: list[int] = field(default_factory=list)
    display_window: list[int] = field(default_factory=list)
    rgb_source: str = "R,G,B"
    kind: str = "exr_sequence"
    source_colorspace: str = "lin_srgb"
    hold_missing: bool = False
    fps: float = 24.0

    def __post_init__(self) -> None:
        _choice(self.kind, PLATE_KINDS, "plate.kind")
        _choice(self.source_colorspace, SOURCE_COLORSPACES, "plate.source_colorspace")


@dataclass
class ColorBlock:
    w: float = 0.9
    ev: float = 0.0
    knee: float = 0.8
    gain: float | None = None  # computed once, recomputed only on request
    long_edge: int = 2048


@dataclass
class ModePerformance:
    """Preset and output-affecting overrides for one mode (PERFORMANCE 2). Preset names and
    override keys are validated by `sam3roto.perf`, not here."""

    preset: str = "balanced"
    overrides: dict[str, Any] = field(default_factory=dict)


def _default_performance() -> dict[str, ModePerformance]:
    return {m: ModePerformance() for m in MODES}


@dataclass
class ReconScale:
    axis: str
    value: float  # cm

    def __post_init__(self) -> None:
        _choice(self.axis, SCALE_AXES, "scale_cm.axis")


@dataclass
class ReconExport:
    """FR-3D-EX-05: applied at export, never to the stored result."""

    scale_cm: ReconScale | None = None  # None: the result's own relative scale
    pivot: str = "bottom_center"

    def __post_init__(self) -> None:
        _choice(self.pivot, PIVOTS, "export.pivot")


@dataclass
class ReconInfo:
    """One reconstruction (PRD_3D 8); its versions live in `recon/<id>/v<NNN>/`."""

    id: str
    name: str
    obj: str
    views: list[int] = field(default_factory=list)
    view_mode: str = "multi"
    active_version: int | None = None
    export: ReconExport = field(default_factory=ReconExport)

    def __post_init__(self) -> None:
        _choice(self.view_mode, VIEW_MODES, "view_mode")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ReconInfo":
        export = dict(d.get("export", {}))
        scale = export.get("scale_cm")
        export["scale_cm"] = ReconScale(**scale) if scale else None
        return cls(**{**d, "export": ReconExport(**export)})


@dataclass
class Project:
    plate: PlateInfo
    color: ColorBlock = field(default_factory=ColorBlock)
    objects: list[ObjectInfo] = field(default_factory=list)
    layer_order: list[str] = field(default_factory=list)  # front to back
    model: dict[str, str] = field(default_factory=lambda: {"name": "sam3.1", "weights_sha256": ""})
    mode: str = "roto"  # last workspace used, UI state only
    performance: dict[str, ModePerformance] = field(default_factory=_default_performance)
    reconstructions: list[ReconInfo] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION
    app_version: str = __version__

    def __post_init__(self) -> None:
        _choice(self.mode, MODES, "mode")
        for m in self.performance:
            _choice(m, MODES, "performance mode")

    def object(self, obj_id: str) -> ObjectInfo:
        for o in self.objects:
            if o.id == obj_id:
                return o
        raise KeyError(obj_id)

    def next_object_id(self) -> str:
        nums = [int(o.id.removeprefix("obj_")) for o in self.objects]
        return f"obj_{max(nums, default=0) + 1:04d}"

    def add_object(self, name: str | None = None) -> ObjectInfo:
        oid = self.next_object_id()
        n = len(self.objects)
        names = {o.name for o in self.objects}
        name = name or f"object_{int(oid.removeprefix('obj_'))}"
        if name in names:
            raise ValueError(f"object name {name!r} already used")
        obj = ObjectInfo(oid, name, PALETTE[n % len(PALETTE)])
        self.objects.append(obj)
        self.layer_order.insert(0, oid)
        return obj

    def next_recon_id(self) -> str:
        nums = [int(r.id.removeprefix("rec_")) for r in self.reconstructions]
        return f"rec_{max(nums, default=0) + 1:04d}"

    def add_reconstruction(self, obj_id: str, name: str | None = None) -> ReconInfo:
        """A new reconstruction of an object, named after it by default (made unique)."""
        base = self.object(obj_id).name
        names = {r.name for r in self.reconstructions}
        if name is None:
            name, k = base, 2
            while name in names:
                name, k = f"{base}_{k}", k + 1
        elif name in names:
            raise ValueError(f"reconstruction name {name!r} already used")
        rec = ReconInfo(self.next_recon_id(), name, obj_id)
        self.reconstructions.append(rec)
        return rec

    def remove_object(self, obj_id: str) -> None:
        self.objects = [o for o in self.objects if o.id != obj_id]
        self.layer_order = [i for i in self.layer_order if i != obj_id]
        for o in self.objects:
            o.holdouts = [h for h in o.holdouts if h != obj_id]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        order = ["schema_version", "app_version", "mode", "model", "plate", "color", "performance"]
        return {k: d[k] for k in [*order, "objects", "layer_order", "reconstructions"]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Project":
        from sam3roto.core.migrations import migrate

        d = migrate(d)
        objects = [
            ObjectInfo(**{**o, "spline": SplineSettings(**o.get("spline", {}))})
            for o in d.get("objects", [])
        ]
        return cls(
            plate=PlateInfo(**d["plate"]),
            color=ColorBlock(**d.get("color", {})),
            objects=objects,
            layer_order=list(d.get("layer_order", [])),
            model=dict(d.get("model", {})),
            mode=d["mode"],
            performance=_default_performance()
            | {m: ModePerformance(**v) for m, v in d["performance"].items()},
            reconstructions=[ReconInfo.from_dict(r) for r in d["reconstructions"]],
            schema_version=d["schema_version"],
            app_version=d.get("app_version", __version__),
        )

    def save(self, folder: Path) -> None:
        """Write the project file; a `project.json` left from before goes once the `.s3r`
        file is written (decision 0016)."""
        folder.mkdir(parents=True, exist_ok=True)
        write_json_atomic(project_file(folder), self.to_dict())
        (folder / OLD_FILE).unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> "Project":
        """From the project folder or its `.s3r` file."""
        import json

        folder = project_folder(path)
        f = project_file(folder)
        if not f.is_file() and (folder / OLD_FILE).is_file():
            f = folder / OLD_FILE
        if not f.is_file():
            raise FileNotFoundError(
                f"{folder} is not a SAM 3 Roto project: it has no {PROJECT_EXT} file"
            )
        return cls.from_dict(json.loads(f.read_text(encoding="utf-8")))


def project_folder(path: Path) -> Path:
    """The project folder for a path the artist gave: the `.s3r` file (or an old
    `project.json`) stands for its folder."""
    return path.parent if path.is_file() else path


def project_file(folder: Path) -> Path:
    """The folder's project file (decision 0016): the one `.s3r` file in it, else
    `<folder name>.s3r` for a new one (a folder named `X.s3r`, as projects were before,
    keeps `X.s3r` inside). Several `.s3r` files in one folder are refused."""
    found = sorted(p for p in folder.glob(f"*{PROJECT_EXT}") if p.is_file())
    if len(found) > 1:
        names = ", ".join(p.name for p in found)
        raise ValueError(f"{folder} holds several project files ({names}): keep one")
    if found:
        return found[0]
    name = folder.name
    stem = name[: -len(PROJECT_EXT)] if name.lower().endswith(PROJECT_EXT) else name
    return folder / f"{stem}{PROJECT_EXT}"


def is_project(folder: Path) -> bool:
    try:
        return project_file(folder).is_file() or (folder / OLD_FILE).is_file()
    except ValueError:  # several project files: still a project, opening it says why
        return True


def convert_layout(folder: Path) -> bool:
    """Decision 0016: a project from before (`project.json` in its folder) gets its `.s3r`
    file in place, written before `project.json` is removed; the folder keeps its name.
    True if it was converted."""
    if not (folder / OLD_FILE).is_file():
        return False
    Project.load(folder).save(folder)
    return True
