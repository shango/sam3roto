"""Project model and `project.json` (PRD 8)."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sam3roto import __version__
from sam3roto.core.atomic import write_json_atomic

SCHEMA_VERSION = 1
PROJECT_EXT = ".s3r"

# Colour-vision-deficiency friendly overlay palette (PRD 12, Accessibility). Okabe-Ito.
PALETTE = ("#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7")


@dataclass
class SplineSettings:
    max_points: int = 32
    fit_tol: float = 1.0
    key_tol: float = 0.5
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
    colorspace: str = "lin_srgb"
    hold_missing: bool = False
    fps: float = 24.0


@dataclass
class ColorBlock:
    w: float = 0.9
    ev: float = 0.0
    knee: float = 0.8
    gain: float | None = None  # computed once, recomputed only on request
    long_edge: int = 2048


@dataclass
class Project:
    plate: PlateInfo
    color: ColorBlock = field(default_factory=ColorBlock)
    objects: list[ObjectInfo] = field(default_factory=list)
    layer_order: list[str] = field(default_factory=list)  # front to back
    model: dict[str, str] = field(default_factory=lambda: {"name": "sam3.1", "weights_sha256": ""})
    schema_version: int = SCHEMA_VERSION
    app_version: str = __version__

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

    def remove_object(self, obj_id: str) -> None:
        self.objects = [o for o in self.objects if o.id != obj_id]
        self.layer_order = [i for i in self.layer_order if i != obj_id]
        for o in self.objects:
            o.holdouts = [h for h in o.holdouts if h != obj_id]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        order = ["schema_version", "app_version", "model", "plate", "color", "objects"]
        return {k: d[k] for k in [*order, "layer_order"]}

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
            schema_version=d["schema_version"],
            app_version=d.get("app_version", __version__),
        )

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        write_json_atomic(folder / "project.json", self.to_dict())

    @classmethod
    def load(cls, folder: Path) -> "Project":
        import json

        return cls.from_dict(json.loads((folder / "project.json").read_text(encoding="utf-8")))
