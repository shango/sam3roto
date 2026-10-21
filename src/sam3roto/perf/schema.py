"""Every performance control, declared once (PERFORMANCE 1.2, sections 5 to 7 and 12).

The Performance panel, CLI `--set`, `engine.configure` and the settings files all use
these declarations. Keys are snake_case and stable (they are stored in `settings.toml` and
`project.json`); the PRF ID names the control in docs and tests. A row of the spec with
several values (for example PRF-3F09) is one control per value, with a suffixed ID.

The Balanced preset is each control's `default`; `presets.toml` lists only the values that
differ in the other presets.
"""

import re
from dataclasses import dataclass, field
from typing import Any, Literal

Apply = Literal["live", "next_job", "restart"]
Level = Literal["machine", "project"]
Mode = Literal["shared", "roto", "3d"]
Kind = Literal["bool", "int", "float", "choice", "path", "size"]
Worker = Literal["app", "gpu", "engine", "engine3d", "cpu", "matte"]

MODES: tuple[str, ...] = ("roto", "3d")
PRESETS: tuple[str, ...] = ("quality", "balanced", "fast", "low_vram")
GROUPS: tuple[str, ...] = (
    "Shared",
    "Tracking",
    "Tracking behavior (advanced)",
    "Splines and flow",
    "Matte pass",
    "Views",
    "Geometry",
    "Reconstruction",
    "Fusion",
    "Mesh and texture",
)
_SIZE = re.compile(r"(\d+)x(\d+)")


@dataclass(frozen=True)
class Control:
    id: str
    key: str
    label: str
    help: str
    kind: Kind
    default: Any  # the Balanced value
    apply: Apply
    level: Level
    mode: Mode
    group: str
    worker: Worker
    lo: float | None = None
    hi: float | None = None
    choices: tuple[Any, ...] = ()
    special: tuple[Any, ...] = ()  # values allowed outside lo..hi (0 = unlimited, -1 = random)
    multiple_of: int | None = None  # (value - offset) must be a multiple of this
    offset: int = 0
    max_size: tuple[int, int] | None = None  # kind "size": largest WxH
    unit: str = ""
    provisional: bool = False  # preset values wait for a measurement (PERFORMANCE 1.5)
    requires: str | None = None  # capability the worker must report
    choice_requires: tuple[tuple[Any, str], ...] = field(default=())

    @property
    def output_affecting(self) -> bool:
        """Project-level controls can change the result (PERFORMANCE 1.4)."""
        return self.level == "project"

    @property
    def range_text(self) -> str:
        if self.kind == "bool":
            return "On, Off"
        if self.choices:
            return ", ".join(str(c) for c in self.choices)
        if self.kind == "path":
            return "any local path; empty for the default location"
        if self.kind == "size" and self.max_size:
            w, h = self.max_size
            return f"WxH in multiples of {self.multiple_of}, up to {w}x{h}"
        text = f"{_num(self.lo)} to {_num(self.hi)}"
        if self.multiple_of:
            text += (
                f", {self.multiple_of}n+{self.offset}"
                if self.offset
                else f", multiples of {self.multiple_of}"
            )
        if self.special:
            text += ", or " + ", ".join(str(s) for s in self.special)
        return text

    def validate(self, value: Any) -> Any:
        """The value as stored, or ValueError with a reason an artist can read."""
        if self.kind == "bool":
            if not isinstance(value, bool):
                raise ValueError(f"{self.key}: expected on or off, got {value!r}")
            return value
        if self.choices:
            if type(value) is not type(self.choices[0]) or value not in self.choices:
                raise ValueError(f"{self.key}: {value!r} is not one of {self.range_text}")
            return value
        if self.kind in ("path", "size"):
            if not isinstance(value, str):
                raise ValueError(f"{self.key}: expected text, got {value!r}")
            if self.kind == "size":
                m = _SIZE.fullmatch(value)
                w, h = (int(m[1]), int(m[2])) if m else (0, 0)
                mw, mh = self.max_size or (0, 0)
                step = self.multiple_of or 1
                if not m or w % step or h % step or not (0 < w <= mw and 0 < h <= mh):
                    raise ValueError(f"{self.key}: {value!r} is not {self.range_text}")
            return value
        whole = self.kind == "int"
        if isinstance(value, bool) or not isinstance(value, int if whole else int | float):
            want = "a whole number" if whole else "a number"
            raise ValueError(f"{self.key}: expected {want}, got {value!r}")
        if not whole:
            value = float(value)
        if value in self.special:
            return value
        assert self.lo is not None and self.hi is not None
        if not self.lo <= value <= self.hi:
            raise ValueError(f"{self.key}: {value} is outside {self.range_text}")
        if self.multiple_of and (int(value) - self.offset) % self.multiple_of:
            raise ValueError(f"{self.key}: {value} is not {self.range_text}")
        return value

    def parse(self, text: str) -> Any:
        """A CLI `--set key=value` string to a valid value (FR-PRF-11)."""
        t = text.strip()
        if self.kind == "bool":
            low = t.lower()
            if low in ("on", "true", "yes", "1"):
                return True
            if low in ("off", "false", "no", "0"):
                return False
            raise ValueError(f"{self.key}: expected on or off, got {text!r}")
        whole = self.kind == "int" or (bool(self.choices) and isinstance(self.choices[0], int))
        if whole or self.kind == "float":
            try:
                num: int | float = int(t) if whole else float(t)
            except ValueError:
                want = "a whole number" if whole else "a number"
                raise ValueError(f"{self.key}: expected {want}, got {text!r}") from None
            return self.validate(num)
        return self.validate(t)


def _num(v: float | None) -> str:
    return "" if v is None else (str(int(v)) if float(v).is_integer() else str(v))


def _c(
    id_: str,
    key: str,
    label: str,
    kind: Kind,
    default: Any,
    apply: Apply,
    level: Level,
    mode: Mode,
    group: str,
    worker: Worker,
    help_: str,
    **kw: Any,
) -> Control:
    return Control(id_, key, label, help_, kind, default, apply, level, mode, group, worker, **kw)


_S, _T, _TB, _SP, _MP = GROUPS[0], GROUPS[1], GROUPS[2], GROUPS[3], GROUPS[4]
_V, _G, _R, _F, _M = GROUPS[5], GROUPS[6], GROUPS[7], GROUPS[8], GROUPS[9]
_NC = "da3_nc_license"
_NC_CHOICES = ("da3_large", "da3_giant", "da3nested_giant_large")

# fmt: off
CONTROLS: tuple[Control, ...] = (
    # 5. Shared -------------------------------------------------------------------------------
    _c("PRF-G01", "gpu_device", "GPU device", "int", 0, "restart", "machine", "shared", _S, "gpu",
       "CUDA device index for the GPU workers, for workstations with two cards.", lo=0, hi=15),
    _c("PRF-G02", "gpu_residency", "GPU residency", "choice", "exclusive", "live", "machine",
       "shared", _S, "app",
       "Exclusive: one GPU worker holds weights at a time. Keep loaded: no swap delay, needs "
       "about 48 GB. Unload when idle: release after the idle timeout.",
       choices=("exclusive", "keep_loaded", "unload_when_idle")),
    _c("PRF-G03", "idle_unload_min", "Idle unload timeout", "int", 10, "live", "machine", "shared",
       _S, "app",
       "Minutes before an idle worker releases the GPU (Unload when idle).", lo=1, hi=120,
       unit="min"),
    _c("PRF-G04", "vram_reserve_gb", "VRAM reserve", "float", 1.5, "live", "machine", "shared", _S,
       "gpu",
       "Headroom kept free for the desktop, viewer and driver. The GPU worker caps PyTorch at "
       "free memory minus this at start, so running out is a clean error. Applies at the next "
       "engine start.", lo=0.5, hi=6.0, unit="GB"),
    _c("PRF-G05", "expandable_segments", "Allocator expandable segments", "bool", True, "restart",
       "machine", "shared", _S, "gpu",
       "Reduces fragmentation out-of-memory errors on long jobs."),
    _c("PRF-G06", "compile", "torch.compile", "bool", False, "restart", "machine", "shared", _S,
       "gpu",
       "Compiles the model with Triton. The first run per setting pays a compile cost.",
       provisional=True),
    _c("PRF-G07", "compile_warm_up", "Compile warm-up at engine start", "bool", False, "restart",
       "machine", "shared", _S, "gpu",
       "Pays the compile cost at startup instead of on the first prompt."),
    _c("PRF-G08", "compile_cache_dir", "Compile cache folder", "path", "", "restart", "machine",
       "shared", _S, "gpu",
       "Keeps compiled kernels across sessions. Empty: %LOCALAPPDATA%\\SAM3Roto\\compile_cache."),
    _c("PRF-G09", "cache_root", "Cache root", "path", "", "next_job", "machine", "shared", _S,
       "app",
       "Where model frames, flow and proxies go, for example a fast NVMe drive. Empty: the "
       "project's cache folder."),
    _c("PRF-G10", "cache_limit_gb", "Cache size limit", "int", 50, "live", "machine", "shared", _S,
       "app",
       "Oldest model frames, flow and proxies are removed beyond this. Never masks, prompts, "
       "splines or reconstructions.", lo=5, hi=2000, unit="GB"),
    _c("PRF-G11", "cpu_workers", "CPU worker processes", "int", 0, "next_job", "machine", "shared",
       _S, "cpu",
       "Processes for spline solves, view scoring and exports. 0: cores minus 2, at most 8.", lo=1,
       hi=64, special=(0,)),
    _c("PRF-G12", "loader_threads", "Frame loader threads", "int", 4, "live", "machine", "shared",
       _S, "app",
       "Image decode threads for the viewer.", lo=1, hi=16),
    _c("PRF-G13", "proxy_ram_gb", "Viewer proxy RAM", "int", 4, "live", "machine", "shared", _S,
       "app",
       "Playback cache size.", lo=1, hi=64, unit="GB"),
    _c("PRF-G14", "proxy_resolution", "Viewer proxy resolution", "choice", "half", "live",
       "machine", "shared", _S, "app",
       "Half fits four times as many frames in the proxy cache.",
       choices=("full", "half", "quarter")),
    _c("PRF-G15", "overlay_hz", "Overlay redraw rate", "int", 30, "live", "machine", "shared", _S,
       "app",
       "Limits mask and spline overlay repaints while masks stream in.", lo=5, hi=60, unit="Hz"),
    # 6.1 Tracking (SAM 3.1) ------------------------------------------------------------------
    _c("PRF-R01", "long_edge", "Model-frame long edge", "int", 2048, "next_job", "project", "roto",
       _T, "engine",
       "Size of the frames SAM 3.1 reads, capped at the plate. Mostly changes decode time and "
       "disk use. Set when the project is created.", lo=1024, hi=4096, unit="px"),
    _c("PRF-R02", "chunk_len", "Chunk length", "int", 200, "next_job", "project", "roto", _T,
       "engine",
       "Longest propagation window. The engine uses the longest window up to this that fits the "
       "VRAM budget. Out of memory halves it once.", lo=40, hi=500, unit="frames",
       provisional=True),
    _c("PRF-R03", "chunk_overlap", "Chunk overlap", "int", 10, "next_job", "project", "roto", _T,
       "engine",
       "Frames shared by neighbouring windows for seeding.", lo=4, hi=32, unit="frames"),
    _c("PRF-R04", "max_objects", "Max objects per session", "int", 16, "restart", "project",
       "roto", _T, "engine",
       "With more objects the engine runs them in groups, one pass each. VRAM grows with tracked "
       "objects.", lo=1, hi=128, provisional=True),
    _c("PRF-R05", "multiplex_count", "Multiplex bucket size", "int", 16, "restart", "machine",
       "roto", _T, "engine",
       "Objects SAM 3.1 processes jointly. Tune only with the benchmark.", lo=4, hi=32),
    _c("PRF-R06", "async_loading", "Async frame loading", "bool", True, "restart", "machine",
       "roto", _T, "engine",
       "Off only for debugging."),
    _c("PRF-R07", "use_fa3", "FlashAttention 3", "bool", False, "restart", "machine", "roto", _T,
       "engine",
       "Needs a Hopper GPU (sm_90).", requires="fa3"),
    _c("PRF-R08", "store_logits", "Store logits", "bool", True, "next_job", "project", "roto", _T,
       "engine",
       "Soft coverage for export and the mask threshold need them. Off saves about 100 KB per "
       "object and frame."),
    _c("PRF-R14", "oom_policy", "Out-of-memory policy", "choice", "halve_chunk", "next_job",
       "machine", "roto", _T, "engine",
       "What the engine does once on an out-of-memory error before reporting it.",
       choices=("halve_chunk", "halve_then_split", "fail_fast")),
    _c("PRF-R15", "preview_every", "Mask preview streaming", "choice", "every_frame", "live",
       "machine", "roto", _T, "app",
       "How often the viewer repaints during propagation. All frames are still written.",
       choices=("every_frame", "every_2nd", "every_4th")),
    # 6.1 Tracking behavior (advanced) --------------------------------------------------------
    _c("PRF-R09", "mask_threshold", "Output mask threshold", "float", 0.5, "next_job", "project",
       "roto", _TB, "engine",
       "Applied to the stored logits: lower grows masks, higher shrinks them. Needs Store "
       "logits.", lo=0.3, hi=0.7),
    _c("PRF-R10", "concept_threshold", "Concept score threshold", "float", 0.4, "next_job",
       "project", "roto", _TB, "engine",
       "Higher finds fewer, surer instances for text prompts.", lo=0.1, hi=0.9),
    _c("PRF-R11", "new_object_threshold", "New-object threshold", "float", 0.65, "next_job",
       "project", "roto", _TB, "engine",
       "For instances entering mid-shot.", lo=0.3, hi=0.95),
    _c("PRF-R12", "recondition_every", "Recondition interval", "int", 16, "next_job", "project",
       "roto", _TB, "engine",
       "How often the detector re-anchors tracks. Lower is more robust on fast motion and "
       "slower. 0: off.", lo=0, hi=64, unit="frames"),
    _c("PRF-R13", "hotstart_delay", "Hotstart delay", "int", 15, "next_job", "project", "roto",
       _TB, "engine",
       "Frames a new detection must survive before it becomes an object. Text propagation shows "
       "its first frame after about this many frames.", lo=0, hi=30, unit="frames"),
    _c("PRF-R16", "detector_batch", "Detector frame batch", "int", 4, "next_job", "project",
       "roto", _TB, "engine",
       "Frames the concept detector processes at once. Masks differ slightly between values.",
       lo=1, hi=16, provisional=True),
    # 6.2 Splines and flow --------------------------------------------------------------------
    _c("PRF-S01", "flow_quality", "Flow quality", "choice", "medium", "next_job", "project",
       "roto", _SP, "cpu",
       "Optical flow preset for spline tracking. Stability thresholds are gated at medium.",
       choices=("ultrafast", "fast", "medium")),
    _c("PRF-S02", "flow_cache", "Flow cache", "bool", True, "next_job", "machine", "roto", _SP,
       "cpu",
       "Makes re-solves after a re-key cheap."),
    _c("PRF-S03", "flow_precompute", "Precompute flow during propagation", "bool", True, "live",
       "machine", "roto", _SP, "cpu",
       "Uses idle CPU while the GPU propagates."),
    _c("PRF-S04", "parallel_shapes", "Parallel shapes", "int", 0, "next_job", "machine", "roto",
       _SP, "cpu",
       "Shapes solved at once. 0: CPU worker processes.", lo=1, hi=64, special=(0,)),
    _c("PRF-S05", "solver_max_nfev", "Solver max evaluations", "int", 0, "next_job", "project",
       "roto", _SP, "cpu",
       "A cap is faster with more drift-guard flags. 0: unlimited. Stability thresholds are "
       "gated at unlimited.", lo=10, hi=500, special=(0,), provisional=True),
    _c("PRF-S06", "solve_resolution", "Solve resolution", "choice", "plate", "next_job", "project",
       "roto", _SP, "cpu",
       "Model frames are faster for previews; export always solves at plate resolution.",
       choices=("plate", "model_frames")),
    # 6.3 Matte pass (decision 0004, gated on B3a) --------------------------------------------
    _c("PRF-M01", "matte_precision", "Transformer precision", "choice", "int8", "restart",
       "machine", "roto", _MP, "matte",
       "NVFP4 is faster with about 3 GB more headroom.", choices=("int8", "nvfp4"),
       provisional=True, requires="ltx_matte"),
    _c("PRF-M02", "matte_chunk_frames", "Matte chunk frames", "int", 121, "next_job", "project",
       "roto", _MP, "matte",
       "Out of memory falls back to the next smaller 8n+1.", lo=25, hi=121, multiple_of=8,
       offset=1, requires="ltx_matte"),
    _c("PRF-M03", "matte_max_size", "Matte max resolution", "size", "1280x704", "next_job",
       "project", "roto", _MP, "matte",
       "Crops above this are downscaled, then guided-upscaled.", multiple_of=32,
       max_size=(1920, 1088), requires="ltx_matte"),
    _c("PRF-M04", "matte_crossfade", "Seam crossfade", "int", 8, "next_job", "project", "roto",
       _MP, "matte",
       "Overlap blend between matte chunks.", lo=4, hi=24, unit="frames", requires="ltx_matte"),
    # 7.1 Views -------------------------------------------------------------------------------
    _c("PRF-3V01", "views", "View count", "int", 8, "next_job", "project", "3d", _V, "engine3d",
       "1: single-view SAM 3D Objects; 2 or more: multi-view fusion. Time and VRAM grow with "
       "views.", lo=1, hi=32),
    _c("PRF-3V02", "view_selection", "Selection method", "choice", "spread_sharpness", "next_job",
       "project", "3d", _V, "cpu",
       "How views are picked from the shot. Pose-aware needs geometry.",
       choices=("even", "spread_sharpness", "pose_aware")),
    _c("PRF-3V03", "min_sharpness_pct", "Minimum sharpness percentile", "int", 30, "next_job",
       "project", "3d", _V, "cpu",
       "Frames below this sharpness percentile are never picked.", lo=0, hi=90),
    _c("PRF-3V04", "exclude_truncated", "Exclude truncated views", "bool", True, "next_job",
       "project", "3d", _V, "cpu",
       "Skips frames whose mask touches the frame edge."),
    _c("PRF-3V05", "view_long_edge", "View image long edge", "int", 1024, "next_job", "project",
       "3d", _V, "cpu",
       "Size of the views written for reconstruction.", lo=512, hi=2048, unit="px",
       provisional=True),
    _c("PRF-3V06", "mask_erode_px", "Mask edge erode", "int", 1, "next_job", "project", "3d", _V,
       "cpu",
       "Removes background bleed at the silhouette, which otherwise bakes into the texture.", lo=0,
       hi=8, unit="px"),
    # 7.2 Geometry ----------------------------------------------------------------------------
    _c("PRF-3G01", "geometry_model", "Geometry model", "choice", "da3_base", "next_job", "project",
       "3d", _G, "engine3d",
       "Needed for visibility weighting, pose optimization and camera export. LARGE, GIANT and "
       "NESTED are non-commercial and need written approval.",
       choices=("off", "da3_small", "da3_base", "da3_large", "da3_giant", "da3nested_giant_large"),
       choice_requires=tuple((v, _NC) for v in _NC_CHOICES)),
    _c("PRF-3G02", "geometry_res", "Processing resolution", "int", 504, "next_job", "project",
       "3d", _G, "engine3d",
       "Depth model working size; 756 for quality.", lo=336, hi=1008, multiple_of=14, unit="px"),
    _c("PRF-3G03", "ref_view_strategy", "Reference view strategy", "choice", "saddle_balanced",
       "next_job", "project", "3d", _G, "engine3d",
       "How the depth model picks its reference view. C0 lists the other options.",
       choices=("saddle_balanced",), provisional=True),
    _c("PRF-3G04", "unload_geometry", "Unload geometry model before reconstruction", "bool", True,
       "next_job", "machine", "3d", _G, "engine3d",
       "Always on under Exclusive residency or below 40 GB."),
    # 7.3 Reconstruction ----------------------------------------------------------------------
    _c("PRF-3R01", "stage1_steps", "Stage 1 (shape) steps", "int", 25, "next_job", "project", "3d",
       _R, "engine3d",
       "Time is roughly linear in steps.", lo=4, hi=100),
    _c("PRF-3R02", "stage2_steps", "Stage 2 (texture latent) steps", "int", 25, "next_job",
       "project", "3d", _R, "engine3d",
       "Time is roughly linear in steps.", lo=4, hi=100),
    _c("PRF-3R03", "distillation", "Distilled sampling", "choice", "off", "next_job", "project",
       "3d", _R, "engine3d",
       "Much faster if the checkpoints include the distilled heads (C0 checks).",
       choices=("off", "stage1", "stage2", "both")),
    _c("PRF-3R04", "shape_guidance", "Shape guidance strength", "float", 7.0, "next_job",
       "project", "3d", _R, "engine3d",
       "Advanced.", lo=1.0, hi=15.0),
    _c("PRF-3R05", "texture_guidance", "Texture guidance strength", "float", 5.0, "next_job",
       "project", "3d", _R, "engine3d",
       "Advanced.", lo=1.0, hi=15.0),
    _c("PRF-3R06", "seed", "Seed", "int", 42, "next_job", "project", "3d", _R, "engine3d",
       "Recorded in the manifest so results reproduce. -1: random.", lo=0, hi=2**31 - 1,
       special=(-1,)),
    _c("PRF-3R07", "precision", "Precision", "choice", "bfloat16", "restart", "machine", "3d", _R,
       "engine3d",
       "float32 roughly doubles VRAM.", choices=("bfloat16", "float16", "float32")),
    _c("PRF-3R08", "attention_backend", "Attention backend", "choice", "sdpa", "restart",
       "machine", "3d", _R, "engine3d",
       "sdpa is built into PyTorch.", choices=("sdpa", "xformers"),
       choice_requires=(("xformers", "xformers"),)),
    _c("PRF-3R09", "decode_formats", "Decode formats", "choice", "both", "next_job", "project",
       "3d", _R, "engine3d",
       "Skipping one saves decode time.", choices=("gaussian", "mesh", "both")),
    _c("PRF-3R10", "draft", "Draft (shape only)", "bool", False, "next_job", "project", "3d", _R,
       "engine3d",
       "Coarse shape in a fraction of the time, for checking view choice before a full run."),
    # 7.4 Fusion ------------------------------------------------------------------------------
    _c("PRF-3F01", "stage1_weighting", "Stage 1 weighting", "bool", True, "next_job", "project",
       "3d", _F, "engine3d",
       "Entropy-weighted fusion for shape."),
    _c("PRF-3F02", "stage1_entropy_alpha", "Stage 1 weighting temperature", "float", 30.0,
       "next_job", "project", "3d", _F, "engine3d",
       "Advanced.", lo=1.0, hi=100.0),
    _c("PRF-3F03", "stage2_weight_source", "Stage 2 weight source", "choice", "entropy",
       "next_job", "project", "3d", _F, "engine3d",
       "Visibility and Mixed need geometry.", choices=("entropy", "visibility", "mixed")),
    _c("PRF-3F04.entropy", "stage2_entropy_alpha", "Stage 2 entropy temperature", "float", 30.0,
       "next_job", "project", "3d", _F, "engine3d",
       "Advanced.", lo=1.0, hi=100.0),
    _c("PRF-3F04.visibility", "stage2_visibility_alpha", "Stage 2 visibility temperature", "float",
       30.0, "next_job", "project", "3d", _F, "engine3d",
       "Advanced.", lo=1.0, hi=100.0),
    _c("PRF-3F05.mode", "stage2_combine_mode", "Mixed mode", "choice", "average", "next_job",
       "project", "3d", _F, "engine3d",
       "How entropy and visibility weights combine.", choices=("average", "multiply")),
    _c("PRF-3F05.ratio", "stage2_visibility_ratio", "Mixed visibility ratio", "float", 0.5,
       "next_job", "project", "3d", _F, "engine3d",
       "Share of the visibility weight in Mixed mode.", lo=0.0, hi=1.0),
    _c("PRF-3F06", "stage2_min_weight", "Minimum view weight", "float", 0.001, "next_job",
       "project", "3d", _F, "engine3d",
       "Advanced.", lo=0.0, hi=0.1),
    _c("PRF-3F07", "self_occlusion_tolerance", "Self-occlusion tolerance", "float", 4.0,
       "next_job", "project", "3d", _F, "engine3d",
       "In voxels.", lo=0.0, hi=16.0),
    _c("PRF-3F08", "pose_optimization", "Pose optimization", "bool", False, "next_job", "project",
       "3d", _F, "engine3d",
       "Aligns the object to the geometry cameras; needed for camera-aligned export. Needs "
       "geometry."),
    _c("PRF-3F09.iterations", "pose_opt_iterations", "Pose optimization iterations", "int", 300,
       "next_job", "project", "3d", _F, "engine3d",
       "Advanced.", lo=50, hi=2000),
    _c("PRF-3F09.lr", "pose_opt_lr", "Pose optimization learning rate", "float", 0.01, "next_job",
       "project", "3d", _F, "engine3d",
       "Advanced.", lo=0.001, hi=0.1),
    _c("PRF-3F09.erosion", "pose_opt_mask_erosion", "Pose optimization mask erosion", "int", 3,
       "next_job", "project", "3d", _F, "engine3d",
       "Advanced.", lo=0, hi=15, unit="px"),
    _c("PRF-3F09.scale", "pose_opt_scale", "Pose optimization: optimize scale", "bool", False,
       "next_job", "project", "3d", _F, "engine3d",
       "Advanced."),
    # 7.5 Mesh and texture --------------------------------------------------------------------
    _c("PRF-3M01", "mesh_postprocess", "Mesh postprocess", "bool", True, "next_job", "project",
       "3d", _M, "engine3d",
       "Simplify and clean. Hole filling is not available (decision 0005)."),
    _c("PRF-3M02", "simplify", "Triangles removed by simplify", "float", 0.95, "next_job",
       "project", "3d", _M, "engine3d",
       "0.95 keeps 5 percent of faces.", lo=0.0, hi=0.99),
    _c("PRF-3M03", "color_output", "Color output", "choice", "vertex", "next_job", "project", "3d",
       _M, "engine3d",
       "Baked UV texture needs the C0 baker (decision 0005); until then it is disabled.",
       choices=("vertex", "baked_uv"), choice_requires=(("baked_uv", "baked_uv"),)),
    _c("PRF-3M04", "texture_size", "Texture size", "choice", 1024, "next_job", "project", "3d", _M,
       "engine3d",
       "Baked texture only.", choices=(512, 1024, 2048, 4096), unit="px"),
    _c("PRF-3M05.views", "bake_views", "Bake views", "int", 100, "next_job", "project", "3d", _M,
       "engine3d",
       "Render count used to bake; the main cost of texturing.", lo=24, hi=200),
    _c("PRF-3M05.iterations", "bake_iterations", "Bake iterations", "int", 0, "next_job",
       "project", "3d", _M, "engine3d",
       "0: upstream default. C0 decides the range.", lo=1, hi=10000, special=(0,),
       provisional=True),
    _c("PRF-3M06.frames", "turntable_frames", "Turntable preview frames", "int", 36, "next_job",
       "machine", "3d", _M, "engine3d",
       "Rendered for the review panel; 0 disables.", lo=0, hi=120),
    _c("PRF-3M06.size", "turntable_size", "Turntable preview size", "int", 512, "next_job",
       "machine", "3d", _M, "engine3d",
       "Long edge of the turntable frames.", lo=256, hi=1024, unit="px"),
)
# fmt: on

BY_KEY: dict[str, Control] = {c.key: c for c in CONTROLS}
BY_ID: dict[str, Control] = {c.id: c for c in CONTROLS}


def control(name: str) -> Control:
    """A control by key (`chunk_len`) or PRF ID (`PRF-R02`)."""
    c = BY_KEY.get(name) or BY_ID.get(name)
    if c is None:
        raise KeyError(f"unknown setting {name!r}")
    return c


def for_mode(mode: str) -> tuple[Control, ...]:
    """The controls a mode shows: its own and the shared ones (PERFORMANCE 11)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}, not {mode!r}")
    return tuple(c for c in CONTROLS if c.mode in ("shared", mode))


def keys_for(mode: str, *workers: str) -> frozenset[str]:
    """Keys of the mode's controls that these workers read."""
    return frozenset(c.key for c in for_mode(mode) if c.worker in workers)


def unavailable(c: Control, value: Any, capabilities: set[str]) -> str | None:
    """Why this control or value cannot be used with the worker's capabilities (FR-PRF-03),
    or None when it can."""
    if c.requires and c.requires not in capabilities:
        return _REASONS.get(c.requires, f"needs {c.requires}")
    for v, cap in c.choice_requires:
        if v == value and cap not in capabilities:
            return _REASONS.get(cap, f"needs {cap}")
    return None


_REASONS = {
    "fa3": "FlashAttention 3 needs a Hopper GPU",
    "ltx_matte": "the matte pass is not built (decision 0004, B3a spike)",
    _NC: "non-commercial weights need written approval (decision 0005)",
    "baked_uv": "needs the nvdiffrast-free baker from C0 (decision 0005)",
    "xformers": "xformers is not installed in the 3D runtime",
}
