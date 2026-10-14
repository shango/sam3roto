"""VRAM estimator (PERFORMANCE 9, FR-PRF-04, decision 0006 item 4). Pure: no torch.

Roto pass peak on the device, from a measured GPU profile (`perf/profiles/<gpu>.toml`):

    peak = model + session + frames * (frame + objects * object_frame)
           + (detector_batch - 1) * detector_batch_gb        (text passes only)

A job fits when every pass's peak is within the card's VRAM minus the reserve (PRF-G04).
Without a profile for the GPU, the closest profile by VRAM stands in, marked unmeasured
(the panel shows the bar grey). It is not scaled: SAM 3.1's memory use depends on the
model and the load, not on the card's size. The 3D estimate waits for C0's measurements.
"""

import tomllib
from dataclasses import dataclass, field
from functools import cache
from importlib import resources
from typing import Any, Literal

Pass = Literal["click", "text"]
MIN_CHUNK = 40  # PRF-R02 lower bound


@dataclass(frozen=True)
class Profile:
    name: str
    gpu: str
    vram_gb: float
    roto: dict[str, float]
    benchmarks: tuple[dict[str, Any], ...] = ()
    measured: bool = True  # False: stand-in for a GPU without its own profile


@dataclass(frozen=True)
class Estimate:
    peak_gb: float
    budget_gb: float
    terms: dict[str, float] = field(default_factory=dict)  # GB per term, for the preflight
    measured: bool = True

    @property
    def fits(self) -> bool:
        return self.peak_gb <= self.budget_gb


_ROTO_KEYS = ("model_gb", "session_gb", "frame_mb", "object_frame_mb", "detector_batch_gb")


@cache
def profiles() -> dict[str, Profile]:
    out = {}
    for f in resources.files("sam3roto.perf").joinpath("profiles").iterdir():
        if not f.name.endswith(".toml"):
            continue
        d = tomllib.loads(f.read_text(encoding="utf-8"))
        roto = {k: float(d["roto"][k]) for k in _ROTO_KEYS}
        bench = tuple(dict(b) for b in d["roto"].get("benchmarks", []))
        name = f.name.removesuffix(".toml")
        out[name] = Profile(name, str(d["gpu"]), float(d["vram_gb"]), roto, bench)
    return out


def profile_for(gpu_name: str, vram_gb: float) -> Profile:
    """The GPU's own profile, else the profile closest in VRAM, marked unmeasured."""
    known = profiles()
    for p in known.values():
        if p.gpu.lower() == gpu_name.strip().lower():
            return p
    closest = min(known.values(), key=lambda p: abs(p.vram_gb - vram_gb))
    return Profile(closest.name, gpu_name, vram_gb, closest.roto, closest.benchmarks, False)


def roto_pass(
    profile: Profile,
    objects: int,
    frames: int,
    kind: Pass = "click",
    detector_batch: int = 1,
    reserve_gb: float = 1.5,
    vram_gb: float | None = None,
) -> Estimate:
    """Peak device memory of one propagation pass over a window of `frames`."""
    if objects < 1 or frames < 1 or detector_batch < 1:
        raise ValueError("objects, frames and detector_batch must be at least 1")
    r = profile.roto
    terms = {
        "model": r["model_gb"],
        "session": r["session_gb"],
        "frames": frames * r["frame_mb"] / 1000.0,
        "objects": frames * objects * r["object_frame_mb"] / 1000.0,
        "detector_batch": (detector_batch - 1) * r["detector_batch_gb"] if kind == "text" else 0.0,
    }
    budget = (vram_gb if vram_gb is not None else profile.vram_gb) - reserve_gb
    return Estimate(sum(terms.values()), budget, terms, profile.measured)


def max_chunk_len(
    profile: Profile,
    objects: int,
    ceiling: int,
    kind: Pass = "click",
    detector_batch: int = 1,
    reserve_gb: float = 1.5,
    vram_gb: float | None = None,
) -> int | None:
    """Longest window up to `ceiling` (PRF-R02) whose pass fits, or None when even the
    shortest allowed window does not (the job is refused with E_VRAM_BUDGET)."""
    one = roto_pass(profile, objects, 1, kind, detector_batch, reserve_gb, vram_gb)
    per_frame = one.terms["frames"] + one.terms["objects"]
    fixed = one.peak_gb - per_frame
    frames = int((one.budget_gb - fixed) // per_frame) if per_frame > 0 else ceiling
    frames = min(frames, ceiling)
    return frames if frames >= min(MIN_CHUNK, ceiling) else None
