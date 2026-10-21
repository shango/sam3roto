"""Preflight checks (FR-APP-01): GPU, driver, CUDA and weights, each passed, failed or
skipped, with what to do about a failure.

GPU and driver come from `nvidia-smi` (installed with every NVIDIA driver). CUDA comes from
the engine's own process (`python -m sam3roto.engine --preflight`, `rpc.client`), because
only the engine imports torch (PRD 4). The weights check is `core.weights.verify`.
"""

import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from sam3roto.core import weights as W

PASS, FAIL, SKIP = "pass", "fail", "skip"
# PyTorch 2.10.0+cu128 needs a driver for CUDA 12.8: 570.65 or newer on Windows (CUDA 12.8
# release notes, toolkit driver table).
MIN_DRIVER = (570, 65)
MIN_DRIVER_TEXT = "570.65"
SMI_QUERY = [
    "nvidia-smi",
    "--query-gpu=name,driver_version,memory.total,compute_cap",
    "--format=csv,noheader,nounits",
]
# Old drivers (472.47 seen here) do not know compute_cap and exit with an error; asking again
# without it lets the driver row say "too old" instead of "nvidia-smi failed".
SMI_QUERY_OLD = [SMI_QUERY[0], "--query-gpu=name,driver_version,memory.total", SMI_QUERY[2]]

Run = Callable[[list[str]], str]  # runs a command, returns its stdout


@dataclass(frozen=True)
class Check:
    key: str  # gpu, driver, cuda, weights
    label: str
    state: str  # PASS, FAIL or SKIP
    detail: str
    fix: str = ""


@dataclass(frozen=True)
class Gpu:
    name: str
    driver: str
    vram_mb: int
    compute_cap: str


def run_command(cmd: list[str]) -> str:
    """Run a console tool without flashing a console window from the GUI app."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    out = subprocess.run(
        cmd, capture_output=True, text=True, timeout=30, check=True, creationflags=flags
    )
    return out.stdout


def parse_nvidia_smi(text: str) -> list[Gpu]:
    gpus = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) in (3, 4) and parts[0]:
            vram = int(float(parts[2])) if parts[2].replace(".", "", 1).isdigit() else 0
            gpus.append(Gpu(parts[0], parts[1], vram, parts[3] if len(parts) == 4 else ""))
    return gpus


def query_gpus(run: Run) -> list[Gpu]:
    try:
        return parse_nvidia_smi(run(SMI_QUERY))
    except subprocess.CalledProcessError as e:
        if "compute_cap" not in (e.stdout or e.output or ""):
            raise
        return parse_nvidia_smi(run(SMI_QUERY_OLD))


def driver_ok(version: str) -> bool:
    try:
        nums = tuple(int(p) for p in version.split(".")[:2])
    except ValueError:
        return False
    return nums >= MIN_DRIVER


NO_DRIVER_FIX = (
    "SAM 3 Roto needs an NVIDIA GPU with the NVIDIA driver installed "
    f"({MIN_DRIVER_TEXT} or newer). Install the driver, restart the computer, then run the "
    "check again."
)


def gpu_checks(run: Run = run_command) -> list[Check]:
    """The GPU and driver rows."""
    try:
        gpus = query_gpus(run)
        why = "nvidia-smi found no NVIDIA GPU"
    except FileNotFoundError:
        gpus, why = [], "No NVIDIA driver found (nvidia-smi is missing)"
    except subprocess.CalledProcessError as e:
        gpus, why = [], f"nvidia-smi failed: {(e.stdout or e.output or '').strip() or e}"
    except (OSError, subprocess.TimeoutExpired) as e:
        gpus, why = [], f"nvidia-smi failed: {e}"
    if not gpus:
        return [
            Check("gpu", "GPU", FAIL, why, NO_DRIVER_FIX),
            Check("driver", "NVIDIA driver", FAIL, why, NO_DRIVER_FIX),
        ]
    g = gpus[0]  # the engine runs on device 0
    detail = f"{g.name}, {round(g.vram_mb / 1024)} GB"
    if g.compute_cap:
        detail += f", compute {g.compute_cap}"
    gpu = Check("gpu", "GPU", PASS, detail)
    if driver_ok(g.driver):
        driver = Check("driver", "NVIDIA driver", PASS, g.driver)
    else:
        fix = f"Update the NVIDIA driver to {MIN_DRIVER_TEXT} or newer (CUDA 12.8), then restart."
        driver = Check("driver", "NVIDIA driver", FAIL, f"{g.driver} is too old", fix)
    return [gpu, driver]


CUDA_FIX = (
    "Restart the computer after a driver update. If CUDA still fails, reinstall SAM 3 Roto "
    "and send the message above to the pipeline team. In a development checkout, run "
    "uv sync --extra engine."
)


def cuda_check(info: Mapping[str, Any]) -> Check:
    """The CUDA row from the engine's `--preflight` report."""
    if info.get("adapter") == "fake":
        return Check("cuda", "CUDA", SKIP, "Development engine (fake adapter): not checked")
    if not info.get("cuda"):
        return Check(
            "cuda", "CUDA", FAIL, str(info.get("error", "CUDA is not available")), CUDA_FIX
        )
    cc = str(info.get("compute_capability", "")).replace(".", "")
    detail = f"CUDA {info.get('cuda_version', '?')}, PyTorch {info.get('torch', '?')}"
    return Check("cuda", "CUDA", PASS, detail + (f", sm_{cc}" if cc else ""))


WEIGHTS_FIX = (
    "Click Set up weights: it shows where to get the file (Hugging Face; an account and "
    "Meta's approval are needed) and where to put it (decision 0014)."
)


def weights_check(state: W.WeightsState) -> Check:
    if not state.present:
        return Check("weights", "SAM 3.1 weights", FAIL, f"Not found: {state.path}", WEIGHTS_FIX)
    if not state.ok:
        detail = f"{state.path}: SHA-256 does not match the SAM 3.1 checkpoint"
        fix = "The file is damaged or not the SAM 3.1 checkpoint. " + WEIGHTS_FIX
        return Check("weights", "SAM 3.1 weights", FAIL, detail, fix)
    return Check("weights", "SAM 3.1 weights", PASS, f"{state.path} (SHA-256 verified)")


def passed(checks: list[Check]) -> bool:
    return all(c.state != FAIL for c in checks)


def check_all(
    run: Run, engine: Callable[[], Mapping[str, Any]], progress: W.Progress | None = None
) -> list[Check]:
    """Every check in order, one after another (the panel runs them side by side).
    `engine` returns the engine's `--preflight` report (`rpc.client.engine_preflight`)."""
    return [*gpu_checks(run), cuda_check(engine()), weights_check(W.verify(progress=progress))]
