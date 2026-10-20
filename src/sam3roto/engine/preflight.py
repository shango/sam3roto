"""`python -m sam3roto.engine --preflight`: can this machine run the engine (FR-APP-01)?

Prints one JSON line and exits: PyTorch and CUDA versions, the device, and whether a CUDA
kernel really runs (a driver too old for the device fails here, not in the first prompt).
The UI reads it through `rpc.client.engine_preflight`; it never imports torch (PRD 4).
"""

import importlib.util
from typing import Any


def report(adapter: str) -> dict[str, Any]:
    if adapter == "fake":
        return {"adapter": "fake"}
    out: dict[str, Any] = {"adapter": adapter, "cuda": False}
    try:
        import torch

        out["torch"] = torch.__version__
        out["cuda_version"] = torch.version.cuda or ""
        if not torch.cuda.is_available():
            out["error"] = "CUDA is not available to PyTorch"
            return out
        props = torch.cuda.get_device_properties(0)
        out["gpu"] = props.name
        out["compute_capability"] = f"{props.major}.{props.minor}"
        out["vram_total_gb"] = round(props.total_memory / 2**30, 2)
        if float((torch.ones(8, device="cuda") * 2).sum().item()) != 16.0:
            out["error"] = "a CUDA test kernel gave a wrong result"
            return out
        out["sam3"] = importlib.util.find_spec("sam3") is not None
        if not out["sam3"]:
            out["error"] = "the sam3 package is not installed in the engine runtime"
            return out
        out["cuda"] = True
    except ImportError as e:
        out["error"] = f"PyTorch or SAM 3 is missing from the engine runtime ({e})"
    except Exception as e:  # reported to the panel, never raised
        out["error"] = f"{type(e).__name__}: {e}"
    return out
