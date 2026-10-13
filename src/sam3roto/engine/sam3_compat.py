"""Import shims for the pinned sam3 commit (docs/sam3_api_notes.md).

`sam3.model_builder` does `import pkg_resources` at module level and uses only
`pkg_resources.resource_filename` to find its bundled BPE vocabulary. setuptools 81+
no longer ships `pkg_resources`, so when it is missing we register a minimal stand-in
backed by `importlib.resources`. Import sam3 only through `load_model_builder`, so the
shim is always in place first (`import sam3` alone pulls in `model_builder`).

`sam3.model.decoder.functional_attention` (the detector's DETR decoder, used by every
prompt type) wraps attention in `sdpa_kernel(SDPBackend.FLASH_ATTENTION)`. PyTorch's
Windows wheels are built without FlashAttention, so that raises "No available kernel".
When flash is unavailable, `widen_flash_only_sdpa` lets that one call site fall back to
memory-efficient attention (same exact attention, bf16 rounding differences only), then
math. Found in the B2 spike.

`Sam3MultiplexTracking._build_sam2_output` returns `{}` when a frame has no cached
detector output, discarding the tracker's fresh masks. Only a text or box prompt fills
that cache, so click-only objects come back empty on their first click and on every
propagated frame. `fix_sam2_output_cache_miss` gives it the behaviour of SAM 3's
`_build_tracker_output`: start from the cache if present, then merge the tracker masks.
Found in the B2 spike.

`Sam3BasePredictor.start_session` always passes `offload_state_to_cpu`, which the 3.1
model's `init_state` does not accept, so every `start_session` request raised TypeError.
`fix_init_state_offload_kwarg` accepts the flag and refuses True (3.1 has no such mode).

The detector's tracking window is one frame short. The tracker processes `start..start+m`
forward and `start-1..start-m` in reverse (`_get_processing_order`), but both detector
paths (`forward_video_grounding_multigpu`, `forward_video_grounding_batched_multigpu`)
treat the far end as exclusive. On the last frame the batched path slices an empty
feature tensor and text or box propagation crashes in `_prepare_memory_conditioned_features`
(B2: crash with m=99 on a 240-frame folder, all 240 frames fine with m=240). The per-frame
path silently reuses the previous frame instead. `fix_detector_window_end` passes m+1,
clamped to the frames that exist.
"""

import functools
import importlib
import importlib.resources
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any


def resource_filename(package: str, resource: str) -> str:
    """`pkg_resources.resource_filename` for a package installed as a plain directory."""
    target = importlib.resources.files(package).joinpath(*resource.split("/"))
    if not isinstance(target, Path):
        raise NotImplementedError(
            f"{package} is not installed as a directory; cannot resolve {resource!r}"
        )
    return str(target)


def _has_real_pkg_resources() -> bool:
    return importlib.util.find_spec("pkg_resources") is not None


def ensure_pkg_resources() -> None:
    """Register the stand-in unless `pkg_resources` is loaded or importable. Idempotent."""
    if "pkg_resources" in sys.modules or _has_real_pkg_resources():
        return
    shim = ModuleType("pkg_resources", "sam3roto stand-in: resource_filename only.")
    vars(shim)["resource_filename"] = resource_filename
    sys.modules["pkg_resources"] = shim


def widen_flash_only_sdpa() -> bool:
    """Patch the decoder's flash-only `sdpa_kernel` when this torch has no flash kernel.

    Returns True if the patch is active. Idempotent. Only `sam3.model.decoder` is
    touched; the other sam3 call sites already allow several backends.
    """
    import torch  # pyright: ignore[reportMissingImports]
    from torch.nn.attention import (  # pyright: ignore[reportMissingImports]
        SDPBackend,
        sdpa_kernel,
    )

    decoder = vars(importlib.import_module("sam3.model.decoder"))
    if getattr(decoder["sdpa_kernel"], "_sam3roto_widened", False):
        return True
    if torch.backends.cuda.is_flash_attention_available():
        return False
    fallback = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]

    def widened(backends: SDPBackend | list[SDPBackend], set_priority: bool = False) -> Any:
        if backends == SDPBackend.FLASH_ATTENTION or backends == [SDPBackend.FLASH_ATTENTION]:
            backends = fallback
        return sdpa_kernel(backends, set_priority)

    vars(widened)["_sam3roto_widened"] = True
    decoder["sdpa_kernel"] = widened
    return True


def _build_sam2_output(
    self: object,
    inference_state: dict[str, Any],
    frame_idx: int,
    refined_obj_id_to_mask: dict[int, Any] | None = None,
) -> dict[int, Any]:
    """`Sam3MultiplexTracking._build_sam2_output` with SAM 3's cache-miss handling."""
    out = dict(inference_state.get("cached_frame_outputs", {}).get(frame_idx, {}))
    for obj_id, mask in (refined_obj_id_to_mask or {}).items():
        assert mask is not None, f"Refined mask data must be provided for obj_id {obj_id}"
        out[obj_id] = mask
    return out


def fix_sam2_output_cache_miss() -> None:
    """Replace the 3.1 multiplex `_build_sam2_output` (see module docstring). Idempotent."""
    tracking = importlib.import_module("sam3.model.sam3_multiplex_tracking")
    tracking.Sam3MultiplexTracking._build_sam2_output = _build_sam2_output


def fix_init_state_offload_kwarg() -> None:
    """Let 3.1 `init_state` take `offload_state_to_cpu=False` (see module docstring). Idempotent."""
    tracking = importlib.import_module("sam3.model.sam3_multiplex_tracking")
    cls = tracking.Sam3MultiplexTrackingWithInteractivity
    original = cls.init_state
    if getattr(original, "_sam3roto_fixed", False):
        return

    @functools.wraps(original)
    def init_state(self: object, *args: Any, offload_state_to_cpu: bool = False, **kw: Any) -> Any:
        if offload_state_to_cpu:
            raise NotImplementedError("SAM 3.1 init_state has no offload_state_to_cpu")
        return original(self, *args, **kw)

    vars(init_state)["_sam3roto_fixed"] = True
    cls.init_state = init_state


def inclusive_window_kwargs(kw: dict[str, Any]) -> dict[str, Any]:
    """Detector kwargs with the tracking window's far end made inclusive (see docstring)."""
    m = kw.get("max_frame_num_to_track")
    if m is None:
        return kw
    start = kw.get("propagate_in_video_start_frame_idx") or 0
    if kw.get("track_in_reverse", False):
        m = min(m + 1, start + 1)  # lowest frame start-m, not below 0
    else:
        m = min(m + 1, kw["num_frames"] - start)  # highest frame start+m, not past the end
    return {**kw, "max_frame_num_to_track": m}


def _with_inclusive_window(original: Any) -> Any:
    @functools.wraps(original)
    def wrapped(self: object, **kw: Any) -> Any:  # upstream call sites pass keywords only
        return original(self, **inclusive_window_kwargs(kw))

    vars(wrapped)["_sam3roto_fixed"] = True
    return wrapped


def fix_detector_window_end() -> None:
    """Wrap both detector entry points with `inclusive_window_kwargs`. Idempotent."""
    detector = importlib.import_module("sam3.model.sam3_multiplex_detector")
    cls = detector.Sam3MultiplexDetector
    for name in ("forward_video_grounding_multigpu", "forward_video_grounding_batched_multigpu"):
        original = getattr(cls, name)
        if not getattr(original, "_sam3roto_fixed", False):
            setattr(cls, name, _with_inclusive_window(original))


def load_model_builder() -> ModuleType:
    """Import `sam3.model_builder` with the shims and fixes in place."""
    ensure_pkg_resources()
    builder = importlib.import_module("sam3.model_builder")
    widen_flash_only_sdpa()
    fix_sam2_output_cache_miss()
    fix_init_state_offload_kwarg()
    fix_detector_window_end()
    return builder
