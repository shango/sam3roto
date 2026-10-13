"""PRD 3 (pinned sam3): sam3 imports through the compat shim and finds its bundled vocab."""

import inspect
from pathlib import Path
from typing import Any

import pytest

from sam3roto.engine import sam3_compat
from sam3roto.engine.sam3_compat import load_model_builder, resource_filename

pytestmark = pytest.mark.gpu


def test_sam3_model_builder_imports() -> None:
    builder = load_model_builder()
    assert hasattr(builder, "build_sam3_multiplex_video_predictor")


def test_sam3_bpe_vocab_resolves() -> None:
    load_model_builder()
    assert Path(resource_filename("sam3", "assets/bpe_simple_vocab_16e6.txt.gz")).is_file()


def test_torchvision_ops_run_on_cuda() -> None:
    """sam3 box and text prompts call roi_align on CUDA; PyPI's CPU wheel fails there (B2)."""
    import torch  # pyright: ignore[reportMissingImports]
    from torchvision.ops.roi_align import roi_align  # pyright: ignore[reportMissingImports]

    x = torch.rand(1, 4, 16, 16, device="cuda")
    boxes = torch.tensor([[0.0, 0.0, 0.0, 8.0, 8.0]], device="cuda")
    # torch.fx.wrap's annotation makes pyright type roi_align as str.
    out = roi_align(x, boxes, (2, 2))  # pyright: ignore[reportCallIssue]
    assert out.shape == (1, 4, 2, 2)


def test_decoder_flash_only_attention_runs() -> None:
    """The DETR decoder asks for flash-only SDPA, which Windows torch lacks (B2)."""
    import torch  # pyright: ignore[reportMissingImports]
    from torch.nn.attention import SDPBackend  # pyright: ignore[reportMissingImports]

    load_model_builder()
    from sam3.model import decoder  # pyright: ignore[reportMissingImports]

    q = torch.rand(2, 8, 64, 32, device="cuda", dtype=torch.bfloat16)
    with decoder.sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        out = torch.nn.functional.scaled_dot_product_attention(q, q, q)
    assert out.shape == q.shape
    assert torch.isfinite(out).all()


def test_sam2_output_keeps_tracker_masks_on_cache_miss() -> None:
    """Click-only objects: 3.1 dropped tracker masks for frames with no detector cache (B2)."""
    load_model_builder()
    from sam3.model.sam3_multiplex_tracking import (  # pyright: ignore[reportMissingImports]
        Sam3MultiplexTracking,
    )

    build: Any = Sam3MultiplexTracking._build_sam2_output
    assert build is sam3_compat._build_sam2_output
    state: dict[str, object] = {"cached_frame_outputs": {3: {7: "det"}}}
    assert build(None, state, 5, {1: "trk"}) == {1: "trk"}
    assert build(None, state, 3, {1: "trk"}) == {7: "det", 1: "trk"}
    assert build(None, state, 3) == {7: "det"}
    assert state["cached_frame_outputs"] == {3: {7: "det"}}


def test_init_state_takes_offload_state_flag() -> None:
    """The predictor always passes offload_state_to_cpu; 3.1 init_state rejected it (B2)."""
    load_model_builder()
    from sam3.model.sam3_multiplex_tracking import (  # pyright: ignore[reportMissingImports]
        Sam3MultiplexTrackingWithInteractivity,
    )

    init_state: Any = Sam3MultiplexTrackingWithInteractivity.init_state
    params = inspect.signature(init_state, follow_wrapped=False).parameters
    assert "offload_state_to_cpu" in params
    with pytest.raises(NotImplementedError):
        init_state(None, resource_path="unused", offload_state_to_cpu=True)


def test_detector_window_fix_installed() -> None:
    """Text propagation crashed on the window's last frame (B2); both detector paths wrapped."""
    load_model_builder()
    load_model_builder()  # idempotent: no double wrapping
    from sam3.model.sam3_multiplex_detector import (  # pyright: ignore[reportMissingImports]
        Sam3MultiplexDetector,
    )

    for name in ("forward_video_grounding_multigpu", "forward_video_grounding_batched_multigpu"):
        method: Any = getattr(Sam3MultiplexDetector, name)
        assert getattr(method, "_sam3roto_fixed", False)
        assert not getattr(method.__wrapped__, "_sam3roto_fixed", False)
