"""PRD 3 (pinned sam3): the pkg_resources stand-in lets sam3 import on setuptools 81+."""

import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

import sam3roto
from sam3roto.engine import sam3_compat


@pytest.fixture
def no_pkg_resources(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    saved = sys.modules.pop("pkg_resources", None)
    monkeypatch.setattr(sam3_compat, "_has_real_pkg_resources", lambda: False)
    yield
    sys.modules.pop("pkg_resources", None)
    if saved is not None:
        sys.modules["pkg_resources"] = saved


def test_resource_filename_resolves_package_files() -> None:
    expected = Path(sam3roto.__file__).parent / "engine" / "adapter.py"
    got = sam3_compat.resource_filename("sam3roto", "engine/adapter.py")
    assert Path(got) == expected
    assert Path(got).is_file()


def test_shim_registered_when_pkg_resources_missing(no_pkg_resources: None) -> None:
    sam3_compat.ensure_pkg_resources()
    import pkg_resources  # pyright: ignore[reportMissingImports]

    path = pkg_resources.resource_filename("sam3roto", "engine/adapter.py")
    assert Path(path).is_file()


def test_shim_is_idempotent(no_pkg_resources: None) -> None:
    sam3_compat.ensure_pkg_resources()
    first = sys.modules["pkg_resources"]
    sam3_compat.ensure_pkg_resources()
    assert sys.modules["pkg_resources"] is first


def test_existing_pkg_resources_left_alone(no_pkg_resources: None) -> None:
    real = ModuleType("pkg_resources")
    sys.modules["pkg_resources"] = real
    sam3_compat.ensure_pkg_resources()
    assert sys.modules["pkg_resources"] is real


def _tracker_frames(n: int, start: int, m: int, reverse: bool) -> range:
    """`Sam3MultiplexTracking._get_processing_order` at the pin."""
    if reverse:
        return range(start - 1, max(start - m, 0) - 1, -1)
    return range(start, min(start + m, n - 1) + 1)


def _detector_ranges(n: int, start: int, m: int, reverse: bool) -> list[tuple[int, int]]:
    """Valid [lo, hi) of `forward_video_grounding_multigpu` and its batched variant."""
    if reverse:
        return [(max(0, start - m + 1), n), (start - m + 1, start)]
    return [(0, min(n, start + m)), (start, start + m)]


@pytest.mark.parametrize("reverse", [False, True])
def test_detector_window_covers_every_tracked_frame(reverse: bool) -> None:
    """B2: the detector window was one frame short, so text propagation crashed on its
    last frame. After the fix every tracked frame is inside both detector windows, and
    the batched window never runs past the frames that exist."""
    missed_before = 0
    for n in (1, 2, 5, 17, 40):
        for start in range(n):
            for m in range(1, n + 2):
                frames = _tracker_frames(n, start, m, reverse)
                kw = {
                    "num_frames": n,
                    "propagate_in_video_start_frame_idx": start,
                    "max_frame_num_to_track": m,
                    "track_in_reverse": reverse,
                }
                fixed = sam3_compat.inclusive_window_kwargs(kw)["max_frame_num_to_track"]
                for lo, hi in _detector_ranges(n, start, fixed, reverse):
                    assert all(lo <= f < hi for f in frames), (n, start, m, lo, hi)
                    assert 0 <= lo and hi <= n
                missed_before += any(
                    not lo <= f < hi
                    for lo, hi in _detector_ranges(n, start, m, reverse)
                    for f in frames
                )
    assert missed_before > 0


def test_detector_window_untouched_without_limit() -> None:
    kw = {"num_frames": 10, "max_frame_num_to_track": None}
    assert sam3_compat.inclusive_window_kwargs(kw) is kw
