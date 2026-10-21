"""Decision 0015 item 2 (FR-COL-03, FR-COL-04, PRD 8 `cache/`): one pass over the plate makes
SAM's model frames, byte for byte as before, and the viewer's proxies; it resumes, makes a
frame asked for next (item 6), and runs in a child process that stops with its parent."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from sam3roto.core.project import Project
from sam3roto.io.display import DisplayTransform
from sam3roto.io.exr import read_rgb
from sam3roto.io.model_frames import JPEG_PARAMS, ModelFrames
from sam3roto.io.model_input import apply_lut, model_lut, model_scale
from sam3roto.io.plate_cache import (
    PassJob,
    PassProcess,
    model_frames_of,
    order,
    proxy_folder,
    proxy_path,
    run,
)
from sam3roto.io.sequence import scan

PLATE = "plate/plate.####.exr"


def _job(ui_shot: Path, out: Path, proxies: bool = True, **kw: Any) -> PassJob:
    return PassJob(
        pattern=str(ui_shot / PLATE),
        first=1001,
        last=1008,
        rgb_source="R,G,B",
        hold_missing=False,
        gain=1.7,
        knee=0.8,
        long_edge=kw.pop("long_edge", 2048),
        model_dir=str(out / "model"),
        proxy_dir=str(out / "viewer") if proxies else None,
        divisor=kw.pop("divisor", 2),
        **kw,
    )


def _old_model_frame(path: Path, gain: float, knee: float, long_edge: int) -> bytes:
    """What `model_frames.build` wrote for one frame before decision 0015."""
    rgb = read_rgb(path, "R,G,B", "half")
    h, w = rgb.shape[:2]
    scale = model_scale(w, h, long_edge)
    img = apply_lut(rgb, model_lut(gain, knee))
    if scale < 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), JPEG_PARAMS)
    assert ok
    return buf.tobytes()


def _collect(job: PassJob, stop_after: int | None = None) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    frames = 0

    def report(e: dict[str, Any]) -> None:
        nonlocal frames
        events.append(e)
        frames += "frame" in e

    run(job, report, stop=lambda: stop_after is not None and frames >= stop_after)
    return events


@pytest.mark.parametrize(("long_edge", "size"), [(2048, (160, 100)), (128, (128, 80))])
def test_model_frames_are_byte_for_byte_what_the_old_builder_wrote(
    ui_shot: Path, tmp_path: Path, long_edge: int, size: tuple[int, int]
) -> None:
    """FR-COL-03: the model input does not change with the new pass (with and without the
    long-edge cap shrinking the plate)."""
    job = _job(ui_shot, tmp_path, proxies=False, long_edge=long_edge)
    events = _collect(job)
    mf = ModelFrames.load(tmp_path / "model")
    assert mf is not None and (mf.first, mf.count, (mf.width, mf.height)) == (1001, 8, size)
    seq = scan(job.pattern)
    for f in range(1001, 1009):
        assert mf.path(f).read_bytes() == _old_model_frame(seq.path(f), 1.7, 0.8, long_edge)
    assert [e for e in events if "model_ready" in e] == [{"model_ready": True}]
    assert not list((tmp_path / "model").glob("*.tmp"))


def test_proxies_show_the_display_transform_at_the_proxy_size(
    ui_shot: Path, tmp_path: Path
) -> None:
    """FR-COL-04: what the viewer showed before, half size, through JPEG."""
    job = _job(ui_shot, tmp_path, divisor=2)
    _collect(job)
    seq = scan(job.pattern)
    for f in (1001, 1005):
        want = DisplayTransform()(read_rgb(seq.path(f)))
        want = cv2.resize(want, (80, 50), interpolation=cv2.INTER_AREA)
        raw = cv2.imread(str(proxy_path(tmp_path / "viewer", 1001, f)))
        assert raw is not None
        got = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        assert got.shape == (50, 80, 3)
        diff = np.abs(got.astype(int) - want.astype(int))
        assert diff.mean() < 1.5 and np.percentile(diff, 99) <= 8  # JPEG q95 4:4:4, noisy


def test_display_table_is_the_ocio_transform_exactly() -> None:
    """Decision 0015 item 2: the OCIO display transform as one entry per half value gives
    exactly what OCIO gives, on colours and HDR values alike."""
    rng = np.random.default_rng(5)
    rgb = rng.lognormal(-1.5, 2.0, (64, 96, 3)) * rng.choice([1, -1], (64, 96, 3), p=[0.95, 0.05])
    half = rgb.astype(np.float16)
    disp = DisplayTransform()
    assert np.array_equal(disp.half(half), disp(half.astype(np.float32)))


def test_order_puts_the_frame_on_screen_first_then_in_to_out() -> None:
    assert order(1001, 1010, 1005, 1003, 1007) == [
        *(1005, 1003, 1004, 1006, 1007),
        *(1001, 1002, 1008, 1009, 1010),
    ]
    assert order(1001, 1004, None, None, None) == [1001, 1002, 1003, 1004]
    assert order(1001, 1004, 2000, 900, 3000) == [1001, 1002, 1003, 1004]


def test_a_stopped_pass_resumes_where_it_left_off(ui_shot: Path, tmp_path: Path) -> None:
    job = _job(ui_shot, tmp_path, start=1004, workers=1)
    first = _collect(job, stop_after=3)
    assert [e["frame"] for e in first if "frame" in e] == [1004, 1001, 1002]
    written = {int(p.stem) + 1001 for p in (tmp_path / "model").glob("*.jpg")}
    assert 3 <= len(written) <= 5  # frames already in flight finish
    assert ModelFrames.load(tmp_path / "model") is None  # not every model frame yet
    second = _collect(job)
    rest = [e["frame"] for e in second if "frame" in e]
    assert sorted(rest) == sorted(set(range(1001, 1009)) - written)
    assert {"model_ready": True} in second
    full = tmp_path / "full"
    _collect(_job(ui_shot, full))
    for name in ("model", "viewer"):
        for f in range(8):
            a = (tmp_path / name / f"{f:05d}.jpg").read_bytes()
            assert a == (full / name / f"{f:05d}.jpg").read_bytes()
    assert _collect(job) == [{"model_ready": True}]  # nothing left to do


def test_a_frame_asked_for_goes_next(ui_shot: Path, tmp_path: Path) -> None:
    """Decision 0015 item 6: a click ahead of the pass has its frame made next."""
    asked = [[1007, 1003]]
    events: list[dict[str, Any]] = []
    job = _job(ui_shot, tmp_path, start=1001, workers=1)
    run(job, events.append, urgent=lambda: asked.pop() if asked else [])
    got = [e["frame"] for e in events if "frame" in e]
    assert got == [1007, 1003, 1001, 1002, 1004, 1005, 1006, 1008]
    assert {"model_ready": True} in events


def test_model_frames_of_a_job_before_any_exists(ui_shot: Path, tmp_path: Path) -> None:
    """What the engine answers `session.open` with before the pass has finished."""
    job = _job(ui_shot, tmp_path, long_edge=128)
    before = model_frames_of(job)
    _collect(job)
    assert before == ModelFrames.load(tmp_path / "model")


def test_pass_process_makes_a_frame_asked_for_next(ui_shot: Path, tmp_path: Path) -> None:
    """The child takes frames to make next from its stdin (one at a time with `delay`)."""
    proc = PassProcess(_job(ui_shot, tmp_path, delay=0.2))
    proc.prioritize(1008)
    got = [e["frame"] for e in proc if "frame" in e]
    assert sorted(got) == list(range(1001, 1009))
    assert got.index(1008) <= 2, got  # in order it comes last


def test_proxies_for_a_project_whose_model_frames_exist(ui_shot: Path, tmp_path: Path) -> None:
    """Projects made before decision 0015: the session can open at once while the proxies
    are still being made."""
    _collect(_job(ui_shot, tmp_path, proxies=False))
    events = _collect(_job(ui_shot, tmp_path))
    assert events[0] == {"model_ready": True}
    assert all(e["proxy"] and not e["model"] for e in events[1:])
    assert len(events) == 9


def test_proxy_folder_names_plate_display_and_size(ui_project: Path) -> None:
    plate = Project.load(ui_project).plate
    half = proxy_folder(ui_project, plate, 2)
    assert half.parent == ui_project / "cache" / "viewer"
    assert proxy_folder(ui_project, plate, 2) == half
    assert proxy_folder(ui_project, plate, 4) != half
    plate.rgb_source = "other.R,other.G,other.B"
    assert proxy_folder(ui_project, plate, 2) != half


def test_pass_process_reports_and_stops_with_its_parent(ui_shot: Path, tmp_path: Path) -> None:
    """The child prints its reports; closing its stdin ends it."""
    proc = PassProcess(_job(ui_shot, tmp_path / "a"))
    events = list(proc)
    assert events[-1] == {"done": True} and {"model_ready": True} in events
    assert sorted(e["frame"] for e in events if "frame" in e) == list(range(1001, 1009))
    assert proc.proc.wait(timeout=10) == 0
    slow = PassProcess(_job(ui_shot, tmp_path / "b", workers=1))
    slow.stop()
    assert slow.proc.poll() is not None


def test_pass_process_reports_errors(tmp_path: Path) -> None:
    job = PassJob(
        pattern=str(tmp_path / "none.####.exr"),
        first=1,
        last=2,
        rgb_source="R,G,B",
        hold_missing=False,
        gain=1.0,
        knee=0.8,
        long_edge=2048,
        model_dir=str(tmp_path / "m"),
    )
    events = list(PassProcess(job))
    assert len(events) == 1 and "error" in events[0]
