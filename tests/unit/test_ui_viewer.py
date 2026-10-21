"""M2.2 display transform, proxy cache, frame loader and viewer (PRD 6 display path, 11;
FR-COL-03, FR-COL-04, NFR-02 cache)."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPointF, QRectF, QThread
from PySide6.QtGui import QTransform
from PySide6.QtWidgets import QApplication

from sam3roto.core.project import Project
from sam3roto.io import model_frames
from sam3roto.io.display import DisplayTransform
from sam3roto.io.exr import read_rgb
from sam3roto.io.frame_cache import FrameCache
from sam3roto.io.plate_cache import PassJob, proxy_path, run
from sam3roto.io.sequence import scan
from sam3roto.ui import load_time
from sam3roto.ui.frames import FULL, MODEL, PLATE, FrameLoader
from sam3roto.ui.main_window import MainWindow
from sam3roto.ui.viewer import Viewer


def _srgb(x: np.ndarray) -> np.ndarray:
    """IEC 61966-2-1 encoding (PRD 6 step 4), clamped."""
    x = np.clip(x.astype(np.float64), 0.0, None)
    v = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return np.clip(v, 0.0, 1.0)


def test_display_transform_is_the_srgb_viewer() -> None:
    """FR-COL-04: the OCIO view is the piecewise sRGB encoding (Nuke's default viewer)."""
    v = np.linspace(-0.2, 2.0, 3001, dtype=np.float32)
    rgb = np.stack([v, v[::-1], np.full_like(v, 0.18)], axis=-1)[None]
    before = rgb.copy()
    out = DisplayTransform()(rgb)
    assert out.dtype == np.uint8 and out.shape == rgb.shape
    np.testing.assert_array_equal(rgb, before)  # the plate data is never modified
    ref = np.round(_srgb(rgb) * 255.0)
    assert np.abs(out.astype(np.int16) - ref).max() <= 1  # 1/255 (PRD 6 tolerance)


def test_proxy_cache_drops_the_least_recently_used() -> None:
    cache = FrameCache(budget=300)
    for f in range(3):
        cache.put(("plate", f), np.zeros(100, np.uint8))
    assert cache.get(("plate", 0)) is not None  # 0 is now the most recent
    cache.put(("plate", 3), np.zeros(100, np.uint8))
    assert ("plate", 1) not in cache and ("plate", 0) in cache and len(cache) == 3
    cache.put(("plate", 9), np.zeros(1000, np.uint8))  # larger than the budget: not kept
    assert ("plate", 9) not in cache and cache.used == 300
    cache.put(("plate", 3), np.zeros(50, np.uint8))  # replacing frees the old size
    assert cache.used == 250


@pytest.mark.parametrize("proxy", ["full", "half"])
def test_loader_reads_the_plate_through_the_display_transform(
    qapp: QApplication, ui_project: Path, wait_until: Any, proxy: str
) -> None:
    plate = Project.load(ui_project).plate
    loader = FrameLoader(plate, FrameCache(1 << 30), threads=2, proxy=proxy)
    on_ui: list[bool] = []
    loader.ready.connect(lambda k, f: on_ui.append(QThread.currentThread() is qapp.thread()))
    assert loader.get(PLATE, 1003) is None
    wait_until(lambda: (PLATE, 1003) in loader.cache)
    wait_until(lambda: bool(on_ui))
    img = loader.get(PLATE, 1003)
    assert img is not None and on_ui == [True]
    path = Path(plate.pattern.replace("####", "1003"))
    want = DisplayTransform()(read_rgb(path, plate.rgb_source))
    if proxy == "full":
        np.testing.assert_array_equal(img, want)
    else:
        assert img.shape == (want.shape[0] // 2, want.shape[1] // 2, 3)
    loader.shutdown()


def test_loader_reports_model_frames_before_the_session(ui_project: Path, wait_until: Any) -> None:
    loader = FrameLoader(Project.load(ui_project).plate, FrameCache(1 << 20), threads=1)
    failed: list[str] = []
    loader.failed.connect(lambda k, f, why: failed.append(why))
    assert loader.get(MODEL, 1001) is None
    wait_until(lambda: bool(failed))
    assert "session" in failed[0]
    loader.shutdown()


def test_new_model_frames_replace_the_cached_ones(
    ui_project: Path, tmp_path: Path, wait_until: Any
) -> None:
    """FR-COL-02: after a Color tab change the model view shows the new frames, never a
    frame cached from the old model input."""
    plate = Project.load(ui_project).plate
    seq = scan(plate.pattern)
    a = model_frames.build(seq, plate.rgb_source, 1.0, 0.8, 2048, tmp_path / "a")
    b = model_frames.build(seq, plate.rgb_source, 4.0, 0.8, 2048, tmp_path / "b")
    loader = FrameLoader(plate, FrameCache(1 << 30), threads=1)
    loader.set_model_frames(a)
    loader.get(PLATE, 1001)
    wait_until(lambda: loader.get(MODEL, 1001) is not None)
    old = loader.get(MODEL, 1001)
    loader.set_model_frames(b)
    assert len(loader.cache) == 1  # the plate proxy stays, the old model frame is dropped
    wait_until(lambda: loader.get(MODEL, 1001) is not None)
    new = loader.get(MODEL, 1001)
    assert old is not None and new is not None and new.mean() > old.mean()
    loader.shutdown()


def test_viewer_puts_images_on_plate_pixels(qapp: QApplication) -> None:
    """Pixel (i, j) of the plate covers [i - 0.5, i + 0.5]: a half-size proxy maps plate
    pixels 2 and 3 to its pixel 1."""
    v = Viewer(opengl=False)
    v.set_plate(8, 6)
    v.show_image(np.zeros((3, 4, 3), np.uint8))
    p = v.image.mapFromScene(QPointF(3.0, 2.0))
    assert (p.x(), p.y()) == (1.75, 1.25)
    v.show_image(np.zeros((6, 8, 3), np.uint8), QRectF(1.5, 0.5, 8, 6))  # data window offset
    p = v.image.mapFromScene(QPointF(2.0, 1.0))
    assert (p.x(), p.y()) == (0.5, 0.5)


def test_viewer_fit_and_actual_pixels(qapp: QApplication) -> None:
    v = Viewer(opengl=False)
    v.resize(420, 320)
    v.show()  # the viewport has its size once shown
    qapp.processEvents()
    v.set_plate(1600, 1200)
    v.fit()
    assert 0.18 < v.zoom_factor() < 0.27
    v.one_to_one()
    assert v.zoom_factor() == 1.0


def test_main_window_steps_frames_and_shows_the_model_view(
    fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """FR-COL-03: the model view shows the 8-bit frames SAM receives."""
    win = MainWindow(fake_engine_args)
    win.open_project(ui_project)
    assert win.frame == 1001 and win.frame_label.text() == "Frame 1001"
    wait_until(lambda: not win.viewer.image.pixmap().isNull())
    assert win.viewer.image.pixmap().size().toTuple() == (80, 50)  # PRF-G14: half
    win.go_to(1002)
    assert win.frame_label.text() == "Frame 1002"
    win.go_to(5000)  # clamped to the plate
    assert win.frame == 1008
    assert not win.act_model_view.isEnabled()  # no model frames before the session
    wait_until(lambda: win.session is not None)
    assert win.act_model_view.isEnabled()
    win.act_model_view.trigger()
    assert win.view_kind() == MODEL
    loader = win.loader
    assert loader is not None
    wait_until(lambda: loader.cached(MODEL, 1008))
    wait_until(lambda: win.viewer.image.pixmap().cacheKey() != 0)
    win.close()


def test_frame_on_screen_overtakes_prefetches(ui_project: Path, wait_until: Any) -> None:
    """PRD 11 playback: stepping queues prefetches; the frame asked for comes first."""
    loader = FrameLoader(Project.load(ui_project).plate, FrameCache(1 << 30), threads=1)
    order: list[int] = []
    loader.ready.connect(lambda k, f: order.append(f))
    loader.prefetch(PLATE, range(1002, 1009))
    assert loader.get(PLATE, 1001) is None
    wait_until(lambda: len(order) == 8)
    assert order.index(1001) <= 1  # at most the prefetch already being read goes first
    assert sorted(order) == list(range(1001, 1009))
    loader.shutdown()


def test_loader_reads_the_proxy_the_plate_cache_made(
    qapp: QApplication, ui_project: Path, wait_until: Any, tmp_path: Path
) -> None:
    """Decision 0015 item 2: a frame with a proxy on disk is that JPEG, not a new EXR read."""
    plate = Project.load(ui_project).plate
    proxies = tmp_path / "viewer"
    job = PassJob(
        pattern=plate.pattern,
        first=plate.first,
        last=plate.last,
        rgb_source=plate.rgb_source,
        hold_missing=False,
        gain=1.0,
        knee=0.8,
        long_edge=2048,
        model_dir=str(tmp_path / "model"),
        proxy_dir=str(proxies),
        divisor=2,
    )
    run(job, lambda e: None)
    loader = FrameLoader(plate, FrameCache(1 << 30), threads=2, proxy="half", proxies=proxies)
    wait_until(lambda: loader.get(PLATE, 1003) is not None)
    raw = cv2.imread(str(proxy_path(proxies, plate.first, 1003)))
    assert raw is not None
    np.testing.assert_array_equal(loader.get(PLATE, 1003), cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
    loader.shutdown()


def test_at_rest_and_zoomed_in_the_frame_shows_at_full_resolution(
    fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """Decision 0015 item 2: half-size proxies while playing or zoomed out; with the playhead
    at rest and the zoom past what the proxy holds, the frame at full resolution."""
    win = MainWindow(fake_engine_args)
    win.open_project(ui_project)
    loader = win.loader
    assert loader is not None

    def size() -> tuple[int, int]:
        return win.viewer.image.pixmap().size().toTuple()

    win.viewer.setTransform(QTransform.fromScale(0.25, 0.25))  # zoomed out
    wait_until(lambda: size() == (80, 50))
    assert not win._wants_full()
    win.viewer.one_to_one()  # one plate px per screen px: twice what a half proxy holds
    wait_until(lambda: size() == (160, 100))
    win.go_to(1002)
    wait_until(lambda: loader.cached(FULL, 1002) and size() == (160, 100))
    win.toggle_play()
    assert not win._wants_full()  # playback stays on the proxies
    win.toggle_play()
    wait_until(lambda: loader.cached(FULL, win.frame) and size() == (160, 100))
    win.close()


def test_busy_rings_march_and_go(qapp: QApplication) -> None:
    """Decision 0015 item 5: a ring at each click waiting for its mask, the same size on
    screen at any zoom, its dashes moving."""
    v = Viewer(opengl=False)
    v.set_plate(200, 100)
    v.set_busy([(10.0, 20.0), (50.0, 60.0)])
    assert len(v.busy) == 4 and v._spin.isActive()
    assert v.busy[0].pos().toTuple() == (10.0, 20.0)
    before = v.busy[1].pen().dashOffset()
    v._march()
    assert v.busy[1].pen().dashOffset() != before
    v.set_busy([])
    assert v.busy == [] and not v._spin.isActive()


def test_load_time_is_remembered(tmp_path: Path) -> None:
    assert load_time.expected() == load_time.DEFAULT_S  # nothing remembered yet
    load_time.remember(21.37)
    assert load_time.expected() == 21.4
    load_time.load_path().write_text("not json", encoding="utf-8")
    assert load_time.expected() == load_time.DEFAULT_S
