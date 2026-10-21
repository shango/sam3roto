"""M2.3 masks in the viewer and the object list (PRD 11; FR-LAY-01, FR-LAY-05)."""

import json
import threading
import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from sam3roto.core.project import Project, project_file
from sam3roto.store.masks import MaskStore
from sam3roto.ui import overlays as O
from sam3roto.ui.main_window import MainWindow
from sam3roto.ui.objects import LOCKED, NAME, VISIBLE, ObjectList
from sam3roto.ui.overlays import FILL_ALPHA, MaskOverlays, build_overlay


def _square(h: int, w: int, x0: int, y0: int, size: int) -> np.ndarray:
    m = np.zeros((h, w), bool)
    m[y0 : y0 + size, x0 : x0 + size] = True
    return m


def test_overlay_front_object_wins_and_outlines_are_plate_pixels() -> None:
    """PRD 11: fill at 35% per object, the front object on top; masks at model size (half
    the plate here) give outlines in plate px."""
    back, front = _square(20, 40, 2, 2, 10), _square(20, 40, 8, 4, 6)
    ov = build_overlay(
        1001, {"a": back, "b": front}, [("a", "#ff0000"), ("b", "#0000ff")], (80, 40)
    )
    assert ov.fill is not None and ov.fill.shape == (20, 40, 4)
    assert tuple(ov.fill[3, 3]) == (255, 0, 0, FILL_ALPHA)  # back only
    assert tuple(ov.fill[5, 9]) == (0, 0, 255, FILL_ALPHA)  # both: front wins
    assert ov.fill[0, 0, 3] == 0
    (color, (poly,)), _ = ov.outlines
    assert color == "#ff0000"
    # Boundary pixel centres 2..11 at model size are plate px (i + 0.5) * 2 - 0.5.
    assert poly[:, 0].min() == 4.5 and poly[:, 0].max() == 22.5
    assert build_overlay(1, {}, [("a", "#ff0000")], (80, 40)).fill is None


def _project(tmp_path: Path) -> Project:
    from sam3roto.core.project import PlateInfo

    proj = Project(PlateInfo("p.####.exr", 1001, 1010, 80, 40))
    for name in ("car", "tree", "sky"):
        proj.add_object(name)
    return proj


def test_object_list_edits_the_project(qapp: QApplication, tmp_path: Path) -> None:
    """FR-LAY-01 (rename, show/hide, lock), FR-LAY-05 (order, front first)."""
    proj = _project(tmp_path)
    ol = ObjectList()
    ol.set_objects(proj)
    assert ol.ids() == proj.layer_order == ["obj_0003", "obj_0002", "obj_0001"]
    changed: list[bool] = []
    ol.changed.connect(lambda: changed.append(True))
    ol.item("obj_0001").setCheckState(VISIBLE, Qt.CheckState.Unchecked)
    ol.item("obj_0002").setCheckState(LOCKED, Qt.CheckState.Checked)
    ol.item("obj_0003").setText(NAME, "car")  # taken: refused
    assert ol.item("obj_0003").text(NAME) == "sky"
    ol.item("obj_0003").setText(NAME, "clouds")
    moved = ol.takeTopLevelItem(2)  # car to the front
    assert moved is not None
    ol.insertTopLevelItem(0, moved)
    ol.apply_to(proj)
    assert len(changed) == 3
    assert proj.layer_order == ["obj_0001", "obj_0003", "obj_0002"]
    assert not proj.object("obj_0001").visible and proj.object("obj_0002").locked
    assert proj.object("obj_0003").name == "clouds"
    ol.select("obj_0002")
    assert ol.selected() == "obj_0002"


def test_overlays_follow_new_mask_versions(
    qapp: QApplication, tmp_path: Path, wait_until: Any
) -> None:
    path = tmp_path / "masks.sqlite"
    ov = MaskOverlays(path, (40, 20))
    styles = [("a", "#00ff00")]
    ready: list[int] = []
    ov.ready.connect(ready.append)
    assert ov.get(5, styles) is None  # no database yet: an empty overlay follows
    wait_until(lambda: bool(ready))
    empty = ov.get(5, styles)
    assert empty is not None and empty.fill is None
    writer = MaskStore(path)
    writer.put_frame(5, {"a": _square(20, 40, 0, 0, 4)}, "prompt", writer.start_job("prompt"))
    ov.invalidate([5])
    ready.clear()
    assert ov.get(5, styles) is None
    wait_until(lambda: bool(ready))
    got = ov.get(5, styles)
    assert got is not None and got.fill is not None and got.fill[..., 3].sum() == 16 * FILL_ALPHA
    writer.close()
    ov.shutdown()


def test_click_shows_the_mask_and_hiding_saves_the_project(
    fake_engine_args: list[str], ui_shot: Path, ui_project: Path, wait_until: Any
) -> None:
    proj = Project.load(ui_project)
    proj.add_object("star")
    proj.save(ui_project)
    gt = np.load(ui_shot / "gt.npz")["masks"][0]
    y, x = np.argwhere(gt).mean(axis=0)
    win = MainWindow(fake_engine_args)
    win.open_project(ui_project)
    assert win.objects.ids() == ["obj_0001"]
    wait_until(lambda: win.session is not None)
    assert win.bridge is not None
    params = {"frame": 1001, "obj": "obj_0001", "points": [[float(x), float(y)]], "labels": [1]}
    win.bridge.call("prompt.points", params)
    wait_until(lambda: not win.viewer.fill.pixmap().isNull())
    assert len(win.viewer.outlines) == 1
    win.objects.item("obj_0001").setCheckState(VISIBLE, Qt.CheckState.Unchecked)
    wait_until(lambda: win.viewer.fill.pixmap().isNull())
    saved = json.loads(project_file(ui_project).read_text(encoding="utf-8"))
    assert saved["objects"][0]["visible"] is False
    win.act_fill.trigger()  # fill off, outline on: independent toggles
    assert not win.viewer.show_fill and win.viewer.show_outline
    win.close()


def test_overlay_image_is_the_fill() -> None:
    """The indexed image the viewer shows has the fill's colours, alpha included."""
    back, front = _square(20, 40, 2, 2, 10), _square(20, 40, 8, 4, 6)
    ov = build_overlay(
        1001, {"a": back, "b": front}, [("a", "#ff0000"), ("b", "#0000ff")], (80, 40)
    )
    assert ov.image is not None and ov.fill is not None
    rgba = ov.image.convertToFormat(QImage.Format.Format_RGBA8888)
    got = np.frombuffer(rgba.constBits(), np.uint8).reshape(20, rgba.bytesPerLine())
    assert np.array_equal(got[:, : 40 * 4].reshape(20, 40, 4), ov.fill)


def _store_with_masks(path: Path, frames: range) -> None:
    writer = MaskStore(path)
    job = writer.start_job("prompt")
    for f in frames:
        writer.put_frame(f, {"a": _square(20, 40, f % 30, 2, 8)}, "prompt", job)
    writer.close()


def test_prefetch_puts_the_frame_on_screen_first_and_skips_passed_frames(
    qapp: QApplication, tmp_path: Path, wait_until: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NFR-02 with masks (owner, 2026-10-20: "the overlay doesn't keep up"): overlays are
    built ahead of the playhead, the frame on screen before any prefetch, and a queued
    prefetch the playhead has left is not built."""
    path = tmp_path / "masks.sqlite"
    _store_with_masks(path, range(1, 11))
    gate, building = threading.Event(), threading.Event()
    real = O.build_overlay

    def slow_first(frame: int, *args: Any) -> O.Overlay:
        if frame == 1:
            building.set()
            gate.wait(10)
        return real(frame, *args)

    monkeypatch.setattr(O, "THREADS", 1)
    monkeypatch.setattr(O, "build_overlay", slow_first)
    ov = MaskOverlays(path, (40, 20))
    styles = [("a", "#00ff00")]
    ready: list[int] = []
    ov.ready.connect(ready.append)
    ov.prefetch([1, 2, 3], styles)  # the worker blocks on frame 1; 2 and 3 wait
    assert building.wait(10)
    ov.prefetch([1, 7], styles)  # the playhead moved on: 2 and 3 are no longer wanted
    assert ov.get(5, styles) is None  # on screen: ahead of 7
    gate.set()
    wait_until(lambda: len(ready) == 3)
    assert ready == [1, 5, 7]
    assert not ov.cached(2, styles) and not ov.cached(3, styles)
    ov.shutdown()


@pytest.mark.slow
def test_overlays_keep_up_with_playback_at_2k(
    qapp: QApplication, tmp_path: Path, wait_until: Any
) -> None:
    """NFR-02: 24 fps at 2K with masks showing. Four objects at the 2048x1152 model size
    (blobs about the size of a person and three headrests), built ahead of the playhead."""
    gate = tomllib.loads((Path(__file__).parents[1] / "thresholds.toml").read_text())["speed"]
    path = tmp_path / "masks.sqlite"
    h, w = 1152, 2048
    yy, xx = np.mgrid[:h, :w]
    writer = MaskStore(path)
    job = writer.start_job("prompt")
    frames = range(1, 49)
    for f in frames:
        wob = 40 * np.sin(np.arctan2(yy - 600, xx - 1000) * 7 + f / 5)
        person = np.hypot((xx - 1000) / 1.4, yy - 650) < 420 + wob
        rests = {f"r{i}": np.hypot(xx - (300 + 450 * i), yy - 300) < 130 + f % 7 for i in range(3)}
        writer.put_frame(f, {"p": person, **rests}, "prompt", job)
    writer.close()
    styles = [("p", "#E69F00"), ("r0", "#56B4E9"), ("r1", "#009E73"), ("r2", "#F0E442")]
    ov = MaskOverlays(path, (3840, 2160))
    done: set[int] = set()
    ov.ready.connect(done.add)
    t0 = time.perf_counter()
    ov.prefetch(list(frames), styles)
    wait_until(lambda: len(done) == len(frames), timeout=120)
    fps = len(frames) / (time.perf_counter() - t0)
    ov.shutdown()
    assert fps >= gate["overlay_fps_2k"], f"{fps:.1f} frames/s"


def test_playback_prefetches_the_frames_it_plays_next(
    fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """While playing, frames and overlays load ahead in play order, looping inside in/out."""
    win = MainWindow(fake_engine_args)
    win.open_project(ui_project)
    wait_until(lambda: win.session is not None)
    win.timeline.set_range(1002, 1005)
    win.go_to(1004)
    assert win._ahead() == [1005, 1006, 1007, 1008]  # stepping: the next frames of the plate
    win.toggle_play()
    assert win._ahead() == [1005, 1002, 1003]
    win.toggle_play()
    win.close()
