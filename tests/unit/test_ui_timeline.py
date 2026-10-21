"""M2.3 timeline (PRD 11; FR-SEG-07 in/out, FR-PRJ-04 view restored on reopen)."""

from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from sam3roto.core.project import Project
from sam3roto.ui import view_state
from sam3roto.ui.main_window import MainWindow
from sam3roto.ui.timeline import (
    CACHED,
    EMPTY,
    GAP,
    RULER_H,
    STALE,
    STRIP_H,
    TRACKED,
    Strip,
    Timeline,
    runs,
    strip_states,
)


def test_strip_states_from_the_store() -> None:
    assert strip_states({1: (120, False), 2: (0, False), 3: (50, True)}) == {
        1: TRACKED,
        2: EMPTY,
        3: STALE,
    }


def test_runs_join_consecutive_frames_in_one_state() -> None:
    """NFR-01: a strip paints a rectangle per run, not per frame."""
    state = {5: TRACKED, 1: TRACKED, 2: TRACKED, 3: EMPTY, 7: TRACKED, 8: STALE, 9: STALE}
    assert runs(state) == [
        (1, 2, TRACKED),
        (3, 3, EMPTY),
        (5, 5, TRACKED),  # 4 has no mask: a new run after the gap
        (7, 7, TRACKED),
        (8, 9, STALE),
    ]
    assert runs({}) == []


def test_strips_paint_each_frame_in_its_state(qapp: QApplication) -> None:
    """Runs give the same picture as one cell per frame: every frame's cell shows its
    state, gaps show the strip background, frames outside the shot are left out."""
    tl = Timeline()
    tl.resize(1000, 80)  # 10 px per frame
    tl.set_shot(1001, 1100)
    state = {f: TRACKED for f in range(990, 1040)}  # starts before the shot
    state |= {f: EMPTY for f in range(1040, 1050)} | {f: STALE for f in range(1060, 1101)}
    tl.set_strips([Strip("obj_0001", "car", "#ff0000", state)])
    img = tl.grab().toImage()
    y = RULER_H + GAP + STRIP_H // 2
    want = {TRACKED: "#ff0000", EMPTY: "#3c3c3c", STALE: "#8a8a8a", None: "#262626"}
    for f in range(1001, 1101):
        x = round(tl.x_of(f) + 3)  # off the playhead at the cell centre of 1001
        assert img.pixelColor(x, y).name() == want[state.get(f)], f


def test_timeline_maps_frames_and_clamps_the_range(qapp: QApplication) -> None:
    tl = Timeline()
    tl.resize(1000, 80)
    tl.set_shot(1001, 1100)
    assert tl.x_of(1001) == 0 and tl.x_of(1051) == 500
    assert tl.frame_at(505) == 1051 and tl.frame_at(-5) == 1001 and tl.frame_at(5000) == 1100
    ranges: list[tuple[int, int]] = []
    tl.range_changed.connect(lambda a, b: ranges.append((a, b)))
    tl.set_range(900, 1050)
    tl.set_range(1060, 1040)  # out before in: out moves to in
    assert ranges == [(1001, 1050), (1060, 1060)]


def test_timeline_clicks_pick_frames_objects_and_drag_handles(qapp: QApplication) -> None:
    tl = Timeline()
    tl.resize(1000, RULER_H + GAP + 2 * (STRIP_H + GAP))
    tl.show()
    tl.set_shot(1, 100)
    tl.set_strips([Strip("obj_0001", "a", "#ff0000"), Strip("obj_0002", "b", "#00ff00")])
    frames: list[int] = []
    objs: list[str] = []
    tl.frame_picked.connect(frames.append)
    tl.object_picked.connect(objs.append)
    y2 = RULER_H + GAP + (STRIP_H + GAP) + STRIP_H // 2
    QTest.mouseClick(tl, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(255, y2))
    assert objs == ["obj_0002"] and frames == [26]
    QTest.mousePress(tl, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(1, 5))
    QTest.mouseMove(tl, QPoint(301, 5))
    QTest.mouseRelease(
        tl, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(301, 5)
    )
    assert (tl.in_frame, tl.out_frame) == (31, 100)  # the in handle was dragged


def test_view_state_keeps_the_latest_projects(tmp_path: Path) -> None:
    path = tmp_path / "vs.json"
    assert view_state.load(tmp_path / "a.s3r", path) == {}
    for i in range(view_state.KEEP + 3):
        view_state.save(tmp_path / f"p{i}.s3r", {"frame": i}, path)
    assert view_state.load(tmp_path / "p0.s3r", path) == {}  # oldest dropped
    assert view_state.load(tmp_path / f"p{view_state.KEEP + 2}.s3r", path) == {"frame": 52}
    path.write_text("not json", encoding="utf-8")
    assert view_state.load(tmp_path / "a.s3r", path) == {}  # a damaged file is ignored


def test_strips_follow_masks_and_prompts_and_the_view_is_restored(
    fake_engine_args: list[str], ui_shot: Path, ui_project: Path, wait_until: Any
) -> None:
    proj = Project.load(ui_project)
    proj.add_object("star")
    proj.save(ui_project)
    gt = np.load(ui_shot / "gt.npz")["masks"][2]
    y, x = np.argwhere(gt).mean(axis=0)
    win = MainWindow(fake_engine_args)
    win.open_project(ui_project)
    wait_until(lambda: win.session is not None)
    assert win.bridge is not None
    # The window is the log's only writer while the project is open (and locked).
    win.log.append(1003, "obj_0001", "pos_click", {"x": x, "y": y})
    params = {"frame": 1003, "obj": "obj_0001", "points": [[float(x), float(y)]], "labels": [1]}
    win.bridge.call("prompt.points", params)
    win.bridge.call("propagate", {"start": 1003, "direction": "both"})
    wait_until(lambda: len(win.mask_states.get("obj_0001", {})) == 8)
    wait_until(lambda: bool(win.timeline.strips) and len(win.timeline.strips[0].state) == 8)
    (strip,) = win.timeline.strips
    assert strip.anchors == {1003} and set(strip.state.values()) == {TRACKED}
    win.go_to(1005)
    win._set_range(1002, None)  # I
    win._set_range(None, 1006)  # O
    assert win.in_out() == (1002, 1006)
    win.toggle_play()
    assert win.playing.isActive()
    win._play_step()  # 1005 -> 1006
    win._play_step()  # past out: back to in
    assert win.frame == 1002
    win.toggle_play()
    win.go_to(1004)
    win.close()
    again = MainWindow(fake_engine_args)
    again.open_project(ui_project)
    assert again.frame == 1004 and again.in_out() == (1002, 1006)
    assert again.timeline_panel.frame_box.value() == 1004
    again.close()


def test_cache_line_marks_the_frames_with_a_proxy_on_disk(qapp: QApplication) -> None:
    """Decision 0015 item 2: a green line along the bottom of the ruler."""
    tl = Timeline()
    tl.resize(1000, 80)  # 10 px per frame
    tl.set_shot(1001, 1100)
    cached = set(range(1001, 1011)) | {1050}
    tl.set_cached(cached)
    img = tl.grab().toImage()
    y = RULER_H - 2
    for f in range(1001, 1101):
        x = round(tl.x_of(f) + 3)  # off the ruler's ticks and the playhead
        assert img.pixelColor(x, y).name() == (CACHED if f in cached else "#2b2b2b"), f
