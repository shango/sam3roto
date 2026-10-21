"""M2.1 UI shell (PRD 4, 11; NFR-01, FR-APP-02 detection), offscreen against the fake engine."""

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QDockWidget

from sam3roto.core.project import Project, project_file
from sam3roto.rpc.protocol import RpcError
from sam3roto.ui import main_window
from sam3roto.ui.bridge import EngineBridge
from sam3roto.ui.main_window import TABS, TOOLS, MainWindow

FRAMES = 8  # the `ui_shot` fixture


@pytest.fixture
def bridge(qapp: QApplication, fake_engine_args: list[str]) -> Iterator[EngineBridge]:
    b = EngineBridge(fake_engine_args)
    yield b
    b.shutdown()


def test_main_window_has_the_prd_regions(qapp: QApplication) -> None:
    win = MainWindow()
    docks = {d.objectName() for d in win.findChildren(QDockWidget)}
    assert docks == {"objects_dock", "properties_dock", "timeline_dock"}
    assert [a.data() for a in win.tools.actions()] == list(TOOLS)
    assert [win.tabs.tabText(i) for i in range(win.tabs.count())] == list(TABS)
    central = win.centralWidget()  # the next-step guide (FR-APP-07) above the viewer
    assert win.viewer.parent() is central and win.guide.parent() is central
    assert win.engine_state.text() == "Engine: not running"
    assert not win.propagate_btn.isEnabled()  # nothing to propagate before a session
    win.close()


def test_bridge_answers_on_the_ui_thread(
    qapp: QApplication, bridge: EngineBridge, wait_until: Any
) -> None:
    """NFR-01: requests run off the UI thread; results come back on it."""
    started: list[bool] = []
    bridge.started.connect(lambda: started.append(True))
    got: list[tuple[Any, Any, bool]] = []
    bridge.start()
    bridge.call(
        "engine.status",
        done=lambda r, e: got.append((r, e, QThread.currentThread() is qapp.thread())),
    )
    wait_until(lambda: bool(got))
    result, err, on_ui = got[0]
    assert started and err is None and on_ui
    assert result["busy"] is False


def test_bridge_hands_errors_and_notifications_to_the_ui(
    qapp: QApplication, bridge: EngineBridge, ui_project: Path, wait_until: Any
) -> None:
    notes: list[tuple[str, bool]] = []
    bridge.notified.connect(
        lambda m, p: notes.append((m, QThread.currentThread() is qapp.thread()))
    )
    errors: list[BaseException | None] = []
    opened: list[Any] = []
    bridge.start()
    params = {"frame": 1001, "obj": "obj_0001", "points": [[1, 1]], "labels": [1]}
    bridge.call("prompt.points", params, lambda r, e: errors.append(e))
    bridge.call("session.open", {"project": str(ui_project)}, lambda r, e: opened.append(r))
    wait_until(lambda: bool(errors) and bool(opened))
    assert isinstance(errors[0], RpcError) and errors[0].name == "E_SESSION"
    assert opened[0]["frame_count"] == FRAMES
    assert ("progress", True) in notes  # model frames built, reported on the UI thread


def test_bridge_reports_a_lost_engine(bridge: EngineBridge, wait_until: Any) -> None:
    """FR-APP-02: an engine that dies is noticed (the banner and restart come in M2.5)."""
    lost: list[str] = []
    bridge.lost.connect(lost.append)
    bridge.start()
    wait_until(lambda: bridge.running)
    assert bridge.engine is not None
    bridge.engine.proc.kill()
    wait_until(lambda: bool(lost))
    assert "exited" in lost[0]


def test_bridge_stop_is_not_a_loss(
    qapp: QApplication, bridge: EngineBridge, wait_until: Any
) -> None:
    lost: list[str] = []
    bridge.lost.connect(lost.append)
    bridge.start()
    wait_until(lambda: bridge.running)
    bridge.stop()
    time.sleep(0.3)
    qapp.processEvents()
    assert not lost


def test_bridge_restart_stops_the_old_engine_off_the_ui_thread(
    qapp: QApplication, bridge: EngineBridge, wait_until: Any
) -> None:
    """FR-APP-02, NFR-01: a restart returns at once; the old engine's exit is not a loss and
    requests made meanwhile go to the new engine."""
    lost: list[str] = []
    bridge.lost.connect(lost.append)
    bridge.start()
    wait_until(lambda: bridge.running)
    old = bridge.engine
    assert old is not None
    t0 = time.monotonic()
    bridge.restart()
    assert time.monotonic() - t0 < 0.05
    got: list[Any] = []
    bridge.call("engine.status", done=lambda r, e: got.append((r, e)))
    wait_until(lambda: bool(got))
    assert got[0][1] is None and bridge.engine is not old
    assert old.proc.poll() is not None
    time.sleep(0.3)
    qapp.processEvents()
    assert not lost


def test_open_project_starts_the_engine_and_session(
    fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    win = MainWindow(fake_engine_args)
    win.open_project(ui_project)
    assert win.windowTitle().startswith("sh.s3r")
    wait_until(lambda: win.session is not None)
    assert win.engine_state.text() == f"Engine: ready, {FRAMES} frames"
    assert win.propagate_btn.isEnabled()
    # The real adapter loads SAM 3.1 in the background: the status bar says so (M2.6).
    win._engine_status({"state": "loading", "model": "sam3.1"}, None)
    assert win.engine_state.text() == f"Engine: loading sam3.1, {FRAMES} frames"
    assert win._load_poll.isActive()
    win._engine_status({"state": "ready", "model": "sam3.1", "gpu": "NVIDIA RTX A4500"}, None)
    assert win.engine_state.text() == f"Engine: ready, {FRAMES} frames, sam3.1 on NVIDIA RTX A4500"
    assert not win._load_poll.isActive()
    win._engine_status({"state": "error", "error": "E_WEIGHTS: not found"}, None)
    assert win.engine_state.text() == "Engine: the model did not load: E_WEIGHTS: not found"
    shown = {k: v.text() for k, v in win.shot_values.items()}
    assert {"Plate", "Frames", "Resolution", "Exposure gain"} <= shown.keys()
    assert shown["Frames"] == f"1001-{1000 + FRAMES} ({FRAMES})"
    assert win.bridge is not None and win.bridge.engine is not None
    proc = win.bridge.engine.proc
    win.close()
    assert proc.poll() is not None  # the engine exits with the window


@pytest.mark.parametrize("frame_pass", ["thread", "process"])
def test_opening_a_project_caches_the_plate_for_the_viewer(
    fake_engine_args: list[str], ui_project: Path, wait_until: Any, frame_pass: str
) -> None:
    """Decision 0015 item 2: the session's plate cache pass (a child process with SAM 3.1)
    makes the viewer's proxies too; the cache line fills as they arrive."""
    win = MainWindow([*fake_engine_args, "--frame-pass", frame_pass])
    win.open_project(ui_project)
    wait_until(lambda: win.session is not None)
    wait_until(lambda: len(win.timeline.cached) == FRAMES, timeout=30)
    assert win.timeline.cached == set(range(1001, 1001 + FRAMES))
    assert win.loader is not None and win.loader.proxies is not None
    assert len(list(win.loader.proxies.glob("*.jpg"))) == FRAMES
    assert win._session_params()["proxy"] == win._proxy == "half"  # PRF-G14's default
    win.close()
    again = MainWindow([*fake_engine_args, "--frame-pass", frame_pass])  # reopened: on disk
    again.open_project(ui_project)
    wait_until(lambda: len(again.timeline.cached) == FRAMES)
    again.close()


def test_engine_starts_before_a_project_and_takes_its_settings(
    fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """Decision 0015 item 4: the engine (and SAM 3.1's load) starts at launch with the
    machine's settings; a project then configures what it changes (here chunk length)."""
    proj = Project.load(ui_project)
    proj.performance["roto"].overrides["chunk_len"] = 120
    proj.save(ui_project)
    win = MainWindow(fake_engine_args)
    win.start_engine()
    bridge = win.bridge
    assert bridge is not None and bridge.log_file is not None
    assert bridge.log_file.parent.parent == main_window.app_data_dir()  # no project yet
    wait_until(lambda: bridge.running)
    wait_until(lambda: win.engine_state.text().startswith("Engine: ready"))
    assert win._engine_settings["chunk_len"] == 200
    win.open_project(ui_project)
    wait_until(lambda: win.session is not None)
    assert win.bridge is bridge  # the same engine, configured
    assert win._engine_settings["chunk_len"] == 120
    win.close()


def test_an_engine_started_at_launch_logs_into_the_project_it_opens(
    fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """PRD 12 (logs per project in `logs/`) with decision 0015 item 4: the engine writes to
    the app's log until a project opens, then to the project's `logs/engine.log`."""
    win = MainWindow(fake_engine_args)
    win.start_engine()
    bridge = win.bridge
    assert bridge is not None and bridge.log_file is not None
    app_log = bridge.log_file
    wait_until(lambda: bridge.running)
    win.open_project(ui_project)
    wait_until(lambda: win.session is not None)
    proj_log = ui_project / "logs" / "engine.log"
    wait_until(lambda: proj_log.exists() and "session open" in proj_log.read_text())
    assert f"engine log continues in {proj_log}" in app_log.read_text()
    win.close()


def test_a_project_needing_a_restart_setting_gets_a_new_engine(
    fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """A project's object limit (PRF-R04, `restart` scope) differs from the machine's: the
    launch engine is replaced by one started with the project's settings."""
    proj = Project.load(ui_project)
    proj.performance["roto"].preset = "quality"  # max_objects 32 instead of 16
    proj.save(ui_project)
    win = MainWindow(fake_engine_args)
    win.start_engine()
    first = win.bridge
    assert first is not None
    wait_until(lambda: first.running)
    win.open_project(ui_project)
    wait_until(lambda: win.session is not None)
    assert win.bridge is not first and win._engine_settings["max_objects"] == 32
    assert not first.running
    win.close()


def test_open_takes_the_s3r_file_and_converts_a_project_from_before(
    fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """Decision 0016: File > Open picks the `.s3r` file; a project from before (a folder
    with `project.json`) is converted in place when it opens."""
    f = project_file(ui_project)
    d = json.loads(f.read_text(encoding="utf-8"))
    d["schema_version"] = 2
    (ui_project / "project.json").write_text(json.dumps(d), encoding="utf-8")
    f.unlink()
    win = MainWindow(fake_engine_args)
    win.open_project(ui_project / "project.json")
    assert (ui_project / "sh.s3r").is_file() and not (ui_project / "project.json").exists()
    assert win.folder == ui_project and win.windowTitle().startswith("sh.s3r")
    wait_until(lambda: win.session is not None)
    win.close()
    again = MainWindow(fake_engine_args)
    again.open_project(ui_project / "sh.s3r")
    assert again.folder == ui_project
    wait_until(lambda: again.session is not None)
    again.close()
