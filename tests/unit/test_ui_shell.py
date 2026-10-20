"""M2.1 UI shell (PRD 4, 11; NFR-01, FR-APP-02 detection), offscreen against the fake engine."""

import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from make_synthetic import ShotSpec, make_shot, write_shot
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QDockWidget

from sam3roto.cli import create_project
from sam3roto.rpc.protocol import RpcError
from sam3roto.ui.bridge import EngineBridge
from sam3roto.ui.main_window import TABS, TOOLS, MainWindow

SPEC = ShotSpec(shape="star", motion="translate", frames=8, width=160, height=100, radius=20)


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


@pytest.fixture(scope="module")
def shot_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("ui_shot")
    write_shot(make_shot(SPEC), d)
    return d


@pytest.fixture
def project(shot_dir: Path, tmp_path: Path) -> Path:
    folder = tmp_path / "sh.s3r"
    create_project(str(shot_dir / "plate" / "plate.####.exr"), folder)
    return folder


def fake_args(shot_dir: Path) -> list[str]:
    return ["--adapter", "fake", "--fake-gt", str(shot_dir / "gt.npz")]


def wait_until(app: QApplication, cond: Callable[[], bool], timeout: float = 30.0) -> None:
    """Run the event loop until `cond()` holds."""
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        app.processEvents()
        time.sleep(0.005)


@pytest.fixture
def bridge(qapp: QApplication, shot_dir: Path) -> Iterator[EngineBridge]:
    b = EngineBridge(fake_args(shot_dir))
    yield b
    b.shutdown()


def test_main_window_has_the_prd_regions(qapp: QApplication) -> None:
    win = MainWindow()
    docks = {d.objectName() for d in win.findChildren(QDockWidget)}
    assert docks == {"objects_dock", "properties_dock", "timeline_dock"}
    assert [a.data() for a in win.tools.actions()] == list(TOOLS)
    assert [win.tabs.tabText(i) for i in range(win.tabs.count())] == list(TABS)
    assert win.engine_state.text() == "Engine: not running"
    assert not win.propagate_btn.isEnabled()  # nothing to propagate before a session
    win.close()


def test_bridge_answers_on_the_ui_thread(qapp: QApplication, bridge: EngineBridge) -> None:
    """NFR-01: requests run off the UI thread; results come back on it."""
    started: list[bool] = []
    bridge.started.connect(lambda: started.append(True))
    got: list[tuple[Any, Any, bool]] = []
    bridge.start()
    bridge.call(
        "engine.status",
        done=lambda r, e: got.append((r, e, QThread.currentThread() is qapp.thread())),
    )
    wait_until(qapp, lambda: bool(got))
    result, err, on_ui = got[0]
    assert started and err is None and on_ui
    assert result["busy"] is False


def test_bridge_hands_errors_and_notifications_to_the_ui(
    qapp: QApplication, bridge: EngineBridge, project: Path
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
    bridge.call("session.open", {"project": str(project)}, lambda r, e: opened.append(r))
    wait_until(qapp, lambda: bool(errors) and bool(opened))
    assert isinstance(errors[0], RpcError) and errors[0].name == "E_SESSION"
    assert opened[0]["frame_count"] == SPEC.frames
    assert ("progress", True) in notes  # model frames built, reported on the UI thread


def test_bridge_reports_a_lost_engine(qapp: QApplication, bridge: EngineBridge) -> None:
    """FR-APP-02: an engine that dies is noticed (the banner and restart come in M2.5)."""
    lost: list[str] = []
    bridge.lost.connect(lost.append)
    bridge.start()
    wait_until(qapp, lambda: bridge.running)
    assert bridge.engine is not None
    bridge.engine.proc.kill()
    wait_until(qapp, lambda: bool(lost))
    assert "exited" in lost[0]


def test_bridge_stop_is_not_a_loss(qapp: QApplication, bridge: EngineBridge) -> None:
    lost: list[str] = []
    bridge.lost.connect(lost.append)
    bridge.start()
    wait_until(qapp, lambda: bridge.running)
    bridge.stop()
    time.sleep(0.3)
    qapp.processEvents()
    assert not lost


def test_open_project_starts_the_engine_and_session(
    qapp: QApplication, shot_dir: Path, project: Path
) -> None:
    win = MainWindow(fake_args(shot_dir))
    win.open_project(project)
    assert win.windowTitle().startswith("sh.s3r")
    wait_until(qapp, lambda: win.session is not None)
    assert win.engine_state.text() == f"Engine: ready, {SPEC.frames} frames"
    assert win.propagate_btn.isEnabled()
    shown = {k: v.text() for k, v in win.shot_values.items()}
    assert {"Plate", "Frames", "Resolution", "Exposure gain"} <= shown.keys()
    assert shown["Frames"] == f"1001-{1000 + SPEC.frames} ({SPEC.frames})"
    assert win.bridge is not None
    proc = win.bridge.engine.proc  # type: ignore[union-attr]
    win.close()
    assert proc.poll() is not None  # the engine exits with the window
