import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # see sam3roto/__init__.py
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # Qt tests need no display (M2)

# Make `tools/` importable (make_synthetic etc.) and the Silhouette action (`sam3roto_sfx`).
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "hosts" / "silhouette"))


# Qt UI tests (M2): offscreen, against the real engine process with the fake adapter. -----


@pytest.fixture(autouse=True)
def _view_state_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The window saves the current frame and in/out per project on close, the recent
    projects list on open, and the engine log before a project is open: keep them out of the
    real %LOCALAPPDATA% during tests."""
    from sam3roto.ui import load_time, main_window, recent, view_state

    monkeypatch.setattr(view_state, "state_path", lambda: tmp_path / "view_state.json")
    monkeypatch.setattr(recent, "recent_path", lambda: tmp_path / "recent_projects.json")
    monkeypatch.setattr(main_window, "app_data_dir", lambda: tmp_path / "app")
    monkeypatch.setattr(load_time, "load_path", lambda: tmp_path / "model_load.json")


@pytest.fixture(scope="session")
def qapp() -> Any:
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


WaitUntil = Callable[..., None]


@pytest.fixture
def wait_until(qapp: Any) -> WaitUntil:
    """`wait_until(cond, timeout=30)`: run the Qt event loop until `cond()` holds."""

    def wait(cond: Callable[[], bool], timeout: float = 30.0) -> None:
        end = time.monotonic() + timeout
        while not cond():
            assert time.monotonic() < end, "timed out"
            qapp.processEvents()
            time.sleep(0.005)

    return wait


@pytest.fixture(scope="session")
def ui_shot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small synthetic shot (8 frames, 160x100) with ground truth for the fake adapter."""
    from make_synthetic import ShotSpec, make_shot, write_shot

    d = tmp_path_factory.mktemp("ui_shot")
    spec = ShotSpec(shape="star", motion="translate", frames=8, width=160, height=100, radius=20)
    write_shot(make_shot(spec), d)
    return d


@pytest.fixture
def ui_project(ui_shot: Path, tmp_path: Path) -> Path:
    from sam3roto.cli import create_project

    folder = tmp_path / "sh.s3r"
    create_project(str(ui_shot / "plate" / "plate.####.exr"), folder)
    return folder


@pytest.fixture
def fake_engine_args(ui_shot: Path) -> list[str]:
    return ["--adapter", "fake", "--fake-gt", str(ui_shot / "gt.npz")]
