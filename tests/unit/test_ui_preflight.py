"""M2.5b preflight panel and weights setup (FR-APP-01, PRD 11 Dialogs, PRD 13)."""

import hashlib
import os
import time
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtWidgets import QApplication

from sam3roto.core import preflight as pf
from sam3roto.core import weights as W
from sam3roto.rpc.protocol import RpcError
from sam3roto.ui.main_window import MainWindow
from sam3roto.ui.preflight import Checks, PreflightPanel
from sam3roto.ui.weights import WeightsDialog


class FakeChecks(Checks):
    """A GPU and driver that pass, the fake engine, and the real weights check."""

    def __init__(self, driver: str = "600.10") -> None:
        super().__init__()
        self.driver = driver

    def gpu(self) -> list[pf.Check]:
        smi = f"Test GPU, {self.driver}, 24576, 8.6\n"
        return pf.gpu_checks(lambda cmd: smi)

    def cuda(self) -> pf.Check:
        return pf.cuda_check({"adapter": "fake"})


@pytest.fixture
def share(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty app folder and a stand-in checkpoint on a 'share' whose hash is expected."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    src = tmp_path / "share" / W.WEIGHTS_NAME
    src.parent.mkdir()
    src.write_bytes(os.urandom(W.CHUNK + 1000))
    monkeypatch.setattr(W, "WEIGHTS_SHA256", hashlib.sha256(src.read_bytes()).hexdigest())
    return src


def _done(panel: PreflightPanel, wait_until: Any) -> list[bool]:
    got: list[bool] = []
    panel.checked.connect(got.append)
    panel.run()
    wait_until(lambda: bool(got))
    return got


def test_panel_shows_each_check_and_how_to_fix_it(
    qapp: QApplication, share: Path, wait_until: Any
) -> None:
    """FR-APP-01: a clear pass/fail panel with fix instructions."""
    panel = PreflightPanel(FakeChecks())
    assert _done(panel, wait_until) == [False]
    states = {k: lab.text() for k, lab in panel.state_labels.items()}
    assert states == {"gpu": "Pass", "driver": "Pass", "cuda": "Skipped", "weights": "Fail"}
    assert panel.fix_labels["weights"].text() == pf.WEIGHTS_FIX
    assert not panel.fix_labels["gpu"].text()
    # Set up weights from the share: the row passes and the panel says so.
    got: list[bool] = []
    panel.checked.connect(got.append)
    dlg = panel.setup_weights()
    wait_until(lambda: not dlg.busy)
    assert dlg.status.text() == "Not installed."
    dlg.install_from(share)
    wait_until(lambda: got == [True])
    assert panel.passed and panel.state_labels["weights"].text() == "Pass"
    assert W.default_weights().read_bytes() == share.read_bytes()
    # A second run finds them from the hash cache.
    assert _done(panel, wait_until) == [True]
    dlg.close()
    panel.close()


def test_old_driver_fails(qapp: QApplication, share: Path, wait_until: Any) -> None:
    W.install(share)
    panel = PreflightPanel(FakeChecks(driver="552.44"))
    assert _done(panel, wait_until) == [False]
    assert panel.state_labels["driver"].text() == "Fail"
    assert pf.MIN_DRIVER_TEXT in panel.fix_labels["driver"].text()
    panel.close()


def test_weights_dialog_refuses_a_wrong_file_and_cancels(
    qapp: QApplication,
    share: Path,
    tmp_path: Path,
    wait_until: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dlg = WeightsDialog()
    wait_until(lambda: not dlg.busy)
    wrong = tmp_path / "other.pt"
    wrong.write_bytes(b"something else")
    installed: list[Any] = []
    dlg.installed.connect(installed.append)
    dlg.install_from(wrong)
    wait_until(lambda: not dlg.busy)
    assert dlg.status.text().startswith("Not installed:") and "SHA-256" in dlg.status.text()
    # The first chunk's progress waits, so the click lands before the second chunk.
    monkeypatch.setattr(dlg, "_progress", lambda done, total: time.sleep(0.3))
    dlg.install_from(share)
    assert dlg.cancel_btn.isVisibleTo(dlg)
    dlg.cancel_btn.click()
    wait_until(lambda: not dlg.busy)
    assert dlg.status.text() == "Copy cancelled; nothing was installed."
    assert not installed and not W.default_weights().exists()
    dlg.close()


def test_launch_opens_the_panel_only_when_a_check_fails(
    qapp: QApplication, share: Path, wait_until: Any
) -> None:
    win = MainWindow()
    win.preflight_checks = FakeChecks()
    panel = win.preflight_on_launch()
    wait_until(lambda: panel.isVisible())  # no weights yet
    panel.close()
    W.install(share)
    panel = win.preflight_on_launch()
    wait_until(lambda: win.last_message == "Preflight passed")
    assert not panel.isVisible()
    win.close()


def test_engine_errors_open_the_right_dialog(
    qapp: QApplication, share: Path, wait_until: Any
) -> None:
    """PRD 7 error table: E_WEIGHTS opens the weights setup, E_NO_GPU the preflight panel."""
    win = MainWindow()
    win.preflight_checks = FakeChecks()
    win._engine_error(RpcError("E_WEIGHTS", "SAM 3.1 weights not found"))
    dialogs = win.findChildren(WeightsDialog)
    assert len(dialogs) == 1 and dialogs[0].isVisible()
    win._engine_error(RpcError("E_WEIGHTS", "again"))  # one dialog, not one per request
    assert len(win.findChildren(WeightsDialog)) == 1
    win._engine_error(RpcError("E_NO_GPU", "CUDA is not available"))
    assert win.preflight is not None and win.preflight.isVisible()
    dialogs[0].close()
    win._engine_error(RpcError("E_WEIGHTS", "still missing"))  # closed: it opens again
    assert win._weights_dialog is not None and win._weights_dialog is not dialogs[0]
    assert win._weights_dialog.isVisible()
    win.close()
