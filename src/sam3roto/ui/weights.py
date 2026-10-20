"""Weights setup dialog (PRD 11 Dialogs, PRD 13, FR-APP-01).

Shows whether the SAM 3.1 checkpoint is installed and verified, and installs it from a file
(the internal share): copied into `%LOCALAPPDATA%\\SAM3Roto\\models` with its SHA-256
checked as it copies, with progress and cancel. Hashing and copying run off the UI thread.
"""

import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from sam3roto.core import weights as W
from sam3roto.ui.worker import Worker

INTRO = (
    "The SAM 3.1 weights are not part of the app installer. Run SAM3Roto-Weights-sam3.1.exe "
    f"from the internal share, or choose {W.WEIGHTS_NAME} here: it is copied to this machine "
    "and its SHA-256 is checked."
)


OK_COLOUR, BAD_COLOUR = "#009E73", "#E69F00"  # Okabe-Ito, as the preflight panel


class WeightsDialog(QDialog):
    installed = Signal(object)  # WeightsState of a verified install
    proceed = Signal()  # Next: the weights are verified, go on to the next step (FR-APP-07)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("weights_setup")
        self.setWindowTitle("Weights setup")
        self.setMinimumWidth(560)
        self.state: W.WeightsState | None = None
        self.busy = False
        self._cancel = threading.Event()
        self._worker = Worker(self, name="weights")
        intro = QLabel(INTRO)
        intro.setWordWrap(True)
        where = QLabel(f"Location: {W.default_weights()}")
        where.setWordWrap(True)
        where.setToolTip(str(W.default_weights()))
        self.status = QLabel()
        self.status.setObjectName("weights_status")
        self.status.setWordWrap(True)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setVisible(False)
        self.choose_btn = QPushButton("Choose file...")
        self.choose_btn.clicked.connect(self._choose)
        self.check_btn = QPushButton("Check again")
        self.check_btn.clicked.connect(self.check)
        self.cancel_btn = QPushButton("Cancel copy")
        self.cancel_btn.clicked.connect(self._cancel.set)
        self.cancel_btn.setVisible(False)
        row = QHBoxLayout()
        row.addWidget(self.choose_btn)
        row.addWidget(self.check_btn)
        row.addWidget(self.cancel_btn)
        row.addStretch(1)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.reject)
        self.next_btn = QPushButton("Next")
        self.next_btn.setObjectName("weights_next")
        self.next_btn.clicked.connect(self._next)
        self.next_btn.setVisible(False)
        close.addButton(self.next_btn, QDialogButtonBox.ButtonRole.AcceptRole)
        lay = QVBoxLayout(self)
        for w in (intro, where, self.status, self.progress):
            lay.addWidget(w)
        lay.addLayout(row)
        lay.addWidget(close)
        self.check()

    def _busy(self, busy: bool, copying: bool = False) -> None:
        self.busy = busy
        if busy:
            self.status.setStyleSheet("")
            self.next_btn.setVisible(False)
        self.choose_btn.setEnabled(not busy)
        self.check_btn.setEnabled(not busy)
        self.cancel_btn.setVisible(copying)
        self.progress.setVisible(busy)
        self.progress.setValue(0)

    def _progress(self, done: int, total: int) -> None:
        self._worker.post(lambda: self.progress.setValue(round(1000 * done / max(total, 1))))

    def check(self) -> None:
        """Verify what is installed (the hash comes from the cache when the file is unchanged)."""
        if self.busy:
            return
        self._busy(True)
        self.status.setText("Checking the installed weights...")
        self._worker.run(lambda: W.verify(progress=self._progress), self._checked)

    def _checked(self, state: Any, err: BaseException | None) -> None:
        self._busy(False)
        if err is not None:
            self.status.setText(f"Could not read the weights: {err}")
            self.status.setStyleSheet(f"color: {BAD_COLOUR}; font-weight: bold")
            return
        self._show(state)

    def _show(self, state: W.WeightsState) -> None:
        self.state = state
        if state.ok:
            text = (
                "Installed and verified: the SHA-256 matches the SAM 3.1 checkpoint. "
                "Click Next to continue."
            )
        elif state.present:
            text = (
                "The installed file does not match the SAM 3.1 checkpoint (damaged or another "
                "file). Choose the right file to replace it."
            )
        else:
            text = "Not installed."
        self.status.setText(text)
        colour = OK_COLOUR if state.ok else BAD_COLOUR
        self.status.setStyleSheet(f"color: {colour}; font-weight: bold")
        self.next_btn.setVisible(state.ok)
        if state.ok:
            self.next_btn.setDefault(True)
            self.next_btn.setFocus()

    def _next(self) -> None:
        self.proceed.emit()
        self.accept()

    def _choose(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "SAM 3.1 checkpoint", "", f"SAM 3.1 checkpoint ({W.WEIGHTS_NAME});;*.pt"
        )
        if path:
            self.install_from(Path(path))

    def install_from(self, src: Path) -> None:
        """Copy and verify `src` on the worker; `installed` follows a verified copy."""
        if self.busy:
            return
        self._cancel.clear()
        self._busy(True, copying=True)
        self.status.setText(f"Copying {src} ...")
        self._worker.run(
            lambda: W.install(src, progress=self._progress, cancelled=self._cancel.is_set),
            self._installed,
        )

    def _installed(self, state: Any, err: BaseException | None) -> None:
        self._busy(False)
        if isinstance(err, W.Cancelled):
            self.status.setText("Copy cancelled; nothing was installed.")
        elif err is not None:
            self.status.setText(f"Not installed: {err}")
            self.status.setStyleSheet(f"color: {BAD_COLOUR}; font-weight: bold")
        else:
            self._show(state)
            self.installed.emit(state)

    def done(self, result: int) -> None:
        """Closing stops a copy in progress (nothing is left behind) and drops queued work."""
        self._cancel.set()
        self._worker.shutdown()
        super().done(result)
