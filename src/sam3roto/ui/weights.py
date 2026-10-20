"""Weights setup dialog (PRD 11 Dialogs, PRD 13, FR-APP-01, decision 0014).

The artist gets the SAM 3.1 checkpoint once per machine, by hand (owner, 2026-10-20,
decision 0014): the dialog says where to get it (the Hugging Face page, opened in the
browser: an account and Meta's approval are needed, the app itself never goes online) and
where to put it. Choose file copies it into `%LOCALAPPDATA%\\SAM3Roto\\models` with its
SHA-256 checked as it copies, with progress and cancel; a file already in Downloads can be
installed with one click; a file moved into the folder by hand is checked as soon as the
dialog is active again. Hashing and copying run off the UI thread.
"""

import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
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

HF_URL = "https://huggingface.co/facebook/sam3.1"
OK_COLOUR, BAD_COLOUR = "#009E73", "#E69F00"  # Okabe-Ito, as the preflight panel
INTRO = (
    f"SAM 3 Roto needs the SAM 3.1 weights file from Meta, {W.WEIGHTS_NAME} (3.5 GB). "
    "It's not part of the installer. Set it up once on this machine:"
)
STEP_GET = (
    "<b>1. Get the file.</b> On the Hugging Face page, sign in (or create a free account) and "
    "request access; Meta approves each request by hand, which can take a while. Once "
    f"approved, download <b>{W.WEIGHTS_NAME}</b> from Files and versions."
)
STEP_PUT = (
    "<b>2. Put it in place.</b> Click Choose file to copy it in, or move it yourself into "
    "this folder, keeping its name:"
)
STEP_CHECK = (
    "<b>3. The file is checked</b> (SHA-256) as soon as you come back to this window, or "
    "with Check again."
)


def open_url(url: QUrl) -> None:
    """The browser or Explorer opens it (the app itself makes no network call)."""
    QDesktopServices.openUrl(url)


def downloads_copy() -> Path | None:
    """The checkpoint in the artist's Downloads folder, if it is there."""
    p = Path.home() / "Downloads" / W.WEIGHTS_NAME
    return p if p.is_file() else None


def _signature(path: Path) -> tuple[int, int] | None:
    """What a manual copy changes: size and modification time (None: no file)."""
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_size, st.st_mtime_ns


class WeightsDialog(QDialog):
    installed = Signal(object)  # WeightsState of a verified install
    proceed = Signal()  # Next: the weights are verified, go on to the next step (FR-APP-07)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("weights_setup")
        self.setWindowTitle("Weights setup")
        self.setMinimumWidth(620)
        self.state: W.WeightsState | None = None
        self.busy = False
        self._checked_sig: tuple[int, int] | bool | None = False  # False: never checked
        self._cancel = threading.Event()
        self._worker = Worker(self, name="weights")
        lay = QVBoxLayout(self)
        lay.addWidget(self._text(INTRO))
        # 1. Get the file
        lay.addWidget(self._text(STEP_GET))
        self.hf_btn = QPushButton("Open the Hugging Face page")
        self.hf_btn.setObjectName("weights_hf")
        self.hf_btn.setToolTip(HF_URL)
        self.hf_btn.clicked.connect(lambda: open_url(QUrl(HF_URL)))
        lay.addLayout(self._row(self.hf_btn))
        # 2. Put it in place
        lay.addWidget(self._text(STEP_PUT))
        where = self._text(str(W.default_weights().parent))
        where.setObjectName("weights_folder")
        where.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(where)
        self.choose_btn = QPushButton("Choose file...")
        self.choose_btn.clicked.connect(self._choose)
        self.folder_btn = QPushButton("Open folder")
        self.folder_btn.setObjectName("weights_open_folder")
        self.folder_btn.clicked.connect(self.open_folder)
        self.downloads_btn = QPushButton("Install from Downloads")
        self.downloads_btn.setObjectName("weights_downloads")
        self.downloads_btn.clicked.connect(self._from_downloads)
        self.downloads_btn.setVisible(False)
        lay.addLayout(self._row(self.choose_btn, self.folder_btn, self.downloads_btn))
        # 3. The check
        lay.addWidget(self._text(STEP_CHECK))
        self.status = QLabel()
        self.status.setObjectName("weights_status")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setVisible(False)
        lay.addWidget(self.progress)
        self.check_btn = QPushButton("Check again")
        self.check_btn.clicked.connect(self.check)
        self.cancel_btn = QPushButton("Cancel copy")
        self.cancel_btn.clicked.connect(self._cancel.set)
        self.cancel_btn.setVisible(False)
        lay.addLayout(self._row(self.check_btn, self.cancel_btn))
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.reject)
        self.next_btn = QPushButton("Next")
        self.next_btn.setObjectName("weights_next")
        self.next_btn.clicked.connect(self._next)
        self.next_btn.setVisible(False)
        close.addButton(self.next_btn, QDialogButtonBox.ButtonRole.AcceptRole)
        lay.addWidget(close)
        self.check()

    def _text(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        return label

    def _row(self, *widgets: QWidget) -> QHBoxLayout:
        row = QHBoxLayout()
        for w in widgets:
            row.addWidget(w)
        row.addStretch(1)
        return row

    def _busy(self, busy: bool, copying: bool = False) -> None:
        self.busy = busy
        if busy:
            self.status.setStyleSheet("")
            self.next_btn.setVisible(False)
        for btn in (self.choose_btn, self.check_btn, self.downloads_btn):
            btn.setEnabled(not busy)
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
        self._checked_sig = _signature(W.default_weights())
        self.status.setText("Checking the installed weights...")
        self._worker.run(lambda: W.verify(progress=self._progress), self._checked)

    def event(self, e: QEvent) -> bool:
        """Back in this window after moving the file in by hand: check it at once."""
        if e.type() == QEvent.Type.WindowActivate and not self.busy:
            if not (self.state is not None and self.state.ok):
                if _signature(W.default_weights()) != self._checked_sig:
                    self.check()
        return super().event(e)

    def _checked(self, state: Any, err: BaseException | None) -> None:
        self._busy(False)
        if err is not None:
            self.status.setText(f"Could not read the weights file: {err}")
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
                "The installed file does not match the SAM 3.1 checkpoint (damaged, still "
                "copying, or another file). Choose the right file to replace it."
            )
        else:
            text = "Not installed."
        self.status.setText(text)
        colour = OK_COLOUR if state.ok else BAD_COLOUR
        self.status.setStyleSheet(f"color: {colour}; font-weight: bold")
        self.next_btn.setVisible(state.ok)
        found = downloads_copy()
        self.downloads_btn.setVisible(found is not None and not state.ok)
        self.downloads_btn.setToolTip(str(found or ""))
        if state.ok:
            self.next_btn.setDefault(True)
            self.next_btn.setFocus()

    def _next(self) -> None:
        self.proceed.emit()
        self.accept()

    def open_folder(self) -> None:
        """Open the models folder in Explorer (made first, so there is somewhere to drop)."""
        folder = W.default_weights().parent
        folder.mkdir(parents=True, exist_ok=True)
        open_url(QUrl.fromLocalFile(str(folder)))

    def _choose(self) -> None:
        start = downloads_copy()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "SAM 3.1 checkpoint",
            str(start.parent if start else Path.home() / "Downloads"),
            f"SAM 3.1 checkpoint ({W.WEIGHTS_NAME});;*.pt",
        )
        if path:
            self.install_from(Path(path))

    def _from_downloads(self) -> None:
        found = downloads_copy()
        if found is not None:
            self.install_from(found)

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
