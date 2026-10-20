"""New project dialog (PRD 11 Dialogs; FR-PRJ-01 to 03).

Pick a frame of the plate (or type a `####` / `%04d` pattern): the dialog finds the frame
range and gaps and reads the first frame's header off the UI thread, offers the RGB sources
of a multi-layer EXR, and refuses a sequence with gaps unless "Hold missing frames" is
ticked. Create builds the project as `sam3roto-cli new` does (it reads sample frames for
the shot-wide exposure, on a worker) and emits `created` with the new folder.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from sam3roto.core.project import PROJECT_EXT
from sam3roto.io.exr import probe
from sam3roto.io.new_project import MAX_VERIFIED_FRAMES, create_project
from sam3roto.io.sequence import Sequence, SequenceError, pattern_from_file, scan, shot_name
from sam3roto.perf.schema import control

WARN = "#E69F00"


@dataclass(frozen=True)
class PlateScan:
    """What the dialog shows about a pattern."""

    pattern: str
    seq: Sequence
    width: int
    height: int
    pixel_aspect: float
    rgb_sources: list[str]


def scan_plate(pattern: str) -> PlateScan:
    """Frames on disk (gaps allowed, shown) and the first frame's header."""
    seq = scan(pattern, allow_gaps=True)
    info = probe(seq.path(seq.first))
    x0, y0, x1, y1 = info.first.display_window
    return PlateScan(
        pattern, seq, x1 - x0 + 1, y1 - y0 + 1, info.first.pixel_aspect, info.rgb_sources()
    )


class _Worker(QObject):
    """Runs one function at a time off the UI thread; the result comes back on it."""

    _done = Signal(object, object, object)  # callback, result, error

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="new-project")
        self._done.connect(self._deliver)  # a bound slot: queued to the UI thread

    def _deliver(self, done: Callable[[Any, BaseException | None], None], r: Any, e: Any):
        done(r, e)

    def run(self, fn: Callable[[], Any], done: Callable[[Any, BaseException | None], None]):
        def job() -> None:
            try:
                result, err = fn(), None
            except Exception as e:  # shown in the dialog, never raised into Qt
                result, err = None, e
            self._done.emit(done, result, err)

        self.pool.submit(job)


class NewProjectDialog(QDialog):
    created = Signal(object)  # Path of the new project folder

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("new_project")
        self.setWindowTitle("New project")
        self.setMinimumWidth(640)
        self.plate: PlateScan | None = None
        self.creating = False
        self._worker = _Worker(self)
        self._scan_later = QTimer(self)  # typing a pattern rescans at most every 300 ms
        self._scan_later.setSingleShot(True)
        self._scan_later.setInterval(300)
        self._scan_later.timeout.connect(self._scan)

        self.pattern = QLineEdit()
        self.pattern.setObjectName("pattern")
        self.pattern.setPlaceholderText("D:/shots/sh010/plate/sh010_plate.####.exr")
        self.pattern.textChanged.connect(lambda _: self._pattern_edited())
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse_plate)
        self.found = QLabel("Pick a frame of the plate, or type a pattern with #### or %04d")
        self.found.setObjectName("found")
        self.found.setWordWrap(True)
        self.hold = QCheckBox("Hold missing frames (each gap shows the frame before it)")
        self.hold.setObjectName("hold_missing")
        self.hold.toggled.connect(lambda _: self._update())
        self.rgb = QComboBox()
        self.rgb.setObjectName("rgb_source")
        le = control("long_edge")
        self.long_edge = QSpinBox()
        self.long_edge.setObjectName("long_edge")
        self.long_edge.setRange(int(le.lo or 1024), int(le.hi or 4096))
        self.long_edge.setSingleStep(256)
        self.long_edge.setValue(int(le.default))
        self.long_edge.setSuffix(" px")
        self.long_edge.setToolTip(le.help)
        self.folder = QLineEdit()
        self.folder.setObjectName("project_folder")
        self.folder.textChanged.connect(lambda _: self._update())
        browse_folder = QPushButton("Browse...")
        browse_folder.clicked.connect(self._browse_folder)
        self.problem = QLabel()
        self.problem.setObjectName("problem")
        self.problem.setWordWrap(True)
        self.problem.setStyleSheet(f"color: {WARN}")
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.create_btn = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.create_btn.setText("Create")
        self.buttons.accepted.connect(self.make_project)
        self.buttons.rejected.connect(self.reject)

        form = QFormLayout()
        row = QHBoxLayout()
        row.addWidget(self.pattern, 1)
        row.addWidget(browse)
        form.addRow("Plate", row)
        form.addRow("", self.found)
        form.addRow("", self.hold)
        form.addRow("RGB source", self.rgb)
        form.addRow(le.label, self.long_edge)
        row2 = QHBoxLayout()
        row2.addWidget(self.folder, 1)
        row2.addWidget(browse_folder)
        form.addRow("Project", row2)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.problem)
        lay.addWidget(self.buttons)
        self._update()

    # Plate ---------------------------------------------------------------------------

    def _browse_plate(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "A frame of the plate", "", "EXR (*.exr)")
        if path:
            try:
                self.pattern.setText(pattern_from_file(Path(path)))
            except SequenceError as e:
                self.problem.setText(str(e))

    def _pattern_edited(self) -> None:
        self.plate = None
        self._update()
        self._scan_later.start()

    def _scan(self) -> None:
        pattern = self.pattern.text().strip()
        if not pattern:
            return
        self.found.setText("Looking for frames...")
        self._worker.run(lambda: scan_plate(pattern), lambda r, e: self._scanned(pattern, r, e))

    def _scanned(self, pattern: str, result: Any, err: BaseException | None) -> None:
        if pattern != self.pattern.text().strip():
            return  # the pattern changed meanwhile; its own scan follows
        if err is not None:
            self.plate = None
            self.found.setText(str(err))
            self._update()
            return
        plate: PlateScan = result
        self.plate = plate
        seq = plate.seq
        text = f"Frames {seq.first}-{seq.last} ({seq.last - seq.first + 1}), "
        text += f"{plate.width} x {plate.height}"
        if plate.pixel_aspect != 1.0:
            text += f", pixel aspect {plate.pixel_aspect:g}"
        if seq.gaps:
            shown = ", ".join(map(str, seq.gaps[:10]))
            more = "" if len(seq.gaps) <= 10 else f" and {len(seq.gaps) - 10} more"
            text += f". {len(seq.gaps)} missing: {shown}{more}"
        self.found.setText(text)
        self.rgb.clear()
        self.rgb.addItems(plate.rgb_sources or ["R,G,B"])
        if not self.folder.text().strip():
            parent = Path(seq.prefix).parent.parent
            self.folder.setText(str(parent / f"{shot_name(pattern)}{PROJECT_EXT}"))
        self._update()

    # Project -------------------------------------------------------------------------

    def _browse_folder(self) -> None:
        start = str(Path(self.folder.text()).parent) if self.folder.text() else ""
        path, _ = QFileDialog.getSaveFileName(self, "New project", start, f"*{PROJECT_EXT}")
        if path:
            p = Path(path)
            self.folder.setText(str(p if p.suffix == PROJECT_EXT else p.with_suffix(PROJECT_EXT)))

    def project_folder(self) -> Path | None:
        text = self.folder.text().strip()
        return Path(text) if text else None

    def problems(self) -> list[str]:
        """Why Create is not possible yet (empty when it is)."""
        out = []
        if self.plate is None:
            out.append("No plate frames found yet.")
        elif self.plate.seq.gaps and not self.hold.isChecked():
            out.append("Frames are missing: tick 'Hold missing frames' to continue.")
        folder = self.project_folder()
        if folder is None:
            out.append("Choose where to save the project.")
        elif folder.exists() and any(folder.iterdir()):
            out.append(f"{folder} exists and is not empty.")
        return out

    def _update(self) -> None:
        self.hold.setEnabled(self.plate is not None and bool(self.plate.seq.gaps))
        problems = self.problems()
        notes = list(problems)
        if self.plate is not None and len(self.plate.seq.frames) > MAX_VERIFIED_FRAMES:
            notes.append(
                f"More than {MAX_VERIFIED_FRAMES} frames: outside the verified range (NFR-06)."
            )
        self.problem.setText(" ".join(notes))
        self.create_btn.setEnabled(not problems and not self.creating)

    def make_project(self) -> None:
        """Build the project on the worker; `created` follows, or the error shows here."""
        folder = self.project_folder()
        if self.problems() or self.creating or folder is None or self.plate is None:
            return
        pattern, hold = self.plate.pattern, self.hold.isChecked()
        rgb, long_edge = self.rgb.currentText() or "R,G,B", self.long_edge.value()
        self.creating = True
        self.found.setText("Creating the project (reading sample frames for the exposure)...")
        self._update()
        self._worker.run(
            lambda: create_project(pattern, folder, rgb, hold, long_edge),
            lambda r, e: self._made(folder, e),
        )

    def _made(self, folder: Path, err: BaseException | None) -> None:
        self.creating = False
        if err is not None:
            self.problem.setText(f"Could not create the project: {err}")
            self._update()
            return
        self.created.emit(folder)
        self.accept()

    def done(self, result: int) -> None:
        """Closing the dialog: a scan or creation still queued is dropped."""
        self._worker.pool.shutdown(wait=False, cancel_futures=True)
        super().done(result)
