"""Main window (PRD 11): toolbar, object dock, viewer, right-hand tabs, timeline, status bar.

Regions that later M2 chunks fill in are placeholders with their final names, so tests and
layout stay stable as they arrive.
"""

import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QActionGroup, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMenu,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QToolBar,
    QToolButton,
    QWidget,
)

from sam3roto.core.project import PROJECT_EXT, Project
from sam3roto.perf.schema import keys_for
from sam3roto.perf.store import effective, load_machine
from sam3roto.ui.bridge import EngineBridge

APP_NAME = "SAM 3 Roto"
TOOLS = ("select", "add_point", "remove_point", "box")
TABS = ("Object", "Color", "Shot info", "Stability report", "Performance")


def engine_settings(project: Project) -> dict[str, Any]:
    """The project's effective engine and GPU settings (PERFORMANCE 2, 10)."""
    eff = effective("roto", project, load_machine())
    keys = keys_for("roto", "engine", "gpu")
    return {k: v for k, v in eff.items() if k in keys}


class MainWindow(QMainWindow):
    def __init__(self, engine_args: list[str] | None = None) -> None:
        """`engine_args` are extra engine arguments (development and tests: the fake
        adapter); the project's performance settings are added when it opens."""
        super().__init__()
        self.engine_args = list(engine_args or [])
        self.project: Project | None = None
        self.folder: Path | None = None
        self.session: dict[str, Any] | None = None  # session.open result
        self.bridge: EngineBridge | None = None
        self.setWindowTitle(APP_NAME)
        self.resize(1600, 1000)
        self._build_actions()
        self._build_toolbar()
        self._build_docks()
        self._build_status()
        self.setCentralWidget(self._placeholder("viewer", "Open a project (Ctrl+O)"))
        self._set_engine_state("not running")

    # Layout -------------------------------------------------------------------------

    def _placeholder(self, name: str, text: str) -> QLabel:
        w = QLabel(text)
        w.setObjectName(name)
        w.setAlignment(Qt.AlignmentFlag.AlignCenter)
        return w

    def _build_actions(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        self.act_open = QAction("&Open project...", self)
        self.act_open.setShortcut(QKeySequence.StandardKey.Open)
        self.act_open.triggered.connect(self._ask_open)
        file_menu.addAction(self.act_open)
        file_menu.addSeparator()
        quit_ = file_menu.addAction("&Quit")
        quit_.setShortcut(QKeySequence.StandardKey.Quit)
        quit_.triggered.connect(self.close)
        self.menuBar().addMenu("&Edit")
        self.menuBar().addMenu("&View")

    def _build_toolbar(self) -> None:
        tb = QToolBar("Tools")
        tb.setObjectName("toolbar")
        tb.setMovable(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)
        self.mode = QComboBox()
        self.mode.setObjectName("mode")
        self.mode.addItems(["Roto", "3D Object"])  # FR-APP-05, 3D mode in Phase C
        tb.addWidget(self.mode)
        tb.addSeparator()
        self.tools = QActionGroup(self)
        self.tools.setExclusive(True)
        labels = {"select": "Select", "add_point": "Add point", "remove_point": "Remove point"}
        labels["box"] = "Box"
        for key in TOOLS:
            act = QAction(labels[key], self)
            act.setObjectName(f"tool_{key}")
            act.setCheckable(True)
            act.setData(key)
            self.tools.addAction(act)
            tb.addAction(act)
        self.tools.actions()[0].setChecked(True)
        tb.addSeparator()
        self.concept = QLineEdit()
        self.concept.setObjectName("concept")
        self.concept.setPlaceholderText("Concept, e.g. car")
        self.concept.setMaximumWidth(220)
        tb.addWidget(self.concept)
        self.concept_go = QPushButton("Go")
        tb.addWidget(self.concept_go)
        tb.addSeparator()
        self.propagate_btn = QToolButton()
        self.propagate_btn.setObjectName("propagate")
        self.propagate_btn.setText("Propagate")
        self.propagate_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.propagate_btn)
        for text in ("Forward", "Backward", "Both"):
            menu.addAction(text)
        self.propagate_btn.setMenu(menu)
        tb.addWidget(self.propagate_btn)
        self.splines_btn = QPushButton("Splines")
        tb.addWidget(self.splines_btn)
        self.export_btn = QToolButton()
        self.export_btn.setText("Export")
        tb.addWidget(self.export_btn)
        self._session_widgets = [self.concept, self.concept_go, self.propagate_btn]
        self._session_widgets += [self.splines_btn, self.export_btn]
        for w in self._session_widgets:
            w.setEnabled(False)

    def _build_docks(self) -> None:
        self.objects = QListWidget()
        self.objects.setObjectName("objects")
        left = QDockWidget("Objects", self)
        left.setObjectName("objects_dock")
        left.setWidget(self.objects)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, left)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("tabs")
        self.shot_info = QWidget()
        self.shot_form = QFormLayout(self.shot_info)
        self.shot_values: dict[str, QLabel] = {}
        for name in TABS:
            page = self.shot_info if name == "Shot info" else self._placeholder(name, name)
            self.tabs.addTab(page, name)
        right = QDockWidget("Properties", self)
        right.setObjectName("properties_dock")
        right.setWidget(self.tabs)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, right)
        bottom = QDockWidget("Timeline", self)
        bottom.setObjectName("timeline_dock")
        bottom.setWidget(self._placeholder("timeline", "Timeline"))
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, bottom)

    def _build_status(self) -> None:
        sb = self.statusBar()
        self.engine_state = QLabel()
        self.engine_state.setObjectName("engine_state")
        self.job_label = QLabel()
        self.job_bar = QProgressBar()
        self.job_bar.setObjectName("job_progress")
        self.job_bar.setMaximumWidth(240)
        self.job_cancel = QPushButton("Cancel")
        for w in (self.job_label, self.job_bar, self.job_cancel):
            w.setVisible(False)
        sb.addWidget(self.engine_state)
        sb.addPermanentWidget(self.job_label)
        sb.addPermanentWidget(self.job_bar)
        sb.addPermanentWidget(self.job_cancel)

    def _set_engine_state(self, text: str) -> None:
        self.engine_state.setText(f"Engine: {text}")

    # Projects -----------------------------------------------------------------------

    def _ask_open(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, f"Open project ({PROJECT_EXT} folder)")
        if folder:
            self.open_project(Path(folder))

    def open_project(self, folder: Path) -> None:
        """Load the project, start the engine if needed and open its session."""
        self.project = Project.load(folder)
        self.folder = folder
        self.session = None
        self.setWindowTitle(f"{folder.name} - {APP_NAME}")
        self._show_shot_info()
        params = {"project": str(folder)}
        if self.bridge is None:
            args = [*self.engine_args, "--settings", json.dumps(engine_settings(self.project))]
            (folder / "logs").mkdir(exist_ok=True)
            self.bridge = EngineBridge(args, folder / "logs" / "engine.log", self)
            self.bridge.started.connect(lambda: self._set_engine_state("ready"))
            self.bridge.lost.connect(self._engine_lost)
            self.bridge.notified.connect(self._on_notify)
            self._set_engine_state("starting")
            self.bridge.start()
        self.bridge.call("session.open", params, self._session_opened)

    def _session_opened(self, result: Any, err: BaseException | None) -> None:
        self._end_job()
        if err is not None:
            self._set_engine_state(f"could not open the session: {err}")
            return
        self.session = result
        self._set_engine_state(f"ready, {result['frame_count']} frames")
        for w in self._session_widgets:
            w.setEnabled(True)

    def _show_shot_info(self) -> None:
        assert self.project is not None
        while self.shot_form.rowCount():
            self.shot_form.removeRow(0)
        self.shot_values.clear()
        p, c = self.project.plate, self.project.color
        rows = {
            "Plate": p.pattern,
            "Frames": f"{p.first}-{p.last} ({p.last - p.first + 1})",
            "Resolution": f"{p.width} x {p.height}, pixel aspect {p.pixel_aspect:g}",
            "Data window": " ".join(map(str, p.data_window)),
            "Display window": " ".join(map(str, p.display_window)),
            "RGB source": p.rgb_source,
            "Missing frames": "held" if p.hold_missing else "none allowed",
            "Exposure gain": f"{c.gain:.4f}" if c.gain is not None else "not computed",
        }
        for label, value in rows.items():
            v = QLabel(value)
            v.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.shot_form.addRow(label, v)
            self.shot_values[label] = v

    # Engine events ----------------------------------------------------------------

    def _on_notify(self, method: str, params: dict[str, Any]) -> None:
        if method == "progress":
            self._show_job(params)

    def _show_job(self, p: dict[str, Any]) -> None:
        label = "Building model frames" if p.get("job") == "build_frames" else "Propagating"
        self.job_label.setText(f"{label} {p['done']}/{p['total']}")
        self.job_bar.setRange(0, int(p["total"]))
        self.job_bar.setValue(int(p["done"]))
        for w in (self.job_label, self.job_bar):
            w.setVisible(True)

    def _end_job(self) -> None:
        for w in (self.job_label, self.job_bar, self.job_cancel):
            w.setVisible(False)

    def _engine_lost(self, why: str) -> None:
        self.session = None
        self._end_job()
        for w in self._session_widgets:
            w.setEnabled(False)
        self._set_engine_state(f"lost ({why})")

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.bridge is not None:
            self.bridge.shutdown()
            self.bridge = None
        super().closeEvent(event)
