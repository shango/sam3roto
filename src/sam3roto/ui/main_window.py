"""Main window (PRD 11): toolbar, object dock, viewer, right-hand tabs, timeline, status bar.

Regions that later M2 chunks fill in are placeholders with their final names, so tests and
layout stay stable as they arrive.
"""

import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QCloseEvent,
    QGuiApplication,
    QKeySequence,
    QPixmap,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QToolBar,
    QToolButton,
    QWidget,
)

from sam3roto.core.project import PROJECT_EXT, Project
from sam3roto.io.frame_cache import FrameCache
from sam3roto.io.model_frames import ModelFrames
from sam3roto.perf.schema import keys_for
from sam3roto.perf.store import effective, load_machine
from sam3roto.ui.bridge import EngineBridge
from sam3roto.ui.frames import MODEL, PLATE, FrameLoader
from sam3roto.ui.objects import ObjectList
from sam3roto.ui.overlays import MaskOverlays
from sam3roto.ui.viewer import Viewer

APP_NAME = "SAM 3 Roto"
TOOLS = ("select", "add_point", "remove_point", "box")
TABS = ("Object", "Color", "Shot info", "Stability report", "Performance")
PREFETCH = 8  # frames loaded ahead of the playhead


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
        self.loader: FrameLoader | None = None
        self.overlays: MaskOverlays | None = None
        self.selected_obj: str | None = None
        self._overlay_frame: int | None = None  # frame whose masks the viewer shows
        self.frame = 0
        self.setWindowTitle(APP_NAME)
        self.resize(1600, 1000)
        self._build_actions()
        self._build_toolbar()
        self._build_docks()
        self._build_status()
        self.viewer = Viewer(opengl=QGuiApplication.platformName() != "offscreen")
        self.viewer.hovered.connect(self._show_hover)
        self.setCentralWidget(self.viewer)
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
        view = self.menuBar().addMenu("&View")
        self.act_model_view = self._action(view, "&Model view", "M", self._show_frame)
        self.act_model_view.setCheckable(True)  # FR-COL-03: the frames SAM receives
        self.act_model_view.setEnabled(False)
        view.addSeparator()
        self.act_fill = self._action(view, "Mask &fill", "", self._overlay_toggled)
        self.act_outline = self._action(view, "Mask &outline", "", self._overlay_toggled)
        for act in (self.act_fill, self.act_outline):
            act.setCheckable(True)
            act.setChecked(True)
        view.addSeparator()
        self._action(view, "&Fit", "F", lambda: self.viewer.fit())
        self._action(view, "&Actual pixels", "Home", lambda: self.viewer.one_to_one())
        view.addSeparator()
        self._action(view, "&Next frame", "Right", lambda: self.go_to(self.frame + 1))
        self._action(view, "&Previous frame", "Left", lambda: self.go_to(self.frame - 1))

    def _action(self, menu: QMenu, text: str, key: str, slot: Any) -> QAction:
        act = QAction(text, self)
        act.setShortcut(QKeySequence(key))
        act.triggered.connect(slot)
        menu.addAction(act)
        return act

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
        self.objects = ObjectList()
        self.objects.changed.connect(self._objects_changed)
        self.objects.current.connect(self._object_selected)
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
        self._docks = (left, right, bottom)
        self._sized = False

    def _build_status(self) -> None:
        sb = self.statusBar()
        self.engine_state = QLabel()
        self.engine_state.setObjectName("engine_state")
        self.frame_label = QLabel()
        self.frame_label.setObjectName("frame_label")
        self.hover_label = QLabel()
        self.job_label = QLabel()
        self.job_bar = QProgressBar()
        self.job_bar.setObjectName("job_progress")
        self.job_bar.setMaximumWidth(240)
        self.job_cancel = QPushButton("Cancel")
        for w in (self.job_label, self.job_bar, self.job_cancel):
            w.setVisible(False)
        sb.addWidget(self.engine_state)
        sb.addWidget(self.frame_label)
        sb.addWidget(self.hover_label)
        sb.addPermanentWidget(self.job_label)
        sb.addPermanentWidget(self.job_bar)
        sb.addPermanentWidget(self.job_cancel)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if not self._sized:  # after the first layout pass
            self._sized = True
            QTimer.singleShot(0, self._size_docks)

    def _size_docks(self) -> None:
        """The viewer gets the room; docks start narrow (artists resize them)."""
        left, right, bottom = self._docks
        self.resizeDocks([left, right], [260, 390], Qt.Orientation.Horizontal)
        self.resizeDocks([bottom], [170], Qt.Orientation.Vertical)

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
        self.objects.set_objects(self.project)
        self._start_viewer()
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
        if self.loader is not None and self.folder is not None:
            th = result["transform_hash"]
            self.loader.set_model_frames(
                ModelFrames.load(self.folder / "cache" / "model_frames" / th)
            )
            self.act_model_view.setEnabled(True)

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
            v.setToolTip(value)  # long values (the plate path) are cut, never widen the dock
            v.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            self.shot_form.addRow(label, v)
            self.shot_values[label] = v

    # Viewer -------------------------------------------------------------------------

    def _start_viewer(self) -> None:
        assert self.project is not None
        if self.loader is not None:
            self.loader.shutdown()
        eff = effective("roto", self.project, load_machine())
        cache = FrameCache(int(eff["proxy_ram_gb"]) << 30)  # PRF-G13
        self.loader = FrameLoader(
            self.project.plate, cache, int(eff["loader_threads"]), eff["proxy_resolution"], self
        )
        self.loader.ready.connect(self._frame_loaded)
        if self.overlays is not None:
            self.overlays.shutdown()
        assert self.folder is not None
        plate_size = (self.project.plate.width, self.project.plate.height)
        self.overlays = MaskOverlays(self.folder / "masks.sqlite", plate_size, self)
        self.overlays.ready.connect(self._overlay_ready)
        self._overlay_frame = None
        self.loader.failed.connect(self._frame_failed)
        self.act_model_view.setChecked(False)
        self.act_model_view.setEnabled(False)
        plate = self.project.plate
        self.viewer.set_plate(plate.width, plate.height)
        self.viewer.image.setPixmap(QPixmap())
        self.frame = plate.first
        self._show_frame()
        self.viewer.fit()

    def view_kind(self) -> str:
        return MODEL if self.act_model_view.isChecked() else PLATE

    def go_to(self, frame: int) -> None:
        """Make `frame` current (clamped to the plate range) and show it."""
        if self.project is None:
            return
        plate = self.project.plate
        self.frame = min(max(frame, plate.first), plate.last)
        self._show_frame()

    def _show_frame(self) -> None:
        if self.loader is None or self.project is None:
            return
        self.frame_label.setText(f"Frame {self.frame}")
        kind = self.view_kind()
        img = self.loader.get(kind, self.frame)
        if img is not None:
            self.viewer.show_image(img, self._image_area(kind))
        self.loader.prefetch(kind, range(self.frame + 1, self.frame + 1 + PREFETCH))
        self._show_overlay()

    # Masks and objects --------------------------------------------------------------

    def styles(self) -> list[tuple[str, str]]:
        """(object, colour) of the visible objects, back to front (front drawn last)."""
        assert self.project is not None
        objs = {o.id: o for o in self.project.objects}
        order = [objs[i] for i in reversed(self.project.layer_order) if i in objs]
        return [(o.id, o.color) for o in order if o.visible]

    def _show_overlay(self) -> None:
        if self.overlays is None or self.project is None:
            return
        ov = self.overlays.get(self.frame, self.styles())
        if ov is not None:
            self.viewer.set_overlay(ov.fill, ov.outlines)
            self._overlay_frame = self.frame
        elif self._overlay_frame != self.frame:  # never another frame's masks
            self.viewer.set_overlay(None, [])
            self._overlay_frame = None

    def _overlay_ready(self, frame: int) -> None:
        if frame == self.frame:
            self._show_overlay()

    def _overlay_toggled(self) -> None:
        self.viewer.set_overlay_visible(self.act_fill.isChecked(), self.act_outline.isChecked())

    def _objects_changed(self) -> None:
        """Names, visibility, lock or layer order edited in the list: saved at once."""
        if self.project is None or self.folder is None:
            return
        self.objects.apply_to(self.project)
        self.project.save(self.folder)
        if self.overlays is not None:
            self.overlays.invalidate()
        self._overlay_frame = None
        self._show_overlay()

    def _object_selected(self, oid: str | None) -> None:
        self.selected_obj = oid

    def _image_area(self, kind: str) -> QRectF:
        """Where the image lies on the plate: the data window for plate frames (inside the
        display window), the whole plate for model frames."""
        assert self.project is not None
        plate = self.project.plate
        if kind == PLATE and plate.data_window and plate.display_window:
            x0, y0, x1, y1 = plate.data_window
            dx, dy = x0 - plate.display_window[0], y0 - plate.display_window[1]
            return QRectF(dx - 0.5, dy - 0.5, x1 - x0 + 1, y1 - y0 + 1)
        return self.viewer.plate

    def _frame_loaded(self, kind: str, frame: int) -> None:
        if frame == self.frame and kind == self.view_kind():
            self._show_frame()

    def _frame_failed(self, kind: str, frame: int, why: str) -> None:
        if frame == self.frame and kind == self.view_kind():
            self.statusBar().showMessage(f"Frame {frame}: {why}", 5000)

    def _show_hover(self, x: float, y: float) -> None:
        self.hover_label.setText(f"x {x + 0.5:.0f}  y {y + 0.5:.0f}" if self.project else "")

    # Engine events ----------------------------------------------------------------

    def _on_notify(self, method: str, params: dict[str, Any]) -> None:
        if method == "mask_ready":
            if self.overlays is not None:
                self.overlays.invalidate([params["frame"]])
            if params["frame"] == self.frame:
                self._overlay_frame = None
                self._show_overlay()
        elif method == "progress":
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
        if self.loader is not None:
            self.loader.shutdown()
        if self.overlays is not None:
            self.overlays.shutdown()
        if self.bridge is not None:
            self.bridge.shutdown()
            self.bridge = None
        super().closeEvent(event)
