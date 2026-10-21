"""Main window (PRD 11): toolbar, object dock, viewer, right-hand tabs, timeline, status bar.

Regions that later M2 chunks fill in are placeholders with their final names, so tests and
layout stay stable as they arrive.

Prompts (M2.4): the UI owns `prompts.jsonl` and writes each click or box there before it
asks the engine for the mask (the engine reads the log, e.g. to replay an object after an
undo, decision 0012). `prompt.points` replaces the frame's points, so every request carries
all of that object's active clicks on that frame. A finished prompt, propagation or layer
edit becomes one step on the undo stack (`ui.undo`).
"""

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import shiboken6
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QCloseEvent,
    QColor,
    QGuiApplication,
    QIcon,
    QKeySequence,
    QPainter,
    QPixmap,
    QPolygonF,
    QShowEvent,
    QUndoStack,
)
from PySide6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from sam3roto.core.lock import ProjectLock, ProjectLocked
from sam3roto.core.paths import app_data_dir
from sam3roto.core.project import (
    OLD_FILE,
    PROJECT_EXT,
    ObjectInfo,
    Project,
    convert_layout,
    is_project,
    project_file,
    project_folder,
)
from sam3roto.core.prompts import PromptKind, PromptLog
from sam3roto.io.frame_cache import FrameCache
from sam3roto.io.model_frames import ModelFrames
from sam3roto.io.model_input import rescale_gain
from sam3roto.io.new_project import shot_gain
from sam3roto.io.plate_cache import PROXY_DIVISOR, proxy_folder
from sam3roto.perf.schema import keys_for
from sam3roto.perf.store import effective, load_machine
from sam3roto.rpc.protocol import RpcError
from sam3roto.ui import load_time, recent, view_state
from sam3roto.ui.bridge import Done, EngineBridge
from sam3roto.ui.color_tab import ColorEdit, ColorTab
from sam3roto.ui.frames import FULL, MODEL, PLATE, FrameLoader
from sam3roto.ui.guide import GuideBar, GuideState, next_step
from sam3roto.ui.new_project import NewProjectDialog
from sam3roto.ui.objects import ObjectList
from sam3roto.ui.overlays import MaskOverlays
from sam3roto.ui.preflight import Checks, PreflightPanel
from sam3roto.ui.timeline import Strip, TimelinePanel, strip_states
from sam3roto.ui.undo import (
    UNDO_LIMIT,
    LayerStep,
    Prompt,
    PromptStep,
    PropagateStep,
    Step,
    layer_state,
    set_layer_state,
)
from sam3roto.ui.viewer import Marker, Viewer
from sam3roto.ui.watchdog import Watchdog
from sam3roto.ui.weights import WeightsDialog
from sam3roto.ui.worker import Worker

APP_NAME = "SAM 3 Roto"
TOOLS = ("select", "add_point", "remove_point", "box")
TOOL_KEYS = {"select": "Q", "add_point": "A", "remove_point": "R", "box": "B"}
TABS = ("Object", "Color", "Shot info", "Stability report", "Performance")
PREFETCH = 8  # frames loaded ahead of the playhead
PLAY_AHEAD = 24  # while playing: a second of frames and mask overlays
FULL_AFTER_MS = 150  # the playhead or zoom at rest this long: full resolution (decision 0015)
AUTOSAVE_MS = 60_000  # PRD 12: every 60 s while dirty, besides after every command
CLICKS = ("pos_click", "neg_click")
DIRECTIONS = {"fwd": "Track forward", "bwd": "Track backward", "both": "Track both ways"}
TRACK_SPANS = {
    "fwd": "from this frame to the out point",
    "bwd": "from this frame to the in point",
    "both": "from this frame to the in and out points",
}
NOT_BUILT = {  # toolbar controls whose work is not in the app yet
    "concept": "Concept prompts (type a word, Go finds every match on the frame) are not built "
    "yet. For now, click or box each object.",
    "concept_go": "Concept prompts are not built yet. For now, click or box each object.",
    "splines_btn": "Splines are not in the app yet.",
    "export_btn": "Export is not in the app yet. sam3roto-cli export writes the Cryptomatte and "
    "alpha EXRs from the masks made here.",
}
STARTING = "starting"  # self.job while a propagate request waits for its job id
BANNER = "#7a4a00"  # engine-stopped banner (FR-APP-02)
RESTART_QUIET_S = 30.0  # an engine lost again this soon after a restart waits for the artist


def masks(n: int) -> str:
    return f"{n} mask" if n == 1 else f"{n} masks"


def engine_settings(project: Project | None) -> dict[str, Any]:
    """The project's effective engine and GPU settings (PERFORMANCE 2, 10); with no project,
    the machine's (output-affecting ones at their preset)."""
    eff = effective("roto", project, load_machine())
    keys = keys_for("roto", "engine", "gpu")
    return {k: v for k, v in eff.items() if k in keys}


def track_icon(direction: str) -> QIcon:
    """Arrows for the Track actions: left, right, or both ways; grey when disabled, as the
    theme's disabled text."""
    p = QPointF
    shapes = {
        "bwd": [[p(4, 8), p(11, 2), p(11, 14)]],
        "fwd": [[p(12, 8), p(5, 2), p(5, 14)]],
        "both": [[p(0.5, 8), p(7, 3), p(7, 13)], [p(15.5, 8), p(9, 3), p(9, 13)]],
    }[direction]
    icon = QIcon()
    for mode, color in ((QIcon.Mode.Normal, "#d8d8d8"), (QIcon.Mode.Disabled, "#6e6e6e")):
        pix = QPixmap(16, 16)
        pix.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color))
        for points in shapes:
            painter.drawPolygon(QPolygonF(points))
        painter.end()
        icon.addPixmap(pix, mode)
    return icon


class MainWindow(QMainWindow):
    def __init__(self, engine_args: list[str] | None = None) -> None:
        """`engine_args` are extra engine arguments (development and tests: the fake
        adapter); the project's performance settings are added when it opens."""
        super().__init__()
        self.engine_args = list(engine_args or [])
        self.project: Project | None = None
        self.folder: Path | None = None
        self.lock: ProjectLock | None = None  # PRD 12: one app instance per project
        self._log: PromptLog | None = None  # the open project's prompts.jsonl
        self.session: dict[str, Any] | None = None  # session.open result
        self.bridge: EngineBridge | None = None
        self.loader: FrameLoader | None = None
        self.overlays: MaskOverlays | None = None
        self.selected_obj: str | None = None
        self.undo = QUndoStack(self)  # decision 0012 item 4
        self.undo.setUndoLimit(UNDO_LIMIT)
        self.undo.indexChanged.connect(self._undo_moved)
        self._pending = 0  # engine requests in flight that the undo stack waits for
        self.job: str | None = None  # the running propagation (STARTING until its id)
        self._job_text = ""
        self._job_frames = 0  # frames the running job has reported
        self._early_done: dict[str, dict[str, Any]] = {}  # job_done before its id came
        self._layers: dict[str, Any] = {}  # layer state after the last edit (LayerStep)
        self.last_message = ""  # the last status or warning text (tests read it)
        self._restarted_at: float | None = None  # monotonic time of the last engine restart
        self.preflight_checks = Checks(self.engine_args)  # FR-APP-01; tests swap it
        self.preflight: PreflightPanel | None = None
        self._weights_failed = False  # the engine refused to load the weights (E_WEIGHTS)
        self._weights_dialog: WeightsDialog | None = None
        self._recoloring = False  # a Color tab change is on its way (decision 0013)
        self._recolor_marked = 0  # masks it flagged stale
        self._work = Worker(self, name="window")  # file reads the window waits for
        # Next-step guide (FR-APP-07)
        self._phase = "none"  # engine: none, starting, opening, ready, lost
        self._model = ("ready", "")  # SAM 3.1 state and error, from engine.status
        self._frames_built = (0, 0)  # model frames built, of (build_frames progress)
        self._proxy = "half"  # PRF-G14 of the open project's viewer
        self._engine_settings: dict[str, Any] = {}  # what the running engine was given
        self._prompting = 0  # prompts waiting for their mask
        self._busy: dict[int, tuple[int, float, float]] = {}  # prompt seq: frame, x, y
        self._load_left: int | None = None  # seconds SAM 3.1 still needs (guide line)
        self._load_noted = False  # this engine's load time is remembered
        self._problem = ""  # the last failure, shown until the next action
        self._note = ""  # what just finished, shown with the next step
        self._job_dir = ""  # direction of the running propagation
        self._job_total = 0
        self.watchdog: Watchdog | None = None  # NFR-01, development builds (`app.py`)
        self.autosave = QTimer(self)
        self.autosave.setInterval(AUTOSAVE_MS)
        self.autosave.timeout.connect(self._autosave)
        self._overlay_frame: int | None = None  # frame whose masks the viewer shows
        self.mask_states: dict[str, dict[int, tuple[int, bool]]] = {}  # frame_states()
        self._corrected: set[tuple[str, int]] = set()  # (obj, frame): last prompt was seeded
        self.playing = QTimer(self)
        self.playing.timeout.connect(self._play_step)
        self._strips_later = QTimer(self)  # strips refresh at most every 250 ms
        self._strips_later.setSingleShot(True)
        self._strips_later.setInterval(250)
        self._strips_later.timeout.connect(self._refresh_strips)
        self._full_later = QTimer(self)  # full resolution once the playhead rests
        self._full_later.setSingleShot(True)
        self._full_later.setInterval(FULL_AFTER_MS)
        self._full_later.timeout.connect(self._show_full)
        self._load_poll = QTimer(self)  # engine.status while SAM 3.1 loads
        self._load_poll.setInterval(1000)
        self._load_poll.timeout.connect(self._poll_engine)
        self.frame = 0
        self.setWindowTitle(APP_NAME)
        self.resize(1600, 1000)
        self._build_actions()
        self._build_toolbar()
        self._build_docks()
        self._build_status()
        self.viewer = Viewer(opengl=QGuiApplication.platformName() != "offscreen")
        self.viewer.hovered.connect(self._show_hover)
        self.viewer.zoomed.connect(self._full_later.start)
        self.viewer.clicked.connect(self._on_click)
        self.viewer.boxed.connect(self._on_box)
        self.tools.triggered.connect(self._tool_picked)
        self.guide = GuideBar()
        self.guide.action.connect(self._guide_action)
        central = QWidget()
        col = QVBoxLayout(central)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        col.addWidget(self.guide)
        col.addWidget(self.viewer, 1)
        col.addWidget(self._build_track_bar())
        self.setCentralWidget(central)
        self._set_engine_state("not running")
        self._update_actions()

    # Layout -------------------------------------------------------------------------

    def _placeholder(self, name: str, text: str) -> QLabel:
        w = QLabel(text)
        w.setObjectName(name)
        w.setAlignment(Qt.AlignmentFlag.AlignCenter)
        return w

    def _build_actions(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        self.act_new = QAction("&New project...", self)
        self.act_new.setShortcut(QKeySequence.StandardKey.New)
        self.act_new.triggered.connect(self.new_project)
        file_menu.addAction(self.act_new)
        self.act_open = QAction("&Open project...", self)
        self.act_open.setShortcut(QKeySequence.StandardKey.Open)
        self.act_open.triggered.connect(self._ask_open)
        file_menu.addAction(self.act_open)
        self.recent_menu = file_menu.addMenu("Open &recent")  # FR-PRJ-04
        self.recent_menu.setObjectName("recent_menu")
        self.recent_menu.setToolTipsVisible(True)  # the full path of each project
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        self._recent = recent.load()  # what the guide offers with no project open
        file_menu.addSeparator()
        quit_ = file_menu.addAction("&Quit")
        quit_.setShortcut(QKeySequence.StandardKey.Quit)
        quit_.triggered.connect(self.close)
        edit = self.menuBar().addMenu("&Edit")
        self.act_undo = self._action(edit, "&Undo", "Ctrl+Z", self._undo)
        self.act_redo = self._action(edit, "&Redo", "Ctrl+Shift+Z", self._redo)
        edit.addSeparator()
        self._action(edit, "&Deselect object", "Ctrl+D", lambda: self.objects.select(None))
        track = self.menuBar().addMenu("&Track")
        self.act_propagate = {
            d: self._action(track, text, key, lambda _=False, d=d: self.propagate(d))
            for (d, text), key in zip(DIRECTIONS.items(), ("P", "Shift+P", "Ctrl+P"), strict=True)
        }
        for d, act in self.act_propagate.items():  # the Track buttons show the key too
            act.setToolTip(f"{act.text()} ({act.shortcut().toString()}): {TRACK_SPANS[d]}")
        track.addSeparator()
        self.act_cancel = self._action(track, "&Cancel job", "Esc", self.cancel_job)
        view = self.menuBar().addMenu("&View")
        self.act_model_view = self._action(view, "&Model view", "M", self._show_frame)
        self.act_model_view.setCheckable(True)  # FR-COL-03: the frames SAM receives
        self.act_model_view.setEnabled(False)
        view.addSeparator()
        self.act_fill = self._action(view, "Mask &fill", "", self._overlay_toggled)
        self.act_outline = self._action(view, "Mask &outline", "", self._overlay_toggled)
        self.act_prompts = self._action(view, "&Prompts", "", self._overlay_toggled)
        for act in (self.act_fill, self.act_outline, self.act_prompts):
            act.setCheckable(True)
            act.setChecked(True)
        self.act_guide = self._action(view, "&Guide", "", self._guide_toggled)
        self.act_guide.setCheckable(True)
        self.act_guide.setChecked(True)
        view.addSeparator()
        self._action(view, "&Fit", "F", lambda: self.viewer.fit())
        self._action(view, "&Actual pixels", "Home", lambda: self.viewer.one_to_one())
        view.addSeparator()
        self._action(view, "&Next frame", "Right", lambda: self.go_to(self.frame + 1))
        self._action(view, "&Previous frame", "Left", lambda: self.go_to(self.frame - 1))
        self._action(view, "&Play / pause", "Space", self.toggle_play)
        view.addSeparator()
        self._action(view, "Set &in point", "I", lambda: self._set_range(self.frame, None))
        self._action(view, "Set &out point", "O", lambda: self._set_range(None, self.frame))
        help_menu = self.menuBar().addMenu("&Help")
        self.act_preflight = self._action(help_menu, "&Preflight check...", "", self.show_preflight)
        self.act_weights = self._action(help_menu, "&Weights setup...", "", self.setup_weights)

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
        tips = {"remove_point": "Remove point (or Alt + click with Add point)"}
        for key in TOOLS:
            act = QAction(labels[key], self)
            act.setObjectName(f"tool_{key}")
            act.setCheckable(True)
            act.setData(key)
            act.setShortcut(QKeySequence(TOOL_KEYS[key]))
            act.setToolTip(f"{tips.get(key, labels[key])} ({TOOL_KEYS[key]})")
            self.tools.addAction(act)
            tb.addAction(act)
        self.tools.actions()[0].setChecked(True)
        tb.addSeparator()
        # Not built yet (concept prompts M3, splines and export in the app M4 and M5): shown
        # where PRD 11 puts them, disabled, and the tooltip says so.
        self.concept = QLineEdit()
        self.concept.setObjectName("concept")
        self.concept.setPlaceholderText("Concept, e.g. car")
        self.concept.setMaximumWidth(220)
        tb.addWidget(self.concept)
        self.concept_go = QPushButton("Go")
        tb.addWidget(self.concept_go)
        tb.addSeparator()
        self.splines_btn = QPushButton("Splines")
        tb.addWidget(self.splines_btn)
        self.export_btn = QToolButton()
        self.export_btn.setText("Export")
        tb.addWidget(self.export_btn)
        for w, tip in NOT_BUILT.items():
            widget = getattr(self, w)
            widget.setToolTip(tip)
            widget.setEnabled(False)
        # FR-APP-02: a full-width banner under the toolbar when the engine stops.
        self.addToolBarBreak()
        self.banner = QToolBar("Engine")
        self.banner.setObjectName("engine_banner")
        self.banner.setMovable(False)
        self.banner.setStyleSheet(
            f"QToolBar {{ background: {BANNER}; }} QLabel {{ color: white; }}"
        )
        self.banner_text = QLabel()
        self.banner_text.setObjectName("banner_text")
        self.banner_text.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.banner.addWidget(self.banner_text)
        self.banner_restart = QPushButton("Restart engine")
        self.banner_restart.setObjectName("banner_restart")
        self.banner_restart.clicked.connect(self.restart_engine)
        self.banner.addWidget(self.banner_restart)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.banner)
        self.banner.setVisible(False)

    def _build_track_bar(self) -> QWidget:
        """Track (propagate, FR-SEG-04) below the viewer (owner, 2026-10-21): a button per
        direction, enabled with its action; backward on the left, forward on the right."""
        bar = QWidget()
        bar.setObjectName("track_bar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(8, 4, 8, 4)
        row.addStretch(1)
        self.track_buttons: dict[str, QToolButton] = {}
        for d in ("bwd", "both", "fwd"):
            act = self.act_propagate[d]
            act.setIcon(track_icon(d))  # the Track menu shows it too
            btn = QToolButton()
            btn.setObjectName(f"track_{d}")
            btn.setDefaultAction(act)
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            row.addWidget(btn)
            self.track_buttons[d] = btn
        row.addStretch(1)
        self.propagate_btn = self.track_buttons["fwd"]
        return bar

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
        self.color_tab = ColorTab()  # FR-COL-02
        self.color_tab.apply_requested.connect(self.apply_color)
        pages: dict[str, QWidget] = {"Shot info": self.shot_info, "Color": self.color_tab}
        for name in TABS:
            self.tabs.addTab(pages.get(name) or self._placeholder(name, name), name)
        right = QDockWidget("Properties", self)
        right.setObjectName("properties_dock")
        right.setWidget(self.tabs)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, right)
        bottom = QDockWidget("Timeline", self)
        bottom.setObjectName("timeline_dock")
        self.timeline_panel = TimelinePanel()
        self.timeline = self.timeline_panel.timeline
        self.timeline.frame_picked.connect(self.go_to)
        self.timeline.object_picked.connect(self.objects.select)
        self.timeline.range_changed.connect(lambda a, b: self._save_view())
        self.timeline_panel.step.connect(lambda d: self.go_to(self.frame + d))
        self.timeline_panel.jump.connect(self._jump)
        self.timeline_panel.play.connect(self.toggle_play)
        self.timeline_panel.frame_box.valueChanged.connect(self.go_to)
        bottom.setWidget(self.timeline_panel)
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
        self.job_cancel.setObjectName("job_cancel")
        self.job_cancel.setToolTip("Cancel the job (Esc)")
        self.job_cancel.clicked.connect(self.cancel_job)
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

    def new_project(self) -> NewProjectDialog:
        """File > New project: the dialog opens the project it creates."""
        dlg = NewProjectDialog(self)
        dlg.created.connect(self.open_project)
        dlg.open()
        return dlg

    def _ask_open(self) -> None:
        """File > Open: the project's `.s3r` file (decision 0016); a project from before
        is picked by its `project.json`."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Open project", "", f"SAM 3 Roto project (*{PROJECT_EXT} {OLD_FILE})"
        )
        if path:
            self.open_project(Path(path))

    def _fill_recent(self) -> None:
        """File > Open recent (FR-PRJ-04): the projects opened on this machine, most recent
        first, read again each time the menu opens (another window may have added one)."""
        self._recent = recent.load()
        menu = self.recent_menu
        menu.clear()
        metrics = menu.fontMetrics()
        for i, folder in enumerate(self._recent, 1):
            number = f"&{i}" if i < 10 else "1&0"
            name = folder.name.replace("&", "&&")
            where = metrics.elidedText(str(folder.parent), Qt.TextElideMode.ElideMiddle, 360)
            is_open = self.folder is not None and recent.same(folder, self.folder)
            act = menu.addAction(f"{number}  {name}{' (open)' if is_open else ''}\t{where}")
            act.setToolTip(str(folder))
            act.setEnabled(not is_open)
            act.triggered.connect(lambda _=False, f=folder: self.open_recent(f))
        if not self._recent:
            menu.addAction("No recent projects").setEnabled(False)
        menu.addSeparator()
        clear = menu.addAction("&Clear list", self._clear_recent)
        clear.setEnabled(bool(self._recent))

    def open_recent(self, folder: Path) -> None:
        """Open a project from the recent list. One that is gone (moved, deleted, a drive
        not mounted) can be taken off the list. The check runs on a worker: a network
        share that does not answer must not hold the UI (NFR-01)."""

        def checked(found: Any, err: BaseException | None) -> None:
            if found and err is None:
                self.open_project(folder)
                return
            self.last_message = f"{folder} was not found"
            self._ask(
                "Project not found",
                f"{folder.name} is no longer in {folder.parent}: it was moved or deleted, or "
                "its drive is not connected.\n\nRemove it from Open recent?",
                "Remove",
                lambda: self._forget_recent(folder),
            )

        self._work.run(lambda: is_project(folder), checked)

    def _forget_recent(self, folder: Path) -> None:
        self._recent = recent.remove(folder)
        self._update_guide()

    def _clear_recent(self) -> None:
        recent.clear()
        self._recent = []
        self._update_guide()

    def _warn(self, title: str, text: str) -> None:
        """A warning that does not block the event loop (window-modal)."""
        self.last_message = text
        box = QMessageBox(QMessageBox.Icon.Warning, title, text, parent=self)
        box.open()

    def _message(self, text: str, ms: int = 6000) -> None:
        self.last_message = text
        self.statusBar().showMessage(text, ms)

    def open_project(self, path: Path) -> None:
        """Load the project (its `.s3r` file or folder; one from before decision 0016 is
        converted in place), start the engine if needed and open its session."""
        folder = project_folder(path)
        if not is_project(folder):  # before the lock: nothing is touched
            self._warn(
                "Not a project",
                f"{path} is not a SAM 3 Roto project: it has no {PROJECT_EXT} file. "
                f"Pick the project's {PROJECT_EXT} file.",
            )
            return
        try:
            lock = ProjectLock.acquire(folder)  # PRD 12
        except ProjectLocked as e:
            self._warn("Project already open", str(e))
            return
        try:
            converted = convert_layout(folder)  # decision 0016
            project = Project.load(folder)
        except (OSError, ValueError) as e:
            lock.release()
            self._warn("Project not opened", f"{path} could not be opened: {e}")
            return
        if self.lock is not None:
            self.lock.release()
        self.lock = lock
        self.undo.clear()  # the stack belongs to one open project (decision 0012 item 4)
        self.project = project
        self.folder = folder
        self._recent = recent.add(folder)  # File > Open recent
        self._log = PromptLog(folder / "prompts.jsonl")
        self._layers = layer_state(self.project)
        self.session = None
        self.job = None
        self.setWindowTitle(f"{project_file(folder).name} - {APP_NAME}")
        self._problem = self._note = ""
        if converted:
            self._note = f"Project file made: open {project_file(folder).name} next time."
        self._prompting = 0
        self._frames_built = (0, 0)
        self._show_shot_info()
        self.color_tab.set_color(self.project.color)
        self._recoloring = False
        self.objects.set_objects(self.project)
        self._start_viewer()
        self.autosave.start()
        self._phase = "opening"
        if self.bridge is None:
            self.start_engine(self.project)
            self._open_session()
        else:
            self._configure_then_open()
        self._update_guide()

    def start_engine(self, project: Project | None = None) -> None:
        """Spawn the engine. The app does it at launch (decision 0015 item 4), so SAM 3.1
        loads while the artist picks or creates a project; its settings are then the
        machine's, and a project opened later configures what it changes."""
        if self.bridge is not None:
            return
        settings = engine_settings(project)
        args = [*self.engine_args, "--settings", json.dumps(settings)]
        logs = (self.folder if project is not None and self.folder else app_data_dir()) / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        self._engine_settings = settings
        self.bridge = EngineBridge(args, logs / "engine.log", self)
        self.bridge.started.connect(lambda: self._set_engine_state("ready"))
        self.bridge.lost.connect(self._engine_lost)
        self.bridge.notified.connect(self._on_notify)
        self._set_engine_state("starting")
        self.bridge.start()
        if project is None:
            self._poll_engine()  # the status bar says while SAM 3.1 loads

    def _open_session(self) -> None:
        assert self.bridge is not None
        self.bridge.call("session.open", self._session_params(), self._session_opened)

    def _configure_then_open(self) -> None:
        """The running engine takes the project's settings (`engine.configure`, PERFORMANCE
        10) before the session opens; one that needs a restart (a project's object limit)
        is replaced by an engine started with them."""
        assert self.bridge is not None
        want = engine_settings(self.project)
        diff = {k: v for k, v in want.items() if self._engine_settings.get(k) != v}
        if not diff:
            self._open_session()
            return

        def configured(result: Any, err: BaseException | None) -> None:
            if err is None and isinstance(result, dict) and result.get("needs_restart"):
                if self.bridge is not None:
                    self.bridge.shutdown()
                self.bridge = None
                self.start_engine(self.project)
            elif err is None and isinstance(result, dict):
                self._engine_settings |= {k: diff[k] for k in result.get("applied", [])}
            self._open_session()

        self.bridge.call("engine.configure", {"settings": diff}, configured)

    def _session_params(self) -> dict[str, Any]:
        """session.open: the plate cache pass makes the frame on screen first, then in to
        out, with the viewer's proxies (decision 0015 item 2). The engine logs into the
        project from then on (PRD 12), also one started before any project was open."""
        assert self.folder is not None
        lo, hi = self.in_out()
        return {
            "project": str(self.folder),
            "frame": self.frame,
            "in_frame": lo,
            "out_frame": hi,
            "proxy": self._proxy,
            "log": str(self.folder / "logs" / "engine.log"),
        }

    def _cached_found(self, frames: Any, err: BaseException | None) -> None:
        if err is None and frames is not None:
            self.timeline.set_cached(self.timeline.cached | frames)

    def _session_opened(self, result: Any, err: BaseException | None, why: str = "open") -> None:
        """`why`: "open" (a project opened), "restart" (after an engine loss) or "recolor"
        (new model frames after a Color tab change). Only a fresh open discards undone jobs;
        otherwise the undo stack lives on and its undone steps can still be redone."""
        if not self._building():  # the frames SAM sees can still be coming (0015 item 6)
            self._end_job()
        if why == "recolor":
            self._recoloring = False
        if err is not None:
            self._set_engine_state(f"could not open the session: {err}")
            self._phase = "ready"
            self._problem = f"The shot did not open: {err}"
            if why == "restart":
                self._show_banner(f"The engine restarted but could not open the shot: {err}")
            self._update_actions()
            return
        self.session = result
        self._phase = "ready"
        self._set_engine_state(f"ready, {result['frame_count']} frames")
        self._poll_engine()
        if why == "restart":
            self.banner.setVisible(False)
            self._message("The engine was restarted; saved masks are kept")
        elif why == "recolor":
            n = self._recolor_marked
            self._message(
                f"Model input changed; {masks(n)} marked stale" if n else "Model input changed"
            )
            self._refresh_strips()
        else:  # undone steps left by a crash can no longer be redone (decision 0012 item 1)
            self._engine_call("job.discard", {"all_undone": True})
        self._update_actions()
        if self.loader is not None and self.folder is not None:
            # From the reply: the pass may still be making them (decision 0015 item 6).
            width, height = result["model_size"]
            folder = self.folder / "cache" / "model_frames" / result["transform_hash"]
            mf = ModelFrames(
                folder, result["first"], result["frame_count"], result["scale"], width, height
            )
            self.loader.set_model_frames(mf)
            self.act_model_view.setEnabled(True)
            if self.view_kind() == MODEL:
                self._show_frame()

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
        assert self.folder is not None
        eff = effective("roto", self.project, load_machine())
        cache = FrameCache(int(eff["proxy_ram_gb"]) << 30)  # PRF-G13
        self._proxy = str(eff["proxy_resolution"])  # PRF-G14
        proxies = proxy_folder(self.folder, self.project.plate, PROXY_DIVISOR[self._proxy])
        self.loader = FrameLoader(
            self.project.plate,
            cache,
            int(eff["loader_threads"]),
            self._proxy,
            self,
            proxies=proxies,
        )
        self.loader.ready.connect(self._frame_loaded)
        self.timeline.set_cached(())
        self._work.run(lambda: _cached_frames(proxies, self.project), self._cached_found)
        if self.overlays is not None:
            self.overlays.shutdown()
        plate_size = (self.project.plate.width, self.project.plate.height)
        self.overlays = MaskOverlays(self.folder / "masks.sqlite", plate_size, self)
        self.overlays.ready.connect(self._overlay_ready)
        self.overlays.states_ready.connect(self._states_ready)
        self._overlay_frame = None
        self.loader.failed.connect(self._frame_failed)
        self.act_model_view.setChecked(False)
        self.act_model_view.setEnabled(False)
        plate = self.project.plate
        self.viewer.set_plate(plate.width, plate.height)
        self.viewer.image.setPixmap(QPixmap())
        self.playing.stop()
        self.playing.setInterval(max(1, round(1000 / (plate.fps or 24.0))))
        self.timeline_panel.set_shot(plate.first, plate.last)
        saved = view_state.load(self.folder)  # FR-PRJ-04: reopen where the artist was
        self.timeline.set_range(saved.get("in", plate.first), saved.get("out", plate.last))
        self.frame = plate.first
        self.go_to(int(saved.get("frame", plate.first)))
        self.viewer.fit()
        self.mask_states = {}
        self._corrected.clear()
        self._refresh_strips()

    def _ahead(self) -> list[int]:
        """The frames the playhead reaches next: inside in/out (looping) while playing,
        else the next `PREFETCH` frames of the plate."""
        assert self.project is not None
        if self.playing.isActive():
            lo, hi = self.in_out()
            n = hi - lo + 1
            steps = min(PLAY_AHEAD, n - 1)
            return [lo + (self.frame - lo + i) % n for i in range(1, steps + 1)]
        last = self.project.plate.last
        return list(range(self.frame + 1, min(self.frame + PREFETCH, last) + 1))

    def view_kind(self) -> str:
        return MODEL if self.act_model_view.isChecked() else PLATE

    def go_to(self, frame: int) -> None:
        """Make `frame` current (clamped to the plate range) and show it."""
        if self.project is None:
            return
        plate = self.project.plate
        self.frame = min(max(frame, plate.first), plate.last)
        self.timeline_panel.set_frame(self.frame)
        self._show_frame()

    def in_out(self) -> tuple[int, int]:
        """The propagation range (FR-SEG-07)."""
        return self.timeline.in_frame, self.timeline.out_frame

    def _set_range(self, in_frame: int | None, out_frame: int | None) -> None:
        lo, hi = self.in_out()
        self.timeline.set_range(
            lo if in_frame is None else in_frame, hi if out_frame is None else out_frame
        )

    def _jump(self, where: str) -> None:
        lo, hi = self.in_out()
        self.go_to(lo if where == "in" else hi)

    def toggle_play(self) -> None:
        """Space: play from the proxy cache between in and out, looping (PRD 11)."""
        if self.project is None:
            return
        if self.playing.isActive():
            self.playing.stop()
            self._full_later.start()
        else:
            self.playing.start()

    def _play_step(self) -> None:
        lo, hi = self.in_out()
        self.go_to(lo if self.frame >= hi or self.frame < lo else self.frame + 1)

    def _save_view(self) -> None:
        if self.folder is not None and self.project is not None:
            lo, hi = self.in_out()
            view_state.save(self.folder, {"frame": self.frame, "in": lo, "out": hi})

    def _show_frame(self) -> None:
        if self.loader is None or self.project is None:
            return
        self.frame_label.setText(f"Frame {self.frame}")
        kind = self.view_kind()
        img = self.loader.get(kind, self.frame)
        if img is not None:
            self.viewer.show_image(img, self._image_area(kind))
        self._full_later.start()
        ahead = self._ahead()
        self.loader.prefetch(kind, ahead)
        if self.overlays is not None:
            self.overlays.prefetch(ahead, self.styles())
        self._show_overlay()
        self._show_prompts()
        self._update_guide()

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
            self.viewer.set_overlay(ov.image, ov.outlines)
            self._overlay_frame = self.frame
        elif self._overlay_frame != self.frame:  # never another frame's masks
            self.viewer.set_overlay(None, [])
            self._overlay_frame = None

    def _overlay_ready(self, frame: int) -> None:
        if frame == self.frame:
            self._show_overlay()

    def _refresh_strips(self) -> None:
        if self.overlays is not None:
            self.overlays.request_states()

    def _states_ready(self, states: dict[str, dict[int, tuple[int, bool]]]) -> None:
        self.mask_states = states
        self._show_strips()
        self._update_guide()

    def _show_strips(self) -> None:
        """One strip per visible object, front first; anchors from the prompt log."""
        if self.project is None or self._log is None:
            return
        objs = {o.id: o for o in self.project.objects}
        strips = []
        for oid in self.project.layer_order:
            o = objs.get(oid)
            if o is not None and o.visible:
                state = strip_states(self.mask_states.get(oid, {}))
                strips.append(Strip(oid, o.name, o.color, state, set(self.log.anchors(oid))))
        self.timeline.set_strips(strips)

    def _show_prompts(self) -> None:
        """Markers for the active clicks and boxes of the visible objects on this frame."""
        if self.project is None or self._log is None:
            self.viewer.set_prompts([])
            return
        colors = {o.id: o.color for o in self.project.objects if o.visible}
        markers = []
        for p in self.log.active():
            if p.frame != self.frame or p.obj not in colors:
                continue
            if p.kind == "box":
                x0, y0, x1, y1 = p.data["box"]
                markers.append(Marker(colors[p.obj], x0, y0, x1=x1, y1=y1))
            elif p.kind in CLICKS:
                label = 1 if p.kind == "pos_click" else 0
                markers.append(Marker(colors[p.obj], p.data["x"], p.data["y"], label))
        self.viewer.set_prompts(markers)
        self._show_busy()

    def _show_busy(self) -> None:
        """A ring at each click on this frame still waiting for its mask (decision 0015
        item 5); prompt coordinates measure from the plate corner, the scene from pixel
        centres."""
        self.viewer.set_busy(
            [(x - 0.5, y - 0.5) for f, x, y in self._busy.values() if f == self.frame]
        )

    def _overlay_toggled(self) -> None:
        self.viewer.set_overlay_visible(self.act_fill.isChecked(), self.act_outline.isChecked())
        self.viewer.set_prompts_visible(self.act_prompts.isChecked())

    def _objects_changed(self) -> None:
        """Names, visibility, lock or layer order edited in the list: saved at once, and
        one step on the undo stack."""
        if self.project is None or self.folder is None:
            return
        before = self._layers
        self.objects.apply_to(self.project)
        self.project.save(self.folder)
        self._layers = layer_state(self.project)
        if self._layers != before:
            self._push(LayerStep(self, before, self._layers))
        self._refresh_masks()

    def _refresh_masks(self) -> None:
        if self.overlays is not None:
            self.overlays.invalidate()
        self._overlay_frame = None
        self._show_overlay()
        self._show_strips()
        self._show_prompts()

    def _object_selected(self, oid: str | None) -> None:
        self.selected_obj = oid
        self._update_guide()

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
        if frame != self.frame:
            return
        if kind == FULL:
            self._show_full()
        elif kind == self.view_kind():
            self._show_frame()

    def _wants_full(self) -> bool:
        """Decision 0015 item 2: paused, on the plate, and zoomed in past what the proxy
        holds, the frame is shown at full resolution, so edges are checked on the plate."""
        if self.loader is None or self.view_kind() != PLATE or self.playing.isActive():
            return False
        return self.viewer.screen_px_per_plate_px() * self.loader.divisor > 1.0

    def _show_full(self) -> None:
        if self.loader is not None and self._wants_full():
            img = self.loader.get(FULL, self.frame)  # or `ready` once it is read
            if img is not None:
                self.viewer.show_image(img, self._image_area(PLATE))

    def _frame_failed(self, kind: str, frame: int, why: str) -> None:
        if kind == MODEL and self._building():
            return  # not made yet: shown when its progress comes in
        if frame == self.frame and kind == self.view_kind():
            self.statusBar().showMessage(f"Frame {frame}: {why}", 5000)

    def _building(self) -> bool:
        """The plate cache pass is still making the frames SAM sees (decision 0015 item 6)."""
        done, total = self._frames_built
        return done < total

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
            self._strips_later.start()
        elif method == "progress":
            if params.get("job") != "build_frames" and self.job in (STARTING, params.get("job")):
                self._job_frames = max(self._job_frames, int(params["done"]))
            elif params.get("frame") == self.frame and self.view_kind() == MODEL:
                self._show_frame()  # SAM's frame on screen was just made
            self._show_job(params)
        elif method == "job_done":
            self._job_done(params)
        elif method == "cached":  # a viewer proxy on disk (decision 0015 item 2)
            self.timeline.set_cached(self.timeline.cached | {int(params["frame"])})

    def _show_job(self, p: dict[str, Any]) -> None:
        if p.get("job") == "build_frames":
            self._frames_built = (int(p["done"]), int(p["total"]))
            if self.session is not None and not self._building() and self.job is None:
                self._end_job()  # the last frame SAM sees; the shot was open before it
                self._update_guide()
                return
        else:
            self._job_total = int(p["total"])
        self._update_guide()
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
        """FR-APP-02: a banner, then a restart; every mask written so far is kept (NFR-08).
        A propagation cut off by the loss keeps its finished frames as one undo step. An
        engine lost again soon after a restart waits for the artist's Restart."""
        job, frames = self.job, self._job_frames
        self.session = None
        self.job = None
        self._end_job()
        self._set_engine_state(f"lost ({why})")
        self._phase = "lost"
        self._prompting = 0
        self._busy.clear()
        self._show_busy()
        self._load_noted = False
        if job not in (None, STARTING) and frames:
            self._push(PropagateStep(self, str(job), self._job_text))
        self._update_actions()
        again = (
            self._restarted_at is not None
            and time.monotonic() - self._restarted_at < RESTART_QUIET_S
        )
        if again:
            log = self.bridge.log_file if self.bridge is not None else None
            self._show_banner(
                f"The engine stopped again ({why}). Saved masks are kept. "
                f"See {log or 'engine.log'}, then restart it."
            )
        else:
            self._show_banner(f"The engine stopped ({why}). Saved masks are kept. Restarting...")
            QTimer.singleShot(0, self.restart_engine)

    def _poll_engine(self) -> None:
        """The status bar says when SAM 3.1 is still loading (20 to 30 s after the engine
        starts; the first prompt waits for it) and on which GPU it runs once it has."""
        if self.bridge is None:
            self._load_poll.stop()
            return
        self.bridge.call("engine.status", None, self._engine_status)

    def _engine_status(self, r: Any, err: BaseException | None) -> None:
        if err is not None or not isinstance(r, dict):
            self._load_poll.stop()
            return
        frames = f", {self.session['frame_count']} frames" if self.session else ""
        state = r.get("state", "ready")
        self._model = (state, str(r.get("error", "")))
        self._load_left = None
        if state == "loading":  # decision 0015 item 5: from how long the last load took
            self._load_left = max(0, round(load_time.expected() - float(r.get("loading_s", 0))))
        elif state == "ready" and r.get("load_s") and not self._load_noted:
            load_time.remember(float(r["load_s"]))
            self._load_noted = True
        self._update_guide()
        if state == "loading":
            self._set_engine_state(f"loading {r.get('model', 'the model')}{frames}")
            if not self._load_poll.isActive():
                self._load_poll.start()
            return
        self._load_poll.stop()
        if state == "error":
            self._set_engine_state(f"the model did not load: {r.get('error', '')}")
            return
        gpu = r.get("gpu")
        on = f", {r.get('model')} on {gpu}" if gpu and gpu != "none" else ""
        self._set_engine_state(f"ready{frames}{on}")

    def _show_banner(self, text: str) -> None:
        self.last_message = text
        self.banner_text.setText(text)
        self.banner.setVisible(True)

    def restart_engine(self) -> None:
        """Start a new engine and reopen the shot (FR-APP-02)."""
        if self.bridge is None:
            return
        if self.folder is None:  # no project yet: the engine was loading SAM 3.1
            self.bridge.restart()
            self._poll_engine()
            return
        self._restarted_at = time.monotonic()
        self._set_engine_state("restarting")
        self._phase = "opening"
        self._update_guide()
        self.banner_text.setText("Restarting the engine...")
        self.bridge.restart()
        self.bridge.call(
            "session.open",
            self._session_params(),
            lambda r, e: self._session_opened(r, e, why="restart"),
        )

    # Color tab (FR-COL-02, decision 0013) ---------------------------------------------

    def apply_color(self, edit: ColorEdit) -> QMessageBox | None:
        """Change the model input for the whole shot. With masks, ask first (they will be
        marked stale; it cannot be undone); the question is returned (tests answer it)."""
        if self.project is None or self.session is None or self.job is not None:
            return None
        c = self.project.color
        if (edit.w, edit.ev, edit.knee) == (c.w, c.ev, c.knee) and not edit.recompute:
            return None
        fresh = sum(not stale for f in self.mask_states.values() for _, stale in f.values())
        if not fresh:
            self._recolor(edit)
            return None
        text = (
            f"{masks(fresh)} will be marked stale. They stay visible until you propagate "
            "again. This cannot be undone."
        )
        return self._ask("Change the model input", text, "Change", lambda: self._recolor(edit))

    def _ask(self, title: str, text: str, yes: str, on_yes: Any) -> QMessageBox:
        """A question that does not block the event loop (window-modal)."""
        box = QMessageBox(QMessageBox.Icon.Question, title, text, parent=self)
        box.setObjectName("question")
        ok = box.addButton(yes, QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.buttonClicked.connect(lambda b: on_yes() if b is ok else None)
        box.open()
        return box

    def _recolor(self, edit: ColorEdit) -> None:
        """Decision 0013 item 2, in this order: the new gain (EV rescales it exactly; a new
        w or Recompute samples the plate, off the UI thread), the engine flags every mask
        stale, `project.json` gets the new settings, the session reopens on new frames."""
        if self.project is None or self.session is None or self._recoloring:
            return
        self._recoloring = True
        self._update_actions()
        self._message("Changing the model input...")
        plate, old = self.project.plate, self.project.color

        def gain() -> float:
            if edit.recompute or edit.w != old.w or old.gain is None:
                return shot_gain(plate, edit.w, edit.ev)
            return rescale_gain(old.gain, old.ev, edit.ev)

        self._work.run(gain, lambda g, e: self._recolor_gain(edit, g, e))

    def _recolor_gain(self, edit: ColorEdit, gain: Any, err: BaseException | None) -> None:
        if err is not None:
            self._recolor_failed(f"could not measure the exposure: {err}")
            return

        def marked(result: Any, e: BaseException | None) -> None:
            if e is not None:
                self._recolor_failed(str(e))
                return
            self._recolor_marked = int(result["marked"])
            self._recolor_save(edit, float(gain))

        self._engine_call("session.mark_stale", {}, marked)

    def _recolor_save(self, edit: ColorEdit, gain: float) -> None:
        if self.project is None or self.folder is None or self.bridge is None:
            self._recoloring = False
            return
        self.project.color = replace(
            self.project.color, w=edit.w, ev=edit.ev, knee=edit.knee, gain=gain
        )
        self.project.save(self.folder)
        self._show_shot_info()
        self.color_tab.set_color(self.project.color)
        self.session = None  # until the new model frames are built
        self._set_engine_state("building model frames")
        self._frames_built = (0, 0)
        self._update_actions()
        self.bridge.call(
            "session.open",
            self._session_params(),
            lambda r, e: self._session_opened(r, e, why="recolor"),
        )

    def _recolor_failed(self, why: str) -> None:
        self._recoloring = False
        self._message(f"The model input was not changed: {why}")
        self._update_actions()

    # Preflight and weights (FR-APP-01) -------------------------------------------------

    def preflight_on_launch(self) -> PreflightPanel:
        """Run the checks quietly; the panel opens only when one fails."""
        panel = self._new_preflight()
        panel.checked.connect(self._launch_checked)
        panel.run()
        return panel

    def _launch_checked(self, ok: bool) -> None:
        if ok:
            self._message("Preflight passed")
            self._note = "This machine passed the preflight check."
            self._update_guide()
        elif self.preflight is not None and not self.preflight.isVisible():
            self.preflight.open()

    def show_preflight(self) -> PreflightPanel:
        """Help > Preflight check, and an engine without CUDA (E_NO_GPU)."""
        if self.preflight is not None and self.preflight.isVisible():
            self.preflight.raise_()
            return self.preflight
        panel = self._new_preflight()
        panel.open()
        panel.run()
        return panel

    def _new_preflight(self) -> PreflightPanel:
        self.preflight = PreflightPanel(self.preflight_checks, self)
        self.preflight.weights_installed.connect(self._weights_installed)
        self.preflight.proceed.connect(self._proceed)
        return self.preflight

    def setup_weights(self) -> WeightsDialog:
        """Help > Weights setup, and an engine that refused the weights (E_WEIGHTS)."""
        if self._weights_dialog is not None and self._weights_dialog.isVisible():
            self._weights_dialog.raise_()
            return self._weights_dialog
        dlg = self._weights_dialog = WeightsDialog(self)
        dlg.installed.connect(self._weights_installed)
        dlg.proceed.connect(self._proceed)
        dlg.open()
        return dlg

    def _proceed(self) -> None:
        """A dialog's Next: with no project open, the next step is making one."""
        if self.project is None:
            self.new_project()

    def _weights_installed(self, _state: Any) -> None:
        """A running engine that refused the weights loads them again after a restart."""
        if self._weights_failed and self.bridge is not None:
            self._weights_failed = False
            self._model = ("loading", "")
            self._problem = ""
            self.restart_engine()

    def _engine_error(self, err: BaseException) -> None:
        """PRD 7 error table: missing weights open the weights setup, no CUDA the preflight."""
        if not isinstance(err, RpcError):
            return
        if err.name == "E_WEIGHTS":  # one dialog however many requests fail
            self._weights_failed = True
            self.setup_weights()
        elif err.name == "E_NO_GPU" and (self.preflight is None or not self.preflight.isVisible()):
            self.show_preflight()

    # Engine requests and the undo stack (decision 0012) ------------------------------

    def _engine_call(self, method: str, params: dict[str, Any], done: Done | None = None) -> None:
        """An engine request the undo stack waits for; errors go to the status bar."""
        if self.bridge is None:
            return
        self._pending += 1
        self._update_actions()

        def finish(result: Any, err: BaseException | None) -> None:
            self._pending -= 1
            self._update_actions()
            if err is not None:
                self._message(f"{method} failed: {err}")
                self._engine_error(err)
            if done is not None:
                done(result, err)

        self.bridge.call(method, params, finish)

    def _undo_moved(self, _index: int) -> None:
        # The stack also signals while Qt destroys the window and its actions.
        if shiboken6.isValid(self.undo) and shiboken6.isValid(self.act_undo):
            self._update_actions()

    def _update_actions(self) -> None:
        """Undo and redo wait for running jobs and requests; propagate for a session."""
        idle = self.session is not None and self.job is None and not self._recoloring
        settled = idle and self._pending == 0
        self.color_tab.setEnabled(settled)
        self.act_undo.setEnabled(settled and self.undo.canUndo())
        self.act_redo.setEnabled(settled and self.undo.canRedo())
        self.act_undo.setText(f"&Undo {self.undo.undoText()}".rstrip())
        self.act_redo.setText(f"&Redo {self.undo.redoText()}".rstrip())
        for act in self.act_propagate.values():
            act.setEnabled(idle)
        self.act_cancel.setEnabled(self.job not in (None, STARTING))
        self._update_guide()

    def _undo(self) -> None:
        if self.job is not None:
            self._message("A job is running: cancel it first (Esc)")
        elif self.act_undo.isEnabled():
            self.undo.undo()

    def _redo(self) -> None:
        if self.job is not None:
            self._message("A job is running: cancel it first (Esc)")
        elif self.act_redo.isEnabled():
            self.undo.redo()

    def _push(self, step: Step) -> None:
        """Push a done step. Undone steps above it can no longer be redone: their hidden
        mask versions are deleted (`job.discard`)."""
        jobs: list[str] = []
        for i in range(self.undo.index(), self.undo.count()):
            cmd = self.undo.command(i)
            if isinstance(cmd, Step):
                jobs += cmd.jobs()
        if jobs:
            self._engine_call("job.discard", {"jobs": jobs})
        self.undo.push(step)

    # ui.undo.Host
    @property
    def log(self) -> PromptLog:
        assert self._log is not None
        return self._log

    def transform_hash(self) -> str:
        return str(self.session["transform_hash"]) if self.session else ""

    def job_request(self, method: str, job: str) -> None:
        self._engine_call(method, {"job": job})

    def remove_object(self, obj: str) -> int:
        assert self.project is not None
        index = self.project.layer_order.index(obj)
        self.project.remove_object(obj)
        self._project_edited()
        return index

    def restore_object(self, info: ObjectInfo, index: int) -> None:
        assert self.project is not None
        self.project.objects.append(info)
        self.project.layer_order.insert(index, info.id)
        self._project_edited()

    def apply_layers(self, state: dict[str, Any]) -> None:
        assert self.project is not None
        set_layer_state(self.project, state)
        self._project_edited()

    def prompts_changed(self) -> None:
        self._show_strips()
        self._show_prompts()

    def _project_edited(self) -> None:
        """Save the project and show it again (object list, overlays, strips, markers)."""
        assert self.project is not None and self.folder is not None
        self.project.save(self.folder)
        self._layers = layer_state(self.project)
        self.objects.set_objects(self.project)
        self._refresh_masks()

    # Prompts (FR-SEG-01, FR-SEG-02) ----------------------------------------------------

    def _ready_to_prompt(self) -> bool:
        if self.project is None or self.session is None or self.bridge is None:
            self._message("The engine is not ready yet")
            return False
        if self.job is not None:
            self._message("A job is running: cancel it first (Esc)")
            return False
        if self._recoloring:
            self._message("The model input is changing; wait for the new model frames")
            return False
        return True

    def _prompt_target(self) -> tuple[str | None, ObjectInfo | None]:
        """The selected object, or a new one when none is selected (PRD 11); a locked
        object takes no prompts (FR-LAY-01)."""
        assert self.project is not None
        if self.selected_obj is not None:
            o = self.project.object(self.selected_obj)
            if o.locked:
                self._message(f"{o.name} is locked")
                return None, None
            return o.id, None
        o = self.project.add_object()
        self._project_edited()
        self.objects.select(o.id)
        return o.id, replace(o)

    def _on_click(self, x: float, y: float, label: int) -> None:
        if not self._ready_to_prompt():
            return
        obj, created = self._prompt_target()
        if obj is None:
            return
        kind: PromptKind = "pos_click" if label else "neg_click"
        data = {"x": x, "y": y}
        seq = self.log.append(self.frame, obj, kind, data, self.transform_hash()).seq
        mine = [
            p
            for p in self.log.active()
            if p.obj == obj and p.frame == self.frame and p.kind in CLICKS
        ]
        params = {
            "frame": self.frame,
            "obj": obj,
            "points": [[p.data["x"], p.data["y"]] for p in mine],
            "labels": [1 if p.kind == "pos_click" else 0 for p in mine],
        }
        self._send_prompt(
            "prompt.points", params, Prompt(obj, self.frame, kind, data, seq), created
        )

    def _on_box(self, x0: float, y0: float, x1: float, y1: float) -> None:
        if not self._ready_to_prompt():
            return
        obj, created = self._prompt_target()
        if obj is None:
            return
        data = {"box": [x0, y0, x1, y1]}
        seq = self.log.append(self.frame, obj, "box", data, self.transform_hash()).seq
        params = {"frame": self.frame, "obj": obj, "box": [x0, y0, x1, y1]}
        self._send_prompt("prompt.box", params, Prompt(obj, self.frame, "box", data, seq), created)

    def _send_prompt(
        self, method: str, params: dict[str, Any], prompt: Prompt, created: ObjectInfo | None
    ) -> None:
        """The prompt is logged already; its marker shows at once, its mask streams in
        through `mask_ready`, and a finished prompt is one undo step."""
        self.prompts_changed()
        self._prompting += 1
        self._problem = self._note = ""
        if prompt.kind == "box":
            x0, y0, x1, y1 = prompt.data["box"]
            self._busy[prompt.seq] = (prompt.frame, (x0 + x1) / 2, (y0 + y1) / 2)
        else:
            self._busy[prompt.seq] = (prompt.frame, prompt.data["x"], prompt.data["y"])
        self._show_busy()

        def done(result: Any, err: BaseException | None) -> None:
            self._prompting -= 1
            self._busy.pop(prompt.seq, None)
            self._show_busy()
            if err is not None:  # no mask was made: the log and the project say so too
                self.log.remove(prompt.seq)
                if created is not None and self.project is not None:
                    self.remove_object(created.id)
                self.prompts_changed()
                what = "box" if prompt.kind == "box" else "click"
                self._problem = f"The {what} did not make a mask: {err}"
                self._poll_engine()  # a model that did not load says why
                self._update_guide()
                return
            # The mask's area comes with the reply; the strips catch up a moment later.
            area = int(result.get("area", 1))
            self.mask_states.setdefault(prompt.obj, {})[prompt.frame] = (area, False)
            if result.get("seeded"):  # a correction keeps SAM's click output (decision 0017)
                self._corrected.add((prompt.obj, prompt.frame))
            else:
                self._corrected.discard((prompt.obj, prompt.frame))
            self._push(PromptStep(self, prompt, result["job"], created))

        self._engine_call(method, params, done)

    # Propagation (FR-SEG-04 to 07) -----------------------------------------------------

    def propagate(self, direction: str) -> None:
        """P, Shift+P, Ctrl+P: the selected object (all unlocked ones if none) from the
        current frame, inside in/out."""
        if not self._ready_to_prompt():
            return
        lo, hi = self.in_out()
        if not lo <= self.frame <= hi:
            self._message(f"Frame {self.frame} is outside in/out ({lo}-{hi})")
            return
        assert self.bridge is not None
        params = {
            "start": self.frame,
            "direction": direction,
            "objs": [self.selected_obj] if self.selected_obj else None,
            "in_frame": lo,
            "out_frame": hi,
        }
        self.job, self._job_text, self._job_frames = STARTING, DIRECTIONS[direction], 0
        self._job_dir, self._job_total = direction, 0
        self._problem = self._note = ""
        self._update_actions()
        self.bridge.call("propagate", params, self._propagate_started)

    def _propagate_started(self, result: Any, err: BaseException | None) -> None:
        if err is not None:
            self.job = None
            self._message(f"Propagate failed: {err}")
            self._problem = f"Propagate did not start: {err}"
            self._engine_error(err)
            self._update_actions()
            return
        job = result["job"]
        self.job = job
        self.job_cancel.setVisible(True)
        self._update_actions()
        if job in self._early_done:  # a short job finished before its id came back
            self._job_done(self._early_done.pop(job))

    def cancel_job(self) -> None:
        """Esc or the status bar's Cancel: stops within 2 frames, finished frames kept."""
        if self.job not in (None, STARTING) and self.bridge is not None:
            self.bridge.call("cancel", {"job": self.job})
            self._message("Cancelling")

    def _job_done(self, p: dict[str, Any]) -> None:
        if p["job"] != self.job:
            if self.job == STARTING:
                self._early_done[p["job"]] = p
            return
        self.job = None
        self._end_job()
        status = p.get("status")
        if self._job_frames:  # a cancelled job's finished frames are one step too
            self._push(PropagateStep(self, p["job"], self._job_text))
        n = self._job_frames
        if status == "cancelled":
            self._message(f"Cancelled after {n} frames")
            self._note = f"Stopped after {n} frames; they are kept."
        elif status == "failed":
            err = (p.get("error") or {}).get("message", "unknown error")
            self._message(f"Propagate failed: {err}")
            self._problem = f"Propagate failed: {err}"
        elif not n:
            self._message("Nothing to propagate from this frame")
            self._problem = (
                "Nothing to propagate from this frame: click the object here first, "
                "or go to a frame where it has a mask."
            )
        else:
            self._note = f"Tracked {n} frames." if n != 1 else "Tracked 1 frame."
        self._update_actions()
        self._strips_later.start()

    # Next-step guide (FR-APP-07) -------------------------------------------------------

    def guide_state(self) -> GuideState:
        """What `guide.next_step` needs, from the window's state."""
        if self.project is None:
            return GuideState(note=self._note, recent=bool(self._recent))
        objs = {o.id: o for o in self.project.objects}
        sel = objs.get(self.selected_obj) if self.selected_obj else None
        states = self.mask_states.get(sel.id, {}) if sel else {}
        here = states.get(self.frame)
        on_frame = ""
        if here is not None:
            on_frame = "stale" if here[1] else ("empty" if here[0] == 0 else "mask")
        act = self.tools.checkedAction()
        running = self.job is not None
        clicks = 0
        if sel is not None:
            clicks = sum(
                1
                for p in self.log.active()
                if p.obj == sel.id and p.frame == self.frame and p.kind in CLICKS
            )
        return GuideState(
            project=True,
            engine=self._phase,
            model=self._model[0],
            model_error=self._model[1],
            frames=self._frames_built,
            recoloring=self._recoloring,
            tool=str(act.data()) if act is not None else "select",
            objects=len(objs),
            selected=sel.name if sel else "",
            masked=sum(1 for a, s in states.values() if a and not s),
            stale=sum(1 for _, s in states.values() if s),
            on_frame=on_frame,
            clicks=clicks,
            correcting=sel is not None and (sel.id, self.frame) in self._corrected,
            prompting=self._prompting,
            load_left=self._load_left,
            job=self._job_dir if running else "",
            job_frames=(self._job_frames, self._job_total) if running else (0, 0),
            problem=self._problem,
            note=self._note,
        )

    def _update_guide(self) -> None:
        if not hasattr(self, "guide"):
            return  # still building the window
        g = next_step(self.guide_state())
        if g != self.guide.guide:
            self.guide.show_guide(g)

    def _guide_toggled(self) -> None:
        self.guide.setVisible(self.act_guide.isChecked())

    def _tool_picked(self, act: QAction) -> None:
        self.viewer.set_tool(act.data())
        self._update_guide()

    def pick_tool(self, name: str) -> None:
        act = next(a for a in self.tools.actions() if a.data() == name)
        act.trigger()

    def _guide_action(self, key: str) -> None:
        actions = {
            "new": self.new_project,
            "open": self._ask_open,
            "recent": self._pop_recent,
            "preflight": self.show_preflight,
            "weights": self.setup_weights,
            "add_point": lambda: self.pick_tool("add_point"),
            "propagate": lambda: self.propagate("fwd"),
            "cancel": self.cancel_job,
        }
        actions[key]()

    def _pop_recent(self) -> None:
        """The guide's Open recent button: the File > Open recent menu, under the button."""
        btn = self.guide.buttons["recent"]
        self.recent_menu.popup(btn.mapToGlobal(btn.rect().bottomLeft()))

    # Saving -----------------------------------------------------------------------------

    def _autosave(self) -> None:
        """PRD 12: project edits, prompts and masks are saved as they happen; the view
        state (frame, in/out) is saved here too."""
        self._save_view()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.playing.stop()
        self.autosave.stop()
        self._strips_later.stop()
        self._load_poll.stop()
        self._work.shutdown()
        if self.watchdog is not None:
            self.watchdog.stop()
        self._save_view()
        if self.loader is not None:
            self.loader.shutdown()
        if self.overlays is not None:
            self.overlays.shutdown()
        if self.bridge is not None:
            self.bridge.shutdown()
            self.bridge = None
        if self.lock is not None:
            self.lock.release()
            self.lock = None
        super().closeEvent(event)


def _cached_frames(folder: Path, project: Project | None) -> set[int]:
    """Frames with a viewer proxy on disk, for the cache line."""
    if project is None or not folder.is_dir():
        return set()
    first = project.plate.first
    return {first + int(p.stem) for p in folder.glob("*.jpg") if p.stem.isdigit()}
