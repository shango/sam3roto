"""Next-step guide (FR-APP-07): one line above the viewer that says what just happened and
what to do next, with a button for that step.

`next_step` is a pure function of the window's state (`GuideState`), so every state has a
tested message; `MainWindow._update_guide` builds the state whenever it changes. Problems
(a model that did not load, a click that made no mask) stay on the line until the next
action, unlike status bar messages, which fade after a few seconds.
"""

from dataclasses import dataclass

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QWidget

INFO, WORKING, DONE, PROBLEM = "info", "working", "done", "problem"
TONES = {  # Okabe-Ito colours, as the preflight panel
    INFO: "#8a8a8a",
    WORKING: "#56B4E9",
    DONE: "#009E73",
    PROBLEM: "#E69F00",
}
ACTIONS = {  # key: button text
    "new": "New project...",
    "open": "Open project...",
    "recent": "Open recent",
    "preflight": "Preflight check...",
    "weights": "Set up weights...",
    "add_point": "Add point (A)",
    "propagate": "Track forward (P)",
    "cancel": "Cancel (Esc)",
}
DIRECTION_WORDS = {"fwd": "forward", "bwd": "backward", "both": "both ways"}
LOAD_TIME = "about 30 s"
CLICK_HINT = "Alt + click marks what to leave out."
# SAM 3.1 gets unsure with many clicks on one frame (ELOT0191: 2 clicks leave about 20
# holes, 16 clicks 304). A prompt made from scratch is cleaned by tracking the frame from its
# own memory (decision 0017); a correction is not (it would undo the correction), so from its
# third click the guide says so (owner, session 20).
MANY_CLICKS = 3
FEW_CLICKS = (
    "A correction on a tracked frame is cleanest with one or two clicks; more can leave "
    "specks and holes, and Ctrl+Z undoes the last click."
)


@dataclass(frozen=True)
class GuideState:
    project: bool = False
    recent: bool = False  # File > Open recent has projects (used while none is open)
    engine: str = "none"  # none, starting, opening, ready, lost
    model: str = "ready"  # loading, ready, error (SAM 3.1 itself, from engine.status)
    model_error: str = ""
    frames: tuple[int, int] = (0, 0)  # model frames built so far, of
    recoloring: bool = False
    tool: str = "select"
    objects: int = 0
    selected: str = ""  # name of the selected object
    masked: int = 0  # frames where the selected object has a mask (not stale, not empty)
    stale: int = 0  # its stale masks (Color tab change, decision 0013)
    on_frame: str = ""  # its mask on this frame: "", "mask", "empty" or "stale"
    clicks: int = 0  # its active clicks on this frame, positive and negative
    correcting: bool = False  # those clicks correct a tracked mask (decision 0012 item 3)
    prompting: int = 0  # prompts waiting for their mask
    load_left: int | None = None  # seconds SAM 3.1 still needs, from the last load's time
    job: str = ""  # direction of the running propagation (fwd, bwd, both)
    job_frames: tuple[int, int] = (0, 0)
    problem: str = ""  # the last failure, until the next action
    note: str = ""  # what just finished, shown with the next step


@dataclass(frozen=True)
class Guide:
    tone: str
    text: str
    actions: tuple[str, ...] = ()


def _join(note: str, text: str) -> str:
    return f"{note} {text}" if note else text


def _left(s: GuideState) -> str:
    """How long SAM 3.1 still needs (decision 0015 item 5)."""
    if s.load_left is None:
        return LOAD_TIME
    return f"about {s.load_left} s left" if s.load_left > 1 else "nearly done"


def next_step(s: GuideState) -> Guide:
    """What the artist should know and do now, most urgent first."""
    if not s.project:
        tone = DONE if s.note else INFO
        if s.recent:
            text = (
                "Next: create a project from a plate (Ctrl+N), open one (Ctrl+O), or a recent one."
            )
            return Guide(tone, _join(s.note, text), ("new", "open", "recent"))
        text = "Next: create a project from a plate (Ctrl+N), or open one (Ctrl+O)."
        return Guide(tone, _join(s.note, text), ("new", "open"))
    if s.engine == "lost":
        return Guide(PROBLEM, "The engine stopped. Saved masks are kept; see the banner above.")
    if s.model == "error":
        weights = "weights" in s.model_error.lower()
        actions = ("weights", "preflight") if weights else ("preflight",)
        text = f"SAM 3.1 did not load: {s.model_error}."
        return Guide(PROBLEM, f"{text} Open the preflight check to see what to fix.", actions)
    if s.prompting:
        if s.model == "loading":
            return Guide(
                WORKING,
                f"Your click is queued: SAM 3.1 is loading ({_left(s)}), then it makes the mask.",
            )
        return Guide(WORKING, "Making the mask...")
    if s.job:
        done, total = s.job_frames
        count = f": {done}/{total} frames" if total else ""
        what = f"Tracking {s.selected}" if s.selected else "Tracking every object"
        built, frames = s.frames
        if built < frames and not done:  # decision 0015 item 6: it waits for every frame
            text = (
                f"{what} {DIRECTION_WORDS.get(s.job, s.job)} starts once the frames SAM sees "
                f"are made ({built}/{frames}). Esc cancels."
            )
            return Guide(WORKING, text, ("cancel",))
        text = f"{what} {DIRECTION_WORDS.get(s.job, s.job)}{count}."
        return Guide(WORKING, f"{text} Esc stops and keeps the finished frames.", ("cancel",))
    if s.problem:
        return Guide(PROBLEM, s.problem)
    if s.recoloring:
        return Guide(WORKING, "Changing the model input: rebuilding the frames SAM sees...")
    if s.engine in ("none", "starting"):
        return Guide(WORKING, "Starting the engine...")
    if s.engine == "opening":
        done, total = s.frames
        count = f" ({done}/{total})" if total else ""
        text = f"Preparing the shot: building the frames SAM sees{count}. Once per project."
        return Guide(WORKING, text)
    loading = f" SAM 3.1 is still loading ({_left(s)})." if s.model == "loading" else ""
    if not s.objects or (not s.selected and s.tool in ("add_point", "box")):
        if s.tool == "add_point":
            text = f"Click the object you want to cut out. {CLICK_HINT}"
            return Guide(INFO, _join(s.note, text + loading))
        if s.tool == "box":
            text = "Drag a box around the object you want to cut out."
            return Guide(INFO, _join(s.note, text + loading))
        text = "Next: press A (Add point) and click the object you want to cut out, or B for a box."
        return Guide(INFO, _join(s.note, text + loading), ("add_point",))
    if not s.selected:
        text = "Select an object in the Objects list, or press A and click to start a new one."
        return Guide(INFO, _join(s.note, text), ("add_point",))
    name = s.selected
    if s.on_frame == "empty":
        text = (
            f"{name} has an empty mask on this frame. If the object is here, click inside it; "
            "Ctrl+Z undoes the last step."
        )
        return Guide(PROBLEM, text)
    if s.stale and not s.masked:
        text = (
            f"{name}'s masks are from the old model input (marked stale). "
            "Press P to track it again from here."
        )
        return Guide(INFO, _join(s.note, text), ("propagate",))
    many = s.on_frame == "mask" and s.correcting and s.clicks >= MANY_CLICKS
    if s.masked <= 1 and many:
        text = (
            f"{name} has a mask from {s.clicks} clicks on this frame. {FEW_CLICKS} "
            "Then press P to track it through the shot (Shift+P backward, Ctrl+P both)."
        )
        return Guide(DONE, _join(s.note, text), ("propagate",))
    if s.masked <= 1 and s.on_frame == "mask":
        text = (
            f"{name} has a mask on this frame. Click to add to it, Alt + click to take away, "
            "or press P to track it through the shot (Shift+P backward, Ctrl+P both)."
        )
        return Guide(DONE, _join(s.note, text), ("propagate",))
    if s.masked > 1 and many:
        text = (
            f"{name} is tracked on {s.masked} frames and has {s.clicks} clicks on this frame. "
            f"{FEW_CLICKS} Then press P to track it again from here."
        )
        return Guide(DONE, _join(s.note, text))
    if s.masked > 1:
        here = "" if s.on_frame == "mask" else " It has no mask on this frame yet."
        text = (
            f"{name} is tracked on {s.masked} frames.{here} Step with Left and Right or play with "
            "Space; where the mask is wrong, click to correct it, then press P from there."
        )
        return Guide(DONE, _join(s.note, text))
    text = f"{name} has no mask on this frame. Click it to add one."
    return Guide(INFO, _join(s.note, text), ("add_point",))


class GuideBar(QFrame):
    """The line above the viewer: a tone bar, the text, a busy bar and step buttons."""

    action = Signal(str)  # a key of ACTIONS

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("guide")
        self.guide = Guide(INFO, "")
        self.text = QLabel()
        self.text.setObjectName("guide_text")
        self.text.setWordWrap(True)
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)  # indeterminate
        self.busy.setTextVisible(False)
        self.busy.setFixedSize(60, 8)
        self.buttons: dict[str, QPushButton] = {}
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 6, 8, 6)
        lay.addWidget(self.text, 1)
        lay.addWidget(self.busy)
        for key, label in ACTIONS.items():
            btn = QPushButton(label)
            btn.setObjectName(f"guide_{key}")
            btn.clicked.connect(lambda _=False, k=key: self.action.emit(k))
            lay.addWidget(btn)
            self.buttons[key] = btn
        self.show_guide(self.guide)

    def show_guide(self, g: Guide) -> None:
        self.guide = g
        self.text.setText(g.text)
        self.busy.setVisible(g.tone == WORKING)
        for key, btn in self.buttons.items():
            btn.setVisible(key in g.actions)
        self.setStyleSheet(
            f"QFrame#guide {{ background: #2b2b2b; border-left: 4px solid {TONES[g.tone]}; }}"
        )
