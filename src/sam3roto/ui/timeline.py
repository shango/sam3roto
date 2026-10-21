"""Timeline (PRD 11): ruler, in/out handles, one coverage strip per visible object, playhead
and transport.

Strip states per frame: tracked (a mask with pixels), empty (a mask with none), stale (made
before a colour change, FR-COL-02), none (no mask yet); anchors (user prompts, FR-SEG-06) and
needs-key frames (the spline drift guard) are marks on top. Clicking a strip selects its
object and jumps to the frame; dragging on the ruler scrubs; the in/out handles drag.

A green line along the bottom of the ruler shows the frames the plate cache pass has made
(decision 0015 item 2), as Nuke and 3DEqualizer show their caches.

A strip paints one rectangle per run of frames in one state, not one per frame (NFR-01):
each Qt call hands the GIL back and forth, and while the mask readers are busy (after a
propagation, during playback) a paint of 4 strips x 240 frames took 42 to 67 ms instead of
3 ms; the timeline repaints at every frame step.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QSpinBox, QToolButton, QVBoxLayout, QWidget

TRACKED, EMPTY, STALE = "tracked", "empty", "stale"
RULER_H, STRIP_H, GAP = 22, 12, 3
COLORS = {EMPTY: "#3c3c3c", STALE: "#8a8a8a"}
ANCHOR, NEEDS_KEY, PLAYHEAD, INOUT = "#ffffff", "#ff5050", "#e8c05a", "#56b4e9"
CACHED, CACHE_H = "#4caf50", 3


@dataclass
class Strip:
    obj: str
    name: str
    color: str
    state: dict[int, str] = field(default_factory=dict)  # frame -> TRACKED / EMPTY / STALE
    anchors: set[int] = field(default_factory=set)
    needs_key: set[int] = field(default_factory=set)


def strip_states(states: dict[int, tuple[int, bool]]) -> dict[int, str]:
    """`MaskStore.frame_states` of one object (frame -> (area, stale)) to strip states."""
    return {
        f: STALE if stale else (EMPTY if area == 0 else TRACKED)
        for f, (area, stale) in states.items()
    }


def runs(state: dict[int, str]) -> list[tuple[int, int, str]]:
    """Consecutive frames in one state as (first, last, state), in frame order."""
    out: list[tuple[int, int, str]] = []
    for f in sorted(state):
        s = state[f]
        if out and out[-1][1] == f - 1 and out[-1][2] == s:
            out[-1] = (out[-1][0], f, s)
        else:
            out.append((f, f, s))
    return out


class Timeline(QWidget):
    frame_picked = Signal(int)
    object_picked = Signal(str)
    range_changed = Signal(int, int)  # in, out

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("timeline")
        self.setMouseTracking(True)
        self.first, self.last = 0, 0
        self.frame = 0
        self.in_frame, self.out_frame = 0, 0
        self.strips: list[Strip] = []
        self._runs: list[list[tuple[int, int, str]]] = []  # per strip, from set_strips
        self.cached: set[int] = set()
        self._cached_runs: list[tuple[int, int, str]] = []
        self._drag: str | None = None  # "scrub", "in", "out"

    # Data ---------------------------------------------------------------------------

    def set_shot(self, first: int, last: int) -> None:
        self.first, self.last = first, last
        self.in_frame, self.out_frame = first, last
        self.frame = first
        self.update()

    def set_strips(self, strips: list[Strip]) -> None:
        self.strips = strips
        self._runs = [runs(s.state) for s in strips]
        self.updateGeometry()
        self.update()

    def set_frame(self, frame: int) -> None:
        self.frame = frame
        self.update()

    def set_cached(self, frames: Iterable[int]) -> None:
        """Frames with a viewer proxy on disk: the cache line."""
        self.cached = set(frames)
        self._cached_runs = runs(dict.fromkeys(self.cached, CACHED))
        self.update()

    def set_range(self, in_frame: int, out_frame: int) -> None:
        """In and out (FR-SEG-07), clamped to the shot and to each other."""
        lo = min(max(in_frame, self.first), self.last)
        hi = min(max(out_frame, lo), self.last)
        if (lo, hi) != (self.in_frame, self.out_frame):
            self.in_frame, self.out_frame = lo, hi
            self.range_changed.emit(lo, hi)
            self.update()

    # Geometry -------------------------------------------------------------------------

    def sizeHint(self) -> QSize:
        return QSize(800, RULER_H + GAP + max(1, len(self.strips)) * (STRIP_H + GAP))

    def _span(self) -> int:
        return max(1, self.last - self.first + 1)

    def x_of(self, frame: float) -> float:
        """Left edge of `frame`'s cell."""
        return (frame - self.first) * self.width() / self._span()

    def frame_at(self, x: float) -> int:
        f = self.first + int(x * self._span() / max(1, self.width()))
        return min(max(f, self.first), self.last)

    def strip_at(self, y: float) -> Strip | None:
        i = int((y - RULER_H - GAP) // (STRIP_H + GAP))
        return self.strips[i] if y >= RULER_H + GAP and 0 <= i < len(self.strips) else None

    # Painting -------------------------------------------------------------------------

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#1f1f1f"))
        cell = self.width() / self._span()
        self._paint_ruler(p, cell)
        for a, b, _ in self._cached_runs:
            x = self.x_of(a)
            width = self.x_of(b) - x + max(cell, 1.0)
            p.fillRect(QRectF(x, RULER_H - CACHE_H, width, CACHE_H), QColor(CACHED))
        colors = {state: QColor(c) for state, c in COLORS.items()}
        for i, (s, strip_runs) in enumerate(zip(self.strips, self._runs, strict=True)):
            y = RULER_H + GAP + i * (STRIP_H + GAP)
            p.fillRect(QRectF(0, y, self.width(), STRIP_H), QColor("#262626"))
            colors[TRACKED] = QColor(s.color)
            for a, b, state in strip_runs:
                a, b = max(a, self.first), min(b, self.last)
                if a <= b:
                    x = self.x_of(a)
                    width = self.x_of(b) - x + max(cell, 1.0)
                    p.fillRect(QRectF(x, y, width, STRIP_H), colors[state])
            self._marks(p, s.anchors, y, ANCHOR, top=True)
            self._marks(p, s.needs_key, y, NEEDS_KEY, top=False)
        shade = QColor(0, 0, 0, 110)
        bottom = float(self.height())
        p.fillRect(QRectF(0, 0, self.x_of(self.in_frame), bottom), shade)
        right = self.x_of(self.out_frame + 1)
        p.fillRect(QRectF(right, 0, self.width() - right, bottom), shade)
        for f in (self.in_frame, self.out_frame + 1):
            p.setPen(QPen(QColor(INOUT), 2))
            p.drawLine(QPointF(self.x_of(f), 0), QPointF(self.x_of(f), bottom))
        x = self.x_of(self.frame) + cell / 2
        p.setPen(QPen(QColor(PLAYHEAD), 1))
        p.drawLine(QPointF(x, 0), QPointF(x, bottom))
        p.end()

    def _paint_ruler(self, p: QPainter, cell: float) -> None:
        p.fillRect(QRectF(0, 0, self.width(), RULER_H), QColor("#2b2b2b"))
        step = next((s for s in (1, 2, 5, 10, 20, 50, 100, 200, 500) if s * cell >= 40), 1000)
        p.setPen(QColor("#9a9a9a"))
        f = self.first - self.first % step + (step if self.first % step else 0)
        while f <= self.last:
            x = self.x_of(f) + cell / 2
            p.drawLine(QPointF(x, RULER_H - 6), QPointF(x, RULER_H))
            p.drawText(QPointF(x + 3, RULER_H - 8), str(f))
            f += step

    def _marks(self, p: QPainter, frames: Iterable[int], y: float, color: str, top: bool) -> None:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(color))
        cell = self.width() / self._span()
        for f in frames:
            if self.first <= f <= self.last:
                x = self.x_of(f) + cell / 2
                tip = y + 5 if top else y + STRIP_H - 5
                base = y if top else y + STRIP_H
                p.drawPolygon(
                    QPolygonF([QPointF(x - 4, base), QPointF(x + 4, base), QPointF(x, tip)])
                )

    # Mouse ----------------------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        for name, f in (("in", self.in_frame), ("out", self.out_frame + 1)):
            if abs(pos.x() - self.x_of(f)) <= 4:
                self._drag = name
                return
        strip = self.strip_at(pos.y())
        if strip is not None:
            self.object_picked.emit(strip.obj)
        self._drag = "scrub"
        self.frame_picked.emit(self.frame_at(pos.x()))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        x = event.position().x()
        if self._drag == "scrub":
            self.frame_picked.emit(self.frame_at(x))
        elif self._drag == "in":
            self.set_range(self.frame_at(x), self.out_frame)
        elif self._drag == "out":
            self.set_range(self.in_frame, self.frame_at(x - self.width() / self._span()))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag = None


class TimelinePanel(QWidget):
    """Transport row (to in, step back, play, step forward, to out, frame field) above the
    timeline. The window owns the frame and playback; this only asks for changes."""

    step = Signal(int)  # -1 or +1
    jump = Signal(str)  # "in" or "out"
    play = Signal()  # toggle

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.timeline = Timeline()
        row = QHBoxLayout()
        row.setContentsMargins(4, 2, 4, 2)
        buttons = (
            ("|<", "To in point", lambda: self.jump.emit("in")),
            ("<", "Previous frame (Left)", lambda: self.step.emit(-1)),
            (">||", "Play / pause (Space)", self.play.emit),
            (">", "Next frame (Right)", lambda: self.step.emit(1)),
            (">|", "To out point", lambda: self.jump.emit("out")),
        )
        self.buttons: dict[str, QToolButton] = {}
        for text, tip, slot in buttons:
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
            self.buttons[text] = b
        self.frame_box = QSpinBox()
        self.frame_box.setObjectName("frame_box")
        self.frame_box.setKeyboardTracking(False)
        row.addWidget(self.frame_box)
        row.addStretch(1)
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        col.addLayout(row)
        col.addWidget(self.timeline, 1)

    def set_shot(self, first: int, last: int) -> None:
        self.timeline.set_shot(first, last)
        self.frame_box.blockSignals(True)
        self.frame_box.setRange(first, last)
        self.frame_box.setValue(first)
        self.frame_box.blockSignals(False)

    def set_frame(self, frame: int) -> None:
        self.timeline.set_frame(frame)
        self.frame_box.blockSignals(True)
        self.frame_box.setValue(frame)
        self.frame_box.blockSignals(False)
