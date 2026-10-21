"""NFR-01 watchdog for development builds: every stall of the UI event loop over the limit,
with the UI thread's Python stack while it was stuck.

A 2 ms timer ticks on the UI thread; a background thread checks the last tick and, once
the UI thread has been silent past the limit, takes its stack (`sys._current_frames`).
When the loop runs again the stall is recorded with its length and logged. A stall inside
Qt's own C++ code (painting, for one) shows the Python frame that called into Qt.

Times come from `time.perf_counter` and the tick is a precise timer: on Windows with Python
3.12, `time.monotonic` and coarse Qt timers move in 15.6 ms steps, which made a stall read
up to 16 ms long or short.

`sam3roto --watchdog` (or `SAM3ROTO_WATCHDOG=1`) turns it on; tests use it directly.
"""

import logging
import sys
import threading
import time
import traceback
from dataclasses import dataclass

from PySide6.QtCore import QObject, Qt, QTimer

log = logging.getLogger("sam3roto.ui.watchdog")
LIMIT_MS = 100  # NFR-01
TICK_MS = 2  # a stall reads at most this much (plus timer latency) too long


@dataclass(frozen=True)
class Stall:
    ms: int
    stack: str  # the UI thread's stack once it had been stuck for the limit


class Watchdog(QObject):
    def __init__(self, limit_ms: int = LIMIT_MS, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.limit = limit_ms / 1000
        self.stalls: list[Stall] = []
        self._ui = threading.get_ident()  # made on the UI thread
        self._last = time.perf_counter()
        self._stuck: str | None = None  # stack of the stall in progress
        self._stop = threading.Event()
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(TICK_MS)
        self.timer.timeout.connect(self._tick)
        self.timer.start()
        self._thread = threading.Thread(target=self._watch, name="ui-watchdog", daemon=True)
        self._thread.start()

    def _tick(self) -> None:
        now = time.perf_counter()
        gap = now - self._last
        self._last = now
        stack, self._stuck = self._stuck, None
        if stack is not None and gap > self.limit:
            stall = Stall(round(1000 * gap), stack)
            self.stalls.append(stall)
            log.warning(
                "UI thread stalled %d ms (NFR-01: %d ms) in:\n%s",
                stall.ms,
                round(1000 * self.limit),
                stack,
            )

    def _watch(self) -> None:
        while not self._stop.wait(self.limit / 4):
            if self._stuck is None and time.perf_counter() - self._last > self.limit:
                frame = sys._current_frames().get(self._ui)
                self._stuck = "".join(traceback.format_stack(frame)) if frame else "(no stack)"

    def skip(self) -> None:
        """Forget the stall in progress (a test's own work on the UI thread)."""
        self._last = time.perf_counter()
        self._stuck = None

    def stop(self) -> None:
        self._stop.set()
        self.timer.stop()
