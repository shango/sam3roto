"""NFR-01 watchdog (development builds): stalls of the UI event loop over 100 ms, with the
UI thread's stack."""

import time
from typing import Any

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from sam3roto.ui.watchdog import Watchdog


def slow_handler() -> None:
    time.sleep(0.25)


def test_a_slow_handler_is_caught_with_its_stack(qapp: QApplication, wait_until: Any) -> None:
    wd = Watchdog()
    QTimer.singleShot(20, slow_handler)
    wait_until(lambda: bool(wd.stalls), 5)
    (stall,) = wd.stalls
    assert 240 <= stall.ms < 1000 and "slow_handler" in stall.stack
    # A short handler is not a stall; `skip` forgets one in progress (a test's own work).
    QTimer.singleShot(0, lambda: time.sleep(0.02))
    end = time.monotonic() + 0.3
    while time.monotonic() < end:
        qapp.processEvents()
    time.sleep(0.2)
    wd.skip()
    end = time.monotonic() + 0.1
    while time.monotonic() < end:
        qapp.processEvents()
    assert len(wd.stalls) == 1
    wd.stop()


def test_a_stall_is_measured_to_the_millisecond(qapp: QApplication) -> None:
    """A 118 ms handler reads as 118 ms, not as 109 or 125 (Windows `time.monotonic` moves
    in 15.6 ms steps), so a stall just under the limit is not reported over it. The loop
    below runs events without sleeping (`wait_until` sleeps 5 ms between passes)."""
    wd = Watchdog()
    QTimer.singleShot(20, lambda: time.sleep(0.118))
    end = time.perf_counter() + 5
    while not wd.stalls and time.perf_counter() < end:
        qapp.processEvents()
    (stall,) = wd.stalls
    assert 117 <= stall.ms <= 122, stall.ms  # the handler, plus at most a tick late
    wd.stop()
