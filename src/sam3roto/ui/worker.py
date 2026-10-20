"""Background work for dialogs (NFR-01: nothing over 50 ms on the UI thread).

`Worker.run(fn, done)` runs `fn` on a thread pool and `done(result, error)` on the UI
thread; `post(fn)` from any thread runs `fn` on the UI thread (progress updates).
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from PySide6.QtCore import QObject, Signal

Done = Callable[[Any, BaseException | None], None]


class Worker(QObject):
    _call = Signal(object)

    def __init__(self, parent: QObject, threads: int = 1, name: str = "ui-worker") -> None:
        super().__init__(parent)
        self.pool = ThreadPoolExecutor(threads, thread_name_prefix=name)
        self.closed = False
        self._call.connect(self._here)  # a bound slot: queued to the UI thread

    def _here(self, fn: Callable[[], None]) -> None:
        if not self.closed:
            fn()

    def post(self, fn: Callable[[], None]) -> None:
        try:
            self._call.emit(fn)
        except RuntimeError:  # the dialog was closed and deleted meanwhile
            pass

    def run(self, fn: Callable[[], Any], done: Done) -> None:
        def job() -> None:
            try:
                result, err = fn(), None
            except Exception as e:  # shown by the caller, never raised into Qt
                result, err = None, e
            self.post(lambda: done(result, err))

        self.pool.submit(job)

    def shutdown(self) -> None:
        """Queued work is dropped; running work finishes and its result is ignored."""
        self.closed = True
        self.pool.shutdown(wait=False, cancel_futures=True)
