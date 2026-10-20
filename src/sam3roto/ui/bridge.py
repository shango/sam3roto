"""Engine bridge: the UI's side of the engine process (PRD 4, Processes and threads).

The engine is spawned and every request is made off the UI thread (NFR-01): requests that
run inference go through one worker, one at a time (PRD 7), and the methods the engine
answers at once (`protocol.IMMEDIATE`: status, cancel, configure) through another, so a
cancel is never stuck behind the request it cancels. Results come back to the UI thread as
callbacks, notifications as the `notified` signal, and an engine that exits without being
asked to as `lost` (FR-APP-02).
"""

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

from sam3roto.rpc.client import EngineProcess, spawn_engine
from sam3roto.rpc.protocol import IMMEDIATE

Done = Callable[[Any, BaseException | None], None]


class EngineBridge(QObject):
    started = Signal()
    lost = Signal(str)  # why: the engine exited or could not start
    notified = Signal(str, dict)  # method, params (progress, mask_ready, objects_added, ...)
    _done = Signal(object, object, object)  # callback, result, error: to the UI thread

    def __init__(
        self,
        engine_args: list[str] | None = None,
        log_file: Path | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.engine_args = list(engine_args or [])
        self.log_file = log_file
        self.engine: EngineProcess | None = None
        self._stopping = False
        self._settled = threading.Event()  # no spawn in progress
        self._settled.set()
        self._calls = ThreadPoolExecutor(1, thread_name_prefix="engine-call")
        self._now = ThreadPoolExecutor(2, thread_name_prefix="engine-now")
        self._done.connect(self._deliver)

    @property
    def running(self) -> bool:
        return self.engine is not None and not self.engine.client.closed.is_set()

    def start(self) -> None:
        """Spawn the engine on the call worker; `started` or `lost` follows."""
        self._stopping = False
        self._settled.clear()
        self._calls.submit(self._spawn)

    def _spawn(self) -> None:
        try:
            eng = spawn_engine(self.notified.emit, self.engine_args, self.log_file)
        except Exception as e:  # reported, never raised into Qt
            self._settled.set()
            self.lost.emit(f"engine did not start: {e}")
            return
        self.engine = eng
        self._settled.set()
        threading.Thread(target=self._watch, args=(eng,), name="engine-watch", daemon=True).start()
        self.started.emit()

    def _watch(self, eng: EngineProcess) -> None:
        eng.client.closed.wait()
        code = eng.proc.wait()
        if not self._stopping and eng is self.engine:
            self.lost.emit(f"engine exited (code {code})")

    def call(self, method: str, params: dict[str, Any] | None = None, done: Done | None = None):
        """Send a request off the UI thread; `done(result, error)` runs on the UI thread."""
        pool = self._now if method in IMMEDIATE else self._calls
        pool.submit(self._run, method, params, done)

    def _run(self, method: str, params: dict[str, Any] | None, done: Done | None) -> None:
        try:
            self._settled.wait(60.0)  # requests made while the engine starts wait for it
            if self.engine is None:
                raise ConnectionError("engine not running")
            result, err = self.engine.client.call(method, params), None
        except BaseException as e:
            result, err = None, e
        if done is not None:
            self._done.emit(done, result, err)

    def _deliver(self, done: Done, result: Any, err: BaseException | None) -> None:
        done(result, err)

    def stop(self, timeout: float = 10.0) -> None:
        """Shut the engine down (at app exit or before a restart)."""
        self._stopping = True
        eng, self.engine = self.engine, None
        if eng is not None:
            eng.stop(timeout)

    def restart(self) -> None:
        """Stop the engine and spawn a new one, both off the UI thread (FR-APP-02); `started`
        or `lost` follows. The old engine's exit is not a loss. Runs on the immediate worker,
        so it never waits behind a request; requests made meanwhile wait for the new engine."""
        eng, self.engine = self.engine, None
        self._stopping = False
        self._settled.clear()

        def run() -> None:
            if eng is not None:
                eng.stop()
            self._spawn()

        self._now.submit(run)

    def shutdown(self) -> None:
        """Stop the engine and the worker threads (the bridge is not used again)."""
        self.stop()
        self._calls.shutdown(wait=False, cancel_futures=True)
        self._now.shutdown(wait=False, cancel_futures=True)
