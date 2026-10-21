"""Engine client: spawns the engine process and makes blocking calls.

A reader thread routes responses to waiting callers and notifications to `on_notify`.
The Qt UI wraps this in a QThread and re-emits notifications as signals.
"""

import json
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sam3roto.rpc.protocol import RpcError, request
from sam3roto.rpc.transport import Channel, connect, new_address, new_authkey

Notify = Callable[[str, dict[str, Any]], None]


@dataclass
class _Pending:
    done: threading.Event = field(default_factory=threading.Event)
    msg: dict[str, Any] | None = None


class EngineClient:
    def __init__(self, channel: Channel, on_notify: Notify | None = None) -> None:
        self.channel = channel
        self.on_notify = on_notify or (lambda m, p: None)
        self._next = 0
        self._pending: dict[int, _Pending] = {}
        self._lock = threading.Lock()
        self.closed = threading.Event()
        self._reader = threading.Thread(target=self._read, name="rpc-reader", daemon=True)
        self._reader.start()

    def _read(self) -> None:
        try:
            while True:
                msg = self.channel.recv()
                if "id" in msg and msg["id"] is not None and "method" not in msg:
                    with self._lock:
                        p = self._pending.pop(msg["id"], None)
                    if p:
                        p.msg = msg
                        p.done.set()
                else:
                    self.on_notify(msg["method"], msg.get("params", {}))
        except (EOFError, OSError):
            pass
        finally:
            self.closed.set()
            with self._lock:
                for p in self._pending.values():
                    p.done.set()
                self._pending.clear()

    def call(self, method: str, params: dict[str, Any] | None = None, timeout: float = 300.0):
        with self._lock:
            self._next += 1
            rid = self._next
            pending = self._pending[rid] = _Pending()
        self.channel.send(request(rid, method, params))
        if not pending.done.wait(timeout):
            raise TimeoutError(f"{method} timed out after {timeout}s")
        if pending.msg is None:
            raise RpcError("E_INTERNAL", "engine connection lost")
        if "error" in pending.msg:
            raise RpcError.from_json(pending.msg["error"])
        return pending.msg["result"]

    def close(self) -> None:
        self.channel.close()


@dataclass
class EngineProcess:
    proc: subprocess.Popen[bytes]
    client: EngineClient

    def stop(self, timeout: float = 10.0) -> None:
        """Ask the engine to exit (it cancels any running job), then reap the process."""
        try:
            self.client.call("engine.shutdown", timeout=timeout)
        except Exception:
            pass
        self.client.closed.wait(timeout)
        self.client.close()
        try:
            self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


def engine_preflight(engine_args: list[str] | None = None, timeout: float = 120.0):
    """The engine's CUDA report (`python -m sam3roto.engine --preflight`, FR-APP-01): what
    `core.preflight.cuda_check` reads. A failure to run it is reported as `error`."""
    cmd = [sys.executable, "-m", "sam3roto.engine", "--preflight", *(engine_args or [])]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, creationflags=flags
        )
        lines = out.stdout.strip().splitlines()
        if out.returncode != 0 or not lines:
            tail = (out.stderr or "").strip().splitlines()[-1:] or [f"exit code {out.returncode}"]
            return {"error": f"the engine did not start: {tail[0]}"}
        return dict(json.loads(lines[-1]))
    except subprocess.TimeoutExpired:
        return {"error": f"the engine did not answer within {timeout:.0f} s"}
    except (OSError, ValueError) as e:
        return {"error": f"the engine did not start: {e}"}


def spawn_engine(
    on_notify: Notify | None = None,
    engine_args: list[str] | None = None,
    log_file: Path | None = None,
) -> EngineProcess:
    """Start `python -m sam3roto.engine` and connect to it."""
    address, family = new_address()
    authkey = new_authkey()
    cmd = [sys.executable, "-m", "sam3roto.engine", "--address", address, "--family", family]
    cmd += ["--authkey", authkey, *(engine_args or [])]
    out = open(log_file, "ab") if log_file else subprocess.DEVNULL
    try:
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)
    finally:
        if not isinstance(out, int):
            out.close()  # the engine has its own copy
    channel = connect(address, family, authkey, alive=lambda: proc.poll() is None)
    return EngineProcess(proc, EngineClient(channel, on_notify))
