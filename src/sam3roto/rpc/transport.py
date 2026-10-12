"""Message transport over `multiprocessing.connection` (PRD 7).

Windows uses a named pipe (`AF_PIPE`); other platforms (Linux dev box) use a Unix socket.
The authkey is random per engine and passed on the command line.
"""

import json
import os
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from multiprocessing.connection import Client, Listener
from typing import Any, Protocol


def new_address() -> tuple[str, str]:
    """(address, family) unique to one engine instance."""
    tag = uuid.uuid4().hex[:12]
    if sys.platform == "win32":
        return rf"\\.\pipe\sam3roto-{tag}", "AF_PIPE"
    return os.path.join(tempfile.gettempdir(), f"sam3roto-{tag}.sock"), "AF_UNIX"


def new_authkey() -> str:
    return os.urandom(16).hex()


class _Conn(Protocol):
    """What we use of `Connection` (Unix) and `PipeConnection` (Windows)."""

    def send_bytes(self, buf: bytes) -> None: ...
    def recv_bytes(self) -> bytes: ...
    def close(self) -> None: ...


class Channel:
    """JSON messages over a Connection. `send` is thread-safe."""

    def __init__(self, conn: _Conn) -> None:
        self.conn = conn
        self._lock = threading.Lock()

    def send(self, msg: dict[str, Any]) -> None:
        data = json.dumps(msg).encode("utf-8")
        with self._lock:
            self.conn.send_bytes(data)

    def recv(self) -> dict[str, Any]:
        return json.loads(self.conn.recv_bytes().decode("utf-8"))

    def close(self) -> None:
        self.conn.close()


def listen(address: str, family: str, authkey: str) -> Listener:
    return Listener(address, family, authkey=bytes.fromhex(authkey))


def connect(
    address: str,
    family: str,
    authkey: str,
    timeout: float = 30.0,
    alive: Callable[[], bool] = lambda: True,
) -> Channel:
    """Connect, retrying until the server listens, `timeout` passes, or `alive()` is false."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            return Channel(Client(address, family, authkey=bytes.fromhex(authkey)))
        except (FileNotFoundError, ConnectionRefusedError, OSError):
            if not alive():
                raise ConnectionError("engine process exited before accepting") from None
            if time.monotonic() > deadline:
                raise TimeoutError(f"engine did not listen on {address}") from None
            time.sleep(0.05)
