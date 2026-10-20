"""Project lock file (PRD 12, Autosave): one app instance per project.

`project.lock` in the project folder records who holds it (pid, host, user, time). A lock
whose process is gone on this machine is stale (a crash) and is taken over; a lock from
another machine (a project on a share) is always respected.
"""

import json
import os
import socket
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LOCK_NAME = "project.lock"


class ProjectLocked(Exception):
    def __init__(self, folder: Path, info: dict[str, Any]) -> None:
        self.info = info
        who = f"process {info.get('pid')} on {info.get('host')}"
        if info.get("user"):
            who += f" ({info['user']})"
        super().__init__(
            f"{folder.name} is open in another SAM 3 Roto: {who}, since {info.get('time')}"
        )


def pid_alive(pid: int) -> bool:
    """Whether process `pid` exists on this machine."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # access denied: it exists
        try:
            code = ctypes.c_ulong()
            kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)  # POSIX only: on Windows os.kill terminates the process
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read(path: Path) -> dict[str, Any] | None:
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return info if isinstance(info, dict) else None


class ProjectLock:
    def __init__(self, path: Path, info: dict[str, Any]) -> None:
        self.path = path
        self.info = info

    @classmethod
    def acquire(cls, folder: Path) -> "ProjectLock":
        """Take the project's lock, or raise `ProjectLocked` naming its holder."""
        path = folder / LOCK_NAME
        info = {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "user": os.environ.get("USERNAME") or os.environ.get("USER", ""),
            "time": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        for _ in range(2):
            try:
                with open(path, "x", encoding="utf-8") as f:  # exclusive create
                    json.dump(info, f)
                    f.flush()
                    os.fsync(f.fileno())
                return cls(path, info)
            except FileExistsError:
                held = _read(path)
                if held is not None and not cls._stale(held):
                    raise ProjectLocked(folder, held) from None
                path.unlink(missing_ok=True)  # a crashed instance's, or unreadable
        raise ProjectLocked(folder, _read(path) or {})

    @staticmethod
    def _stale(held: dict[str, Any]) -> bool:
        if held.get("host") != socket.gethostname():
            return False
        pid = held.get("pid")
        return not isinstance(pid, int) or not pid_alive(pid)

    def release(self) -> None:
        """Remove the lock if it is still ours."""
        held = _read(self.path)
        if (
            held is not None
            and held.get("pid") == self.info["pid"]
            and held.get("host") == self.info["host"]
        ):
            self.path.unlink(missing_ok=True)
