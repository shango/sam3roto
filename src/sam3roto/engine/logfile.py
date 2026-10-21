"""The engine's log file (PRD 12: logs in the app folder and per project in `logs/`).

The app starts the engine before a project is open (decision 0015 item 4), so its output
first goes to the app's `logs/engine.log`; `session.open` moves it to the project's. All of
it moves: Python's prints and logging, native writes (CUDA, sam3) and the children the
engine starts later (the plate cache pass), since file descriptors 1 and 2 and, on Windows,
the process's standard handles are replaced.
"""

import os
import sys
from pathlib import Path


def redirect_output(path: Path) -> None:
    """Point this process's stdout and stderr at `path`, appending."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.flush()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0))
    try:
        os.dup2(fd, 1)
        os.dup2(fd, 2)
    finally:
        os.close(fd)
    # Children get GetStdHandle's handles, not the descriptors. The C runtime's dup2 sets
    # them only in console programs; under pythonw.exe (the app's GUI script, so its
    # engine) the next child would fail to start with WinError 6.
    if sys.platform == "win32":
        import ctypes
        import msvcrt

        kernel32 = ctypes.windll.kernel32
        kernel32.SetStdHandle(-11, msvcrt.get_osfhandle(1))  # STD_OUTPUT_HANDLE
        kernel32.SetStdHandle(-12, msvcrt.get_osfhandle(2))  # STD_ERROR_HANDLE
