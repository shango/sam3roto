"""PRD 12 (Autosave): a lock file keeps two app instances off the same project."""

import json
import os
import socket
from pathlib import Path

import pytest

from sam3roto.core.lock import LOCK_NAME, ProjectLock, ProjectLocked, pid_alive


def test_lock_is_exclusive_and_released(tmp_path: Path) -> None:
    lock = ProjectLock.acquire(tmp_path)
    info = json.loads((tmp_path / LOCK_NAME).read_text(encoding="utf-8"))
    assert info["pid"] == os.getpid() and info["host"] == socket.gethostname()
    with pytest.raises(ProjectLocked) as e:
        ProjectLock.acquire(tmp_path)
    assert e.value.info["pid"] == os.getpid()
    assert "open in another" in str(e.value)
    lock.release()
    assert not (tmp_path / LOCK_NAME).exists()
    lock.release()  # twice is harmless
    ProjectLock.acquire(tmp_path).release()


def test_stale_lock_of_a_dead_process_is_taken_over(tmp_path: Path) -> None:
    """A crash leaves the lock behind; on the same machine a dead pid frees it (NFR-08)."""
    dead = {"pid": 2**22 + 12345, "host": socket.gethostname(), "time": "then"}
    assert not pid_alive(dead["pid"])
    (tmp_path / LOCK_NAME).write_text(json.dumps(dead), encoding="utf-8")
    lock = ProjectLock.acquire(tmp_path)
    assert json.loads((tmp_path / LOCK_NAME).read_text(encoding="utf-8"))["pid"] == os.getpid()
    lock.release()


def test_lock_from_another_machine_is_respected(tmp_path: Path) -> None:
    """A project on a share opened elsewhere: its pid means nothing here."""
    other = {"pid": 2**22 + 12345, "host": "another-host", "time": "now"}
    (tmp_path / LOCK_NAME).write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(ProjectLocked) as e:
        ProjectLock.acquire(tmp_path)
    assert "another-host" in str(e.value)


def test_unreadable_lock_is_replaced(tmp_path: Path) -> None:
    (tmp_path / LOCK_NAME).write_text("{not json", encoding="utf-8")
    ProjectLock.acquire(tmp_path).release()


def test_release_leaves_a_lock_that_is_not_ours(tmp_path: Path) -> None:
    lock = ProjectLock.acquire(tmp_path)
    other = {"pid": 1, "host": "another-host", "time": "now"}
    (tmp_path / LOCK_NAME).write_text(json.dumps(other), encoding="utf-8")
    lock.release()
    assert (tmp_path / LOCK_NAME).exists()


def test_pid_alive() -> None:
    assert pid_alive(os.getpid())
    assert not pid_alive(0) and not pid_alive(-1)
