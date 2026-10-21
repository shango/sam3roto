"""The engine's log file (PRD 12: logs in the app folder and per project in `logs/`).

The app starts the engine before any project is open (decision 0015 item 4), so it first
writes to the app's `logs/engine.log`; `session.open` moves it to the project's."""

import subprocess
import sys
from pathlib import Path

import pytest
from make_synthetic import ShotSpec, _pose, make_shot, write_shot

from sam3roto.cli import create_project
from sam3roto.engine.fake import FakeSamAdapter
from sam3roto.engine.server import Engine
from sam3roto.rpc import protocol as P
from sam3roto.rpc.client import spawn_engine

SPEC = ShotSpec(shape="star", motion="translate", frames=8, width=160, height=100, radius=20)

SCRIPT = """
import logging, os, subprocess, sys
from pathlib import Path
from sam3roto.engine.logfile import redirect_output
logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(message)s")
print("print before", flush=True)
redirect_output(Path(sys.argv[1]))
print("print after")
logging.info("logging after")
os.write(2, b"native after\\n")
child = "import sys; sys.stderr.write('child after\\\\n')"
subprocess.run([sys.executable, "-c", child], stdin=subprocess.DEVNULL)  # as the plate cache
"""


PYTHONW = Path(sys.executable).with_name("pythonw.exe")


@pytest.mark.parametrize(
    "python",
    [
        sys.executable,
        pytest.param(
            str(PYTHONW),
            marks=pytest.mark.skipif(not PYTHONW.exists(), reason="Windows GUI Python only"),
            id="pythonw",
        ),
    ],
)
def test_redirect_output_moves_every_writer(tmp_path: Path, python: str) -> None:
    """Python's prints and logging, native writes to the file descriptors and a child
    started afterwards all land in the new file, appended to what it held. Under
    pythonw.exe (the app's GUI script, so its engine too) the C runtime leaves the standard
    handles alone: without `SetStdHandle` that child fails to start (WinError 6)."""
    log = tmp_path / "proj" / "logs" / "engine.log"
    log.parent.mkdir(parents=True)
    log.write_text("kept\n")
    first = tmp_path / "first.log"
    with open(first, "wb") as out:
        subprocess.run(
            [python, "-c", SCRIPT, str(log)],
            stdout=out,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=60,
        )
    assert first.read_text().split() == ["print", "before"]
    lines = log.read_text().splitlines()
    assert lines[0] == "kept"
    assert set(lines[1:]) == {"print after", "logging after", "native after", "child after"}


def _project(tmp_path: Path) -> tuple[Path, Path]:
    shot = tmp_path / "shot"
    write_shot(make_shot(SPEC), shot)
    folder = tmp_path / "sh.s3r"
    proj = create_project(str(shot / "plate" / "plate.####.exr"), folder)
    proj.add_object("star")
    proj.save(folder)
    return shot, folder


def test_session_open_moves_the_engine_log_to_the_project(tmp_path: Path) -> None:
    shot, folder = _project(tmp_path)
    app_log = tmp_path / "app" / "logs" / "engine.log"
    app_log.parent.mkdir(parents=True)
    proj_log = folder / "logs" / "engine.log"
    args = ["--adapter", "fake", "--fake-gt", str(shot / "gt.npz")]
    eng = spawn_engine(engine_args=args, log_file=app_log)
    try:
        eng.client.call("session.open", {"project": str(folder), "log": str(proj_log)})
        cx, cy, _, _ = _pose(SPEC, 0)
        eng.client.call(
            "prompt.points",
            {"frame": SPEC.first, "obj": "obj_0001", "points": [[cx, cy]], "labels": [1]},
        )
        eng.client.call("session.open", {"project": str(folder), "log": str(proj_log)})
    finally:
        eng.stop()
    assert f"engine log continues in {proj_log}" in app_log.read_text()
    text = proj_log.read_text()
    assert text.count(f"session open: {folder}") == 2  # both opens, after the move
    assert "continues in" not in text  # the same file again: not moved
    assert "session open" not in app_log.read_text()


def test_an_engine_inside_another_process_keeps_its_output(tmp_path: Path) -> None:
    """The CLI and tests run `Engine` in their own process: it never takes over the
    process's output, so `log` is ignored there."""
    shot, folder = _project(tmp_path)
    eng = Engine(FakeSamAdapter(shot / "gt.npz"), lambda msg: None)
    log = folder / "logs" / "engine.log"
    eng.session_open(P.SessionOpen(project=str(folder), log=str(log)))
    assert not log.exists()
