"""M2.6 (B5): the app on the real SAM 3.1 engine over the named pipe, on ELOT0191.

The window drives `python -m sam3roto.engine --adapter sam3` as an artist would: three
clicks on the person, propagate forward inside in/out, a correction click on a propagated
frame (the headrest at the person's shoulder joins the matte), undo and redo. A fresh
project from the ELOT0191 plate in `tmp_path`, reusing the plate project's model frames
(same plate and colour settings, so the same transform hash). Prints prompt latency
(NFR-03) and the longest UI event-loop stall (NFR-01). The watchdog counts only the app's
work: the test's own reads and checks on the UI thread (summing 30 masks takes about
45 ms) end with `stalls.skip()`, right before the next action on the window.
"""

import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from sam3roto.core.project import Project
from sam3roto.engine.seeding import mask_iou
from sam3roto.io.new_project import create_project
from sam3roto.store.masks import MaskRecord, MaskStore
from sam3roto.ui.main_window import MainWindow
from sam3roto.ui.watchdog import Watchdog

pytestmark = pytest.mark.gpu

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "plates" / "ELOT0191.s3r"
PERSON = [(1034.0, 276.0), (1004.0, 676.0), (580.0, 840.0)]  # model px on frame 1001
HEADREST = (500.0, 450.0)  # model px on frame 1026: touches the person's shoulder
OBJ = "obj_0001"
LONG = 300.0  # s: the first engine start loads SAM 3.1


def _tool(win: MainWindow, name: str) -> None:
    next(a for a in win.tools.actions() if a.data() == name).trigger()


def _click(win: MainWindow, x: float, y: float, alt: bool = False) -> None:
    """A click at plate px measured from the corner (as in tests/unit/test_ui_prompts.py)."""
    mod = Qt.KeyboardModifier.AltModifier if alt else Qt.KeyboardModifier.NoModifier
    at = win.viewer.mapFromScene(QPointF(x - 0.5, y - 0.5))
    QTest.mouseClick(win.viewer.viewport(), Qt.MouseButton.LeftButton, mod, at)


def _settle(win: MainWindow, wait_until: Any) -> None:
    wait_until(lambda: win._pending == 0 and win.job is None, LONG)


def _mask(folder: Path, frame: int, obj: str = OBJ) -> MaskRecord | None:
    store = MaskStore.reader(folder / "masks.sqlite")
    assert store is not None
    try:
        return store.get(obj, frame)
    finally:
        store.close()


@pytest.fixture
def project(tmp_path: Path) -> Path:
    if not PROJECT.exists():
        pytest.skip("ELOT0191 project not found (plates/ is not in git)")
    src = Project.load(PROJECT)
    p = src.plate
    folder = tmp_path / "elot.s3r"
    create_project(p.pattern, folder, p.rgb_source, p.hold_missing, src.color.long_edge)
    shutil.copytree(PROJECT / "cache" / "model_frames", folder / "cache" / "model_frames")
    return folder


def test_artist_cuts_out_the_person_with_a_correction(
    qapp: QApplication, project: Path, wait_until: Any
) -> None:
    win = MainWindow(["--adapter", "sam3"])
    win.resize(1600, 1000)
    win.show()
    win.open_project(project)
    wait_until(lambda: win.session is not None and win._pending == 0, LONG)
    session = win.session
    assert session is not None
    scale = float(session["scale"])
    # Plate px from the corner, as the viewer clicks measure them.
    plate = [(x / scale, y / scale) for x, y in PERSON]
    stalls = Watchdog()  # NFR-01, from here on (the model load is the engine's)
    _tool(win, "add_point")
    t0 = time.perf_counter()
    _click(win, *plate[0])
    wait_until(lambda: win.undo.count() == 1, LONG)  # the first prompt waits for the load
    first = time.perf_counter() - t0
    latencies = []
    for i, pt in enumerate(plate[1:], start=2):
        t0 = time.perf_counter()
        _click(win, *pt)
        wait_until(lambda i=i: win.undo.count() == i)
        latencies.append(time.perf_counter() - t0)
    _settle(win, wait_until)
    start = _mask(project, 1001)
    assert start is not None and start.mask.sum() > 100_000
    stalls.skip()

    # Propagate forward inside in/out.
    win.timeline.set_range(1001, 1030)
    t0 = time.perf_counter()
    win.act_propagate["fwd"].trigger()
    wait_until(lambda: win.job is not None)
    wait_until(lambda: win.job is None, LONG)
    fps = 29 / (time.perf_counter() - t0)
    _settle(win, wait_until)
    tracked = {f: _mask(project, f) for f in range(1001, 1031)}
    assert all(r is not None and r.mask.sum() > 100_000 for r in tracked.values())
    assert win.undo.count() == 4 and win.undo.undoText() == "Track forward"

    # A correction on a propagated frame, seeded from the mask on screen (decision 0012
    # item 3; a click from SAM's memory alone starts from nothing, plates/m2/s15).
    before = tracked[1026]
    assert before is not None
    hx, hy = HEADREST
    assert not before.mask[round(hy), round(hx)]
    stalls.skip()
    win.go_to(1026)
    t0 = time.perf_counter()
    _click(win, hx / scale, hy / scale)
    wait_until(lambda: win.undo.count() == 5)
    fix_s = time.perf_counter() - t0
    _settle(win, wait_until)
    fixed = _mask(project, 1026)
    assert fixed is not None and fixed.version == 2
    assert fixed.mask[round(hy), round(hx)]  # the headrest joined
    yy, xx = np.mgrid[: before.mask.shape[0], : before.mask.shape[1]]
    far = (xx - hx) ** 2 + (yy - hy) ** 2 > 150**2
    kept = mask_iou(fixed.mask & far, before.mask & far)
    assert kept > 0.9, kept
    stalls.skip()

    # Undo and redo the correction.
    win.act_undo.trigger()
    _settle(win, wait_until)
    back = _mask(project, 1026)
    assert back is not None and back.version == before.version
    stalls.skip()
    win.act_redo.trigger()
    _settle(win, wait_until)
    stalls.stop()
    again = _mask(project, 1026)
    assert again is not None and again.version == fixed.version
    np.testing.assert_array_equal(again.mask, fixed.mask)
    print(
        f"first prompt (model load) {first:.1f} s; later clicks "
        f"{', '.join(f'{s:.2f}' for s in latencies)} s; correction {fix_s:.2f} s; "
        f"propagation {fps:.2f} frames/s; kept away from the click {kept:.3f}; "
        f"UI stalls over 100 ms: {[st.ms for st in stalls.stalls]}"
    )
    for st in stalls.stalls:
        print(f"--- {st.ms} ms:\n" + "".join(st.stack.splitlines(keepends=True)[-12:]))
    assert not stalls.stalls  # NFR-01
    win.close()
