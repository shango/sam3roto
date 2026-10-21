"""Next-step guide and the dialogs' Next buttons (FR-APP-07; FR-APP-01, PRD 11).

`next_step` is tested on its own for every state; the window tests drive the real engine
process with the fake adapter, including a model that loads slowly or never loads."""

import hashlib
import os
from pathlib import Path
from typing import Any

import pytest
from make_synthetic import ShotSpec, _pose
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from sam3roto.core import preflight as pf
from sam3roto.core import weights as W
from sam3roto.core.project import Project
from sam3roto.ui import load_time
from sam3roto.ui.guide import DONE, INFO, PROBLEM, WORKING, GuideState, next_step
from sam3roto.ui.main_window import STARTING, MainWindow
from sam3roto.ui.new_project import NewProjectDialog
from sam3roto.ui.preflight import Checks, PreflightPanel
from sam3roto.ui.weights import WeightsDialog

SPEC = ShotSpec(shape="star", motion="translate", frames=8, width=160, height=100, radius=20)
FIRST = SPEC.first
MISSING = "PyTorch or SAM 3 is missing from the engine runtime (No module named 'torch')"

OPEN = {"project": True, "engine": "ready"}
SELECTED = {**OPEN, "objects": 1, "selected": "object_1"}


@pytest.mark.parametrize(
    ("state", "tone", "words", "actions"),
    [
        ({}, INFO, "create a project", ("new", "open")),
        ({"recent": True}, INFO, "or a recent one", ("new", "open", "recent")),  # FR-PRJ-04
        ({"note": "This machine passed the preflight check."}, DONE, "passed", ("new", "open")),
        ({"project": True, "engine": "starting"}, WORKING, "Starting the engine", ()),
        ({"project": True, "engine": "opening", "frames": (3, 8)}, WORKING, "(3/8)", ()),
        (
            {**OPEN, "model": "error", "model_error": MISSING},
            PROBLEM,
            "did not load",
            ("preflight",),
        ),
        (
            {**OPEN, "model": "error", "model_error": "SAM 3.1 weights not found: x"},
            PROBLEM,
            "did not load",
            ("weights", "preflight"),
        ),
        ({**OPEN, "engine": "lost"}, PROBLEM, "engine stopped", ()),
        (OPEN, INFO, "press A (Add point)", ("add_point",)),
        ({**OPEN, "model": "loading"}, INFO, "still loading", ("add_point",)),
        ({**OPEN, "tool": "add_point"}, INFO, "Click the object", ()),
        ({**OPEN, "tool": "box"}, INFO, "Drag a box", ()),
        ({**OPEN, "prompting": 1}, WORKING, "Making the mask", ()),
        ({**OPEN, "prompting": 1, "model": "loading"}, WORKING, "click is queued", ()),
        ({**OPEN, "prompting": 1, "model": "loading", "load_left": 12}, WORKING, "12 s left", ()),
        ({**OPEN, "model": "loading", "load_left": 1}, INFO, "(nearly done)", ("add_point",)),
        ({**OPEN, "problem": "The click did not make a mask: x"}, PROBLEM, "did not make", ()),
        ({**OPEN, "objects": 2}, INFO, "Select an object", ("add_point",)),
        ({**SELECTED, "masked": 1, "on_frame": "mask"}, DONE, "press P", ("propagate",)),
        ({**SELECTED, "on_frame": "empty"}, PROBLEM, "empty mask", ()),
        ({**SELECTED, "masked": 8, "on_frame": "mask"}, DONE, "tracked on 8 frames", ()),
        ({**SELECTED, "masked": 8}, DONE, "no mask on this frame yet", ()),
        ({**SELECTED, "stale": 8, "on_frame": "stale"}, INFO, "stale", ("propagate",)),
        ({**SELECTED, "job": "fwd", "job_frames": (3, 8)}, WORKING, "forward: 3/8", ("cancel",)),
        ({**OPEN, "job": "both"}, WORKING, "every object both ways", ("cancel",)),
        ({**OPEN, "recoloring": True}, WORKING, "Changing the model input", ()),
    ],
)
def test_next_step_says_what_to_do_in_every_state(
    state: dict[str, Any], tone: str, words: str, actions: tuple[str, ...]
) -> None:
    """FR-APP-07: one line with what happened and the next step, problems until fixed."""
    g = next_step(GuideState(**state))
    assert g.tone == tone and words in g.text and g.actions == actions
    assert "—" not in g.text  # no em dashes in user-facing strings


def test_a_note_leads_the_next_step() -> None:
    g = next_step(GuideState(**SELECTED, masked=8, on_frame="mask", note="Tracked 7 frames."))
    assert g.text.startswith("Tracked 7 frames. object_1 is tracked on 8 frames.")


@pytest.mark.parametrize("masked", [1, 8])
def test_many_correction_clicks_suggest_one_or_two(masked: int) -> None:
    """FR-APP-07: a correction gets specks and holes with many clicks on one frame (SAM 3.1's
    click output, kept for corrections), so from the third the guide says so. A prompt made
    from scratch is tracked from its own memory and stays clean (decision 0017): no hint."""
    state = {**SELECTED, "masked": masked, "on_frame": "mask", "correcting": True}
    for clicks in (0, 1, 2):
        assert "one or two clicks" not in next_step(GuideState(**state, clicks=clicks)).text
    g = next_step(GuideState(**state, clicks=3))
    assert g.tone == DONE and "3 clicks" in g.text and "cleanest with one or two clicks" in g.text
    assert "Ctrl+Z" in g.text and "press P" in g.text
    assert g.actions == next_step(GuideState(**state)).actions  # the next step stays
    assert "—" not in g.text
    for on_frame in ("", "empty", "stale"):  # only a mask made from those clicks
        g = next_step(GuideState(**{**state, "on_frame": on_frame}, clicks=5))
        assert "one or two clicks" not in g.text
    g = next_step(GuideState(**{**state, "correcting": False}, clicks=16))
    assert "one or two clicks" not in g.text


# The window ------------------------------------------------------------------------------


class PassingChecks(Checks):
    """A machine that passes without nvidia-smi or the real engine (weights: the real check)."""

    def gpu(self) -> list[pf.Check]:
        return pf.gpu_checks(lambda cmd: "Test GPU, 600.10, 24576, 8.6\n")

    def cuda(self) -> pf.Check:
        return pf.cuda_check({"adapter": "fake"})


@pytest.fixture
def weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Verified weights installed in an empty app folder."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    src = tmp_path / "share" / W.WEIGHTS_NAME
    src.parent.mkdir()
    src.write_bytes(os.urandom(W.CHUNK + 1000))
    monkeypatch.setattr(W, "WEIGHTS_SHA256", hashlib.sha256(src.read_bytes()).hexdigest())
    W.install(src)
    return src


def _center(frame: int) -> tuple[float, float]:
    cx, cy, _, _ = _pose(SPEC, frame - FIRST)
    return float(cx) + 0.5, float(cy) + 0.5


def _click(win: MainWindow, x: float, y: float) -> None:
    pos = win.viewer.mapFromScene(QPointF(x - 0.5, y - 0.5))
    QTest.mouseClick(win.viewer.viewport(), Qt.MouseButton.LeftButton, pos=pos)


def _window(args: list[str], folder: Path, wait_until: Any) -> MainWindow:
    win = MainWindow(args)
    win.preflight_checks = PassingChecks()
    win.show()
    win.open_project(folder)
    wait_until(lambda: win.session is not None and win._pending == 0)
    return win


def _guide(win: MainWindow) -> tuple[str, str]:
    return win.guide.guide.tone, win.guide.text.text()


def _shown(win: MainWindow) -> set[str]:
    return {k for k, b in win.guide.buttons.items() if not b.isHidden()}


def test_window_without_a_project_offers_to_make_one(qapp: QApplication, wait_until: Any) -> None:
    """FR-APP-07: the first thing the artist sees says what to do, with the button for it."""
    win = MainWindow([])
    win.show()
    assert _guide(win)[0] == INFO and "create a project" in _guide(win)[1]
    assert _shown(win) == {"new", "open"}
    win.guide.buttons["new"].click()
    dlg = win.findChild(NewProjectDialog)
    assert dlg is not None and dlg.isVisible()
    dlg.close()
    win.act_guide.trigger()  # View > Guide hides it
    assert win.guide.isHidden()
    win.close()


def test_guide_follows_a_click_and_a_track(
    qapp: QApplication, fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """FR-APP-07 with FR-SEG-01 and FR-SEG-04: press A, click, then track forward."""
    win = _window(fake_engine_args, ui_project, wait_until)
    wait_until(lambda: "press A" in _guide(win)[1])
    assert _shown(win) == {"add_point"}
    win.guide.buttons["add_point"].click()  # the same as pressing A
    assert win.viewer.tool == "add_point" and "Click the object" in _guide(win)[1]
    win.go_to(FIRST)
    _click(win, *_center(FIRST))
    wait_until(lambda: win.undo.count() == 1 and win._pending == 0)
    tone, text = _guide(win)
    assert tone == DONE and "object_1 has a mask on this frame" in text and "press P" in text
    assert _shown(win) == {"propagate"}
    assert win.track_buttons["fwd"].isEnabled()  # Track forward, below the viewer
    win.guide.buttons["propagate"].click()
    wait_until(lambda: win.job is None and win.undo.count() == 2)
    wait_until(lambda: "tracked on 8 frames" in _guide(win)[1])
    tone, text = _guide(win)
    assert tone == DONE and text.startswith("Tracked 7 frames.")
    win.close()


def test_the_third_correction_click_brings_the_hint(
    qapp: QApplication, fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """FR-APP-07, decision 0017: the window counts the selected object's clicks on the frame
    on screen, and the engine says which prompts were corrections (seeded from the tracked
    mask); clicks made from scratch bring no hint."""
    win = _window(fake_engine_args, ui_project, wait_until)
    win.pick_tool("add_point")
    win.go_to(FIRST)
    cx, cy = _center(FIRST)
    for i, dx in enumerate((0, -6, 6)):
        _click(win, cx + dx, cy)
        wait_until(lambda n=i + 1: win.undo.count() == n and win._pending == 0)
    assert "one or two clicks" not in _guide(win)[1]  # made from scratch
    win.propagate("fwd")
    wait_until(lambda: win.job is None and win.undo.count() == 4)
    frame, obj = FIRST + 2, win.selected_obj
    assert obj is not None
    win.go_to(frame)
    wait_until(lambda: win.frame == frame and win.mask_states.get(obj, {}).get(frame))
    cx, cy = _center(frame)
    for i, dx in enumerate((0, -6, 6)):
        _click(win, cx + dx, cy)
        wait_until(lambda n=i + 5: win.undo.count() == n and win._pending == 0)
        assert ("one or two clicks" in _guide(win)[1]) == (i == 2)
    assert "3 clicks" in _guide(win)[1]
    win.undo.undo()  # back to two clicks
    wait_until(lambda: win._pending == 0 and "one or two clicks" not in _guide(win)[1])
    win.go_to(FIRST + 3)  # another frame has none of them
    wait_until(lambda: win.frame == FIRST + 3)
    assert "one or two clicks" not in _guide(win)[1]
    win.close()


def test_clicks_work_while_the_frames_sam_sees_are_made(
    qapp: QApplication, fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """Decision 0015 item 6 (the owner, M2 exit test: "until the green bar finishes,
    clicking has no effect"): the shot opens once the frame on screen is made; a click there
    shows its mask while the rest are made; tracking waits for them and says so."""
    args = [*fake_engine_args, "--frame-pass-delay", "0.5"]  # 8 frames one at a time: 4 s
    win = _window(args, ui_project, wait_until)
    assert win._building() and not win.job_bar.isHidden()
    win.pick_tool("add_point")
    win.go_to(FIRST)
    _click(win, *_center(FIRST))
    wait_until(lambda: win.undo.count() == 1 and win._pending == 0)
    obj = win.selected_obj
    assert obj is not None and win.mask_states[obj][FIRST][0] > 0
    assert win._building()
    win.propagate("fwd")
    wait_until(lambda: win.job not in (None, STARTING))
    if win._building():  # usually: the frames take 4 s
        assert "starts once the frames SAM sees are made" in _guide(win)[1]
    wait_until(lambda: win.job is None and win.undo.count() == 2)
    assert not win._building() and win.job_bar.isHidden()
    wait_until(lambda: "tracked on 8 frames" in _guide(win)[1])
    win.close()


def test_a_click_that_finds_nothing_says_so(
    qapp: QApplication, fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """A positive click outside the object gives an empty mask: the guide says what to do."""
    win = _window(fake_engine_args, ui_project, wait_until)
    win.pick_tool("add_point")
    win.go_to(FIRST)
    _click(win, 3, 3)
    wait_until(lambda: win.undo.count() == 1 and win._pending == 0)
    wait_until(lambda: _guide(win)[0] == PROBLEM)
    assert "empty mask" in _guide(win)[1]
    win.close()


def test_a_model_that_did_not_load_is_shown_until_fixed(
    qapp: QApplication, fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """Session 16: with PyTorch missing every click failed and the object list only
    flickered. Now the guide says why, a click says it made no mask, and the preflight
    panel opens (E_NO_GPU)."""
    args = [*fake_engine_args, "--fake-load-error", MISSING]
    win = _window(args, ui_project, wait_until)
    wait_until(lambda: _guide(win)[0] == PROBLEM)
    assert "SAM 3.1 did not load" in _guide(win)[1] and MISSING in _guide(win)[1]
    assert _shown(win) == {"preflight"}
    win.pick_tool("add_point")
    win.go_to(FIRST)
    _click(win, *_center(FIRST))
    wait_until(lambda: win._pending == 0 and win.undo.count() == 0)
    assert Project.load(ui_project).objects == []  # nothing half made
    assert _guide(win)[0] == PROBLEM and "did not load" in _guide(win)[1]
    wait_until(lambda: win.preflight is not None and win.preflight.isVisible())
    assert win.preflight is not None
    win.preflight.close()
    win.close()


def test_a_click_while_the_model_loads_waits_and_says_so(
    qapp: QApplication, fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """NFR-03 aside: the first click can come while SAM 3.1 loads; the guide says it waits
    and about how long (decision 0015 item 5: from the last load's time, remembered), and a
    ring marks the click until its mask arrives."""
    load_time.remember(5.0)
    args = [*fake_engine_args, "--fake-load-s", "4"]
    win = _window(args, ui_project, wait_until)
    wait_until(lambda: "still loading (about" in _guide(win)[1])
    win.pick_tool("add_point")
    win.go_to(FIRST)
    _click(win, *_center(FIRST))
    assert len(win.viewer.busy) == 2  # the ring and its dark outline, at once
    wait_until(lambda: "Your click is queued" in _guide(win)[1])
    assert "s left" in _guide(win)[1] or "nearly done" in _guide(win)[1]
    assert _guide(win)[0] == WORKING and not win.guide.busy.isHidden()
    wait_until(lambda: win.undo.count() == 1 and win._pending == 0, timeout=30)
    assert win.viewer.busy == []
    wait_until(lambda: "has a mask on this frame" in _guide(win)[1])
    wait_until(lambda: 3.5 < load_time.expected() < 6.0)  # this load: about 4 s
    win.close()


# The dialogs' Next buttons ---------------------------------------------------------------


def test_weights_dialog_says_done_and_offers_next(
    qapp: QApplication, weights: Path, wait_until: Any
) -> None:
    """FR-APP-07: verified weights read as success, with Next to go on."""
    dlg = WeightsDialog()
    dlg.show()
    wait_until(lambda: not dlg.busy)
    assert dlg.status.text().startswith("Installed and verified") and "Next" in dlg.status.text()
    assert dlg.next_btn.isVisible() and dlg.next_btn.isDefault()
    went: list[bool] = []
    dlg.proceed.connect(lambda: went.append(True))
    dlg.next_btn.click()
    assert went == [True] and not dlg.isVisible()


def test_weights_dialog_without_weights_has_no_next(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wait_until: Any
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "empty"))
    dlg = WeightsDialog()
    dlg.show()
    wait_until(lambda: not dlg.busy)
    assert dlg.status.text() == "Not installed." and not dlg.next_btn.isVisible()
    dlg.close()


def test_preflight_summary_and_next(qapp: QApplication, weights: Path, wait_until: Any) -> None:
    """FR-APP-01 and FR-APP-07: a summary line on top; all passed gives Next."""
    panel = PreflightPanel(PassingChecks())
    panel.show()
    got: list[bool] = []
    panel.checked.connect(got.append)
    panel.run()
    assert panel.summary.text() == "Checking this machine..."
    wait_until(lambda: got == [True])
    assert panel.summary.text().startswith("All checks passed")
    assert panel.next_btn.isVisible()
    went: list[bool] = []
    panel.proceed.connect(lambda: went.append(True))
    panel.next_btn.click()
    assert went == [True] and not panel.isVisible()


def test_preflight_summary_names_what_failed(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wait_until: Any
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "empty"))
    panel = PreflightPanel(PassingChecks())
    panel.show()
    got: list[bool] = []
    panel.checked.connect(got.append)
    panel.run()
    wait_until(lambda: got == [False])
    assert panel.summary.text().startswith("1 check needs attention: SAM 3.1 weights.")
    assert not panel.next_btn.isVisible()
    panel.close()


def test_next_from_the_weights_setup_opens_a_new_project(
    qapp: QApplication, weights: Path, wait_until: Any
) -> None:
    """With no project open, Next goes on to File > New project."""
    win = MainWindow([])
    win.show()
    dlg = win.setup_weights()
    wait_until(lambda: dlg.next_btn.isVisible())
    dlg.next_btn.click()
    new = win.findChild(NewProjectDialog)
    assert new is not None and new.isVisible()
    new.close()
    win.close()
