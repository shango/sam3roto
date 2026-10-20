"""M2.5c Color tab (PRD 11; FR-COL-02, decision 0013): a change of the model input marks
masks stale, saves the settings and reopens the session on new model frames."""

from pathlib import Path
from typing import Any

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox
from test_ui_prompts import FIRST, OBJ, _center, _click, _mask, _settle, _tool, _window

from sam3roto.core.project import Project
from sam3roto.core.prompts import PromptLog
from sam3roto.io.model_input import COLOR_RANGES
from sam3roto.ui.color_tab import ColorEdit, ColorTab
from sam3roto.ui.main_window import MainWindow


def test_tab_shows_the_project_and_reports_edits(qapp: QApplication, ui_project: Path) -> None:
    tab = ColorTab()
    assert not tab.recompute_btn.isEnabled()  # no project
    color = Project.load(ui_project).color
    tab.set_color(color)
    assert tab.spins["ev"].value() == 0.0 and tab.spins["knee"].value() == pytest.approx(0.8)
    assert (tab.spins["w"].minimum(), tab.spins["w"].maximum()) == COLOR_RANGES["w"]
    assert tab.gain.text() == f"{color.gain:.4f}"
    assert not tab.apply_btn.isEnabled() and tab.recompute_btn.isEnabled()
    got: list[ColorEdit] = []
    tab.apply_requested.connect(got.append)
    tab.spins["ev"].setValue(1.0)
    assert tab.dirty and tab.apply_btn.isEnabled()
    tab.apply_btn.click()
    tab.recompute_btn.click()
    assert got == [ColorEdit(0.9, 1.0, 0.8, False), ColorEdit(0.9, 1.0, 0.8, True)]
    tab.revert_btn.click()
    assert tab.spins["ev"].value() == 0.0 and not tab.dirty


def _question(win: MainWindow, wait_until: Any) -> QMessageBox:
    wait_until(lambda: win.findChild(QMessageBox, "question") is not None)
    box = win.findChild(QMessageBox, "question")
    assert isinstance(box, QMessageBox)
    return box


def _answer(box: QMessageBox, role: QMessageBox.ButtonRole) -> None:
    (button,) = [b for b in box.buttons() if box.buttonRole(b) == role]
    button.click()
    box.setObjectName("answered")


def test_ev_change_marks_masks_stale_and_rebuilds_the_model_frames(
    qapp: QApplication, fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    win = _window(fake_engine_args, ui_project, wait_until)
    _tool(win, "add_point")
    _click(win, *_center(FIRST))
    wait_until(lambda: win.undo.count() == 1)
    _settle(win, wait_until)
    wait_until(lambda: FIRST in win.mask_states.get(OBJ, {}))
    old_gain = Project.load(ui_project).color.gain
    old_hash = win.transform_hash()
    assert old_gain is not None and win.color_tab.isEnabled()

    # Cancel: nothing changes.
    win.color_tab.spins["knee"].setValue(0.7)
    win.color_tab.apply_btn.click()
    box = _question(win, wait_until)
    assert box.text().startswith("1 mask will be marked stale")
    _answer(box, QMessageBox.ButtonRole.RejectRole)
    assert Project.load(ui_project).color.knee == pytest.approx(0.8) and not win._recoloring
    win.color_tab.revert_btn.click()

    # EV +1: the gain doubles without reading frames; masks are flagged, frames rebuilt.
    win.color_tab.spins["ev"].setValue(1.0)
    win.color_tab.apply_btn.click()
    _answer(_question(win, wait_until), QMessageBox.ButtonRole.AcceptRole)
    wait_until(lambda: not win._recoloring and win.session is not None)
    _settle(win, wait_until)
    color = Project.load(ui_project).color
    assert color.ev == 1.0 and color.gain == pytest.approx(2 * old_gain, rel=1e-12)
    assert win.last_message == "Model input changed; 1 mask marked stale"
    new_hash = win.transform_hash()
    assert new_hash != old_hash and (ui_project / "cache" / "model_frames" / new_hash).is_dir()
    rec = _mask(ui_project, FIRST)
    assert rec is not None and rec.stale
    wait_until(lambda: win.mask_states.get(OBJ, {}).get(FIRST, (0, False))[1])
    assert win.color_tab.gain.text() == f"{color.gain:.4f}" and not win.color_tab.dirty
    assert win.undo.count() == 1  # not an undo step (decision 0013 item 4)

    # Prompts after the change are fresh and logged with the new transform.
    f = FIRST + 2
    win.go_to(f)
    win.objects.select(None)
    _click(win, *_center(f))
    wait_until(lambda: win.undo.count() == 2)
    _settle(win, wait_until)
    rec = _mask(ui_project, f, "obj_0002")
    assert rec is not None and not rec.stale
    assert PromptLog(ui_project / "prompts.jsonl").active()[-1].transform_hash == new_hash
    # Undo still reaches the earlier click.
    win.act_undo.trigger()
    _settle(win, wait_until)
    win.act_undo.trigger()
    _settle(win, wait_until)
    assert _mask(ui_project, FIRST) is None
    win.close()


def test_recompute_without_masks_asks_nothing(
    qapp: QApplication, fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """Recompute exposure samples the plate again; the same plate gives the same gain."""
    win = _window(fake_engine_args, ui_project, wait_until)
    gain = Project.load(ui_project).color.gain
    th = win.transform_hash()
    win.color_tab.recompute_btn.click()
    assert win.findChild(QMessageBox, "question") is None
    assert win._recoloring and not win.color_tab.isEnabled() and not win._ready_to_prompt()
    wait_until(lambda: not win._recoloring and win.session is not None)
    assert Project.load(ui_project).color.gain == gain and win.transform_hash() == th
    assert win.last_message == "Model input changed"
    win.close()
