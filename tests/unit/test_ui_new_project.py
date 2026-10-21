"""M2.5 New project dialog (PRD 11 Dialogs; FR-PRJ-01 to 03, NFR-06)."""

import shutil
from pathlib import Path
from typing import Any

from PySide6.QtWidgets import QApplication

from sam3roto.core.project import Project
from sam3roto.ui.main_window import MainWindow
from sam3roto.ui.new_project import NewProjectDialog


def _scanned(dlg: NewProjectDialog, pattern: str, wait_until: Any) -> None:
    dlg.pattern.setText(pattern)
    wait_until(lambda: dlg.plate is not None and dlg.plate.pattern == pattern)


def test_dialog_finds_the_plate_and_creates_the_project(
    qapp: QApplication, ui_shot: Path, tmp_path: Path, wait_until: Any
) -> None:
    """FR-PRJ-01 and 02: range, size, RGB sources; Create builds the project off the UI
    thread with the shot-wide exposure, as `sam3roto-cli new` does."""
    dlg = NewProjectDialog()
    assert not dlg.create_btn.isEnabled()
    pattern = str(ui_shot / "plate" / "plate.####.exr")
    _scanned(dlg, pattern, wait_until)
    assert dlg.found.text() == "Frames 1001-1008 (8), 160 x 100"
    assert [dlg.rgb.itemText(i) for i in range(dlg.rgb.count())] == ["R,G,B"]
    # Decision 0016: a folder named after the shot next to the plate's folder, here taken by
    # the plate itself, so the next free name.
    assert (dlg.location.text(), dlg.name.text()) == (str(ui_shot), "plate_roto")
    assert dlg.project_folder() == ui_shot / "plate_roto"
    assert dlg.target.text() == f"Creates {ui_shot / 'plate_roto' / 'plate_roto.s3r'}"
    assert not dlg.hold.isEnabled()
    dlg.location.setText(str(tmp_path))
    dlg.name.setText("new")
    assert dlg.create_btn.isEnabled() and dlg.problems() == []
    dlg.long_edge.setValue(1024)
    made: list[Path] = []
    dlg.created.connect(made.append)
    texts: list[str] = []
    set_text = dlg.found.setText
    dlg.found.setText = lambda t: (texts.append(t), set_text(t))  # type: ignore[method-assign]
    dlg.make_project()
    assert not dlg.create_btn.isEnabled()  # once
    wait_until(lambda: bool(made))
    assert made == [tmp_path / "new"]
    assert sorted(p.name for p in made[0].iterdir()) == ["new.s3r", "prompts.jsonl"]
    assert "Measuring the exposure: frame 8 of 8" in texts  # decision 0015 item 1
    proj = Project.load(made[0])
    assert (proj.plate.first, proj.plate.last, proj.plate.width) == (1001, 1008, 160)
    assert proj.color.gain is not None and proj.color.long_edge == 1024
    assert (made[0] / "prompts.jsonl").exists()


def test_gaps_need_hold_missing_and_folders_must_be_new(
    qapp: QApplication, ui_shot: Path, tmp_path: Path, wait_until: Any
) -> None:
    """FR-PRJ-01: a sequence with gaps is refused unless 'hold missing frames' is ticked."""
    plate = tmp_path / "plate"
    plate.mkdir()
    for f in (1001, 1002, 1003, 1005, 1006):
        shutil.copy(ui_shot / "plate" / f"plate.{f}.exr", plate)
    dlg = NewProjectDialog()
    _scanned(dlg, str(plate / "plate.####.exr"), wait_until)
    assert dlg.found.text().endswith("1 missing: 1004")
    assert dlg.hold.isEnabled() and not dlg.create_btn.isEnabled()
    assert "Hold missing frames" in dlg.problem.text()
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "x").write_text("x")
    dlg.location.setText(str(tmp_path))
    dlg.name.setText("taken")
    dlg.hold.setChecked(True)
    assert dlg.problems() == [f"{taken} exists and is not empty."]
    dlg.name.setText("a/b")
    assert dlg.problems() == ['A project name cannot contain \\ / : * ? " < > |.']
    dlg.name.setText("held")
    assert dlg.create_btn.isEnabled()
    made: list[Path] = []
    dlg.created.connect(made.append)
    dlg.make_project()
    wait_until(lambda: bool(made))
    assert Project.load(made[0]).plate.hold_missing
    empty = NewProjectDialog()
    empty.pattern.setText(str(tmp_path / "nothing.####.exr"))
    wait_until(lambda: "no frames found" in empty.found.text())
    assert empty.plate is None and not empty.create_btn.isEnabled()


def test_new_project_opens_in_the_window(
    qapp: QApplication,
    fake_engine_args: list[str],
    ui_shot: Path,
    tmp_path: Path,
    wait_until: Any,
) -> None:
    win = MainWindow(fake_engine_args)
    dlg = win.new_project()
    _scanned(dlg, str(ui_shot / "plate" / "plate.####.exr"), wait_until)
    dlg.location.setText(str(tmp_path))
    dlg.name.setText("sh")
    dlg.make_project()
    wait_until(lambda: win.session is not None)
    assert win.folder == tmp_path / "sh" and not dlg.isVisible()
    assert win.windowTitle().startswith("sh.s3r")
    win.close()
