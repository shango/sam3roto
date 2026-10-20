"""M2.4 prompts, propagation and undo in the window (PRD 11; FR-SEG-01, 02, 04 to 07,
FR-APP-03, FR-PRJ-04, FR-LAY-01; decision 0012; PRD 12 lock file).

The window drives the real engine process with the fake adapter: a positive click inside
the ground-truth star gives its mask, a negative click cuts a small disc."""

from pathlib import Path
from typing import Any

from make_synthetic import ShotSpec, _pose
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from sam3roto.core.project import Project
from sam3roto.core.prompts import PromptLog
from sam3roto.store.masks import MaskStore
from sam3roto.ui.main_window import MainWindow
from sam3roto.ui.objects import NAME
from sam3roto.ui.undo import PromptStep

SPEC = ShotSpec(shape="star", motion="translate", frames=8, width=160, height=100, radius=20)
FIRST, LAST = SPEC.first, SPEC.first + SPEC.frames - 1
OBJ = "obj_0001"


def _center(frame: int) -> tuple[float, float]:
    """The star's centre, plate px from the corner."""
    cx, cy, _, _ = _pose(SPEC, frame - FIRST)
    return float(cx) + 0.5, float(cy) + 0.5


def _window(args: list[str], folder: Path, wait_until: Any) -> MainWindow:
    win = MainWindow(args)
    win.show()
    win.open_project(folder)
    wait_until(lambda: win.session is not None and win._pending == 0)
    return win


def _settle(win: MainWindow, wait_until: Any) -> None:
    wait_until(lambda: win._pending == 0 and win.job is None)


def _tool(win: MainWindow, name: str) -> None:
    act = next(a for a in win.tools.actions() if a.data() == name)
    act.trigger()


def _mouse_at(win: MainWindow, x: float, y: float) -> Any:
    return win.viewer.mapFromScene(QPointF(x - 0.5, y - 0.5))


def _click(win: MainWindow, x: float, y: float, alt: bool = False) -> None:
    mod = Qt.KeyboardModifier.AltModifier if alt else Qt.KeyboardModifier.NoModifier
    QTest.mouseClick(win.viewer.viewport(), Qt.MouseButton.LeftButton, mod, _mouse_at(win, x, y))


def _mask(folder: Path, frame: int, obj: str = OBJ) -> Any:
    store = MaskStore.reader(folder / "masks.sqlite")
    assert store is not None
    try:
        return store.get(obj, frame)
    finally:
        store.close()


def test_clicks_make_an_object_and_undo_redo_restore_it(
    qapp: QApplication, fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """FR-SEG-01 and PRD 11: with no object selected a click makes one; Alt + click is
    negative; each click is one undo step that brings back the mask from before it."""
    win = _window(fake_engine_args, ui_project, wait_until)
    f = FIRST + 3
    win.go_to(f)
    _tool(win, "add_point")
    cx, cy = _center(f)
    _click(win, cx, cy)
    wait_until(lambda: win.undo.count() == 1)
    _settle(win, wait_until)
    assert [o.name for o in Project.load(ui_project).objects] == ["object_1"]
    assert win.selected_obj == OBJ
    first = _mask(ui_project, f)
    assert first is not None and first.version == 1 and first.mask.sum() > 500
    (p,) = PromptLog(ui_project / "prompts.jsonl").active()
    assert (p.kind, p.obj, p.frame) == ("pos_click", OBJ, f)
    assert abs(p.data["x"] - cx) < 0.6 and abs(p.data["y"] - cy) < 0.6
    assert p.transform_hash == win.session["transform_hash"]  # type: ignore[index]
    assert len(win.viewer.markers) == 1
    _click(win, cx, cy, alt=True)  # negative: cuts a disc
    wait_until(lambda: win.undo.count() == 2)
    _settle(win, wait_until)
    cut = _mask(ui_project, f)
    assert cut.version == 2 and cut.mask.sum() < first.mask.sum()
    assert [q.kind for q in PromptLog(ui_project / "prompts.jsonl").active()] == [
        "pos_click",
        "neg_click",
    ]
    assert len(win.viewer.markers) == 2
    win.act_undo.trigger()
    _settle(win, wait_until)
    assert _mask(ui_project, f).version == 1
    assert [q.kind for q in PromptLog(ui_project / "prompts.jsonl").active()] == ["pos_click"]
    assert len(win.viewer.markers) == 1
    win.act_redo.trigger()
    _settle(win, wait_until)
    assert _mask(ui_project, f).version == 2
    win.act_undo.trigger()
    _settle(win, wait_until)
    win.act_undo.trigger()  # the click that made the object: the object goes too
    _settle(win, wait_until)
    assert Project.load(ui_project).objects == [] and win.selected_obj is None
    assert _mask(ui_project, f) is None and win.viewer.markers == []
    win.act_redo.trigger()
    _settle(win, wait_until)
    back = Project.load(ui_project)
    assert [(o.id, o.name) for o in back.objects] == [(OBJ, "object_1")]
    assert _mask(ui_project, f).version == 1
    win.close()


def test_box_drag_prompts_the_selected_object(
    qapp: QApplication, fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """FR-SEG-02: drag a box; it goes to the selected object, or makes one."""
    win = _window(fake_engine_args, ui_project, wait_until)
    _tool(win, "box")
    cx, cy = _center(FIRST)
    vp = win.viewer.viewport()
    QTest.mousePress(
        vp,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        _mouse_at(win, cx - 25, cy - 25),
    )
    QTest.mouseMove(vp, _mouse_at(win, cx + 25, cy + 25))
    QTest.mouseRelease(
        vp,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        _mouse_at(win, cx + 25, cy + 25),
    )
    wait_until(lambda: win.undo.count() == 1)
    _settle(win, wait_until)
    (p,) = PromptLog(ui_project / "prompts.jsonl").active()
    assert p.kind == "box" and p.obj == OBJ
    x0, y0, x1, y1 = p.data["box"]
    want = (cx - 25, cy - 25, cx + 25, cy + 25)
    assert all(abs(a - b) < 0.6 for a, b in zip((x0, y0, x1, y1), want, strict=True))
    rec = _mask(ui_project, FIRST)
    assert rec is not None and rec.mask.sum() > 500
    assert len(win.viewer.markers) == 1
    win.close()


def test_propagate_cancel_and_undo(
    qapp: QApplication, fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """FR-SEG-04 and 05: P propagates the selected object within in/out with progress in
    the status bar; Esc cancels and keeps the finished frames, which are one undo step;
    undo and redo wait while the job runs."""
    win = _window([*fake_engine_args, "--fake-delay", "0.3"], ui_project, wait_until)
    _tool(win, "add_point")
    _click(win, *_center(FIRST))
    wait_until(lambda: win.undo.count() == 1)
    _settle(win, wait_until)
    win.act_propagate["fwd"].trigger()
    wait_until(lambda: win._job_frames >= 1)
    assert win.job_bar.isVisible() and win.job_cancel.isVisible()
    assert not win.act_undo.isEnabled() and not win.act_propagate["bwd"].isEnabled()
    _click(win, *_center(FIRST + 2))  # no prompts while a job runs
    assert "cancel it first" in win.last_message
    QTest.keyClick(win, Qt.Key.Key_Escape)
    _settle(win, wait_until)
    assert win.last_message.startswith("Cancelled after")
    assert win.undo.count() == 2 and win.undo.undoText() == "Propagate forward"
    store = MaskStore.reader(ui_project / "masks.sqlite")
    assert store is not None
    done = store.frames(OBJ)
    assert FIRST + 1 in done and LAST not in done  # stopped early, finished frames kept
    win.act_undo.trigger()
    _settle(win, wait_until)
    assert store.frames(OBJ) == [FIRST]
    win.act_redo.trigger()
    _settle(win, wait_until)
    assert store.frames(OBJ) == done
    store.close()
    win.close()


def test_new_step_after_undo_discards_and_reopen_discards_leftovers(
    qapp: QApplication, fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """Decision 0012 item 1: undone steps that can no longer be redone lose their hidden
    versions: when a new step is made, and when the project is opened again."""
    win = _window(fake_engine_args, ui_project, wait_until)
    _tool(win, "add_point")
    cx, cy = _center(FIRST)
    _click(win, cx, cy)
    wait_until(lambda: win.undo.count() == 1)
    _click(win, cx + 3, cy, alt=True)
    wait_until(lambda: win.undo.count() == 2)
    _settle(win, wait_until)
    second = win.undo.command(1)
    assert isinstance(second, PromptStep)
    win.act_undo.trigger()
    _settle(win, wait_until)
    _click(win, cx - 3, cy, alt=True)  # a new step: the undone one cannot come back
    wait_until(lambda: win.undo.count() == 2 and win.undo.canUndo())
    _settle(win, wait_until)
    store = MaskStore.reader(ui_project / "masks.sqlite")
    assert store is not None and store.job_status(second.job) == "discarded"
    third = win.undo.command(1)
    assert isinstance(third, PromptStep)
    win.act_undo.trigger()
    _settle(win, wait_until)
    assert store.job_status(third.job) == "undone"
    win.close()
    again = _window(fake_engine_args, ui_project, wait_until)
    assert store.job_status(third.job) == "discarded"
    assert again.undo.count() == 0
    store.close()
    again.close()


def test_layer_edits_are_undo_steps_and_locked_objects_take_no_prompts(
    qapp: QApplication, fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """FR-LAY-01, FR-APP-03."""
    win = _window(fake_engine_args, ui_project, wait_until)
    _tool(win, "add_point")
    cx, cy = _center(FIRST)
    _click(win, cx, cy)
    wait_until(lambda: win.undo.count() == 1)
    _settle(win, wait_until)
    win.objects.item(OBJ).setText(NAME, "star")
    assert win.undo.count() == 2 and Project.load(ui_project).object(OBJ).name == "star"
    win.act_undo.trigger()
    assert Project.load(ui_project).object(OBJ).name == "object_1"
    assert win.objects.item(OBJ).text(NAME) == "object_1"
    win.act_redo.trigger()
    assert Project.load(ui_project).object(OBJ).name == "star"
    proj = Project.load(ui_project)
    win.objects.item(OBJ).setCheckState(2, Qt.CheckState.Checked)  # Lock
    assert Project.load(ui_project).object(OBJ).locked
    win.objects.select(OBJ)
    before = len(PromptLog(ui_project / "prompts.jsonl").entries)
    _click(win, cx, cy, alt=True)
    assert win.last_message == "star is locked"
    assert len(PromptLog(ui_project / "prompts.jsonl").entries) == before
    assert proj.object(OBJ).name == "star"
    win.close()


def test_a_second_window_cannot_open_a_locked_project(
    qapp: QApplication, fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """PRD 12: a lock file keeps two app instances off one project."""
    win = _window(fake_engine_args, ui_project, wait_until)
    other = MainWindow(fake_engine_args)
    other.open_project(ui_project)
    assert other.project is None and "open in another SAM 3 Roto" in other.last_message
    win.close()
    assert not (ui_project / "project.lock").exists()
    other.open_project(ui_project)
    assert other.project is not None
    wait_until(lambda: other.session is not None)
    other.close()
