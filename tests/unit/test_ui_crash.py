"""M2.5 engine crash recovery (FR-APP-02, NFR-08): a banner, a restart, saved masks kept."""

from pathlib import Path
from typing import Any

from PySide6.QtWidgets import QApplication
from test_ui_prompts import FIRST, OBJ, _center, _click, _settle, _tool, _window

from sam3roto.store.masks import MaskStore
from sam3roto.ui.main_window import MainWindow


def _kill(win: MainWindow) -> None:
    assert win.bridge is not None and win.bridge.engine is not None
    win.bridge.engine.proc.kill()


def test_lost_engine_restarts_and_keeps_masks_and_the_cut_off_job(
    qapp: QApplication, fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    win = _window([*fake_engine_args, "--fake-delay", "0.3"], ui_project, wait_until)
    _tool(win, "add_point")
    _click(win, *_center(FIRST))
    wait_until(lambda: win.undo.count() == 1)
    _settle(win, wait_until)
    win.act_propagate["fwd"].trigger()
    wait_until(lambda: win._job_frames >= 2)
    _kill(win)  # mid-propagation
    wait_until(lambda: win.banner.isVisible())
    assert "Saved masks are kept" in win.banner_text.text()
    wait_until(lambda: win.session is not None and not win.banner.isVisible())
    assert win.last_message.startswith("The engine was restarted")
    # The cut-off propagation is one undo step; its finished frames were kept (NFR-08).
    assert win.undo.count() == 2 and win.undo.undoText() == "Propagate forward"
    store = MaskStore.reader(ui_project / "masks.sqlite")
    assert store is not None
    kept = store.frames(OBJ)
    assert FIRST + 1 in kept
    win.act_undo.trigger()
    _settle(win, wait_until)
    assert store.frames(OBJ) == [FIRST]
    win.act_redo.trigger()
    _settle(win, wait_until)
    assert store.frames(OBJ) == kept
    # Prompts work on the new engine.
    _click(win, *_center(FIRST), alt=True)
    wait_until(lambda: win.undo.count() == 3)
    _settle(win, wait_until)
    rec = store.get(OBJ, FIRST)
    assert rec is not None and rec.version == 2
    store.close()
    win.close()


def test_engine_lost_again_soon_waits_for_the_artist(
    qapp: QApplication, fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    win = _window(fake_engine_args, ui_project, wait_until)
    _kill(win)
    # The session stays open until the loss is seen: wait for the restart itself.
    wait_until(lambda: win._restarted_at is not None)
    wait_until(lambda: win.session is not None and not win.banner.isVisible())
    _kill(win)  # again, right after the restart: no restart loop
    wait_until(lambda: "stopped again" in win.banner_text.text())
    assert win.banner.isVisible() and win.session is None
    assert not win.act_propagate["fwd"].isEnabled()
    win.banner_restart.click()
    wait_until(lambda: win.session is not None and not win.banner.isVisible())
    win.close()
