"""File > Open recent (FR-PRJ-04 reopen; owner, 2026-10-21), the Track buttons below the
viewer (FR-SEG-04; owner, 2026-10-21) and the toolbar controls that are not built yet."""

import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication, QMessageBox, QToolBar

from sam3roto.ui import recent
from sam3roto.ui.main_window import NOT_BUILT, MainWindow


def _entries(win: MainWindow) -> list[tuple[str, bool]]:
    """The Open recent menu as (text, enabled), separators and Clear list left out."""
    win._fill_recent()
    acts = [a for a in win.recent_menu.actions() if not a.isSeparator()]
    return [(a.text(), a.isEnabled()) for a in acts[:-1]]


def _question(win: MainWindow) -> QMessageBox:
    box = win.findChild(QMessageBox, "question")
    assert box is not None
    return box


# The list ------------------------------------------------------------------------------


def test_recent_list_puts_the_last_opened_first(tmp_path: Path) -> None:
    """FR-PRJ-04: most recent first, one entry per folder however it was spelled."""
    path = tmp_path / "recent.json"
    a, b = tmp_path / "a.s3r", tmp_path / "b.s3r"
    recent.add(a, path)
    recent.add(b, path)
    assert recent.load(path) == [b, a]
    recent.add(tmp_path / "x" / ".." / "a.s3r", path)  # the same folder
    assert recent.load(path) == [a, b]
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {"version": 1, "projects": [str(a), str(b)]}
    assert recent.remove(b, path) == [a]
    recent.clear(path)
    assert recent.load(path) == []


def test_recent_list_keeps_ten(tmp_path: Path) -> None:
    path = tmp_path / "recent.json"
    for i in range(recent.KEEP + 3):
        recent.add(tmp_path / f"p{i}.s3r", path)
    got = recent.load(path)
    assert len(got) == recent.KEEP and got[0] == tmp_path / f"p{recent.KEEP + 2}.s3r"


def test_recent_list_reads_what_it_cannot_use_as_empty(tmp_path: Path) -> None:
    path = tmp_path / "recent.json"
    assert recent.load(path) == []  # no file
    path.write_text("{not json", encoding="utf-8")
    assert recent.load(path) == []
    path.write_text(json.dumps({"version": 2, "projects": ["C:/x.s3r"]}), encoding="utf-8")
    assert recent.load(path) == []  # a newer app's file
    path.write_text(json.dumps({"version": 1, "projects": ["C:/x.s3r", 3]}), encoding="utf-8")
    assert recent.load(path) == [Path("C:/x.s3r")]


# The menu ------------------------------------------------------------------------------


def test_open_recent_reopens_a_project(
    qapp: QApplication, fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """FR-PRJ-04: a project opened once is in File > Open recent and opens from there; the
    open one is marked and cannot be picked again."""
    win = MainWindow(fake_engine_args)
    assert _entries(win) == [("No recent projects", False)]
    win.open_project(ui_project)
    wait_until(lambda: win.session is not None)
    win.close()
    assert recent.load() == [ui_project]

    win = MainWindow(fake_engine_args)
    win.show()
    assert win.guide.guide.actions == ("new", "open", "recent")  # also on the guide line
    win._pop_recent()
    assert win.recent_menu.isVisible()
    win.recent_menu.close()
    [(text, enabled)] = _entries(win)
    assert text.startswith("&1  sh.s3r\t") and enabled
    win.recent_menu.actions()[0].trigger()
    wait_until(lambda: win.session is not None)
    assert win.folder == ui_project
    [(text, enabled)] = _entries(win)
    assert "sh.s3r (open)" in text and not enabled
    win.close()


def test_open_recent_offers_to_forget_a_missing_project(
    qapp: QApplication, ui_project: Path, tmp_path: Path, wait_until: Any
) -> None:
    gone = tmp_path / "gone.s3r"
    recent.add(ui_project)
    recent.add(gone)
    win = MainWindow([])
    assert [t.split("\t")[0] for t, _ in _entries(win)] == ["&1  gone.s3r", "&2  sh.s3r"]
    win.recent_menu.actions()[0].trigger()
    wait_until(lambda: win.findChild(QMessageBox, "question") is not None)
    box = _question(win)
    assert "gone.s3r is no longer in" in box.text() and win.project is None
    remove = next(b for b in box.buttons() if b.text() == "Remove")
    remove.click()
    assert recent.load() == [ui_project]
    win.close()


def test_clear_list_empties_open_recent(qapp: QApplication, ui_project: Path) -> None:
    recent.add(ui_project)
    win = MainWindow([])
    _entries(win)
    clear = win.recent_menu.actions()[-1]
    assert clear.text() == "&Clear list" and clear.isEnabled()
    clear.trigger()
    assert recent.load() == [] and win.guide.guide.actions == ("new", "open")
    win.close()


def test_a_folder_that_is_not_a_project_is_refused(qapp: QApplication, tmp_path: Path) -> None:
    """Open project on the wrong folder says so and touches nothing (no lock file)."""
    folder = tmp_path / "plates"
    folder.mkdir()
    win = MainWindow([])
    win.open_project(folder)
    assert win.project is None and "not a SAM 3 Roto project" in win.last_message
    assert list(folder.iterdir()) == [] and recent.load() == []
    win.close()


# Toolbar and Track buttons ---------------------------------------------------------------


def test_track_buttons_sit_below_the_viewer(
    qapp: QApplication, fake_engine_args: list[str], ui_project: Path, wait_until: Any
) -> None:
    """FR-SEG-04: backward, both ways, forward from left to right under the viewer, out of
    the toolbar, enabled with their actions; the tooltip gives the key and the span."""
    win = MainWindow(fake_engine_args)
    win.show()
    qapp.processEvents()
    toolbar = win.findChild(QToolBar, "toolbar")
    assert toolbar is not None
    viewer_bottom = win.viewer.mapTo(win, QPoint(0, win.viewer.height())).y()
    xs = []
    for d in ("bwd", "both", "fwd"):
        btn = win.track_buttons[d]
        assert not toolbar.isAncestorOf(btn)
        top_left = btn.mapTo(win, QPoint(0, 0))
        assert top_left.y() >= viewer_bottom
        xs.append(top_left.x())
        assert not btn.isEnabled()  # nothing to track before a session
    assert xs == sorted(xs)
    assert win.track_buttons["fwd"].toolTip() == (
        "Track forward (P): from this frame to the out point"
    )
    win.open_project(ui_project)
    wait_until(lambda: win.session is not None)
    assert all(b.isEnabled() for b in win.track_buttons.values())
    for name, tip in NOT_BUILT.items():  # not built yet: disabled, and the tooltip says so
        widget = getattr(win, name)
        assert not widget.isEnabled() and widget.toolTip() == tip
    win.close()
